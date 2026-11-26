"""Step 3: Bayesian calibration with NumPyro (NUTS)  ->  a posterior distribution for every K."""
import time
import numpyro
numpyro.set_host_device_count(4)          # run the 4 chains in parallel on 4 CPU cores (must come before JAX starts)
import numpy as np
import matplotlib.pyplot as plt
import jax, jax.numpy as jnp
import numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from numpyro.diagnostics import summary

from lem_model import K_TABLE3
from lem_model_jax import FIT_NAMES, log_response

f_np, H_np = np.loadtxt("data/data.csv", delimiter=",", skiprows=1, unpack=True)
f, logH = jnp.asarray(f_np), jnp.log(jnp.asarray(H_np))
lsq = np.load("data/lsq_theta.npy")                       # starting point from fit_lsq.py

# Priors on log K (Normal in log space = LogNormal: keeps K > 0).
# Centres come from physics, not from the data:
#   MAIN_L : classical end correction 0.85r at both neck ends  ->  1.13
#   MAIN_R, S_R : oscillatory boundary-layer ratio (Eq. 8)    ->  about 4.7
#   cavity/branch geometry factors : CAD value                ->  1, but wide
PRIOR = {"MAIN_L": (np.log(1.13), 0.3), "FRONT_H": (0.0, 0.7), "BACK_H": (0.0, 0.7),
         "S_H": (0.0, 0.7), "S_C": (0.0, 0.7), "MAIN_R": (np.log(4.7), 0.5), "S_R": (np.log(4.7), 0.5)}


prior_mu = jnp.array([PRIOR[n][0] for n in FIT_NAMES])
prior_sd = jnp.array([PRIOR[n][1] for n in FIT_NAMES])


def log_lik(logk, sigma):
    """Gaussian log-likelihood on log|H|, with the unknown gain integrated out.

    The data are normalized, so their overall level is unknown. With a flat prior on that
    level (gain), it can be integrated out exactly: centre the residuals and use n-1
    degrees of freedom.
    """
    mu = log_response(f, jnp.exp(logk))
    r = logH - mu
    r = r - jnp.mean(r)
    n = r.size
    return -0.5 * jnp.sum(r**2) / sigma**2 - (n - 1) * jnp.log(sigma)


def log_prior(logk):
    return jnp.sum(-0.5 * ((logk - prior_mu) / prior_sd) ** 2)


# ---- Preconditioning (Laplace approximation) ----
# The K's are almost perfectly correlated (an impedance-scaling direction that the
# normalized data cannot see), so the posterior is a long, thin ridge. NUTS is very slow on
# such shapes. We therefore sample in "whitened" coordinates u, where
#     log K = m + Lc @ u,
# m = least-squares point and Lc = Cholesky factor of the inverse Hessian there.
# This is only a linear change of variables (constant Jacobian), so the posterior is unchanged.
m = jnp.asarray(lsq[:-1])
sigma0 = float(np.std(np.asarray(logH) - np.asarray(log_response(f, jnp.exp(m)))))
neg_log_post = lambda lk: -(log_lik(lk, sigma0) + log_prior(lk))
Hess = jax.hessian(neg_log_post)(m)
Lc = jnp.linalg.cholesky(jnp.linalg.inv(Hess))


def model():
    u = numpyro.sample("u", dist.ImproperUniform(dist.constraints.real_vector, (), event_shape=(len(FIT_NAMES),)))
    logk = m + Lc @ u
    for i, n in enumerate(FIT_NAMES):
        numpyro.deterministic(f"log_{n}", logk[i])
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.2))   # noise level on log|H|
    numpyro.factor("prior_K", log_prior(logk))
    numpyro.factor("loglik", log_lik(logk, sigma))


mcmc = MCMC(NUTS(model, init_strategy=init_to_value(values={"u": jnp.zeros(len(FIT_NAMES)), "sigma": sigma0})),
            num_warmup=500, num_samples=1000, num_chains=4, chain_method="parallel")
t0 = time.time()
mcmc.run(jax.random.PRNGKey(1))
print(f"sampling took {time.time()-t0:.0f} s")

# ---------- diagnostics and results ----------
post = mcmc.get_samples(group_by_chain=True)              # shape (chains, draws)
K_post = {n: np.exp(np.asarray(post[f"log_{n}"])) for n in FIT_NAMES}
diag = summary({n: K_post[n] for n in FIT_NAMES} | {"sigma": np.asarray(post["sigma"])}, prob=0.94)
n_div = int(mcmc.get_extra_fields()["diverging"].sum())

lines = [f"{'K':8s} {'true':>7s} {'mean':>7s} {'sd':>7s} {'3%':>7s} {'97%':>7s} {'n_eff':>7s} {'r_hat':>6s}"]
for n in FIT_NAMES + ["sigma"]:
    d = diag[n]; true = K_TABLE3.get(n, 0.04)
    lines.append(f"{n:8s} {true:7.3f} {d['mean']:7.3f} {d['std']:7.3f} {d['3.0%']:7.3f} "
                 f"{d['97.0%']:7.3f} {d['n_eff']:7.0f} {d['r_hat']:6.3f}")
lines.append(f"divergences: {n_div}")
print("\n".join(lines))
open("results/posterior_summary.txt", "w").write("\n".join(lines) + "\n")

flat = {n: v.reshape(-1) for n, v in K_post.items()}

# 1) trace plot: each chain's samples vs step number
fig, ax = plt.subplots(len(FIT_NAMES), 2, figsize=(9, 2 * len(FIT_NAMES)))
for i, n in enumerate(FIT_NAMES):
    for c in range(K_post[n].shape[0]):
        ax[i, 0].hist(K_post[n][c], bins=40, histtype="step", density=True)
        ax[i, 1].plot(K_post[n][c], lw=0.4)
    ax[i, 0].axvline(K_TABLE3[n], color="k", ls="--", lw=1)
    ax[i, 0].set_ylabel(n)
ax[0, 0].set_title("posterior per chain (dashed = true)"); ax[0, 1].set_title("trace per chain")
fig.tight_layout(); fig.savefig("figures/03_trace.png", dpi=150)

# 2) pair plot: correlations between the main-mode parameters
pairs = [("MAIN_L", "BACK_H"), ("MAIN_L", "FRONT_H"), ("BACK_H", "FRONT_H")]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
for a, (x, y) in zip(ax, pairs):
    a.plot(flat[x], flat[y], ".", ms=1, alpha=0.3)
    a.plot(K_TABLE3[x], K_TABLE3[y], "r*", ms=12, label="true")
    r = np.corrcoef(flat[x], flat[y])[0, 1]
    a.set_xlabel(x); a.set_ylabel(y); a.set_title(f"correlation = {r:+.2f}")
ax[0].legend(); fig.tight_layout(); fig.savefig("figures/04_pairs.png", dpi=150)

# 3) posterior predictive: model curves for 200 posterior draws over the data
idx = np.random.default_rng(0).choice(flat["MAIN_L"].size, 200, replace=False)
logH_np = np.asarray(logH)
gain = np.array([np.mean(logH_np - np.asarray(log_response(f, jnp.array([flat[n][j] for n in FIT_NAMES]))))
                 for j in idx])
f_fine = jnp.logspace(np.log10(150), np.log10(4000), 1500)
curves = np.array([np.exp(np.asarray(log_response(f_fine, jnp.array([flat[n][j] for n in FIT_NAMES]))) + gain[i])
                   for i, j in enumerate(idx)])
lo, mid, hi = np.percentile(curves, [3, 50, 97], axis=0)
plt.figure(figsize=(7, 4))
plt.fill_between(f_fine, lo, hi, alpha=0.4, label="94 % posterior band")
plt.loglog(f_fine, mid, lw=1.2, label="posterior median")
plt.loglog(f_np, H_np, "k.", ms=2, label="data")
plt.xlabel("Frequency (Hz)"); plt.ylabel("Normalized |p_T|")
plt.grid(which="both", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figures/05_posterior_predictive.png", dpi=200)

# 4) recovery: posterior / true for every K
plt.figure(figsize=(7, 3.5))
for i, n in enumerate(FIT_NAMES):
    q = np.percentile(flat[n] / K_TABLE3[n], [3, 50, 97])
    plt.errorbar(i, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", capsize=4)
plt.axhline(1, color="k", ls="--", lw=1)
plt.xticks(range(len(FIT_NAMES)), FIT_NAMES, rotation=30)
plt.ylabel("posterior / true  (94 % interval)"); plt.tight_layout()
plt.savefig("figures/06_recovery.png", dpi=200)
