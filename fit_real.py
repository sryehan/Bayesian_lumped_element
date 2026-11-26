"""Step 4: the same Bayesian calibration on the REAL measured spectrum.

Data: cell without the MEMS, PA excitation, electret microphone at the top port
(Hahn-Schickard, published with permission). Two likelihoods are compared:

  A) independent Gaussian errors       -> what you get if you ignore model error
  B) Gaussian-process model discrepancy -> smooth, correlated misfit is modelled explicitly

Both include two nuisance terms of the measurement chain (source, microphone, amplifier):
an unknown overall level and an unknown smooth spectral tilt, log|H_meas| = log|H| + g + a*log(f).
They enter linearly, so they are integrated out analytically (flat priors).
"""
import time
import numpyro
numpyro.set_host_device_count(4)
import numpy as np
import matplotlib.pyplot as plt
import jax, jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from numpyro.diagnostics import summary
from scipy.optimize import least_squares

from lem_model import response, K_TABLE3
from lem_model_jax import FIT_NAMES, FIXED, log_response

# ------------------------------------------------------------------ data
raw = np.loadtxt("data/lab_cell_no_mems_raw.csv", delimiter=",", skiprows=1)
raw = raw[np.argsort(raw[:, 0])]                       # the sweep is not monotonic
band = (raw[:, 0] >= 150) & (raw[:, 0] <= 3800)        # drops the dwell at ~3880 Hz at the end
f_all, dB_all = raw[band, 0], raw[band, 1]

# 150 points evenly spaced in log f (keeps the GP likelihood fast; ~20 Hz spacing at the main peak)
grid = np.logspace(np.log10(f_all[0]), np.log10(f_all[-1]), 150)
idx = np.unique([np.argmin(np.abs(f_all - g)) for g in grid])
f_np, y_np = f_all[idx], dB_all[idx] * np.log(10) / 20     # dB re 1 V  ->  natural log of |H|
n = f_np.size
f, y = jnp.asarray(f_np), jnp.asarray(y_np)

X = np.column_stack([np.ones(n), np.log(f_np / 1000)])     # nuisance basis: level and tilt
P = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)          # projects them out
Xj, Pj = jnp.asarray(X), jnp.asarray(P)

PRIOR = {"MAIN_L": (np.log(1.13), 0.3), "FRONT_H": (0.0, 0.7), "BACK_H": (0.0, 0.7),
         "S_H": (0.0, 0.7), "S_C": (0.0, 0.7), "MAIN_R": (np.log(4.7), 0.5), "S_R": (np.log(4.7), 0.5)}
prior_mu = jnp.array([PRIOR[k][0] for k in FIT_NAMES])
prior_sd = jnp.array([PRIOR[k][1] for k in FIT_NAMES])
log_prior = lambda lk: jnp.sum(-0.5 * ((lk - prior_mu) / prior_sd) ** 2)

# ------------------------------------------------------------------ 1) least squares, multi-start
def resid_np(logk):
    K = dict(FIXED, **dict(zip(FIT_NAMES, np.exp(logk))))
    return P @ (y_np - np.log(response(f_np, K)))           # level and tilt removed exactly

lo = np.log([0.3] * 5 + [1.0, 1.0]); hi = np.log([4.0] * 5 + [40.0, 40.0])
rng = np.random.default_rng(0)
starts = [np.log([K_TABLE3[k] for k in FIT_NAMES]),                       # published calibration
          np.log([1.13, 1, 1, 1, 1, 4.7, 4.7])]                           # physics guesses
starts += [rng.uniform(lo, hi) for _ in range(10)]                        # random starts
fits = [least_squares(resid_np, s, bounds=(lo, hi)) for s in starts]
rms_db = [np.sqrt(np.mean(r.fun**2)) * 20 / np.log(10) for r in fits]
best = fits[int(np.argmin(rms_db))]
print("least squares, rms misfit (dB) for each start:", np.round(rms_db, 2))
print("best:", dict(zip(FIT_NAMES, np.round(np.exp(best.x), 3))), f" rms = {min(rms_db):.2f} dB")
m = jnp.asarray(best.x)

# ------------------------------------------------------------------ likelihoods
def loglik_iid(lk, sigma):
    r = Pj @ (y - log_response(f, jnp.exp(lk)))
    return -0.5 * jnp.sum(r**2) / sigma**2 - (n - 2) * jnp.log(sigma)

lf = jnp.log10(f)
D2 = (lf[:, None] - lf[None, :]) ** 2

def loglik_gp(lk, amp, ell, sigma):
    """Restricted (REML) Gaussian likelihood with covariance amp^2*SE(log10 f; ell) + sigma^2*I.
    The level and tilt (columns of X) are integrated out with flat priors."""
    r = y - log_response(f, jnp.exp(lk))
    S = amp**2 * jnp.exp(-0.5 * D2 / ell**2) + (sigma**2 + 1e-8) * jnp.eye(n)
    L = jnp.linalg.cholesky(S)
    solve = lambda b: jax.scipy.linalg.cho_solve((L, True), b)
    Sr, SX = solve(r), solve(Xj)
    A = Xj.T @ SX
    b = Xj.T @ Sr
    quad = r @ Sr - b @ jnp.linalg.solve(A, b)
    return -0.5 * quad - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * jnp.linalg.slogdet(A)[1]

# whitening from the Laplace approximation at the least-squares point (as in fit_bayes.py)
sigma0 = float(np.std(np.asarray(Pj @ (y - log_response(f, jnp.exp(m))))))
Hs = jax.hessian(lambda lk: -(loglik_iid(lk, sigma0) + log_prior(lk)))(m)
Lc = jnp.linalg.cholesky(jnp.linalg.inv(Hs))
NK = len(FIT_NAMES)

def k_from_u():
    u = numpyro.sample("u", dist.ImproperUniform(dist.constraints.real_vector, (), event_shape=(NK,)))
    lk = m + Lc @ u
    for i, k in enumerate(FIT_NAMES):
        numpyro.deterministic(f"log_{k}", lk[i])
    numpyro.factor("prior_K", log_prior(lk))
    return lk

def model_iid():
    lk = k_from_u()
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.3))
    numpyro.factor("loglik", loglik_iid(lk, sigma))

def model_gp():
    lk = k_from_u()
    amp = numpyro.sample("gp_amp", dist.HalfNormal(0.3))              # size of the model error (log units)
    ell = numpyro.sample("gp_ell", dist.LogNormal(np.log(0.1), 0.7))  # its correlation length (decades)
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))             # white measurement noise
    numpyro.factor("loglik", loglik_gp(lk, amp, ell, sigma))

def run(model, init, seed, dense):
    mc = MCMC(NUTS(model, init_strategy=init_to_value(values=init), dense_mass=dense),
              num_warmup=500, num_samples=1000, num_chains=4, chain_method="parallel", progress_bar=False)
    t0 = time.time(); mc.run(jax.random.PRNGKey(seed))
    print(f"  sampling took {time.time() - t0:.0f} s, divergences: {int(mc.get_extra_fields()['diverging'].sum())}")
    return mc

print("\nA) independent errors"); mc_iid = run(model_iid, {"u": jnp.zeros(NK), "sigma": sigma0}, 1, False)
print("B) GP model discrepancy");  mc_gp = run(model_gp, {"u": jnp.zeros(NK), "gp_amp": sigma0, "gp_ell": 0.1, "sigma": 0.01}, 2, True)

# ------------------------------------------------------------------ results
def K_samples(mc):
    s = mc.get_samples(group_by_chain=True)
    return {k: np.exp(np.asarray(s[f"log_{k}"])) for k in FIT_NAMES}, s

Ki, si = K_samples(mc_iid)
Kg, sg = K_samples(mc_gp)
di = summary(Ki | {"sigma": np.asarray(si["sigma"])}, prob=0.94)
dg = summary(Kg | {k: np.asarray(sg[k]) for k in ["gp_amp", "gp_ell", "sigma"]}, prob=0.94)

lines = ["Real data (cell without MEMS, top port), 150-3800 Hz, %d points" % n,
         "least squares best rms misfit: %.2f dB" % min(rms_db), "",
         f"{'K':8s} {'Table3':>7s} | {'A) iid: mean':>13s} {'94% interval':>16s} {'r_hat':>6s} | "
         f"{'B) GP: mean':>12s} {'94% interval':>16s} {'r_hat':>6s} | width ratio B/A"]
for k in FIT_NAMES:
    a, b = di[k], dg[k]
    wa, wb = a["97.0%"] - a["3.0%"], b["97.0%"] - b["3.0%"]
    lines.append(f"{k:8s} {K_TABLE3[k]:7.3f} | {a['mean']:13.3f} {a['3.0%']:7.3f} - {a['97.0%']:6.3f} {a['r_hat']:6.3f} | "
                 f"{b['mean']:12.3f} {b['3.0%']:7.3f} - {b['97.0%']:6.3f} {b['r_hat']:6.3f} | {wb / wa:6.1f}")
lines += ["", f"A) sigma = {di['sigma']['mean']:.3f}  (log units; {di['sigma']['mean'] * 20 / np.log(10):.2f} dB)",
          f"B) GP amplitude = {dg['gp_amp']['mean']:.3f} ({dg['gp_amp']['mean'] * 20 / np.log(10):.2f} dB), "
          f"correlation length = {dg['gp_ell']['mean']:.3f} decades, white noise = {dg['sigma']['mean']:.4f} "
          f"({dg['sigma']['mean'] * 20 / np.log(10):.3f} dB)"]
print("\n".join(lines))
open("results/real_data_summary.txt", "w").write("\n".join(lines) + "\n")

# figure 7: data, best fit, residual
K_best = dict(FIXED, **dict(zip(FIT_NAMES, np.exp(best.x))))
f_fine = np.logspace(np.log10(150), np.log10(3800), 1500)
def aligned(fq, K):
    """model in dB with the fitted level and tilt of the measurement chain added back"""
    mod = np.log(response(f_np, K)); c = np.linalg.lstsq(X, y_np - mod, rcond=None)[0]
    return 20 / np.log(10) * (np.log(response(fq, K)) + c[0] + c[1] * np.log(fq / 1000))
K_t3 = dict(K_TABLE3)
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].semilogx(f_all, dB_all, ".", ms=2, color="0.6", label="measured (all points)")
ax[0].semilogx(f_fine, aligned(f_fine, K_t3), lw=1, ls="--", label="model, published K (Table 3)")
ax[0].semilogx(f_fine, aligned(f_fine, K_best), lw=1.5, label="model, least-squares K")
ax[0].set_ylabel("level (dB re 1 V)"); ax[0].legend(); ax[0].grid(which="both", alpha=0.3)
ax[1].semilogx(f_np, dB_all[idx] - aligned(f_np, K_best), ".-", ms=3, lw=0.5)
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_ylabel("measured − model (dB)")
ax[1].set_xlabel("Frequency (Hz)"); ax[1].grid(which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("figures/07_real_fit_and_residual.png", dpi=200)

# figure 8: posterior intervals, independent errors vs GP discrepancy
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, k in enumerate(FIT_NAMES):
    for dx, Ks, lab, c in [(-0.15, Ki, "A) independent errors", "C0"), (0.15, Kg, "B) GP discrepancy", "C1")]:
        q = np.percentile(Ks[k].reshape(-1) / K_TABLE3[k], [3, 50, 97])
        ax.errorbar(i + dx, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", color=c, capsize=3,
                    label=lab if i == 0 else None)
ax.axhline(1, color="k", ls="--", lw=1)
ax.set_yscale("log"); ax.set_xticks(range(NK)); ax.set_xticklabels(FIT_NAMES, rotation=30)
ax.set_ylabel("posterior / published K  (94 %)"); ax.legend(); fig.tight_layout()
fig.savefig("figures/08_real_posteriors_iid_vs_gp.png", dpi=200)
