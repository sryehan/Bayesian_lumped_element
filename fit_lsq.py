"""Step 2: ordinary least squares on log|H|  ->  one best value per K (no uncertainty)."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from lem_model import response, K_TABLE3
from lem_model_jax import FIT_NAMES, FIXED

f, H_data = np.loadtxt("data/data.csv", delimiter=",", skiprows=1, unpack=True)

def model_log(theta):
    """theta = [log K_1 ... log K_7, log gain]; log keeps every K positive."""
    K = dict(FIXED, **dict(zip(FIT_NAMES, np.exp(theta[:-1]))))
    return np.log(response(f, K)) + theta[-1]

def residuals(theta):
    return model_log(theta) - np.log(H_data)

# start from physics-based guesses, not from the true values
start = {"MAIN_L": 1.13, "FRONT_H": 1.0, "BACK_H": 1.0, "S_H": 1.0, "S_C": 1.0, "MAIN_R": 4.7, "S_R": 4.7}
theta0 = np.r_[np.log([start[n] for n in FIT_NAMES]), 0.0]
theta0[-1] = np.mean(np.log(H_data) - model_log(theta0))          # match the overall level first

# physical bounds: geometric factors 0.3-4, loss factors 1-20, gain free
lo = np.r_[np.log([0.3, 0.3, 0.3, 0.3, 0.3, 1.0, 1.0]), -100]
hi = np.r_[np.log([4.0, 4.0, 4.0, 4.0, 4.0, 20., 20.]),  100]
res = least_squares(residuals, theta0, bounds=(lo, hi))
K_hat = np.exp(res.x[:-1])

print(f"converged: {res.success},  rms residual = {np.sqrt(np.mean(res.fun**2)):.4f}")
print(f"{'K':8s} {'start':>7s} {'LSQ':>7s} {'true':>7s}")
for n, k in zip(FIT_NAMES, K_hat):
    print(f"{n:8s} {start[n]:7.3f} {k:7.3f} {K_TABLE3[n]:7.3f}")
np.save("data/lsq_theta.npy", res.x)

plt.figure(figsize=(7, 4))
plt.loglog(f, H_data, ".", ms=3, label="data")
plt.loglog(f, np.exp(model_log(theta0)), "--", lw=1, label="start (physics guesses)")
plt.loglog(f, np.exp(model_log(res.x)), lw=1.5, label="least-squares fit")
plt.xlabel("Frequency (Hz)"); plt.ylabel("Normalized |p_T|")
plt.grid(which="both", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figures/02_lsq_fit.png", dpi=200)
