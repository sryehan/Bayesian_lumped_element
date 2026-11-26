"""Step 1: synthetic 'measurement' from the model with known (true) correction factors."""
import numpy as np
import matplotlib.pyplot as plt
from lem_model import response, K_TABLE3

rng = np.random.default_rng(0)            # fixed seed -> reproducible data
NOISE = 0.04                              # 4 % multiplicative noise (0.04 on log|H|)

f = np.logspace(np.log10(150), np.log10(4000), 400)
H = response(f, K_TABLE3)
H = H / H.max()                           # normalized, like a measured spectrum
H_noisy = H * np.exp(NOISE * rng.normal(size=f.size))

np.savetxt("data/data.csv", np.column_stack([f, H_noisy]), delimiter=",",
           header="f_Hz,H_normalized", comments="")

f_fine = np.logspace(np.log10(150), np.log10(4000), 3000)
H_fine = response(f_fine, K_TABLE3); H_fine /= H_fine.max()
plt.figure(figsize=(7, 4))
plt.loglog(f_fine, H_fine, lw=1.5, label="model, true K (Table 3)")
plt.loglog(f, H_noisy, ".", ms=3, label=f"synthetic data, {int(NOISE*100)} % noise")
plt.xlabel("Frequency (Hz)"); plt.ylabel("Normalized |p_T|")
plt.grid(which="both", alpha=0.3); plt.legend(); plt.tight_layout()
plt.savefig("figures/01_data.png", dpi=200)
print(f"saved {f.size} points to data/data.csv")
