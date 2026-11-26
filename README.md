# Bayesian calibration of a lumped-element ODE model of a photoacoustic gas cell


A coupled-resonance photoacoustic (PA) CO₂ cell is modelled as an acoustic circuit and written
as a linear system of **9 ordinary differential equations**. Its unknown **correction factors K**
are calibrated with **Bayesian inference (NumPyro / NUTS)**, first on synthetic data with known
answers, then on a **real measured spectrum**.

The questions are the ones a least-squares fit cannot answer:

1. How certain are the fitted parameters?
2. Which of them can the data actually tell apart?
3. When the model does not fit perfectly, how much of the misfit is noise and how much is
   model error — and does ignoring model error make the answer overconfident?

| | Synthetic data | Real measurement |
|---|---|---|
| Purpose | check that the method recovers known K | see what the data say, and where the model breaks |
| Misfit | 4 % noise (by construction) | 0.66 dB rms, almost all of it model error |
| Main finding | all 7 K recovered; three are 99 % correlated | side-branch losses ≈ 3× boundary-layer theory |

---

## 1. Model: from circuit to ODEs

With the acousto-electric analogy (pressure ↔ voltage, volume velocity ↔ current), every cavity
is a compliance C, and every duct an inertance L with a viscous resistance R. Element values follow
from the CAD geometry:

L = ρH_eff / (πr²),  C = πr²H_eff / (ρc₀²),  R = 8μH_eff / (πr⁴)

Each compliance gives one ODE for its pressure, each inertance one ODE for its flow:

- C · dp/dt = Σ (flow in) − Σ (flow out)
- L · dU/dt = Δp − R·U

With 5 compliances and 4 inertances the state is
x = [p_F, p_B, p_T, p_S, p_BS, U_M, U_T, U_S, U_BS], and

**dx/dt = A(K) x + B I_PA,  y = p_T**

The system is linear, so the frequency response follows without time integration:

**H(ω) = C (iωI − A)⁻¹ B**

The correction factors K scale the geometric values (effective lengths, end corrections, viscous
loss factors). With the published K, the model gives the main resonance at 894.7 Hz with Q = 16.5,
and with K = 1 it reproduces the raw-geometry frequencies of the paper (checked by `pytest`).

## 2. Method

**Likelihood on log|H|.** The response spans three decades, so errors are modelled on log|H|.
A fit on raw |H| would only see the peaks.

**Measurement-chain nuisances.** A measured spectrum contains the unknown response of the source,
microphone and amplifier. Two terms are allowed: an overall level (always) and, for the real data,
a smooth spectral tilt a·log f. Both enter linearly and are integrated out analytically with
flat priors (the residual is projected onto the complement of [1, log f]).

**Priors come from physics, not from the data.**

| K | prior (log-normal) | reason |
|---|---|---|
| K_MAIN,L (neck inertance) | median 1.13, σ_log = 0.3 | classical 0.85r end correction at both neck ends |
| K_MAIN,R, K_S,R (viscous loss) | median 4.7, σ_log = 0.5 | oscillatory boundary-layer / Poiseuille ratio s/(4√2) |
| cavity and branch geometry | median 1, σ_log = 0.7 | raw CAD value, deliberately wide |

**Preconditioning.** The posterior is a long, thin ridge (Section 3). Sampling is done in whitened
coordinates u with log K = m + L u, where m is the least-squares point and LLᵀ the inverse Hessian
there (Laplace approximation). It is a linear change of variables, so the posterior is unchanged,
but NUTS becomes about 15× faster.

**Model discrepancy (real data).** Two likelihoods are compared:
A) independent Gaussian errors, and B) a Gaussian process on log₁₀ f (squared-exponential kernel)
plus white noise, which represents smooth, correlated model error explicitly
(restricted likelihood, nuisance terms integrated out).

## 3. Synthetic data: does the method work?

400 log-spaced frequencies (150 Hz – 4 kHz), true K = published values, 4 % multiplicative noise.

All seven K are recovered: every true value lies inside its 94 % interval.
R-hat = 1.000, effective sample size > 3500 per parameter, no divergences.

| K | true | posterior mean | 94 % interval |
|---|---|---|---|
| MAIN_L | 1.560 | 1.522 | 1.341 – 1.722 |
| FRONT_H | 2.219 | 2.297 | 1.982 – 2.640 |
| BACK_H | 0.935 | 0.964 | 0.839 – 1.097 |
| S_H | 1.453 | 1.417 | 1.251 – 1.596 |
| S_C | 0.723 | 0.771 | 0.600 – 0.974 |
| MAIN_R | 8.044 | 7.864 | 6.896 – 8.888 |
| S_R | 4.000 | 3.987 | 3.855 – 4.126 |
| σ (noise) | 0.040 | 0.040 | 0.038 – 0.043 |

![posterior predictive](figures/05_posterior_predictive.png)

### What the data can and cannot identify

![pair plot](figures/04_pairs.png)

K_MAIN,L, K_FRONT,H and K_BACK,H are correlated at |ρ| ≈ 0.99. Multiplying every inertance and
resistance by c and every compliance by 1/c leaves all resonance frequencies (1/√LC) and quality
factors ((1/R)√(L/C)) unchanged and only scales the impedance level by c — which the unknown level
absorbs. A normalized spectrum therefore fixes the products L·C very precisely, but not L and C
separately. Only the branches held fixed in the fit and the priors break this symmetry.

**Consequence:** from a normalized spectrum alone, the effective neck length and the cavity volumes
cannot be determined independently. An absolutely calibrated measurement, or one extra geometric
constraint, would remove the ridge. The side-branch loss S_R, by contrast, is well identified (±2 %).

![recovery](figures/06_recovery.png)

## 4. Real measurement: what the data say

Cell without the MEMS, PA excitation (4.3 µm DFB laser, chopper), electret microphone at the top
port, lock-in read-out. 800 points, 22 Hz – 3.9 kHz; the fit uses 150–3800 Hz, thinned to 144
log-spaced points.

**Least squares, multi-start.** 12 starts (published K, physics guesses, 10 random): 8 reach the same minimum (0.66 dB rms); the start from
the physics guesses gets trapped at 3.3 dB. The problem is multimodal, so a single start is not enough.

![real fit](figures/07_real_fit_and_residual.png)

The model reproduces the measured spectrum within 0.66 dB rms, but the residual is clearly
**structured**: the model peak at 884 Hz is 2.5 dB too high, and two small features near 1.2 kHz and
2.0 kHz are missing. Most likely they come from the two front side branches not being identical
(the network treats them as one) and from the fittings.

| K | published | A) independent errors | B) GP discrepancy |
|---|---|---|---|
| MAIN_L | 1.560 | 1.14 (0.81 – 1.49) | 1.19 (0.81 – 1.54) |
| FRONT_H | 2.219 | 3.33 (2.29 – 4.46) | 3.20 (2.15 – 4.35) |
| BACK_H | 0.935 | 1.36 (0.94 – 1.78) | 1.29 (0.90 – 1.75) |
| S_H | 1.453 | 1.03 (0.74 – 1.34) | 1.10 (0.76 – 1.42) |
| S_C | 0.723 | 1.60 (0.77 – 2.56) | 1.39 (0.63 – 2.30) |
| MAIN_R | 8.044 | 5.58 (4.05 – 7.44) | 6.67 (4.50 – 8.79) |
| S_R | 4.000 | 13.7 (12.7 – 14.6) | 12.8 (11.6 – 13.9) |

Posterior mean (94 % interval). R-hat = 1.000 for all parameters in both models, no divergences.

![real posteriors](figures/08_real_posteriors_iid_vs_gp.png)

**Findings**

1. **The misfit is model error, not noise.** The GP model splits the 0.72 dB misfit into a correlated
   part (correlation length ≈ 0.02 decades, about 5 % in frequency) and white noise of only 0.09 dB.
   Treating the misfit as independent noise (model A) is therefore a wrong assumption.
2. **For the well-identified parameter, ignoring model error is overconfident.** The interval for
   S_R is 20 % wider with the GP and shifts, and MAIN_R widens by 30 %. For the ridge parameters
   (MAIN_L, FRONT_H, BACK_H) the width hardly changes, because their uncertainty comes from the
   non-identifiability of Section 3, not from noise — their values are partly set by the priors.
3. **Side-branch losses are about 3× the boundary-layer prediction.** S_R ≈ 13 against 3.5–6.1 from
   theory, because the measured 2.2 kHz anti-resonance is much shallower than the model's.
   A plausible cause is that the boundary-layer resistance grows with √f, whereas the model uses one
   constant R per branch; a constant K calibrated at one mode cannot be right at all modes.

**When should the answer not be trusted?** The resonance positions (products L·C) and the loss of
the side branch are robust. The individual geometric factors of the main mode are not identifiable
from this measurement and should not be reported without their correlation and prior.

## 5. Run it

```bash
pip install -r requirements.txt
pytest -q                 # model checks against the published element values and frequencies
python run_all.py         # runs all five steps below in order
```

| Step | Script | Output |
|---|---|---|
| 0 | `lem_model.py` | prints element values and raw / calibrated frequencies |
| 1 | `make_data.py` | `data/data.csv`, `figures/01_data.png` |
| 2 | `fit_lsq.py` | `data/lsq_theta.npy`, `figures/02_lsq_fit.png` |
| 3 | `fit_bayes.py` | `results/posterior_summary.txt`, `figures/03–06` (≈ 2–5 min) |
| 4 | `fit_real.py` | `results/real_data_summary.txt`, `figures/07–08` (≈ 2–3 min) |

| File | Content |
|---|---|
| `lem_model.py` | geometry, element values, state-space model (NumPy) |
| `lem_model_jax.py` | the same model in JAX, differentiable for NUTS |
| `data/lab_cell_no_mems_raw.csv` | measured spectrum (frequency in Hz, level in dB re 1 V) |
| `tests/test_model.py` | regression tests, run automatically on GitHub |

## 6. Limitations and next steps

- Replace the constant resistances by frequency-dependent boundary-layer impedances (∝ √f); this
  directly targets finding 3.
- Model the two front side branches separately to capture the 1.2 kHz and 2.0 kHz features.
- Fit several configurations jointly (with / without back volume, with MEMS): each one breaks the
  scaling symmetry differently, which should collapse the ridge.
- Four of the eleven K factors are held fixed; freeing them makes the ridge worse, which is itself a
  statement about the experiment design rather than the sampler.

## Background and acknowledgements

The lumped-element model follows the co-authored manuscript *Model-based design and experimental
validation of a coupled-resonance photoacoustic sensor with a piezoelectric MEMS cantilever for
trace gas detection* (A. Srivastava, S. Ryehan, A. Bittner, A. Dehé; Hahn-Schickard; submitted to
Sensors and Actuators A). The measured spectrum was recorded at Hahn-Schickard and is published here
with the permission of Ananya Srivastava; the MIT licence covers the code only.
The Bayesian workflow (least squares → priors → sampling → diagnostics) is modelled on the PyMC
example *"ODE Lotka-Volterra With Bayesian Inference in Multiple Ways"* (PyMC examples, MIT licence).
The code was developed with AI assistance (Claude, Anthropic); all results were run and checked by the author.

**Author:** Shahariar Ryehan · https://sryehan.com
