"""JAX version of the lumped-element model, used inside the Bayesian fit.

Same equations as lem_model.py, but written with jax.numpy so NumPyro can
differentiate log|H| with respect to the correction factors K (needed by NUTS).
"""
import jax
jax.config.update("jax_enable_x64", True)        # the element values span ~25 orders of magnitude
import jax.numpy as jnp

from lem_model import RHO, RHOC2, GEOM, seg_L, seg_V, seg_R, K_TABLE3

# The correction factors that are fitted. The others are held at their Table 3 values.
FIT_NAMES = ["MAIN_L", "FRONT_H", "BACK_H", "S_H", "S_C", "MAIN_R", "S_R"]
FIXED = {k: v for k, v in K_TABLE3.items() if k not in FIT_NAMES}


def _branch(segs):
    L = sum(seg_L(*s) for s in segs)
    V = sum(seg_V(*s) for s in segs)
    R = sum(seg_R(*s) for s in segs)
    return L, V / RHOC2, R


# geometry-only quantities (no K yet), computed once
_r, _h = GEOM["front"]; CF0 = jnp.pi * _r**2 * _h / RHOC2
_r, _h = GEOM["back"];  CB0 = jnp.pi * _r**2 * _h / RHOC2
_r, _h = GEOM["main"];  LM0, RM0 = seg_L(_r, _r, _h), seg_R(_r, _r, _h)
_r, _h = GEOM["top"];   LT0, CT0, RT0 = seg_L(_r, _r, _h), jnp.pi * _r**2 * _h / RHOC2, seg_R(_r, _r, _h)
LS0, CS0, RS0 = _branch(GEOM["fside"]); LS0, CS0, RS0 = LS0 / 2, 2 * CS0, RS0 / 2   # two branches in parallel
LBS0, CBS0, RBS0 = _branch(GEOM["bside"])


def log_response(f, k):
    """log|H(f)| for correction factors k (array in FIT_NAMES order)."""
    K = dict(FIXED, **{n: k[i] for i, n in enumerate(FIT_NAMES)})
    C_F, C_B = CF0 * K["FRONT_H"], CB0 * K["BACK_H"]
    L_M, R_M = LM0 * K["MAIN_L"], RM0 * K["MAIN_R"]
    L_T, C_T, R_T = LT0 * K["TOP_H"], CT0 * K["TOP_H"], RT0 * K["TOP_H"] * K["TOP_R"]
    L_S, C_S, R_S = LS0 * K["S_H"], CS0 * K["S_H"] * K["S_C"], RS0 * K["S_H"] * K["S_R"]
    L_BS, C_BS, R_BS = LBS0 * K["B_H"], CBS0 * K["B_H"], RBS0 * K["B_H"] * K["B_R"]

    # state x = [pF, pB, pT, pS, pBS, UM, UT, US, UBS]  (same as lem_model.state_space)
    A = jnp.zeros((9, 9))
    A = A.at[0, 5:8].set(-1 / C_F)
    A = A.at[1, 5].set(1 / C_B).at[1, 8].set(-1 / C_B)
    A = A.at[2, 6].set(1 / C_T).at[3, 7].set(1 / C_S).at[4, 8].set(1 / C_BS)
    A = A.at[5, 0].set(1 / L_M).at[5, 1].set(-1 / L_M).at[5, 5].set(-R_M / L_M)
    A = A.at[6, 0].set(1 / L_T).at[6, 2].set(-1 / L_T).at[6, 6].set(-R_T / L_T)
    A = A.at[7, 0].set(1 / L_S).at[7, 3].set(-1 / L_S).at[7, 7].set(-R_S / L_S)
    A = A.at[8, 1].set(1 / L_BS).at[8, 4].set(-1 / L_BS).at[8, 8].set(-R_BS / L_BS)
    B = jnp.zeros(9).at[0].set(1 / C_F)

    w = 2 * jnp.pi * f
    M = 1j * w[:, None, None] * jnp.eye(9) - A[None, :, :]          # one 9x9 system per frequency
    x = jnp.linalg.solve(M, jnp.broadcast_to(B, (f.size, 9))[..., None])[..., 0]
    return jnp.log(jnp.abs(x[:, 2]))                                 # output = pressure on C_TOP
