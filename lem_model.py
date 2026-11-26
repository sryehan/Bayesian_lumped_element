"""Lumped-element ODE model of the coupled-resonance PA cell, built from geometry.

Element values come from the Table 1 geometry and Eq. 5; the correction factors K
of Table 3 multiply them. Output: |p_T| (pressure on C_TOP) per unit PA source.
"""
import numpy as np
from scipy.signal import find_peaks, argrelmin

# --- gas: CO2 ---
RHO, C0, MU = 1.87, 269.0, 14.94e-6
RHOC2 = RHO * C0**2

# --- Table 1 geometry (mm) ---
mm = 1e-3
GEOM = {
    "front": (1.50*mm, 15.00*mm),          # cavity (r, h)
    "back":  (7.85*mm, 10.00*mm),          # cavity
    "main":  (1.00*mm, 12.80*mm),          # neck
    "top":   (1.00*mm,  8.50*mm),          # closed channel
    # side branches: list of segments (r_in, r_out, h); cone if r_in != r_out
    "fside": [(0.75*mm, 0.75*mm, 5.44*mm), (0.75*mm, 2.10*mm, 0.81*mm), (2.10*mm, 2.10*mm, 4.00*mm)],
    "bside": [(1.00*mm, 1.00*mm, 9.75*mm), (1.00*mm, 2.10*mm, 0.66*mm), (2.10*mm, 2.10*mm, 6.74*mm)],
}

# Table 3 fitted corrections (K = 1 means raw CAD geometry)
K_TABLE3 = {"FRONT_H": 2.219, "BACK_H": 0.935, "S_H": 1.453, "MAIN_L": 1.560, "S_C": 0.723,
            "TOP_H": 1.0, "B_H": 1.0, "MAIN_R": 8.044, "TOP_R": 4.0, "B_R": 4.0, "S_R": 4.0}
K_RAW = {k: 1.0 for k in K_TABLE3}


# --- Eq. 5 for one segment (cylinder or cone) ---
def seg_L(r1, r2, h):  return RHO * h / (np.pi * r1 * r2)
def seg_V(r1, r2, h):  return np.pi * h / 3 * (r1**2 + r1*r2 + r2**2)          # frustum volume
def seg_R(r1, r2, h):  return 8*MU*h * (r1**2 + r1*r2 + r2**2) / (3*np.pi * r1**3 * r2**3)  # = 8µh/(πr⁴) if r1 = r2

def branch(segs):
    """Sum L, C, R over the segments of one branch."""
    L = sum(seg_L(*s) for s in segs)
    C = sum(seg_V(*s) for s in segs) / RHOC2
    R = sum(seg_R(*s) for s in segs)
    return L, C, R


def elements(K):
    """All L, C, R of the network for a given set of correction factors K."""
    e = {}
    r, h = GEOM["front"]; e["C_F"] = np.pi*r**2 * h*K["FRONT_H"] / RHOC2
    r, h = GEOM["back"];  e["C_B"] = np.pi*r**2 * h*K["BACK_H"]  / RHOC2

    r, h = GEOM["main"]                                   # K_MAIN,L acts on the inertance only
    e["L_M"] = seg_L(r, r, h) * K["MAIN_L"]
    e["R_M"] = seg_R(r, r, h) * K["MAIN_R"]

    r, h = GEOM["top"]
    hT = h * K["TOP_H"]
    e["L_T"], e["C_T"], e["R_T"] = seg_L(r, r, hT), np.pi*r**2*hT/RHOC2, seg_R(r, r, hT)*K["TOP_R"]

    L, C, R = branch(GEOM["fside"])                       # two identical branches in parallel: L/2, 2C, R/2
    e["L_S"] = L/2 * K["S_H"]
    e["C_S"] = 2*C * K["S_H"] * K["S_C"]
    e["R_S"] = R/2 * K["S_H"] * K["S_R"]

    L, C, R = branch(GEOM["bside"])
    e["L_BS"], e["C_BS"], e["R_BS"] = L*K["B_H"], C*K["B_H"], R*K["B_H"]*K["B_R"]
    return e


def state_space(e, losses=True):
    """dx/dt = A x + B I_PA, y = Cout x;  x = [pF, pB, pT, pS, pBS, UM, UT, US, UBS]."""
    g = 1.0 if losses else 0.0
    A = np.zeros((9, 9))
    A[0, 5:8] = -1/e["C_F"]
    A[1, 5], A[1, 8] = 1/e["C_B"], -1/e["C_B"]
    A[2, 6] = 1/e["C_T"]; A[3, 7] = 1/e["C_S"]; A[4, 8] = 1/e["C_BS"]
    A[5, [0, 1, 5]] = [1/e["L_M"],  -1/e["L_M"],  -g*e["R_M"]/e["L_M"]]
    A[6, [0, 2, 6]] = [1/e["L_T"],  -1/e["L_T"],  -g*e["R_T"]/e["L_T"]]
    A[7, [0, 3, 7]] = [1/e["L_S"],  -1/e["L_S"],  -g*e["R_S"]/e["L_S"]]
    A[8, [1, 4, 8]] = [1/e["L_BS"], -1/e["L_BS"], -g*e["R_BS"]/e["L_BS"]]
    B = np.zeros(9); B[0] = 1/e["C_F"]
    Cout = np.zeros(9); Cout[2] = 1.0
    return A, B, Cout


def response(f, K, losses=True):
    """|H(f)| = |Cout (i·2πf·I − A)^-1 B| for the network with corrections K."""
    A, B, Cout = state_space(elements(K), losses)
    I = np.eye(9)
    return np.array([abs(Cout @ np.linalg.solve(2j*np.pi*fi*I - A, B)) for fi in f])


def features(f, H):
    """Local peaks (resonances) and dips (anti-resonances), in Hz."""
    logH = np.log(H)
    return f[find_peaks(logH)[0]], f[argrelmin(logH)[0]]


if __name__ == "__main__":
    f = np.logspace(1, np.log10(5000), 6000)

    # Check 1: element values should reproduce Table 2
    e = elements(K_TABLE3)
    for k in ["L_M", "R_M", "L_T", "C_T", "R_T", "L_S", "C_S", "R_S", "L_BS", "C_BS", "R_BS", "C_F", "C_B"]:
        print(f"{k:5s} = {e[k]:.3e}")

    # Check 2: raw geometry, K = 1, no losses  ->  Table 5 (466.2, 1276.5, 2713.5, 3855.0 Hz)
    pk, dp = features(f, response(f, K_RAW, losses=False))
    print("\nraw, lossless   peaks:", np.round(pk, 1), " dips:", np.round(dp, 1))

    # Check 3: calibrated (Table 3)  ->  f1 ~ 383 Hz, main ~ 893 Hz, second ~ 2809 Hz
    pk, dp = features(f, response(f, K_TABLE3))
    print("calibrated      peaks:", np.round(pk, 1), " dips:", np.round(dp, 1))
