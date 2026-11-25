import numpy as np
from scipy.integrate import solve_ivp

# Table 2 values (SI units)
L_M, R_M = 1.19e4, 3.92e6
L_T, R_T, C_T = 5.06e3, 1.29e6, 1.97e-13
L_S, R_S, C_S = 4.80e3, 1.97e6, 1.10e-12
L_BS, R_BS, C_BS = 6.90e3, 1.56e6, 9.55e-13
C_F, C_B = 1.74e-12, 1.34e-11

# state x = [pF, pB, pT, pS, pBS, UM, UT, US, UBS]
A = np.zeros((9, 9))
A[0, 5:9] = [-1/C_F, -1/C_F, -1/C_F, 0]      # C_F dpF = I_PA - UM - UT - US
A[1, 5], A[1, 8] = 1/C_B, -1/C_B               # C_B dpB = UM - UBS
A[2, 6] = 1/C_T                                # C_T dpT = UT
A[3, 7] = 1/C_S                                # C_S dpS = US
A[4, 8] = 1/C_BS                               # C_BS dpBS = UBS
A[5, [0, 1, 5]] = [1/L_M, -1/L_M, -R_M/L_M]    # L_M dUM = pF - pB - R_M UM
A[6, [0, 2, 6]] = [1/L_T, -1/L_T, -R_T/L_T]
A[7, [0, 3, 7]] = [1/L_S, -1/L_S, -R_S/L_S]
A[8, [1, 4, 8]] = [1/L_BS, -1/L_BS, -R_BS/L_BS]
B = np.zeros(9); B[0] = 1/C_F                  # I_PA enters the front node
Cout = np.zeros(9); Cout[2] = 1                # output = pressure on C_TOP

f = np.logspace(1, np.log10(5000), 4000)
H = np.array([Cout @ np.linalg.solve(2j*np.pi*fi*np.eye(9) - A, B) for fi in f])
mag = np.abs(H)/np.abs(H).max()

# time-domain check at 893 Hz drive
fd = 893.0
rhs = lambda t, x: A @ x + B*np.sin(2*np.pi*fd*t)
sol = solve_ivp(rhs, (0, 0.05), np.zeros(9), method="Radau", max_step=1/(fd*40), rtol=1e-6, atol=1e-12)
# note: the closed cell has no leak to ground, so p drifts with any DC part of the input;
# add a large leak resistance at the front node if you need clean time-domain runs
print("time-domain solve ok:", sol.success)

# closed cell: no DC leak, so |H| grows like 1/f at low f -> look for the local peak
from scipy.signal import find_peaks, argrelmin
pk, _ = find_peaks(np.log(mag)); dp = argrelmin(np.log(mag))[0]
print("local peaks (Hz):", np.round(f[pk], 1)); print("local dips (Hz):", np.round(f[dp], 1))


import matplotlib.pyplot as plt
plt.loglog(f, mag); plt.xlabel("Frequency (Hz)"); plt.ylabel("Normalized |p_T|")
plt.savefig("response.png", dpi=200)