"""Checks that the geometry-based model reproduces the published network (run with: pytest)."""
import numpy as np
from lem_model import elements, response, features, K_TABLE3, K_RAW

F = np.logspace(1, np.log10(5000), 6000)


def test_element_values_match_table2():
    e = elements(K_TABLE3)
    expected = {"L_M": 1.19e4, "R_M": 3.92e6, "L_T": 5.06e3, "C_T": 1.97e-13, "L_S": 4.80e3,
                "C_S": 1.10e-12, "R_S": 1.97e6, "L_BS": 6.90e3, "C_BS": 9.55e-13, "C_F": 1.74e-12, "C_B": 1.34e-11}
    for k, v in expected.items():
        assert abs(e[k] / v - 1) < 0.01, k


def test_raw_geometry_matches_table5():
    peaks, dips = features(F, response(F, K_RAW, losses=False))
    assert abs(min(dips, key=lambda d: abs(d - 466.2)) - 466.2) < 5      # f1
    assert abs(min(peaks, key=lambda p: abs(p - 1276.5)) - 1276.5) < 5   # f2
    assert abs(min(dips, key=lambda d: abs(d - 2713.5)) - 2713.5) < 10   # f3
    assert abs(min(peaks, key=lambda p: abs(p - 3855.0)) - 3855.0) < 15  # f4


def test_calibrated_main_resonance():
    peaks, dips = features(F, response(F, K_TABLE3))
    assert abs(peaks[0] - 893.4) < 3
    assert abs(dips[0] - 383.3) < 3
