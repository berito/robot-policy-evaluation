"""Wilson 95% intervals and the exact McNemar test used for every reported result."""

import math

import pytest

from robot_policy_eval import lerobot_runs, stats
from robot_policy_eval.libero import summary


def test_wilson_known_values():
    # 92/150 is the Diffusion Policy PushT result reported as 53.3% to 68.8%.
    lo, hi = stats.wilson(92, 150)
    assert round(lo, 3) == 0.533 and round(hi, 3) == 0.688
    # 16/20: the OpenVLA LIBERO check, reported as 58% to 92%.
    lo, hi = stats.wilson(16, 20)
    assert round(lo, 2) == 0.58 and round(hi, 2) == 0.92


def test_wilson_edges():
    lo, hi = stats.wilson(0, 10)
    assert lo == pytest.approx(0.0) and 0.0 < hi < 0.35
    lo, hi = stats.wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.65 < lo < 1.0
    assert all(math.isnan(x) for x in stats.wilson(0, 0))


def test_one_implementation_everywhere():
    assert lerobot_runs.wilson is stats.wilson and summary.wilson is stats.wilson


def test_mcnemar_known_values():
    a = {i: True for i in range(10)}
    # 5 discordant episodes, all won by a: p = 2 * (1/2)^5
    b = {i: i >= 5 for i in range(10)}
    assert stats.mcnemar_exact(a, b) == (5, 0, pytest.approx(0.0625))
    # 9 vs 1 discordant: p = 2 * (1 + 10) / 2^10
    a = {i: i < 9 for i in range(10)}
    b = {i: i == 9 for i in range(10)}
    assert stats.mcnemar_exact(a, b) == (9, 1, pytest.approx(22 / 1024))


def test_mcnemar_no_discordant_and_unshared_keys():
    a = {1: True, 2: False, 3: True}
    b = {1: True, 2: False, 4: False}  # key 3 and 4 are not shared and must be ignored
    assert stats.mcnemar_exact(a, b) == (0, 0, 1.0)
