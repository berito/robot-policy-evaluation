"""Statistics used for every reported result: Wilson intervals for success rates, exact McNemar tests for comparing
two settings evaluated on the same episodes.

Standard library only (Python 3.8+), so every environment can use it, including the LIBERO one.
"""

import math

Z95 = 1.959963984540054  # two-sided 95% normal quantile


def wilson(k, n, z=Z95):
    """95% Wilson score interval for k successes out of n; (nan, nan) when n == 0."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired outcomes.

    a, b: dicts {episode key: success (bool)}; only keys present in both are compared.
    Returns (only_a, only_b, p): episodes that only a solved, episodes that only b solved, and the p-value.
    """
    keys = set(a) & set(b)
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)
