"""
Unit Tests for Formal Exact Statistical Testing of RTI Blackspots (Section S3)
Tests:
1. [1, 1, 1] -> p = 1.0
2. [0, 0, 6] -> p = 2 / 729
3. Comprehensive N = 3..8 composition & brute force invariance tests
4. Garwood exact Poisson 95% confidence intervals
5. Handling of zero counts, missing years, and N < 3 cases
"""

import math
import pytest
from backend.rti_exact_test import (
    exact_multinomial_trend_test,
    exact_binomial_trend_test,
    exact_poisson_ci_garwood,
    benjamini_hochberg,
    bonferroni
)

def test_exact_multinomial_1_1_1():
    res = exact_multinomial_trend_test([1, 1, 1])
    assert res["status"] == "Testable"
    assert res["n_total"] == 3
    assert res["t_obs"] == 3.0
    assert res["e_null"] == 3.0
    assert math.isclose(res["p_value"], 1.0, abs_tol=1e-6)
    assert res["direction"] == "No change"

def test_exact_multinomial_0_0_6():
    res = exact_multinomial_trend_test([0, 0, 6])
    assert res["status"] == "Testable"
    assert res["n_total"] == 6
    assert res["t_obs"] == 12.0
    assert res["e_null"] == 6.0
    # True theoretical value: P(0,0,6) + P(6,0,0) = 2 * (1/3)^6 = 2 / 729 = 0.00274348
    expected_p = 2.0 / (3.0 ** 6)
    assert math.isclose(res["p_value"], expected_p, rel_tol=1e-5)
    assert res["direction"] == "Increase"

def test_exact_multinomial_n3_to_n8_brute_force():
    # Verify exact analytical properties for N = 3, 4, 5, 6, 7, 8
    for n in range(3, 9):
        # 1. Extreme case [0, 0, N] (pure monotonic increase)
        res_inc = exact_multinomial_trend_test([0, 0, n])
        assert res_inc["direction"] == "Increase"
        expected_inc = 2.0 / (3.0 ** n)
        assert math.isclose(res_inc["p_value"], expected_inc, rel_tol=1e-5)
        
        # 2. Extreme case [N, 0, 0] (pure monotonic decrease)
        res_dec = exact_multinomial_trend_test([n, 0, 0])
        assert res_dec["direction"] == "Decrease"
        assert math.isclose(res_dec["p_value"], expected_inc, rel_tol=1e-5)
        
        # 3. Flat case for multiples of 3
        if n % 3 == 0:
            k = n // 3
            res_flat = exact_multinomial_trend_test([k, k, k])
            assert res_flat["direction"] == "No change"
            assert math.isclose(res_flat["p_value"], 1.0, abs_tol=1e-6)

def test_garwood_poisson_ci():
    # Count = 0
    low0, up0 = exact_poisson_ci_garwood(0)
    assert low0 == 0.0
    assert math.isclose(up0, 3.689, abs_tol=0.01)
    
    # Count = 10
    low10, up10 = exact_poisson_ci_garwood(10)
    assert math.isclose(low10, 4.795, abs_tol=0.01)
    assert math.isclose(up10, 18.390, abs_tol=0.01)

def test_few_events_and_missing_years():
    # N < 3
    res_few = exact_multinomial_trend_test([1, 0, 1])
    assert res_few["status"] == "Too few events"
    assert res_few["p_value"] is None
    
    # Missing year
    res_nan = exact_multinomial_trend_test([2, None, 3])
    assert res_nan["status"] == "Not testable (missing year)"
    assert res_nan["p_value"] is None

def test_multiple_testing_correction():
    raw_p = [0.001, 0.008, 0.045, 0.12, 0.45]
    bh_sig = benjamini_hochberg(raw_p, q=0.10)
    bonf_sig = bonferroni(raw_p, alpha=0.05)
    
    assert bh_sig[0] is True
    assert bh_sig[1] is True
    assert bonf_sig[0] is True
    assert bonf_sig[4] is False
