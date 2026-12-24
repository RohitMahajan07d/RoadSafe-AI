"""
Formal Statistical Testing Engine for RoadSafe RTI Blackspot Tracker (Section S3)

Implements:
1. Exact two-sided multinomial test for linear trend statistic T = sum(t_i * x_i)
   under conditional Poisson / Multinomial(N, p).
2. Exact Poisson (Garwood) 95% confidence intervals for 3-year event totals.
3. Multiple testing corrections: Benjamini-Hochberg (FDR q=0.10) and Bonferroni.
4. Two-year baseline binomial exact test for sensitivity analysis (Variant B: 2023-2024).
"""

import math
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from scipy.stats import chi2

def exact_multinomial_trend_test(
    counts: List[int],
    prob: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Computes exact two-sided p-value for trend statistic T = sum(t_i * x_i), t = (0, 1, 2)
    conditional on N = sum(x_i) under H0: y ~ Multinomial(N, p).
    
    Returns:
    {
        "n_total": int,
        "t_obs": float,
        "e_null": float,
        "p_value": Optional[float],
        "status": str,  # "Testable", "Too few events", "Not testable (missing year)"
        "direction": str  # "Increase", "Decrease", "No change"
    }
    """
    if any(c is None or (isinstance(c, float) and math.isnan(c)) for c in counts):
        return {
            "n_total": None,
            "t_obs": None,
            "e_null": None,
            "p_value": None,
            "status": "Not testable (missing year)",
            "direction": "Unknown"
        }
        
    counts = [int(c) for c in counts]
    if len(counts) != 3:
        raise ValueError("Exact trend test requires exactly 3 annual observation counts.")
        
    n_total = sum(counts)
    if n_total < 3:
        return {
            "n_total": n_total,
            "t_obs": float(counts[1] + 2 * counts[2]),
            "e_null": None,
            "p_value": None,
            "status": "Too few events",
            "direction": "Indeterminate"
        }
        
    if prob is None:
        prob = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    else:
        s = sum(prob)
        prob = [p / s for p in prob]
        
    t_obs = float(counts[1] + 2 * counts[2])
    e_null = float(n_total * (prob[1] + 2.0 * prob[2]))
    delta_obs = abs(t_obs - e_null)
    
    # Enumerate all compositions (c0, c1, c2) such that c0 + c1 + c2 = N
    # P(c) = (N! / (c0! c1! c2!)) * p0^c0 * p1^c1 * p2^c2
    # Use log-gamma for numerical stability
    lgamma_n = math.lgamma(n_total + 1)
    log_probs = [math.log(p) if p > 0 else -1e9 for p in prob]
    
    p_value = 0.0
    tol = 1e-12
    
    for c2 in range(n_total + 1):
        for c1 in range(n_total - c2 + 1):
            c0 = n_total - c1 - c2
            t_comp = float(c1 + 2 * c2)
            delta_comp = abs(t_comp - e_null)
            
            if delta_comp >= delta_obs - tol:
                log_p_comp = (
                    lgamma_n
                    - (math.lgamma(c0 + 1) + math.lgamma(c1 + 1) + math.lgamma(c2 + 1))
                    + c0 * log_probs[0]
                    + c1 * log_probs[1]
                    + c2 * log_probs[2]
                )
                p_value += math.exp(log_p_comp)
                
    p_value = min(1.0, max(0.0, p_value))
    
    direction = "No change"
    if t_obs > e_null:
        direction = "Increase"
    elif t_obs < e_null:
        direction = "Decrease"
        
    return {
        "n_total": n_total,
        "t_obs": t_obs,
        "e_null": round(e_null, 4),
        "p_value": p_value,
        "status": "Testable",
        "direction": direction
    }

def exact_binomial_trend_test(
    counts: List[int],
    prob: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Two-year sensitivity test (Variant B: 2023 vs 2024).
    Conditional on N = x0 + x1, x1 ~ Binomial(N, p1).
    """
    if any(c is None or (isinstance(c, float) and math.isnan(c)) for c in counts[:2]):
        return {"status": "Not testable (missing year)", "p_value": None}
    x0, x1 = int(counts[0]), int(counts[1])
    n = x0 + x1
    if n < 3:
        return {"status": "Too few events", "p_value": None, "n_total": n}
    if prob is None:
        p1 = 0.5
    else:
        p1 = prob[1] / (prob[0] + prob[1])
        
    from scipy.stats import binomtest
    res = binomtest(x1, n, p1, alternative="two-sided")
    direction = "Increase" if x1 > n * p1 else ("Decrease" if x1 < n * p1 else "No change")
    return {
        "n_total": n,
        "t_obs": float(x1),
        "e_null": round(n * p1, 4),
        "p_value": round(res.pvalue, 6),
        "status": "Testable",
        "direction": direction
    }

def exact_poisson_ci_garwood(count: int, alpha: float = 0.05) -> Tuple[float, float]:
    """
    Computes exact Poisson (Garwood) confidence interval for an observed event count.
    Lower = 0.5 * chi2(2*N, alpha/2)
    Upper = 0.5 * chi2(2*(N+1), 1 - alpha/2)
    """
    if count < 0:
        raise ValueError("Count must be non-negative.")
    if count == 0:
        lower = 0.0
        upper = 0.5 * chi2.ppf(1.0 - alpha / 2.0, 2)
    else:
        lower = 0.5 * chi2.ppf(alpha / 2.0, 2 * count)
        upper = 0.5 * chi2.ppf(1.0 - alpha / 2.0, 2 * (count + 1))
    return round(float(lower), 3), round(float(upper), 3)

def benjamini_hochberg(p_values: List[float], q: float = 0.10) -> List[bool]:
    """
    Benjamini-Hochberg procedure controlling False Discovery Rate (FDR) at level q.
    Returns boolean mask of significant discoveries.
    """
    m = len(p_values)
    if m == 0:
        return []
        
    # Track original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    significant = [False] * m
    
    max_k = -1
    for k_idx, (orig_idx, p_val) in enumerate(indexed, 1):
        threshold = (k_idx / m) * q
        if p_val <= threshold:
            max_k = k_idx
            
    if max_k != -1:
        for k_idx in range(max_k):
            orig_idx = indexed[k_idx][0]
            significant[orig_idx] = True
            
    return significant

def bonferroni(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Bonferroni family-wise error rate control at level alpha.
    """
    m = len(p_values)
    if m == 0:
        return []
    threshold = alpha / m
    return [p <= threshold for p in p_values]
