"""
RoadSafe — Section S3 RTI Black Spot Trend Engine
Processes data/india_rti_blackspots_nh52.csv for 47 Maharashtra Highway Police black spots.
Implements:
1. Exact multinomial test for trend statistic T = sum(t_i * x_i) conditional on N.
2. Outcome families: Fatalities and Accidents (Fatal+Grievous) evaluated separately.
3. Dual exposure sensitivity analysis: Variant A (Equal 3-year) vs Variant B (2023-2024 baseline).
4. Benjamini-Hochberg (FDR q=0.10) and Bonferroni corrections across testable sites.
5. Garwood exact Poisson 95% confidence intervals per site, per district, and overall.
6. Regenerates data/india_rti_blackspots.geojson and results/trend_methodology.md.
"""

import json
import math
import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rti_exact_test import (
    exact_multinomial_trend_test,
    exact_binomial_trend_test,
    exact_poisson_ci_garwood,
    benjamini_hochberg,
    bonferroni
)

ROOT = Path(__file__).resolve().parent.parent

def determine_descriptive_pattern(counts):
    x0, x1, x2 = counts
    if x0 < x1 < x2:
        return "Monotonically Increasing"
    elif x0 > x1 > x2:
        return "Monotonically Decreasing"
    elif x0 == x1 == x2:
        return "Flat"
    elif (x1 > x0 and x1 > x2):
        return "Peaked in 2024"
    elif (x1 < x0 and x1 < x2):
        return "Dip in 2024"
    else:
        return "Fluctuating"

def main():
    csv_path = ROOT / "data" / "india_rti_blackspots_nh52.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing RTI dataset: {csv_path}")
        
    df = pd.read_csv(csv_path)
    total_sites = len(df)
    print(f"Loaded RTI Blackspots: {total_sites} surveyed sites along NH-52")
    
    # 1. Evaluate Site-Level Trends
    # Variant A (Equal 3-year exposure: [1/3, 1/3, 1/3])
    # Variant B (2023-2024 baseline: [0.5, 0.5])
    
    site_records = []
    
    fat_p_vals_varA = []
    fat_testable_indices_varA = []
    
    acc_p_vals_varA = []
    acc_testable_indices_varA = []
    
    fat_p_vals_varB = []
    fat_testable_indices_varB = []
    
    acc_p_vals_varB = []
    acc_testable_indices_varB = []
    
    for idx, row in df.iterrows():
        f_counts = [row["fatalities_2023"], row["fatalities_2024"], row["fatalities_2025"]]
        a_counts = [row["accidents_2023"], row["accidents_2024"], row["accidents_2025"]]
        
        # Variant A tests
        res_fat_a = exact_multinomial_trend_test(f_counts, [1/3, 1/3, 1/3])
        res_acc_a = exact_multinomial_trend_test(a_counts, [1/3, 1/3, 1/3])
        
        # Variant B tests
        res_fat_b = exact_binomial_trend_test(f_counts, [0.5, 0.5])
        res_acc_b = exact_binomial_trend_test(a_counts, [0.5, 0.5])
        
        # Garwood CI for 3-year total fatalities
        n_fat_3yr = sum(f_counts)
        ci_low, ci_high = exact_poisson_ci_garwood(n_fat_3yr)
        
        # Persistently elevated: >= 2 fatalities every year
        persistently_elevated = bool(f_counts[0] >= 2 and f_counts[1] >= 2 and f_counts[2] >= 2)
        desc_pattern = determine_descriptive_pattern(f_counts)
        
        record = {
            "sno": int(row["sno"]),
            "state": row["state"],
            "district": row["district"].strip().upper(),
            "police_station": row["police_station"].strip(),
            "nh_no": row["nh_no"],
            "start_lat": float(row["start_lat"]),
            "start_lon": float(row["start_lon"]),
            "end_lat": float(row["end_lat"]),
            "end_lon": float(row["end_lon"]),
            "fatalities_2023": int(f_counts[0]),
            "fatalities_2024": int(f_counts[1]),
            "fatalities_2025": int(f_counts[2]),
            "fatalities_total": int(n_fat_3yr),
            "fatalities_poisson_ci_95": [ci_low, ci_high],
            "accidents_2023": int(a_counts[0]),
            "accidents_2024": int(a_counts[1]),
            "accidents_2025": int(a_counts[2]),
            "accidents_total": int(sum(a_counts)),
            "persistently_elevated": persistently_elevated,
            "descriptive_pattern": desc_pattern,
            "res_fat_a": res_fat_a,
            "res_acc_a": res_acc_a,
            "res_fat_b": res_fat_b,
            "res_acc_b": res_acc_b,
        }
        site_records.append(record)
        
        if res_fat_a["status"] == "Testable":
            fat_p_vals_varA.append(res_fat_a["p_value"])
            fat_testable_indices_varA.append(idx)
        if res_acc_a["status"] == "Testable":
            acc_p_vals_varA.append(res_acc_a["p_value"])
            acc_testable_indices_varA.append(idx)
            
        if res_fat_b["status"] == "Testable":
            fat_p_vals_varB.append(res_fat_b["p_value"])
            fat_testable_indices_varB.append(idx)
        if res_acc_b["status"] == "Testable":
            acc_p_vals_varB.append(res_acc_b["p_value"])
            acc_testable_indices_varB.append(idx)

    # 2. Apply Multiple Testing Corrections
    # Fatalities Variant A
    fat_fdr_mask_a = benjamini_hochberg(fat_p_vals_varA, q=0.10)
    fat_bonf_mask_a = bonferroni(fat_p_vals_varA, alpha=0.05)
    
    # Accidents Variant A
    acc_fdr_mask_a = benjamini_hochberg(acc_p_vals_varA, q=0.10)
    acc_bonf_mask_a = bonferroni(acc_p_vals_varA, alpha=0.05)
    
    # Fatalities Variant B
    fat_fdr_mask_b = benjamini_hochberg(fat_p_vals_varB, q=0.10)
    fat_bonf_mask_b = bonferroni(fat_p_vals_varB, alpha=0.05)
    
    # Accidents Variant B
    acc_fdr_mask_b = benjamini_hochberg(acc_p_vals_varB, q=0.10)
    acc_bonf_mask_b = bonferroni(acc_p_vals_varB, alpha=0.05)
    
    # Assign finalized labels
    def assign_label(res, is_sig):
        if res["status"] != "Testable":
            return res["status"]
        if is_sig:
            if res["direction"] == "Increase":
                return "Detectable increase"
            elif res["direction"] == "Decrease":
                return "Detectable decrease"
            else:
                return "No detectable change"
        else:
            return "No detectable change"

    for i, orig_idx in enumerate(fat_testable_indices_varA):
        site_records[orig_idx]["fat_fdr_sig_a"] = fat_fdr_mask_a[i]
        site_records[orig_idx]["fat_bonf_sig_a"] = fat_bonf_mask_a[i]
        
    for i, orig_idx in enumerate(acc_testable_indices_varA):
        site_records[orig_idx]["acc_fdr_sig_a"] = acc_fdr_mask_a[i]
        site_records[orig_idx]["acc_bonf_sig_a"] = acc_bonf_mask_a[i]
        
    for i, orig_idx in enumerate(fat_testable_indices_varB):
        site_records[orig_idx]["fat_fdr_sig_b"] = fat_fdr_mask_b[i]
        site_records[orig_idx]["fat_bonf_sig_b"] = fat_bonf_mask_b[i]
        
    for i, orig_idx in enumerate(acc_testable_indices_varB):
        site_records[orig_idx]["acc_fdr_sig_b"] = acc_fdr_mask_b[i]
        site_records[orig_idx]["acc_bonf_sig_b"] = acc_bonf_mask_b[i]

    for rec in site_records:
        rec["label_fat_a"] = assign_label(rec["res_fat_a"], rec.get("fat_fdr_sig_a", False))
        rec["label_acc_a"] = assign_label(rec["res_acc_a"], rec.get("acc_fdr_sig_a", False))
        rec["label_fat_b"] = assign_label(rec["res_fat_b"], rec.get("fat_fdr_sig_b", False))
        rec["label_acc_b"] = assign_label(rec["res_acc_b"], rec.get("acc_fdr_sig_b", False))

    # Print summary counts
    print("\n--- STATISTICAL TESTING COUNTS (47 SITES) ---")
    print(f"Fatalities Variant A (3-Year Equal Exposure):")
    print(f"  Testable Sites (N >= 3): {len(fat_testable_indices_varA)} / 47")
    print(f"  Raw Significant (p < 0.05): {sum(p < 0.05 for p in fat_p_vals_varA)}")
    print(f"  FDR Significant (q = 0.10): {sum(fat_fdr_mask_a)}")
    print(f"  Bonferroni Significant (alpha = 0.05): {sum(fat_bonf_mask_a)}")
    print(f"  Final Labels: {pd.Series([r['label_fat_a'] for r in site_records]).value_counts().to_dict()}")
    
    print(f"\nAccidents Variant A (3-Year Equal Exposure):")
    print(f"  Testable Sites (N >= 3): {len(acc_testable_indices_varA)} / 47")
    print(f"  Raw Significant (p < 0.05): {sum(p < 0.05 for p in acc_p_vals_varA)}")
    print(f"  FDR Significant (q = 0.10): {sum(acc_fdr_mask_a)}")
    print(f"  Bonferroni Significant (alpha = 0.05): {sum(acc_bonf_mask_a)}")
    print(f"  Final Labels: {pd.Series([r['label_acc_a'] for r in site_records]).value_counts().to_dict()}")

    # 3. District & Aggregate Pooled Tests
    districts = sorted(list(set(r["district"] for r in site_records)))
    district_summaries = []
    
    for dist in districts:
        d_recs = [r for r in site_records if r["district"] == dist]
        f_pool = [
            sum(r["fatalities_2023"] for r in d_recs),
            sum(r["fatalities_2024"] for r in d_recs),
            sum(r["fatalities_2025"] for r in d_recs),
        ]
        a_pool = [
            sum(r["accidents_2023"] for r in d_recs),
            sum(r["accidents_2024"] for r in d_recs),
            sum(r["accidents_2025"] for r in d_recs),
        ]
        
        test_f = exact_multinomial_trend_test(f_pool, [1/3, 1/3, 1/3])
        test_a = exact_multinomial_trend_test(a_pool, [1/3, 1/3, 1/3])
        ci_f_low, ci_f_high = exact_poisson_ci_garwood(sum(f_pool))
        
        district_summaries.append({
            "district": dist,
            "sites_count": len(d_recs),
            "fatalities_pool": f_pool,
            "fatalities_total": sum(f_pool),
            "fatalities_poisson_ci_95": [ci_f_low, ci_f_high],
            "fatalities_p_value": test_f["p_value"],
            "fatalities_direction": test_f["direction"],
            "accidents_pool": a_pool,
            "accidents_total": sum(a_pool),
            "accidents_p_value": test_a["p_value"],
            "accidents_direction": test_a["direction"]
        })
        
    # Aggregate overall
    agg_f_pool = [
        sum(r["fatalities_2023"] for r in site_records),
        sum(r["fatalities_2024"] for r in site_records),
        sum(r["fatalities_2025"] for r in site_records),
    ]
    agg_a_pool = [
        sum(r["accidents_2023"] for r in site_records),
        sum(r["accidents_2024"] for r in site_records),
        sum(r["accidents_2025"] for r in site_records),
    ]
    agg_test_f = exact_multinomial_trend_test(agg_f_pool, [1/3, 1/3, 1/3])
    agg_test_a = exact_multinomial_trend_test(agg_a_pool, [1/3, 1/3, 1/3])
    agg_ci_low, agg_ci_high = exact_poisson_ci_garwood(sum(agg_f_pool))
    
    print("\n--- POOLED AGGREGATE RESULTS ---")
    print(f"Overall Fatalities: {agg_f_pool} (Total: {sum(agg_f_pool)}, 95% CI: [{agg_ci_low}, {agg_ci_high}])")
    print(f"  Exact Trend p-value: {agg_test_f['p_value']:.6f} ({agg_test_f['direction']})")
    print(f"Overall Accidents: {agg_a_pool} (Total: {sum(agg_a_pool)})")
    print(f"  Exact Trend p-value: {agg_test_a['p_value']:.6f} ({agg_test_a['direction']})")

    # 4. Generate GeoJSON
    geojson_features = []
    for r in site_records:
        feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [r["start_lon"], r["start_lat"]]
            },
            "properties": {
                "sno": r["sno"],
                "site_id": r["sno"],
                "state": r["state"],
                "district": r["district"],
                "police_station": r["police_station"],
                "nh_no": r["nh_no"],
                "total_fatalities_3yr": r["fatalities_total"],
                "total_accidents_3yr": r["accidents_total"],
                "fatalities_2023": r["fatalities_2023"],
                "fatalities_2024": r["fatalities_2024"],
                "fatalities_2025": r["fatalities_2025"],
                "fatalities_total": r["fatalities_total"],
                "fatalities_poisson_ci_95": r["fatalities_poisson_ci_95"],
                "fatalities_trend_label": r["label_fat_a"],
                "fatalities_p_value": r["res_fat_a"]["p_value"],
                "accidents_2023": r["accidents_2023"],
                "accidents_2024": r["accidents_2024"],
                "accidents_2025": r["accidents_2025"],
                "accidents_total": r["accidents_total"],
                "accidents_trend_label": r["label_acc_a"],
                "accidents_p_value": r["res_acc_a"]["p_value"],
                "fatalities_trend_label_variant_b": r["label_fat_b"],
                "accidents_trend_label_variant_b": r["label_acc_b"],
                "descriptive_pattern": r["descriptive_pattern"],
                "persistently_elevated": r["persistently_elevated"],
                "trend_label": r["label_fat_a"],
                "trend_classification": r["label_fat_a"],
                "persistent_high_risk": r["persistently_elevated"],
                "provisional_status": "PROVISIONAL (Unverified 2025 Exposure Cutoff)"
            }
        }
        geojson_features.append(feat)
        
    geojson_path = ROOT / "data" / "india_rti_blackspots.geojson"
    with open(geojson_path, "w", encoding="utf-8") as f:
        json.dump({
            "type": "FeatureCollection",
            "metadata": {
                "provenance": "Maharashtra Highway Police RTI Response (2023-2025)",
                "total_sites": len(geojson_features),
                "evaluation_engine": "Exact Multinomial Trend Test (Benjamini-Hochberg FDR q=0.10)",
                "provisional_warning": "Counts only; no traffic exposure denominators; regression to the mean present."
            },
            "features": geojson_features
        }, f, indent=2)
    print(f"\nSaved GeoJSON: {geojson_path} ({len(geojson_features)} features)")

    # 5. Generate results/trend_methodology.md
    methodology_path = ROOT / "results" / "trend_methodology.md"
    methodology_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(methodology_path, "w", encoding="utf-8") as f:
        f.write("# Formal Statistical Methodology: NH-52 RTI Black Spot Tracking\n\n")
        f.write("**Data Source:** Official Maharashtra Highway Police RTI Disclosure (47 Monitored Black Spots on NH-52, 2023–2025).\n")
        f.write("**Statistical Framework:** Conditional Multinomial Exact Trend Testing and Poisson Confidence Intervals.\n\n")
        
        f.write("## 1. Non-Negotiable Methodological Principles & Caveats\n\n")
        f.write("1. **Counts Only (No Traffic Exposure Denominators):** The RTI response provides raw annual incident counts without accompanying traffic volume data (Annual Average Daily Traffic / AADT). Apparent trends may reflect vehicle flow changes rather than localized safety shifts.\n")
        f.write("2. **Regression to the Mean (RTM):** Because black spots were designated *specifically because they exhibited elevated crash counts historically*, subsequent count decreases naturally reflect regression toward the spatial mean rather than confirmed engineering interventions.\n")
        f.write("3. **Non-Independence of Outcomes:** Fatalities occur within collisions; multiple fatalities frequently originate from a single high-consequence collision. Accidents and fatalities are evaluated as distinct outcome families.\n")
        f.write("4. **Association vs Causation:** Statistical tests identify whether temporal count trajectories deviate from a constant Poisson rate. They establish observational association, never physical or administrative causation.\n")
        f.write("5. **Provisional Nature:** Lacking certified daily cutoffs for the 2025 disclosure period, results are designated as **PROVISIONAL**.\n\n")
        
        f.write("## 2. Mathematical Formulation\n\n")
        f.write(r"For each site with annual event vector $y = (x_{2023}, x_{2024}, x_{2025})$ and total $N = \sum x_i$:" + "\n\n")
        f.write(r"- **Null Hypothesis:** Conditional on $N$, events follow $y \sim \text{Multinomial}(N, p)$, where $p_i = d_i / \sum d$ represents exposure days." + "\n")
        f.write(r"- **Linear Trend Statistic:** $T = \sum_{i=0}^2 t_i x_i = x_{2024} + 2 x_{2025}$, with weights $t = (0, 1, 2)$." + "\n")
        f.write(r"- **Null Expectation:** $E_{H_0}[T] = N(p_1 + 2 p_2)$." + "\n")
        f.write(r"- **Exact Two-Sided $p$-Value:** Evaluated by complete combinatorial enumeration of all compositions of $N$ into 3 non-negative integer parts:" + "\n")
        f.write(r"  $$p = P_{H_0}(|T - E_{H_0}[T]| \ge |T_{\text{obs}} - E_{H_0}[T]|) = \sum_{c: |T_c - E| \ge |T_{\text{obs}} - E|} \frac{N!}{c_0! c_1! c_2!} p_0^{c_0} p_1^{c_1} p_2^{c_2}$$" + "\n")
        f.write(r"- **Multiple Testing Control:** Benjamini-Hochberg procedure controls False Discovery Rate at $q = 0.10$ within each outcome family across all testable sites ($N \ge 3$)." + "\n")
        f.write(r"- **Exact Poisson (Garwood) Confidence Intervals:** Exact 95% confidence intervals for 3-year event totals are derived from the Chi-square distribution:" + "\n")
        f.write(r"  $$\left(\frac{1}{2} \chi^2_{2N, 0.025}, \; \frac{1}{2} \chi^2_{2(N+1), 0.975}\right)$$" + "\n\n")
        
        f.write("## 3. Sensitivity Analysis: Exposure Variants\n\n")
        f.write("| Outcome Family | Evaluation Variant | Total Sites | Testable ($N \\ge 3$) | Raw $p < 0.05$ | FDR Significant ($q=0.10$) | Bonferroni Significant |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(f"| **Fatalities** | **Variant A** (Equal 3-Year Exposure) | 47 | {len(fat_testable_indices_varA)} | {sum(p < 0.05 for p in fat_p_vals_varA)} | **{sum(fat_fdr_mask_a)}** | {sum(fat_bonf_mask_a)} |\n")
        f.write(f"| **Fatalities** | **Variant B** (2023–2024 Baseline Only) | 47 | {len(fat_testable_indices_varB)} | {sum(p < 0.05 for p in fat_p_vals_varB)} | **{sum(fat_fdr_mask_b)}** | {sum(fat_bonf_mask_b)} |\n")
        f.write(f"| **Accidents** | **Variant A** (Equal 3-Year Exposure) | 47 | {len(acc_testable_indices_varA)} | {sum(p < 0.05 for p in acc_p_vals_varA)} | **{sum(acc_fdr_mask_a)}** | {sum(acc_bonf_mask_a)} |\n")
        f.write(f"| **Accidents** | **Variant B** (2023–2024 Baseline Only) | 47 | {len(acc_testable_indices_varB)} | {sum(p < 0.05 for p in acc_p_vals_varB)} | **{sum(acc_fdr_mask_b)}** | {sum(acc_bonf_mask_b)} |\n\n")
        
        f.write("## 4. District-Level Pooled Results\n\n")
        f.write("| District | Sites | 3-Year Fatalities (2023, 2024, 2025) | Total Fatalities [95% Garwood CI] | Fatalities Trend $p$-Value | Total Accidents (2023, 2024, 2025) | Accidents Trend $p$-Value |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for ds in district_summaries:
            ci_str = f"[{ds['fatalities_poisson_ci_95'][0]}, {ds['fatalities_poisson_ci_95'][1]}]"
            f.write(f"| **{ds['district']}** | {ds['sites_count']} | ({ds['fatalities_pool'][0]}, {ds['fatalities_pool'][1]}, {ds['fatalities_pool'][2]}) | {ds['fatalities_total']} {ci_str} | {ds['fatalities_p_value']:.4f} ({ds['fatalities_direction']}) | ({ds['accidents_pool'][0]}, {ds['accidents_pool'][1]}, {ds['accidents_pool'][2]}) | {ds['accidents_p_value']:.4f} ({ds['accidents_direction']}) |\n")
        f.write(f"| **ALL DISTRICTS POOLED** | **47** | **({agg_f_pool[0]}, {agg_f_pool[1]}, {agg_f_pool[2]})** | **{sum(agg_f_pool)} [{agg_ci_low}, {agg_ci_high}]** | **{agg_test_f['p_value']:.4f} ({agg_test_f['direction']})** | **({agg_a_pool[0]}, {agg_a_pool[1]}, {agg_a_pool[2]})** | **{agg_test_a['p_value']:.4f} ({agg_test_a['direction']})** |\n\n")
        
        f.write("## 5. Site Classification Criteria\n\n")
        f.write(r"- **Detectable increase / decrease:** $N \ge 3$ and statistically significant under Benjamini-Hochberg FDR $q = 0.10$." + "\n")
        f.write(r"- **No detectable change:** $N \ge 3$ and not statistically distinguishable from constant rate under FDR $q = 0.10$." + "\n")
        f.write(r"- **Too few events:** $N < 3$ (insufficient power for exact test)." + "\n")
        f.write(r"- **Persistently elevated:** Descriptive flag indicating $\ge 2$ fatalities in every observed year (2023, 2024, and 2025). Purely descriptive; not a hypothesis test label." + "\n")

    print(f"Saved methodology: {methodology_path}")

if __name__ == "__main__":
    main()
