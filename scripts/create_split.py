"""
Generates data/splits/states.json with a fixed seed.
Enforces:
1. TEST (9 states) is strictly disjoint from the 9 burned states (AZ, GA, KY, MI, MS, NM, PA, VT, WY).
2. TEST spans >= 3 US Census regions.
3. CAL (8 states).
4. FIT (32 states, including the burned states as ordinary development states).
Records row counts and SHA256 in docs/split_protocol.md.
"""

import hashlib
import json
import random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CENSUS_REGIONS = {
    "Northeast": ["CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"],
    "Midwest": ["IL", "IN", "MI", "OH", "WI", "IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South": ["DE", "FL", "GA", "MD", "NC", "SC", "VA", "WV", "DC", "AL", "KY", "MS", "TN", "AR", "LA", "OK", "TX"],
    "West": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY", "CA", "OR", "WA"]
}

STATE_TO_REGION = {}
for region, states in CENSUS_REGIONS.items():
    for s in states:
        STATE_TO_REGION[s] = region

BURNED = sorted(["AZ", "GA", "KY", "MI", "MS", "NM", "PA", "VT", "WY"])
SEED = 20261028

def main():
    splits_dir = ROOT / "data" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all unique states from sample dataset
    sample_csv = ROOT / "data" / "us_accidents_sample.csv"
    if sample_csv.exists():
        df_sample = pd.read_csv(sample_csv, usecols=["State", "Severity"])
        all_states = sorted(df_sample["State"].dropna().unique().tolist())
    else:
        all_states = sorted([s for states in CENSUS_REGIONS.values() for s in states if s not in ["AK", "HI"]])
        df_sample = None
        
    non_burned = [s for s in all_states if s not in BURNED]
    
    rng = random.Random(SEED)
    shuffled_non_burned = list(non_burned)
    rng.shuffle(shuffled_non_burned)
    
    # Pick 9 test states spanning >= 3 census regions
    test_states = sorted(shuffled_non_burned[:9])
    test_regions = set(STATE_TO_REGION.get(s, "Unknown") for s in test_states)
    assert len(test_regions) >= 3, f"TEST must span >= 3 regions, got {test_regions}"
    assert set(test_states).isdisjoint(set(BURNED)), "TEST must be disjoint from BURNED states"
    
    # Pick 8 CAL states from the remaining non-burned states
    cal_states = sorted(shuffled_non_burned[9:17])
    
    # FIT is the rest: remaining non-burned + burned development states
    remaining_non_burned = shuffled_non_burned[17:]
    fit_states = sorted(remaining_non_burned + BURNED)
    
    assert len(test_states) == 9
    assert len(cal_states) == 8
    assert len(fit_states) == len(all_states) - 9 - 8
    assert set(test_states).isdisjoint(set(cal_states))
    assert set(test_states).isdisjoint(set(fit_states))
    assert set(cal_states).isdisjoint(set(fit_states))
    assert sorted(test_states + cal_states + fit_states) == sorted(all_states)
    
    payload = {
        "seed": SEED,
        "total_states": len(all_states),
        "burned_states": BURNED,
        "test_states": test_states,
        "test_regions": sorted(list(test_regions)),
        "cal_states": cal_states,
        "fit_states": fit_states,
    }
    
    json_path = splits_dir / "states.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        
    sha256_hash = hashlib.sha256(json_path.read_bytes()).hexdigest()
    
    # Compute row counts if sample df is available
    counts = {}
    if df_sample is not None:
        counts["total_rows"] = len(df_sample)
        counts["test_rows"] = int(df_sample["State"].isin(test_states).sum())
        counts["cal_rows"] = int(df_sample["State"].isin(cal_states).sum())
        counts["fit_rows"] = int(df_sample["State"].isin(fit_states).sum())
        counts["burned_rows"] = int(df_sample["State"].isin(BURNED).sum())
    
    # Write docs/split_protocol.md
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    protocol_md = docs_dir / "split_protocol.md"
    with open(protocol_md, "w", encoding="utf-8") as f:
        f.write("# RoadSafe Experimental Split Protocol\n\n")
        f.write("## 1. Split Freeze Specification (Section S0)\n\n")
        f.write(f"- **Random Seed:** `{SEED}`\n")
        f.write(f"- **Split File:** `data/splits/states.json`\n")
        f.write(f"- **File SHA256:** `{sha256_hash}`\n\n")
        
        f.write("## 2. Partition Summary\n\n")
        f.write("| Split | State Count | States | Census Regions | Row Count (Sample) | Share |\n")
        f.write("| :--- | :---: | :--- | :--- | :---: | :---: |\n")
        f.write(f"| **TEST** | 9 | {', '.join(test_states)} | {', '.join(sorted(list(test_regions)))} | {counts.get('test_rows', 'N/A')} | {counts.get('test_rows', 0)/counts.get('total_rows', 1):.2%} |\n")
        f.write(f"| **CAL** | 8 | {', '.join(cal_states)} | Multiple | {counts.get('cal_rows', 'N/A')} | {counts.get('cal_rows', 0)/counts.get('total_rows', 1):.2%} |\n")
        f.write(f"| **FIT** | {len(fit_states)} | {', '.join(fit_states)} | Multiple | {counts.get('fit_rows', 'N/A')} | {counts.get('fit_rows', 0)/counts.get('total_rows', 1):.2%} |\n")
        f.write(f"| *Burned* | 9 | {', '.join(BURNED)} | Re-assigned to FIT | {counts.get('burned_rows', 'N/A')} | {counts.get('burned_rows', 0)/counts.get('total_rows', 1):.2%} |\n")
        f.write(f"| **Total** | {len(all_states)} | All contiguous US + DC | 4 Regions | {counts.get('total_rows', 'N/A')} | 100.0% |\n\n")
        
        f.write("## 3. Disjointness Proof\n\n")
        f.write(f"- `TEST ∩ BURNED == ∅`: **PROVEN** (Disjoint: `{set(test_states).isdisjoint(set(BURNED))}`)\n")
        f.write(f"- `TEST ∩ CAL == ∅`: **PROVEN** (Disjoint: `{set(test_states).isdisjoint(set(cal_states))}`)\n")
        f.write(f"- `TEST ∩ FIT == ∅`: **PROVEN** (Disjoint: `{set(test_states).isdisjoint(set(fit_states))}`)\n")
        f.write(f"- `CAL ∩ FIT == ∅`: **PROVEN** (Disjoint: `{set(cal_states).isdisjoint(set(fit_states))}`)\n")
        f.write(f"- `TEST regions >= 3`: **PROVEN** ({len(test_regions)} regions: {', '.join(sorted(list(test_regions)))})\n\n")
        
        f.write("## 4. Leakage Prevention Static Check\n\n")
        f.write("Under Process Rule R6 and S0.d, **held-out TEST labels may ONLY be read by `scripts/final_evaluation.py`**, exactly once.\n")
        f.write("All training, tuning, feature engineering, and calibration scripts are verified by `scripts/check_test_leakage.py`.\n")

    print(f"Created {json_path} (SHA256: {sha256_hash})")
    print(f"Created {protocol_md}")
    print(f"TEST states ({len(test_states)}): {test_states}")
    print(f"TEST regions ({len(test_regions)}): {sorted(list(test_regions))}")
    print(f"CAL states ({len(cal_states)}): {cal_states}")
    print(f"FIT states ({len(fit_states)}): {fit_states}")
    print(f"Sample row counts: Total={counts.get('total_rows')}, FIT={counts.get('fit_rows')}, CAL={counts.get('cal_rows')}, TEST={counts.get('test_rows')}")
    print(f"Disjointness verified: TEST INTERSECT BURNED = {set(test_states).intersection(set(BURNED))}")

if __name__ == "__main__":
    main()
