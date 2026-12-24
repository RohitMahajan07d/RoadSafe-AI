# RoadSafe Experimental Split Protocol

## 1. Split Freeze Specification (Section S0)

- **Random Seed:** `20261028`
- **Split File:** `data/splits/states.json`
- **File SHA256:** `19554d796c836e28ee53e2d6f67204f90253db2846d362e05532a83b48dde97f`

## 2. Partition Summary

| Split | State Count | States | Census Regions | Row Count (Sample) | Share |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **TEST** | 9 | CT, DC, IA, IL, KS, MD, MN, TN, TX | Midwest, Northeast, South | 89598 | 17.92% |
| **CAL** | 8 | CO, IN, NC, NE, NH, OH, OK, SD | Multiple | 47768 | 9.55% |
| **FIT** | 32 | AL, AR, AZ, CA, DE, FL, GA, ID, KY, LA, MA, ME, MI, MO, MS, MT, ND, NJ, NM, NV, NY, OR, PA, RI, SC, UT, VA, VT, WA, WI, WV, WY | Multiple | 362634 | 72.53% |
| *Burned* | 9 | AZ, GA, KY, MI, MS, NM, PA, VT, WY | Re-assigned to FIT | 55621 | 11.12% |
| **Total** | 49 | All contiguous US + DC | 4 Regions | 500000 | 100.0% |

## 3. Disjointness Proof

- `TEST ∩ BURNED == ∅`: **PROVEN** (Disjoint: `True`)
- `TEST ∩ CAL == ∅`: **PROVEN** (Disjoint: `True`)
- `TEST ∩ FIT == ∅`: **PROVEN** (Disjoint: `True`)
- `CAL ∩ FIT == ∅`: **PROVEN** (Disjoint: `True`)
- `TEST regions >= 3`: **PROVEN** (3 regions: Midwest, Northeast, South)

## 4. Leakage Prevention Static Check

Under Process Rule R6 and S0.d, **held-out TEST labels may ONLY be read by `scripts/final_evaluation.py`**, exactly once.
All training, tuning, feature engineering, and calibration scripts are verified by `scripts/check_test_leakage.py`.
