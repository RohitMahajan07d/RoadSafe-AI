# RoadSafe — Data Dictionary

**Dataset:** Accdataset_hk_PS_BAEL_Combined.csv  
**Source:** Combined Indian highway accident records  
**Highways:** Pune–Solapur (PS/BAEL, Location=2) and a second segment (HK, Location=1)  
**Records:** 3,253 rows × 35 columns  
**Period:** 2013–2018 (1 corrupted date record)

---

## Column Reference

| Column | Dtype | Description | Notes |
|---|---|---|---|
| `Sl No` | int | Sequential record number | Administrative; not a feature |
| `Accident_Index` | int | Unique accident identifier | Administrative; not a feature |
| `Date` | int | Accident date as Excel serial number | Origin = 1899-12-30; parse with pd.to_datetime(unit='D') |
| `Day_of_Week` | int | Day of week (coded 1–7) | Exact mapping to Mon–Sun not confirmed; used as ordinal |
| `Time_of_Accident` | str | Time in HH:MM format | All 3,253 values parseable |
| `Accident_Location_A` | int | Highway segment: 1 = HK, 2 = PS/BAEL | 511 records on HK, 2,742 on PS/BAEL |
| `Accident_Location_A_Chainage_km` | object | Distance along highway in km | Mixed format: numeric and `NNN+MMM`; parse required |
| `Accident_Location_A_Chainage_km_RoadSide` | str | Side of road: LHS or RHS | Has trailing-space variant 'LHS '; normalize |
| `Nature_of_Accident_B1` | str | Coded accident nature (type of collision) | **EXCLUDED — leakage risk** |
| `Nature_of_Accident_B2` | str | Secondary accident nature | **EXCLUDED — near-empty + leakage** |
| `Nature_of_Accident_B3` | float | Tertiary accident nature | **EXCLUDED — 1 non-null value** |
| `Accident_Severity_C` | int | **TARGET VARIABLE** | 1=Fatal, 2=Grievous, 3=Minor, 4=No Injury |
| `Classification_of_Accident_C1` | float | Post-accident classification | **EXCLUDED — near-perfect proxy for target** |
| `Classification_of_Accident_C2` | float | Secondary classification | **EXCLUDED — leakage** |
| `Classification_of_Accident_C3` | float | Tertiary classification | **EXCLUDED — leakage + 5 non-null only** |
| `Causes_D1` | str | Primary coded cause (e.g., driver error) | **EXCLUDED — post-investigation assignment** |
| `Causes_D2` | str | Secondary cause | **EXCLUDED — sparse + borderline leakage** |
| `Causes_D3` | str | Tertiary cause | **EXCLUDED — very sparse (31 values)** |
| `Causes_D4` | str | Quaternary cause | **EXCLUDED — 4 non-null values** |
| `Causes_D5` | float | Quinary cause | **EXCLUDED — 0 non-null values** |
| `Road_Feature_E` | int | Coded road geometry (straight, curve, etc.) | 6 unique values; 0 missing |
| `Road_Condition_F` | float | Coded road surface condition | 8 unique values; 1 missing |
| `Intersection_Type_G` | float | Coded junction type | 10 unique values; 1,869 missing (57%) — imputed |
| `Weather_Conditions_H` | float | Coded weather condition | 12 unique values; 22 missing |
| `Vehicle_Type_Involved_J_V1` | int | Primary vehicle type code | 14 unique types; 0 missing |
| `Vehicle_Type_Involved_J_V2` | float | Secondary vehicle type | 14 types; 2,497 missing (77%) — imputed |
| `Vehicle_Type_Involved_J_V3` | float | Tertiary vehicle type | **NOT USED** — 5 non-null values |
| `Vehicle_Type_Involved_J_V4` | float | Quaternary vehicle type | **NOT USED** — 1 non-null value |
| `Number_of_Vehicles` | int | Total vehicles involved | 1–4; 0 missing |
| `Number_of_Casualties_Fatel` | object | Fatal casualty count | **EXCLUDED — direct leakage of target** |
| `Number_of_Casualties_GrievousInjury` | float | Grievous casualty count | **EXCLUDED — direct leakage** |
| `Number_of_Casualties_MinorInjury` | float | Minor casualty count | **EXCLUDED — direct leakage** |
| `Number_of_Casualties_NotInjured` | float | Uninjured person count | **EXCLUDED — direct leakage** |
| `Number_of_Casualties` | int | Total casualties | **EXCLUDED — post-accident outcome** |
| `Remarks` | float | Free-text remarks | **EXCLUDED — 0 non-null values** |

---

## Target Variable Detail

| Value | Label | Count | % |
|---|---|---|---|
| 1 | Fatal | 274 | 8.4% |
| 2 | Grievous Injury | 1,215 | 37.3% |
| 3 | Minor Injury | 1,251 | 38.4% |
| 4 | No Injury | 513 | 15.8% |

**Class imbalance:** Fatal is the minority class (8.4%). Imbalance handling is required.

---

## Known Data Quality Issues

| Issue | Location | Action |
|---|---|---|
| Corrupted date (year 2103) | Sl No = 99 | Excluded from training |
| Non-numeric chainage values | `Accident_Location_A_Chainage_km` | Parsed using documented rules |
| Trailing space in RoadSide | `LHS ` | Stripped with `.str.strip()` |
| `Number_of_Casualties_Fatel` is object dtype | — | Not used (leakage); type noted |

---

## Other Dataset Files (Excluded from Phase 1)

| File | Rows | Reason for Exclusion |
|---|---|---|
| `Road.csv` | 12,316 | Ethiopian road accident dataset. Different geography, different column structure. Not compatible with the primary Indian highway dataset. |
| `accident_prediction_india.csv` | 3,000 | Appears to be a synthetic/generated dataset. Equal class distribution (Fatal: 985, Serious: 981, Minor: 1,034) is suspicious for real-world accident data. Not used. |
