# RoadSafe — Data Leakage Analysis

**Author:** RoadSafe Phase 1 Implementation  
**Date:** September 2026  
**Model:** Accident Severity Prediction  
**Dataset:** Accdataset_hk_PS_BAEL_Combined.csv

---

## What is Data Leakage?

Data leakage occurs when information that would not be available at the time of prediction is included as a model input feature. Using leaked features produces artificially inflated performance metrics during training and evaluation, but the model fails in real-world deployment.

For this project, the intended prediction context is:

> Given **road, weather, location, time, and vehicle characteristics** at the time an accident is recorded, predict the **severity** of that accident.

The key question for each feature is:

> **Would this information be known before or independently of the accident severity outcome?**

---

## Feature Leakage Classification Table

| Feature | Keep / Remove | Leakage Risk | Reason |
|---|---|---|---|
| `Sl No` | **REMOVE** | Not a feature | Row index — has no predictive meaning |
| `Accident_Index` | **REMOVE** | Not a feature | Administrative record ID |
| `Accident_Severity_C` | Target | — | This IS the target variable |
| `Classification_of_Accident_C1` | **REMOVE** | **CRITICAL leakage** | Cross-tabulation shows 268/274 Fatal rows have value=1, 1186/1215 Grievous rows have value=2. This column is derived directly from the severity classification. Including it would give the model the answer. |
| `Classification_of_Accident_C2` | **REMOVE** | **CRITICAL leakage** | Secondary classification — same problem as C1. |
| `Classification_of_Accident_C3` | **REMOVE** | Leakage + near-empty | Only 5 non-null values; also post-accident classification. |
| `Number_of_Casualties_Fatel` | **REMOVE** | **CRITICAL leakage** | Fatal casualty count is zero-or-null for non-fatal accidents. Directly encodes the target. |
| `Number_of_Casualties_GrievousInjury` | **REMOVE** | **CRITICAL leakage** | Post-accident outcome count — encodes severity. |
| `Number_of_Casualties_MinorInjury` | **REMOVE** | **CRITICAL leakage** | Post-accident outcome count — encodes severity. |
| `Number_of_Casualties_NotInjured` | **REMOVE** | **CRITICAL leakage** | Post-accident outcome count — encodes severity. |
| `Number_of_Casualties` | **REMOVE** | **HIGH leakage risk** | Total casualties — strongly correlated with severity outcome. Assigned after the fact. |
| `Nature_of_Accident_B1` | **REMOVE** | **HIGH leakage risk** | Describes the **nature of the collision** (e.g., head-on, rollover). While a responding officer records this, it is typically assigned as part of the same accident report that determines severity. Including this risks encoding the outcome. Excluded from primary model; explored in sensitivity experiment. |
| `Nature_of_Accident_B2` | **REMOVE** | Leakage + near-empty | Secondary accident nature — only 9 non-null values; same leakage concern as B1. |
| `Nature_of_Accident_B3` | **REMOVE** | Leakage + near-empty | Only 1 non-null value. Useless AND potentially leaking. |
| `Causes_D1` | **REMOVE** | **BORDERLINE** | Encodes the probable cause (e.g., driver error, speeding). These are assigned during post-accident investigation and may be influenced by the severity finding. Excluded from primary model for conservative approach; explored in sensitivity experiment. |
| `Causes_D2` | **REMOVE** | Borderline + sparse | Secondary cause; 186 non-null values; same concern as D1. |
| `Causes_D3` | **REMOVE** | Borderline + very sparse | 31 non-null values; not usable. |
| `Causes_D4` | **REMOVE** | Borderline + very sparse | 4 non-null values; not usable. |
| `Causes_D5` | **REMOVE** | Empty | 0 non-null values. |
| `Remarks` | **REMOVE** | Empty | 0 non-null values. |

---

## Features Retained for Modelling

| Feature | Type | Source | Justification |
|---|---|---|---|
| `Year` | Numeric | Derived from Date | Available at accident time |
| `Month` | Numeric | Derived from Date | Available at accident time |
| `DayOfMonth` | Numeric | Derived from Date | Available at accident time |
| `Day_of_Week` | Numeric | Raw (1–7) | Available at accident time |
| `Hour` | Numeric | Derived from Time | Available at accident time |
| `IsNight` | Binary | Derived from Hour | Available at accident time |
| `TimePeriod` | Categorical | Derived from Hour | Available at accident time |
| `Accident_Location_A` | Categorical | Raw (1 or 2) | Highway segment ID — available |
| `Chainage_km` | Numeric | Parsed from raw | Location on highway — available |
| `RoadSide` | Categorical | Normalized from raw | Available at accident time |
| `Road_Feature_E` | Categorical | Raw coded | Road geometry — available |
| `Road_Condition_F` | Categorical | Raw coded | Surface condition — available |
| `Intersection_Type_G` | Categorical | Raw coded | Junction type — available |
| `Weather_Conditions_H` | Categorical | Raw coded | Weather at time of accident |
| `Vehicle_Type_Involved_J_V1` | Categorical | Raw | Primary vehicle type — available |
| `Vehicle_Type_Involved_J_V2` | Categorical | Raw | Secondary vehicle (if 2+ vehicles) |
| `Number_of_Vehicles` | Numeric | Raw | Number of vehicles — available |

---

## Sensitivity Experiment: Nature_of_Accident_B1 and Causes_D1

To quantify the impact of this exclusion decision, a secondary experiment is documented in `docs/experiment_log.md` (experiment EXP-SEN-01) that includes `Nature_of_Accident_B1` and `Causes_D1`.

If including these features dramatically improves Macro F1 (e.g., +10 points), this would suggest they carry substantial predictive signal and the leakage boundary is debatable.

The primary reported model results use only the safe feature set above.

---

## Important Note

This leakage analysis is one of the research contributions of the RoadSafe project. Many accident severity prediction papers in the literature do NOT perform explicit leakage analysis and include features such as casualty counts, which leads to inflated reported performance. This project explicitly avoids that.

> A scientifically honest model with lower accuracy is more valuable than a leaking model with high reported accuracy.
