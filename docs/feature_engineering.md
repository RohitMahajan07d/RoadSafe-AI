# RoadSafe — Feature Engineering Documentation

**Dataset:** Accdataset_hk_PS_BAEL_Combined.csv  
**Target:** Accident_Severity_C (1=Fatal, 2=Grievous, 3=Minor, 4=No Injury)

---

## Why Feature Engineering?

The raw dataset stores several important variables in non-usable formats:
- Dates as Excel serial numbers
- Times as HH:MM strings
- Chainage with mixed formats (e.g., `423+760`)
- RoadSide with inconsistent whitespace

Feature engineering converts these into numeric/categorical values that sklearn pipelines can use.

No speculative features are added. Every engineered feature has a clear data source and documented reason.

---

## Engineered Features

### From Date Column (Excel Serial → datetime)

The `Date` column stores dates as integers (Excel serial format, origin = 1899-12-30).
Example: `41518` → `2013-09-01`

| Feature | Formula | Reason |
|---|---|---|
| `Year` | `date.dt.year` | Captures year-to-year trend (2013–2018) |
| `Month` | `date.dt.month` | Seasonal variation in accident frequency/severity |
| `DayOfMonth` | `date.dt.day` | Day of month (potential pattern with pay-days, etc.) |

`Day_of_Week` is already in the dataset (1–7 coded) and is used as-is.

---

### From Time_of_Accident Column (HH:MM string)

| Feature | Formula | Values | Reason |
|---|---|---|---|
| `Hour` | `time.dt.hour` | 0–23 | Hour of day strongly associated with driving patterns |
| `IsNight` | `1 if Hour in {20–23, 0–5}` | 0 or 1 | Night driving has reduced visibility; binary for simplicity |
| `TimePeriod` | Binned from Hour | Night/Morning/Afternoon/Evening | Human-interpretable time-of-day effect |

**TimePeriod bins:**
- Night: 20:00–05:59
- Morning: 06:00–11:59
- Afternoon: 12:00–15:59
- Evening: 16:00–19:59

---

### From Accident_Location_A_Chainage_km (object → float)

This column is stored as object dtype because some values use the format `NNN+MMM`.

**Parsing rules:**
| Input value | Parsed result | Method |
|---|---|---|
| `'187.6'` | 187.6 | Direct float conversion |
| `'423+760'` | 423.760 | Split on `+`, divide second part by 1000 |
| `' '` (space) | NaN | Blank → NaN, imputed later |
| `'478+00'` | 478.000 | Same as above |

Non-parseable values become NaN and are handled by median imputation in the pipeline.

Result feature: **`Chainage_km`** (numeric, km along highway)

---

### From Accident_Location_A_Chainage_km_RoadSide (whitespace normalization)

The raw column contains `'LHS'` and `'LHS '` (with trailing space) as separate categories.
These are normalized by `.str.strip()`.

Result feature: **`RoadSide`** (categorical: LHS / RHS)

---

## Features NOT Engineered (and Why)

| Raw Column | Decision | Reason |
|---|---|---|
| `Vehicle_Type_Involved_J_V3` | Not used | 5 non-null values out of 3,253 — statistically useless |
| `Vehicle_Type_Involved_J_V4` | Not used | 1 non-null value |
| `Intersection_Type_G` | Used as-is | High missingness (57%), but kept — imputed by pipeline |
| `Road_Condition_F` | Used as-is | 1 missing — fine |

---

## Final Feature List for Modelling

**Numeric (8):** Year, Month, DayOfMonth, Day_of_Week, Hour, IsNight, Chainage_km, Number_of_Vehicles

**Categorical (9):** TimePeriod, Accident_Location_A, RoadSide, Road_Feature_E, Road_Condition_F, Intersection_Type_G, Weather_Conditions_H, Vehicle_Type_Involved_J_V1, Vehicle_Type_Involved_J_V2

**Total: 17 features** after leakage exclusion and engineering.
