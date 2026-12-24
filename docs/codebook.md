# RoadSafe Highway Microdata Codebook

**Source Citation:** Humera Khanum, Rajiv Garg, and Mohammad Faheem (2023). *Data for Accident Severity Prediction Modelling for Indian Highways Case Study*. F1000Research 12:494. Zenodo DOI: `10.5281/zenodo.7773156`.

This codebook documents the variable definitions, coding schemes, and empirical category distributions for the 3,253 highway incident records in `data/india_chainage_clean.csv`.

## 1. Primary Encoded Variables (MoRTH Form 1 Standard)

### `Accident_Location_A` (Area Type Classification)
> **Critical Provenance Correction:** `Accident_Location_A` represents **Area Type**, NOT a highway corridor name.

| Code | Meaning | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Urban | 510 | 15.69% |
| `2` | Rural | 2740 | 84.31% |
| `3` | Unallocated | 0 | 0.00% |

### `Road_Feature_E` (Carriageway Layout)

| Code | Codebook Label | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Single lane | 29 | 0.89% |
| `2` | Two lanes | 594 | 18.26% |
| `3` | Three+ lanes without divider | 4 | 0.12% |
| `4` | Four+ lanes with divider | 2621 | 80.57% |
| `5` | Code 5 (undocumented in paper) | 1 | 0.03% |
| `9` | Code 9 (undocumented in paper) | 1 | 0.03% |

### `Road_Condition_F` (Road Geometry / Alignment)

| Code | Codebook Label | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Straight road | 2593 | 79.71% |
| `2` | Slight curve | 283 | 8.70% |
| `3` | Sharp curve | 72 | 2.21% |
| `4` | Flat road | 245 | 7.53% |
| `5` | Gentle incline | 18 | 0.55% |
| `6` | Steep incline | 15 | 0.46% |
| `7` | Hump | 6 | 0.18% |
| `8` | Dip | 17 | 0.52% |

### `Intersection_Type_G` (Junction Geometry)

| Code | Codebook Label | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | T-junction | 246 | 7.56% |
| `2` | Y-junction | 281 | 8.64% |
| `3` | Four-arm junction | 183 | 5.63% |
| `4` | Staggered junction | 74 | 2.27% |
| `5` | Roundabout | 36 | 1.11% |
| `6` | Uncontrolled intersection | 6 | 0.18% |
| `7` | Code 7 (undocumented in paper) | 5 | 0.15% |
| `8` | Code 8 (undocumented in paper) | 1 | 0.03% |
| `9` | Code 9 (undocumented in paper - open road) | 549 | 16.88% |
| `10` | Code 10 (undocumented in paper) | 1 | 0.03% |

### `Weather_Conditions_H` (Atmospheric State)

| Code | Codebook Label | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Fine / Clear | 1891 | 58.13% |
| `2` | Mist / Fog | 593 | 18.23% |
| `3` | Cloud | 216 | 6.64% |
| `4` | Light rain | 90 | 2.77% |
| `5` | Heavy rain | 11 | 0.34% |
| `6` | Hail / Sleet | 1 | 0.03% |
| `7` | Snow | 7 | 0.22% |
| `8` | Strong wind | 48 | 1.48% |
| `9` | Dust storm | 94 | 2.89% |
| `10` | Very hot | 220 | 6.76% |
| `11` | Very cold | 33 | 1.01% |
| `12` | Other | 24 | 0.74% |

### `Day_of_Week` (Day of Collision)

| Code | Codebook Label | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Sunday | 435 | 13.37% |
| `2` | Monday | 426 | 13.10% |
| `3` | Tuesday | 439 | 13.50% |
| `4` | Wednesday | 492 | 15.12% |
| `5` | Thursday | 472 | 14.51% |
| `6` | Friday | 517 | 15.89% |
| `7` | Saturday | 469 | 14.42% |

### `Accident_Severity_C` (Outcome Target)

| Code | Outcome Category | Observed Count | Percentage |
| :---: | :--- | :---: | :---: |
| `1` | Fatal | 273 | 8.39% |
| `2` | Grievous injury | 1215 | 37.35% |
| `3` | Minor injury | 1249 | 38.40% |
| `4` | No injury | 513 | 15.77% |

