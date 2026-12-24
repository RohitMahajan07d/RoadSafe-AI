# RoadSafe — Data Provenance & Directory Catalog

This catalog documents all data assets within `data/`, their provenance, empirical validation role, and strict usage boundaries.

---

## 1. Primary Empirical Datasets

### A. US Traffic Accidents (Methodology Benchmark Dataset)
- **Files:** `data/us_accidents_sample.csv`, `data/us_accidents_features.csv`, `data/us_accidents_clean.csv` (500,000 rows)
- **Source:** Sobhan Moosavi et al., *US Accidents (2016-2023)* via Kaggle / arXiv:1906.05409.
- **Coverage:** Continental United States, surveyed GPS coordinates (`Start_Lat`, `Start_Lng`).
- **Role:** Strict **methodology demonstration** dataset for 2D spatial Kernel Density Estimation (KDE), pre-crash Random Forest modeling, spatial holdout (State-level GroupKFold), temporal holdout (2016-2020 train / 2021-2023 test), TreeSHAP feature explanations, and route-segment risk evaluation.
- **Pre-Crash Integrity:** Strictly restricted to environmental, temporal, and road network attributes known before collision. Zero post-crash artifacts.

### B. Indian Highway Crash Microdata (Chainage-Only Corridors)
- **Raw Input:** `data/raw/Accdataset_hk_PS_BAEL_Combined.csv` (3,253 raw rows, SHA-256 `96cb0e5d66b5b3064ce46871346426a0d285f03a99cea5d8654fb1306121a675`)
- **Cleaned Data:** `data/india_chainage_clean.csv` (**3,250 clean rows**)
- **Source:** Humera Khanum, Rajiv Garg, and Mohammad Faheem (2023). *Data for Accident Severity Prediction Modelling for Indian Highways Case Study*. F1000Research 12:494. Zenodo DOI: `10.5281/zenodo.7773156`.
- **Corridor Attributions:**
  - **NH-9 (Pune–Solapur, Maharashtra):** Rows 0–1397 raw; 1,396 clean records (Km 150.00 to Km 251.80). Concessionaire: PSRDCL.
  - **NH-2 (Barwa Adda–Panagarh, Jharkhand & West Bengal):** Rows 1398–3252 raw; 1,854 clean records (Km 398.24 to Km 521.125). Concessionaire: BAEL.
- **Quarantine Exclusion Ledger:** `data/exclusion_ledger.csv` (3 quarantined records):
  1. `Sl No 99`: Corrupt date serial (year parsed as 2103).
  2. `Sl No 590`: Missing/whitespace chainage string.
  3. `Sl No 2463`: Chainage 574.10 km falls outside the BAEL concession bounds (Km 398–522).
- **Spatial Geometry Rule:** No surveyed GPS coordinates exist in this dataset. Prohibited from 2D geographic coordinate conversion or map splining; analyzed solely via 1D chainage linear strip-maps.

### C. Maharashtra Police RTI Black Spots (NH-52)
- **File:** `data/india_rti_blackspots_nh52.csv`, `data/india_rti_blackspots.geojson` (47 sites)
- **Source:** Maharashtra State Police / Highway Police response under the Right to Information (RTI) Act (Dhule / Chalisgaon / Aurangabad corridor, NH-52).
- **Coverage:** 47 verified physical blackspot locations with surveyed GPS coordinates and official 2023–2025 collision/fatality statistics.
- **Labeling Standard:** Labeled strictly as **"Accident Sites, Not Individual Crashes"**; fatality-weighted spatial KDE applies to monitored sites.

### D. MoRTH National & State Aggregate Statistics
- **Directory:** `data/morth/`
- **Source:** Ministry of Road Transport and Highways (MoRTH), Government of India — *Road Accidents in India 2024*.
- **Role:** Provides official state-level accident, fatality, and violation totals powering the National Safety Choropleth and state ranking benchmarks.

---

## 2. Excluded / Synthetic Datasets (Non-Evidence)

| File | Rows | Status | Handling Policy |
|---|---|---|---|
| `data/indian_roads_dataset.csv` | 20,000 | **SYNTHETIC** | Uniform hourly distributions, cause independent of severity; strictly barred from metrics or empirical claims. Used at most for UI stress tests. |
| `data/accident_prediction_india.csv` | 3,000 | **SYNTHETIC NOISE** | Severe logical defects (fatalities > casualties in 22% of rows; random chance accuracy); strictly barred from metrics. |
| `data/unverified_bael_nh2_black_spots.geojson` | 251 KB | **FAKE GEOGRAPHY** | Fabricated coordinates interpolated between arbitrary cities without survey anchors; permanently removed from active system. |
