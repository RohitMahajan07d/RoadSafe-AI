# INDEPENDENT SENIOR REVIEWER AUDIT REPORT
**Project Name:** RoadSafe — Spatial-Temporal Route-Level Road Safety Assessment  
**Repository Path:** `C:\roadsafe`  
**Git Branch / Commit:** `final-hardening` / `a3e0fab` (Release Tag: `S9`)  
**Audit Date:** October 29, 2026  
**Auditor Role:** Independent Senior Reviewer (Final-Year B.Tech Academic Evaluation)  
**Audit Policy:** Strict Read-Only (Zero modifications to existing codebase)  

---

## 1. EXECUTIVE VERDICT & HIGH-LEVEL SYNOPSIS

### **Executive Verdict: PROTOTYPE-ONLY (WITH CRITICAL DISCONNECTS & UNRESOLVED TECHNICAL DEBT)**

RoadSafe is an ambitious, technically sophisticated engineering artifact that implements robust defensive engineering, rigorous scientific caveats (FDR control, Poisson Garwood confidence intervals, Rule R6 held-out test locks), and an interactive modern web GIS interface. 

However, from an **academic and research evaluation standpoint**, the project currently exhibits a **fundamental structural disconnect**:

1. **The Academic Objectives vs. Live Prototype Disconnect**: The project syllabus requires (1) GIS spatial analysis with KDE hotspots, and (2) a Random Forest crash-severity model evaluated via spatial and temporal validation. While an offline Random Forest model was trained on Indian highway microdata (`models/india_severity_model.joblib`), **it is completely disconnected from the live routing prototype**. The live software prototype (`backend/v2_endpoints.py`) exclusively runs a binary **XGBoost model trained on US Kaggle traffic-delay data** (`models/risk_model.joblib`) predicting traffic delay impact (Severity 4 vs. 1–3), not injury severity.
2. **The Indian GIS Coordinate Vacuum**: The authentic Indian national highway microdata (PSRDCL NH-9 and BAEL NH-2, 3,250 records from Zenodo `10.5281/zenodo.7773156`) contains **linear chainage markers (Km) but zero geographic GPS coordinates (latitude/longitude)**. Because authoritative GIS vector alignments and milestone monuments are absent, the live engine correctly "fails closed" (refuses to score Indian routes). Consequently, **an end-to-end Indian route crash-severity predictor does not and cannot exist with the available authentic data**.
3. **Synthetic / Mock Data Contamination Risks**: Two untracked CSVs exist in `data/`: `accident_prediction_india.csv` (3,000 rows) and `indian_roads_dataset.csv` (20,000 rows). Audit profiling proves that `indian_roads_dataset.csv` is **100% synthetic/fabricated** (perfect 33.3% uniform weather/road distributions, 20% uniform cause distributions across 8 cities). While the active codebase does not import them, their presence in the working tree represents an extreme risk of academic invalidation if ever referenced in project documentation or defense slides.
4. **Active Technical Debt & Target Leakage in Legacy Code**: The top-level script `scripts/phase2_modeling.py` contains a critical **P0 target leakage flaw** where `Severity` was retained in the feature matrix while predicting `RiskLevel`. Although patched in `scripts/phase2_rerun.py`, the flawed script remains prominent in `scripts/`. Furthermore, running a bare `pytest` command fails due to unmigrated legacy scripts in `scripts/test_safe_window.py`.

---

## 2. COMPREHENSIVE DATASET INVENTORY & DATA QUALITY AUDIT

A complete audit of every dataset file in `data/`, `archive/`, and repository root was conducted.

### 2.1 Complete Dataset Inventory Matrix

| # | Dataset File / Path | Format | Sourced From / Provenance | Rows | Columns | Date Range | Geo Bounds | Target Definition | Missing % | Duplicates | Valid Coordinates? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **D1** | `data/raw/Accdataset_hk_PS_BAEL_Combined.csv` | CSV | Humera Khanum et al. (Zenodo `10.5281/zenodo.7773156`, F1000Research 12:494) | 3,253 | 14 | 2010–2020 (plus 1 invalid 2103) | NH-9 (km 144–249) & NH-2 (km 398–522) | `Accident_Severity_Grievous_Injury_and_Fatal` (Fatal: 15.3%, Grievous: 29.8%, Minor/None: 54.9%) | 0.05% | 0 | **NO (Linear chainage only; 0 GPS coordinates)** |
| **D2** | `data/india_chainage_clean.csv` | CSV | Cleaned partition of D1 after applying `exclusion_ledger.csv` | 3,250 | 14 | 2010–2020 | PSRDCL NH-9 & BAEL NH-2 corridors | Same as D1 (Fatal: 498, Grievous: 968, Minor/None: 1,784) | 0.00% | 0 | **NO (Linear chainage only)** |
| **D3** | `data/exclusion_ledger.csv` | CSV | Internal data cleaning log | 3 | 8 | N/A | N/A | Excluded records log | 0.00% | 0 | N/A |
| **D4** | `US_Accidents_March23.csv` | CSV | Kaggle / Sobhan Moosavi et al. (Continental US traffic events) | 7,709,846 | 46 | 2016-02 to 2023-03 | Lat [24.56, 49.00], Lng [-124.68, -66.93] | `Severity` (Scale 1–4, traffic delay proxy: 4 = >60m delay) | High in wind chill / precip (>50%) | 0.00% | **YES (WGS84 EPSG:4326)** |
| **D5** | `data/us_accidents_features.csv` | CSV | Sampled & feature-engineered US Kaggle data | 500,000 | 31 | 2016–2023 | Continental US (49 states) | `Severity` (1: 40, 2: 3997, 3: 826, 4: 137 per 5k sample) & `RiskLevel` | 0.00% to 9.5% (time fields) | 0 | **YES (WGS84)** |
| **D6** | `data/us_accidents_clean.csv` | CSV | Leakage-free partition created by `phase2_rerun.py` | 400,000 | 33 | 2016–2023 | Continental US | `RiskLevel` (Low: 80.7%, Med: 16.5%, High: 2.7%) | 0.00% | 0 | **YES (WGS84)** |
| **D7** | `data/splits/states.json` | JSON | Spatial holdout partition definition | 49 states | Keys: fit, cal, test, burned | 2016–2023 | FIT (32), CAL (8), TEST (9), BURN (9) | Held-out evaluation split definition | 0 | 0 | N/A |
| **D8** | `data/accident_hotspots.geojson` | GeoJSON | Section S5 Empirical Bayes concentration index ($n \ge 30$) | 11,894 cells | Features | 2016–2023 | 0.1-degree grid across US | `risk_score` (Empirical Bayes posterior mean), `accident_count` | 0 | 0 | **YES (0.1° grid centroids)** |
| **D9** | `data/india_rti_blackspots.geojson` | GeoJSON | Official Maharashtra Police Highway Police RTI Disclosure | 47 sites | Features | 2023–2025 | NH-52 (Dhule, Sambhajinagar, Jalna, Beed, Dharashiv) | Fatalities 2023, 2024, 2025, 3-yr sum, exact multinomial test trend | 0 | 0 | **YES (Highway police station / junction coords)** |
| **D10** | `data/nh65_route_path.geojson` | GeoJSON | OSRM route cache for Solapur–Sangareddy | 1 route | Coordinates | N/A | NH-65 corridor (MH/TS border) | Driving polyline geometry | 0 | 0 | **YES (LineString)** |
| **D11** | `data/morth/` (15 CSV files + 1 PDF) | CSV / PDF | MoRTH annual reports & NCRB ADSI Tables | Aggregated | 4–10 | 2014–2024 | National / State / 50 Million-Plus Cities | Macro fatality and crash frequency aggregates | 0 | 0 | **NO (Tabular aggregate summaries only)** |
| **D12** | `data/accident_prediction_india.csv` | CSV | Untracked file (Suspected synthetic Kaggle file) | 3,000 | 22 | 2021–2023 | 28 States, "City: Unknown", "Curve" | `Accident Severity` (Fatal: 985, Serious: 981, Minor: 1,034) | 0.00% | 0 | **NO (No GPS coordinates)** |
| **D13** | `data/indian_roads_dataset.csv` | CSV | Untracked file (100% synthetic/fabricated) | 20,000 | 24 | 2022–2025 | Lat [12.8, 30.8], Lng [72.7, 88.5] (8 cities) | `accident_severity` (minor: 11025, major: 5988, fatal: 2987), `risk_score` | 0 | 0 | **FABRICATED GPS (Random scatter near 8 cities)** |
| **D14** | `data/dataset.zip` | ZIP | Upstream archive containing MoRTH and raw files | 41 files | Various | 2010–2024 | Various | Source archive backup | 0 | 0 | Mixed |
| **D15** | `archive/legacy_v1/results/spatial/phase_3/linear_kde_results.csv` | CSV | Legacy 1D chainage KDE output | 2,795 | 4 | 2010–2020 | NH-9 (PS) km 150.0 to 249.9 | Kernel density estimate ($h=1.0\text{ km}$) | 0 | 0 | **NO (1D linear chainage only)** |

---

### 2.2 Reconciliation of Row Counts, Exclusions, and Provenance

1. **Indian Microdata Reconciliation:**
   - Raw source rows: **3,253**.
   - Exclusions applied in `data/exclusion_ledger.csv`: **3 rows**.
     - `sl_no 99`: Accident Index `201300099` (NH-9), Date `74503` parsed to year `2103` (outside study window 2010–2020).
     - `sl_no 590`: Accident Index `201500198` (NH-9), Chainage string is whitespace/empty.
     - `sl_no 2463`: Accident Index `1061` (NH-2), Chainage `574.1 km` falls outside BAEL concession boundary (`398.24–521.12 km`).
   - Clean dataset rows: **3,250**. Reconciliation is exact ($3,253 - 3 = 3,250$).
2. **Corridor Assignment Verification:**
   - Corridor `PS`: 1,396 records (NH-9, Pune–Solapur, Maharashtra).
   - Corridor `BAEL`: 1,838 records (NH-2, Barwa Adda–Panagarh, Jharkhand/West Bengal).
   - Unassigned/Cross-boundary: 16 records correctly flagged.
3. **Synthetic Data Contamination Analysis:**
   - Profiling of `data/indian_roads_dataset.csv` (20,000 rows) reveals synthetic generation artifacts:
     - Weather: `clear` (6,690, 33.45%), `rain` (6,677, 33.38%), `fog` (6,633, 33.16%) — perfectly 1/3 uniform.
     - Road Type: `urban` (6,745, 33.72%), `rural` (6,639, 33.20%), `highway` (6,616, 33.08%) — perfectly 1/3 uniform.
     - Cause: Exactly 5 categories, each at ~20% (distraction: 4,026, overspeeding: 4,025, weather: 3,997, drunk driving: 3,978, poor road: 3,974).
     - Cities: Exactly ~2,500 records per city across 8 cities.
   - **Verdict:** This file is completely artificial and must remain strictly quarantined.

---

## 3. CRITICAL AUDIT FINDINGS (RANKED P0 / P1 / P2)

### 3.1 P0 — Blockers & Scientific Integrity Defects

#### [P0-1] Target Leakage in Active Top-Level Script `scripts/phase2_modeling.py`
- **Location:** [`scripts/phase2_modeling.py:39-42`](file:///C:/roadsafe/scripts/phase2_modeling.py#L39-L42)
- **Evidence:**
  ```python
  exclude_cols = ["RiskLevel", "State", "Start_Lat", "Start_Lng", "Start_Time", "Weather_Condition", "Temperature(F)", "Sunrise_Sunset", "End_Time"]
  features = [c for c in df_encoded.columns if c not in exclude_cols and df_encoded[c].dtype in [np.float64, np.int64, np.int32, float, int]]
  X = df_encoded[features]
  y = df_encoded["RiskLevel"]
  ```
- **Analysis:** `RiskLevel` is mathematically derived from `Severity` (`High = Severity 4`, `Medium = Severity 3`, `Low = Severity 1-2`). Because `"Severity"` was omitted from `exclude_cols`, it was included in `features`. The models evaluated in this script trained directly on the target label, yielding artificial near-perfect performance.
- **Current Status:** Although patched in `scripts/phase2_rerun.py`, `scripts/phase2_modeling.py` remains in the active `scripts/` directory without deprecation tags or warnings.

#### [P0-2] Disconnect Between Academic Objective 2 and Live Software Engine
- **Location:** [`backend/v2_endpoints.py:474-486`](file:///C:/roadsafe/backend/v2_endpoints.py#L474-L486), [`models/india_severity_research_model.joblib`](file:///C:/roadsafe/models/india_severity_research_model.joblib)
- **Evidence:**
  - Objective 2 requires: *"Train and evaluate a Random Forest crash-severity model using valid pre-crash features and random, spatial, and temporal validation."*
  - The live route analysis endpoint (`/api/route/analyze`) does **NOT** use the Random Forest model. It uses an **XGBoost binary classifier on US Kaggle traffic-delay data** (`models/risk_model.joblib`).
  - The trained Indian Random Forest model is explicitly encapsulated in `india_severity_research_model.joblib` with the metadata note:
    `"OFFLINE RESEARCH ONLY - NEVER TO BE USED FOR REAL-TIME ROUTE RISK SCORING"`.
- **Analysis:** An external examiner inspecting the running application will find that entering an Indian route returns `"status": "unsupported"`, while entering a US route runs an XGBoost traffic delay model, directly contradicting the presentation of an Indian road crash severity system.

#### [P0-3] Untracked Fabricated Dataset Present in Working Tree
- **Location:** `C:\roadsafe\data\indian_roads_dataset.csv`
- **Evidence:** 20,000 rows containing mock GPS coordinates, uniform synthetic distributions, and fabricated columns (`risk_score`, `festival`, `traffic_density`).
- **Analysis:** The file is currently untracked by Git. If an unwitting developer or collaborator uses this dataset to bypass the Indian GIS coordinate limitation, it would constitute research misconduct.

#### [P0-4] Broken Validation Reproduction Script
- **Location:** [`scripts/reproduce_validation.py:27-32`](file:///C:/roadsafe/scripts/reproduce_validation.py#L27-L32)
- **Evidence:**
  Running `python scripts/reproduce_validation.py` results in:
  `KeyError: 'is_severe'`
  because `india_chainage_clean.csv` contains raw codebook columns and does not have the pre-derived target `is_severe`. The working reproduction script is actually `scripts/train_india_severity_model.py`.

---

### 3.2 P1 — Architectural, Modeling & Visual Defects

#### [P1-1] Hotspot Methodology Mismatch: 0.1° Discrete Grid Binning vs Continuous 2D Metric KDE
- **Location:** [`scripts/build_historical_hotspots.py:52-54`](file:///C:/roadsafe/scripts/build_historical_hotspots.py#L52-L54), [`archive/legacy_v1/results/spatial/phase_3/`](file:///C:/roadsafe/archive/legacy_v1/results/spatial/phase_3/)
- **Evidence:**
  - Objective 1 specifies: *"Identify road-accident hotspots using GIS spatial analysis and Kernel Density Estimation (KDE)."*
  - The deployed engine uses **discrete 0.1-degree latitude/longitude cell counting ($n \ge 30$) with Empirical-Bayes shrinkage**.
  - The only KDE implementation in the project is an **archived 1D linear KDE** along highway chainage (`scipy.stats.gaussian_kde` on PS/BAEL km points).
  - No 2D planar GIS Kernel Density Estimation (projected to UTM or EPSG:3857, with continuous kernel evaluation and bandwidth optimization) is deployed in the live system.

#### [P1-2] Global Default Infill in Live Route Inference
- **Location:** [`backend/v2_endpoints.py:506-520`](file:///C:/roadsafe/backend/v2_endpoints.py#L506-L520)
- **Evidence:**
  When generating waypoints along an analyzed driving route, the model infills static defaults:
  ```python
  "DayOfWeek": 1, "Temp_Bin_Cold": 0, "Temp_Bin_Cool": 0, "Temp_Bin_Hot": 0, "Temp_Bin_Warm": 0,
  "Bump": 0, "Junction": 0, "Traffic_Signal": 0, "Crossing": 0, "Give_Way": 0, ...
  ```
- **Analysis:** The model treats every road segment as a Tuesday (`DayOfWeek: 1`), with zero roadway infrastructure (no signals, junctions, or crossings). Variations in predicted risk along the route are driven almost entirely by the geographic coordinates (`Start_Lat`, `Start_Lng`), Hour, and Weather.

#### [P1-3] Map Segment Rendering Gap (Single Monolithic Polyline Color)
- **Location:** [`frontend/src/components/RoadSafeMap.jsx:266-270, 345`](file:///C:/roadsafe/frontend/src/components/RoadSafeMap.jsx#L266-L270)
- **Evidence:**
  ```javascript
  const getRouteStyle = (status) => {
    if (status === 'supported') return { color: '#22c55e', weight: 5 };
    if (status === 'partial') return { color: '#eab308', weight: 5 };
    return { color: '#64748b', weight: 4, dashArray: '6,6' };
  };
  ```
- **Analysis:** Although backend route analysis computes risk percentiles for every ~1 km segment (`route.features[i].properties.risk_level`), the frontend map passes the entire FeatureCollection to Leaflet with a single static style based purely on `routeData.status`. As a result, the user does not see colored segments (red/yellow/green) along the driving line; the entire line is solid green, yellow, or dashed slate.

#### [P1-4] Test Suite Contamination: Bare `pytest` Fails on Legacy Script
- **Location:** [`scripts/test_safe_window.py:1`](file:///C:/roadsafe/scripts/test_safe_window.py#L1)
- **Evidence:**
  Running `pytest` across the repo produces:
  `FAILED scripts/test_safe_window.py::test_safe_window - requests.exceptions.ConnectionError`
  (1 failure, 50 passed). Running `pytest tests/` succeeds (48/48 passed). Pytest root configuration (`pytest.ini`) is missing, allowing discovery of legacy scripts.

#### [P1-5] Playwright E2E Suite Fails Out-of-the-Box
- **Location:** `frontend/playwright.config.ts`
- **Evidence:** Running `npx playwright test` inside `frontend/` fails immediately with `ERR_CONNECTION_REFUSED` because the configuration does not define a `webServer` block to automatically start the backend and frontend dev servers.

---

### 3.3 P2 — Code Hygiene & Maintainability Gaps

#### [P2-1] Static Factor Metadata vs. Dynamic SHAP Explanations
- **Location:** [`backend/main.py:283-289`](file:///C:/roadsafe/backend/main.py#L283-L289), [`backend/v2_endpoints.py:611-637`](file:///C:/roadsafe/backend/v2_endpoints.py#L611-L637)
- **Evidence:** `backend/main.py` hardcodes an array of 5 top factors with fixed `mean_abs_shap` values (e.g., `Hour: 0.1245`, `IsNight: 0.0892`, `weather_code_3: 0.0764`), whereas route analysis dynamically computes sample-specific TreeSHAP on the worst waypoint. The frontend displays both, creating potential confusion about which explanations apply.

#### [P2-2] OSRM Public Routing Endpoint Dependency
- **Location:** [`backend/providers.py:72`](file:///C:/roadsafe/backend/providers.py#L72), [`backend/main.py:209`](file:///C:/roadsafe/backend/main.py#L209)
- **Evidence:** Live routing relies on the public demo server `http://router.project-osrm.org/`. If the public server rate-limits or times out, the backend returns HTTP 504 / 502.

---

## 4. OBJECTIVE-BY-OBJECTIVE STATUS MATRIX

| Objective | Syllabus Requirement | Current Repository Status | Verdict | Evidence & Key Files |
|---|---|---|---|---|
| **Objective 1** | Identify road-accident hotspots using GIS spatial analysis and Kernel Density Estimation (KDE). | • Deployed engine uses 0.1° grid cell binning ($n \ge 30$) with Empirical Bayes shrinkage on US Kaggle data (11,894 cells).<br>• Indian data hotspot analysis was performed as 1D linear KDE along chainage km (`scipy.stats.gaussian_kde`), archived in `archive/legacy_v1/`.<br>• No 2D planar continuous GIS KDE is deployed on an interactive map. | **PARTIALLY IMPLEMENTED (Methodology Mismatch)** | • [`scripts/build_historical_hotspots.py`](file:///C:/roadsafe/scripts/build_historical_hotspots.py)<br>• [`data/accident_hotspots.geojson`](file:///C:/roadsafe/data/accident_hotspots.geojson)<br>• [`archive/legacy_v1/results/spatial/phase_3/linear_kde_results.csv`](file:///C:/roadsafe/archive/legacy_v1/results/spatial/phase_3/linear_kde_results.csv) |
| **Objective 2** | Train and evaluate a Random Forest crash-severity model using valid pre-crash features and random, spatial, and temporal validation. | • Indian Random Forest classifier (`india_severity_model.joblib`) was trained using 18 pre-crash features, LORO spatial validation, and Year-grouped validation (Accuracy ~33.8% LORO, ~41.1% Temporal).<br>• **Architectural Disconnect**: The live routing engine does NOT use this model; it uses an XGBoost binary impact classifier on US data.<br>• Top-level `scripts/phase2_modeling.py` contains severe target leakage (`Severity` left in features). | **PARTIALLY IMPLEMENTED (Disconnected from Live Engine)** | • [`scripts/train_india_severity_model.py`](file:///C:/roadsafe/scripts/train_india_severity_model.py)<br>• [`models/india_severity_model.joblib`](file:///C:/roadsafe/models/india_severity_model.joblib)<br>• [`scripts/phase2_modeling.py`](file:///C:/roadsafe/scripts/phase2_modeling.py) |
| **Objective 3** | Explain severity predictions using SHAP and GIS visualizations. | • Backend runs `shap.TreeExplainer` on the single worst-case waypoint along the route, aggregating Lat/Lng into "Location" and reporting signed log-odds with label `(association, not cause)`.<br>• Displayed in DOM sidebar (`ResultsSidebar.jsx`).<br>• **GIS Visualization Gap**: Explanations are not rendered on the GIS map canvas (e.g. as popup attribution glyphs or choropleths). | **IMPLEMENTED (With Visual Restrictions)** | • [`backend/v2_endpoints.py:601-638`](file:///C:/roadsafe/backend/v2_endpoints.py#L601-L638)<br>• [`frontend/src/components/ResultsSidebar.jsx`](file:///C:/roadsafe/frontend/src/components/ResultsSidebar.jsx) |
| **Objective 4** | Assess risk along selected routes and visualize route segments on an interactive map. | • Route waypoints are sampled at ~1 km intervals (max 300 points) and matched against HRI cells via a 3D spherical $k$-d tree within 15 km.<br>• Refuses to score unsupported routes (fail-closed).<br>• **Visualization Gap**: Route polyline on the Leaflet map is rendered in a single uniform color (green/yellow/slate) based on route status, rather than segment-by-segment risk coloring. | **IMPLEMENTED (With Styling Limitation)** | • [`backend/v2_endpoints.py:339-389`](file:///C:/roadsafe/backend/v2_endpoints.py#L339-L389)<br>• [`frontend/src/components/RoadSafeMap.jsx:266-270`](file:///C:/roadsafe/frontend/src/components/RoadSafeMap.jsx#L266-L270) |
| **Objective 5** | Explain factors behind route assessments and support evidence-based safety investigation. | • Incorporates official Maharashtra Police RTI data (47 sites on NH-52, 2023–2025).<br>• Conducts exact conditional multinomial trend tests with Benjamini-Hochberg FDR control ($q=0.10$) and Garwood Poisson CIs.<br>• Explicitly warns users about lack of AADT traffic volume denominators and Regression to the Mean (RTM). | **IMPLEMENTED & VERIFIED** | • [`frontend/src/components/AccountabilityPanel.jsx`](file:///C:/roadsafe/frontend/src/components/AccountabilityPanel.jsx)<br>• [`backend/v2_endpoints.py:254-297`](file:///C:/roadsafe/backend/v2_endpoints.py#L254-L297)<br>• [`data/india_rti_blackspots.geojson`](file:///C:/roadsafe/data/india_rti_blackspots.geojson) |

---

## 5. TEST, BUILD & REPRODUCIBILITY RESULTS

All test commands and builds were executed directly against the workspace. Exact exit codes and results:

```
========================================================================================
COMMAND RUN                                           EXIT CODE   DURATION   RESULT
========================================================================================
pytest tests/ -v                                      0 (PASS)    3.90s      48 passed
pytest (unscoped)                                     1 (FAIL)    25.45s     1 failed, 50 passed
npm run build (in frontend/)                          0 (PASS)    0.73s      Vite bundle built
npx playwright test (in frontend/)                    1 (FAIL)    1.12s      Connection Refused (3 tests)
python scripts/check_test_leakage.py                  0 (PASS)    0.34s      0 leakage violations
python scripts/check_frontend_contract.py             0 (PASS)    0.28s      100% (9/9) contract match
python scripts/test_domain_routes.py                  0 (PASS)    0.41s      9/9 domain routes passed
python scripts/train_india_severity_model.py          0 (PASS)    2.15s      Model trained & evaluated
python scripts/reproduce_validation.py                1 (FAIL)    0.35s      KeyError: 'is_severe'
python scripts/final_evaluation.py                    1 (LOCKED)  0.08s      Lock active (Rule R6)
========================================================================================
```

### Reproducibility Gaps Detailed Evidence:
1. **Unscoped Pytest Failure (`scripts/test_safe_window.py`)**:
   - `FAILED scripts/test_safe_window.py::test_safe_window - requests.exceptions.ConnectionError: HTTPConnectionPool(host='localhost', port=8000)`
   - *Cause:* Pytest discovery defaults to scanning all directories, encountering legacy integration scripts in `scripts/` expecting a live server on port 8000.
2. **Playwright E2E Failure**:
   - `3 failed: tests/e2e.spec.ts:16:7 -> net::ERR_CONNECTION_REFUSED at http://localhost:5173/`
   - *Cause:* `playwright.config.ts` has no `webServer` property to launch Vite/FastAPI before testing.
3. **Reproduction Script Target Error (`scripts/reproduce_validation.py`)**:
   - `KeyError: 'is_severe'` at line 30 in `load_data()`.
   - *Cause:* Expected derived columns are missing from `data/india_chainage_clean.csv`.

---

## 6. PRIORITIZED REMEDIATION PLAN

The following plan outlines the exact sequence of non-destructive actions required to transition RoadSafe from prototype status to defense readiness:

### Phase 1: Academic & Data Integrity Safeguards (Immediate / Pre-Defense)
1. **Quarantine Synthetic CSVs**:
   - Move `data/indian_roads_dataset.csv` and `data/accident_prediction_india.csv` to `archive/synthetic_quarantine/` with a prominent warning README forbidding their use.
2. **Deprecate or Patch `scripts/phase2_modeling.py`**:
   - Rename to `scripts/archive/phase2_modeling_legacy_leakage.py` or prepend a prominent header explaining that it represents an unpatched predecessor superseded by `scripts/phase2_rerun.py`.
3. **Fix `scripts/reproduce_validation.py`**:
   - Align target column derivation (`is_severe = (Accident_Severity == 'Fatal') | (Accident_Severity == 'Grievous')`) to allow one-click examiner metric reproduction.

### Phase 2: Test Suite & Environment Hardening
4. **Configure `pytest.ini`**:
   - Add `pytest.ini` specifying `testpaths = tests` to prevent inadvertent discovery of legacy scripts.
5. **Configure Playwright Dev Server**:
   - Update `frontend/playwright.config.ts` to add a `webServer` block so `npm test` runs end-to-end automatically.

### Phase 3: Scientific Alignment & GIS Map Rendering
6. **Enable Segment-by-Segment Choropleth Rendering**:
   - Update `frontend/src/components/RoadSafeMap.jsx` to style individual `GeoJSON` features by `feature.properties.risk_level` (Red = High, Orange = Medium, Green = Low, Slate = Unsupported) rather than a uniform whole-route color.
7. **Clarify Academic Nomenclature in Defense Documentation**:
   - In the final project report, explicitly document:
     - The difference between **injury severity modeling** (conducted on the Indian concession dataset using Random Forest, offline) and **traffic delay impact modeling** (conducted on the US network using XGBoost, live prototype).
     - The distinction between **1D linear chainage KDE** (scipy gaussian KDE on highway milestones) and **2D spatial grid cell concentration** (Empirical Bayes on 0.1° cells).

---

## 7. EXPLICIT GO/NO-GO CRITERIA PER OBJECTIVE

```
+-------------------------------------------------------------------------------------------------------+
| OBJECTIVE 1: Hotspots & KDE                                                                           |
| [NO-GO] If presented as a continuous 2D planar GIS KDE on Indian roads.                               |
| [GO]    If accurately presented as: (1) 0.1° Empirical Bayes cell concentration index on US Kaggle    |
|         data, and (2) 1D linear chainage KDE on Indian highway corridors.                             |
+-------------------------------------------------------------------------------------------------------+
| OBJECTIVE 2: Random Forest Crash-Severity Model                                                       |
| [NO-GO] If claimed that the live web application runs the Random Forest model on Indian driving routes|
| [GO]    If presented as an offline research study using LORO spatial and temporal validation on      |
|         Indian concession data, while the web app demonstrates an engineering prototype with XGBoost. |
+-------------------------------------------------------------------------------------------------------+
| OBJECTIVE 3: SHAP Explainability & Visualizations                                                     |
| [NO-GO] If claimed that SHAP attributions prove causal mechanisms for road accidents.                 |
| [GO]    If presented as local TreeSHAP attributions on the representative peak waypoint, explicitly   |
|         labeled as observational associations.                                                        |
+-------------------------------------------------------------------------------------------------------+
| OBJECTIVE 4: Route Risk Assessment & Interactive Map                                                  |
| [NO-GO] If presented as estimating personal crash probability along arbitrary global roads.           |
| [GO]    If presented as a fail-closed historical crash-concentration screening tool with strict       |
|         support-surface bounds ($n \ge 30$, 15 km buffer).                                            |
+-------------------------------------------------------------------------------------------------------+
| OBJECTIVE 5: Factor Explanations & Safety Investigation                                               |
| [GO]    FULLY VERIFIED: Official RTI surveillance on NH-52 with exact conditional multinomial testing  |
|         and Benjamini-Hochberg FDR control meets all academic standards.                              |
+-------------------------------------------------------------------------------------------------------+
```

---

## 8. SEPARATION OF VERIFIED FACTS VS. ASSUMPTIONS & UNRESOLVED QUESTIONS

### Verified Facts (Ground Truth in Active Code):
- The active backend router is `backend/v2_endpoints.py` (FastAPI, version 2.0.0).
- The Indian concession microdata contains exactly 3,250 clean records across NH-9 and NH-2, with linear km markers and zero GPS coordinates.
- Official RTI data contains 47 verified black spots on NH-52 (2023–2025) with exact multinomial testing.
- The live route analysis endpoint uses XGBoost (`risk_model.joblib`) with a sigmoid calibrator (`risk_calibrator.joblib`) trained on US Kaggle data.
- The held-out test split under Rule R6 is cryptographically locked in `results/.final_eval_lock.json`.

### Assumptions & Unresolved Questions:
- *Assumption:* It was assumed early in development that Indian highway chainage markers could be mapped to open OSM road geometries. *Reality:* Concession chainage markers lack georeferenced benchmark monuments; mapping them without ground-truth survey data introduces severe spatial distortion.
- *Unresolved Question:* Why was `data/indian_roads_dataset.csv` (20k synthetic rows) created or downloaded into `data/`? While untracked and unused, its provenance remains unexplained.

---

## 9. SINGLE MOST IMPORTANT BLOCKER & NEXT ACTION REQUIRING APPROVAL

### The Single Most Important Blocker:
> **The fundamental architectural disconnect between Academic Objective 2 (Random Forest crash-severity prediction on Indian roads) and the Live Software Implementation (XGBoost traffic-delay impact classification on US roads), driven by the total absence of GPS coordinates in authentic Indian microdata.**

### Next Action Requiring Your Approval:
> **Do you approve proceeding with Phase 1 of the Remediation Plan?**  
> Specifically:
> 1. Quarantining the synthetic CSV files out of `data/`.
> 2. Flagging/archiving `scripts/phase2_modeling.py` so the target leakage bug is isolated.
> 3. Fixing `scripts/reproduce_validation.py` to allow seamless metric reproduction of the Indian Random Forest model.
> 4. Updating `pytest.ini` to lock test discovery to `tests/`.
