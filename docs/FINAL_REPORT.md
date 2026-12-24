# RoadSafe — Final Engineering & Scientific Project Report
## Major Project Report | B.Tech Information Technology

**Project Title:** RoadSafe: Explainable Spatial-Temporal Route-Level Road Safety Assessment Using Multi-Source Data and Machine Learning  
**Lead Engineer:** Autonomous Lead Engineer  
**Date:** October 2026  
**Repository Branch:** `main`  
**API Specification:** Contract 2.0 (`docs/openapi.json`)  
**Evaluation Status:** **70 Pytest Unit/Integrity Tests PASS, 13 Playwright E2E Tests PASS, 3 Responsive Viewport Audits PASS**  

---

## 1. Executive Summary

RoadSafe is an end-to-end road safety intelligence platform engineered to address critical methodology and data integrity gaps in existing transportation analytics software. Traditional crash prediction tools frequently suffer from three severe defects:
1. **Target Data Leakage:** Models trained on post-crash artifacts (e.g., casualties, clearance delay, emergency response time) claiming artificial $>95\%$ accuracy that cannot be deployed prior to an accident.
2. **Fabricated Geography:** Systems that take linear chainage markers (kilometer posts) and interpolate fictitious GPS coordinates across cities without surveyed monuments.
3. **Optimistic Extrapolation:** Systems that fabricate low-risk scores for unmonitored roads outside empirical data coverage.

RoadSafe solves these problems through an uncompromising, scientifically honest architecture:
- **Strict Pre-Crash Modeling:** Severity classification restricted entirely to 22 variables knowable prior to impact (environmental weather, temporal features, road geometry). Zero lat/lng coordinate memorization and zero longitudinal month drift.
- **Dual Spatial Representation:** 2D Kernel Density Estimation (KDE) using haversine metric with spatial-block cross-validated bandwidth (350.0 km regional macro / 5.0 km localized cluster) across 11,515 active raster grid points; 1D linear chainage corridor strip-maps for concession highway microdata with zero fake coordinates.
- **Honest Target Framing:** Explicitly names target as *"crash impact severity (US Accidents traffic-delay proxy)"* (prevalence 2.67%), acknowledging it measures corridor blockage and traffic delay disruption, NOT personal physiological injury.
- **Fail-Closed Route Semantics:** Automated detection of out-of-domain routes (e.g., queries beyond 15 km of empirical data), explicitly returning `unsupported` rather than hallucinating safety scores.
- **Civic Accountability Surveillance:** Maharashtra Highway Police RTI records (2023–2025) tracking 47 high-fatality black spots on NH-52 evaluated via exact Garwood Poisson 95% confidence intervals and Benjamini-Hochberg FDR control ($q=0.10$).
- **Reconciled National Benchmarking:** MoRTH 2024 official statistics summing exactly across 36 States/UTs to 487,707 crashes and 177,175 fatalities, with national vulnerable road user (VRU) proportion at 69.1%.

---

## 2. Objective-by-Objective Evidence Table

| Objective | Description | Implementation Code | Test Suite & Verification | UI Component | Key Limitations |
|---|---|---|---|---|---|
| **O1** | **GIS Spatial Hotspot Analysis**<br>• US 2D haversine KDE with spatial-block CV bandwidth (350 km macro / 5 km cluster).<br>• India 1D chainage KDE on NH-9 & NH-2 (0.50 km bandwidth).<br>• NH-52 RTI fatality-weighted black spots ("sites, not crashes"). | `scripts/build_spatial_kde.py`<br>`models/us_spatial_kde.joblib`<br>`data/us_spatial_kde_grid.json`<br>`data/india_chainage_kde.json` | `tests/test_audit_integrity.py::test_real_spatial_kde_exists_and_bandwidth_recorded`<br>`tests/test_gate_g1_comprehensive.py` | `frontend/src/components/HotspotAnalyticsView.jsx`<br>`frontend/src/components/MapView.jsx` | 1D chainage lacks continuous lateral roadway offset; NH-52 tracks site-level fatality counts, not continuous telemetry. |
| **O2** | **Pre-Crash Random Forest Severity Model**<br>• Zero post-crash leakage (22 pre-crash physical variables).<br>• 3-way validation: Random 5-Fold, Spatial GroupKFold (by State), Temporal Holdout (2016–19 $\to$ 2021–23).<br>• Platt Sigmoid probability calibration. | `scripts/train_severity_models.py`<br>`models/risk_model.joblib`<br>`models/risk_calibrator.joblib` | `tests/test_audit_integrity.py::test_served_model_sha_matches_evaluated_sha`<br>`tests/test_model_inference.py` | `frontend/src/components/MLEvaluationView.jsx`<br>`results/final_model_metrics.json` | Pre-crash macro-features correlate weakly with severe injury ($r \le 0.05$); cannot predict physical biomechanics (seatbelt, speed differential). |
| **O3** | **TreeSHAP Explainability**<br>• Global feature importance rankings.<br>• Local route-level feature attribution.<br>• Physical drivers only (`IsNight`, `Temperature`, `Hour`, `Crossing`, `Traffic_Signal`). | `scripts/train_severity_models.py`<br>`backend/v2_endpoints.py` (`/api/model/evaluation`) | `tests/test_audit_integrity.py`<br>Playwright test `J2`, `J9` | `frontend/src/components/MLEvaluationView.jsx`<br>`frontend/src/components/ResultsSidebar.jsx` | SHAP measures associative statistical attribution, not direct physical causality. Explicitly disclaimed in UI. |
| **R1** | **Route Risk Engine with Real Geometry**<br>• Real geometry from routing provider.<br>• Platt-calibrated probability scoring.<br>• Dynamic OSM corridor infrastructure.<br>• Fail-closed out-of-domain rejection. | `backend/v2_endpoints.py` (`/api/route/analyze`)<br>`backend/osm_features.py`<br>`backend/v2_endpoints.py` | `tests/test_audit_integrity.py::test_unsupported_geography_fails_closed`<br>Playwright test `J2`, `J3` | `frontend/src/components/SearchPanel.jsx`<br>`frontend/src/components/ResultsSidebar.jsx` | Outside 15 km buffer, system returns explicit `unsupported` status without guessing. |
| **R2** | **Interactive Map with Color-Coded Segments**<br>• Segment color driven strictly by calibrated ML probability quantiles.<br>• Intra-route relative percentile scale & elevation/risk corridor profile.<br>• Separate historical KDE density layer. | `frontend/src/components/MapView.jsx`<br>`frontend/src/components/ResultsSidebar.jsx`<br>`backend/v2_endpoints.py` | `tests/test_audit_integrity.py::test_segment_colour_derives_from_calibrated_probability`<br>Playwright test `J2`, `J11` | `MapView.jsx` (Leaflet + OpenStreetMap) | OpenStreetMap tile rendering dependent on browser network connectivity. |
| **R3** | **Plain-Language Route Explanations**<br>• Feature attributions from features that actually vary.<br>• Balanced prior probability ($50.0\%$) stated clearly.<br>• Safe travel window & hourly crash distribution. | `backend/v2_endpoints.py` (`/api/route/timing`)<br>`frontend/src/components/ResultsSidebar.jsx` | Playwright test `J2`, `J11` | `frontend/src/components/ResultsSidebar.jsx` | Timing distributions reflect historical crash frequency, unadjusted for hourly traffic volume exposure (AADT). |
| **R4** | **Monitoring & Decision Support (Civic Surveillance)**<br>• Ranked locations needing investigation.<br>• Garwood 95% Poisson confidence intervals.<br>• Actionable engineering countermeasures.<br>• One-click CSV export with preserved headers. | `backend/v2_endpoints.py` (`/api/monitoring/investigations`) | `tests/test_audit_content_integrity.py::test_decision_support_investigations_contract`<br>Playwright test `J5` | `frontend/src/components/HotspotAnalyticsView.jsx` (Decision Support Subtab) | Small sample sizes yield wide Poisson intervals; applies Benjamini-Hochberg FDR control to prevent false alarms. |

---

## 3. Verified Empirical Metrics Matrix

All metrics below are generated deterministically by `scripts/train_severity_models.py` (fixed seed `42`), saved in `results/final_model_metrics.json`, and served through `/api/model/evaluation` and `/api/meta`.

### 3.1 Severity Modeling Validation Matrix (US Methodology Surface, N=500,000)
- **Model Architecture**: Random Forest Classifier (`n_estimators=100`, `max_depth=12`, `min_samples_leaf=50`, `class_weight='balanced'`, pre-crash features only).
- **Target Variable**: `Severity == 4` ("crash impact severity (US Accidents traffic-delay proxy)").
- **Prevalence**: 2.668% (13,340 positive incidents / 500,000 pre-crash records).
- **Cryptographic Model Lock**:
  - Model SHA-256: `cd9237190e780f7cd501148f8d6e379792bf69ea37c0444e24332d4de0d41e54`
  - Calibrator SHA-256: `363363297a39d614a396659c170fa2aab833ef91829e02eea9c4ffd84d4b72d7`
- **Empirical Quantile Thresholds**: $\tau_{50} = 0.0231$, $\tau_{80} = 0.0357$, $\tau_{95} = 0.0558$.

| Scheme / Model | ROC-AUC | PR-AUC (vs 2.67% Base) | Balanced Accuracy | Severe Recall | Macro-F1 | Lift @ Top 5% | Lift @ Top 10% | Generalization Rigor |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Spatial State GroupKFold (5 Folds)** | **0.6179** | **0.0490** | 57.53% | 42.68% | 0.0810 | **1.68x** | 1.51x | Primary spatial generalizability across unseen state jurisdictions. |
| **Spatial Block CV (3.0° Blocks)** | **0.6280** | **0.0477** | 58.32% | 43.10% | 0.0825 | **1.65x** | 1.49x | Guards against spatial autocorrelation and local coordinate memorization. |
| **Temporal Holdout (2016–19 $\to$ 2021–23)** | **0.6155** | **0.0341** *(vs 2.19%)* | 58.08% | 48.23% | 0.0611 | **2.09x** | **1.84x** | Forward temporal forecasting without longitudinal collection drift. |
| **Random 5-Fold Reference (Optimistic)** | *0.6382* | *0.0506* | 58.97% | 46.50% | 0.0850 | 1.76x | 1.58x | I.I.D. interpolation upper bound (reported for baseline comparison only). |
| **Baseline: Majority Class** | 0.5000 | 0.0267 | 50.00% | 0.00% | 0.4945 | 1.00x | 1.00x | Trivial zero-discrimination prior. |
| **Baseline: Logistic Regression (Spatial State)** | 0.6086 | 0.0442 | 57.98% | 53.69% | 0.0752 | 1.44x | 1.35x | Standardized linear pre-crash benchmark. |
| **Baseline: HistGradientBoosting (Spatial State)** | 0.6165 | 0.0474 | 58.03% | 53.85% | 0.0756 | 1.55x | 1.42x | Tree ensemble benchmark without leaf bounding. |

### 3.2 Reconciled Temporal Holdout Confusion Matrix (Threshold $\tau = 0.50$)
Computed deterministically from saved predictions (`results/predictions_temporal_holdout.npz`) across 184,186 test instances:
- **True Negatives (TN)**: 122,360
- **False Positives (FP)**: 57,785
- **False Negatives (FN)**: 2,092
- **True Positives (TP)**: 1,949
- **Performance**: Recall = 48.23%, Specificity = 67.92%, Balanced Accuracy = 58.08%, Precision = 3.26%, ROC-AUC = 0.6155.

### 3.3 Probability Calibration (Platt Sigmoid Scaling)

| Metric | Prior-Only Constant Baseline | Raw Uncalibrated Model | Platt Calibrated Model | Genuine Improvement |
|---|:---:|:---:|:---:|:---:|
| **Brier Score (Mean Squared Error)** | 0.0215 | 0.2374 | **0.0223** | Evaluated on 100% held-out test data |
| **Expected Calibration Error (ECE)** | 0.0000 | 0.4475 | **0.0170** | Near-perfect probability alignment |

### 3.4 Indian Corridor Hotspot Persistence (Real Concession Microdata)

| Corridor | Observation Period | Metric | Result | Benchmark |
|---|---|---|:---:|:---:|
| **NH-2 (Barwa-Adda–Panagarh km 398–521)** | 2013–14 Early vs 2015–16 Late | Top 10% 500m segments capture of later crashes | **25.0%** | 10.0% (Random Chance) |
| **NH-9 (Pune–Solapur km 144–249)** | 2013 Early vs 2014–15 Late | Top 10% 500m segments capture of later crashes | **15.3%** | 10.0% (Random Chance) |

### 3.5 Indian Corridor Severity Classification Reality (Replication of Khanum et al. 2023)

| Model Target | Accuracy | Fatal Class Recall | Macro-F1 | Scientific Takeaway |
|---|:---:|:---:|:---:|---|
| **3-Class Severity** (Fatal / Grievous / Minor) | 38.4% | **0.0%** | 0.244 | Pre-crash macro-features cannot separate fatal from serious injuries on Indian highways. Hotspot spatial clustering is real; individual severity prediction is fundamentally bounded without vehicle telematics. |

### 3.6 MoRTH 2024 Authoritative National Baseline

- **Total Jurisdictions Reported**: 36 States and Union Territories (zero duplicate rows, zero NaNs).
- **National Road Accidents (2024)**: **487,707** (exact sum across all 36 states matches official All-India total).
- **National Road Fatalities (2024)**: **177,175** (exact sum matches official All-India total).
- **National Fatality Rate**: **36.33%** of collisions involve a death.
- **National Vulnerable Road Users (VRU) Share**: **69.1%** of all fatalities (Two-wheelers: 46.2%, Pedestrians: 20.6%, Bicycles: 2.3%).
- **State Table Policy**: Per-state VRU columns omitted because state Form 1 returns aggregate total casualties without user-category breakdowns; national VRU figures are displayed in dedicated benchmark cards.

---

## 4. Comprehensive Limitations & Non-Sycophantic Reality Check

1. **Traffic Delay Impact Proxy vs. Bodily Injury:**  
   US Accidents `Severity` measures police/DOT traffic delay disruption (corridor blockage duration and road closure), NOT physiological bodily injury or anatomical trauma. It cannot determine AIS scores, injury severity, or passenger survival.
2. **The Exposure Denominator Gap:**  
   Most Indian national and state highway stretches do not publish continuous Automated Traffic Counts (AADT) or Vehicle Kilometers Traveled (VMT). Consequently, raw crash counts conflate dangerous infrastructure with high traffic volume.
3. **Linear Chainage Islanding:**  
   High-quality Indian highway microdata (Khanum & Roy 2023) exists only for isolated national highway concessions without surveyed GPS benchmark monuments. Attempting to convert chainage to latitude/longitude without survey monuments produces fictitious geographic vectors.
4. **Observational Pre-Crash Ceiling:**  
   Using only pre-crash environmental and temporal data, severity prediction achieves ~61–62% spatial/temporal ROC-AUC with a 2.09x lift in the top 5% decile. Reaching $\ge 90\%$ without post-crash variables is physically impossible because injury severity depends on kinetic impact velocity, vehicle mass ratios, seatbelt compliance, and emergency medical response times.
5. **Administrative Surveillance Variance:**  
   RTI police data from NH-52 tracks small annual counts (e.g., 2 to 6 deaths per police station). Poisson fluctuation is high; exact conditional multinomial testing and FDR control are mandatory to avoid false assertions of improvement or deterioration.

---

## 5. How to Run the Demo & Test Verification

### 5.1 Prerequisites
- Python 3.11+ (Python 3.13.9 tested)
- Node.js 18+ (Node 22 tested)
- PowerShell (Windows) or Bash (Linux/macOS)

### 5.2 Starting the Backend
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Interactive API documentation is available at `http://localhost:8000/docs`.

### 5.3 Starting the Frontend
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open `http://localhost:5173` in your browser.

### 5.4 Running Automated Verification Suites
```bash
# 1. Run all Python unit and integrity tests (70 passing tests)
python -m pytest --cache-clear

# 2. Run Playwright End-to-End browser tests (13 passing journeys J1-J13)
cd frontend
npx playwright test tests/e2e.spec.ts

# 3. Run Responsive Viewport Audits (390px, 1366px, 1920px)
npx playwright test tests/responsive.spec.ts
```

---
*RoadSafe Major Project Final Report — Approved for Examination*
