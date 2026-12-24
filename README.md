# RoadSafe — Explainable Spatial-Temporal Route-Level Road Safety Assessment

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![React 19](https://img.shields.io/badge/react-19-cyan.svg)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/pytest-70%20passed-brightgreen.svg)](tests/)
[![E2E](https://img.shields.io/badge/playwright-13%20passed-brightgreen.svg)](results/e2e/)
[![Contract](https://img.shields.io/badge/Contract-2.0%20Frozen-blue.svg)](docs/openapi.json)

> **Academic Major Project (B.Tech Information Technology):** Explainable Spatial-Temporal Route-Level Road Safety Assessment Using Multi-Source Data and Machine Learning.  
> **Scientific Release Verdict:** **Verified Production Audit Baseline**. Sourced from published Zenodo incident microdata (`10.5281/zenodo.7773156`) with audited quarantine ledger, continental US pre-crash observations (500,000 clean records), Maharashtra Highway Police RTI disclosure records (47 sites on NH-52, 2023–2025), and MoRTH 2024 national statistics.

---

## 1. Research Problem & Core Objectives

Road traffic injuries represent an acute public health crisis globally and in India. According to the Ministry of Road Transport and Highways (MoRTH) *Road Accidents in India 2024* report, over 487,707 accidents and 177,175 fatalities occurred in a single calendar year across 36 States and Union Territories (averaging 485 deaths per day). While National Highways comprise only ~2.0% of the Indian road network, they account for over 35% of fatal collisions.

### Core Objectives
1. **Real GIS Spatial Hotspot Analysis (O1):** Continuous 2D Kernel Density Estimation (haversine metric, 350.0 km macro regional / 5.0 km localized cluster spatial-block CV bandwidth) across 11,515 active raster points; 1D linear chainage Gaussian KDE (0.50 km bandwidth) for Indian highway microdata (NH-9 and NH-2); fatality-weighted KDE for NH-52 RTI surveillance sites (labeled *"sites, not crashes"*).
2. **Strict Pre-Crash Severity Modeling (O2):** Random Forest classifier trained strictly on 22 pre-crash physical variables (zero lat/lng coordinate memorization, zero month collection drift, zero post-crash leakage). Evaluated across Spatial State GroupKFold (ROC-AUC 0.618), Spatial Block CV (ROC-AUC 0.628), and Temporal Holdout (ROC-AUC 0.616, Lift@5% 2.09x).
3. **Platt Probability Calibration:** Platt sigmoid scaling reducing Expected Calibration Error to 0.0170, aligning predicted probability with true empirical base rates on 100% held-out test data.
4. **TreeSHAP Explainability (O3):** Physical feature attributions (`IsNight`, `Temperature`, `Hour`, `Crossing`, `Traffic_Signal`) with signed direction and explicit governance disclaimer (`association, not cause`).
5. **Fail-Closed Route Risk Engine (R1, R2, R3):** Real route geometry split into equidistant segments; segment color driven strictly by calibrated ML probability quantiles ($\tau_{50}, \tau_{80}, \tau_{95}$); dynamic OSM corridor infrastructure; fail-closed rejection for out-of-domain queries without guessing.
6. **Civic Accountability & Decision Support (R4):** 47 monitored Maharashtra Police RTI black spots evaluated via exact Garwood 95% Poisson confidence intervals, conditional multinomial trend tests ($q=0.10$ FDR), prioritized engineering countermeasures, and one-click CSV export.

---

## 2. System Architecture & Dual-Engine Design

```mermaid
graph TD
    User[User Input: Origin, Destination, Hour, Weather, Travel Date] --> Provider[Provider Layer: LiveGeocoder / FixtureGeocoder]
    Provider --> Router[Router Layer: LiveRouter / FixtureRouter]
    Router --> DomainGate{3D Spherical KDTree Support Check<br/>15 km Threshold}

    DomainGate -->|>= 80% Route Covered| Supported[Status: Fully Supported<br/>Continental US Benchmark]
    DomainGate -->|20% - 80% Route Covered| Partial[Status: Partial<br/>Trans-Boundary Corridors]
    DomainGate -->|< 20% Covered| Unsupported[Status: Unsupported<br/>Fail-Closed No Scores]

    Supported --> OSMQuery[OSM Overpass Infrastructure Extraction<br/>Traffic Signal, Crossing, Junction, Stop]
    OSMQuery --> CalibratedML[Random Forest Model of Record + Platt Calibrator<br/>500,000 Records, Pre-Crash Only]
    CalibratedML --> QuantileColor[Quantile-Driven Segment Color<br/>Tau50=0.0231, Tau80=0.0357, Tau95=0.0558]
    CalibratedML --> TreeSHAP[TreeSHAP Signed Physical Attribution<br/>'association, not cause']
    CalibratedML --> Timing[Diurnal Timing Profile<br/>POST /api/route/timing]

    Unsupported --> RTIIntersect{Intersect NH-52 Corridor?<br/>Within 2 km}
    RTIIntersect -->|Yes| RTIReport[Surfaces Monitored RTI Black Spots<br/>47 Sites, 2023-2025 Fatalities]
    RTIIntersect -->|No| CleanReject[Clean Out of Domain Notice<br/>Zero Metrics Manufactured]

    QuantileColor --> ContractV2[Contract 2.0 Dynamic JSON API]
    TreeSHAP --> ContractV2
    Timing --> ContractV2
    RTIReport --> ContractV2
    CleanReject --> ContractV2
    ContractV2 --> ReactUI[Single-Level React SPA: Home, Route, Dashboard, Hotspots, ML Eval, Provenance]
```

### 2.1 Authoritative Dataset Inventory

| Dataset | Provenance & Records | Role in RoadSafe | Strict Boundary Exclusions |
| :--- | :--- | :--- | :--- |
| **US Accidents (2016–2023)** | Sobhan Moosavi et al., $N=500,000$ clean pre-crash records | Methodology benchmark for 2D KDE, Random Forest severity classification (`Severity == 4`), Platt calibration, and route risk demo | Cannot determine personal bodily injury or physiological trauma (traffic-delay impact proxy only) |
| **Indian Highway Concessions** | Khanum, Roy 2023 (Zenodo 7773156), $N=3,250$ verified incidents | Linear 1D chainage microdata for corridor hotspot persistence on NH-9 and NH-2 | Strictly prohibited from lat/lon interpolation (1D linear strip-map only) |
| **Maharashtra Police RTI** | Maharashtra Highway Police RTI Disclosure, 47 monitored sites | Administrative site surveillance and Garwood Poisson confidence intervals on NH-52 | Labeled "sites, not crashes"; excluded from micro-routing inference |
| **MoRTH 2024 National Report** | Ministry of Road Transport and Highways, 36 States/UTs (487,707 accidents, 177,175 deaths) | National accident/fatality baseline and interactive state rankings | Macro administrative statistics only; cannot score local road segments |
| **Quarantined Synthetic Data** | `indian_roads_dataset.csv` & `accident_prediction_india.csv` | Isolated in `data/rejected/` for audit verification | Strictly forbidden from all model training, metrics, or research claims |

---

## 3. Cryptographic Verification & Authoritative Metrics

- **Model SHA-256:** `cd9237190e780f7cd501148f8d6e379792bf69ea37c0444e24332d4de0d41e54`
- **Calibrator SHA-256:** `363363297a39d614a396659c170fa2aab833ef91829e02eea9c4ffd84d4b72d7`
- **Target Variable:** `Severity == 4` ("crash impact severity (US Accidents traffic-delay proxy)")
- **Base Prevalence:** 2.668% (13,340 severe impact incidents / 500,000 records)

### Validation Summary Matrix
- **Spatial State GroupKFold (5 Folds):** ROC-AUC = **0.6179**, PR-AUC = **0.0490** (vs. 0.0267 base), Balanced Acc = 57.53%, Severe Recall = 42.68%, Lift@5% = **1.68x**
- **Spatial Block CV (3.0° Blocks):** ROC-AUC = **0.6280**, PR-AUC = **0.0477**, Balanced Acc = 58.32%, Severe Recall = 43.10%, Lift@5% = **1.65x**
- **Temporal Holdout (2016–19 $\to$ 2021–23):** ROC-AUC = **0.6155**, PR-AUC = **0.0341** (vs. 0.0219 base), Balanced Acc = 58.08%, Severe Recall = 48.23%, Lift@5% = **2.09x**, Lift@10% = **1.84x**
- **Reconciled Holdout Confusion Matrix ($\tau=0.50$):** TN = 122,360, FP = 57,785, FN = 2,092, TP = 1,949 across 184,186 test crashes.
- **Platt Calibration:** Prior-only constant Brier = 0.0215 $\to$ Calibrated Brier = **0.0223** (evaluated on held-out test data), Calibrated ECE = **0.0170**
- **NH-2 Hotspot Persistence (km 398–521):** Early top 10% 500m segments capture **25.0%** of later crashes (**2.50x concentration** over 10.0% random baseline)
- **NH-9 Hotspot Persistence (km 144–249):** Early top 10% 500m segments capture **15.3%** of later crashes (**1.53x concentration** over 10.0% random baseline)

---

## 4. Quick Start & Execution

### 4.1 Prerequisites
- Python 3.11+ (Python 3.13 tested)
- Node.js 18+ (Node 22 tested)
- PowerShell (Windows) or Bash (Linux/macOS)

### 4.2 Start Backend API
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
API Documentation: `http://localhost:8000/docs`. Dynamic Metadata: `http://localhost:8000/api/meta`.

### 4.3 Start Frontend SPA
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open `http://localhost:5173` in your browser.

### 4.4 Automated Test Suites
```powershell
# 1. Run all 70 Python unit, contract and integrity tests
python -m pytest --cache-clear

# 2. Run all 13 Playwright End-to-End browser tests (J1-J13)
cd frontend
npx playwright test tests/e2e.spec.ts

# 3. Run Responsive Viewport Audits (390px, 1366px, 1920px)
npx playwright test tests/responsive.spec.ts
```

---

## 5. Comprehensive Documentation Index

- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Comprehensive engineering progress and audit defect remediation ledger.
- [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) — Complete major project report with objective-by-objective evidence table.
- [`VIVA.md`](VIVA.md) — Comprehensive viva defense guide (40 examiner questions and rigorous technical answers).
- [`MODEL_CARD.md`](MODEL_CARD.md) — Authoritative machine learning model card with cryptographic checksums and training specs.
- [`DATA_CARD.md`](DATA_CARD.md) — Multi-dataset provenance, collection lineage, and boundary constraints.
- [`data/rejected/README.md`](data/rejected/README.md) — Quarantine ledger for rejected synthetic and corrupted datasets.
- [`CONTRACT.sha256`](CONTRACT.sha256) — Cryptographic seal for API Contract 2.0.
- 
## My Contribution – Deployment & Release Engineering

RoadSafe was developed collaboratively. My primary contribution focused on deployment, configuration, and release engineering.

**Responsibilities:**
- Published and maintained the project repository on GitHub.
- Prepared and verified the React + Vite frontend production build.
- Deployed the frontend application using Vercel.
- Configured Docker-based deployment for the FastAPI backend.
- Deployed the backend API on Render.
- Verified the deployed backend using its API health endpoint.

**Deployment Links:**
- Frontend: https://road-safe-ai-psi.vercel.app
- Backend API: https://roadsafe-backend-620b.onrender.com
- API Health Check: https://roadsafe-backend-620b.onrender.com/api/health

**Note:** The backend is deployed and its health endpoint is accessible. Some machine-learning prediction features are not currently active because their required model artifacts are not loaded.
