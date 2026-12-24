# ROADSAFE DATA CARD
**Project:** RoadSafe — Explainable Spatial-Temporal Route-Level Road Safety Assessment Using Multi-Source Data and Machine Learning  
**Version:** 3.2.0 (Audited Provenance, Single Source of Truth & Fail-Closed Scoped)  
**Last Updated:** October 30, 2026  

---

## 1. Authoritative Dataset Inventory & Provenance

RoadSafe synthesizes verified geographic, administrative, and incident microdata across audited international methodology benchmarks, real Indian highway corridors, and civic surveillance disclosures:

| Dataset Identifier | File Path | Records / Dimensions | Geographic Scope | Temporal Scope | Provenance & Authority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **US Accidents Pre-Crash Dataset (Methodology Benchmark)** | `data/us_accidents_features.csv` | 500,000 clean records, 22 pre-crash physical variables | Continental United States (49 audited states, surveyed GPS coordinates) | 2016–2023 | Sobhan Moosavi et al., Kaggle / Decennial Corpus. Methodology surface for 2D KDE, Random Forest severity model, Platt calibration, and route risk demo. |
| **Indian Highway Concession Microdata** | `data/india_chainage_clean.csv` | 3,250 verified crash records, 49 variables | PSRDCL on NH-9 (Pune–Solapur, MH, km 144.4–249.0; 1,396 records) & BAEL on NH-2 (Barwa-Adda–Panagarh, JH/WB, km 398.24–521.125; 1,854 records) | 2013–2018 | Published Zenodo Record DOI `10.5281/zenodo.7773156` (Humera Khanum et al., F1000Research, March 2023). Linear strip-map microdata only. |
| **Quarantine Exclusion Ledger** | `data/exclusion_ledger.csv` | 3 quarantined records | Sl No 99 (year 2103), Sl No 590 (missing chainage), Sl No 2463 (out-of-bounds chainage 574.1 km) | 2013–2018 | RoadSafe Automated Data Quality Audit; resolves 3,253 raw rows $\to$ exactly 3,250 clean rows. |
| **Maharashtra Police RTI Black Spot Surveillance** | `data/india_rti_blackspots_nh52.csv`, `data/india_rti_blackspots.geojson` | 47 monitored black spot locations, 15 attributes | NH-52 (Dhule, Chhatrapati Sambhajinagar, Jalna, Beed, Dharashiv), Maharashtra | 2023–2025 (Annual) | Official Right to Information (RTI) response, Maharashtra Highway Police. Labeled "sites, not crashes". |
| **MoRTH 2024 National Crash Statistics** | `data/morth/` | 36 States & Union Territories (487,707 crashes, 177,175 deaths) | National India (State & UT administrative aggregates) | 2024 Calendar Year | Ministry of Road Transport and Highways (MoRTH), Govt of India. Benchmark choropleth and state rankings. |
| **Quarantined Synthetic & Corrupted Datasets** | `data/rejected/indian_roads_dataset.csv` & `data/rejected/accident_prediction_india.csv` | 20,000 synthetic rows + 1,000 corrupt rows | Fabricated / Incoherent coordinates | N/A | Quarantined in `data/rejected/`. Strictly excluded from model training, validation, or research claims. |

---

## 2. Spatial Representations & Zero Fake Coordinates Guarantee

### 2.1 2D Haversine Spatial KDE (US Methodology Surface)
- **Model File:** `models/us_spatial_kde.joblib`
- **Output Grid:** `data/us_spatial_kde_grid.json` (11,515 active density cells)
- **Bandwidth Selection:** Selected via 5-fold spatial-block cross-validated log-likelihood across 106 3.0° geographic blocks. Optimal bandwidth: **350.0 km regional macro / 5.0 km localized cluster** ($0.0549\text{ rad}$).
- **Density Units:** Rendered in continuous density units (crashes per $1,000\text{ km}^2$).
- **Concentration Grid:** `data/accident_hotspots.geojson` (11,894 cells with $n \ge 30$) labeled **"Crash Concentration Percentile (Historical Count Grid)"**.

### 2.2 1D Linear Chainage Strip-Map (Indian Corridors)
- **Model Output:** `data/india_chainage_kde.json` (Gaussian KDE with 0.50 km bandwidth)
- **Prohibited Operation:** Proportional geometric lat/lon interpolation without physical geodetic monuments is strictly prohibited.
- **Visual Representation:** Rendered exclusively as a 1D linear corridor strip visualizer (km 144–249 on NH-9 and km 398–521 on NH-2).
- **Verified Persistence Signal:** NH-2 early top 10% 500m segments capture **25.0%** of later crashes (2.50x random chance); NH-9 captures **15.3%** (1.53x random chance).

### 2.3 RTI Administrative Surveillance (NH-52)
- 47 police-monitored high-fatality locations along NH-52.
- Evaluated via exact Garwood 95% Poisson confidence intervals and conditional multinomial trend testing with Benjamini-Hochberg FDR control ($q=0.10$).
- Explicitly disclaimed: Represents administrative site surveillance, not individual crash telemetry.

---

## 3. Pre-Crash Feature Isolation & Zero Leakage

1. **Pre-Crash Variables Only (22 Physical Features):**
   - Temporal: `Hour`, `DayOfWeek`, `IsWeekend`, `IsNight`.
   - Atmospheric: `Temperature(F)`, `Humidity(%)`, `Visibility(mi)`, `Wind_Speed(mph)`, and 6 normalized weather dummies.
   - Roadway Infrastructure: `Junction`, `Traffic_Signal`, `Crossing`, `Stop`, `Railway`, `Station`, `Give_Way`, `Bump`.
2. **Strict Exclusions:**
   - Raw `Start_Lat` and `Start_Lng` are excluded to eliminate coordinate memorization.
   - `Month` is excluded to eliminate longitudinal collection drift.
   - All post-crash consequence variables (fatalities, casualties, duration, towing) are strictly forbidden.
3. **Correlation Integrity:**
   - All input feature correlations with the severe impact target satisfy $|r| \le 0.05$.

---

## 4. Target Definition & Bodily Injury Limitation

- **Target Variable:** `Severity == 4` ("crash impact severity (US Accidents traffic-delay proxy)").
- **Prevalence:** 2.668% (13,340 severe impact incidents / 500,000 records).
- **Defensible Proxy Explanation:** In US Accidents, `Severity == 4` indicates prolonged highway disruption, multi-lane road closure, and major traffic delay. It is a defensible proxy for high-impact roadway incidents.
- **Explicit Bodily Injury Limitation:** This dataset records police/DOT traffic delay impact, NOT physiological trauma or bodily injury. It cannot predict personal injury, AIS scores, or passenger survival.

---

## 5. Fail-Closed Geographic Policy

| Geography / Corridor | Permitted Operations | System Behavior |
| :--- | :--- | :--- |
| **Continental United States** | Demonstration Benchmark | Supported via Platt-calibrated Random Forest model (`risk_model.joblib`) with OSM corridor infrastructure. |
| **Indian Concessions (NH-9, NH-2)** | Linear Strip Analytics | 1D chainage strip-map only; runtime routing prediction is **DISABLED (`unsupported`)**. |
| **NH-52 Maharashtra Corridor** | Administrative Surveillance | Supported for civic accountability via 47 official police RTI black spots. Predictive ML routing disabled. |
| **Unmonitored Roads (e.g. Paris-Berlin, Delhi-Agra)** | None | **FAIL-CLOSED:** Explicitly returns `status: "unsupported"` with zero scores manufactured. |
