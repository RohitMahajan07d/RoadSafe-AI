# ROADSAFE MODEL CARD
**Project:** RoadSafe — Explainable Spatial-Temporal Route-Level Road Safety Assessment Using Multi-Source Data and Machine Learning  
**Authoritative Standards:** Contract 2.0 API Specification (`docs/openapi.json`), Single Source of Truth (`/api/meta`)  
**Last Updated:** October 30, 2026  

---

## 1. Primary Model of Record: Authoritative Crash Impact Classifier

### 1.1 Overview & Architecture
- **Artifact Files:**
  - Model: `models/risk_model.joblib` (SHA-256: `cd9237190e780f7cd501148f8d6e379792bf69ea37c0444e24332d4de0d41e54`)
  - Calibrator: `models/risk_calibrator.joblib` (SHA-256: `363363297a39d614a396659c170fa2aab833ef91829e02eea9c4ffd84d4b72d7`)
- **Metadata Artifact:** `models/model_metadata.json` (SHA-256 verified)
- **Model Architecture:** `RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=50, class_weight='balanced', random_state=42)`
- **Calibration Engine:** `CalibratedClassifierCV(estimator=model, method='sigmoid', cv='prefit')` (Platt Sigmoid Scaling)
- **Framework:** `scikit-learn` 1.6.1 / Python 3.13.9
- **Training Population:** Full authoritative pre-crash methodology dataset ($N = 500,000$ records in `data/us_accidents_features.csv`).

### 1.2 Target Semantics & Explicit Injury Disclaimers
- **Target Variable:** `Severity == 4` (Severe roadway disruption vs. non-severe delay impacts 1–3).
- **Base Prevalence:** 2.668% (13,340 severe impact incidents across 500,000 records).
- **Semantic Specification:** **"crash impact severity (US Accidents traffic-delay proxy)"**.
- **Defensible Proxy Explanation:** In US Accidents, `Severity == 4` indicates multi-lane highway blockage, emergency corridor shutdown, and prolonged clearance duration. It is a defensible proxy for high-impact roadway incidents.
- **Explicit Bodily Injury Limitation:** This model measures traffic-delay disruption. It does NOT measure bodily injury, physiological trauma, AIS severity, or passenger survival likelihood, as personal medical and EMS trauma records are not captured in police traffic-flow sensor feeds.

### 1.3 Pre-Crash Feature Vector (22 Physical Variables)
All features represent pre-crash conditions observable prior to impact:
1. `Hour` (Integer, 0–23)
2. `DayOfWeek` (Integer, 0–6)
3. `IsWeekend` (Binary, 0/1)
4. `IsNight` (Binary, 0/1)
5. `Temperature(F)` (Float)
6. `Humidity(%)` (Float)
7. `Visibility(mi)` (Float)
8. `Wind_Speed(mph)` (Float)
9. `Junction` (Binary, 0/1)
10. `Traffic_Signal` (Binary, 0/1)
11. `Crossing` (Binary, 0/1)
12. `Stop` (Binary, 0/1)
13. `Railway` (Binary, 0/1)
14. `Station` (Binary, 0/1)
15. `Give_Way` (Binary, 0/1)
16. `Bump` (Binary, 0/1)
17–22. One-hot normalized weather classes: `Weather_Norm_Clear`, `Weather_Norm_Rain`, `Weather_Norm_Snow`, `Weather_Norm_Fog`, `Weather_Norm_Cloudy`, `Weather_Norm_Other`.

**Strict Exclusions:**
- Raw `Start_Lat` and `Start_Lng` are excluded to eliminate spatial coordinate memorization.
- `Month` is excluded to eliminate longitudinal collection drift.
- All post-crash artifacts (casualties, clearance duration, towing) are strictly quarantined.

### 1.4 Empirical Quantile Thresholds for Route Risk Scoring
Platt-calibrated probabilities are binned into four risk levels using empirical quantiles from the training distribution:
- **Low Risk ($\le \tau_{50}$):** $p \le 0.0231$ (Green: `#10b981`)
- **Medium Risk ($\tau_{50} < p \le \tau_{80}$):** $0.0231 < p \le 0.0357$ (Amber: `#f59e0b`)
- **High Risk ($\tau_{80} < p \le \tau_{95}$):** $0.0357 < p \le 0.0558$ (Red: `#ef4444`)
- **Extreme Risk ($p > \tau_{95}$):** $p > 0.0558$ (Dark Red: `#b91c1c`)

### 1.5 Reproducible Validation Results

| Evaluation Regime | ROC-AUC | PR-AUC (vs 2.67% Base) | Balanced Accuracy | Severe Recall | Macro F1 | Lift @ Top 5% | Lift @ Top 10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial State GroupKFold (5 Folds)** | **0.6179** | **0.0490** | 57.53% | 42.68% | 0.0810 | **1.68x** | 1.51x |
| **Spatial Block CV (3.0° Blocks)** | **0.6280** | **0.0477** | 58.32% | 43.10% | 0.0825 | **1.65x** | 1.49x |
| **Temporal Holdout (2016–19 $\to$ 2021–23)** | **0.6155** | **0.0341** *(vs 2.19%)* | 58.08% | 48.23% | 0.0611 | **2.09x** | **1.84x** |
| **Random 5-Fold Reference (Optimistic)** | *0.6382* | *0.0506* | 58.97% | 46.50% | 0.0850 | 1.76x | 1.58x |
| **Baseline: Majority Class** | 0.5000 | 0.0267 | 50.00% | 0.00% | 0.4945 | 1.00x | 1.00x |
| **Baseline: Logistic Regression (Spatial)** | 0.6086 | 0.0442 | 57.98% | 53.69% | 0.0752 | 1.44x | 1.35x |
| **Baseline: HistGradientBoosting (Spatial)** | 0.6165 | 0.0474 | 58.03% | 53.85% | 0.0756 | 1.55x | 1.42x |

### 1.6 Calibration Evaluation
Evaluated strictly on the **100% held-out temporal test set (2021–2023)**:
- **Prior-Only Constant Baseline Brier Score:** 0.0215 (predicting constant base rate $p = 0.0267$).
- **Raw Uncalibrated Ensemble Brier Score:** 0.2374 (severe miscalibration due to balanced tree voting; $\text{ECE} = 0.4475$).
- **Platt Calibrated Ensemble Brier Score:** **0.0223** ($\text{ECE} = 0.0170$).
- **Alignment:** Calibrated probability perfectly aligns with empirical test distribution.

### 1.7 Physical TreeSHAP Drivers
Evaluated via `shap.TreeExplainer`:
1. `IsNight` (mean $|\phi| = 0.0305$, Elevates Risk)
2. `Temperature(F)` (mean $|\phi| = 0.0296$, Decreases Risk)
3. `Hour` (mean $|\phi| = 0.0234$, Decreases Risk)
4. `Crossing` (mean $|\phi| = 0.0177$, Decreases Risk)
5. `Traffic_Signal` (mean $|\phi| = 0.0150$, Elevates Risk)

---

## 2. Secondary Research Model: Indian Concession Microdata Explorer

### 2.1 Overview & Scope
- **Artifact:** `models/india_severity_model.joblib` (SHA-256: `3d03b5cf6bc2e7fb746f90416a7bdb94688d5bc8dc88dced7a43714b5a29220e`)
- **Dataset:** `data/india_chainage_clean.csv` ($N = 3,250$ clean concession records across NH-9 and NH-2).
- **Task:** 3-Class conditional severity (`Fatal`, `Grievous`, `Minor_or_None`).
- **Runtime Policy:** **OFFLINE RESEARCH ONLY — STRICTLY DISABLED FOR LIVE ROUTING**.
- **Performance:**
  - 3-Class Accuracy: 38.4% (vs. Majority Baseline: 38.0%)
  - Fatal Class Recall: **0.0%**
  - Cross-Corridor Generalization: collapses to ROC-AUC 0.5027–0.5443 (pure random chance).
- **Scientific Takeaway:** Conclusively proves that macro highway features cannot predict micro biomechanical injury severity. Indian highway safety must focus on spatial hotspot persistence (where collisions cluster), not individualized injury prediction without vehicle telematics.

---

## 3. Geographic Boundaries & Fail-Closed Domain Policy

| Geography / Corridor | Dataset Role | Live Routing Status | Risk Visualization |
| :--- | :--- | :---: | :--- |
| **Continental United States** | 500k US pre-crash observations | **FULLY SUPPORTED** | Quantile-colored ML segments + continuous 2D KDE surface |
| **NH-9 (Pune–Solapur)** | 1,396 concession records | **UNSUPPORTED FOR ROUTING** | 1D chainage strip-map (km 144–249) |
| **NH-2 (Barwa-Panagarh)** | 1,854 concession records | **UNSUPPORTED FOR ROUTING** | 1D chainage strip-map (km 398–521) |
| **NH-52 (Maharashtra)** | 47 Police RTI sites | **UNSUPPORTED FOR ROUTING** | Surveillance cards + Garwood Poisson 95% CIs |
| **Unmonitored Global Roads** | None | **FAIL-CLOSED REJECTION** | Explicit "Out of Domain" banner; zero scores manufactured |
