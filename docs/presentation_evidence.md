# RoadSafe — Presentation Evidence

*Compiled for B.Tech Major Project Faculty Demonstration*  
*Execution Date: 2026-09-11 (Verified via clean terminal pipeline & notebook execution)*

---

## 1. Project Status

**Phase 1 — Accident Severity Classification ML Module: COMPLETED**  
*(Note: 50% implementation refers strictly to overall project scope completion, not model accuracy).*

---

## 2. Implemented Multi-Stage Pipeline

```text
Raw Highway Dataset (Accdataset_hk_PS_BAEL_Combined.csv)
       │
       ▼
Data Audit & Quality Cleaning (1 corrupt record removed, chainages parsed)
       │
       ▼
Leakage-Controlled Feature Engineering (17 safe incident-time features)
       │
       ▼
Preprocessing Pipeline (Median imputation for numeric, mode for categorical, OneHotEncoding)
       │
       ▼
Baseline Models Comparison (Training-only 5-fold Stratified CV; test set untouched)
       │
       ▼
Class Imbalance Handling Experiments (Class weights, Balanced RF, SMOTENC)
       │
       ▼
Hyperparameter Tuning (RandomizedSearchCV on training CV)
       │
       ▼
Model Selection (Tuned Random Forest chosen on CV Macro F1: 0.3755)
       │
       ▼
Validation Beyond Random Split (Temporal, Spatial GroupKFold, Leave-Highway-Out)
       │
       ▼
Final Holdout Evaluation (Single evaluation on untouched 20% test set)
       │
       ▼
Explainability & Feature Importance (Native MDI, Permutation, SHAP TreeExplainer)
       │
       ▼
Model Persistence (Serialized to models/roadsafe_severity_model.joblib)
       │
       ▼
Reload & Unseen Prediction Verification (notebooks/09_saved_model_test.ipynb PASSED)
```

---

## 3. Verified Experimental Evidence

### A. Dataset & Leakage Control
- **Primary Source:** `data/raw/Accdataset_hk_PS_BAEL_Combined.csv` (Pune–Solapur & HK highway sections, 2013–2018).
- **Raw Observations:** 3,253 rows × 35 columns.
- **Corrupt Records Filtered:** 1 record removed (`Year=2103`, Sl No 99).
- **Usable Dataset:** 3,252 rows × 43 columns (after derived feature creation).
- **Target Variable:** `Accident_Severity_C` (1: Fatal [8.4%], 2: Grievous Injury [37.3%], 3: Minor Injury [38.4%], 4: No Injury [15.8%]).
- **Features Used (17 Safe Predictive Features):**
  - *Numerical (8):* `Year`, `Month`, `DayOfMonth`, `Day_of_Week`, `Hour`, `IsNight`, `Chainage_km`, `Number_of_Vehicles`.
  - *Categorical (9):* `TimePeriod`, `Accident_Location_A`, `RoadSide`, `Road_Feature_E`, `Road_Condition_F`, `Intersection_Type_G`, `Weather_Conditions_H`, `Vehicle_Type_Involved_J_V1`, `Vehicle_Type_Involved_J_V2`.
- **Target Leakage Fields Excluded:**
  - `Classification_of_Accident_C1/C2/C3` (Direct target proxy).
  - `Number_of_Casualties_*` and `Number_of_Casualties` (Post-accident medical outcomes).
  - `Nature_of_Accident_B1/B2/B3` (Post-incident outcome characterization).
  - `Causes_D1-D5` & `Remarks` (Post-investigation reporting).
  - `Sl No`, `Accident_Index` (Arbitrary identifiers).

### B. Baseline Models (Training-Only 5-Fold Stratified CV)
*Evaluated strictly on training data (n=2,601) to protect holdout test integrity.*

| Model | CV Macro F1 | CV Accuracy | CV Balanced Acc |
|---|---|---|---|
| DummyClassifier (Stratified) | 0.2340 ± 0.0061 | 0.3045 | 0.2340 |
| Logistic Regression | 0.3020 ± 0.0170 | 0.3237 | 0.3380 |
| Random Forest (default balanced) | 0.3130 ± 0.0078 | 0.4383 | 0.3421 |
| HistGradientBoosting | 0.3270 ± 0.0157 | 0.4283 | 0.3340 |
| XGBoost | 0.3391 ± 0.0179 | 0.4348 | 0.3450 |

### C. Imbalance Handling Experiments (Training-Only 5-Fold CV)
- **RF (No Balancing):** CV Macro F1 = 0.3085 ± 0.0118
- **RF (`class_weight='balanced'`):** CV Macro F1 = 0.3154 ± 0.0067
- **RF (`class_weight='balanced_subsample'`):** CV Macro F1 = 0.3103 ± 0.0080
- **BalancedRandomForest (Downsampling):** CV Macro F1 = 0.3290 ± 0.0136
- **RF + SMOTENC (Ordered Imputation → SMOTENC → Encoding):** CV Macro F1 = 0.3507 ± 0.0180 *(Successfully executes without NaNs).*

### D. Hyperparameter Tuning & Model Selection
- **Random Forest (Tuned via RandomizedSearchCV):** **CV Macro F1 = 0.3755 ± 0.0198**, CV Balanced Acc = 0.3765.
  - *Best Parameters:* `n_estimators=300`, `min_samples_split=10`, `min_samples_leaf=2`, `max_features=0.5`, `max_depth=None`, `class_weight='balanced_subsample'`.
- **HistGradientBoosting (Tuned):** CV Macro F1 = 0.3502 ± 0.0167, CV Balanced Acc = 0.3461.
- **XGBoost (Tuned):** CV Macro F1 = 0.3356 ± 0.0187, CV Balanced Acc = 0.3360.
- **Selected Primary Model:** Tuned Random Forest.

### E. Robustness & Validation Beyond Random Split
1. **Temporal Validation (Train on 2013–2016 [n=1,742], Test on 2017 [n=1,242]):**
   - Temporal Macro F1: **0.3314** | Accuracy: **0.4082**
   - *Finding:* A drop of ~4.4% in Macro F1 compared to random split CV indicates temporal distribution drift.
2. **Leave-Highway-Out Validation:**
   - *Train on PS/BAEL (n=2,741) → Test on HK (n=511):* Macro F1 = **0.3171**, Accuracy = **0.4736**.
   - *Train on HK (n=511) → Test on PS/BAEL (n=2,741):* Macro F1 = **0.2881**, Accuracy = **0.3426**.
3. **Spatial Grouped Validation (5-Fold GroupKFold across 42 spatial 10-km clusters):**
   - Spatial CV Macro F1: **0.3458 ± 0.0186** | Accuracy: **0.4394 ± 0.0231**.
4. **Spatial Reuse Quantification in 80/20 Random Split:**
   - 318 / 651 test records (48.8%) share exact highway + parsed chainage with training records.
   - 560 / 651 test records (86.0%) are within 0.1 km (100 meters) of a training observation.
   - *Conclusion:* Explains why random CV scores are higher and demonstrates the necessity of grouped spatial validation.

### F. Final Holdout Evaluation (651 Unseen Test Samples)
- **Overall Test Accuracy:** **0.4639** (46.4% vs 30.5% dummy baseline)
- **Balanced Accuracy:** **0.3544**
- **Macro F1 Score:** **0.3495** (vs 0.2340 dummy baseline)
- **Weighted F1 Score:** **0.4554**
- **Fatal Class (Minority) Performance:**
  - Precision: **0.0714**
  - Recall: **0.0364** (2 / 55 fatal cases correctly predicted)
  - F1-Score: **0.0482**
- **Error Analysis:**
  - 349 total errors (53.6%).
  - Grievous Injury vs Minor Injury confusion accounts for 132 errors (37.8% of all errors).
  - Fatal accidents were primarily misclassified as Grievous (25 cases) or Minor (14 cases).

### G. Model Explainability & Artifact Verification
- **Model-Native MDI Top Features:** `Chainage_km` (0.2104), `DayOfMonth` (0.1216), `Hour` (0.1084), `Month` (0.0942), `Day_of_Week` (0.0708).
- **Permutation Importance Top Features:** `Chainage_km` (0.0448), `Vehicle_Type_Involved_J_V1` (coded trucks/buses), `Number_of_Vehicles`, `Hour`.
- **SHAP TreeExplainer:** Global summary and bar plots generated on training samples; local waterfall plots demonstrate individual risk factor attributions.
- **Model Serialization:**
  - `models/roadsafe_severity_model.joblib` (16.8 MB)
  - `models/model_metadata.json`
- **Reload Verification:** `notebooks/09_saved_model_test.ipynb` executed top-to-bottom; loads model from disk and predicts on unseen records with exact reproducibility.
