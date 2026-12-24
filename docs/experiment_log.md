# RoadSafe — Experiment Log

**Project:** RoadSafe Phase 1 — Severity Classification ML Module  
**Dataset:** `Accdataset_hk_PS_BAEL_Combined.csv` (3,252 usable rows after removing 1 corrupt date record)  
**Split:** 80% train (2,601) / 20% holdout test (651), stratified, `random_state=42`  
**Primary Metric:** Macro F1 (due to severe class imbalance)  
**CV Scheme:** 5-Fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on training data only.

> All results below are from the final verified execution on 2026-09-11 with full test-set discipline.

---

## 1. Baseline Model Experiments (Training-Only 5-Fold CV)

*Test set remained completely untouched during model comparison.*

| Exp ID | Model | Imbalance Handling | CV Accuracy | CV Balanced Acc | CV Macro F1 (mean ± std) | CV Weighted F1 | Decision |
|---|---|---|---|---|---|---|---|
| EXP-001 | DummyClassifier (stratified) | None | 0.3045 | 0.2340 | 0.2340 ± 0.0061 | 0.3045 | Zero-intelligence reference |
| EXP-002 | Logistic Regression | `class_weight='balanced'` | 0.3237 | 0.3380 | 0.3020 ± 0.0170 | 0.3485 | Linear baseline |
| EXP-003 | Random Forest (n=200) | `class_weight='balanced'` | 0.4383 | 0.3421 | 0.3130 ± 0.0078 | 0.4388 | Tree ensemble baseline |
| EXP-004 | HistGradientBoosting | None | 0.4283 | 0.3340 | 0.3270 ± 0.0157 | 0.4312 | Boosting baseline |
| EXP-005 | XGBoost | None | 0.4348 | 0.3450 | 0.3391 ± 0.0179 | 0.4390 | Gradient boosting baseline |

---

## 2. Class Imbalance Handling Experiments (Training-Only 5-Fold CV)

*Evaluating algorithmic weighting, downsampling, and synthetic oversampling.*

| Exp ID | Model | Strategy | Pipeline Ordering | CV Macro F1 (mean ± std) | Decision |
|---|---|---|---|---|---|
| EXP-IMB-01 | Random Forest | No balancing | Standard Preprocessing → RF | 0.3085 ± 0.0118 | Reference |
| EXP-IMB-02 | Random Forest | `class_weight='balanced'` | Standard Preprocessing → RF | 0.3154 ± 0.0067 | Compare |
| EXP-IMB-03 | Random Forest | `class_weight='balanced_subsample'` | Standard Preprocessing → RF | 0.3103 ± 0.0080 | Compare |
| EXP-IMB-04 | BalancedRandomForest | Downsampled bootstrap (`replacement=True`) | Standard Preprocessing → BRF | 0.3290 ± 0.0136 | Stronger minority weighting |
| EXP-IMB-05 | Random Forest + SMOTENC | Synthetic oversampling of minority classes | Imputer → SMOTENC → Encoder → RF | 0.3507 ± 0.0180 | Significant improvement over raw RF |

---

## 3. Hyperparameter Tuning (Training-Only 5-Fold CV)

*RandomizedSearchCV conducted strictly on `X_train`.*

| Exp ID | Model | Search Algorithm | Best Hyperparameters Found | Best CV Macro F1 | Search Time |
|---|---|---|---|---|---|
| EXP-TUNE-01 | Random Forest | RandomizedSearchCV (20 iter, 5 folds) | `{'n_estimators': 300, 'min_samples_split': 10, 'min_samples_leaf': 2, 'max_features': 0.5, 'max_depth': None, 'class_weight': 'balanced_subsample'}` | 0.3755 | 141.8s |
| EXP-TUNE-02 | HistGradientBoosting | RandomizedSearchCV (15 iter, 5 folds) | `{'min_samples_leaf': 10, 'max_iter': 200, 'max_depth': None, 'learning_rate': 0.05, 'l2_regularization': 0.0}` | 0.3502 | 325.2s |
| EXP-TUNE-03 | XGBoost | RandomizedSearchCV (15 iter, 5 folds) | `{'subsample': 0.6, 'n_estimators': 200, 'min_child_weight': 1, 'max_depth': 7, 'learning_rate': 0.05, 'colsample_bytree': 1.0}` | 0.3356 | 172.8s |

---

## 4. Final Model Cross-Validation Comparison & Selection

| Model | CV Macro F1 (mean ± std) | CV Balanced Accuracy | CV Accuracy | Decision |
|---|---|---|---|---|
| **RF (tuned)** | **0.3755 ± 0.0198** | **0.3765** | **0.4737** | **SELECTED as Primary Model** |
| HGB (tuned) | 0.3502 ± 0.0167 | 0.3461 | 0.4491 | Runner-up |
| XGBoost (tuned) | 0.3356 ± 0.0187 | 0.3360 | 0.4356 | Runner-up |

**Selection Rationale:** Tuned Random Forest achieved the highest Macro F1 (0.3755) and Balanced Accuracy (0.3765) with low variance across folds, while providing native feature importance and seamless SHAP TreeExplainer compatibility.

---

## 5. Validation Beyond Random Split (Robustness & Generalization)

*These experiments test whether performance holds across time, geographic segments, and spatial clusters.*

| Experiment | Training Condition | Test Condition | Macro F1 | Accuracy | Key Scientific Insight |
|---|---|---|---|---|---|
| **Temporal Validation** | Years 2013–2016 (n=1,742) | Year 2017 (n=1,242) | 0.3314 | 0.4082 | Accounts for temporal drift; lower than random split, proving random split overestimates real-world temporal generalization. |
| **Leave-Highway-Out (HK)** | PS/BAEL corridor (n=2,741) | HK section (n=511) | 0.3171 | 0.4736 | Evaluates transfer from major highway corridor to independent highway section. |
| **Leave-Highway-Out (PS/BAEL)** | HK section (n=511) | PS/BAEL corridor (n=2,741) | 0.2881 | 0.3426 | Training on small segment leads to significant drop when predicting large corridor. |
| **Spatial GroupKFold** | 42 spatial clusters (10-km bins) | Unseen spatial clusters per fold | 0.3458 ± 0.0186 | 0.4394 ± 0.0231 | Performance without geographic proximity leakage between train and test sets. |

### Spatial Reuse Quantification in Random Split
- **Exact highway + chainage matches:** 318 / 651 test records (48.8%) share exact location with training set.
- **Proximity within 0.1 km:** 560 / 651 test records (86.0%) are within 100 meters of a training record.
- **Scientific Conclusion:** Proves that random train/test splits benefit from spatial autocorrelation. Spatial GroupKFold and Leave-Highway-Out validation are essential to assess genuine geographic generalization.

---

## 6. Final Holdout Test Set Evaluation

*Evaluated once on the 651 holdout test observations using the selected Tuned Random Forest.*

| Metric | Score | Baseline (Dummy) | Delta vs Baseline |
|---|---|---|---|
| **Accuracy** | **0.4639** | 0.3045 | +15.94% |
| **Balanced Accuracy** | **0.3544** | 0.2340 | +12.04% |
| **Macro F1** | **0.3495** | 0.2340 | +11.55% |
| **Weighted F1** | **0.4554** | 0.3045 | +15.09% |
| **Fatal Precision** | **0.0714** | 0.0845 | -1.31% |
| **Fatal Recall** | **0.0364** | 0.0182 | +1.82% |
| **Fatal F1** | **0.0482** | 0.0300 | +1.82% |

### Holdout Confusion Matrix Breakdown (Counts & Normalized)
- **Fatal (n=55):** 2 correctly identified (3.6%), 25 predicted as Grievous, 14 as Minor, 14 as No Injury.
- **Grievous Injury (n=243):** 136 correctly identified (56.0%), 64 predicted as Minor, 30 as No Injury, 13 as Fatal.
- **Minor Injury (n=250):** 135 correctly identified (54.0%), 68 predicted as Grievous, 38 as No Injury, 9 as Fatal.
- **No Injury (n=103):** 29 correctly identified (28.2%), 47 predicted as Minor, 23 as Grievous, 4 as Fatal.

---

## 7. Key Findings & Documented Limitations

1. **Genuine Predictive Signal:** The model significantly outperforms the random baseline (Macro F1 0.3495 vs 0.2340), demonstrating meaningful learning from incident-time roadway, temporal, and vehicle attributes.
2. **Major Overlap Between Grievous & Minor:** The single largest error source is mutual confusion between Grievous and Minor injuries (132 errors). Roadway and weather conditions at the time of an accident cannot determine occupant vulnerability, seatbelt compliance, impact angle, or vehicle crashworthiness.
3. **Severe Minority Class Limitation (Fatal Recall = 3.6%):** Because Fatal accidents represent only 8.4% of recorded incidents and their environmental signatures overlap with non-fatal crashes, the model conservatively favors majority classes. **RoadSafe cannot and should not be used as a safety-critical fatal accident detector.**
