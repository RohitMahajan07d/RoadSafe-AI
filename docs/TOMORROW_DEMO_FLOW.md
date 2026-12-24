# RoadSafe — Faculty Demonstration Script & Presentation Flow

**Duration:** 7–10 Minutes  
**Target Audience:** Final-Year B.Tech Major Project Faculty Evaluation Committee  
**Speaker Notes:** Use this exact chronological sequence to demonstrate real, reproducible engineering.

---

## Slide / Screen 1: Problem Definition & Scope (1 Minute)
- **Title:** RoadSafe — An Explainable Multi-Stage AI Framework for Road Accident Risk, Severity and Hotspot Analysis.
- **Statement:** "Our project analyzes historical road accident records from national highways. Today, we are demonstrating Milestone 1 (~50% of the project scope): the core Machine Learning Severity Classification module."
- **Key Clarification to Panel:** 
  > *"We are not predicting whether an accident will happen in the future out of thin air. We are classifying the **severity** (Fatal, Grievous, Minor, or No Injury) of an accident given the road geometry, environmental conditions, temporal context, and vehicle types recorded at the scene."*

---

## Screen 2: Dataset Verification & Quality Audit (1 Minute)
- **Action:** Open `data/raw/Accdataset_hk_PS_BAEL_Combined.csv` or show Section 4 of `notebooks/RoadSafe_ML_Master.ipynb`.
- **Key Talking Points:**
  - "The dataset contains 3,253 raw police and highway authority records from Indian national highways (Pune–Solapur corridor and HK section, 2013–2018)."
  - "We conducted a rigorous data audit. We detected and removed 1 corrupt record where the year was corrupted to 2103 (Sl No 99). Usable dataset: 3,252 records."
  - "We parsed Excel serial dates into `Year`, `Month`, `DayOfMonth`, parsed string timestamps into `Hour` and `IsNight`, and converted highway chainage markers like `423+760` into numeric `423.76 km`."

---

## Screen 3: Leakage Control & Scientific Integrity (1.5 Minutes)
- **Action:** Open `docs/leakage_analysis.md`.
- **Key Talking Points (Crucial for High Marks):**
  - "In many published papers or student projects on this dataset, authors report 95%+ accuracy because of **severe target leakage**."
  - "They included columns such as `Classification_of_Accident_C1/C2/C3` (which is a 1-to-1 proxy of severity) or `Number_of_Casualties_Fatal` (which tells the model someone died before making the prediction!)."
  - "We systematically audited all 35 columns and **strictly removed all post-accident medical and investigation outcome fields**."
  - "Our model uses only **17 safe incident-time features** (8 numeric, 9 categorical)."

---

## Screen 4: Baseline Models & Test-Set Discipline (1 Minute)
- **Action:** Show `results/tables/01_baseline_model_comparison.csv` or Section 12 of the Master Notebook.
- **Key Talking Points:**
  - "We maintained strict test-set discipline. Our 20% holdout test set (651 samples) was locked away. Model comparison was performed strictly using 5-Fold Stratified Cross-Validation on training data."
  - "We established a dummy baseline (Stratified random guessing: Macro F1 = 0.2340)."
  - "Logistic Regression achieved 0.3020 Macro F1, Random Forest achieved 0.3130, HistGradientBoosting achieved 0.3270, and XGBoost achieved 0.3391."

---

## Screen 5: Class Imbalance Handling (1 Minute)
- **Action:** Show `results/tables/02_imbalance_experiment_comparison.csv` or Section 14.
- **Key Talking Points:**
  - "Severe class imbalance is the central challenge: Fatal crashes are only 8.4% of the dataset."
  - "We tested multiple balancing techniques: `class_weight='balanced'`, BalancedRandomForest (downsampling majority classes), and SMOTENC (oversampling minority classes)."
  - "We designed an ordered pipeline where missing values are imputed *before* SMOTENC synthesizes data, followed by one-hot encoding. SMOTENC boosted RF Macro F1 from 0.3085 to 0.3507."

---

## Screen 6: Final Model Selection & Tuning (1 Minute)
- **Action:** Show `results/tables/04_cross_validation_results.csv` and Section 16/17.
- **Key Talking Points:**
  - "We tuned Random Forest, HistGradientBoosting, and XGBoost using `RandomizedSearchCV` on training CV."
  - "Tuned Random Forest with `balanced_subsample` weighting and `max_features=0.5` achieved the top performance: **CV Macro F1 = 0.3755 ± 0.0198**."

---

## Screen 7: Validation Beyond Random Split (1.5 Minutes)
- **Action:** Show `results/tables/06_validation_beyond_random_split.csv` or Section 18.
- **Key Talking Points (Faculty will be impressed by this):**
  - "Random train/test splits can be deceptively optimistic because Indian highway accidents recur at known spots. In fact, we quantified that **48.8% of test records share an exact chainage with the training set**, and **86.0% are within 100 meters**."
  - "To test true generalization, we conducted three additional rigorous evaluations:
    1. **Temporal Validation (Train on 2013–2016, Test on 2017):** Macro F1 = **0.3314**, Accuracy = **0.4082**.
    2. **Leave-Highway-Out Validation:** Training on the Pune-Solapur corridor and testing on the unseen HK section yielded Macro F1 = **0.3171**.
    3. **Spatial Grouped Validation (5-Fold GroupKFold across 42 spatial clusters):** Macro F1 = **0.3458 ± 0.0186**."

---

## Screen 8: Final Holdout Test Evaluation & Error Analysis (1 Minute)
- **Action:** Show `results/figures/confusion_matrix_final.png` and `results/tables/00_final_summary.csv`.
- **Key Talking Points:**
  - "Finally, we evaluated our selected model on the untouched 20% test holdout (651 samples)."
  - "Test Accuracy is **46.39%**, Balanced Accuracy is **35.44%**, and Macro F1 is **0.3495** (compared to 0.2340 baseline)."
  - "In our error analysis, the primary error source is confusing Grievous Injury with Minor Injury (132 errors). Incident-time roadway features cannot distinguish whether an occupant was wearing a seatbelt or their vehicle's airbag deployed."

---

## Screen 9: Transparently Stating the Limitation (30 Seconds)
- **Key Talking Points:**
  - "We must be scientifically honest: **Fatal class recall is 3.6%** (2 out of 55 cases correctly identified)."
  - "Because fatal accidents represent only 8.4% of crashes and share environmental conditions with non-fatal crashes, classical ML conservatively predicts the majority classes."
  - "Therefore, we explicitly document that **this model cannot and should not be used as a safety-critical fatal crash detector**."

---

## Screen 10: Model Explainability with SHAP (1 Minute)
- **Action:** Show `results/figures/shap_summary_fatal.png` and `results/figures/feature_importance_native.png`.
- **Key Talking Points:**
  - "We integrated SHAP (Shapley Additive exPlanations) TreeExplainer to make the model transparent."
  - "The top drivers of severity are highway chainage location, vehicle type (multi-axle trucks and buses), number of vehicles involved, and night hours."
  - "SHAP provides attribution, not causal proof, but allows traffic engineers to inspect which factors elevated the predicted risk."

---

## Screen 11: Live Saved-Model Reload Demo (1 Minute)
- **Action:** Run or show `notebooks/09_saved_model_test.ipynb`.
- **Demonstration:**
  - "We serialized our full inference pipeline into `models/roadsafe_severity_model.joblib` (16.8 MB) along with schema metadata."
  - "In notebook 09, we reload this single `.joblib` file and feed 5 completely raw, unseen accident records. The pipeline handles missing values, encodings, and returns predicted severity classes and probability distributions with zero manual preprocessing code."
  - "This proves our model is a genuine software artifact ready for Phase 2 system integration."

---

## Screen 12: Roadmap for Phase 2 (30 Seconds)
- **Action:** Reference `PROJECT_STATUS.md` Phase 2 section.
- **Key Talking Points:**
  - "With the ML core completed, Phase 2 will focus on:
    1. Geospatial Hotspot Identification (DBSCAN / KDE on highway chainages).
    2. Highway Segment Risk Scoring Engine.
    3. Interactive GIS Map Dashboard (Leaflet / Folium).
    4. REST API Backend (FastAPI) and responsive Frontend for traffic police and highway authorities."
