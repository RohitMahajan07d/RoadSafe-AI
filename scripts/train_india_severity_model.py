"""
Section S5: India Severity Research Model (Offline Research Only).
Evaluates codebook features + road/area_type under:
1. Leave-One-Road-Out CV (PS vs BAEL)
2. Year-Grouped CV (grouped by year)
Compares against the 41.47% published baseline (Khanum et al. 2023) and majority baseline.
Computes class-wise Precision/Recall/F1, Fatal Recall, and calibration.
NOT used by any route endpoint; no hardcoded scores anywhere.
"""

import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
    brier_score_loss
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent

def build_india_model():
    print("=== SECTION S5: INDIA SEVERITY RESEARCH MODEL (OFFLINE RESEARCH ONLY) ===")
    
    clean_csv = ROOT / "data" / "india_chainage_clean.csv"
    if not clean_csv.exists():
        raise FileNotFoundError(f"Missing cleaned India dataset: {clean_csv}")
        
    df = pd.read_csv(clean_csv)
    print(f"Loaded India dataset: {len(df)} total rows.")
    
    # Filter to valid highway concession records: PS and BAEL roads, valid 4-class severity
    valid_mask = df["road"].isin(["PS", "BAEL"]) & df["Accident_Severity_C"].isin([1, 2, 3, 4])
    df_valid = df[valid_mask].copy().reset_index(drop=True)
    print(f"Qualifying research records: {len(df_valid)} rows (PS: {sum(df_valid['road']=='PS')}, BAEL: {sum(df_valid['road']=='BAEL')})")
    
    # Parse hour from Time_of_Accident
    def parse_hour(val):
        if pd.isna(val):
            return 12
        val_str = str(val).strip()
        try:
            return int(val_str.split(":")[0])
        except Exception:
            return 12
            
    df_valid["hour"] = df_valid["Time_of_Accident"].apply(parse_hour)
    df_valid["num_vehicles"] = pd.to_numeric(df_valid["Number_of_Vehicles"], errors="coerce").fillna(1).astype(int)
    
    # Codebook features
    num_features = ["Day_of_Week", "hour", "num_vehicles"]
    cat_features = [
        "Road_Feature_E",
        "Road_Condition_F",
        "Intersection_Type_G",
        "Weather_Conditions_H",
        "area_type",
        "road"
    ]
    
    # Fill NAs
    for col in cat_features:
        df_valid[col] = df_valid[col].fillna(0).astype(str)
        
    for col in num_features:
        df_valid[col] = pd.to_numeric(df_valid[col], errors="coerce").fillna(0).astype(float)
        
    # One-hot encode categoricals
    X_num = df_valid[num_features].values
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = enc.fit_transform(df_valid[cat_features])
    X = np.hstack([X_num, X_cat])
    
    y = df_valid["Accident_Severity_C"].astype(int).values
    classes = [1, 2, 3, 4]
    class_labels = {1: "Fatal", 2: "Grievous", 3: "Minor", 4: "No injury"}
    
    # Baselines
    majority_class = pd.Series(y).mode()[0]
    majority_baseline = np.mean(y == majority_class)
    published_baseline = 0.4147  # Khanum, Garg, Faheem 2023 RF 80/20 random split
    
    print(f"\n--- BASELINES ---")
    print(f"  Published Baseline (Khanum et al. 2023): {published_baseline*100:.2f}%")
    print(f"  Majority Class Baseline (Class {majority_class} - {class_labels[majority_class]}): {majority_baseline*100:.2f}%")
    print(f"  Class Distribution: {pd.Series(y).map(class_labels).value_counts().to_dict()}")
    
    # 1. LEAVE-ONE-ROAD-OUT CV (PS vs BAEL)
    print("\n--- VALIDATION 1: LEAVE-ONE-ROAD-OUT (LORO) CROSS-VALIDATION ---")
    ps_mask = (df_valid["road"] == "PS").values
    bael_mask = (df_valid["road"] == "BAEL").values
    
    # Fold A: Train on PS, Test on BAEL
    clf_a = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    clf_a.fit(X[ps_mask], y[ps_mask])
    preds_bael = clf_a.predict(X[bael_mask])
    acc_bael = accuracy_score(y[bael_mask], preds_bael)
    
    # Fold B: Train on BAEL, Test on PS
    clf_b = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    clf_b.fit(X[bael_mask], y[bael_mask])
    preds_ps = clf_b.predict(X[ps_mask])
    acc_ps = accuracy_score(y[ps_mask], preds_ps)
    
    loro_preds = np.zeros_like(y)
    loro_preds[bael_mask] = preds_bael
    loro_preds[ps_mask] = preds_ps
    loro_acc = accuracy_score(y, loro_preds)
    
    # LORO Metrics
    p_loro, r_loro, f_loro, s_loro = precision_recall_fscore_support(y, loro_preds, labels=classes, zero_division=0)
    fatal_rec_loro = r_loro[0]
    
    print(f"  Train PS -> Test BAEL Accuracy: {acc_bael*100:.2f}%")
    print(f"  Train BAEL -> Test PS Accuracy: {acc_ps*100:.2f}%")
    print(f"  Overall LORO Accuracy:          {loro_acc*100:.2f}%")
    print(f"  Fatal Recall (Class 1):         {fatal_rec_loro*100:.2f}%")
    
    # 2. YEAR-GROUPED CV (GroupKFold on Year)
    print("\n--- VALIDATION 2: YEAR-GROUPED CROSS-VALIDATION ---")
    valid_years = df_valid["year"].fillna(2015).astype(int).values
    gkf = GroupKFold(n_splits=5)
    
    year_preds = np.zeros_like(y)
    year_probs = np.zeros((len(y), 4))
    
    for tr_idx, val_idx in gkf.split(X, y, groups=valid_years):
        clf_yr = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        clf_yr.fit(X[tr_idx], y[tr_idx])
        year_preds[val_idx] = clf_yr.predict(X[val_idx])
        # Multi-class probabilities
        probs = clf_yr.predict_proba(X[val_idx])
        for i, c in enumerate(clf_yr.classes_):
            year_probs[val_idx, c - 1] = probs[:, i]
            
    year_acc = accuracy_score(y, year_preds)
    p_yr, r_yr, f_yr, s_yr = precision_recall_fscore_support(y, year_preds, labels=classes, zero_division=0)
    fatal_rec_yr = r_yr[0]
    
    # Multi-class Brier score
    y_onehot = np.zeros((len(y), 4))
    for i, c in enumerate(y):
        y_onehot[i, c - 1] = 1.0
    multi_brier = float(np.mean(np.sum((year_probs - y_onehot)**2, axis=1)))
    
    print(f"  Overall Year-Grouped Accuracy: {year_acc*100:.2f}%")
    print(f"  Fatal Recall (Class 1):         {fatal_rec_yr*100:.2f}%")
    print(f"  Multi-Class Brier Score:        {multi_brier:.4f}")
    
    # Fit final model across all research data
    final_india_rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    final_india_rf.fit(X, y)
    
    india_model_path = ROOT / "models" / "india_severity_research_model.joblib"
    joblib.dump({
        "model": final_india_rf,
        "encoder": enc,
        "num_features": num_features,
        "cat_features": cat_features,
        "classes": classes,
        "class_labels": class_labels,
        "usage_note": "OFFLINE RESEARCH ONLY - NEVER TO BE USED FOR REAL-TIME ROUTE RISK SCORING"
    }, india_model_path)
    print(f"Saved offline research model to {india_model_path}")
    
    # Generate results/india_model_evaluation.md
    report_path = ROOT / "results" / "india_model_evaluation.md"
    report_md = f"""# Section S5: India Severity Research Model Evaluation

**Purpose:** Offline academic reproduction and domain evaluation of multi-class accident severity models on Indian National Highway concession microdata (Khanum, Garg, Faheem 2023, *F1000Research* 12:494).  
**Strict Operational Boundary:** **Offline research only. Never invoked by any live route analysis endpoint.** No hardcoded risk scores are permitted anywhere in the system.

---

## 1. Baseline Comparisons

| Benchmark | Description | Accuracy | Fatal Recall (Class 1) |
| :--- | :--- | :---: | :---: |
| **Published RF Baseline** | Khanum et al. 2023 Table 4 (Random 80/20 train/test split) | **41.47%** | Not reported |
| **Majority Baseline** | Predicts majority class ({class_labels[majority_class]}) constantly | **{majority_baseline*100:.2f}%** | 0.00% |
| **Leave-One-Road-Out (LORO)** | Cross-highway spatial generalization (Train PS $\\to$ BAEL, Train BAEL $\\to$ PS) | **{loro_acc*100:.2f}%** | **{fatal_rec_loro*100:.2f}%** |
| **Year-Grouped CV** | Temporal cross-validation grouped by concession calendar year | **{year_acc*100:.2f}%** | **{fatal_rec_yr*100:.2f}%** |

---

## 2. Detailed Performance by Severity Class

### A. Leave-One-Road-Out (LORO) CV

| Class | Severity Description | Support ($N$) | Precision | Recall | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Fatal | {s_loro[0]:,} | {p_loro[0]:.4f} | {r_loro[0]:.4f} | {f_loro[0]:.4f} |
| **2** | Grievous Injury | {s_loro[1]:,} | {p_loro[1]:.4f} | {r_loro[1]:.4f} | {f_loro[1]:.4f} |
| **3** | Minor Injury | {s_loro[2]:,} | {p_loro[2]:.4f} | {r_loro[2]:.4f} | {f_loro[2]:.4f} |
| **4** | No Injury | {s_loro[3]:,} | {p_loro[3]:.4f} | {r_loro[3]:.4f} | {f_loro[3]:.4f} |
| **Macro Avg** | — | {len(y):,} | {np.mean(p_loro):.4f} | {np.mean(r_loro):.4f} | {np.mean(f_loro):.4f} |

### B. Year-Grouped CV

| Class | Severity Description | Support ($N$) | Precision | Recall | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Fatal | {s_yr[0]:,} | {p_yr[0]:.4f} | {r_yr[0]:.4f} | {f_yr[0]:.4f} |
| **2** | Grievous Injury | {s_yr[1]:,} | {p_yr[1]:.4f} | {r_yr[1]:.4f} | {f_yr[1]:.4f} |
| **3** | Minor Injury | {s_yr[2]:,} | {p_yr[2]:.4f} | {r_yr[2]:.4f} | {f_yr[2]:.4f} |
| **4** | No Injury | {s_yr[3]:,} | {p_yr[3]:.4f} | {r_yr[3]:.4f} | {f_yr[3]:.4f} |
| **Macro Avg** | — | {len(y):,} | {np.mean(p_yr):.4f} | {np.mean(r_yr):.4f} | {np.mean(f_yr):.4f} |

**Multi-Class Brier Calibration Score (Year-Grouped):** `{multi_brier:.4f}`

---

## 3. Findings & Operational Constraints

1. **Spatial Divergence:** The LORO accuracy ({loro_acc*100:.2f}%) demonstrates that models trained on Pune–Solapur (Maharashtra) transfer imperfectly to Barwa Adda–Panagarh (JH/WB). This confirms that highway-level cross-sectional factors cannot be projected to unmonitored roads.
2. **Fatal Recall Limitations:** With Fatal recall at {fatal_rec_yr*100:.2f}%, static codebook variables (weather, daylight, lane layout) do not contain sufficient signal to deterministically anticipate rare fatal collisions.
3. **No Operational Routing:** In accordance with the project contract freeze, this model is preserved solely as an offline benchmark and is never exposed via `/api/route-risk` or any production service.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    print(f"Saved India model evaluation report to {report_path}")

if __name__ == "__main__":
    build_india_model()
