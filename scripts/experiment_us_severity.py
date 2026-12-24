"""
Experiment script to train and evaluate Random Forest severity models
against Majority and Logistic Regression baselines across Random, Spatial, and Temporal splits.
Strictly PRE-CRASH features only. Zero leakage.
"""

import json
import time
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score, 
    recall_score, roc_auc_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV

PRE_CRASH_FEATURES = [
    'Start_Lat', 'Start_Lng', 'Hour', 'DayOfWeek', 'Month', 'IsNight', 'IsWeekend',
    'Bump', 'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way', 'No_Exit', 'Railway',
    'Roundabout', 'Station', 'Stop', 'Turning_Loop',
    'TimePeriod_Afternoon', 'TimePeriod_Evening', 'TimePeriod_Morning', 'TimePeriod_Night',
    'Weather_Norm_Clear', 'Weather_Norm_Cloudy', 'Weather_Norm_Fog', 'Weather_Norm_Other',
    'Weather_Norm_Rain', 'Weather_Norm_Snow',
    'Temp_Bin_Cold', 'Temp_Bin_Cool', 'Temp_Bin_Hot', 'Temp_Bin_Warm'
]

def load_data(sample_size=100000, random_state=42):
    print(f"Loading {sample_size} rows from data/us_accidents_features.csv...")
    df = pd.read_csv("data/us_accidents_features.csv", nrows=sample_size)
    
    # Pre-crash feature preparation
    X = pd.DataFrame(index=df.index)
    for col in ['Start_Lat', 'Start_Lng', 'Hour', 'DayOfWeek', 'Month', 'IsNight', 'IsWeekend']:
        X[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)
        
    bool_cols = ['Bump', 'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way', 'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop', 'Turning_Loop']
    for col in bool_cols:
        X[col] = df[col].astype(bool).astype(int) if col in df.columns else 0
        
    for tp in ['Afternoon', 'Evening', 'Morning', 'Night']:
        X[f'TimePeriod_{tp}'] = (df['TimePeriod'] == tp).astype(int)
        
    for wn in ['Clear', 'Cloudy', 'Fog', 'Other', 'Rain', 'Snow']:
        X[f'Weather_Norm_{wn}'] = (df['Weather_Norm'] == wn).astype(int)
        
    for tb in ['Cold', 'Cool', 'Hot', 'Warm']:
        X[f'Temp_Bin_{tb}'] = (df['Temp_Bin'] == tb).astype(int)
        
    X = X[PRE_CRASH_FEATURES]
    
    # Targets
    y_high = (df['Severity'] == 4).astype(int)
    y_severe = (df['Severity'] >= 3).astype(int)
    
    # 3-class target: 0=Low (1,2), 1=Medium (3), 2=High (4)
    y_3class = df['Severity'].map({1: 0, 2: 0, 3: 1, 4: 2}).fillna(0).astype(int)
    
    # State and Year for spatial and temporal splits
    states = df['State'].values
    years = pd.to_datetime(df['Start_Time'], errors='coerce').dt.year.fillna(2018).astype(int).values
    
    return X, y_high, y_severe, y_3class, states, years

def compute_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    pos_rec = recall_score(y_true, y_pred, zero_division=0)
    pos_prec = precision_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = 0.5
    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = float(np.mean(y_true))
    brier = brier_score_loss(y_true, y_prob)
    
    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "positive_recall": round(float(pos_rec), 4),
        "positive_precision": round(float(pos_prec), 4),
        "roc_auc": round(float(auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4)
    }

def run_evaluation():
    X, y_high, y_severe, y_3class, states, years = load_data(sample_size=100000)
    print(f"Data shape: {X.shape}, High-impact pos rate: {y_high.mean():.4f}, Severe pos rate: {y_severe.mean():.4f}")
    
    # Evaluate models on y_severe (pre-crash severe indicator: Severity >= 3)
    # and on y_high (Severity == 4)
    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic_Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=10, class_weight="balanced", random_state=42, n_jobs=-1)
    }
    
    # 1. RANDOM 5-FOLD CV
    print("\n================== 1. RANDOM 5-FOLD CV (Binary Severe: Severity >= 3) ==================")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        metrics_list = []
        for train_idx, test_idx in cv.split(X, y_severe):
            X_tr, y_tr = X.iloc[train_idx], y_severe.iloc[train_idx]
            X_te, y_te = X.iloc[test_idx], y_severe.iloc[test_idx]
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            probs = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)
            metrics_list.append(compute_metrics(y_te, preds, probs))
        
        df_m = pd.DataFrame(metrics_list)
        print(f"\n--- {name} ---")
        for col in df_m.columns:
            print(f"  {col:20s}: {df_m[col].mean():.4f} (+/- {df_m[col].std():.4f})")
            
    # 2. SPATIAL HOLDOUT (Train on 80% states, Test on 20% states)
    print("\n================== 2. SPATIAL HOLDOUT (GroupKFold by State) ==================")
    gkf = GroupKFold(n_splits=5)
    for name, model in models.items():
        metrics_list = []
        for train_idx, test_idx in gkf.split(X, y_severe, groups=states):
            X_tr, y_tr = X.iloc[train_idx], y_severe.iloc[train_idx]
            X_te, y_te = X.iloc[test_idx], y_severe.iloc[test_idx]
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            probs = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)
            metrics_list.append(compute_metrics(y_te, preds, probs))
        
        df_m = pd.DataFrame(metrics_list)
        print(f"\n--- {name} (Spatial CV) ---")
        for col in df_m.columns:
            print(f"  {col:20s}: {df_m[col].mean():.4f} (+/- {df_m[col].std():.4f})")

    # 3. TEMPORAL HOLDOUT (Train <= 2020, Test >= 2021)
    print("\n================== 3. TEMPORAL HOLDOUT (Train <= 2020, Test >= 2021) ==================")
    tr_mask = years <= 2020
    te_mask = years >= 2021
    print(f"Temporal split: Train N={tr_mask.sum()} ({years[tr_mask].min()}-{years[tr_mask].max()}), Test N={te_mask.sum()} ({years[te_mask].min()}-{years[te_mask].max()})")
    
    for name, model in models.items():
        X_tr, y_tr = X[tr_mask], y_severe[tr_mask]
        X_te, y_te = X[te_mask], y_severe[te_mask]
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        probs = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else preds.astype(float)
        m = compute_metrics(y_te, preds, probs)
        print(f"\n--- {name} (Temporal Holdout) ---")
        for k, v in m.items():
            print(f"  {k:20s}: {v}")

if __name__ == "__main__":
    run_evaluation()

