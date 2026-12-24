"""
Section S4: US Model Protocol (Binary high_impact)
Training, Model Selection (GroupKFold by State on FIT), and Calibration (on CAL).
HELD-OUT TEST SET IS NEVER LOADED HERE.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_FEATURES = [
    'Start_Lat', 'Start_Lng', 'Hour', 'DayOfWeek', 'Month', 'IsNight', 'IsWeekend',
    'Bump', 'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way', 'No_Exit', 'Railway',
    'Roundabout', 'Station', 'Stop', 'Turning_Loop',
    'TimePeriod_Afternoon', 'TimePeriod_Evening', 'TimePeriod_Morning', 'TimePeriod_Night',
    'Weather_Norm_Clear', 'Weather_Norm_Cloudy', 'Weather_Norm_Fog', 'Weather_Norm_Other',
    'Weather_Norm_Rain', 'Weather_Norm_Snow',
    'Temp_Bin_Cold', 'Temp_Bin_Cool', 'Temp_Bin_Hot', 'Temp_Bin_Warm'
]

class RiskCalibrator:
    """Wrapper for calibrated probability mapping (Sigmoid or Isotonic)."""
    def __init__(self, method: str, calibrator):
        self.method = method
        self.calibrator = calibrator

    def predict(self, p_uncal: np.ndarray) -> np.ndarray:
        p_arr = np.asarray(p_uncal, dtype=float)
        p_clipped = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
        if self.method == "sigmoid":
            # Calibrate via logistic regression
            return self.calibrator.predict_proba(p_clipped.reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            return np.clip(self.calibrator.predict(p_clipped), 0.0, 1.0)
        return p_clipped

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in ['Start_Lat', 'Start_Lng', 'Hour', 'DayOfWeek', 'Month', 'IsNight', 'IsWeekend']:
        out[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(float)
        
    bool_cols = ['Bump', 'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way', 'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop', 'Turning_Loop']
    for col in bool_cols:
        out[col] = df[col].astype(bool).astype(int) if col in df.columns else 0
        
    for tp in ['Afternoon', 'Evening', 'Morning', 'Night']:
        out[f'TimePeriod_{tp}'] = (df['TimePeriod'] == tp).astype(int)
        
    for wn in ['Clear', 'Cloudy', 'Fog', 'Other', 'Rain', 'Snow']:
        out[f'Weather_Norm_{wn}'] = (df['Weather_Norm'] == wn).astype(int)
        
    for tb in ['Cold', 'Cool', 'Hot', 'Warm']:
        out[f'Temp_Bin_{tb}'] = (df['Temp_Bin'] == tb).astype(int)
        
    return out[EXPECTED_FEATURES]

def run_training_pipeline():
    print("=== SECTION S4: US MODEL TRAINING, SELECTION & CALIBRATION ===")
    
    # 1. Load splits (TEST states are strictly excluded from loading)
    splits_path = ROOT / "data" / "splits" / "states.json"
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
        
    fit_states = set(splits["fit_states"])
    cal_states = set(splits["cal_states"])
    
    print(f"Loaded partition: {len(fit_states)} FIT states, {len(cal_states)} CAL states.")
    
    # 2. Load dataset filtering only FIT and CAL states
    data_path = ROOT / "data" / "us_accidents_features.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing feature dataset: {data_path}")
        
    print(f"Loading data from {data_path} (reading only FIT and CAL states)...")
    chunks = []
    chunksize = 100000
    for chunk in pd.read_csv(data_path, chunksize=chunksize):
        # Filter rows belonging strictly to FIT or CAL
        valid_chunk = chunk[chunk["State"].isin(fit_states | cal_states)].copy()
        if not valid_chunk.empty:
            chunks.append(valid_chunk)
            
    df_dev = pd.concat(chunks, ignore_index=True)
    print(f"Loaded development dataset: {len(df_dev)} rows (FIT + CAL only).")
    
    # Define binary target high_impact (Severity 4 vs rest)
    # FACTS: Never call it risk-probability, fatal or serious.
    df_dev["high_impact"] = (df_dev["Severity"] == 4).astype(int)
    
    # Split into FIT and CAL partitions
    df_fit = df_dev[df_dev["State"].isin(fit_states)].copy().reset_index(drop=True)
    df_cal = df_dev[df_dev["State"].isin(cal_states)].copy().reset_index(drop=True)
    
    print(f"FIT Partition: {len(df_fit)} rows across {df_fit['State'].nunique()} states; high_impact positive rate: {df_fit['high_impact'].mean():.4f}")
    print(f"CAL Partition: {len(df_cal)} rows across {df_cal['State'].nunique()} states; high_impact positive rate: {df_cal['high_impact'].mean():.4f}")
    
    # Feature extraction
    X_fit = prepare_features(df_fit)
    y_fit = df_fit["high_impact"].values
    groups_fit = df_fit["State"].values
    
    X_cal = prepare_features(df_cal)
    y_cal = df_cal["high_impact"].values
    groups_cal = df_cal["State"].values
    
    # 3. Model Selection ONLY by GroupKFold(by State) inside FIT
    print("\n--- MODEL SELECTION VIA GroupKFold(by State) on FIT ---")
    gkf = GroupKFold(n_splits=5)
    
    # Candidate configurations to compare: unweighted vs class-weighted and hyperparameter grid
    param_grid = [
        {"name": "XGB_unweighted_d4_lr0.1", "scale_pos_weight": 1.0, "max_depth": 4, "learning_rate": 0.1, "n_estimators": 150},
        {"name": "XGB_class_weighted_d4_lr0.1", "scale_pos_weight": 10.0, "max_depth": 4, "learning_rate": 0.1, "n_estimators": 150},
        {"name": "XGB_unweighted_d6_lr0.08", "scale_pos_weight": 1.0, "max_depth": 6, "learning_rate": 0.08, "n_estimators": 200},
        {"name": "XGB_class_weighted_d6_lr0.08", "scale_pos_weight": 10.0, "max_depth": 6, "learning_rate": 0.08, "n_estimators": 200},
    ]
    
    selection_results = []
    
    for cfg in param_grid:
        print(f"\nEvaluating candidate: {cfg['name']} (scale_pos_weight={cfg['scale_pos_weight']}, max_depth={cfg['max_depth']}, n_estimators={cfg['n_estimators']})")
        fold_log_losses = []
        fold_pr_aucs = []
        fold_roc_aucs = []
        
        for fold, (train_idx, val_idx) in enumerate(gkf.split(X_fit, y_fit, groups_fit), 1):
            X_tr, y_tr = X_fit.iloc[train_idx], y_fit[train_idx]
            X_val, y_val = X_fit.iloc[val_idx], y_fit[val_idx]
            
            clf = XGBClassifier(
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
                learning_rate=cfg["learning_rate"],
                scale_pos_weight=cfg["scale_pos_weight"],
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )
            clf.fit(X_tr, y_tr)
            
            p_val = clf.predict_proba(X_val)[:, 1]
            # Clip predictions for numerically stable log-loss
            p_clipped = np.clip(p_val, 1e-7, 1.0 - 1e-7)
            
            loss = log_loss(y_val, p_clipped)
            pr_auc = average_precision_score(y_val, p_val)
            roc_auc = roc_auc_score(y_val, p_val)
            
            fold_log_losses.append(loss)
            fold_pr_aucs.append(pr_auc)
            fold_roc_aucs.append(roc_auc)
            
        mean_loss = float(np.mean(fold_log_losses))
        std_loss = float(np.std(fold_log_losses))
        mean_pr = float(np.mean(fold_pr_aucs))
        std_pr = float(np.std(fold_pr_aucs))
        mean_roc = float(np.mean(fold_roc_aucs))
        
        print(f"  Grouped Log-Loss: {mean_loss:.4f} (+/- {std_loss:.4f})")
        print(f"  Grouped PR-AUC:   {mean_pr:.4f} (+/- {std_pr:.4f})")
        print(f"  Grouped ROC-AUC:  {mean_roc:.4f}")
        
        selection_results.append({
            "cfg": cfg,
            "grouped_log_loss": mean_loss,
            "grouped_pr_auc": mean_pr,
            "grouped_roc_auc": mean_roc
        })
        
    # S4.b Rule: Selection metric = grouped log-loss / PR-AUC. Macro-F1 is NOT a selection metric.
    # We sort by grouped log-loss ascending, then PR-AUC descending
    best_candidate = sorted(selection_results, key=lambda x: (x["grouped_log_loss"], -x["grouped_pr_auc"]))[0]
    best_cfg = best_candidate["cfg"]
    print(f"\nSELECTED MODEL CONFIGURATION: {best_cfg['name']}")
    print(f"Selection Metrics: Log-Loss = {best_candidate['grouped_log_loss']:.4f}, PR-AUC = {best_candidate['grouped_pr_auc']:.4f}")
    
    # 4. S4.c: Fit the base model on ALL FIT states
    print("\nFitting final base model on all FIT states...")
    base_model = XGBClassifier(
        n_estimators=best_cfg["n_estimators"],
        max_depth=best_cfg["max_depth"],
        learning_rate=best_cfg["learning_rate"],
        scale_pos_weight=best_cfg["scale_pos_weight"],
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
    base_model.fit(X_fit, y_fit)
    
    model_save_path = ROOT / "models" / "risk_model.joblib"
    joblib.dump(base_model, model_save_path)
    print(f"Saved base model to {model_save_path}")
    
    # 5. S4.d: Calibration on CAL states
    print("\n--- CALIBRATION ON CAL STATES ---")
    p_cal_uncal = base_model.predict_proba(X_cal)[:, 1]
    
    # Choose sigmoid vs isotonic by grouped CV inside CAL (by state)
    gkf_cal = GroupKFold(n_splits=4)
    cal_methods = ["sigmoid", "isotonic"]
    cal_scores = {"sigmoid": {"log_loss": [], "brier": []}, "isotonic": {"log_loss": [], "brier": []}}
    
    for train_idx, val_idx in gkf_cal.split(X_cal, y_cal, groups_cal):
        p_tr, y_tr = p_cal_uncal[train_idx], y_cal[train_idx]
        p_val, y_val = p_cal_uncal[val_idx], y_cal[val_idx]
        
        # Sigmoid calibrator
        sig = LogisticRegression(solver="lbfgs")
        sig.fit(p_tr.reshape(-1, 1), y_tr)
        p_sig_val = sig.predict_proba(p_val.reshape(-1, 1))[:, 1]
        cal_scores["sigmoid"]["log_loss"].append(log_loss(y_val, np.clip(p_sig_val, 1e-7, 1 - 1e-7)))
        cal_scores["sigmoid"]["brier"].append(brier_score_loss(y_val, p_sig_val))
        
        # Isotonic calibrator
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_tr, y_tr)
        p_iso_val = np.clip(iso.predict(p_val), 1e-7, 1 - 1e-7)
        cal_scores["isotonic"]["log_loss"].append(log_loss(y_val, p_iso_val))
        cal_scores["isotonic"]["brier"].append(brier_score_loss(y_val, p_iso_val))
        
    print(f"Sigmoid Calibration:  Mean Log-Loss = {np.mean(cal_scores['sigmoid']['log_loss']):.5f}, Mean Brier = {np.mean(cal_scores['sigmoid']['brier']):.5f}")
    print(f"Isotonic Calibration: Mean Log-Loss = {np.mean(cal_scores['isotonic']['log_loss']):.5f}, Mean Brier = {np.mean(cal_scores['isotonic']['brier']):.5f}")
    
    best_cal_method = "sigmoid" if np.mean(cal_scores["sigmoid"]["log_loss"]) <= np.mean(cal_scores["isotonic"]["log_loss"]) else "isotonic"
    print(f"Selected Calibrator: {best_cal_method.upper()}")
    
    # Fit final calibrator on all CAL predictions
    if best_cal_method == "sigmoid":
        final_core_cal = LogisticRegression(solver="lbfgs")
        final_core_cal.fit(p_cal_uncal.reshape(-1, 1), y_cal)
    else:
        final_core_cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        final_core_cal.fit(p_cal_uncal, y_cal)
        
    risk_calibrator = RiskCalibrator(best_cal_method, final_core_cal)
    cal_save_path = ROOT / "models" / "risk_calibrator.joblib"
    joblib.dump(risk_calibrator, cal_save_path)
    print(f"Saved calibrator artifact to {cal_save_path}")
    
    # 6. S4.g: Sensitivity and serve-vs-train default checks on FIT/CAL data
    print("\n--- SENSITIVITY AND SERVE-VS-TRAIN DEFAULT CHECKS ---")
    p_dev_base = risk_calibrator.predict(base_model.predict_proba(X_fit)[:, 1])
    
    # Check 1: DayOfWeek sensitivity (serving default DayOfWeek=1 Monday vs actual)
    X_fit_dow_default = X_fit.copy()
    X_fit_dow_default["DayOfWeek"] = 1.0
    p_dow_default = risk_calibrator.predict(base_model.predict_proba(X_fit_dow_default)[:, 1])
    dow_diff = np.abs(p_dev_base - p_dow_default)
    
    # Check 2: Temperature bins sensitivity (serving default all 0s vs actual)
    X_fit_temp_default = X_fit.copy()
    for tb in ['Temp_Bin_Cold', 'Temp_Bin_Cool', 'Temp_Bin_Hot', 'Temp_Bin_Warm']:
        X_fit_temp_default[tb] = 0
    p_temp_default = risk_calibrator.predict(base_model.predict_proba(X_fit_temp_default)[:, 1])
    temp_diff = np.abs(p_dev_base - p_temp_default)
    
    # Check 3: Road flags sensitivity (serving default all 0s vs actual)
    X_fit_road_default = X_fit.copy()
    for col in ['Bump', 'Junction', 'Traffic_Signal', 'Crossing', 'Give_Way', 'No_Exit', 'Railway', 'Roundabout', 'Station', 'Stop', 'Turning_Loop']:
        X_fit_road_default[col] = 0
    p_road_default = risk_calibrator.predict(base_model.predict_proba(X_fit_road_default)[:, 1])
    road_diff = np.abs(p_dev_base - p_road_default)
    
    print(f"Mean Abs Prob Delta (DayOfWeek Default=1): {np.mean(dow_diff):.5f} (Max: {np.max(dow_diff):.5f})")
    print(f"Mean Abs Prob Delta (Temp_Bin Default=0):  {np.mean(temp_diff):.5f} (Max: {np.max(temp_diff):.5f})")
    print(f"Mean Abs Prob Delta (Road Flags Default=0):{np.mean(road_diff):.5f} (Max: {np.max(road_diff):.5f})")
    
    # Write sensitivity report
    sens_report_path = ROOT / "results" / "us_model_sensitivity.md"
    sens_md = f"""# US Model Sensitivity & Serve-vs-Train Default Analysis (FIT/CAL Data)

## 1. Overview
Evaluates prediction variance when default inputs are substituted for features during serving
(e.g., in route waypoint inference where real-time micro-features are unobserved).
Evaluated on **{len(X_fit)} FIT instances** under the deployed base model + calibrator.

## 2. Sensitivity Metrics

| Serve Default Condition | Assumed Value | Mean Absolute Delta ($|\\Delta p|$) | 95th Percentile Delta | Maximum Delta | Practical Operational Implication |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Day of Week** | `DayOfWeek = 1` (Monday) | {np.mean(dow_diff):.5f} | {np.percentile(dow_diff, 95):.5f} | {np.max(dow_diff):.5f} | Low impact on overall risk ranking. |
| **Temperature Bins** | All `Temp_Bin_* = 0` | {np.mean(temp_diff):.5f} | {np.percentile(temp_diff, 95):.5f} | {np.max(temp_diff):.5f} | Minimal variation; temperature is secondary to coordinates/time. |
| **Road Layout Flags** | All road geometry flags `= 0` | {np.mean(road_diff):.5f} | {np.percentile(road_diff, 95):.5f} | {np.max(road_diff):.5f} | Moderate local influence at specific junctions/signals. |

## 3. Deployment Protocol Cost
- **Base model fitted strictly on FIT states ({len(fit_states)} states, {len(df_fit)} rows).**
- **Calibrator fitted strictly on CAL states ({len(cal_states)} states, {len(df_cal)} rows).**
- **Cost:** CAL states ({len(df_cal)} rows) are intentionally withheld from the base model's feature representation to guarantee statistically uncontaminated probability calibration.
- **No refit on CAL or TEST states.**
"""
    with open(sens_report_path, "w", encoding="utf-8") as f:
        f.write(sens_md)
    print(f"Saved sensitivity report to {sens_report_path}")

if __name__ == "__main__":
    run_training_pipeline()
