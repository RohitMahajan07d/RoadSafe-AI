import pandas as pd
import numpy as np
import os
import json

def engineer_features():
    path = "data/us_accidents_sample.csv"
    if not os.path.exists(path):
        print("Sample dataset not found. Run phase1_audit.py first.")
        return
        
    print("Loading US sample...")
    df = pd.read_csv(path)
    
    # Target variable: RiskLevel
    # Severity 1,2 -> "Low", 3 -> "Medium", 4 -> "High"
    if "Severity" in df.columns:
        mapping = {1: "Low", 2: "Low", 3: "Medium", 4: "High"}
        df["RiskLevel"] = df["Severity"].map(mapping)
        print("RiskLevel distribution:")
        print(df["RiskLevel"].value_counts(normalize=True))
        
    # Feature engineering
    if "Start_Time" in df.columns:
        df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors='coerce')
        df["Hour"] = df["Start_Time"].dt.hour
        df["DayOfWeek"] = df["Start_Time"].dt.dayofweek
        df["Month"] = df["Start_Time"].dt.month
        df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)
        
        # IsNight (20:00 - 05:59)
        df["IsNight"] = ((df["Hour"] >= 20) | (df["Hour"] <= 5)).astype(int)
        
        # TimePeriod
        def get_period(h):
            if pd.isnull(h): return np.nan
            if 6 <= h < 12: return "Morning"
            elif 12 <= h < 17: return "Afternoon"
            elif 17 <= h < 20: return "Evening"
            else: return "Night"
        df["TimePeriod"] = df["Hour"].apply(get_period)
        
    # Weather Normalization
    if "Weather_Condition" in df.columns:
        def norm_weather(w):
            if pd.isnull(w): return "Other"
            w = str(w).lower()
            if "clear" in w or "fair" in w: return "Clear"
            if "rain" in w or "drizzle" in w or "shower" in w: return "Rain"
            if "snow" in w or "ice" in w or "sleet" in w: return "Snow"
            if "fog" in w or "haze" in w or "mist" in w: return "Fog"
            if "cloud" in w or "overcast" in w: return "Cloudy"
            return "Other"
        df["Weather_Norm"] = df["Weather_Condition"].apply(norm_weather)
        
    # Temperature Bins
    if "Temperature(F)" in df.columns:
        def bin_temp(t):
            if pd.isnull(t): return np.nan
            if t < 40: return "Cold"
            if 40 <= t < 60: return "Cool"
            if 60 <= t < 80: return "Warm"
            return "Hot"
        df["Temp_Bin"] = df["Temperature(F)"].apply(bin_temp)
        
    # Drop leakage columns
    leakage = ["End_Time", "Distance(mi)", "End_Lat", "End_Lng", "Description", "Street"]
    to_drop = [c for c in leakage if c in df.columns]
    df.drop(columns=to_drop, inplace=True)
    
    # Save engineered dataset
    out_path = "data/us_accidents_features.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} engineered rows to {out_path}")
    
    # Generate feature manifest
    manifest = []
    for col in df.columns:
        if col in ["Start_Time", "Weather_Condition", "Temperature(F)", "Severity"]:
            status = "Excluded - Replaced by Engineered Feature"
        elif col == "RiskLevel":
            status = "Target Variable"
        else:
            status = "Included - Valid Pre-Crash Feature"
            
        manifest.append({
            "feature": col,
            "type": str(df[col].dtype),
            "status": status
        })
        
    with open("data/feature_manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)
        
    print("Feature engineering complete.")

if __name__ == "__main__":
    engineer_features()
