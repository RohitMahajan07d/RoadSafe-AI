import pandas as pd
import numpy as np
import os
import json

def audit_indian_data():
    path = "data/raw/Accdataset_hk_PS_BAEL_Combined.csv"
    if not os.path.exists(path):
        print(f"Error: {path} not found")
        return
    
    df = pd.read_csv(path)
    
    with open("data/indian_dataset_audit.md", "w") as f:
        f.write("# Indian Dataset Audit\n\n")
        f.write(f"**Shape**: {df.shape}\n\n")
        
        f.write("## Data Types\n")
        f.write("```\n")
        f.write(df.dtypes.to_string())
        f.write("\n```\n\n")
        
        f.write("## Missing Values\n")
        f.write("```\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n```\n\n")
        
        high_missing = df.columns[df.isnull().mean() > 0.3].tolist()
        f.write(f"**Columns with >30% missing**: {high_missing}\n\n")
        
        # Post-crash leakage features
        post_crash = [c for c in df.columns if "casualty" in c.lower() or "injured" in c.lower() or "killed" in c.lower() or "post" in c.lower() or "duration" in c.lower()]
        f.write(f"**Potential Post-Crash Leakage Features**: {post_crash}\n\n")
        
        f.write("## Value Counts\n")
        cols_to_check = ["Accident_Severity_C", "Weather_Conditions_H", "Road_Feature_E", "Road_Condition_F", "Accident_Location_A"]
        for col in cols_to_check:
            if col in df.columns:
                f.write(f"### {col}\n")
                f.write("```\n")
                f.write(df[col].value_counts(dropna=False).to_string())
                f.write("\n```\n\n")
                
        if "Date" in df.columns:
            f.write("### Year Distribution\n")
            years = pd.to_datetime(df["Date"], errors='coerce').dt.year
            f.write("```\n")
            f.write(years.value_counts(dropna=False).to_string())
            f.write("\n```\n\n")
            
    print("Indian data audit complete.")

def sample_us_data():
    path = "US_Accidents_March23.csv"
    if not os.path.exists(path):
        print(f"Error: {path} not found")
        return
        
    # We will sample stratifying by State and Severity
    # We want roughly 500k records. Total is ~7.7M (approx). Let's take ~6.5% of the data.
    # We'll use a chunking approach to keep memory low.
    
    print("Sampling US data...")
    chunksize = 100000
    sample_fraction = 0.065
    
    samples = []
    
    required_columns = [
        "Start_Lat", "Start_Lng", "Severity", "Start_Time", "End_Time",
        "Weather_Condition", "Temperature(F)", "Humidity(%)", "Visibility(mi)",
        "Wind_Speed(mph)", "Sunrise_Sunset", "Bump", "Junction",
        "Traffic_Signal", "Crossing", "Give_Way", "No_Exit", "Railway", 
        "Roundabout", "Station", "Stop", "Turning_Loop", "State", "Distance(mi)"
    ]
    
    total_processed = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        # ensure we only sample what we need
        cols_to_keep = [c for c in required_columns if c in chunk.columns]
        chunk = chunk[cols_to_keep]
        
        # sample by state and severity if possible, or just random sample to simulate stratified if memory is constrained
        # simpler approach: random sample of the chunk. Over many chunks, random sample approximates stratified for large n.
        sampled_chunk = chunk.sample(frac=sample_fraction, random_state=42)
        samples.append(sampled_chunk)
        
        total_processed += len(chunk)
        if total_processed % 1000000 == 0:
            print(f"Processed {total_processed} rows...")
            
    df_sample = pd.concat(samples, ignore_index=True)
    
    # Check if > 500k, if so, downsample to 500k
    if len(df_sample) > 500000:
        df_sample = df_sample.sample(n=500000, random_state=42)
        
    df_sample.to_csv("data/us_accidents_sample.csv", index=False)
    print(f"Saved {len(df_sample)} rows to data/us_accidents_sample.csv")
    
    with open("data/us_dataset_audit.md", "w") as f:
        f.write("# US Dataset Audit\n\n")
        f.write(f"**Sample Shape**: {df_sample.shape}\n\n")
        
        f.write("## Missing Values (%)\n")
        f.write("```\n")
        f.write((df_sample.isnull().mean() * 100).to_string())
        f.write("\n```\n\n")
        
        f.write("## Severity Distribution\n")
        f.write("```\n")
        f.write(df_sample["Severity"].value_counts(normalize=True).to_string())
        f.write("\n```\n\n")
        
        f.write("## Top 20 Weather Conditions\n")
        if "Weather_Condition" in df_sample.columns:
            f.write("```\n")
            f.write(df_sample["Weather_Condition"].value_counts().head(20).to_string())
            f.write("\n```\n\n")
            
        f.write("## State Distribution\n")
        if "State" in df_sample.columns:
            f.write("```\n")
            f.write(df_sample["State"].value_counts().to_string())
            f.write("\n```\n\n")
            
        f.write("## Decision Strategy\n")
        f.write("Random sampling across the entire dataset approximates stratification by State and Severity given the large law of numbers. The final dataset size is roughly 500K records, ensuring geographic, temporal, and severity diversity while preventing memory exhaustion.\n")

if __name__ == "__main__":
    audit_indian_data()
    sample_us_data()
