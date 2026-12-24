import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import scipy.stats as stats

def run_eda():
    path = "data/raw/Accdataset_hk_PS_BAEL_Combined.csv"
    if not os.path.exists(path):
        print("Dataset not found")
        return
        
    df = pd.read_csv(path)
    
    # We want to identify the top 5 factors correlating with frequency and severity.
    # Frequency: value counts / histograms
    # Severity: statistical tests (Chi-Square for categorical vs Severity, ANOVA for numeric)
    
    with open("results/indian_factor_analysis.md", "w") as f:
        f.write("# Indian Dataset Factor Analysis\n\n")
        
        # 1. Frequency Analysis
        f.write("## 1. Frequency Analysis\n")
        f.write("The factors driving the highest accident frequency (raw counts) are:\n")
        
        # We will extract features and count them
        freq_factors = []
        for col in ["Weather_Conditions_H", "Road_Feature_E", "Road_Condition_F", "Intersection_Type_I"]:
            if col in df.columns:
                top_val = df[col].value_counts().index[0]
                freq_factors.append((col, top_val, df[col].value_counts().iloc[0]))
                
        # Sort by count
        freq_factors = sorted(freq_factors, key=lambda x: x[2], reverse=True)
        for factor, val, count in freq_factors[:5]:
            f.write(f"- **{factor}**: The majority of accidents occur under condition '{val}' ({count} accidents)\n")
            
        f.write("\n")
        
        # 2. Severity Analysis
        f.write("## 2. Severity Correlation Analysis\n")
        
        # Ensure Severity is numeric
        if "Accident_Severity_C" in df.columns:
            # Map severity to numeric if it's text
            # Usually severity is like 'Fatal', 'Grievous Injury', 'Minor Injury', 'No Injury'
            # Or numeric 1,2,3,4
            
            # Let's create a proxy numeric target for ANOVA
            df["severity_num"] = pd.to_numeric(df["Accident_Severity_C"], errors='coerce')
            if df["severity_num"].isnull().all():
                # mapping
                mapping = {"Fatal": 1, "Grievous Injury": 2, "Minor Injury": 3, "No Injury": 4, 
                           "fatal": 1, "grievous": 2, "minor": 3, "none": 4}
                df["severity_num"] = df["Accident_Severity_C"].map(lambda x: mapping.get(str(x).lower(), np.nan))
            
            # Chi-square for categoricals
            chi2_results = []
            for col in ["Weather_Conditions_H", "Road_Feature_E", "Road_Condition_F", "Intersection_Type_I", "Accident_Location_A"]:
                if col in df.columns:
                    contingency = pd.crosstab(df[col], df["Accident_Severity_C"])
                    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                        chi2, p, dof, ex = stats.chi2_contingency(contingency)
                        chi2_results.append((col, chi2, p))
            
            chi2_results = sorted(chi2_results, key=lambda x: x[1], reverse=True)
            f.write("### Chi-Square Tests (Categorical vs Severity)\n")
            for col, chi2, p in chi2_results:
                f.write(f"- **{col}**: Chi2 = {chi2:.2f}, p-value = {p:.4f}\n")
            
            f.write("\n")
            
            # Identify Top 3 overall (from prompt: "top 3 factors found")
            f.write("## Conclusion\n")
            if len(chi2_results) >= 3:
                top_3 = [x[0] for x in chi2_results[:3]]
                f.write(f"The top 3 factors most strongly correlated with severity are: {', '.join(top_3)}.\n")
                
        # Generate some charts
        plt.figure(figsize=(10,6))
        if "Accident_Severity_C" in df.columns:
            sns.countplot(data=df, x="Accident_Severity_C")
            plt.title("Severity Distribution")
            plt.savefig("results/figures/severity_distribution.png")
            plt.close()
            
        if "Weather_Conditions_H" in df.columns:
            plt.figure(figsize=(10,6))
            sns.countplot(data=df, y="Weather_Conditions_H", order=df["Weather_Conditions_H"].value_counts().index)
            plt.title("Accidents by Weather")
            plt.savefig("results/figures/weather_frequency.png")
            plt.close()
            
    print("Indian EDA complete.")

if __name__ == "__main__":
    run_eda()
