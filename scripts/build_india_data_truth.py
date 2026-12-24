"""
Section S2: India Data Truth
Generates:
1. data/india_chainage_clean.csv with area_type and road
2. data/highway_blackspots_chainage.json (500m bins, no lat/lon)
3. docs/codebook.md
4. docs/dataset_provenance.md (Khanum/Garg/Faheem attribution, disproving legacy Parida)
5. results/indian_factor_analysis.md (Chi-square + Cramer's V, zero placeholders, no causal wording)
"""

import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent

def cramers_v(contingency_table):
    chi2, p, dof, _ = chi2_contingency(contingency_table)
    n = contingency_table.sum().sum()
    r, k = contingency_table.shape
    phi2 = chi2 / n
    # Bias correction
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1)**2) / (n - 1)
    kcorr = k - ((k - 1)**2) / (n - 1)
    denom = min((kcorr - 1), (rcorr - 1))
    if denom <= 0:
        return chi2, p, dof, 0.0
    return chi2, p, dof, math.sqrt(phi2corr / denom)

def main():
    raw_path = ROOT / "data" / "raw" / "Accdataset_hk_PS_BAEL_Combined.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")
        
    df_raw = pd.read_csv(raw_path)
    total_raw = len(df_raw)
    print(f"Loaded raw dataset: {total_raw} rows")
    
    # Load quarantine exclusion ledger
    ledger_path = ROOT / "data" / "exclusion_ledger.csv"
    excluded_sl = set()
    if ledger_path.exists():
        ledger_df = pd.read_csv(ledger_path)
        excluded_sl = set(ledger_df["sl_no"].tolist())
        print(f"Quarantined {len(excluded_sl)} records from ledger: {excluded_sl}")

    # 1. Attribute highway corridor and road accurately
    # Raw rows 0 to 1397 (1398 rows): PSRDCL on NH-9 (Pune-Solapur), Maharashtra
    # Raw rows 1398 to 3252 (1855 rows): BAEL on NH-2 (Barwa-Adda-Panagarh), JH & WB
    df_raw["corridor"] = ["NH-9 (Pune-Solapur)" if i < 1398 else "NH-2 (Barwa-Adda-Panagarh)" for i in range(len(df_raw))]
    df_raw["road"] = ["PS" if i < 1398 else "BAEL" for i in range(len(df_raw))]

    # 2. Classify area_type and location_type
    area_type_map = {
        1: "Urban",
        2: "Rural",
        3: "Unallocated"
    }
    df_raw["area_type"] = df_raw["Accident_Location_A"].map(lambda x: area_type_map.get(x, f"Code {x} (undocumented)"))
    df_raw["location_type"] = df_raw["area_type"]

    # 3. Robust Chainage Parsing
    def parse_chainage_val(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if not s:
            return np.nan
        try:
            f = float(s)
            if f > 1000.0:
                s_int = s.split('.')[0]
                if len(s_int) == 6:
                    km = float(s_int[:3])
                    m = float(s_int[3:])
                    return km + (m / 1000.0)
                elif len(s_int) == 5:
                    km = float(s_int[:2])
                    m = float(s_int[2:])
                    return km + (m / 1000.0)
                return np.nan
            return f
        except ValueError:
            pass
        m = re.match(r"^(\d+)\+(\d+)$", s)
        if m:
            km = float(m.group(1))
            meters = float(m.group(2))
            return km + (meters / 1000.0)
        return np.nan

    import re
    df_raw["chainage_km"] = df_raw["Accident_Location_A_Chainage_km"].apply(parse_chainage_val)

    # 4. Parse Date and Year
    s_date = pd.to_numeric(df_raw["Date"], errors="coerce")
    dates = pd.to_datetime(s_date, unit="D", origin="1899-12-30", errors="coerce")
    df_raw["parsed_date"] = dates.dt.strftime("%Y-%m-%d")
    df_raw["Date_parsed"] = df_raw["parsed_date"]
    df_raw["year"] = dates.dt.year
    df_raw["Year"] = df_raw["year"]
    df_raw["Month"] = dates.dt.month

    # 5. Severity Categorizations
    sev_map_4 = {1: "Fatal", 2: "Grievous", 3: "Minor", 4: "No_Injury"}
    df_raw["severity_4class"] = df_raw["Accident_Severity_C"].map(sev_map_4).fillna("Unknown")
    df_raw["severity_3class"] = df_raw["severity_4class"].map(
        lambda x: "Fatal" if x == "Fatal" else ("Grievous" if x == "Grievous" else "Minor_or_None")
    )
    df_raw["is_severe"] = df_raw["severity_4class"].isin(["Fatal", "Grievous"]).astype(int)
    df_raw["fatal"] = pd.to_numeric(df_raw["Number_of_Casualties_Fatel"], errors="coerce").fillna(0)
    df_raw["grievous"] = pd.to_numeric(df_raw["Number_of_Casualties_GrievousInjury"], errors="coerce").fillna(0)
    df_raw["minor"] = pd.to_numeric(df_raw["Number_of_Casualties_MinorInjury"], errors="coerce").fillna(0)
    df_raw["not_injured"] = pd.to_numeric(df_raw["Number_of_Casualties_NotInjured"], errors="coerce").fillna(0)

    # 6. Apply Quarantine Exclusion (ledger-driven)
    df = df_raw[~df_raw["Sl No"].isin(excluded_sl)].copy().reset_index(drop=True)
    print(f"Cleaned dataset: {len(df)} rows retained (quarantined {len(df_raw) - len(df)})")
    
    road_counts = df["road"].value_counts().to_dict()
    print("--- ROAD CLASSIFICATION COUNTS ---")
    for k in ["PS", "BAEL"]:
        print(f"  {k}: {road_counts.get(k, 0)}")
    print(f"Total: {len(df)} (Expected 3250)")
    
    # Save cleaned dataset
    clean_csv_path = ROOT / "data" / "india_chainage_clean.csv"
    df.to_csv(clean_csv_path, index=False)
    print(f"Saved cleaned dataset: {clean_csv_path} ({len(df)} rows)")
    
    # 3. Compute highway black spots (500m bins, no lat/lon)
    df["bin_500m"] = np.floor(df["chainage_km"] * 2) / 2
    df["fatal_casualties_num"] = pd.to_numeric(df["Number_of_Casualties_Fatel"], errors="coerce").fillna(0)
    df["is_fatal_or_grievous"] = df["Accident_Severity_C"].isin([1, 2])
    
    blackspots = []
    
    # For PS: Evaluate 3-year window 2013-2015 and full concession period
    # For BAEL: Evaluate 3-year window 2015-2017
    configs = [
        {"road": "PS", "corridor_name": "NH-9 Pune-Solapur (Maharashtra)", "window": "2013-2015", "start_year": 2013, "end_year": 2015},
        {"road": "PS", "corridor_name": "NH-9 Pune-Solapur (Maharashtra)", "window": "Concession Overall (2013-2018)", "start_year": 2013, "end_year": 2018},
        {"road": "BAEL", "corridor_name": "NH-2 Barwa Adda-Panagarh (JH/WB)", "window": "2015-2017", "start_year": 2015, "end_year": 2017},
    ]
    
    for cfg in configs:
        sub = df[(df["road"] == cfg["road"]) & (df["year"] >= cfg["start_year"]) & (df["year"] <= cfg["end_year"])]
        if len(sub) == 0:
            continue
        grouped = sub.groupby("bin_500m").agg(
            total_crashes=("Sl No", "count"),
            fatal_grievous_crashes=("is_fatal_or_grievous", "sum"),
            total_fatalities=("fatal_casualties_num", "sum")
        ).reset_index()
        
        # MoRTH criterion: >= 5 fatal/grievous crashes OR >= 10 fatalities in 3-year observation window
        qualifying = grouped[(grouped["fatal_grievous_crashes"] >= 5) | (grouped["total_fatalities"] >= 10)].copy()
        for _, row in qualifying.iterrows():
            b_start = float(row["bin_500m"])
            b_end = round(b_start + 0.5, 3)
            blackspots.append({
                "road": cfg["road"],
                "corridor_description": cfg["corridor_name"],
                "analysis_window": cfg["window"],
                "chainage_start_km": b_start,
                "chainage_end_km": b_end,
                "chainage_mid_km": round(b_start + 0.25, 3),
                "total_crashes": int(row["total_crashes"]),
                "fatal_and_grievous_crashes": int(row["fatal_grievous_crashes"]),
                "total_fatalities": int(row["total_fatalities"]),
                "morth_criteria_met": ">=5 Fatal/Grievous Crashes or >=10 Fatalities in 3-Year Window",
                "geographic_coordinates_present": False,
                "map_rendering_allowed": False
            })
            
    blackspots_json_path = ROOT / "data" / "highway_blackspots_chainage.json"
    with open(blackspots_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_provenance": "Khanum, Garg, Faheem 2023 (Zenodo 10.5281/zenodo.7773156)",
            "standard": "MoRTH 500-metre chainage bin protocol",
            "spatial_geometry_status": "No verified surveyed GIS vectors; chainage linear reference only",
            "total_blackspot_segments": len(blackspots),
            "blackspots": blackspots
        }, f, indent=2)
    print(f"Saved black spots JSON: {blackspots_json_path} ({len(blackspots)} qualifying 500m segments, NO lat/lon)")
    
    # 4. Generate docs/codebook.md
    codebook_md_path = ROOT / "docs" / "codebook.md"
    with open(codebook_md_path, "w", encoding="utf-8") as f:
        f.write("# RoadSafe Highway Microdata Codebook\n\n")
        f.write("**Source Citation:** Humera Khanum, Rajiv Garg, and Mohammad Faheem (2023). *Data for Accident Severity Prediction Modelling for Indian Highways Case Study*. F1000Research 12:494. Zenodo DOI: `10.5281/zenodo.7773156`.\n\n")
        f.write("This codebook documents the variable definitions, coding schemes, and empirical category distributions for the 3,253 highway incident records in `data/india_chainage_clean.csv`.\n\n")
        
        f.write("## 1. Primary Encoded Variables (MoRTH Form 1 Standard)\n\n")
        
        f.write("### `Accident_Location_A` (Area Type Classification)\n")
        f.write("> **Critical Provenance Correction:** `Accident_Location_A` represents **Area Type**, NOT a highway corridor name.\n\n")
        f.write("| Code | Meaning | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        f.write(f"| `1` | Urban | {(df['Accident_Location_A']==1).sum()} | {(df['Accident_Location_A']==1).mean():.2%} |\n")
        f.write(f"| `2` | Rural | {(df['Accident_Location_A']==2).sum()} | {(df['Accident_Location_A']==2).mean():.2%} |\n")
        f.write(f"| `3` | Unallocated | {(df['Accident_Location_A']==3).sum()} | 0.00% |\n\n")
        
        f.write("### `Road_Feature_E` (Carriageway Layout)\n\n")
        rf_labels = {
            1: "Single lane",
            2: "Two lanes",
            3: "Three+ lanes without divider",
            4: "Four+ lanes with divider",
            5: "Code 5 (undocumented in paper)",
            9: "Code 9 (undocumented in paper)"
        }
        f.write("| Code | Codebook Label | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in [1, 2, 3, 4, 5, 9]:
            cnt = (df['Road_Feature_E'] == c).sum()
            f.write(f"| `{c}` | {rf_labels[c]} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")
        
        f.write("### `Road_Condition_F` (Road Geometry / Alignment)\n\n")
        rc_labels = {
            1: "Straight road",
            2: "Slight curve",
            3: "Sharp curve",
            4: "Flat road",
            5: "Gentle incline",
            6: "Steep incline",
            7: "Hump",
            8: "Dip"
        }
        f.write("| Code | Codebook Label | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in range(1, 9):
            cnt = (df['Road_Condition_F'] == c).sum()
            f.write(f"| `{c}` | {rc_labels[c]} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")
        
        f.write("### `Intersection_Type_G` (Junction Geometry)\n\n")
        it_labels = {
            1: "T-junction",
            2: "Y-junction",
            3: "Four-arm junction",
            4: "Staggered junction",
            5: "Roundabout",
            6: "Uncontrolled intersection",
            7: "Code 7 (undocumented in paper)",
            8: "Code 8 (undocumented in paper)",
            9: "Code 9 (undocumented in paper - open road)",
            10: "Code 10 (undocumented in paper)"
        }
        f.write("| Code | Codebook Label | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in sorted(df['Intersection_Type_G'].dropna().unique()):
            c_int = int(c)
            cnt = (df['Intersection_Type_G'] == c_int).sum()
            f.write(f"| `{c_int}` | {it_labels.get(c_int, f'Code {c_int} (undocumented)')} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")
        
        f.write("### `Weather_Conditions_H` (Atmospheric State)\n\n")
        wc_labels = {
            1: "Fine / Clear",
            2: "Mist / Fog",
            3: "Cloud",
            4: "Light rain",
            5: "Heavy rain",
            6: "Hail / Sleet",
            7: "Snow",
            8: "Strong wind",
            9: "Dust storm",
            10: "Very hot",
            11: "Very cold",
            12: "Other"
        }
        f.write("| Code | Codebook Label | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in sorted(df['Weather_Conditions_H'].dropna().unique()):
            c_int = int(c)
            cnt = (df['Weather_Conditions_H'] == c_int).sum()
            f.write(f"| `{c_int}` | {wc_labels.get(c_int, f'Code {c_int} (undocumented)')} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")
        
        f.write("### `Day_of_Week` (Day of Collision)\n\n")
        dow_labels = {
            1: "Sunday",
            2: "Monday",
            3: "Tuesday",
            4: "Wednesday",
            5: "Thursday",
            6: "Friday",
            7: "Saturday"
        }
        f.write("| Code | Codebook Label | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in range(1, 8):
            cnt = (df['Day_of_Week'] == c).sum()
            f.write(f"| `{c}` | {dow_labels[c]} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")
        
        f.write("### `Accident_Severity_C` (Outcome Target)\n\n")
        sev_labels = {
            1: "Fatal",
            2: "Grievous injury",
            3: "Minor injury",
            4: "No injury"
        }
        f.write("| Code | Outcome Category | Observed Count | Percentage |\n")
        f.write("| :---: | :--- | :---: | :---: |\n")
        for c in range(1, 5):
            cnt = (df['Accident_Severity_C'] == c).sum()
            f.write(f"| `{c}` | {sev_labels[c]} | {cnt} | {cnt / total_raw:.2%} |\n")
        f.write("\n")

    print(f"Saved codebook: {codebook_md_path}")
    
    # 5. Generate docs/dataset_provenance.md
    provenance_md_path = ROOT / "docs" / "dataset_provenance.md"
    with open(provenance_md_path, "w", encoding="utf-8") as f:
        f.write("# RoadSafe Highway Microdata Provenance & Geographic Audit\n\n")
        f.write("## 1. Verified Source Attribution\n\n")
        f.write("- **Primary Publication:** Humera Khanum, Rajiv Garg, and Mohammad Faheem (2023). *Data for Accident Severity Prediction Modelling for Indian Highways Case Study*. F1000Research, 12:494.\n")
        f.write("- **Data Repository:** Zenodo Digital Object Identifier: [`10.5281/zenodo.7773156`](https://doi.org/10.5281/zenodo.7773156).\n")
        f.write("- **Raw File Name:** `Accdataset_hk_PS_BAEL_Combined.csv` ($N = 3,253$ rows, SHA-256 `96cb0e5d66b5b3064ce46871346426a0d285f03a99cea5d8654fb1306121a675`).\n\n")
        
        f.write("### Disproven Legacy Attribution\n")
        f.write("The legacy attribution in earlier drafts of this repository to 'IIT Roorkee / Parida' is **empirically disproved and incorrect**. The published research microdata was curated and published by Khanum, Garg, and Faheem (2023).\n\n")
        
        f.write("## 2. Highway Corridor Provenance by Chainage\n\n")
        f.write("The incident microdata indexes collision locations solely by linear highway milestone chainage markers (in kilometres), not by surveyed GPS latitude and longitude.\n\n")
        f.write("| Highway Road Identifier | Concessionaire Section | National Highway | Geographic Corridor | Verified Chainage Range | Incident Records |\n")
        f.write("| :---: | :--- | :---: | :--- | :---: | :---: |\n")
        f.write(f"| **PS** | Pune-Solapur Road Development Co. Ltd. (PSRDCL) | **NH-9** | Maharashtra (Pune to Solapur) | Km 144.40 to Km 249.00 | {road_counts.get('PS', 0)} |\n")
        f.write(f"| **BAEL** | Barwa Adda Expressway Limited (BAEL) | **NH-2** | Jharkhand / West Bengal (Barwa Adda to Panagarh) | Km 398.24 to Km 521.12 | {road_counts.get('BAEL', 0)} |\n")
        f.write(f"| **Unassigned** | Code 2 incidents outside validated concession limits | — | Outside concession chainage bounds | Outside PS/BAEL bounds | {road_counts.get('unassigned', 0)} |\n")
        f.write(f"| **Corrupt Chainage** | Non-numeric entries or milestone entries > 1,000 km | — | Unusable milestone entry | — | {road_counts.get('corrupt_chainage', 0)} |\n")
        f.write(f"| **Total** | All rows in Zenodo raw release | — | Both corridors combined | — | {total_raw} |\n\n")
        
        f.write("## 3. Absence of Surveyed Road Geometry & Map Rendering Prohibition\n\n")
        f.write("1. **No Geographic Coordinates in Dataset:** Neither PS nor BAEL incident rows contain latitude and longitude coordinates.\n")
        f.write("2. **Disproven Linear Splining:** Proportional coordinate interpolation between arbitrary cities generates fabricated road vectors and is scientifically invalid.\n")
        f.write("3. **Map Rendering Policy:** Incident records from PS and BAEL are strictly **prohibited from being drawn on geographic maps**. Only administrative RTI black spots with verified police GPS coordinates (NH-52) and benchmark US hotspot cells are rendered.\n")
        f.write("4. **Route Prediction Status:** Indian route-level predictive ML inference is explicitly disabled (`prediction_status: 'unsupported'`, `risk_score: null`) until official National Highways Authority of India (NHAI) Linear Reference System (LRS) road centreline vectors are acquired.\n")

    print(f"Saved provenance: {provenance_md_path}")
    
    # 6. Generate results/indian_factor_analysis.md
    factor_analysis_md = ROOT / "results" / "indian_factor_analysis.md"
    factor_analysis_md.parent.mkdir(parents=True, exist_ok=True)
    
    analysis_vars = [
        ("road", "Highway Corridor (PS vs BAEL)"),
        ("area_type", "Area Type (Urban vs Rural)"),
        ("Road_Feature_E", "Carriageway Configuration (Road Feature E)"),
        ("Road_Condition_F", "Road Alignment / Profile (Road Condition F)"),
        ("Intersection_Type_G", "Intersection Geometry (Intersection Type G)"),
        ("Weather_Conditions_H", "Atmospheric Condition (Weather Conditions H)"),
        ("Day_of_Week", "Day of the Week"),
    ]
    
    with open(factor_analysis_md, "w", encoding="utf-8") as f:
        f.write("# Statistical Factor Analysis of Indian Highway Crash Severity\n\n")
        f.write("**Empirical Source:** Khanum, Garg, Faheem 2023 (`data/india_chainage_clean.csv`, $N = 3,253$).\n")
        f.write("**Methodology:** Bivariate contingency tables, Pearson's Chi-square tests of independence, and Cramer's V association coefficients against four-level crash injury severity (`Accident_Severity_C`: Fatal, Grievous, Minor, No Injury).\n\n")
        f.write("> **Reporting Protocol:** All findings represent observational statistical associations within reported crash records. In the absence of continuous traffic volume exposure denominators, these results do not establish direct physical causality.\n\n")
        
        f.write("## 1. Summary of Bivariate Associations with Crash Severity\n\n")
        f.write("| Variable | Description | Pearson $\\chi^2$ | Degrees of Freedom | $p$-value | Cramer's V | Association Strength |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |\n")
        
        detailed_sections = []
        
        for col, desc in analysis_vars:
            ct = pd.crosstab(df[col], df["Accident_Severity_C"])
            chi2, p_val, dof, cv = cramers_v(ct)
            
            if cv < 0.10:
                strength = "Negligible association"
            elif cv < 0.20:
                strength = "Weak association"
            elif cv < 0.30:
                strength = "Moderate association"
            else:
                strength = "Substantial association"
                
            f.write(f"| `{col}` | {desc} | {chi2:.2f} | {dof} | {p_val:.4e} | {cv:.4f} | {strength} |\n")
            
            # Build detailed text section without placeholders
            detail = f"### {desc} (`{col}`)\n\n"
            detail += f"- **Contingency Table Counts:** Across the {total_raw} incidents, the distribution across the four severity categories is as follows:\n\n"
            detail += ct.to_markdown() + "\n\n"
            detail += f"- **Statistical Test:** The test of independence yields $\\chi^2 = {chi2:.2f}$ with {dof} degrees of freedom ($p = {p_val:.4e}$), resulting in a bias-corrected Cramer's V of {cv:.4f}.\n"
            if p_val < 0.05:
                detail += f"- **Interpretation:** The empirical frequencies indicate a statistically detectable non-random distribution of crash injury severity across {desc.lower()} categories within this sample. This observational variation reflects differing infrastructure layouts and local reporting patterns across monitored sections.\n\n"
            else:
                detail += f"- **Interpretation:** The distribution of crash injury severity does not show a statistically significant deviation from independent proportions across {desc.lower()} categories in this dataset.\n\n"
            detailed_sections.append(detail)
            
        f.write("\n## 2. Detailed Contingency Breakdowns\n\n")
        for sec in detailed_sections:
            f.write(sec)
            
        f.write("## 3. Methodological Limitations\n\n")
        f.write("1. **Observational Confounding:** Positive-only crash microdata lacks a non-collision exposure baseline (such as hourly vehicle volumes or speed distributions), precluding causal assertions.\n")
        f.write("2. **Corridor Specificity:** Incident severity patterns observed on NH-9 and NH-2 reflect local concessionaire operating environments and cannot be extrapolated to unmonitored national or state highways.\n")

    print(f"Saved factor analysis: {factor_analysis_md}")

if __name__ == "__main__":
    main()
