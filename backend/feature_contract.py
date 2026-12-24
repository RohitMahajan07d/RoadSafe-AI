"""
RoadSafe Unified Feature Contract (Version 2.0.0)
Single authoritative contract shared between training pipelines and inference runtime.

Provides documented source, meaning, encoding, missing-value policy, and runtime
availability for every feature in the RoadSafe severity prediction framework.
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

CONTRACT_VERSION = "2.0.0"

@dataclass
class FeatureSpec:
    name: str
    source_field: str
    category: str # 'measured_input', 'derived_temporal', 'infrastructure_geometry', 'environmental'
    data_type: str # 'numeric', 'binary', 'categorical_one_hot'
    availability_at_query_time: bool
    missing_value_policy: str
    codebook_definition: str
    runtime_default: Any = None

FEATURE_REGISTRY: List[FeatureSpec] = [
    FeatureSpec(
        name="Hour",
        source_field="Time_of_Accident",
        category="measured_input",
        data_type="numeric",
        availability_at_query_time=True,
        missing_value_policy="Extract integer hour (0-23) from HH:MM; default to 12 if missing",
        codebook_definition="Crash time hour of day (0-23)",
        runtime_default=12
    ),
    FeatureSpec(
        name="IsNight",
        source_field="Time_of_Accident",
        category="derived_temporal",
        data_type="binary",
        availability_at_query_time=True,
        missing_value_policy="1 if Hour in [20,21,22,23,0,1,2,3,4,5] else 0",
        codebook_definition="Indicator for unilluminated or nighttime driving hours",
        runtime_default=0
    ),
    FeatureSpec(
        name="DayOfWeek",
        source_field="Day_of_Week",
        category="measured_input",
        data_type="numeric",
        availability_at_query_time=False,
        missing_value_policy="Ordinal code 1-7 in source data. At query time, not provided by user without departure date; marked unknown",
        codebook_definition="Day of week (1 to 7) per MoRTH Form 1",
        runtime_default=None
    ),
    FeatureSpec(
        name="chainage_km",
        source_field="Accident_Location_A_Chainage_km",
        category="infrastructure_geometry",
        data_type="numeric",
        availability_at_query_time=False,
        missing_value_policy="Concessionaire linear chainage in km. Not available for general road routing without official GIS LRS monuments",
        codebook_definition="Kilometer chainage marker along highway concession",
        runtime_default=None
    ),
    FeatureSpec(
        name="location_type_Urban",
        source_field="Accident_Location_A",
        category="infrastructure_geometry",
        data_type="binary",
        availability_at_query_time=False,
        missing_value_policy="1 if Accident_Location_A == 1 (Urban), 0 otherwise",
        codebook_definition="MoRTH Form 1 Area Classification: Urban (1) vs Rural (2). Not a highway corridor identifier",
        runtime_default=0
    ),
    FeatureSpec(
        name="road_feat_lane_config",
        source_field="Road_Feature_E",
        category="infrastructure_geometry",
        data_type="categorical_one_hot",
        availability_at_query_time=False,
        missing_value_policy="Source codes: 1=Single lane, 2=2 lanes without divider, 3=2 lanes with divider, 4=4 lanes or more with divider, 5=Bridge/Flyover. Unavailable at runtime without road sensor GIS layer",
        codebook_definition="Lane and median physical infrastructure configuration per MoRTH Form 1 Item E",
        runtime_default=None
    ),
    FeatureSpec(
        name="road_cond_alignment",
        source_field="Road_Condition_F",
        category="infrastructure_geometry",
        data_type="categorical_one_hot",
        availability_at_query_time=False,
        missing_value_policy="Source codes: 1=Straight road, 2=Curved road, 3=Steep incline/gradient, 4=Hump/Dip. NOT pavement wetness/traction. Unavailable at runtime without road geometry survey",
        codebook_definition="Physical road alignment / profile per MoRTH Form 1 Item F",
        runtime_default=None
    ),
    FeatureSpec(
        name="weather_env",
        source_field="Weather_Conditions_H",
        category="environmental",
        data_type="categorical_one_hot",
        availability_at_query_time=True,
        missing_value_policy="Source codes: 1=Fine/Clear, 2=Mist/Fog, 3=Rain, 4=Cloudy, 5=Snow/Hail, etc. Mapped from query weather selection",
        codebook_definition="Atmospheric weather state at time of crash per MoRTH Form 1 Item H",
        runtime_default="Clear"
    ),
    FeatureSpec(
        name="intersection_type",
        source_field="Intersection_Type_G",
        category="infrastructure_geometry",
        data_type="categorical_one_hot",
        availability_at_query_time=False,
        missing_value_policy="Source codes: 1=T-Junction, 2=Y-Junction, 3=Four-arm, 4=Staggered, 5=Roundabout, etc. 57.5% missing in raw data (unrecorded). Missing value treated as 'Unrecorded/Open Road', not verified absence",
        codebook_definition="Type of road junction per MoRTH Form 1 Item G",
        runtime_default="Unrecorded"
    )
]

# Weather mapping from query input string to MoRTH Weather_Conditions_H codes
WEATHER_STRING_TO_MORTH_CODE: Dict[str, float] = {
    "Clear": 1.0,  # Fine / Sunny
    "Fog": 2.0,    # Mist / Fog
    "Rain": 3.0,   # Rain
    "Cloudy": 4.0, # Cloud
    "Snow": 5.0    # Sleet / Snow / Hail
}

MORTH_CODE_TO_WEATHER_LABEL: Dict[float, str] = {
    1.0: "Clear / Fine",
    2.0: "Mist / Fog",
    3.0: "Rain",
    4.0: "Cloudy",
    5.0: "Snow / Sleet",
    8.0: "Strong Wind",
    9.0: "Dust Storm",
    10.0: "Other / Extreme"
}

ROAD_FEATURE_E_LABELS: Dict[int, str] = {
    1: "Single Lane",
    2: "Two Lanes (No Median)",
    3: "Two Lanes (With Median)",
    4: "Multi-Lane (Divided)",
    5: "Bridge / Flyover",
    9: "Other Layout"
}

ROAD_CONDITION_F_LABELS: Dict[float, str] = {
    1.0: "Straight Tangent",
    2.0: "Curved Alignment",
    3.0: "Steep Gradient / Incline",
    4.0: "Hump / Dip",
    5.0: "Culvert Proximity",
    6.0: "Under Construction",
    7.0: "Pothole Defect",
    8.0: "Loose Gravel"
}

def get_training_features(df: pd.DataFrame, include_chainage: bool = True) -> (pd.DataFrame, List[str]):
    """
    Transforms cleaned dataset into a mathematically rigorous feature matrix
    strictly respecting feature semantics and preventing target leakage.
    """
    features_df = pd.DataFrame(index=df.index)

    # 1. Hour and IsNight
    if "Hour" in df.columns:
        features_df["Hour"] = df["Hour"].astype(int)
    else:
        features_df["Hour"] = df["Time_of_Accident"].apply(lambda t: int(str(t).split(":")[0]) if pd.notna(t) and ":" in str(t) else 12)
    features_df["IsNight"] = features_df["Hour"].isin([20, 21, 22, 23, 0, 1, 2, 3, 4, 5]).astype(int)

    # 2. DayOfWeek (Ordinal 1-7)
    features_df["DayOfWeek"] = pd.to_numeric(df["Day_of_Week"], errors="coerce").fillna(1).astype(int)

    # 3. Location Type (Urban vs Rural from Accident_Location_A)
    features_df["is_urban"] = (df["Accident_Location_A"] == 1).astype(int)

    # 4. Corridor Attribution (NH-9 vs NH-2)
    features_df["corridor_is_nh9"] = (df["corridor"] == "NH-9 (Pune-Solapur)").astype(int)

    # 5. Chainage (Optional for ablation study)
    if include_chainage:
        features_df["chainage_km"] = df["chainage_km"].astype(float)

    # 6. Categoricals with explicit prefix
    # Weather
    weather_codes = df["Weather_Conditions_H"].fillna(-1).astype(float)
    for code in [1.0, 2.0, 3.0, 4.0]:
        features_df[f"weather_code_{int(code)}"] = (weather_codes == code).astype(int)

    # Road Feature E (Lane layout)
    feat_codes = df["Road_Feature_E"].fillna(-1).astype(int)
    for code in [1, 2, 4]:
        features_df[f"road_feat_{code}"] = (feat_codes == code).astype(int)

    # Road Condition F (Alignment/Profile: Straight, Curve, etc.)
    cond_codes = df["Road_Condition_F"].fillna(-1).astype(float)
    for code in [1.0, 2.0, 3.0, 4.0]:
        features_df[f"road_alignment_{int(code)}"] = (cond_codes == code).astype(int)

    # Intersection G
    is_open_road = df["Intersection_Type_G"].isna().astype(int)
    features_df["intersection_unrecorded_open_road"] = is_open_road

    feature_cols = list(features_df.columns)
    return features_df, feature_cols
