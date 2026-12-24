# Indian Dataset Audit

**Shape**: (3253, 35)

## Data Types
```
Sl No                                         int64
Accident_Index                                int64
Date                                          int64
Day_of_Week                                   int64
Time_of_Accident                             object
Accident_Location_A                           int64
Accident_Location_A_Chainage_km              object
Accident_Location_A_Chainage_km_RoadSide     object
Nature_of_Accident_B1                        object
Nature_of_Accident_B2                        object
Nature_of_Accident_B3                       float64
Accident_Severity_C                           int64
Classification_of_Accident_C1               float64
Classification_of_Accident_C2               float64
Classification_of_Accident_C3               float64
Causes_D1                                    object
Causes_D2                                    object
Causes_D3                                    object
Causes_D4                                    object
Causes_D5                                   float64
Road_Feature_E                                int64
Road_Condition_F                            float64
Intersection_Type_G                         float64
Weather_Conditions_H                        float64
Vehicle_Type_Involved_J_V1                    int64
Vehicle_Type_Involved_J_V2                  float64
Vehicle_Type_Involved_J_V3                  float64
Vehicle_Type_Involved_J_V4                  float64
Number_of_Vehicles                            int64
Number_of_Casualties_Fatel                   object
Number_of_Casualties_GrievousInjury         float64
Number_of_Casualties_MinorInjury            float64
Number_of_Casualties_NotInjured             float64
Number_of_Casualties                          int64
Remarks                                     float64
```

## Missing Values
```
Sl No                                          0
Accident_Index                                 0
Date                                           0
Day_of_Week                                    0
Time_of_Accident                               0
Accident_Location_A                            0
Accident_Location_A_Chainage_km                0
Accident_Location_A_Chainage_km_RoadSide       0
Nature_of_Accident_B1                          1
Nature_of_Accident_B2                       3244
Nature_of_Accident_B3                       3252
Accident_Severity_C                            0
Classification_of_Accident_C1                  1
Classification_of_Accident_C2               3012
Classification_of_Accident_C3               3248
Causes_D1                                      1
Causes_D2                                   3067
Causes_D3                                   3222
Causes_D4                                   3249
Causes_D5                                   3253
Road_Feature_E                                 0
Road_Condition_F                               1
Intersection_Type_G                         1869
Weather_Conditions_H                          22
Vehicle_Type_Involved_J_V1                     0
Vehicle_Type_Involved_J_V2                  2497
Vehicle_Type_Involved_J_V3                  3248
Vehicle_Type_Involved_J_V4                  3252
Number_of_Vehicles                             0
Number_of_Casualties_Fatel                  2976
Number_of_Casualties_GrievousInjury         1966
Number_of_Casualties_MinorInjury            1711
Number_of_Casualties_NotInjured             2733
Number_of_Casualties                           0
Remarks                                     3253
```

**Columns with >30% missing**: ['Nature_of_Accident_B2', 'Nature_of_Accident_B3', 'Classification_of_Accident_C2', 'Classification_of_Accident_C3', 'Causes_D2', 'Causes_D3', 'Causes_D4', 'Causes_D5', 'Intersection_Type_G', 'Vehicle_Type_Involved_J_V2', 'Vehicle_Type_Involved_J_V3', 'Vehicle_Type_Involved_J_V4', 'Number_of_Casualties_Fatel', 'Number_of_Casualties_GrievousInjury', 'Number_of_Casualties_MinorInjury', 'Number_of_Casualties_NotInjured', 'Remarks']

**Potential Post-Crash Leakage Features**: ['Number_of_Casualties_NotInjured']

## Value Counts
### Accident_Severity_C
```
Accident_Severity_C
3    1251
2    1215
4     513
1     274
```

### Weather_Conditions_H
```
Weather_Conditions_H
1.0     1892
2.0      593
10.0     220
3.0      217
9.0       95
4.0       90
8.0       48
11.0      33
12.0      24
NaN       22
5.0       11
7.0        7
6.0        1
```

### Road_Feature_E
```
Road_Feature_E
4    2623
2     595
1      29
3       4
5       1
9       1
```

### Road_Condition_F
```
Road_Condition_F
1.0    2594
2.0     285
4.0     245
3.0      72
5.0      18
8.0      17
6.0      15
7.0       6
NaN       1
```

### Accident_Location_A
```
Accident_Location_A
2    2742
1     511
```

### Year Distribution
```
Date
1970    3253
```

