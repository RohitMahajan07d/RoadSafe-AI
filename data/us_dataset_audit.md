# US Dataset Audit

**Sample Shape**: (500000, 24)

## Missing Values (%)
```
Start_Lat            0.0000
Start_Lng            0.0000
Severity             0.0000
Start_Time           0.0000
End_Time             0.0000
Weather_Condition    2.2918
Temperature(F)       2.1612
Humidity(%)          2.2968
Visibility(mi)       2.3518
Wind_Speed(mph)      7.4766
Sunrise_Sunset       0.2964
Bump                 0.0000
Junction             0.0000
Traffic_Signal       0.0000
Crossing             0.0000
Give_Way             0.0000
No_Exit              0.0000
Railway              0.0000
Roundabout           0.0000
Station              0.0000
Stop                 0.0000
Turning_Loop         0.0000
State                0.0000
Distance(mi)         0.0000
```

## Severity Distribution
```
Severity
2    0.796716
3    0.167988
4    0.026680
1    0.008616
```

## Top 20 Weather Conditions
```
Weather_Condition
Fair                       165691
Mostly Cloudy               65601
Cloudy                      53054
Clear                       52453
Partly Cloudy               45098
Overcast                    24790
Light Rain                  22805
Scattered Clouds            13226
Light Snow                   8248
Fog                          6417
Rain                         5343
Haze                         5026
Fair / Windy                 2282
Heavy Rain                   2009
Light Drizzle                1467
Thunder in the Vicinity      1135
Mostly Cloudy / Windy        1097
Cloudy / Windy               1082
T-Storm                      1052
Snow                          981
```

## State Distribution
```
State
CA    113106
FL     56838
TX     37525
SC     24811
NY     22501
NC     21925
VA     19729
PA     19105
MN     12241
OR     11628
GA     11083
TN     11030
AZ     10987
IL     10782
MI     10324
LA      9612
MD      9158
NJ      9055
OH      7625
WA      7098
AL      6578
UT      6311
CO      5845
OK      5462
MO      5023
CT      4525
IN      4438
MA      3919
WI      2183
KY      2105
MT      1841
NE      1812
IA      1735
AR      1406
NV      1401
KS      1368
DC      1234
RI      1079
MS      1016
WV       890
DE       886
ID       741
NM       685
NH       646
WY       246
ND       210
ME       167
VT        70
SD        15
```

## Decision Strategy
Random sampling across the entire dataset approximates stratification by State and Severity given the large law of numbers. The final dataset size is roughly 500K records, ensuring geographic, temporal, and severity diversity while preventing memory exhaustion.
