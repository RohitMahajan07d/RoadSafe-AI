# Validation Strategy

## Primary Validation: Spatial BlockCV
Random splitting inflates metrics due to spatial autocorrelation. We hold out complete geographic blocks (States) to test true geographic generalization.

- **Train States**: 40 states
- **Test States**: 9 states (PA, WY, VT, NM, GA, AZ, MI, KY, MS)
- **Train Records**: 444379
- **Test Records**: 55621

## Secondary Validation: Temporal Holdout
If timestamps are available and used later, the strategy is to train on 2016-2021 and test on 2022-2023 to prove temporal generalization.
