# Data preparation

- Input rows: 98000; output rows: 98000
- Output features: 29
- Excluded feature: id; identifiers are saved separately.
- Removed rows: 0. Missing values and constant features trigger an error.
- Repeated feature rows retained: 0
- Extreme values are retained because their origin is unknown.
- Transformation: z = (x - column_mean) / column_standard_deviation.
- StandardScaler is fitted on the full dataset for clustering this dataset.
- Integer features are treated as numeric. This is a modeling assumption.
- Maximum absolute mean after scaling: 1.39e-16
- Maximum deviation of standard deviation from 1: 3.33e-16
- Prepared matrix and scaler parameters: ../outputs/prepared.npz
