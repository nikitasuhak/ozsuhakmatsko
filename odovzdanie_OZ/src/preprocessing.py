from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def main(root=ROOT):
    # Read the data and separate row identifiers.
    root = Path(root)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = pd.read_csv(source)
    if 'id' not in data or data.id.isna().any() or not data.id.is_unique:
        raise ValueError('Expected unique, nonempty IDs.')
    features = data.drop(columns='id')

    # Check that the current numeric preparation is applicable.
    if features.empty or not all(pd.api.types.is_numeric_dtype(t) for t in features.dtypes):
        raise ValueError('Expected numeric features and at least one row.')
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError('Missing or infinite values need a preparation decision.')
    if (features.nunique() <= 1).any():
        raise ValueError('Constant features need a preparation decision.')

    # Put all features on comparable scales.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    if not np.isfinite(scaled).all():
        raise ValueError('Scaling produced invalid values.')
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError('CSV changed during preparation. Run this step again.')

    # Save the matrix, row order and scaling parameters together.
    output = root / 'outputs/prepared.npz'
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, X=scaled, ids=data.id.to_numpy(),
        columns=np.asarray(features.columns, dtype=str),
        mean=scaler.mean_, scale=scaler.scale_, source_sha256=source_hash,
    )

    # Save one compact preparation report.
    report = root / 'reports/preprocessing.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        '# Data preparation\n\n'
        f'- Input rows: {len(data)}; output rows: {len(scaled)}\n'
        f'- Output features: {len(features.columns)}\n'
        '- Excluded feature: id; identifiers are saved separately.\n'
        '- Removed rows: 0. Missing values and constant features trigger an error.\n'
        f'- Repeated feature rows retained: {int(features.duplicated().sum())}\n'
        '- Extreme values are retained because their origin is unknown.\n'
        '- Transformation: z = (x - column_mean) / column_standard_deviation.\n'
        '- StandardScaler is fitted on the full dataset for clustering this dataset.\n'
        '- Integer features are treated as numeric. This is a modeling assumption.\n'
        f'- Maximum absolute mean after scaling: {np.abs(scaled.mean(axis=0)).max():.3g}\n'
        f'- Maximum deviation of standard deviation from 1: {np.abs(scaled.std(axis=0) - 1).max():.3g}\n'
        '- Prepared matrix and scaler parameters: ../outputs/prepared.npz\n',
        encoding='utf-8',
    )
    print(f'Prepared {scaled.shape[0]} rows and {scaled.shape[1]} features. Report: {report}')


if __name__ == '__main__':
    main()
