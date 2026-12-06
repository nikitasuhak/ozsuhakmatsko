"""Kontrola dát, stručná EDA a príprava matice pre prvé experimenty."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def prepare(root=ROOT):
    # Read the data and separate row identifiers.
    root = Path(root)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = pd.read_csv(source)
    if data.empty or 'id' not in data or data.id.isna().any() or not data.id.is_unique:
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
    output = root / 'src/prepared.npz'
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, X=scaled, ids=data.id.to_numpy(),
        columns=np.asarray(features.columns, dtype=str),
        mean=scaler.mean_, scale=scaler.scale_, source_sha256=source_hash,
    )
    return data


def main(root=ROOT):
    root = Path(root)
    data = prepare(root)
    features = data.drop(columns='id')
    # Describe each feature and check data quality.
    profile = pd.DataFrame({
        'type': features.dtypes.astype(str),
        'missing': features.isna().sum(),
        'unique': features.nunique(),
    })
    numeric = features.select_dtypes(include='number')
    profile = profile.join(numeric.describe().T[['min', 'mean', 'std', '50%', 'max']])
    profile = profile.rename(columns={'50%': 'median'})
    correlations = numeric.corr().abs()
    pairs = [
        (first, second, correlations.loc[first, second])
        for position, first in enumerate(correlations.columns)
        for second in correlations.columns[position + 1:]
    ]
    strongest = pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'absolute_r'])
    strongest = strongest.sort_values('absolute_r', ascending=False).head(5)
    report_dir = root / 'results/runs/reports'
    report_dir.mkdir(parents=True, exist_ok=True)
    profile.to_csv(report_dir / 'eda_feature_statistics.csv', index_label='feature')
    strongest.to_csv(report_dir / 'eda_top_correlations.csv', index=False)
    print(f'Pripravené dáta: {len(data):,} riadkov, {len(features.columns)} príznakov.')
