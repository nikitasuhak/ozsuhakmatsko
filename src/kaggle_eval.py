"""Porovnanie existujúcich predikcií s už zaznamenanými výsledkami Kaggle."""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import PowerTransformer
from threadpoolctl import threadpool_limits

from src.modeling_baseline import ROOT, SCORE_ROWS, SEED, score_groups
from src.modeling_dbscan_bgmm import COLUMNS


# These are observed scores supplied by the user, not locally estimated scores.
OBSERVATIONS = [
    ('KMeans2', 'submission_KMeans.csv', 0.11819, 0.11347),
    ('GMM4', 'submission_GaussianMixture.csv', 0.30559, 0.30727),
    ('BGMM2', 'submission_BayesianGaussianMixture.csv', 0.14828, 0.14369),
    ('GMM14_23', 'submission_GMM_selected14_k23.csv', 0.28309, 0.28065),
    ('GMMsqrt14_21', 'submission_GMM_sqrt14_k21.csv', 0.35009, 0.34890),
    ('GMMlast7_25', 'submission_GMM_last7_k25.csv', 0.09234, 0.09283),
    ('Ward7_4', 'submission_Ward_counts7_k4.csv', 0.19463, 0.19459),
    ('Ward14_4', 'submission_Ward_sqrt14_k4.csv', 0.20430, 0.20182),
    ('Spectral7_4', 'submission_Spectral_counts7_k4.csv', 0.00530, 0.00537),
    ('Spectral14_4', 'submission_Spectral_sqrt14_k4.csv', 0.19100, 0.18979),
]


def analyze_previous(root, raw, features, score_indices):
    records = []
    predictions = {}
    for name, filename, private, public in OBSERVATIONS:
        path = root / 'results/runs/submissions' / filename
        if not path.is_file():
            continue
        saved = pd.read_csv(path)
        if saved.columns.tolist() != ['Id', 'Predicted'] or not saved.Id.is_unique:
            raise ValueError(f'Invalid previous submission: {filename}')
        if set(saved.Id) != set(raw.id) or saved.Predicted.isna().any():
            raise ValueError(f'Previous submission IDs do not match the source: {filename}')
        labels = raw.id.map(saved.set_index('Id').Predicted).to_numpy()
        predictions[name] = labels
        counts = pd.Series(labels).value_counts()
        records.append({
            'model': name, 'file': filename, 'private_ari': private, 'public_ari': public,
            'groups': len(counts), 'largest_fraction': counts.max() / len(raw),
            'silhouette_common': score_groups(features[score_indices], labels[score_indices]),
        })
    columns = ['model', 'file', 'private_ari', 'public_ari', 'groups', 'largest_fraction', 'silhouette_common']
    observations = pd.DataFrame(records, columns=columns)
    names = list(predictions)
    agreement = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for first, second in combinations(names, 2):
        agreement.loc[first, second] = agreement.loc[second, first] = adjusted_rand_score(
            predictions[first], predictions[second],
        )
    metrics = observations[['private_ari', 'public_ari', 'groups', 'largest_fraction', 'silhouette_common']]
    return observations, agreement, metrics.corr(method='spearman')


def main(root=ROOT):
    root = Path(root)
    raw = pd.read_csv(root / 'data/data.csv')
    report_dir = root / 'results/runs/reports'
    report_dir.mkdir(parents=True, exist_ok=True)
    score_indices = np.sort(np.random.default_rng(SEED).choice(
        len(raw), min(SCORE_ROWS, len(raw)), replace=False,
    ))
    with threadpool_limits(limits=2):
        features = PowerTransformer().fit_transform(raw[COLUMNS])
        observed, agreement, correlations = analyze_previous(root, raw, features, score_indices)
    observed.to_csv(report_dir / 'kaggle_evidence.csv', index=False)
    agreement.to_csv(report_dir / 'prediction_agreement.csv')
    correlations.to_csv(report_dir / 'metric_correlations.csv')
    raw.drop(columns='id').corr(method='pearson').to_csv(report_dir / 'feature_correlations_pearson.csv')
    raw.drop(columns='id').corr(method='spearman').to_csv(report_dir / 'feature_correlations_spearman.csv')
    fig, ax = plt.subplots(figsize=(8, 5))
    offsets = {
        'KMeans2': (-58, -8), 'BGMM2': (5, 5), 'GMM4': (5, 5),
        'GMM14_23': (5, 5), 'GMMsqrt14_21': (5, -10), 'GMMlast7_25': (5, 5),
        'Ward7_4': (-28, -17), 'Ward14_4': (-65, 7),
        'Spectral7_4': (5, 5), 'Spectral14_4': (5, 5),
    }
    if not observed.empty:
        ax.scatter(observed.silhouette_common, observed.public_ari)
        for row in observed.itertuples():
            ax.annotate(
                row.model, (row.silhouette_common, row.public_ari), fontsize=8,
                xytext=offsets.get(row.model, (5, 5)), textcoords='offset points',
            )
    ax.set(xlabel='Silhouette in the shared power-transformed space', ylabel='Observed public ARI')

    fig.tight_layout()
    fig.savefig(report_dir / 'kaggle_diagnostics.png', dpi=140)
    plt.close(fig)
    print(f'Porovnané historické odovzdania: {len(observed)}. Tabuľky: {report_dir}')
