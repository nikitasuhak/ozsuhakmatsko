"""Relate previous results to Kaggle scores and test density-based hypotheses."""

from itertools import combinations
from pathlib import Path
from time import perf_counter
import hashlib
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import vstack
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import BayesianGaussianMixture
from sklearn.neighbors import NearestNeighbors, sort_graph_by_row_values
from sklearn.preprocessing import PowerTransformer
from threadpoolctl import threadpool_limits

from src.modeling import ROOT, SEED, SCORE_ROWS, score_groups, table
from src.preprocessing import main as prepare


COLUMNS = [f'f_{i:02d}' for i in list(range(7, 14)) + list(range(22, 29))]
MIN_SAMPLES = [10, 30, 60]
EPS_QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
MAX_GRAPH_EDGES = 16_000_000
ENSEMBLE_SEEDS = [42, 43, 44]
ENSEMBLE_ROWS = 40000
COMPONENTS = 7
CONFIDENCE = 0.90
REFERENCE_SOLUTION = 'https://github.com/Eason0227/Kaggle-competition-tabular-playground-series-jul-2022'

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
        path = root / 'outputs' / filename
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


def summarize_findings(observations, correlations, dbscan, pearson):
    paragraphs = []
    if len(observations) > 1:
        paragraphs.append(
            f'Across {len(observations)} observed submissions, public/private score rank correlation is '
            f'{correlations.loc["private_ari", "public_ari"]:.3f}. '
            f'The common-space silhouette association with public ARI is '
            f'{correlations.loc["silhouette_common", "public_ari"]:.3f}, and the largest-cluster share association is '
            f'{correlations.loc["largest_fraction", "public_ari"]:.3f}. '
            'These are descriptive associations in a small, confounded sample.'
        )
    if not dbscan.empty:
        paragraphs.append(
            f'Of {len(dbscan)} tested DBSCAN configurations, '
            f'{int((dbscan.groups >= 2).sum())} produced multiple non-noise groups. '
            f'No tested configuration produced a second group larger than '
            f'{int(dbscan.second_largest_group.max())} observations. '
            'The extra groups are tiny compared with the principal cluster.'
        )
    noise_columns = [
        f'f_{i:02d}' for i in list(range(7)) + list(range(14, 22))
        if f'f_{i:02d}' in pearson.columns
    ]
    if noise_columns:
        block = pearson.loc[noise_columns].copy()
        for column in noise_columns:
            block.loc[column, column] = np.nan
        paragraphs.append(
            f'The hypothesized noise block has maximum absolute off-diagonal Pearson correlation '
            f'{np.nanmax(np.abs(block.to_numpy())):.4f} with any feature. '
            'Weak linear correlation alone does not prove absence of information.'
        )
    strongest = pd.DataFrame([
        {'feature_1': first, 'feature_2': second, 'pearson_r': pearson.loc[first, second]}
        for first, second in combinations(pearson.columns, 2)
    ])
    strongest = strongest.loc[strongest.pearson_r.abs().nlargest(5).index]
    return '\n\n'.join(paragraphs) + '\n\nStrongest feature associations:\n' + table(strongest)


def build_radius_graph(neighbors, matrix, radius):
    chunks = []
    edges = 0
    for start in range(0, len(matrix), 512):
        chunk = neighbors.radius_neighbors_graph(
            matrix[start:start + 512], radius=radius, mode='distance', sort_results=True,
        )
        edges += chunk.nnz
        if edges > MAX_GRAPH_EDGES:
            return None, edges
        chunks.append(chunk)
    graph = vstack(chunks, format='csr')
    # Explicit zero distances retain self-neighbors and coincident observations.
    return sort_graph_by_row_values(graph, copy=False, warn_when_not_sorted=False), edges


def run_dbscan(variants, reference, score_indices, assignments):
    records = []
    graph_records = []
    for variant, matrix in variants.items():
        print(f'DBSCAN distance probe: {variant}', flush=True)
        neighbors = NearestNeighbors(algorithm='brute', n_jobs=2).fit(matrix)
        probe_indices = np.random.default_rng(SEED).choice(
            len(matrix), min(2000, len(matrix)), replace=False,
        )
        distances, _ = neighbors.kneighbors(matrix[probe_indices], n_neighbors=30)
        radii = np.unique(np.quantile(distances[:, -1], EPS_QUANTILES))
        radii = radii[radii > 0]
        possible = []
        for radius in radii:
            sample_neighbors = neighbors.radius_neighbors(
                matrix[probe_indices[:256]], radius=radius, return_distance=False,
            )
            estimated_edges = float(np.mean([len(item) for item in sample_neighbors]) * len(matrix))
            graph_records.append({
                'variant': variant, 'eps': radius, 'estimated_edges': estimated_edges,
                'within_memory_budget': estimated_edges <= MAX_GRAPH_EDGES * 0.75,
            })
            if estimated_edges <= MAX_GRAPH_EDGES * 0.75:
                possible.append(radius)
        graph = None
        while possible:
            print(f'Building DBSCAN radius graph: {variant}, eps={possible[-1]:.4f}', flush=True)
            started = perf_counter()
            graph, edges = build_radius_graph(neighbors, matrix, possible[-1])
            if graph is not None:
                print(f'DBSCAN graph: {variant}, eps={possible[-1]:.4f}, '
                      f'edges={edges}, seconds={perf_counter() - started:.1f}', flush=True)
                break
            graph_records.append({
                'variant': variant, 'eps': possible[-1], 'actual_edges_exceeded': edges,
                'within_memory_budget': False,
            })
            possible.pop()
        if graph is None:
            print(f'DBSCAN: {variant} has no graph within the configured memory budget.', flush=True)
            continue
        for number, radius in enumerate(possible):
            for minimum in MIN_SAMPLES:
                started = perf_counter()
                labels = DBSCAN(eps=float(radius), min_samples=minimum, metric='precomputed').fit_predict(graph)
                assigned = labels >= 0
                counts = pd.Series(labels[assigned]).value_counts()
                selected = score_indices[labels[score_indices] >= 0]
                name = f'DBSCAN_{variant}_e{number}_m{minimum}'
                assignments[name] = labels
                records.append({
                    'assignment': name, 'variant': variant, 'eps': radius, 'min_samples': minimum,
                    'groups': len(counts), 'noise_fraction': float(np.mean(~assigned)),
                    'largest_fraction': 0.0 if counts.empty else counts.max() / len(matrix),
                    'second_largest_group': 0 if len(counts) < 2 else int(counts.iloc[1]),
                    'silhouette_assigned': score_groups(reference[selected], labels[selected]),
                    'fit_seconds': perf_counter() - started,
                })
                print(f'DBSCAN: {variant}, eps={radius:.4f}, min_samples={minimum}, '
                      f'groups={len(counts)}, noise={np.mean(~assigned):.1%}', flush=True)
        del graph
    result_columns = [
        'assignment', 'variant', 'eps', 'min_samples', 'groups', 'noise_fraction',
        'largest_fraction', 'second_largest_group', 'silhouette_assigned', 'fit_seconds',
    ]
    return pd.DataFrame(records, columns=result_columns), pd.DataFrame(graph_records)


def align_probabilities(reference, probabilities):
    reference_columns, new_columns = linear_sum_assignment(-(reference.T @ probabilities))
    aligned = np.empty_like(probabilities)
    aligned[:, reference_columns] = probabilities[:, new_columns]
    return aligned


def run_mixture(features, assignments):
    reference = None
    probability_sum = np.zeros((len(features), COMPONENTS))
    model_results = []
    labels_by_seed = []
    for seed in ENSEMBLE_SEEDS:
        rows = np.sort(np.random.default_rng(seed).choice(
            len(features), min(ENSEMBLE_ROWS, len(features)), replace=False,
        ))
        started = perf_counter()
        model = BayesianGaussianMixture(
            n_components=COMPONENTS, covariance_type='full',
            weight_concentration_prior_type='dirichlet_distribution',
            n_init=3, max_iter=1000, random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(features[rows])
        if not model.converged_:
            raise RuntimeError(f'Bayesian mixture did not converge for seed {seed}.')
        probabilities = model.predict_proba(features)
        if reference is None:
            reference = probabilities
        else:
            probabilities = align_probabilities(reference, probabilities)
        probability_sum += probabilities
        labels_by_seed.append(probabilities.argmax(axis=1))
        model_results.append({
            'seed': seed, 'fit_rows': len(rows), 'iterations': model.n_iter_,
            'mean_confidence': probabilities.max(axis=1).mean(),
            'fit_seconds': perf_counter() - started,
            'warnings': ' | '.join(str(item.message) for item in caught),
        })
        print(f'Power BGMM: seed={seed}, iterations={model.n_iter_}, '
              f'mean confidence={probabilities.max(axis=1).mean():.3f}', flush=True)
    probabilities = probability_sum / len(ENSEMBLE_SEEDS)
    labels = probabilities.argmax(axis=1)
    assignments['PowerBGMM7_ensemble'] = labels
    stability = pd.DataFrame([
        {'seed_1': ENSEMBLE_SEEDS[first], 'seed_2': ENSEMBLE_SEEDS[second],
         'ari': adjusted_rand_score(labels_by_seed[first], labels_by_seed[second])}
        for first, second in combinations(range(len(ENSEMBLE_SEEDS)), 2)
    ])
    confident = probabilities.max(axis=1) >= CONFIDENCE
    confident_counts = pd.Series(labels[confident]).value_counts()
    if set(confident_counts.index) != set(np.unique(labels)) or confident_counts.min() < 10:
        raise RuntimeError('Too few confident examples per component for the refinement experiment.')
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=5,
        random_state=SEED, early_stopping=True,
    )
    classifier.fit(features[confident], labels[confident])
    refined = labels.copy()
    if (~confident).any():
        refined[~confident] = classifier.predict(features[~confident])
    assignments['PowerBGMM7_refined'] = refined
    refinement = pd.DataFrame([{
        'confidence_threshold': CONFIDENCE, 'confident_rows': int(confident.sum()),
        'uncertain_rows': int((~confident).sum()), 'changed_rows': int(np.sum(labels != refined)),
        'classifier_iterations': classifier.n_iter_,
        'mean_ensemble_confidence': probabilities.max(axis=1).mean(),
    }])
    print(f'Refinement: confident rows={confident.sum()}, changed rows={np.sum(labels != refined)}', flush=True)
    return pd.DataFrame(model_results), stability, refinement


def plot_diagnostics(observed, dbscan, report_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    offsets = {
        'KMeans2': (-58, -8), 'BGMM2': (5, 5), 'GMM4': (5, 5),
        'GMM14_23': (5, 5), 'GMMsqrt14_21': (5, -10), 'GMMlast7_25': (5, 5),
        'Ward7_4': (-28, -17), 'Ward14_4': (-65, 7),
        'Spectral7_4': (5, 5), 'Spectral14_4': (5, 5),
    }
    if not observed.empty:
        axes[0].scatter(observed.silhouette_common, observed.public_ari)
        for row in observed.itertuples():
            axes[0].annotate(
                row.model, (row.silhouette_common, row.public_ari), fontsize=8,
                xytext=offsets.get(row.model, (5, 5)), textcoords='offset points',
            )
    axes[0].set(xlabel='Silhouette in the shared power-transformed space', ylabel='Observed public ARI')
    if not dbscan.empty:
        for variant in dbscan.variant.unique():
            rows = dbscan[(dbscan.variant == variant) & (dbscan.min_samples == 30)]
            axes[1].plot(rows.eps, rows.noise_fraction, 'o-', label=variant)
        axes[1].legend()
    axes[1].set(xlabel='DBSCAN eps (min_samples=30)', ylabel='Noise fraction')
    fig.tight_layout()
    fig.savefig(Path(report_dir) / 'density_diagnostics.png', dpi=140)
    plt.close(fig)


def main(root=ROOT):
    root = Path(root)
    prepare(root)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = pd.read_csv(source)
    with np.load(root / 'outputs/prepared.npz', allow_pickle=False) as saved:
        if str(saved['source_sha256']) != source_hash or not np.array_equal(saved['ids'], raw.id):
            raise ValueError('Source changed after preprocessing.')
    if not set(COLUMNS).issubset(raw.columns) or len(raw) < 61:
        raise ValueError('Expected the challenge features and at least 61 rows.')
    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted'] or template.Id.isna().any():
        raise ValueError('Invalid submission template.')
    if not template.Id.is_unique or set(template.Id) != set(raw.id):
        raise ValueError('Submission IDs must match source IDs exactly.')
    report_dir = root / 'reports'
    output_dir = root / 'outputs'
    report_dir.mkdir(parents=True, exist_ok=True)
    print('Power-transforming the selected 14 features.', flush=True)
    features = PowerTransformer(method='yeo-johnson', standardize=True).fit_transform(raw[COLUMNS])
    score_indices = np.sort(np.random.default_rng(SEED).choice(
        len(raw), min(SCORE_ROWS, len(raw)), replace=False,
    ))
    with threadpool_limits(limits=2):
        observed, agreement, correlations = analyze_previous(root, raw, features, score_indices)
        pearson = raw.drop(columns='id').corr(method='pearson')
        spearman = raw.drop(columns='id').corr(method='spearman')
        observed.to_csv(report_dir / 'kaggle_evidence.csv', index=False)
        agreement.to_csv(report_dir / 'prediction_agreement.csv')
        correlations.to_csv(report_dir / 'metric_correlations.csv')
        pearson.to_csv(report_dir / 'feature_correlations_pearson.csv')
        spearman.to_csv(report_dir / 'feature_correlations_spearman.csv')
        print('Observed result correlations:\n' + correlations.to_string(), flush=True)
        assignments = pd.DataFrame({'id': raw.id})
        models, stability, refinement = run_mixture(features, assignments)
        pca = PCA(n_components=7, whiten=True, svd_solver='full')
        variants = {'power14': features, 'whiten7': pca.fit_transform(features)}
        dbscan, graphs = run_dbscan(variants, features, score_indices, assignments)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError('Source changed during the experiment.')
    assignments.to_csv(output_dir / 'density_assignments.csv', index=False)
    submissions = []
    for name in ['PowerBGMM7_ensemble', 'PowerBGMM7_refined']:
        submission = template.copy()
        submission.Predicted = template.Id.map(assignments.set_index('id')[name])
        if submission.Predicted.isna().any():
            raise RuntimeError('Some IDs are unassigned.')
        filename = f'submission_{name}.csv'
        submission.to_csv(output_dir / filename, index=False)
        counts = submission.Predicted.value_counts()
        submissions.append({
            'file': filename, 'groups': len(counts), 'smallest_group': counts.min(),
            'largest_group': counts.max(),
            'silhouette_common': score_groups(features[score_indices], assignments[name].to_numpy()[score_indices]),
        })
    dbscan.to_csv(report_dir / 'dbscan_search.csv', index=False)
    graphs.to_csv(report_dir / 'dbscan_graphs.csv', index=False)
    plot_diagnostics(observed, dbscan, report_dir)
    report = (
        '# Result evidence, DBSCAN and a distribution-based alternative\n\n'
        f'- Source SHA-256: {source_hash}\n'
        f'- Rows: {len(raw)}. Feature set: {COLUMNS}.\n'
        '- Observed Kaggle scores were transcribed from user screenshots, private column first.\n'
        '- All historical silhouettes were recalculated on the same rows in the same PowerTransformer space.\n'
        '- Metrics use at most 2000 sampled rows. Label agreement uses all source rows.\n'
        '- Pairwise ARI compares partitions because numerical cluster identifiers are arbitrary.\n'
        '- Spearman associations between metrics and Kaggle scores are descriptive observations on ten confounded experiments.\n'
        '- DBSCAN uses full-data sparse radius graphs, with explicit zero distances for self-neighbors and duplicates.\n'
        f'- Memory budget: {MAX_GRAPH_EDGES} directed radius-graph entries, plus a probe-based margin.\n'
        '- Excluded large radii are reported in dbscan_graphs.csv. No rows are removed.\n'
        '- DBSCAN silhouette excludes noise, so it must be read together with coverage and group sizes.\n'
        '- DBSCAN labels, including -1 for noise, are stored in density_assignments.csv.\n'
        '- PowerBGMM7 uses Yeo-Johnson transforms, seven full-covariance components and a finite Dirichlet prior.\n'
        '- Three 40000-row resamples use seeds 42, 43, 44 and three initializations per fit.\n'
        '- Hungarian matching aligns posterior columns before averaging. Every model predicts all rows.\n'
        '- The seven-component hypothesis and confidence-based refinement are inspired by '
        f'[this published solution]({REFERENCE_SOLUTION}). Its score is not a score of this implementation.\n'
        '- Refinement trains sklearn HistGradientBoosting on posterior confidence >=0.90 and reassigns only uncertain rows.\n'
        '- Classifier targets are mixture-generated pseudo-labels. No ground-truth classification metrics are available.\n'
        '- Posterior confidence and repeatability do not measure accuracy. New Kaggle scores await manual submission.\n\n'
        '## Findings\n\n' + summarize_findings(observed, correlations, dbscan, pearson)
        + '\n## Observed Kaggle results\n' + table(observed)
        + '\n## Spearman correlations with the observed scores\n' + table(correlations.reset_index())
        + '\n## Agreement between previous predictions\n' + table(agreement.reset_index())
        + '\n## New submission candidates\n' + table(pd.DataFrame(submissions))
        + '\n## Mixture fits\n' + table(models)
        + '\n## Mixture stability across seeds and resamples\n' + table(stability)
        + '\n## Pseudo-label refinement\n' + table(refinement)
        + '\n## DBSCAN search\n' + table(dbscan)
        + '\n## Radius graph budget\n' + table(graphs)
        + '\n## Diagnostics\n\n![Diagnostics](density_diagnostics.png)\n'
    )
    (report_dir / 'density.md').write_text(report, encoding='utf-8')
    print('Submission candidates:\n' + pd.DataFrame(submissions).to_string(index=False), flush=True)
    print(f'Report: {report_dir / "density.md"}', flush=True)


if __name__ == '__main__':
    main()
