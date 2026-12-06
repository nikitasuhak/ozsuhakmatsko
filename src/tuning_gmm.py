# Podbor počtu skupín a príznakov pre bežnú GMM.

from itertools import combinations
from pathlib import Path
from time import perf_counter
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.modeling_baseline import ROOT, SEED, SEARCH_ROWS, SCORE_ROWS
from src.modeling_baseline import fit_model, make_model, score_groups, table
from src.eda_prep import prepare


CLUSTER_COUNTS = range(2, 26)
RESTART_SEEDS = [42, 43, 44]
SHORTLIST_SIZE = 3
COUNT_COLUMNS = [f'f_{number:02d}' for number in range(7, 14)]
CONTINUOUS_COLUMNS = [f'f_{number:02d}' for number in range(22, 29)]


def main(root=ROOT):
    root = Path(root)
    prepare(root)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = pd.read_csv(source)
    with np.load(root / 'src/prepared.npz', allow_pickle=False) as saved:
        if source_hash != str(saved['source_sha256']):
            raise ValueError('Source changed after preprocessing. Run tuning again.')
        features = saved['X']
        ids = saved['ids']
        columns = saved['columns'].tolist()
        expected = (raw[columns].to_numpy() - saved['mean']) / saved['scale']
    if not np.array_equal(ids, raw.id.to_numpy()) or not np.allclose(features, expected):
        raise ValueError('Prepared data does not match the source CSV.')
    if len(raw) <= max(CLUSTER_COUNTS):
        raise ValueError('The number of rows must exceed the largest cluster count.')
    selected_columns = COUNT_COLUMNS + CONTINUOUS_COLUMNS
    if not set(selected_columns).issubset(columns):
        raise ValueError('Tuning requires challenge features f_07-f_13 and f_22-f_28.')
    if (raw[COUNT_COLUMNS] < 0).any().any():
        raise ValueError('The square-root variant requires nonnegative count features.')

    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted']:
        raise ValueError('Expected sample submission columns Id,Predicted.')
    if template.Id.isna().any() or not template.Id.is_unique or set(template.Id) != set(ids):
        raise ValueError('Submission IDs must match the dataset exactly.')

    # The subsets are hypotheses based on the observed feature distributions.
    selected_positions = [columns.index(column) for column in selected_columns]
    continuous_positions = [columns.index(column) for column in CONTINUOUS_COLUMNS]
    sqrt_features = raw[selected_columns].astype(float).copy()
    sqrt_features[COUNT_COLUMNS] = np.sqrt(sqrt_features[COUNT_COLUMNS])
    variants = {
        'selected14': features[:, selected_positions],
        'sqrt14': StandardScaler().fit_transform(sqrt_features),
        'last7': features[:, continuous_positions],
    }
    reference = variants['selected14']
    rng = np.random.default_rng(SEED)
    search_indices = np.sort(rng.choice(len(raw), min(SEARCH_ROWS, len(raw)), replace=False))
    score_indices = np.sort(rng.choice(len(raw), min(SCORE_ROWS, len(raw)), replace=False))
    search_results = []
    restarts = []
    stability = []
    chosen = {}

    with threadpool_limits(limits=2):
        for name, matrix in variants.items():
            search_data = matrix[search_indices]
            search_labels = {}
            for clusters in CLUSTER_COUNTS:
                model = make_model('GaussianMixture', clusters).set_params(max_iter=400)
                started = perf_counter()
                labels, converged = fit_model(model, search_data)
                elapsed = perf_counter() - started
                search_labels[clusters] = labels
                search_results.append({
                    'variant': name, 'k': clusters, 'converged': converged,
                    'groups': len(np.unique(labels)), 'bic': model.bic(search_data),
                    'iterations': model.n_iter_, 'fit_seconds': elapsed,
                })
                print(f'Search: {name}, k={clusters}, converged={converged}, '
                      f'seconds={elapsed:.1f}', flush=True)

            # Recheck the best three k values with independent initializations.
            search = pd.DataFrame(search_results)
            candidates = search[
                (search.variant == name) & search.converged & search.groups.eq(search.k)
                & np.isfinite(search.bic)
            ].sort_values(['bic', 'k']).head(SHORTLIST_SIZE)
            if candidates.empty:
                raise RuntimeError(f'No converged search configuration for {name}.')
            for candidate in candidates.itertuples():
                clusters = int(candidate.k)
                predictions = [search_labels[clusters]]
                scores = [candidate.bic]
                restarts.append({
                    'variant': name, 'k': clusters, 'seed': RESTART_SEEDS[0],
                    'converged': True, 'groups': clusters, 'bic': candidate.bic,
                })
                valid = True
                for seed in RESTART_SEEDS[1:]:
                    model = make_model('GaussianMixture', clusters, seed).set_params(max_iter=400)
                    labels, converged = fit_model(model, search_data)
                    groups = len(np.unique(labels))
                    bic = model.bic(search_data)
                    restarts.append({
                        'variant': name, 'k': clusters, 'seed': seed,
                        'converged': converged, 'groups': groups, 'bic': bic,
                    })
                    valid = valid and converged and groups == clusters and np.isfinite(bic)
                    predictions.append(labels)
                    scores.append(bic)
                agreement = [
                    adjusted_rand_score(first, second)
                    for first, second in combinations(predictions, 2)
                ]
                stability.append({
                    'variant': name, 'k': clusters, 'valid': valid,
                    'mean_bic': float(np.mean(scores)),
                    'mean_ari': float(np.mean(agreement)), 'min_ari': float(np.min(agreement)),
                })
                print(f'Restarts: {name}, k={clusters}, valid={valid}, '
                      f'mean ARI={np.mean(agreement):.4f}', flush=True)
            repeated = pd.DataFrame(stability)
            eligible = repeated[(repeated.variant == name) & repeated.valid]
            if eligible.empty:
                raise RuntimeError(f'No configuration for {name} converged across all seeds.')
            best = eligible.sort_values(['mean_bic', 'k']).iloc[0]
            chosen[name] = int(best.k)
            print(f'Selected: {name}, k={chosen[name]}', flush=True)

        # Refit the previous four-group model as the control on the same rows.
        final_matrices = {'baseline29': features, **variants}
        final_counts = {'baseline29': 4, **chosen}
        assignments = pd.DataFrame({'id': ids})
        final_results = []
        profiles = []
        for name, matrix in final_matrices.items():
            clusters = final_counts[name]
            model = make_model('GaussianMixture', clusters, final=True)
            if name != 'baseline29':
                model.set_params(n_init=3, max_iter=400)
            started = perf_counter()
            labels, converged = fit_model(model, matrix)
            elapsed = perf_counter() - started
            if not converged or len(np.unique(labels)) != clusters:
                raise RuntimeError(f'Final fit for {name} needs revised settings.')
            assignments[name] = labels
            final_results.append({
                'variant': name, 'features': matrix.shape[1], 'k': clusters,
                'silhouette_14': score_groups(reference[score_indices], labels[score_indices]),
                'silhouette_29': score_groups(features[score_indices], labels[score_indices]),
                'smallest_group': int(np.bincount(labels).min()),
                'largest_group': int(np.bincount(labels).max()), 'fit_seconds': elapsed,
                'submission': '' if name == 'baseline29' else f'submission_GMM_{name}_k{clusters}.csv',
            })
            means = pd.DataFrame(features, columns=columns).groupby(labels).mean()
            for cluster, values in means.iterrows():
                strongest = values.abs().nlargest(5).index
                profiles.append({
                    'variant': name, 'cluster': cluster, 'rows': int(np.sum(labels == cluster)),
                    'strongest_standardized_means': ', '.join(
                        f'{column}={values[column]:+.2f}' for column in strongest
                    ),
                })
            print(f'Final: {name}, k={clusters}, rows={len(raw)}, seconds={elapsed:.1f}', flush=True)

    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError('CSV changed during tuning. Run tuning again.')
    search = pd.DataFrame(search_results)
    stability_frame = pd.DataFrame(stability)
    final = pd.DataFrame(final_results)
    agreement = pd.DataFrame([
        {'variant_1': first, 'variant_2': second,
         'ari': adjusted_rand_score(assignments[first], assignments[second])}
        for first, second in combinations(final_counts, 2)
    ])

    report_dir = root / 'results/runs/reports'
    output_dir = root / 'results/runs/submissions'
    report_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(variants), figsize=(17, 5))
    for ax, name in zip(axes, variants):
        result = search[search.variant == name]
        valid = result.converged & result.groups.eq(result.k)
        ax.plot(result.k, result.bic.where(valid), 'o-', label='Initial seed 42')
        repeated = stability_frame[(stability_frame.variant == name) & stability_frame.valid]
        ax.scatter(repeated.k, repeated.mean_bic, marker='x', s=70, label='Mean over 3 seeds')
        ax.axvline(chosen[name], linestyle='--', color='grey', label='Selected k')
        ax.set(title=f'{name}: selected k={chosen[name]}', xlabel='Components', ylabel='BIC')
        ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / 'gmm_tuning.png', dpi=140)
    plt.close(fig)

    # Write candidate files only after every final model has passed its checks.
    assignments.to_csv(report_dir / 'gmm_tuned_assignments.csv', index=False)
    for result in final[final.variant != 'baseline29'].itertuples():
        submission = template.copy()
        submission['Predicted'] = submission.Id.map(assignments.set_index('id')[result.variant])
        if submission.Predicted.isna().any():
            raise RuntimeError(f'Unassigned submission IDs for {result.variant}.')
        submission.to_csv(output_dir / result.submission, index=False)
    search.to_csv(report_dir / 'gmm_tuning_search.csv', index=False)
    pd.DataFrame(restarts).to_csv(report_dir / 'gmm_tuning_restarts.csv', index=False)
    final.to_csv(report_dir / 'gmm_tuning_comparison.csv', index=False)

    report = (
        '# Gaussian mixture feature and component search\n\n'
        f'- Source SHA-256: {source_hash}\n'
        f'- Search rows: {len(search_indices)}; final rows: {len(raw)}.\n'
        f'- Component range: {list(CLUSTER_COUNTS)}; seeds: {RESTART_SEEDS}.\n'
        '- selected14 uses f_07-f_13 and f_22-f_28 with StandardScaler.\n'
        '- sqrt14 applies square roots to f_07-f_13, then StandardScaler to the selected 14 features.\n'
        '- last7 uses only f_22-f_28 with StandardScaler.\n'
        '- Subsets test the hypothesis that f_00-f_06 and f_14-f_21 contain noise.\n'
        '- All scaling uses the full dataset for descriptive clustering.\n'
        '- Search uses full covariance, one initialization and max_iter=400.\n'
        '- The best three k values per representation are repeated with seeds 42, 43 and 44.\n'
        '- Within each representation, select the lowest mean BIC among candidates valid for all seeds.\n'
        '- BIC is comparable only within a fixed feature set, transformation and row sample.\n'
        '- Final candidates use three initializations; baseline29 repeats the original four-group GMM with two.\n'
        f'- Both silhouette columns use the same {len(score_indices)} rows. The reference spaces contain 14 and 29 standardized features.\n'
        '- Stability ARI compares seeds on the search sample. Agreement ARI compares models on all rows.\n'
        '- Internal metrics do not measure agreement with hidden Kaggle labels.\n'
        '- Baseline Kaggle scores supplied by the user: 0.30559 and 0.30727.\n'
        '- New Kaggle scores are pending manual submission.\n\n'
        '## Candidate comparison\n' + table(final)
        + '\n## Shortlist stability and selection\n' + table(stability_frame)
        + '\n## Agreement with the baseline and between candidates\n' + table(agreement)
        + '\n## Search\n' + table(search)
        + '\n## Group profiles\n' + table(pd.DataFrame(profiles))
        + '\n## BIC curves\n\n![GMM component search](gmm_tuning.png)\n\n'
        + 'A selected value at the upper search boundary requires a wider search before interpreting it as an optimum.\n'
    )
    (report_dir / 'gmm_tuning.md').write_text(report, encoding='utf-8')
    print('Final comparison:\n' + final.to_string(index=False), flush=True)
    print(f'Report: {report_dir / "gmm_tuning.md"}', flush=True)
