"""Compare graph-constrained Ward and spectral clustering on reduced features."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import hashlib
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn import config_context
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.modeling import ROOT, SEED, SCORE_ROWS, score_groups, table
from src.preprocessing import main as prepare


CLUSTER_COUNTS = range(2, 11)
EXPORT_CLUSTERS = 4
NEIGHBORS = 30
COUNT_COLUMNS = [f'f_{number:02d}' for number in range(7, 14)]
CONTINUOUS_COLUMNS = [f'f_{number:02d}' for number in range(22, 29)]


def main(root=ROOT):
    root = Path(root)
    prepare(root)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = pd.read_csv(source)
    with np.load(root / 'outputs/prepared.npz', allow_pickle=False) as saved:
        if str(saved['source_sha256']) != source_hash or not np.array_equal(saved['ids'], raw.id):
            raise ValueError('Source changed after preprocessing.')
    if len(raw) <= max(max(CLUSTER_COUNTS), NEIGHBORS):
        raise ValueError('More rows are required for the cluster and neighbor counts.')
    if EXPORT_CLUSTERS not in CLUSTER_COUNTS:
        raise ValueError('The exported cluster count must be included in the experiment.')
    columns = COUNT_COLUMNS + CONTINUOUS_COLUMNS
    if not set(columns).issubset(raw.columns) or (raw[COUNT_COLUMNS] < 0).any().any():
        raise ValueError('Expected nonnegative f_07-f_13 and numeric f_22-f_28.')
    transformed = raw[columns].astype(float).copy()
    transformed[COUNT_COLUMNS] = np.sqrt(transformed[COUNT_COLUMNS])
    reference = StandardScaler().fit_transform(transformed)
    variants = {'sqrt14': reference, 'counts7': reference[:, :len(COUNT_COLUMNS)]}
    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted']:
        raise ValueError('Expected sample submission columns Id,Predicted.')
    if template.Id.isna().any() or not template.Id.is_unique or set(template.Id) != set(raw.id):
        raise ValueError('Template IDs must match source IDs exactly.')
    score_indices = np.sort(np.random.default_rng(SEED).choice(
        len(raw), min(SCORE_ROWS, len(raw)), replace=False,
    ))
    output_dir = root / 'outputs'
    report_dir = root / 'reports'
    report_dir.mkdir(parents=True, exist_ok=True)
    assignments = pd.DataFrame({'id': raw.id})
    results = []
    graph_results = []
    stability = []
    messages = []
    submissions = []

    with threadpool_limits(limits=2), config_context(working_memory=256):
        with TemporaryDirectory(prefix='.alternatives-', dir=output_dir) as cache:
            for variant, matrix in variants.items():
                print(f'Graph: {variant}, rows={len(raw)}, features={matrix.shape[1]}', flush=True)
                started = perf_counter()
                neighbors = NearestNeighbors(n_neighbors=NEIGHBORS, algorithm='brute', n_jobs=2)
                neighbors.fit(matrix)
                graph = neighbors.kneighbors_graph(matrix, mode='connectivity')
                graph = (0.5 * (graph + graph.T)).tocsr()
                components = connected_components(graph, directed=False, return_labels=False)
                graph_results.append({
                    'variant': variant, 'features': matrix.shape[1], 'neighbors': NEIGHBORS,
                    'connected_components': components, 'graph_seconds': perf_counter() - started,
                })
                print(f'Graph ready: {variant}, connected components={components}', flush=True)

                # Cache one full Ward tree and reuse it for each requested cut.
                for clusters in CLUSTER_COUNTS:
                    started = perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        ward = AgglomerativeClustering(
                            n_clusters=clusters, linkage='ward', connectivity=graph,
                            compute_full_tree=True, memory=cache,
                        )
                        labels = ward.fit_predict(matrix)
                    messages.extend(f'Ward {variant} k={clusters}: {item.message}' for item in caught)
                    name = f'Ward_{variant}_k{clusters}'
                    assignments[name] = labels
                    results.append({
                        'method': 'Ward', 'variant': variant, 'features': matrix.shape[1], 'k': clusters,
                        'groups': len(np.unique(labels)),
                        'silhouette_14': score_groups(reference[score_indices], labels[score_indices]),
                        'silhouette_own': score_groups(matrix[score_indices], labels[score_indices]),
                        'smallest_group': int(np.bincount(labels).min()),
                        'largest_group': int(np.bincount(labels).max()),
                        'fit_seconds': perf_counter() - started,
                    })
                    if clusters == EXPORT_CLUSTERS:
                        submissions.append({'assignment': name, 'file': f'submission_{name}.csv'})
                    print(f'Ward: {variant}, k={clusters}', flush=True)

                # Reuse the graph's leading eigenvectors for the spectral cuts.
                print(f'Spectral embedding: {variant}', flush=True)
                started = perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    embedding = spectral_embedding(
                        graph, n_components=max(CLUSTER_COUNTS), eigen_solver='lobpcg',
                        eigen_tol=1e-5, random_state=SEED, drop_first=False,
                    )
                messages.extend(f'Spectral {variant}: {item.message}' for item in caught)
                graph_results[-1]['embedding_seconds'] = perf_counter() - started
                if not np.isfinite(embedding).all():
                    raise RuntimeError(f'Invalid spectral embedding for {variant}.')
                for clusters in CLUSTER_COUNTS:
                    started = perf_counter()
                    coordinates = embedding[:, :clusters]
                    labels = KMeans(n_clusters=clusters, n_init=20, random_state=SEED).fit_predict(coordinates)
                    name = f'Spectral_{variant}_k{clusters}'
                    assignments[name] = labels
                    results.append({
                        'method': 'Spectral', 'variant': variant, 'features': matrix.shape[1], 'k': clusters,
                        'groups': len(np.unique(labels)),
                        'silhouette_14': score_groups(reference[score_indices], labels[score_indices]),
                        'silhouette_own': score_groups(matrix[score_indices], labels[score_indices]),
                        'smallest_group': int(np.bincount(labels).min()),
                        'largest_group': int(np.bincount(labels).max()),
                        'fit_seconds': perf_counter() - started,
                    })
                    if clusters == EXPORT_CLUSTERS:
                        submissions.append({'assignment': name, 'file': f'submission_{name}.csv'})
                        repeated = [labels]
                        for seed in [SEED + 1, SEED + 2]:
                            repeated.append(KMeans(
                                n_clusters=clusters, n_init=20, random_state=seed,
                            ).fit_predict(coordinates))
                        stability.append({
                            'variant': variant, 'k': clusters,
                            'ari_42_43': adjusted_rand_score(repeated[0], repeated[1]),
                            'ari_42_44': adjusted_rand_score(repeated[0], repeated[2]),
                            'ari_43_44': adjusted_rand_score(repeated[1], repeated[2]),
                        })
                    print(f'Spectral: {variant}, k={clusters}', flush=True)

    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError('Source changed during the experiment.')
    comparison = pd.DataFrame(results)
    if not comparison.groups.eq(comparison.k).all():
        raise RuntimeError('A candidate did not produce its requested number of groups.')
    assignments.to_csv(output_dir / 'alternative_assignments.csv', index=False)
    for submission_info in submissions:
        submission = template.copy()
        submission.Predicted = template.Id.map(assignments.set_index('id')[submission_info['assignment']])
        if submission.Predicted.isna().any():
            raise RuntimeError('Some submission IDs have no assigned group.')
        submission.to_csv(output_dir / submission_info['file'], index=False)
    comparison.to_csv(report_dir / 'alternatives_comparison.csv', index=False)
    chosen = comparison[comparison.k == EXPORT_CLUSTERS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, variant in zip(axes, variants):
        for method in ['Ward', 'Spectral']:
            values = comparison[(comparison.variant == variant) & (comparison.method == method)]
            ax.plot(values.k, values.silhouette_14, 'o-', label=method)
        ax.set(title=variant, xlabel='Groups', ylabel='Silhouette in the shared 14-feature space')
        ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / 'alternatives.png', dpi=140)
    plt.close(fig)
    report = (
        '# Ward and spectral clustering\n\n'
        f'- Source SHA-256: {source_hash}\n'
        f'- All {len(raw)} rows participate in both graph construction and clustering.\n'
        f'- Group counts: {list(CLUSTER_COUNTS)}. Exported controls: k={EXPORT_CLUSTERS}.\n'
        '- sqrt14 uses f_07-f_13 after square roots, plus f_22-f_28, all standardized.\n'
        '- counts7 uses only the seven transformed and standardized f_07-f_13 features.\n'
        f'- Both methods use the same symmetric {NEIGHBORS}-nearest-neighbor graph per feature set.\n'
        '- Ward is connectivity-constrained hierarchical clustering. One cached full tree supplies all cuts.\n'
        '- Spectral clustering uses the leading normalized-Laplacian eigenvectors and K-Means with 20 initializations.\n'
        '- The eigensolver is LOBPCG, tolerance 1e-5; the leading k eigenvectors include the trivial vector.\n'
        '- Spectral stability repeats only the K-Means assignment of the fixed embedding. Ward has no random initialization.\n'
        f'- Silhouette uses the same {len(score_indices)} rows throughout. silhouette_14 is a fixed common reference.\n'
        '- Runtime columns separate graph construction and spectral embedding from individual cuts and scoring.\n'
        '- CSV controls keep four groups for comparison with the original GMM.\n'
        '- User-reported best Kaggle scores: GMM sqrt14, 21 groups, private=0.35009, public=0.34890.\n'
        '- New Kaggle scores are pending manual submission by the user.\n\n'
        '## Exported controls\n' + table(chosen)
        + '\n## Files\n' + table(pd.DataFrame(submissions))
        + '\n## Full comparison\n' + table(comparison)
        + '\n## Graphs and embedding\n' + table(pd.DataFrame(graph_results))
        + '\n## Spectral assignment stability\n' + table(pd.DataFrame(stability))
        + '\n## Warnings\n\n' + ('\n'.join(messages) if messages else 'No warnings were raised.')
        + '\n\n## Curves\n\n![Alternative methods](alternatives.png)\n'
    )
    (report_dir / 'alternatives.md').write_text(report, encoding='utf-8')
    print('Exported controls:\n' + chosen.to_string(index=False), flush=True)
    print(f'Report: {report_dir / "alternatives.md"}', flush=True)


if __name__ == '__main__':
    main()
