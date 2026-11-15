from pathlib import Path
import hashlib
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
CLUSTER_COUNTS = range(2, 11)
SEARCH_ROWS = 20000
SCORE_ROWS = 2000


def make_model(name, clusters, seed=SEED, final=False):
    if name == 'KMeans':
        return KMeans(n_clusters=clusters, n_init=10 if final else 5, random_state=seed)
    return GaussianMixture(
        n_components=clusters, covariance_type='full',
        n_init=2 if final else 1, max_iter=200, random_state=seed,
    )


def fit_model(model, features):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(features)
    messages = [str(item.message) for item in caught]
    converged = bool(getattr(model, 'converged_', True)) and not messages
    return model.predict(features), converged


def score_groups(features, labels):
    if not 1 < len(np.unique(labels)) < len(labels):
        return np.nan
    return float(silhouette_score(features, labels))


def table(frame):
    return '\n```text\n' + frame.round(4).to_string(index=False) + '\n```\n'


def main(root=ROOT):
    root = Path(root)
    report_dir = root / 'reports'
    output_dir = root / 'outputs'
    prepared = output_dir / 'prepared.npz'
    if not prepared.is_file():
        raise FileNotFoundError('Run python src/preprocessing.py first.')

    # Load the prepared matrix and verify its source.
    raw_path = root / 'data/data.csv'
    source_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    with np.load(prepared, allow_pickle=False) as saved:
        features, ids, columns = saved['X'], saved['ids'], saved['columns']
        if source_hash != str(saved['source_sha256']):
            raise ValueError('CSV changed. Run preprocessing again.')
        raw = pd.read_csv(raw_path)
        expected = (raw[columns].to_numpy() - saved['mean']) / saved['scale']
    if not np.array_equal(ids, raw.id.to_numpy()) or not np.allclose(features, expected):
        raise ValueError('Prepared data does not match CSV. Run preprocessing again.')
    if len(features) <= max(CLUSTER_COUNTS):
        raise ValueError('The number of rows must exceed the largest cluster count.')

    # Check the submission template before training.
    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted']:
        raise ValueError('Expected sample_submission.csv columns Id,Predicted.')
    if not template.Id.is_unique or template.Id.isna().any() or set(template.Id) != set(ids):
        raise ValueError('Submission IDs must match all dataset IDs exactly.')

    # Use the same search and scoring rows for both methods.
    rng = np.random.default_rng(SEED)
    search_indices = np.sort(rng.choice(len(features), min(SEARCH_ROWS, len(features)), replace=False))
    search_data = features[search_indices]
    score_indices = np.sort(rng.choice(len(search_data), min(SCORE_ROWS, len(search_data)), replace=False))
    search_results = []
    selected = {}
    with threadpool_limits(limits=2):
        for name in ['KMeans', 'GaussianMixture']:
            for clusters in CLUSTER_COUNTS:
                model = make_model(name, clusters)
                labels, converged = fit_model(model, search_data)
                search_results.append({
                    'model': name, 'k': clusters, 'converged': converged,
                    'groups': len(np.unique(labels)),
                    'silhouette': score_groups(search_data[score_indices], labels[score_indices]),
                    'bic': model.bic(search_data) if name == 'GaussianMixture' else np.nan,
                })
                print(f'Search: {name}, k={clusters}, converged={converged}', flush=True)

        # Choose each method's configuration by its stated criterion.
        search = pd.DataFrame(search_results)
        for name in ['KMeans', 'GaussianMixture']:
            criterion = 'silhouette' if name == 'KMeans' else 'bic'
            candidates = search[
                (search.model == name) & search.converged & (search.groups == search.k)
            ].dropna(subset=[criterion])
            if candidates.empty:
                raise RuntimeError(f'No valid candidates for {name}. Review the settings.')
            best = candidates.sort_values(criterion, ascending=name != 'KMeans').iloc[0]
            selected[name] = int(best.k)

        # Compare repeated initializations on the same search data.
        stability = []
        for name, clusters in selected.items():
            predictions = []
            for seed in [42, 43, 44]:
                labels, converged = fit_model(make_model(name, clusters, seed), search_data)
                if not converged:
                    raise RuntimeError(f'{name} did not converge in the stability check.')
                predictions.append(labels)
            for first, second in [(0, 1), (0, 2), (1, 2)]:
                stability.append({
                    'model': name, 'seed_1': 42 + first, 'seed_2': 42 + second,
                    'ari': adjusted_rand_score(predictions[first], predictions[second]),
                })

        # Train both selected configurations on all rows.
        final_indices = np.sort(rng.choice(len(features), min(SCORE_ROWS, len(features)), replace=False))
        assignments = pd.DataFrame({'id': ids})
        final_results = []
        profiles = []
        for name, clusters in selected.items():
            model = make_model(name, clusters, final=True)
            labels, converged = fit_model(model, features)
            if not converged or len(np.unique(labels)) != clusters:
                raise RuntimeError(f'Final {name} fit needs revised settings.')
            assignments[name] = labels
            final_results.append({
                'model': name, 'k': clusters,
                'silhouette': score_groups(features[final_indices], labels[final_indices]),
            })
            means = pd.DataFrame(features, columns=columns).groupby(labels).mean()
            means.index.name = 'cluster'
            means.insert(0, 'rows', pd.Series(labels).value_counts().reindex(means.index))
            means.insert(0, 'model', name)
            profiles.append(means.reset_index())
            print(f'Final: {name}, k={clusters}, rows={len(features)}', flush=True)

    # Create a common two-dimensional view for inspection.
    pca = PCA(n_components=2, svd_solver='full').fit(features)
    plot_indices = np.sort(rng.choice(len(features), min(10000, len(features)), replace=False))
    points = pca.transform(features[plot_indices])
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for name in selected:
        results = search[search.model == name]
        axes[0, 0].plot(results.k, results.silhouette, 'o-', label=name)
    axes[0, 0].set(title='Search silhouette (higher is better)', xlabel='k')
    axes[0, 0].legend()
    gmm = search[search.model == 'GaussianMixture']
    axes[0, 1].plot(gmm.k, gmm.bic, 'o-')
    axes[0, 1].set(title='GMM BIC (lower is better)', xlabel='k')
    for ax, name in zip(axes[1], selected):
        ax.scatter(points[:, 0], points[:, 1], c=assignments[name].to_numpy()[plot_indices],
                   cmap='tab10', s=3, alpha=0.4, rasterized=True)
        ax.set(title=f'{name}, k={selected[name]}',
               xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
               ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    fig.tight_layout()
    report_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(report_dir / 'clustering.png', dpi=140)
    plt.close(fig)

    # Save assignments and one submission per method in template ID order.
    assignments.to_csv(output_dir / 'cluster_assignments.csv', index=False)
    for name in selected:
        submission = template.copy()
        submission['Predicted'] = submission.Id.map(assignments.set_index('id')[name])
        submission.to_csv(output_dir / f'submission_{name}.csv', index=False)

    # Collect metrics and profiles in one report.
    report = (
        '# Modeling and evaluation\n\n'
        f'- Search rows: {len(search_data)}; final rows: {len(features)}; seed: {SEED}\n'
        f'- Search k values: {list(CLUSTER_COUNTS)}\n'
        f'- Silhouette uses {len(score_indices)} common search rows and {len(final_indices)} common final rows.\n'
        '- K-Means selection: largest silhouette. GMM selection: smallest BIC.\n'
        '- Fit and evaluation describe this dataset; ground-truth labels are unavailable.\n'
        '- Feature scaling uses the full dataset.\n\n'
        '## Search\n' + table(search)
        + '\n## Selected models on all rows\n' + table(pd.DataFrame(final_results))
        + '\n## Stability across seeds\n' + table(pd.DataFrame(stability))
        + '\nARI here compares repeated runs on the same rows.\n'
        + '\n## Cluster sizes and standardized means\n' + table(pd.concat(profiles))
        + '\n## Visualization\n\n![Clustering](clustering.png)\n\n'
        + f'The two PCA axes retain {pca.explained_variance_ratio_.sum():.1%} of variance. '
        + 'Cluster IDs are arbitrary within each method. Inspect profiles alongside the plot.\n\n'
        + '## Further work\n\n'
        + '- Interpret feature profiles and write the final conclusions.\n'
        + '- Compare alternative scaling and GMM covariance settings.\n'
        + '- Add a one-component GMM baseline for BIC if investigating whether multiple components are needed.\n'
        + '- Check stability when resampling rows.\n'
        + '- Choose a submission after reviewing results; submit manually if Kaggle accepts it.\n'
    )
    (report_dir / 'modeling.md').write_text(report, encoding='utf-8')
    print(f'Report: {report_dir / "modeling.md"}')


if __name__ == '__main__':
    main()
