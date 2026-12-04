"""Complete the experiment with held-out evaluation, profiling and batch deployment."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, pairwise_distances, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from src.modeling import ROOT, SEED, make_model, table

COLUMNS = [f'f_{i:02d}' for i in range(29)]
COUNTS = COLUMNS[7:14]
CONTINUOUS = COLUMNS[22:]
SELECTED = COUNTS + CONTINUOUS
GRID = (1, 2, 4, 7, 10, 14, 18, 21, 24, 28)
SPLITS = ('train', 'validation', 'test')


@dataclass(frozen=True)
class Trial:
    family: str
    view: str
    k: int
    covariance: str = 'full'

    @property
    def key(self):
        suffix = '_' + self.covariance if self.family == 'GaussianMixture' else ''
        return f'{self.family}_{self.view}_k{self.k}{suffix}'

    def model(self, seed=SEED, final=False):
        if self.family == 'GaussianMixture':
            return GaussianMixture(n_components=self.k, covariance_type=self.covariance,
                                   n_init=3 if final else 1, max_iter=400, random_state=seed)
        model = make_model(self.family, self.k, seed=seed, final=final)
        if self.family == 'BayesianGaussianMixture':
            model.set_params(max_iter=350)
        return model


REFERENCE = Trial('GaussianMixture', 'sqrt14', 21)
CONTROLS = (Trial('KMeans', 'all29', 2), Trial('GaussianMixture', 'all29', 4),
            Trial('BayesianGaussianMixture', 'all29', 2), REFERENCE)


def load_features(frame):
    if list(frame.columns).count('id') != 1 or not frame.id.is_unique or frame.id.isna().any():
        raise ValueError('Input needs unique, nonempty id values.')
    if not set(COLUMNS) <= set(frame.columns) or len(frame) == 0:
        raise ValueError('Input needs rows and all 29 columns f_00 through f_28.')
    features = frame[COLUMNS]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError('All 29 feature columns must be numeric.')
    if not np.isfinite(features.to_numpy()).all() or (features[COUNTS] < 0).any().any():
        raise ValueError('Features must be finite and f_07 through f_13 must be nonnegative.')
    return features


def transformer(view):
    if view == 'all29':
        return ColumnTransformer([('scale', StandardScaler(), COLUMNS)])
    if view == 'selected14':
        return ColumnTransformer([('scale', StandardScaler(), SELECTED)])
    if view == 'sqrt14':
        return ColumnTransformer([
            ('counts', make_pipeline(FunctionTransformer(np.sqrt), StandardScaler()), COUNTS),
            ('continuous', StandardScaler(), CONTINUOUS),
        ])
    # One-hot encodes a nominal interpretation of the seven integer columns.
    return ColumnTransformer([
        ('continuous', StandardScaler(), [col for col in COLUMNS if col not in COUNTS]),
        ('nominal', OneHotEncoder(handle_unknown='ignore', sparse_output=False), COUNTS),
    ])


def fit(model, matrix):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(matrix)
    converged = (bool(getattr(model, 'converged_', True))
                 and not any(issubclass(w.category, ConvergenceWarning) for w in caught))
    return converged, perf_counter() - start, ' | '.join(str(w.message) for w in caught)


def pairwise(matrix):
    result = pairwise_distances(matrix)
    np.fill_diagonal(result, 0)
    return result


def silhouette(distances, labels):
    return float(silhouette_score(distances, labels, metric='precomputed')) if 1 < np.unique(labels).size < len(labels) else np.nan


def configurations():
    for view in ('selected14', 'sqrt14'):
        for k in GRID:
            yield Trial('GaussianMixture', view, k)
    # Covariance variants and dimension controls keep the search bounded.
    for view, covariance, counts in [
        ('all29', 'full', (1, 2, 4, 7, 14, 21)),
        ('sqrt14', 'diag', (1, 4, 7, 14, 21, 28)),
        ('sqrt14', 'tied', (1, 4, 7, 14, 21, 28)),
    ]:
        for k in counts:
            yield Trial('GaussianMixture', view, k, covariance)
    for view in ('all29', 'selected14', 'sqrt14', 'onehot'):
        for k in (2, 4, 7, 14):
            yield Trial('KMeans', view, k)
    for view in ('all29', 'sqrt14'):
        for k in (2, 4, 7):
            yield Trial('BayesianGaussianMixture', view, k)


def search(features, search_idx, val_idx):
    train, val = features.iloc[search_idx], features.iloc[val_idx]
    views = {name: transformer(name).fit(train) for name in ('all29', 'selected14', 'sqrt14', 'onehot')}
    training = {name: trans.transform(train) for name, trans in views.items()}
    validation = {name: trans.transform(val) for name, trans in views.items()}
    dx = pairwise(validation['all29'])
    results = []
    trials = {trial.key: trial for trial in configurations()}
    for number, (key, trial) in enumerate(trials.items(), start=1):
        model = trial.model()
        fit_x, eval_x = training[trial.view], validation[trial.view]
        ok, seconds, messages = fit(model, fit_x)
        labels = model.predict(eval_x)
        _, counts = np.unique(labels, return_counts=True)
        result = dict(trial=key, model=trial.family, view=trial.view, k=trial.k,
                      covariance=trial.covariance, converged=ok, fit_seconds=seconds,
                      validation_groups=len(counts), smallest_fraction=float(counts.min()/len(labels)),
                      common_validation_silhouette=silhouette(dx, labels),
                      train_bic=model.bic(fit_x) if trial.family == 'GaussianMixture' else np.nan,
                      warnings=messages)
        results.append(result)
        if number % 5 == 0 or number == len(trials):
            print(f'Tuning {number}/{len(trials)}: {key}, converged={ok}', flush=True)
    frame = pd.DataFrame(results)
    eligible = frame[frame.converged & frame.validation_groups.ge(2) & frame.smallest_fraction.ge(.005)
                     & frame.common_validation_silhouette.notna()].copy()
    # Rank BIC only among models fitted to an identical feature space and rows.
    mixtures = eligible[eligible.model.eq('GaussianMixture')]
    bic_shortlist = mixtures.sort_values(['train_bic', 'k']).groupby('view', sort=False).head(3)
    # K-Means and BGMM use validation geometry; GMM first passes the local BIC shortlist.
    shortlist = pd.concat([eligible[~eligible.model.eq('GaussianMixture')], bic_shortlist])
    champions = shortlist.sort_values(['common_validation_silhouette', 'k'], ascending=[False, True])
    champions = champions.groupby('model', sort=False).head(1)
    if len(champions) != 3:
        raise RuntimeError('Search did not produce an eligible configuration for all three model families.')
    frame['eligible'] = frame.trial.isin(eligible.trial)
    frame['shortlisted'] = frame.trial.isin(shortlist.trial)
    frame['selected'] = frame.trial.isin(champions.trial)
    return frame, [trials[key] for key in champions.trial]


def evaluation(features, splits, trials, score_indices):
    fit_rows = splits['train']
    common = transformer('all29').fit(features.iloc[fit_rows])
    reference = {name: common.transform(features.iloc[idx]) for name, idx in score_indices.items()}
    dists = {name: pairwise(matrix) for name, matrix in reference.items()}
    metrics, predictions, stability = [], {}, []
    for trial in trials:
        trans = transformer(trial.view).fit(features.iloc[fit_rows])
        train = trans.transform(features.iloc[fit_rows])
        model = trial.model()
        ok, seconds, messages = fit(model, train)
        if not ok:
            model.set_params(max_iter=1000, n_init=2)
            ok, retry_seconds, retry_messages = fit(model, train)
            seconds += retry_seconds
            messages = ' | '.join(filter(None, (messages, retry_messages)))
        if not ok:
            print(f'Evaluation: {trial.key} did not converge', flush=True)
            # Keep failures explicit without cancelling unrelated comparisons.
        for name, indices in score_indices.items():
            labels = model.predict(trans.transform(features.iloc[indices]))
            _, counts = np.unique(labels, return_counts=True)
            valid = 1 < len(counts) < len(labels)
            metrics.append(dict(trial=trial.key, model=trial.family, view=trial.view, k=trial.k,
                                split=name, rows=len(labels), groups=len(counts), fit_rows=len(fit_rows),
                                smallest_fraction=float(counts.min()/len(labels)), fit_seconds=seconds,
                                converged=ok, warnings=messages,
                                silhouette=silhouette(dists[name], labels),
                                ch=calinski_harabasz_score(reference[name], labels) if valid else np.nan,
                                db=davies_bouldin_score(reference[name], labels) if valid else np.nan))
        heldout = features.iloc[splits['test']]
        control = model.predict(trans.transform(heldout))
        predictions[trial.key] = control
        for seed in (43, 44):
            rng = np.random.default_rng(seed)
            sample = np.sort(rng.choice(fit_rows, int(.8*len(fit_rows)), replace=False))
            repeat = transformer(trial.view).fit(features.iloc[sample])
            alt = trial.model(seed=seed)
            alt.set_params(max_iter=450)
            stable_fit, _, _ = fit(alt, repeat.transform(features.iloc[sample]))
            labels = alt.predict(repeat.transform(heldout))
            stability.append(dict(trial=trial.key, seed=seed, fit_rows=len(sample), test_rows=len(heldout),
                                  reference_converged=ok, repeat_converged=stable_fit,
                                  ari=adjusted_rand_score(control, labels), groups=np.unique(labels).size))
        print(f'Evaluation complete: {trial.key}', flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(predictions), pd.DataFrame(stability)


def density_probe(features, search_idx):
    rows = []
    for view in ('all29', 'sqrt14'):
        data = transformer(view).fit_transform(features.iloc[search_idx])
        for size in (50, 100):
            labels = HDBSCAN(min_cluster_size=size, min_samples=20, n_jobs=2).fit_predict(data)
            kept = labels >= 0
            rows.append(dict(view=view, rows=len(labels), min_cluster_size=size, min_samples=20,
                             coverage=float(kept.mean()), noise=int((~kept).sum()),
                             clusters=int(np.unique(labels[kept]).size)))
    return pd.DataFrame(rows)


def describe(features, ids, train_idx, labels, output, model_key=REFERENCE.key):
    report = output / 'reports'
    reference = transformer('sqrt14').fit(features.iloc[train_idx])
    matrix = reference.transform(features)
    train = matrix[train_idx]
    forest = IsolationForest(n_estimators=160, max_samples=512, random_state=SEED, n_jobs=2).fit(train)
    anomaly = -forest.score_samples(matrix)
    threshold = float(np.quantile(anomaly[train_idx], .99))
    flags = anomaly >= threshold
    anomalies = pd.DataFrame(dict(id=ids, anomaly_score=anomaly, flagged=flags, cluster=labels))
    anomalies.to_csv(output / 'anomalies.csv', index=False)
    raw_profiles = features.groupby(labels).agg(['mean', 'median'])
    raw_profiles.columns = [f'{column}_{stat}' for column, stat in raw_profiles.columns]
    raw_profiles.index.name = 'cluster'
    raw_profiles.to_csv(report / 'cluster_profiles_raw.csv')
    full_z = transformer('all29').fit(features.iloc[train_idx]).transform(features)
    z = pd.DataFrame(full_z, columns=COLUMNS)
    z['cluster'] = labels
    means = z.groupby('cluster').mean()
    means.to_csv(report / 'cluster_profiles_standardized.csv')
    counts = anomalies.groupby('cluster').agg(rows=('id', 'size'), flagged=('flagged', 'sum'),
                                               mean_anomaly_score=('anomaly_score', 'mean'))
    counts['share'] = counts.rows / len(features)
    counts['flag_rate'] = counts.flagged / counts.rows
    counts['top_3_features'] = [', '.join(f'{name}={row[name]:+.2f}' for name in row.abs().nlargest(3).index)
                                for _, row in means.iterrows()]
    counts.to_csv(report / 'cluster_sizes_anomalies.csv')
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(matrix), min(len(matrix), 10000), replace=False))
    pca = PCA(n_components=2, svd_solver='full').fit(train)
    xy = pca.transform(matrix[sample])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for ax, title in zip(axes, ('Cluster assignments', 'Isolation Forest anomaly flags')):
        ax.set(title=title, xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
               ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    group_labels, codes = np.unique(labels, return_inverse=True)
    palette = ListedColormap(plt.get_cmap('turbo')(np.linspace(0, 1, len(group_labels))))
    bins = BoundaryNorm(np.arange(len(group_labels) + 1) - .5, palette.N)
    points = axes[0].scatter(*xy.T, c=codes[sample], cmap=palette, norm=bins,
                             s=5, alpha=.48, rasterized=True)
    ticks = np.arange(0, len(group_labels), max(1, len(group_labels) // 10))
    bar = fig.colorbar(points, ax=axes[0], ticks=ticks, label='Cluster ID')
    bar.set_ticklabels(group_labels[ticks])
    axes[1].scatter(*xy.T, c='#8c97a3', s=4, alpha=.3, rasterized=True)
    marked = xy[flags[sample]]
    axes[1].scatter(*marked.T, c='#b52d36', s=12, label='Flagged', rasterized=True)
    axes[1].legend()
    fig.savefig(report / 'descriptive.png', dpi=150)
    plt.close(fig)
    largest = counts.rows.idxmax()
    highest = counts.flag_rate.idxmax()
    text = (f'# Descriptive analysis\n\nCluster profiles use all rows and the {model_key} partition. '
            f'The largest cluster is {largest} ({counts.loc[largest, "share"]:.1%} of rows). '
            f'Its largest standardized means in absolute value are {counts.loc[largest, "top_3_features"]}.\n\n'
            f'Isolation Forest flagged {flags.sum()} rows ({flags.mean():.2%}). The highest flag rate is '
            f'{counts.loc[highest, "flag_rate"]:.2%} in cluster {highest} (n={counts.loc[highest, "rows"]}). '
            'Flags indicate unusual feature combinations relative to the fitted forest. They do not establish faults or cluster labels. '
            'The threshold is the training-score 99th percentile, fixed before scoring other rows.\n\n'
            f'The first two PCA axes explain {pca.explained_variance_ratio_.sum():.1%} of the variance '
            'in the transformed 14-feature space, so visual overlap is expected. '
            'Anonymous features support statistical interpretation only.\n\n![Cluster and anomaly projections](descriptive.png)\n\n'
            + table(counts.reset_index()))
    (report / 'descriptive.md').write_text(text, encoding='utf-8')
    return dict(flagged=int(flags.sum()), threshold=threshold, pca_variance=float(pca.explained_variance_ratio_.sum()))


def feature_audit(features, train_idx, output):
    sample = features.iloc[train_idx]
    corr = sample.corr(method='spearman').abs()
    np.fill_diagonal(corr.values, 0)
    skew = sample.skew()
    stdev = sample.std(ddof=0)
    frame = pd.DataFrame({'feature': COLUMNS, 'unique_train': sample.nunique().to_numpy(),
                          'integer_candidate': [name in COUNTS for name in COLUMNS],
                          'max_abs_spearman': corr.max().to_numpy(), 'skew': skew.to_numpy(),
                          'population_std': stdev.to_numpy()})
    frame['noise_screen'] = (~frame.integer_candidate & frame.max_abs_spearman.lt(.05)
                             & frame['skew'].abs().lt(.1) & frame.population_std.between(.95, 1.05))
    frame['retained_in_14'] = frame.feature.isin(SELECTED)
    frame.to_csv(output / 'reports/feature_audit.csv', index=False)
    return frame.loc[frame.noise_screen, 'feature'].tolist()


def deployment(features, ids, template, output, source_hash):
    start = perf_counter()
    pipeline = make_pipeline(transformer(REFERENCE.view), REFERENCE.model(final=True))
    ok, _, notes = fit(pipeline, features)
    model = pipeline.steps[-1][1]
    labels = pipeline.predict(features)
    if not model.converged_ or np.unique(labels).size != REFERENCE.k or not ok:
        raise RuntimeError(f'The full operational fit needs review: {notes}')
    zip_assignments = pd.Series(labels, index=ids)
    submission = pd.DataFrame({'Id': template.Id, 'Predicted': template.Id.map(zip_assignments)})
    if submission.Predicted.isna().any():
        raise ValueError('Submission contains unassigned IDs.')
    submission.to_csv(output / 'submission.csv', index=False)
    meta = dict(model=REFERENCE.key, source_sha256=source_hash, seed=SEED, rows=len(ids),
                fit_seconds=perf_counter() - start, sklearn=sklearn.__version__,
                groups={str(key): value for key, value in Counter(labels.tolist()).items()})
    joblib.dump({'pipeline': pipeline, 'metadata': meta}, output / 'model.joblib', compress=3)
    return labels, meta


def main(root=ROOT, destination=None):
    root = Path(root)
    destination = Path(destination or root / 'outputs/final')
    if destination.exists():
        raise FileExistsError(f'{destination} already exists. Use --output with a new location.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = root / 'data/data.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    data = pd.read_csv(source)
    features = load_features(data)
    if len(features) < 2000:
        raise ValueError('The experiment requires at least 2,000 rows.')
    raw_ids = data.id.to_numpy()
    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted'] or not template.Id.is_unique or set(template.Id) != set(raw_ids):
        raise ValueError('Submission template must contain Id,Predicted and the exact source IDs.')
    rng = np.random.default_rng(SEED)
    blocks = np.split(rng.permutation(len(features)), [int(.6*len(features)), int(.8*len(features))])
    splits = {name: np.sort(value) for name, value in zip(SPLITS, blocks)}
    scores = {name: np.sort(rng.choice(index, min(2000, len(index)), replace=False))
              for name, index in splits.items()}
    search_idx = np.sort(rng.choice(splits['train'], min(12000, len(splits['train'])), replace=False))
    with TemporaryDirectory(prefix='.final-', dir=destination.parent) as tmp, threadpool_limits(limits=2):
        output = Path(tmp) / 'results'
        report = output / 'reports'
        report.mkdir(parents=True)
        candidates = feature_audit(features, splits['train'], output)
        tuning, champions = search(features, search_idx, scores['validation'])
        tuning.to_csv(report / 'tuning.csv', index=False)
        trials = list(dict.fromkeys([*CONTROLS, *champions]))
        metrics, predictions, stability = evaluation(features, splits, trials, scores)
        metrics.to_csv(report / 'evaluation.csv', index=False)
        stability.to_csv(report / 'resampling.csv', index=False)
        predictions.insert(0, 'id', raw_ids[splits['test']])
        predictions.to_csv(output / 'test_assignments.csv', index=False)
        np.savez_compressed(output / 'splits.npz', ids=raw_ids, search=search_idx, **splits,
                            **{name + '_score': idx for name, idx in scores.items()})
        density = density_probe(features, search_idx)
        density.to_csv(report / 'hdbscan.csv', index=False)
        labels, meta = deployment(features, raw_ids, template, output, source_hash)
        descriptive = describe(features, raw_ids, splits['train'], labels, output)
        summary = dict(source_sha256=source_hash, versions=dict(python=platform.python_version(),
                       numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
                       split_sizes={name: len(idx) for name, idx in splits.items()}, search_rows=len(search_idx),
                       search_trials=len(tuning), train_noise_candidates=candidates,
                       validation_winners=[trial.key for trial in champions], deployment=meta,
                       descriptive=descriptive)
        (report / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        write_report(report, summary, tuning, metrics, stability, density)
        if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
            raise ValueError('Input CSV changed during the experiment.')
        output.rename(destination)
    print(f'Finished. Reports and submission: {destination}', flush=True)


def write_report(report, summary, tuning, metrics, stability, density):
    selected = tuning.loc[tuning.selected, ['trial', 'common_validation_silhouette', 'train_bic']]
    test = metrics.loc[metrics.split.eq('test'), ['trial', 'converged', 'groups', 'silhouette', 'ch', 'db']]
    stat = stability.groupby('trial', sort=False).agg(min_ari=('ari', 'min'), max_ari=('ari', 'max'),
                                                        converged_repeats=('repeat_converged', 'sum'))
    body = ('# Final experiment\n\n'
            'The data are simulated manufacturing observations. The practical task is to discover candidate states and '
            'flag observations for review. Feature definitions, known states and economic costs were not provided.\n\n'
            f'Rows by split: {summary["split_sizes"]}. The search fits on {summary["search_rows"]:,} training rows '
            f'with {summary["search_trials"]} configurations. Feature transformations fit only on the fitting rows. '
            'Family winners are chosen on validation rows with a fixed 29-feature reference. GMM uses a three-candidate '
            'training BIC shortlist per feature view and includes a one-component BIC control. Candidates must converge '
            'and cover at least two groups with a 0.5% minimum validation share. One-hot is an alternative nominal '
            'interpretation, while sqrt14 keeps the order of the integer quantities.\n\n'
            f'Training noise-screen candidates: {", ".join(summary["train_noise_candidates"])}. The screen identifies '
            'continuous columns with near-zero marginal skew, near-unit spread and weak pairwise Spearman association. '
            'It is exploratory evidence for the 14-feature hypothesis. It cannot rule out jointly informative features.\n\n'
            '## Validation selection\n' + table(selected)
            + '\n## Held-out evaluation\n' + table(test)
            + '\nFinal evaluation fits each configuration on the full training split. Validation and test rows never '
            'enter these fits. Silhouette, CH and DB use the same fixed 29-feature geometry and evaluation rows in '
            'each split. These are geometry scores. With no labels there is no accuracy, sensitivity, specificity, '
            'ROC/AUC or confusion matrix against truth. Resampling below compares predictions on the same held-out '
            'rows after independent 80% training subsamples and changed seeds. ARI measures agreement. '
            'The split is retrospective because feature hypotheses came from prior exploration of this dataset.\n' + table(stat.reset_index())
            + '\n## HDBSCAN exploration\n' + table(density)
            + '\nDensity coverage is reported on the fitting subset. Noise rows do not count as clusters.\n\n'
            '## Usage\nThe full-data sqrt14 GMM with k=21 is exported as an operational reference based on the '
            'best historical Kaggle result recorded in the upstream repository (private ARI 0.35009, public 0.34890). '
            'Those scores describe the previously submitted file. This regenerated submission needs separate scoring. '
            'The held-out geometric ranking may favor a different configuration. See `descriptive.md` for GMM profiles, '
            'PCA and Isolation Forest. The model accepts a CSV via `predict.py`; verify performance on labeled operational '
            'data before any real-world decision. No online submission is needed to reproduce this experiment.\n')
    (report / 'evaluation.md').write_text(body, encoding='utf-8')
