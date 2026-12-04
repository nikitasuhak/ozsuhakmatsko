"""Train contest baselines from continuous measurements and integer observations."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.special import gammaln, logsumexp
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import PowerTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.density import align_probabilities
from src.finalize import COUNTS, CONTINUOUS, SELECTED, load_features

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43)
COUNTS_LIMIT = 64
K_VALUES = (5, 7, 9, 12)


class MixedData:
    def __init__(self, counts, continuous):
        self.counts = counts
        self.continuous = continuous
        self.outer = np.einsum('ni,nj->nij', continuous, continuous).reshape(len(continuous), -1)
        self.factorials = gammaln(counts + 1).sum(axis=1)
        n, d = counts.shape
        flat_levels = (counts + np.arange(d) * COUNTS_LIMIT).ravel()
        self.indicators = csr_matrix((np.ones(n*d), (np.repeat(np.arange(n), d), flat_levels)),
                                     shape=(n, d*COUNTS_LIMIT))


def log_joint(data, params, count_family):
    weights, means, covariance, count_parameters = params
    precision = np.linalg.inv(covariance)
    linear = np.einsum('kij,kj->ki', precision, means)
    offset = np.einsum('ki,ki->k', means, linear)
    _, logdet = np.linalg.slogdet(covariance)
    logp = (-.5 * (data.outer @ precision.reshape(len(weights), -1).T)
            + data.continuous @ linear.T
            -.5*(offset + logdet + data.continuous.shape[1]*np.log(2*np.pi)) + np.log(weights))
    if count_family == 'poisson':
        logp += (data.counts @ np.log(count_parameters).T - count_parameters.sum(axis=1)
                 - data.factorials[:, None])
    else:
        logp += data.indicators @ np.log(count_parameters).T
    return logp


def maximize(data, responsibilities, count_family):
    mass = responsibilities.sum(axis=0)
    if (mass < 1).any():
        raise ValueError('A mixture component collapsed below one effective row.')
    means = (responsibilities.T @ data.continuous) / mass[:, None]
    dim = data.continuous.shape[1]
    covariance = ((responsibilities.T @ data.outer).reshape(-1, dim, dim) / mass[:, None, None]
                  - means[:, :, None]*means[:, None, :])
    covariance[:, np.arange(dim), np.arange(dim)] += 1e-5
    if count_family == 'poisson':
        count_params = (responsibilities.T @ data.counts) / mass[:, None]
        count_params = np.maximum(count_params, 1e-5)
    else:
        # Smooth rare/unobserved levels so held-out log densities remain finite.
        freq = (data.indicators.T @ responsibilities).T.reshape(-1, data.counts.shape[1], COUNTS_LIMIT)
        freq += .10
        count_params = (freq / freq.sum(axis=2, keepdims=True)).reshape(len(mass), -1)
    return mass / mass.sum(), means, covariance, count_params


def mixed_fit(data, family, k, seed, max_iter=230, initial=None):
    if initial is None:
        init_features = np.column_stack([StandardScaler().fit_transform(np.sqrt(data.counts)), data.continuous])
        assigned = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(init_features)
        responsibilities = np.eye(k)[assigned]
    else:
        responsibilities = np.exp(initial - logsumexp(initial, axis=1, keepdims=True))
    previous = -np.inf
    trace = []
    for iteration in range(1, max_iter + 1):
        params = maximize(data, responsibilities, family)
        joint = log_joint(data, params, family)
        normalizer = logsumexp(joint, axis=1)
        likelihood = float(normalizer.mean())
        if not np.isfinite(likelihood):
            raise ValueError('Nonfinite EM likelihood.')
        trace.append(likelihood)
        if abs(likelihood - previous) < 1e-5:
            return params, iteration, True, trace
        previous = likelihood
        responsibilities = np.exp(joint - normalizer[:, None])
    return params, iteration, False, trace


def posterior(joint):
    return np.exp(joint - logsumexp(joint, axis=1, keepdims=True))


def data_view(counts, continuous, indices):
    return MixedData(counts[indices], continuous[indices])


def screen_mixed(counts, raw_analog, train, val):
    scaler = StandardScaler().fit(raw_analog[train])
    continuous = scaler.transform(raw_analog)
    train_data, val_data = (data_view(counts, continuous, indices) for indices in (train, val))
    records, best = [], {}
    for family in ('categorical', 'poisson'):
        for k in K_VALUES:
            fitted = []
            for seed in SEEDS:
                start = perf_counter()
                try:
                    params, iterations, converged, history = mixed_fit(train_data, family, k, seed)
                    validation_joint = log_joint(val_data, params, family)
                    probabilities = posterior(validation_joint)
                    labels = probabilities.argmax(axis=1)
                    score = float(logsumexp(validation_joint, axis=1).mean())
                except (ValueError, np.linalg.LinAlgError) as error:
                    records.append(dict(family=family, k=k, seed=seed, error=str(error)))
                    continue
                count = np.bincount(labels, minlength=k)
                row = dict(family=family, k=k, seed=seed, converged=converged, iterations=iterations,
                           train_log_density=history[-1], validation_log_density=score,
                           validation_groups=int((count > 0).sum()), min_validation_share=float(count.min()/len(labels)),
                           fit_seconds=perf_counter()-start)
                fitted.append((row, params, labels))
                print(f'Mixed {family} k={k} seed={seed}: val log-density={score:.4f}, iter={iterations}, '
                      f'converged={converged}', flush=True)
            stability = adjusted_rand_score(fitted[0][2], fitted[1][2]) if len(fitted) == 2 else np.nan
            for row, _, _ in fitted:
                row['validation_seed_ari'] = stability
                records.append(row)
            eligible = [entry for entry in fitted if entry[0]['min_validation_share'] >= .005]
            if eligible:
                best[(family, k)] = max(eligible, key=lambda entry: (entry[0]['converged'], entry[0]['validation_log_density']))
    return pd.DataFrame(records), best, continuous


def power_bgmm(features, fit_rows):
    transform = PowerTransformer().fit(features[SELECTED])
    matrix = transform.transform(features[SELECTED])
    predictions, probabilities, records = [], [], []
    for seed in (42, 43, 44):
        idx = np.sort(np.random.default_rng(seed).choice(len(matrix), fit_rows, replace=False))
        model = BayesianGaussianMixture(n_components=7, covariance_type='full', n_init=2, max_iter=600,
                                        weight_concentration_prior_type='dirichlet_distribution', random_state=seed)
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(matrix[idx])
        proba = model.predict_proba(matrix)
        predictions.append(proba.argmax(axis=1))
        probabilities.append(proba if not probabilities else align_probabilities(probabilities[0], proba))
        records.append(dict(seed=seed, fit_rows=len(idx), iterations=model.n_iter_, converged=model.converged_,
                            fit_seconds=perf_counter()-start, warnings=' | '.join(str(w.message) for w in caught)))
        print(f'Power BGMM7 seed={seed}: iterations={model.n_iter_}, converged={model.converged_}', flush=True)
    return np.mean(probabilities, axis=0), predictions, records


def report_predictions(output, raw, template, candidates, records, score_idx, existing_baseline):
    reference = raw[SELECTED].to_numpy(dtype=float)
    reference[:, :len(COUNTS)] = np.sqrt(reference[:, :len(COUNTS)])
    reference = StandardScaler().fit_transform(reference)
    distances = pairwise_distances(reference[score_idx])
    np.fill_diagonal(distances, 0)
    metrics = []
    for key, probs in candidates.items():
        labels = probs.argmax(axis=1)
        _, counts = np.unique(labels, return_counts=True)
        if len(counts) != probs.shape[1] or counts.min() < .005 * len(raw):
            raise ValueError(f'{key} produced empty or tiny clusters.')
        sub = pd.DataFrame({'Id': template.Id, 'Predicted': template.Id.map(pd.Series(labels, index=raw.id))})
        if sub.Predicted.isna().any():
            raise ValueError(f'{key} has missing predictions.')
        sub.to_csv(output / f'submission_{key}.csv', index=False)
        row = dict(candidate=key, k=len(counts), smallest_cluster=int(counts.min()), largest_cluster=int(counts.max()),
                   mean_responsibility=float(probs.max(axis=1).mean()), ari_vs_local_gmm21=float(adjusted_rand_score(existing_baseline, labels)),
                   silhouette_sqrt14=float(silhouette_score(distances, labels[score_idx], metric='precomputed')),
                   output_sha256=hashlib.sha256((output / f'submission_{key}.csv').read_bytes()).hexdigest())
        row.update(records[key])
        metrics.append(row)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / 'candidate_metrics.csv', index=False)
    indexes = list(candidates)
    labels = [matrix.argmax(axis=1) for matrix in candidates.values()]
    agreement = [[adjusted_rand_score(a, b) for b in labels] for a in labels]
    pd.DataFrame(agreement, columns=indexes, index=indexes).to_csv(output / 'candidate_agreement.csv')
    return metrics


def main(root, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    raw_path = root / 'data/data.csv'
    raw = pd.read_csv(raw_path)
    x = load_features(raw)
    template = pd.read_csv(root / 'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted'] or not template.Id.is_unique or set(template.Id) != set(raw.id):
        raise ValueError('Template must contain each data ID exactly once.')
    baseline = pd.read_csv(root / 'outputs/final/submission.csv')
    if baseline.columns.tolist() != ['Id', 'Predicted'] or not baseline.Id.is_unique or set(baseline.Id) != set(raw.id):
        raise ValueError('Run the final pipeline to produce the comparable local GMM21 control.')
    base_labels = raw.id.map(baseline.set_index('Id').Predicted).to_numpy()
    count_values = x[COUNTS].to_numpy()
    if not ((count_values == np.floor(count_values)).all() and (count_values < COUNTS_LIMIT).all()):
        raise ValueError(f'Integer features must fall in [0,{COUNTS_LIMIT}).')
    counts = count_values.astype(int)
    continuous = x[CONTINUOUS].to_numpy()
    rng = np.random.default_rng(42)
    partition = rng.permutation(len(raw))
    train, val = np.sort(partition[:14000]), np.sort(partition[14000:24000])
    eval_idx = np.sort(partition[24000:26000])
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='.baselines-', dir=output.parent) as tmp, threadpool_limits(limits=2):
        report = Path(tmp) / 'results'
        report.mkdir()
        screen, best, scaled = screen_mixed(counts, continuous, train, val)
        screen.to_csv(report / 'mixed_search.csv', index=False)
        all_data = MixedData(counts, scaled)
        candidates, records = {}, {}
        for family in ('categorical', 'poisson'):
            family_options = [entry[0] for (name, _), entry in best.items() if name == family and entry[0]['converged']]
            winner = max(family_options, key=lambda row: row['validation_log_density']) if family_options else None
            order = dict.fromkeys([7] + ([winner['k']] if winner is not None else []))
            for k in order:
                if (family, k) not in best:
                    continue
                row, params, _ = best[(family, k)]
                warm = log_joint(all_data, params, family)
                fitted, iterations, ok, _ = mixed_fit(all_data, family, k, row['seed'], max_iter=300, initial=warm)
                key = f'{family}_gaussian_k{k}'
                candidates[key] = posterior(log_joint(all_data, fitted, family))
                records[key] = dict(final_converged=ok, final_iterations=iterations,
                                    validation_log_density=row['validation_log_density'], seed_ari=row['validation_seed_ari'])
                print(f'Full {key}: iterations={iterations}, converged={ok}', flush=True)
        power, repetitions, power_records = power_bgmm(x, 40000)
        candidates['power_bgmm_k7'] = power
        records['power_bgmm_k7'] = dict(final_converged=all(row['converged'] for row in power_records),
                                        seed_ari=float(np.mean([adjusted_rand_score(repetitions[a], repetitions[b])
                                                                  for a, b in ((0, 1), (0, 2), (1, 2))])))
        pd.DataFrame(power_records).to_csv(report / 'bgmm_seeds.csv', index=False)
        metrics = report_predictions(report, raw, template, candidates, records, eval_idx, base_labels)
        summary = dict(source_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(), search_rows=len(train),
                       validation_rows=len(val), common_silhouette_rows=len(eval_idx), candidates=metrics.candidate.tolist(),
                       historical_score=dict(private=.35009, public=.34890))
        (report / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        report.rename(output)
    print(f'Wrote {len(metrics)} candidates to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    main(arguments.root, arguments.output or arguments.root / 'outputs/new_baselines')
