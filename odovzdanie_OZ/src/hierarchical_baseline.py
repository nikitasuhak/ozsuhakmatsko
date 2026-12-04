"""Fit a two-block Gaussian mixture with 42 components mapped to seven labels.

The public Kaggle winner's write-up motivates the hierarchy. This implementation
learns all Gaussian parameters and group membership from the input features.
"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer
from threadpoolctl import threadpool_limits

from src.finalize import COUNTS, CONTINUOUS, SELECTED, load_features
from src.mixed_baselines import report_predictions

ROOT = Path(__file__).resolve().parents[1]
GROUPS = 7
LEAVES_PER_GROUP = 6
LEAVES = GROUPS * LEAVES_PER_GROUP
INIT_ROWS = 45000


class GaussianBlock:
    def __init__(self, x):
        self.x = x
        self.dim = x.shape[1]
        self.outer = np.einsum('ni,nj->nij', x, x).reshape(len(x), -1)

    def estimate(self, posterior):
        mass = posterior.sum(axis=0)
        if (mass < 1).any():
            raise ValueError('A leaf or group has fewer than one effective row.')
        means = (posterior.T @ self.x) / mass[:, None]
        covariance = (posterior.T @ self.outer).reshape(-1, self.dim, self.dim) / mass[:, None, None]
        covariance -= means[:, :, None]*means[:, None, :]
        covariance[:, np.arange(self.dim), np.arange(self.dim)] += 1e-5
        return means, covariance

    def log_pdf(self, means, covariance):
        precision = np.linalg.inv(covariance)
        linear = np.einsum('kij,kj->ki', precision, means)
        offset = np.einsum('ki,ki->k', means, linear)
        _, logdet = np.linalg.slogdet(covariance)
        return (-.5*(self.outer @ precision.reshape(len(means), -1).T)
                + self.x @ linear.T -.5*(offset + logdet + self.dim*np.log(2*np.pi)))


def balanced_groups(leaf_centers):
    slots = np.repeat(np.arange(GROUPS), LEAVES_PER_GROUP)
    best_loss, best_map = np.inf, None
    for seed in range(12):
        centers = KMeans(n_clusters=GROUPS, n_init=1, random_state=seed).fit(leaf_centers).cluster_centers_
        previous = None
        for _ in range(25):
            distance = ((leaf_centers[:, None, :] - centers[None, :, :])**2).sum(axis=2)
            rows, assignment = linear_sum_assignment(distance[:, slots])
            mapping = slots[assignment[np.argsort(rows)]]
            if np.array_equal(mapping, previous):
                break
            previous = mapping
            centers = np.stack([leaf_centers[mapping == group].mean(axis=0) for group in range(GROUPS)])
        loss = ((leaf_centers-centers[mapping])**2).sum()
        if loss < best_loss:
            best_loss, best_map = loss, mapping.copy()
    return best_map


def fit(counts, analog, seed):
    start = perf_counter()
    n = len(analog.x)
    sample = np.sort(np.random.default_rng(seed).choice(n, min(n, INIT_ROWS), replace=False))
    init = GaussianMixture(n_components=LEAVES, covariance_type='full', n_init=2, max_iter=360,
                           reg_covar=1e-5, random_state=seed).fit(analog.x[sample])
    print(f'Hierarchical seed {seed}: initialized {LEAVES} leaves, converged={init.converged_}', flush=True)
    responsibilities = init.predict_proba(analog.x)
    leaf_count_centers = (responsibilities.T @ counts.x) / responsibilities.sum(axis=0)[:, None]
    mapping = balanced_groups(leaf_count_centers)
    collapse = np.eye(GROUPS)[mapping]
    previous = -np.inf
    converged = False
    for iteration in range(1, 201):
        weights = responsibilities.mean(axis=0)
        count_params = counts.estimate(responsibilities @ collapse)
        analog_params = analog.estimate(responsibilities)
        joint = analog.log_pdf(*analog_params)
        joint += counts.log_pdf(*count_params)[:, mapping] + np.log(weights)
        normalization = logsumexp(joint, axis=1)
        density = float(normalization.mean())
        if not np.isfinite(density):
            raise ValueError('Hierarchical fit produced nonfinite log density.')
        responsibilities = np.exp(joint - normalization[:, None])
        if abs(density - previous) < 1e-5:
            converged = True
            break
        previous = density
        if iteration % 25 == 0:
            print(f'Hierarchical seed {seed}: iter={iteration}, log-density={density:.5f}', flush=True)
    meta = dict(seed=seed, init_rows=len(sample), init_converged=bool(init.converged_), final_converged=converged,
                final_iterations=iteration, full_log_density=density, fit_seconds=perf_counter()-start)
    probs = responsibilities @ collapse
    return meta, probs, mapping, weights, analog_params[0]


def main(root, output):
    if output.exists():
        raise FileExistsError(f'Choose a new directory: {output}')
    raw = pd.read_csv(root / 'data/data.csv')
    x = load_features(raw)
    template = pd.read_csv(root / 'data/sample_submission.csv')
    baseline = pd.read_csv(root / 'outputs/final/submission.csv')
    for frame in (template, baseline):
        if frame.columns.tolist() != ['Id', 'Predicted'] or not frame.Id.is_unique or set(frame.Id) != set(raw.id):
            raise ValueError('Template and comparison CSV must cover all row IDs.')
    control = raw.id.map(baseline.set_index('Id').Predicted).to_numpy()
    analog = GaussianBlock(x[CONTINUOUS].to_numpy(dtype=float))
    counts = GaussianBlock(PowerTransformer().fit_transform(x[COUNTS]))
    with threadpool_limits(limits=2):
        fits = [fit(counts, analog, seed) for seed in (42, 43)]
        ari = adjusted_rand_score(fits[0][1].argmax(axis=1), fits[1][1].argmax(axis=1))
        row, probs, mapping, weights, means = max(fits, key=lambda fit: (fit[0]['final_converged'], fit[0]['full_log_density']))
        key = 'hierarchical_gmm_42_to_7'
        partitions = np.random.default_rng(42).permutation(len(raw))
        output.mkdir(exist_ok=False, parents=True)
        details = dict(row, seed_ari=ari, data_sha256=hashlib.sha256((root/'data/data.csv').read_bytes()).hexdigest())
        report_predictions(output, raw, template, {key: probs}, {key: details}, np.sort(partitions[24000:26000]), control)
        pd.DataFrame([result[0] for result in fits]).to_csv(output/'hierarchical_fits.csv', index=False)
        components = pd.DataFrame(means, columns=CONTINUOUS)
        components.insert(0, 'weight', weights)
        components.insert(0, 'label', mapping)
        components.to_csv(output/'hierarchical_leaves.csv', index_label='component')
    print(f'Hierarchical candidates: agreement ARI={ari:.4f}, selected seed={row["seed"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    main(arguments.root, arguments.output or arguments.root/'outputs/hierarchical_baseline')
