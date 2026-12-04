"""Probe DBSCAN stability and coverage before exporting cluster labels."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.density import build_radius_graph
from src.finalize import COUNTS, ROOT, SEED, load_features, pairwise, silhouette, transformer
from src.independent import split_indices
from src.modeling import table

MIN_SAMPLES = (8, 15, 30, 60)
QUANTILES = (.05, .15, .30, .50, .70, .85, .95)
COVERAGE_MIN = .65
LARGEST_MAX = .90
MIN_SHARE = .01
VIEWS = ('sqrt14', 'sqrt_counts', 'pca5', 'pca5_white')


def make_view(name):
    if name == 'sqrt14':
        return transformer(name)
    if name == 'sqrt_counts':
        return ColumnTransformer([('counts', make_pipeline(FunctionTransformer(np.sqrt), StandardScaler()), COUNTS)])
    return make_pipeline(transformer('sqrt14'), PCA(n_components=5, whiten=name.endswith('white'), svd_solver='full'))


def assess(labels, dist, score_positions):
    in_cluster = labels >= 0
    _, count = np.unique(labels[in_cluster], return_counts=True)
    ordered = np.sort(count)[::-1]
    seen = labels[score_positions]
    good = seen >= 0
    score = silhouette(dist[np.ix_(good, good)], seen[good])
    return dict(coverage=float(in_cluster.mean()), groups=len(count),
                largest_share=float(ordered[0]/count.sum()) if len(ordered) else 0.,
                second_share=float(ordered[1]/len(labels)) if len(ordered)>1 else 0.,
                smallest_share=float(ordered[-1]/len(labels)) if len(ordered) else 0.,
                assigned_silhouette_rows=int(good.sum()), silhouette_assigned=score)


def to_validation(model, matrix, val, eps):
    core = model.core_sample_indices_
    if not len(core):
        return np.full(len(val), -1, dtype=int)
    neighbor = NearestNeighbors(n_neighbors=1, algorithm='auto', n_jobs=2).fit(matrix[core])
    distances, index = neighbor.kneighbors(val)
    proposed = model.labels_[core[index[:, 0]]]
    return np.where(distances[:, 0] <= eps, proposed, -1)


def strong(row):
    return (2 <= row['groups'] <= 25 and row['coverage'] >= COVERAGE_MIN
            and row['largest_share'] <= LARGEST_MAX and row['smallest_share'] >= MIN_SHARE)


def rank(row):
    score = row['silhouette_assigned']
    if not np.isfinite(score):
        score = -1.
    return row['coverage'] * (1.-row['largest_share']), score


def probe(features, pilot, val, score_positions, common_dist):
    records, candidates = [], []
    for key in VIEWS:
        view = make_view(key).fit(features.iloc[pilot])
        matrix, test = view.transform(features.iloc[pilot]), view.transform(features.iloc[val])
        neighbor = NearestNeighbors(n_neighbors=max(MIN_SAMPLES), algorithm='auto', n_jobs=2).fit(matrix)
        distances = neighbor.kneighbors(matrix, return_distance=True)[0]
        for minimum in MIN_SAMPLES:
            epss = np.unique(np.quantile(distances[:, minimum-1], QUANTILES))
            epss = epss[epss>0]
            for epsilon in epss:
                start = perf_counter()
                graph, edges = build_radius_graph(neighbor, matrix, epsilon)
                base = dict(view=key, eps=float(epsilon), min_samples=minimum, graph_edges=int(edges))
                if graph is None:
                    records.append(dict(**base, status='graph_budget', eligible=False))
                    continue
                model = DBSCAN(eps=epsilon, min_samples=minimum, metric='precomputed').fit(graph)
                labels = to_validation(model, matrix, test, epsilon)
                row = dict(**base, status='fitted', fit_seconds=perf_counter()-start,
                           train_groups=np.unique(model.labels_[model.labels_>=0]).size,
                           **assess(labels, common_dist, score_positions))
                row['eligible'] = bool(strong(row))
                records.append(row)
                if row['eligible']:
                    candidates.append((row, labels))
        group = [row for row in records if row['view'] == key and row['status']=='fitted']
        eligible = sum(row['eligible'] for row in group)
        print(f'{key}: {len(group)} fits, {eligible} meet coverage and size criteria', flush=True)
    return pd.DataFrame(records), candidates


def stability(features, pilot, val, candidate):
    row, labels = candidate
    results = []
    for seed in (43, 44):
        sample = np.sort(np.random.default_rng(seed).choice(pilot, int(.8*len(pilot)), replace=False))
        view = make_view(row['view']).fit(features.iloc[sample])
        matrix, held = view.transform(features.iloc[sample]), view.transform(features.iloc[val])
        fit = DBSCAN(eps=row['eps'], min_samples=row['min_samples'], n_jobs=2).fit(matrix)
        revised = to_validation(fit, matrix, held, row['eps'])
        overlap = (labels>=0) & (revised>=0)
        usable = 1 < len(np.unique(labels[overlap])) and 1 < len(np.unique(revised[overlap]))
        score = adjusted_rand_score(labels[overlap], revised[overlap]) if usable else np.nan
        results.append(dict(view=row['view'], eps=row['eps'], min_samples=row['min_samples'], seed=seed,
                            overlap=float(overlap.mean()), ari=score))
    return results


def run(root=ROOT, output=None):
    root = Path(root)
    output = Path(output or root/'outputs/dbscan_probe')
    if output.exists():
        raise FileExistsError(f'Choose a new report directory: {output}')
    raw = pd.read_csv(root/'data/data.csv')
    features = load_features(raw)
    splits, scores, _ = split_indices(raw.id.to_numpy())
    rng = np.random.default_rng(SEED)
    pilot = np.sort(rng.choice(splits['train'], min(8500, len(splits['train'])), replace=False))
    val = splits['validation']
    positions = np.searchsorted(val, scores['validation'])
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='.dbscan-', dir=output.parent) as tmp, threadpool_limits(limits=2):
        reports = Path(tmp)/'results'
        reports.mkdir()
        reference = transformer('all29').fit(features.iloc[splits['train']])
        dx = pairwise(reference.transform(features.iloc[scores['validation']]))
        experiments, candidates = probe(features, pilot, val, positions, dx)
        experiments.to_csv(reports/'dbscan_grid.csv', index=False)
        stable, picks = [], []
        # Only the three strongest eligible settings get a resampling check.
        for candidate in sorted(candidates, key=lambda x: rank(x[0]), reverse=True)[:3]:
            checks = stability(features, pilot, val, candidate)
            stable.extend(checks)
            if all(row['overlap'] >= .60 and row['ari'] >= .80 for row in checks):
                picks.append(candidate[0])
        pd.DataFrame(stable, columns=['view','eps','min_samples','seed','overlap','ari']).to_csv(reports/'stability.csv', index=False)
        adequate = experiments.query("status == 'fitted' and groups >= 2 and coverage >= @COVERAGE_MIN")
        status = dict(source_sha256=hashlib.sha256((root/'data/data.csv').read_bytes()).hexdigest(),
                      pilot=len(pilot), validation=len(val), tried=len(experiments), fitted=int(experiments.status.eq('fitted').sum()),
                      eligible=len(candidates), stable=len(picks), adequate=len(adequate),
                      data_driven_k=True)
        if picks:
            best = max(picks, key=rank)
            view = make_view(best['view']).fit(features.iloc[pilot])
            sampled = view.transform(features.iloc[pilot])
            all_matrix = view.transform(features)
            model = DBSCAN(eps=best['eps'], min_samples=best['min_samples'], n_jobs=2).fit(sampled)
            labels = to_validation(model, sampled, all_matrix, best['eps'])
            labels[pilot] = model.labels_
            pd.DataFrame({'id': raw.id, 'cluster': labels}).to_csv(reports/'dbscan_labels_with_noise.csv', index=False)
            status.update(final_groups=int(np.unique(labels[labels>=0]).size), final_noise=int((labels<0).sum()))
            status['selected'] = {key: best[key] for key in ('view','eps','min_samples')}
        (reports/'summary.json').write_text(json.dumps(status, indent=2)+'\n')
        relevant = experiments[(experiments.status=='fitted') & (experiments.groups>=2)]
        rows = (relevant.assign(balance=lambda x: x.coverage*(1.-x.largest_share))
                .sort_values('balance',ascending=False).head(8))
        text = ('# DBSCAN — додатковий пошук за даними\n\n'
                f'Перевірено {status["tried"]} налаштувань на {len(pilot)} навчальних рядках. '
                f'Перенесення на {len(val)} валідаційних рядків робили через найближчу ядрову точку в межах eps. '
                'Якщо такої точки немає, рядок має мітку шуму. Поріг eps отримували з квантилів відстаней '
                'до min_samples-го сусіда для кожного подання. Перевірили sqrt14, тільки 7 цілих ознак та дві варіації PCA. '
                'Silhouette для призначених точок залежить від покриття і не є прямою заміною Silhouette на всіх рядках.\n\n'
                f'Критерій кандидата: покриття ≥{COVERAGE_MIN:.0%}, щонайменше дві групи, найбільша не перевищує '
                f'{LARGEST_MAX:.0%} призначених рядків, кожна має ≥{MIN_SHARE:.0%} всіх рядків. '
                f'Пройшли критерій {len(candidates)} налаштувань; витримали повтори {len(picks)}. '
                'Критерій залишає шум окремо, оскільки `-1` не означає єдиний виробничий стан.\n\n'
                + table(rows[['view','eps','min_samples','groups','coverage','largest_share','second_share','silhouette_assigned']]))
        (reports/'dbscan.md').write_text(text, encoding='utf-8')
        reports.rename(output)
    print(status, flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
