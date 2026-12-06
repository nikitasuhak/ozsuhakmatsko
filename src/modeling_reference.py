# Výber referenčnej metódy na validačných dátach.

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from src.modeling_gmm21 import (ROOT, SEED, SPLITS, configurations, describe, feature_audit, fit,
                          load_features, pairwise, search, silhouette, transformer)
from src.modeling_baseline import table

STABILITY_MIN = .90
MIN_CLUSTER_SHARE = .01
RESAMPLE_SEEDS = (43, 44)
FAMILIES = {'KMeans', 'GaussianMixture', 'BayesianGaussianMixture'}


def split_indices(ids):
    rng = np.random.default_rng(SEED)
    n = len(ids)
    blocks = np.split(rng.permutation(n), [int(.6*n), int(.8*n)])
    splits = {name: np.sort(value) for name, value in zip(SPLITS, blocks)}
    scores = {name: np.sort(rng.choice(index, min(2000, len(index)), replace=False))
              for name, index in splits.items()}
    search_rows = np.sort(rng.choice(splits['train'], min(12000, len(splits['train'])), replace=False))
    return splits, scores, search_rows


def get_screen(root, features, ids, digest, splits, scores, search_rows, fresh_search):
    existing = root/'results/runs/gmm21'
    required = ('reports/summary.json', 'reports/tuning.csv', 'splits.npz')
    if fresh_search or not all((existing/name).is_file() for name in required):
        results, shortlist = search(features, search_rows, scores['validation'])
        return results, shortlist, 'fresh_screen'
    summary = json.loads((existing/required[0]).read_text())
    with np.load(existing/required[2], allow_pickle=False) as archive:
        checks = {'ids': ids, 'search': search_rows, **splits,
                  **{name + '_score': idx for name, idx in scores.items()}}
        if summary['source_sha256'] != digest or not all(np.array_equal(archive[k], v) for k, v in checks.items()):
            raise ValueError('Saved screening artifacts do not match these data and splits. Pass --fresh-search.')
    if summary['versions']['sklearn'] != sklearn.__version__:
        raise ValueError('The scikit-learn version differs from the saved search. Pass --fresh-search.')
    results = pd.read_csv(existing/required[1])
    keys = results.loc[results.selected, 'trial'].tolist()
    known = {trial.key: trial for trial in configurations()}
    shortlist = [known[key] for key in keys]
    if len(shortlist) != 3 or {trial.family for trial in shortlist} != FAMILIES or set(keys) != set(summary['validation_winners']):
        raise ValueError('The saved search does not contain one verified candidate per model family.')
    return results, shortlist, 'reused_screen'


def fit_pipeline(trial, features, seed=SEED, final=False):
    pipeline = make_pipeline(transformer(trial.view), trial.model(seed=seed, final=final))
    converged, seconds, notes = fit(pipeline, features)
    estimator = pipeline.steps[-1][1]
    converged = converged and bool(getattr(estimator, 'converged_', True))
    if isinstance(estimator.n_iter_, (int, np.integer)) and not hasattr(estimator, 'converged_'):
        converged = converged and estimator.n_iter_ < estimator.max_iter
    return pipeline, converged, seconds, notes


def minimum_share(labels):
    _, counts = np.unique(labels, return_counts=True)
    return len(counts), float(counts.min()/len(labels))


def assess(features, splits, scores, shortlist):
    train, validation = splits['train'], splits['validation']
    reference = transformer('all29').fit(features.iloc[train])
    dist = pairwise(reference.transform(features.iloc[scores['validation']]))
    validation_features = features.iloc[validation]
    refits, rows = {}, []
    # The test fold is not consulted during fit, subsampling, or selection.
    for trial in shortlist:
        pipeline, converged, seconds, notes = fit_pipeline(trial, features.iloc[train])
        refits[trial.key] = pipeline
        base = pipeline.predict(validation_features)
        n_labels, share = minimum_share(base)
        score = silhouette(dist, pipeline.predict(features.iloc[scores['validation']]))
        agreement, resample_ok = [], []
        for seed in RESAMPLE_SEEDS:
            rng = np.random.default_rng(seed)
            sample = np.sort(rng.choice(train, int(.8*len(train)), replace=False))
            sub, ok, _, message = fit_pipeline(trial, features.iloc[sample], seed)
            agreement.append(float(adjusted_rand_score(base, sub.predict(validation_features))))
            resample_ok.append(ok)
            notes = ' | '.join(filter(None, (notes, message)))
        stable = all(resample_ok) and min(agreement) >= STABILITY_MIN
        rows.append(dict(trial=trial.key, family=trial.family, view=trial.view, k=trial.k, groups=n_labels,
                         validation_silhouette=score, smallest_validation_share=share,
                         ari_seed43=agreement[0], ari_seed44=agreement[1], min_resample_ari=min(agreement),
                         fit_seconds=seconds, fit_converged=converged, repeats_converged=all(resample_ok),
                         eligible=bool(converged and stable and n_labels > 1 and share >= MIN_CLUSTER_SHARE
                                       and np.isfinite(score)), warnings=notes))
        print(f'{trial.key}: validation silhouette={score:.5f}; min ARI={min(agreement):.4f}', flush=True)
    choices = pd.DataFrame(rows)
    eligible = choices[choices.eligible].sort_values(['validation_silhouette', 'min_resample_ari', 'trial'],
                                                    ascending=[False, False, True])
    if eligible.empty:
        raise RuntimeError('No candidate met the prespecified validation and stability requirements.')
    selected = eligible.iloc[0].trial
    choices['selected'] = choices.trial.eq(selected)
    ref_test = reference.transform(features.iloc[scores['test']])
    test_dist = pairwise(ref_test)
    scores_test = []
    for trial in shortlist:
        labels = refits[trial.key].predict(features.iloc[scores['test']])
        groups, min_share = minimum_share(labels)
        scores_test.append(dict(trial=trial.key, rows=len(labels), groups=groups, min_share=min_share,
                                silhouette=silhouette(test_dist, labels),
                                ch=calinski_harabasz_score(ref_test, labels) if groups > 1 else np.nan,
                                db=davies_bouldin_score(ref_test, labels) if groups > 1 else np.nan))
    return choices, pd.DataFrame(scores_test), next(trial for trial in shortlist if trial.key == selected)


def run(root=ROOT, destination=None, fresh_search=False):
    root = Path(root)
    destination = Path(destination or root/'results/runs/independent')
    if destination.exists():
        raise FileExistsError(f'Choose a new --output directory: {destination}')
    source = root/'data/data.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = pd.read_csv(source)
    features = load_features(raw)
    if len(raw) < 2000:
        raise ValueError('At least 2,000 source rows are needed for this experiment.')
    ids = raw.id.to_numpy()
    template = pd.read_csv(root/'data/sample_submission.csv')
    if template.columns.tolist() != ['Id', 'Predicted'] or not template.Id.is_unique or set(template.Id) != set(ids):
        raise ValueError('Expected Id,Predicted template with every source ID.')
    splits, scores, search_rows = split_indices(ids)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix='.independent-', dir=destination.parent) as tmp, threadpool_limits(limits=2):
        out = Path(tmp)/'results'
        report = out/'reports'
        report.mkdir(parents=True)
        tuning, shortlist, origin = get_screen(root, features, ids, digest, splits, scores, search_rows, fresh_search)
        diagnosed = feature_audit(features, splits['train'], out)
        choices, tests, selected = assess(features, splits, scores, shortlist)
        print(f'Selected {selected.key}; refitting on all {len(raw):,} rows.', flush=True)
        estimator, converged, seconds, notes = fit_pipeline(selected, features, final=True)
        labels = estimator.predict(features)
        groups, share = minimum_share(labels)
        if not converged or groups < 2 or share < MIN_CLUSTER_SHARE:
            raise RuntimeError(f'Full-data fit failed the convergence or cluster size check: {notes}')
        assignments = pd.Series(labels, index=ids)
        submission = pd.DataFrame(dict(Id=template.Id, Predicted=template.Id.map(assignments)))
        if submission.Predicted.isna().any():
            raise ValueError('A source ID is missing a prediction.')
        submission.to_csv(out/'submission.csv', index=False)
        meta = dict(model=selected.key, rows=len(raw), groups=groups, fit_seconds=seconds, seed=SEED,
                    source_sha256=digest, sklearn=sklearn.__version__)
        joblib.dump({'pipeline': estimator, 'metadata': meta}, out/'model.joblib', compress=3)
        descriptive = describe(features, ids, splits['train'], labels, out, model_key=selected.key)
        choices.to_csv(report/'selection.csv', index=False)
        tests.to_csv(report/'test.csv', index=False)
        tuning.to_csv(report/'tuning.csv', index=False)
        np.savez_compressed(out/'splits.npz', ids=ids, search=search_rows, **splits,
                            **{name+'_score': idx for name, idx in scores.items()})
        data = dict(deployment=meta, screen_origin=origin, screen_trials=len(tuning),
                    split_sizes={name: len(idx) for name, idx in splits.items()},
                    stability_threshold=STABILITY_MIN, min_cluster_share=MIN_CLUSTER_SHARE,
                    noise_screen_candidates=diagnosed, description=descriptive)
        (report/'summary.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        write_report(report, choices, tests, data)
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError('Source data changed during the experiment.')
        out.rename(destination)
    print(f'Independent model and reports: {destination}', flush=True)


def write_report(report, choices, tests, data):
    deployment = data['deployment']
    size = data['split_sizes']
    text = ('# Výber referenčného modelu podľa validačných dát\n\n'
            f'Tréning / validácia / test: {size["train"]} / {size["validation"]} / {size["test"]}. Posúdili '
            f'sme {data["screen_trials"]} konfigurácií. Zdroj konfigurácií: `{data["screen_origin"]}`. '
            'Porovnali sme po jednom kandidátovi z metód K-Means, GMM a bayesovskej GMM. Skúšali sme rôzne '
            'hodnoty k. Súprava 14 príznakov vychádza z predchádzajúceho posúdenia potenciálne šumových '
            'príznakov. Výber prebehol bez historických skóre Kaggle a bez modelu 42 → 7.\n\n'
            'Pre všetkých kandidátov počítame Silhouette na rovnakých 2 000 validačných riadkoch v priestore '
            '29 štandardizovaných príznakov. Kandidát musí konvergovať pri hlavnom tréningu aj v dvoch '
            'opakovaniach na 80 % tréningových riadkov. Minimálna zhoda hlavného tréningu s opakovaniami na '
            f'celej validácii je ARI {STABILITY_MIN:.2f} a najmenšia skupina musí tvoriť aspoň '
            f'{MIN_CLUSTER_SHARE:.0%} riadkov. Zo spôsobilých kandidátov vyberáme model s najvyššou validačnou '
            'hodnotou Silhouette.\n\n'
            '## Výber podľa validácie\n'
            + table(choices[['trial','validation_silhouette','min_resample_ari','eligible','selected']])
            + '\n## Kontrola po výbere\n'
            + table(tests[['trial','rows','groups','silhouette','ch','db']])
            + '\n'
            'Odložené testovacie riadky sme pri tomto výbere nepoužili. Rovnaké rozdelenie už bolo použité v '
            'starších správach. Stabilitu meriame pomocou ARI medzi priradeniami dvoch modelov. Silhouette '
            'hodnotí geometriu zhlukov a môže uprednostniť jednoduchšie rozdelenie.\n\n'
            f'Vybrali sme `{deployment["model"]}`. Po vyhodnotení sme ho natrénovali na všetkých '
            f'{deployment["rows"]} riadkoch a získali {deployment["groups"]} skupiny. Súbor `submission.csv` '
            'pochádza z tohto tréningu. Skóre Kaggle pre tento súbor sme v tomto experimente nemali overené. '
            'Priradenia, profily skupín, PCA a odľahlé pozorovania opisuje `descriptive.md`.\n\n')
    (report/'vyber_referencneho_modelu.md').write_text(text, encoding='utf-8')
