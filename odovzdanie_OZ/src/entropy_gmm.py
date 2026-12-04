"""Choose mixture size by training BIC and merge components with posterior entropy."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from src.finalize import ROOT, SEED, load_features, pairwise, silhouette, transformer
from src.independent import split_indices
from src.modeling import table

GRID = (4, 10, 16, 22, 28, 34, 40, 46, 52, 58)
EXTENSION = (64, 70)
SCREEN_ROWS = 12000
MERGE_ROWS = 12000
SOURCE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2953822/'


def fit_gmm(matrix, k, seed, warm=None):
    model = GaussianMixture(n_components=k, covariance_type='full', n_init=1, max_iter=500,
                            reg_covar=1e-5, random_state=seed)
    if warm is not None:
        model.set_params(weights_init=warm.weights_, means_init=warm.means_, precisions_init=warm.precisions_)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(matrix)
    message = ' | '.join(str(item.message) for item in caught)
    return model, message


def scan(matrix):
    rows, models = [], {}
    def evaluate(values):
        for k in values:
            for seed in (42,43):
                fit, message = fit_gmm(matrix,k,seed)
                active = np.unique(fit.predict(matrix)).size
                bic = float(fit.bic(matrix))
                eligible = bool(fit.converged_ and active == k and np.isfinite(bic))
                rows.append(dict(k=k, seed=seed, bic=bic, eligible=eligible,
                                 active=active, iterations=fit.n_iter_, warnings=message))
                if eligible:
                    models[(k,seed)] = fit
            print(f'GMM k={k}: BIC {min(row["bic"] for row in rows if row["k"] == k):.2f}', flush=True)
    def choose():
        candidates = [row for row in rows if row['eligible']]
        if not candidates:
            raise RuntimeError('No GMM candidate converged with all components active.')
        return min(candidates, key=lambda row: (row['bic'],row['k'],row['seed']))
    evaluate(GRID)
    if choose()['k'] == max(GRID):
        evaluate(EXTENSION)
    winner = choose()
    return models[(winner['k'],winner['seed'])], pd.DataFrame(rows), winner


def merge_path(probabilities):
    n, components = probabilities.shape
    columns = {i: probabilities[:,i].copy() for i in range(components)}
    groups = {i: [i] for i in columns}
    affinity = {}
    def gain(i,j):
        a, b = columns[i], columns[j]
        return float((xlogy(a+b,a+b)-xlogy(a,a)-xlogy(b,b)).sum()/n)
    def mapping():
        result = np.empty(components,dtype=int)
        for number, group in enumerate(sorted(groups.values(), key=min)):
            result[group]=number
        return result
    for i in columns:
        for j in range(i+1,components):
            affinity[(i,j)] = gain(i,j)
    history={components: mapping()}
    while len(groups)>1:
        i,j = max(affinity,key=lambda pair: (affinity[pair],-pair[0],-pair[1]))
        columns[i] += columns.pop(j)
        groups[i] += groups.pop(j)
        affinity = {pair:value for pair,value in affinity.items() if i not in pair and j not in pair}
        for other in groups:
            if other != i:
                affinity[tuple(sorted((i,other)))] = gain(i,other)
        history[len(groups)] = mapping()
    return history


def collapse(probabilities, mapping):
    group_matrix = np.eye(int(mapping.max())+1)[mapping]
    return probabilities @ group_matrix


def entropy_elbow(probs, paths, min_share=.01):
    rows=[]
    for k,mapping in sorted(paths.items()):
        joined = collapse(probs,mapping)
        sizes = np.bincount(joined.argmax(axis=1),minlength=k)
        entropy = -xlogy(joined,joined).sum(axis=1).mean()
        rows.append(dict(groups=k, entropy=float(entropy), min_share=float(sizes.min()/len(probs))))
    curve=pd.DataFrame(rows)
    x, y = curve.groups.to_numpy(dtype=float), curve.entropy.to_numpy()
    losses={}
    for row in rows:
        k = row['groups']
        if k<3 or k>int(x.max())-2 or row['min_share']<min_share:
            continue
        # Fit a two-segment continuous line to the validation entropy curve.
        design=np.column_stack([np.ones(len(x)),x,np.maximum(0,x-k)])
        coeff=np.linalg.lstsq(design,y,rcond=None)[0]
        if coeff[1]+coeff[2] <= coeff[1]:
            continue
        losses[k]=float(np.square(design@coeff-y).sum())
    if not losses:
        raise ValueError('No usable positive elbow in the posterior-entropy curve.')
    selected=min(losses,key=lambda k: (losses[k],k))
    curve['elbow_sse']=curve.groups.map(losses)
    curve['selected']=curve.groups.eq(selected)
    return selected,curve


def run(root=ROOT, output=None):
    root=Path(root)
    output=Path(output or root/'outputs/entropy_gmm')
    if output.exists():
        raise FileExistsError(f'Choose a new report directory: {output}')
    source=root/'data/data.csv'
    raw=pd.read_csv(source)
    features=load_features(raw)
    template=pd.read_csv(root/'data/sample_submission.csv')
    if template.columns.tolist()!=['Id','Predicted'] or not template.Id.is_unique or set(template.Id)!=set(raw.id):
        raise ValueError('Submission template must contain all input IDs exactly once.')
    splits,scores,_=split_indices(raw.id.to_numpy())
    rng=np.random.default_rng(SEED)
    train,validation=splits['train'],splits['validation']
    screen=np.sort(rng.choice(train,min(SCREEN_ROWS,len(train)),replace=False))
    merge_indices=np.sort(rng.choice(train,min(MERGE_ROWS,len(train)),replace=False))
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(prefix='.entropy-',dir=output.parent) as tmp, threadpool_limits(limits=2):
        path=Path(tmp)/'results'
        path.mkdir()
        view=transformer('sqrt14').fit(features.iloc[train])
        fitted=view.transform(features)
        initial,search,best=scan(fitted[screen])
        search.to_csv(path/'gmm_bic.csv',index=False)
        k=best['k']
        model,notes=fit_gmm(fitted[train],k,best['seed'],warm=initial)
        if not model.converged_ or np.unique(model.predict(fitted[train])).size != k:
            raise RuntimeError(f'Chosen GMM did not fit all components: {notes}')
        print(f'GMM train fit k={k}; learning merge tree',flush=True)
        probabilities=model.predict_proba(fitted)
        paths=merge_path(probabilities[merge_indices])
        groups,curve=entropy_elbow(probabilities[validation],paths)
        curve.to_csv(path/'merge_curve.csv',index=False)
        pd.DataFrame({'component':np.arange(k),'group':paths[groups]}).to_csv(path/'component_groups.csv',index=False)
        labels={'unmerged':probabilities.argmax(axis=1),'merged':collapse(probabilities,paths[groups]).argmax(axis=1)}
        # Single untouched-by-this-search test fold, shared with the independent experiment.
        ref=transformer('all29').fit(features.iloc[train]).transform(features.iloc[scores['test']])
        dx=pairwise(ref)
        comparisons=[]
        for name, result in labels.items():
            size=np.bincount(result)
            if not np.all(size>0):
                raise ValueError(f'The {name} assignment omitted a group.')
            sub=pd.DataFrame(dict(Id=template.Id,Predicted=template.Id.map(pd.Series(result,index=raw.id))))
            sub.to_csv(path/f'submission_{name}_k{len(size)}.csv',index=False)
            comparisons.append(dict(variant=name,groups=len(size),smallest=int(size.min()),largest=int(size.max()),
                                    test_silhouette_29=silhouette(dx,result[scores['test']])))
        checks=[]
        for seed in (43,44):
            indices=np.sort(np.random.default_rng(seed).choice(train,int(.8*len(train)),replace=False))
            repeat_view=transformer('sqrt14').fit(features.iloc[indices])
            repeat_data=repeat_view.transform(features)
            repeat, repeat_notes=fit_gmm(repeat_data[indices],k,seed,warm=model)
            pr=repeat.predict_proba(repeat_data)
            repeat_merge=np.sort(np.random.default_rng(seed+100).choice(indices,min(MERGE_ROWS,len(indices)),replace=False))
            repeat_paths=merge_path(pr[repeat_merge])
            chosen, _=entropy_elbow(pr[validation],repeat_paths)
            reference_labels=labels['merged'][validation]
            samek=collapse(pr[validation],repeat_paths[groups]).argmax(axis=1)
            alternative=collapse(pr[validation],repeat_paths[chosen]).argmax(axis=1)
            checks.append(dict(seed=seed,converged=bool(repeat.converged_),chosen_groups=chosen,
                               ari_same_k=adjusted_rand_score(reference_labels,samek),
                               ari_independent_elbow=adjusted_rand_score(reference_labels,alternative),warnings=repeat_notes))
        pd.DataFrame(checks).to_csv(path/'resampling.csv',index=False)
        frame=pd.DataFrame(comparisons)
        frame.to_csv(path/'comparison.csv',index=False)
        summary=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),bic_screen_rows=len(screen),
                     selected_components=k,selected_clusters=groups,seed=best['seed'],
                     grid_boundary=bool(k==int(search.k.max())),train=len(train),validation=len(validation),
                     test_rows=len(scores['test']),same_rows_assignment_ari=adjusted_rand_score(*labels.values()),
                     source_method=SOURCE)
        (path/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        report=('# GMM з об’єднанням компонентів за даними\n\n'
                f'BIC на {len(screen)} навчальних рядках обрав {k} компонентів. '
                'Дерево об’єднань отримано з навчальних імовірностей належності. '
                'На кожному кроці об’єднуються дві компоненти, які найбільше зменшують ентропію. '
                f'На {len(validation)} валідаційних рядках злам кривої ентропії вибрав {groups} груп. '
                'Кількість груп і розмір груп компонентів не задавалися наперед. '
                'Це варіант [методу Baudry та співавторів]('+SOURCE+').\n\n'
                'Обидва CSV створено моделлю, навченою на тренувальній частині. '
                'Тестові рядки не використовувались при виборі кількості компонентів чи груп. '
                'Silhouette зіставний у фіксованому просторі 29 стандартизованих ознак на 2 000 тестових рядків. '
                'Перевірка відтворюваності використовує підвибірки тренування і стартує з обраної моделі. '
                'Результати Kaggle для нових файлів ще невідомі.\n\n'
                +table(frame)+'\n'+table(pd.DataFrame(checks).drop(columns='warnings')))
        if summary['grid_boundary']:
            report+='\nНайкращий BIC лежить на верхній межі діапазону; це результат пошуку у заданій сітці.\n'
        (path/'entropy_gmm.md').write_text(report,encoding='utf-8')
        path.rename(output)
    print(f'Exported GMM {k} → {groups}: {output}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
