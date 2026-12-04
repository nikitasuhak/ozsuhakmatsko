"""Choose both levels of a block-structured Gaussian mixture from the training data."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer
from threadpoolctl import threadpool_limits

from src.finalize import COUNTS, CONTINUOUS, ROOT, SEED, load_features, pairwise, silhouette, transformer
from src.hierarchical_baseline import GaussianBlock
from src.independent import split_indices
from src.modeling import table

COARSE = tuple(range(4, 57, 6))
GROUP_GRID = tuple(range(1, 13))
SCREEN_SIZE = 12000
MIN_SHARE = .01


@dataclass
class Hierarchy:
    weights: np.ndarray
    analog_params: tuple
    count_params: tuple
    mapping: np.ndarray

    @property
    def groups(self):
        return len(self.count_params[0])

    def posterior(self, counts, analog):
        log_joint = analog.log_pdf(*self.analog_params)
        log_joint += counts.log_pdf(*self.count_params)[:, self.mapping] + np.log(self.weights)
        normalizer = logsumexp(log_joint, axis=1)
        probabilities = np.exp(log_joint - normalizer[:, None])
        return probabilities, normalizer

    def predict(self, counts, analog):
        posterior, density = self.posterior(counts, analog)
        group_mass = posterior @ np.eye(self.groups)[self.mapping]
        return group_mass.argmax(axis=1), density


def analog_search(analog):
    fitted, records = {}, []

    def evaluate(numbers):
        for k in numbers:
            if k in fitted:
                continue
            start = perf_counter()
            model = GaussianMixture(k, covariance_type='full', n_init=2, random_state=SEED,
                                    tol=5e-4, max_iter=320, reg_covar=1e-5)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(analog)
            active = np.unique(model.predict(analog)).size
            records.append(dict(components=k, bic=float(model.bic(analog)), converged=bool(model.converged_),
                                active=active, seconds=perf_counter()-start,
                                eligible=bool(model.converged_ and active == k),
                                warnings=' | '.join(str(item.message) for item in caught)))
            fitted[k] = model
            print(f'Analog GMM: {k} components, BIC={records[-1]["bic"]:.1f}', flush=True)

    def winners():
        return sorted([row for row in records if row['eligible']], key=lambda row: (row['bic'], row['components']))

    evaluate(COARSE)
    if not winners():
        raise RuntimeError('No valid analog GMMs in the initial grid.')
    if winners()[0]['components'] == max(COARSE):
        evaluate((max(COARSE)+6, max(COARSE)+12))
    coarse_best = winners()[0]['components']
    evaluate(range(max(2, coarse_best-3), coarse_best+4))
    top = [row['components'] for row in winners()[:2]]
    if len(top) < 2:
        raise RuntimeError('Need two valid analog component counts for the joint screen.')
    frame = pd.DataFrame(records)
    frame['shortlisted'] = frame.components.isin(top)
    return {k: fitted[k] for k in top}, frame


def choose_mapping(scores):
    """Maximize leaf scores while keeping every group represented at least once."""
    mapping = scores.argmax(axis=1)
    if len(np.unique(mapping)) == scores.shape[1]:
        return mapping
    relative_cost = scores.max(axis=1, keepdims=True) - scores
    leaf, group = linear_sum_assignment(relative_cost)
    mapping[leaf] = group
    return mapping


def fit_joint(counts, analog, responsibility, mapping, groups, max_iter=180, tol=4e-5):
    previous = -np.inf
    initial_scores = []
    for number in range(1, max_iter+1):
        weights = responsibility.mean(axis=0)
        analog_params = analog.estimate(responsibility)
        old_mapping = mapping
        count_params = counts.estimate(responsibility @ np.eye(groups)[old_mapping])
        # Relabel by maximizing expected count-block likelihood with a nonempty-group constraint.
        expected = responsibility.T @ counts.log_pdf(*count_params)
        revised = choose_mapping(expected)
        mass = (responsibility @ np.eye(groups)[revised]).sum(axis=0)
        if (mass >= 1).all():
            mapping = revised
            if not np.array_equal(mapping, old_mapping):
                count_params = counts.estimate(responsibility @ np.eye(groups)[mapping])
        state = Hierarchy(weights, analog_params, count_params, mapping)
        responsibility, scores = state.posterior(counts, analog)
        log_likelihood = float(scores.mean())
        if not np.isfinite(log_likelihood):
            raise ValueError('Nonfinite joint log-likelihood.')
        initial_scores.append(log_likelihood)
        if abs(log_likelihood-previous) < tol and np.array_equal(mapping, old_mapping):
            return state, number, True, initial_scores
        previous = log_likelihood
    return state, number, False, initial_scores


def bic_score(mean_log_likelihood, n, leaves, groups, analog_dim, count_dim):
    def per_normal(d):
        return d + d*(d+1)//2
    degrees = leaves-1 + leaves*per_normal(analog_dim) + groups*per_normal(count_dim)
    return -2*n*mean_log_likelihood + degrees*np.log(n), degrees


def joint_search(initial, counts, analog):
    rows, models = [], {}
    for leaves, initializer in initial.items():
        responsibility = initializer.predict_proba(analog.x)
        analog_centers = (responsibility.T @ counts.x) / responsibility.sum(axis=0)[:, None]
        for groups in GROUP_GRID:
            if groups>leaves:
                continue
            starts = {'ward': AgglomerativeClustering(groups).fit_predict(analog_centers) if groups>1
                      else np.zeros(leaves,dtype=int)}
            starts['kmeans'] = KMeans(groups,n_init=5,random_state=SEED).fit_predict(analog_centers)
            for method, mapping in starts.items():
                if method=='kmeans' and adjusted_rand_score(mapping,starts['ward'])==1.0:
                    continue
                start = perf_counter()
                try:
                    state, iterations, converged, curve = fit_joint(counts,analog,responsibility,mapping,groups)
                    likelihood = curve[-1]
                    _, sizes = np.unique(state.predict(counts,analog)[0],return_counts=True)
                    bic, params = bic_score(likelihood,len(analog.x),leaves,groups,analog.dim,counts.dim)
                    eligible = bool(converged and len(sizes)==groups and sizes.min()/len(analog.x)>=MIN_SHARE)
                    rows.append(dict(leaves=leaves,groups=groups,start=method,iterations=iterations,
                                     converged=converged, train_mean_log_density=likelihood,joint_bic=bic,
                                     parameters=params,active_groups=len(sizes),smallest_share=float(sizes.min()/len(analog.x)),
                                     eligible=eligible,seconds=perf_counter()-start))
                    if eligible:
                        models[(leaves,groups,method)] = state
                except (ValueError,np.linalg.LinAlgError) as error:
                    rows.append(dict(leaves=leaves,groups=groups,start=method,eligible=False,error=str(error)))
            print(f'Joint: {leaves} → {groups} screened',flush=True)
    screen = pd.DataFrame(rows)
    choices = screen[(screen.groups>=2)&screen.eligible].sort_values(['joint_bic','groups','leaves','start'])
    if choices.empty:
        raise RuntimeError('No eligible joint fit with two or more active groups.')
    winner = choices.iloc[0]
    return screen,winner,models[(int(winner.leaves),int(winner.groups),winner.start)]


def run(root=ROOT, output=None):
    root = Path(root)
    output = Path(output or root/'outputs/hierarchical_bic')
    if output.exists():
        raise FileExistsError(f'Choose a new report directory: {output}')
    source = root/'data/data.csv'
    raw = pd.read_csv(source)
    inputs = load_features(raw)
    template = pd.read_csv(root/'data/sample_submission.csv')
    if template.columns.tolist()!=['Id','Predicted'] or not template.Id.is_unique or set(template.Id)!=set(raw.id):
        raise ValueError('Template must contain Id,Predicted and each source ID exactly once.')
    splits,scores,_ = split_indices(raw.id.to_numpy())
    rng = np.random.default_rng(SEED)
    train,validation,test = (splits[name] for name in ('train','validation','test'))
    screen_ids = np.sort(rng.choice(train,min(SCREEN_SIZE,len(train)),replace=False))
    counts_raw = inputs[COUNTS]
    continuous = inputs[CONTINUOUS].to_numpy(dtype=float)
    transform = PowerTransformer().fit(counts_raw.iloc[train])
    transformed = transform.transform(counts_raw)
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(prefix='.hier-bic-',dir=output.parent) as tmp, threadpool_limits(limits=2):
        out = Path(tmp)/'results'
        out.mkdir()
        small_counts,small_analog = GaussianBlock(transformed[screen_ids]),GaussianBlock(continuous[screen_ids])
        initial,analog_grid = analog_search(small_analog.x)
        analog_grid.to_csv(out/'analog_bic.csv',index=False)
        joint,winner,screen_model = joint_search(initial,small_counts,small_analog)
        joint.to_csv(out/'joint_bic.csv',index=False)
        leaves,groups = int(winner.leaves),int(winner.groups)
        x,y = GaussianBlock(transformed[train]),GaussianBlock(continuous[train])
        warm,_ = screen_model.posterior(x,y)
        final,iterations,converged,trace = fit_joint(x,y,warm,screen_model.mapping,groups,max_iter=300,tol=1e-5)
        if not converged:
            raise RuntimeError('Final hierarchy did not converge.')
        print(f'Hierarchy selected by joint BIC: {leaves} → {groups}; full training split converged.',flush=True)
        val_x,val_y = GaussianBlock(transformed[validation]),GaussianBlock(continuous[validation])
        test_x,test_y = GaussianBlock(transformed[test]),GaussianBlock(continuous[test])
        validation_labels,validation_likelihood = final.predict(val_x,val_y)
        test_labels,test_likelihood = final.predict(test_x,test_y)
        check = []
        for seed in (43,44):
            indices = np.sort(np.random.default_rng(seed).choice(train,int(.8*len(train)),replace=False))
            # Keep the training transformation and use the screen solution for all refits.
            small_x,small_y = GaussianBlock(transformed[indices]),GaussianBlock(continuous[indices])
            fitted,_,ok,_ = fit_joint(small_x,small_y,screen_model.posterior(small_x,small_y)[0],
                                      screen_model.mapping,groups,max_iter=250,tol=3e-5)
            predicted,_ = fitted.predict(val_x,val_y)
            check.append(dict(seed=seed,fit_rows=len(indices),converged=ok,
                              ari=adjusted_rand_score(validation_labels,predicted),validation_rows=len(validation)))
        pd.DataFrame(check).to_csv(out/'resampling.csv',index=False)
        report_label,_ = final.predict(GaussianBlock(transformed),GaussianBlock(continuous))
        counts = np.bincount(report_label,minlength=groups)
        if not counts.min():
            raise ValueError('All-row assignments omit one or more requested groups.')
        submission = pd.DataFrame({'Id':template.Id,'Predicted':template.Id.map(pd.Series(report_label,index=raw.id))})
        submission.to_csv(out/f'submission_hierarchical_bic_{leaves}_to_{groups}.csv',index=False)
        pd.DataFrame({'component':np.arange(leaves),'group':final.mapping,'weight':final.weights}).to_csv(out/'leaf_mapping.csv',index=False)
        ref = transformer('all29').fit(inputs.iloc[train]).transform(inputs.iloc[scores['test']])
        sub_test = test_labels[np.searchsorted(test,scores['test'])]
        test_silhouette = silhouette(pairwise(ref),sub_test)
        control = joint[(joint.groups==1)&joint.eligible].joint_bic.min()
        meta = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),screen_rows=len(screen_ids),
                    train_rows=len(train),val_rows=len(validation),test_rows=len(test),
                    selected_components=leaves,selected_groups=groups,initialization=winner.start,
                    analog_grid_configs=len(analog_grid),joint_grid_configs=len(joint),
                    joint_bic=float(winner.joint_bic),one_group_control_bic=float(control) if np.isfinite(control) else None,
                    best_at_group_grid_edge=bool(groups==max(GROUP_GRID)),fit_iterations=iterations,
                    validation_log_density=float(validation_likelihood.mean()),test_log_density=float(test_likelihood.mean()),
                    test_silhouette=float(test_silhouette),group_rows=counts.tolist(),
                    components_per_group=np.bincount(final.mapping,minlength=groups).tolist(),resampling=check)
        joblib.dump({'transform': transform, 'weights': final.weights, 'analog_params': final.analog_params,
                     'count_params': final.count_params, 'mapping': final.mapping,
                     'source_sha256': meta['source_sha256']}, out/'hierarchical_model.joblib', compress=3)
        (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
        write_report(out,meta,joint)
        out.rename(output)
    print(f'Wrote submission and reports: {output}',flush=True)


def write_report(out,meta,grid):
    alternatives = grid[(grid.groups>=2)&grid.eligible].sort_values('joint_bic').drop_duplicates(['leaves','groups']).head(8)
    report=('# Ієрархічний GMM з вибором двох рівнів за BIC\n\n'
            'Спочатку перевіряємо звичайні GMM на семи неперервних ознаках. '
            'Дві найкращі за BIC кількості компонентів передаємо в спільний пошук для обох блоків ознак. '
            'Порівнюємо спільний BIC на тих самих тренувальних рядках. Кількість компонентів у групі вільна. '
            'Модель з однією групою є діагностичним контролем. Для кластерного подання обираємо серед збіжних '
            'моделей із принаймні двома групами й мінімальною часткою групи 1%. '
            'BIC тут є евристикою: він штрафує неперервні параметри, без окремого штрафу за дискретне зіставлення компонентів.\n\n'
            f'Отримано **{meta["selected_components"]} → {meta["selected_groups"]}**. '
            'Кількість підкомпонентів у групах: '+', '.join(map(str,meta['components_per_group']))+'. '
            f'Кількість рядків у групах: {meta["group_rows"]}. '
            'Попередню структуру та бали Kaggle в критерій не включали. '
            'Аналітикам уже відома попередня гіпотеза: цей експеримент перевіряє автоматичний вибір, без заяви про сліпе відкриття.\n\n'
            'Модель для CSV навчена лише на тренувальній частині. Валідація та тест використовуються для оцінювання. '
            'Під час повторів зберігаємо перетворення ознак і початкове рішення пошуку, але змінюємо тренувальні підвибірки. '
            f'Тестовий Silhouette у спільному просторі 29 ознак: {meta["test_silhouette"]:.5f}. '
            'Бали Kaggle для цього файла невідомі.\n\n'
            'Найкращі конфігурації серед придатних (менший BIC кращий):\n'
            +table(alternatives[['leaves','groups','joint_bic','train_mean_log_density','seconds']])
            + '\nПовтори:\n' + table(pd.DataFrame(meta['resampling'])))
    (out/'hierarchical_bic.md').write_text(report,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
