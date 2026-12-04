"""Rebuild the assignment's statistics, common split metrics and figures."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score
from threadpoolctl import threadpool_limits

from src.finalize import COLUMNS, COUNTS, SELECTED, Trial, load_features, pairwise, silhouette, transformer
from src.independent import fit_pipeline, split_indices

ROOT=Path(__file__).resolve().parent
COLORS=['#276892','#ac6035','#498257','#9061a5','#987821','#cc4979','#3a9297']
CONTROLS=(Trial('KMeans','selected14',2), Trial('GaussianMixture','all29',4),
          Trial('GaussianMixture','sqrt14',21), Trial('BayesianGaussianMixture','all29',2))


def diagnostics(data, labels, splits, output):
    sample=data.iloc[splits['train']]
    describe=data.describe(percentiles=[.25,.5,.75]).T
    describe.insert(0,'missing',data.isna().sum())
    describe.insert(1,'unique',data.nunique())
    describe.to_csv(output/'feature_statistics.csv',index_label='feature')
    corr=data.corr()
    corr.to_csv(output/'pearson.csv')
    data.corr(method='spearman').to_csv(output/'spearman.csv')
    upper=corr.where(np.triu(np.ones(corr.shape,dtype=bool),k=1)).stack()
    strongest=upper.reindex(upper.abs().sort_values(ascending=False).index).head(8)
    strongest.rename('r').rename_axis(['feature_a','feature_b']).to_csv(output/'correlations_top.csv')
    bounds=sample.quantile([.25,.75]); q1,q3=bounds.iloc[0],bounds.iloc[1]
    iqr=q3-q1
    outside=data.lt(q1-1.5*iqr)|data.gt(q3+1.5*iqr)
    test=data.iloc[splits['test']]; assigned=labels[splits['test']]
    group_means=test.groupby(assigned).mean()
    sizes=pd.Series(assigned).value_counts().reindex(group_means.index)
    between=((group_means-test.mean())**2).mul(sizes,axis=0).sum()
    total=((test-test.mean())**2).sum()
    effect=(between/total).rename('eta_squared_vs_model_labels').to_frame()
    effect['selected']=effect.index.isin(SELECTED)
    effect['iqr_flagged_rows']=outside.sum()
    effect.sort_values('eta_squared_vs_model_labels',ascending=False).to_csv(output/'feature_effects.csv',index_label='feature')
    return dict(rows=len(data),features=data.shape[1],integer_columns=COUNTS,
                missing=int(data.isna().sum().sum()),duplicate_vectors=int(data.duplicated().sum()),
                constant=int((data.nunique()<=1).sum()),iqr_rows=int(outside.any(axis=1).sum()),
                sample_join_rows=len(data),effects=effect['eta_squared_vs_model_labels'].nlargest(5).to_dict())


def compare(features, main_labels, splits, samples, output):
    train=splits['train']
    reference=transformer('all29').fit(features.iloc[train])
    fixed={name:reference.transform(features.iloc[idx]) for name,idx in samples.items()}
    distances={name:pairwise(mat) for name,mat in fixed.items()}
    records=[]
    assignments={}
    for trial in CONTROLS:
        model,converged,_,notes=fit_pipeline(trial,features.iloc[train])
        if not converged:
            raise RuntimeError(f'{trial.key} failed: {notes}')
        assignments[trial.key]={name:model.predict(features.iloc[idx]) for name,idx in samples.items()}
    assignments['Hierarchical_GMM_BIC']={name:main_labels[idx] for name,idx in samples.items()}
    for name,predictions in assignments.items():
        for split, labels in predictions.items():
            mat=fixed[split]
            records.append(dict(model=name,split=split,score_rows=len(labels),groups=np.unique(labels).size,
                                silhouette=silhouette(distances[split],labels),
                                calinski_harabasz=calinski_harabasz_score(mat,labels),
                                davies_bouldin=davies_bouldin_score(mat,labels)))
    pd.DataFrame(records).to_csv(output/'model_comparison.csv',index=False)
    hierarchical=assignments['Hierarchical_GMM_BIC']['test']
    baseline=assignments['KMeans_selected14_k2']['test']
    pd.crosstab(hierarchical,baseline,rownames=['hierarchical_group'],colnames=['kmeans_group']).to_csv(output/'test_partition_crosstab.csv')
    return adjusted_rand_score(hierarchical,baseline)


def describe(features, source_ids, labels, train, test, output, figures):
    std=transformer('all29').fit(features.iloc[train]).transform(features)
    means=pd.DataFrame(std,columns=COLUMNS).groupby(labels).mean()
    means.to_csv(output/'group_profiles_z.csv',index_label='group')
    raw=features.groupby(labels).agg(['mean','median'])
    raw.columns=[f'{attr}_{stat}' for attr,stat in raw.columns]
    raw.to_csv(output/'group_profiles_raw.csv',index_label='group')
    transformed=transformer('sqrt14').fit(features.iloc[train]).transform(features)
    forest=IsolationForest(n_estimators=160,max_samples=512,random_state=42,n_jobs=2).fit(transformed[train])
    score=-forest.score_samples(transformed)
    threshold=float(np.quantile(score[train],.99))
    flagged=score>=threshold
    frame=pd.DataFrame(dict(id=source_ids,group=labels,score=score,flagged=flagged))
    frame.to_csv(output/'anomalies.csv',index=False)
    group=frame.groupby('group').agg(rows=('id','size'),flags=('flagged','sum'))
    group['share']=group.rows/len(labels)
    group['flag_rate']=group['flags']/group.rows
    group['profile']=means[SELECTED].apply(lambda row:', '.join(f'{name}={row[name]:+.2f}' for name in row.abs().nlargest(3).index),axis=1)
    group.to_csv(output/'group_sizes_anomalies.csv')
    z=means[SELECTED].to_numpy()
    maximum=float(np.abs(z).max())
    fig,ax=plt.subplots(figsize=(11,3.8),layout='constrained')
    m=ax.imshow(z,aspect='auto',cmap='RdBu_r',vmin=-maximum,vmax=maximum)
    ax.set_xticks(np.arange(len(SELECTED)),SELECTED,rotation=35,ha='right')
    ax.set_yticks(np.arange(len(group)),[f'{g}  (n = {n:,})' for g,n in group.rows.items()])
    ax.set(xlabel='Príznak',ylabel='Zhluk a počet riadkov')
    ax.axvline(6.5,color='#263342',linewidth=1)
    fig.colorbar(m,ax=ax,label='Priemerná hodnota z')
    fig.savefig(figures/'profily.png',dpi=200); plt.close(fig)
    pca=PCA(n_components=2,svd_solver='full').fit(transformed[train])
    ids=np.sort(np.random.default_rng(42).choice(test,min(len(test),7500),replace=False))
    pc=pca.transform(transformed[ids])
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained',sharex=True,sharey=True)
    for cluster in sorted(group.index):
        mask=labels[ids]==cluster
        axes[0].scatter(*pc[mask].T,color=COLORS[cluster],s=7,alpha=.43,label=str(cluster),rasterized=True)
    axes[0].legend(title='Zhluk',ncols=4,fontsize=8,markerscale=1.5)
    axes[1].scatter(*pc.T,color='#9aadb8',s=6,alpha=.38,rasterized=True)
    axes[1].scatter(*pc[flagged[ids]].T,color='#b52d36',s=16,label='Označené záznamy',rasterized=True)
    axes[1].legend(fontsize=8)
    for ax,title in zip(axes,('Hierarchický GMM','Isolation Forest')):
        ax.set(title=title,xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    fig.savefig(figures/'pca_anomalie.png',dpi=200); plt.close(fig)
    return dict(threshold=threshold,total_flags=int(flagged.sum()),test_flags=int(flagged[test].sum()),
                pca_variance=float(pca.explained_variance_ratio_.sum()),plot_test_rows=len(ids))


def bic_plot(final, figures):
    left=pd.read_csv(final/'analog_bic.csv')
    right=pd.read_csv(final/'joint_bic.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for ax in axes:
        ax.grid(axis='y',alpha=.25)
    good=left[left.eligible].sort_values('components')
    axes[0].plot(good.components,good.bic-good.bic.min(),'o-',color='#276892',linewidth=1.4,markersize=4)
    kept=good[good.shortlisted]
    axes[0].scatter(kept.components,kept.bic-good.bic.min(),s=55,marker='D',color='#bf4e30',label='Postupujúce počty')
    axes[0].legend(fontsize=8)
    axes[0].set(title='Prvý krok: počet komponentov',xlabel='Počet komponentov na spojitom bloku',ylabel='Rozdiel BIC od minima')
    ok=right[right.eligible].groupby(['leaves','groups'],as_index=False).joint_bic.min()
    low=ok.loc[ok.groups>=2,'joint_bic'].min()
    for i,(l, part) in enumerate(ok.groupby('leaves')):
        axes[1].plot(part.groups,part.joint_bic-low,'o-',color=COLORS[i],markersize=4,label=f'{l} komponentov')
    axes[1].set(title='Druhý krok: počet skupín',xlabel='Počet skupín',ylabel='Rozdiel spoločného BIC od minima')
    axes[1].set_xticks(range(1,13)); axes[1].legend(fontsize=8)
    fig.savefig(figures/'bic.png',dpi=200); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final',type=Path,default=ROOT/'results/final')
    parser.add_argument('--output',type=Path,default=ROOT/'results/analysis')
    args=parser.parse_args()
    path=ROOT/'data/data.csv'
    data=pd.read_csv(path)
    features=load_features(data)
    template=pd.read_csv(ROOT/'data/sample_submission.csv')
    joined=data[['id']].merge(template[['Id']],how='outer',left_on='id',right_on='Id',validate='one_to_one',indicator=True)
    if len(joined)!=len(data) or not joined['_merge'].eq('both').all():
        raise ValueError('Template does not match the data IDs one to one.')
    info=json.loads((args.final/'summary.json').read_text())
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    if info['source_sha256'] != source_hash:
        raise ValueError('Data differ from the final fit.')
    predicted=pd.read_csv(args.final/f'submission_hierarchical_bic_{info["selected_components"]}_to_{info["selected_groups"]}.csv')
    if not predicted.Id.equals(template.Id) or not predicted.Id.is_unique:
        raise ValueError('Predictions do not match the template.')
    labels=data.id.map(predicted.set_index('Id').Predicted).to_numpy()
    args.output.mkdir(parents=True,exist_ok=False)
    figures=args.output/'figures'; figures.mkdir()
    splits,samples,_=split_indices(data.id.to_numpy())
    with threadpool_limits(limits=2):
        stats=diagnostics(features,labels,splits,args.output)
        ari=compare(features,labels,splits,samples,args.output)
        stats2=describe(features,data.id.to_numpy(),labels,splits['train'],splits['test'],args.output,figures)
        bic_plot(args.final,figures)
    (args.output/'summary.json').write_text(json.dumps(dict(source_sha256=source_hash,features=stats,
        descriptive=stats2,test_ari_kmeans_vs_hierarchy=ari),indent=2,allow_nan=False)+'\n')
    print(f'Evaluation and descriptive artifacts: {args.output}',flush=True)


if __name__=='__main__':
    main()
