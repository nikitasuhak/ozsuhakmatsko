"""Assign states with the packaged hierarchical GMM in bounded batches."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.finalize import COUNTS, CONTINUOUS, load_features
from src.hierarchical_baseline import GaussianBlock
from src.hierarchical_bic import Hierarchy

DEFAULT_MODEL = Path(__file__).resolve().parent/'results/final/hierarchical_model.joblib'


def load_model(path):
    artifact = joblib.load(path)  # Only load trusted files produced by this package.
    return artifact['transform'], Hierarchy(artifact['weights'], artifact['analog_params'],
                                            artifact['count_params'], artifact['mapping'])


def assign(transform, hierarchy, features):
    results = []
    for first in range(0,len(features),4096):
        part = features.iloc[first:first+4096]
        counts = GaussianBlock(transform.transform(part[COUNTS]))
        analog = GaussianBlock(part[CONTINUOUS].to_numpy(dtype=float))
        labels, _ = hierarchy.predict(counts, analog)
        results.append(labels)
    return np.concatenate(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists. Choose a new path.')
    data = pd.read_csv(args.input)
    features = load_features(data)
    with threadpool_limits(limits=2):
        labels = assign(*load_model(args.model), features)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('x',encoding='utf-8',newline='') as target:
        pd.DataFrame({'Id':data.id,'Predicted':labels}).to_csv(target,index=False)
    print(f'{len(labels):,} assignments saved in {args.output}.')


if __name__=='__main__':
    main()
