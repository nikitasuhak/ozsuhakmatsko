"""Assign states with the packaged hierarchical GMM in bounded batches."""

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.modeling_gmm21 import COUNTS, CONTINUOUS, load_features
from src.modeling_hgmm_fixed import GaussianBlock
from src.modeling_hgmm import Hierarchy

def assign(transform, hierarchy, features):
    results = []
    for first in range(0,len(features),4096):
        part = features.iloc[first:first+4096]
        counts = GaussianBlock(transform.transform(part[COUNTS]))
        analog = GaussianBlock(part[CONTINUOUS].to_numpy(dtype=float))
        labels, _ = hierarchy.predict(counts, analog)
        results.append(labels)
    return np.concatenate(results)


def main(input_path, output_path, model_path):
    if output_path.exists():
        raise FileExistsError(f'Choose a new output file: {output_path}')
    data = pd.read_csv(input_path)
    features = load_features(data)
    artifact = joblib.load(model_path)
    with threadpool_limits(limits=2):
        if 'pipeline' in artifact:
            labels = artifact['pipeline'].predict(features)
        else:
            hierarchy = Hierarchy(artifact['weights'], artifact['analog_params'],
                                  artifact['count_params'], artifact['mapping'])
            labels = assign(artifact['transform'], hierarchy, features)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', encoding='utf-8', newline='') as target:
        pd.DataFrame({'Id': data.id, 'Predicted': labels}).to_csv(target, index=False)
    print(f'{len(labels):,} predictions written to {output_path}')
