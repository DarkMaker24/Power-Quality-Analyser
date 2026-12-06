"""Portable inference for the fitted multi-output Extra Trees forest."""
from functools import lru_cache
from pathlib import Path
import gzip
import json
import numpy as np

LABELS = ['Sag', 'Swell', 'Interruption', 'Harmonics']
FEATURES = ['minimum pu', 'maximum pu', 'median pu', 'low interval', 'high interval',
            'deep interval', 'low occupancy', 'high occupancy', 'deep occupancy',
            'THD fraction', 'H3 fraction', 'H5 fraction', 'H7 fraction', 'RMS variability']

def longest(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(lengths.max(initial=0))

def features(record):
    rms = np.asarray(record['trend'])[:, 1] / record['nominal_v']
    low = (rms >= .1) & (rms < .90)
    high = rms > 1.10
    deep = rms < .10
    h = record['harmonics_v']
    ratios = [h[i]/h[0] if i < len(h) else 0 for i in (2,4,6)]
    return [rms.min(), rms.max(), np.median(rms), longest(low), longest(high),
            longest(deep), low.mean(), high.mean(), deep.mean(),
            (record['thd_pct'] or 0)/100, *ratios, rms.std()]

@lru_cache(maxsize=1)
def forest():
    with gzip.open(Path(__file__).with_name('forest.json.gz'), 'rt') as f:
        return json.load(f)

def predict(record):
    x = features(record)
    votes = []
    for tree in forest():
        node = 0
        while len(tree[node]) == 5:
            index, threshold, left, right, _ = tree[node]
            node = left if x[index] <= threshold else right
        votes.append(tree[node])
    scores = dict(zip(LABELS, np.mean(votes, axis=0).tolist()))
    flags = [label for label in LABELS if scores[label] >= .5]
    rules = {event['type'] for event in record['events']}
    return dict(labels=flags, scores=scores,
                rms_only=sorted(rules-set(flags)),
                model_only=sorted((set(flags)-{'Harmonics'})-rules))
