"""Reproduce training, portable forest and holdout metrics. Run from this folder."""
import gzip
import json
from itertools import product
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support
from engine import analyze
from classifier import features, LABELS, predict, forest

def dataset(seed, repetitions, stress=False):
    rng=np.random.default_rng(seed)
    rows=[]; targets=[]; records=[]
    for bits in product((0,1), repeat=4):
        for _ in range(repetitions):
            base=int(rng.choice([50,60]))
            rate=int(rng.choice([2400,3600,4800,6000]))
            nominal=float(rng.choice([120,220,230,240]))
            t=np.arange(int(rate*rng.uniform(.8,1.15)))/rate
            f=base+rng.uniform(-1.2,1.2)
            angle=2*np.pi*f*t+rng.uniform(0,2*np.pi)
            wave=np.sin(angle)
            strength=rng.uniform(.067,.19) if bits[3] else rng.uniform(0,.026)
            for order,weight in zip([3,5,7],rng.dirichlet([2,2,1])**.5):
                wave+=strength*weight*np.sin(order*angle+rng.uniform(0,2*np.pi))
            envelope=np.full(t.size,rng.uniform(.97,1.03))
            slots=rng.permutation([.04,.33,.63])
            for enabled,slot,level in zip(bits[:3],slots,[rng.uniform(.22,.85),rng.uniform(1.14,1.45),rng.uniform(.005,.08)]):
                start=slot+rng.uniform(0,.04)
                duration=rng.uniform(.045 if stress else .07,.20)
                if enabled: envelope[(t>=start)&(t<start+duration)]=level
            noise=rng.uniform(.006,.025) if stress else rng.uniform(0,.01)
            y=nominal*(np.sqrt(2)*wave*envelope+rng.normal(0,noise,len(t)))
            rec=analyze(t,y,nominal,base)
            rows.append(features(rec)); targets.append(bits); records.append(rec)
    return np.array(rows),np.array(targets),records

if __name__=='__main__':
    x,y,_=dataset(713,50)
    model=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,max_depth=12,random_state=173,n_jobs=1)
    model.fit(x,y)
    trees=[]
    for estimator in model.estimators_:
        tree=estimator.tree_
        nodes=[]
        for i,left in enumerate(tree.children_left):
            if left<0:
                value=tree.value[i]
                nodes.append((value[:,1]/value.sum(axis=1)).round(8).tolist())
            else:
                nodes.append([int(tree.feature[i]),float(tree.threshold[i]),int(left),int(tree.children_right[i]),None])
        trees.append(nodes)
    with gzip.open('forest.json.gz','wt') as out: json.dump(trees,out,separators=(',',':'))
    forest.cache_clear()
    hold,truth,records=dataset(9271,15,True)
    predictions=np.array([[k in predict(r)['labels'] for k in LABELS] for r in records])
    assert np.array_equal(predictions,model.predict(hold))
    precision,recall,f1,support=precision_recall_fscore_support(truth,predictions,zero_division=0)
    report=dict(training=len(y),testing=len(truth),exact_match=float((truth==predictions).all(axis=1).mean()),
                macro_f1=f1_score(truth,predictions,average='macro'),
                classes={k:dict(precision=p,recall=r,f1=f,support=int(n)) for k,p,r,f,n in zip(LABELS,precision,recall,f1,support)})
    Path('evaluation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
