import json
from pathlib import Path
import numpy as np
from ctg.data import write_json
from test_expert_opinions import aggregate,annotations
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/expert_opinions_20261027'
def main():
    ep=np.array([[[.51,.48,.01]]*4+[[.01,.98,.01]]*4+[[.01,.01,.98]]]);mean,v=aggregate(ep);assert v.argmax(1)[0]==1
    ep=np.array([[[.51,.48,.01]]*5+[[.01,.98,.01]]*4]);mean,v=aggregate(ep);assert v.argmax(1)[0]==0
    assert np.allclose(v.sum(1),1);write_json(OUT/'aggregation_tests.json',dict(passed=True,tests=['plurality_tie_broken_by_probability_mean','mean_cannot_override_vote_lead','normalized_output']))
    if not (OUT/'audit.json').exists():print('Aggregation checks passed; final results pending');return
    d=np.load(OUT/'inputs.npz');ids=d['record_ids'];y=d['y'];ey=d['expert_labels'];lookup={int(r):i for i,r in enumerate(ids)};s=json.loads((OUT/'split_audit.json').read_text(encoding='utf-8'));rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(s)==225 and len(rr)==5
    for row in s:
        tr=set(row['outer_train_ids']);etr=set(row['expert_train_ids']);te=set(row['test_ids']);assert not tr&te and tr|te==set(ids);assert etr=={rid for rid in tr if ey[lookup[rid],row['expert']-1]>=0};assert not etr&te
    for rep in range(1,6):
        for e in range(1,10):
            te=[rid for r in s if r['repeat']==rep and r['expert']==e for rid in r['test_ids']];assert len(te)==468 and set(te)==set(ids)
        o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(ids,o['record_ids']);mean,vote=aggregate(o['expert_probabilities']);assert np.allclose(mean,o['expert_probability_mean']);assert np.allclose(vote,o['expert_predicted_vote']);assert np.allclose(o['baseline50_expert50'],.5*(mean+o['baseline36']))
        b=o['baseline36'].argmax(1)
        for name in rr[rep-1]['methods']:
            pred=o[name].argmax(1);m=rr[rep-1]['methods'][name];assert m['path_tp']==int(sum((y==2)&(pred==2)));assert m['path_fp']==int(sum((y!=2)&(pred==2)));assert m['additional_misses']==int(sum((y==2)&(b==2)&(pred!=2)))
    write_json(OUT/'independent_audit.json',dict(passed=True,expert_training_sets_checked=225,whole_record_test_exclusion=True,each_expert_predicts_each_record_once_per_repeat=True,aggregates_recomputed=True,metrics_recomputed=True));print('Independent final audit passed')
if __name__=='__main__':main()
