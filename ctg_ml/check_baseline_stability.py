import json
from pathlib import Path
import numpy as np
from ctg.data import write_json
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/baseline_stability_20261029'
def main():
    a=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};v=np.array([np.bincount(r[r>=0],minlength=3) for r in a['expert_labels']]);good=3*v.max(1)>=2*v.sum(1);s=json.loads((OUT/'split_audit.json').read_text(encoding='utf-8'));r=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(s)==100 and len(r)==5
    for row in s:
        tr=set(row['outer_train_ids']);fit=set(row['fit_ids']);te=set(row['test_ids']);assert fit<=tr and not tr&te and tr|te==set(ids)
        if row['arm']=='agreement_context':assert fit=={rid for rid in tr if good[lookup[rid]]}
        elif row['arm']=='random_matched_context':assert row['class_counts']==next(v['class_counts'] for v in s if v['repeat']==row['repeat'] and v['fold']==row['fold'] and v['arm']=='agreement_context')
        else:assert fit==tr
    for rep in range(1,6):
        for arm in ['ensemble64','ensemble32','agreement_context','random_matched_context']:
            te=[rid for row in s if row['repeat']==rep and row['arm']==arm for rid in row['test_ids']];assert len(te)==468 and set(te)==set(ids)
        o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=o['baseline36'].argmax(1)
        for name,m in r[rep-1]['methods'].items():
            p=o[name].argmax(1);assert np.allclose(o[name].sum(1),1);assert m['path_tp']==int(sum((y==2)&(p==2)));assert m['path_fp']==int(sum((y!=2)&(p==2)));assert m['additional_misses']==int(sum((y==2)&(b==2)&(p!=2)))
    write_json(OUT/'independent_audit.json',dict(passed=True,contexts_checked=100,all468_evaluated_each_repeat=True,train_only_agreement_selection=True,random_control_class_counts_match=True,test_metrics_recomputed=True));print('Independent audit passed')
if __name__=='__main__':main()
