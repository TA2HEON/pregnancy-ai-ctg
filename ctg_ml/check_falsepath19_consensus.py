"""Exploratory second-stage unanimous veto. No new fitting or threshold optimization."""
import json
import numpy as np
from retest_falsepath19 import ROOT,OUT,read,scores
from ctg.data import write_json,write_csv,sha256

SOURCES=['context46','specialist36','specialist46']
def veto(base,aux):
    p=base.argmax(1);downgrade=(p==2)&np.all(np.column_stack([aux[n] for n in SOURCES])<.5,axis=1);p[downgrade]=1;return p
def main():
    folder=OUT/'consensus';folder.mkdir(exist_ok=False)
    write_json(folder/'protocol.json',dict(rule='Downgrade baseline pathological to suspicious only if all three newly trained auxiliary sources have conditional pathological score < 0.5. Never promote; original normal gate unchanged.',sources=SOURCES,threshold=.5,primary='Enable per fold only if pooled inner predictions retain all baseline pathological TP and reduce FP; otherwise fallback to baseline',secondary='Fixed unanimous veto without inner enable guard',timing='Declared after first-stage outer results were inspected. Exploratory follow-up, NOT independent validation. No record-specific exceptions or threshold search.',source_hashes={str(p):sha256(p) for p in [OUT/'outer_scores.npz',OUT/'results.json']}))
    a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));flags=[]
    for k,plan in enumerate(protocol['outer_ids'],1):
        inner=np.load(OUT/f'fold_{k}'/'inner_oof.npz');dev=np.array([lookup[int(r)] for r in inner['record_ids']]);old=inner['base'].argmax(1);p=veto(inner['base'],inner);tp=(y[dev]==2)&(old==2);loss=int(sum(tp&(p!=2)));oldfp=int(sum((y[dev]!=2)&(old==2)));newfp=int(sum((y[dev]!=2)&(p==2)));enabled=loss==0 and newfp<oldfp
        flags.append(dict(fold=k,enabled=enabled,inner_lost_tp=loss,inner_old_fp=oldfp,inner_new_fp=newfp))
    write_json(folder/'selection_lock.json',dict(flags=flags,no_new_outer_consensus_computed_yet=True))
    outer=np.load(OUT/'outer_scores.npz');base=outer['baseline'];old=base.argmax(1);fixed=veto(base,outer);guarded=old.copy()
    for flag,plan in zip(flags,protocol['outer_ids']):
        te=np.array([lookup[r] for r in plan['test']])
        if flag['enabled']:guarded[te]=fixed[te]
    target=np.isin(ids,protocol['target_ids']);tp=(y==2)&(old==2);results={}
    for name,p in [('guarded_unanimous',guarded),('fixed_unanimous',fixed)]:
        assert np.array_equal(p==0,old==0) and np.all(p[old!=2]==old[old!=2])
        results[name]=scores(y,p)|dict(original19_corrected=int(sum(target&(p==1))),original30_path_lost=int(sum(tp&(p!=2))),lost_ids=ids[tp&(p!=2)].tolist(),corrected_ids=ids[target&(p==1)].tolist(),meets_observed_target=bool(np.all(p[tp]==2) and sum(target&(p==1))>0))
        write_csv(folder/f'{name}_predictions.csv',[dict(record_id=int(r),true_class=int(y[i]),original_prediction=int(old[i]),predicted_class=int(p[i])) for i,r in enumerate(ids)])
    write_json(folder/'results.json',results);print(json.dumps(dict(flags=flags,results=results),indent=2))
if __name__=='__main__':main()
