import json
from pathlib import Path
import numpy as np,joblib
from ctg.data import write_json
from test_guarded_expert_rescue import rescue,meta_features
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/three_case_guarded_stack_20261028';CACHE=ROOT/'runs/expert_blend_repeated_20261028'
def main():
    b=np.array([[.1,.2,.7],[.7,.2,.1],[.1,.7,.2]])
    p,mask=rescue(b,np.array([0,1,1]),.9);assert p.argmax(1).tolist()==[2,0,2]
    p,mask=rescue(b,np.ones(3),1.01);assert np.array_equal(p.argmax(1),b.argmax(1))
    if not (OUT/'audit.json').exists():print('Decision invariants passed; final audit pending');return
    a=np.load(CACHE/'inputs.npz');ids=a['record_ids'];y=a['y'];index={int(r):i for i,r in enumerate(ids)};ss=json.loads((OUT/'split_audit.json').read_text(encoding='utf-8'));rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(ss)==25
    for row in ss:
        roles=[set(row[k]) for k in ['base_training_ids','meta_training_ids','calibration_ids','test_ids']];assert set.union(*roles)==set(ids);assert all(not roles[i]&roles[j] for i in range(4) for j in range(i))
        rep,k=row['repeat'],row['fold'];folder=OUT/f'repeat_{rep:02d}/fold_{k}';z=np.load(folder/'inner_outputs.npz');nm=len(z['meta_ids']);model=joblib.load(folder/'meta.joblib');cal=np.array([index[int(r)] for r in z['calibration_ids']]);features=meta_features(z['base_probabilities'],z['expert_probabilities']);cp=model.predict_proba(features[nm:])[:,1];assert np.allclose(cp,z['calibration_scores']);sel=json.loads((folder/'selection.json').read_text(encoding='utf-8'));_,prom=rescue(z['base_probabilities'][nm:],cp,sel['threshold']);assert not np.any(prom&(y[cal]!=2))
    for rep in range(1,6):
        o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');base=o['baseline36'].argmax(1)
        for name in ['guarded_rescue','fixed_rescue','protected_blend']:
            pred=o[name].argmax(1);assert np.array_equal(pred[base==2],base[base==2]);assert np.array_equal(pred[base==0],base[base==0]);m=rr[rep-1]['methods'][name];assert m['path_tp']==int(sum((y==2)&(pred==2)));assert m['path_fp']==int(sum((y!=2)&(pred==2)));assert m['additional_misses']==0
    write_json(OUT/'independent_audit.json',dict(passed=True,disjoint_roles_checked=25,calibration_zero_new_fp_recomputed=True,all_baseline_pathological_and_normal_predictions_preserved=True,test_metrics_recomputed=True));print('Independent final audit passed')
if __name__=='__main__':main()
