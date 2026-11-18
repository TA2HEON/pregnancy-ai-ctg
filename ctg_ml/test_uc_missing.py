"""Fixed >=300s constant UC mask; matched repeated OOF evaluation."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ctg.features import extract_features
from ctg.data import write_json,write_csv,sha256
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/uc_missing_20261104'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'

def mask_flat(x):
    z=x.copy();u=np.round(x[1]*100,4);m=x[3]>.5
    edges=np.flatnonzero(np.r_[True,(u[1:]!=u[:-1])|(m[1:]!=m[:-1]),True])
    removed=np.zeros(len(u),bool);events=[]
    for a,b in zip(edges[:-1],edges[1:]):
        if m[a] and b-a>=1200:
            removed[a:b]=True;events.append(dict(start_seconds=float(a/4),end_seconds=float(b/4),value=float(u[a])))
    z[1,removed]=0;z[3,removed]=0
    return z,removed,events

def tests():
    x=np.zeros((4,7200),np.float32);x[2:]=1
    z,m,_=mask_flat(x);assert m.all() and not z[3].any()
    x[1]=np.arange(7200)/10000;x[1,100:1300]=.01
    z,m,_=mask_flat(x);assert m.sum()==1200 and m[100:1300].all();assert np.array_equal(z[[0,2]],x[[0,2]])
    x[1]=np.arange(7200)/10000;x[1,100:1299]=.01
    assert not mask_flat(x)[1].any()
    x[1]=.01;x[3,3000:3004]=0
    z,m,_=mask_flat(x);assert not m[3000:3004].any() and not z[3].any()
    return ['whole_constant_mask','exact300s_boundary','short_flat_preserved','existing_gap_preserved','FHR_unchanged']

def group_metrics(y,p,g):
    pred=p.argmax(1);n=int(g.sum());pa=g&(y==2);non=g&(y!=2)
    return dict(n=n,class_counts=np.bincount(y[g],minlength=3).tolist(),errors=int(sum(g&(pred!=y))),error_rate=float(np.mean(pred[g]!=y[g])),path_fn=int(sum(pa&(pred!=2))),path_fn_rate=float(np.mean(pred[pa]!=2)) if pa.any() else None,path_fp=int(sum(non&(pred==2))),path_fp_rate=float(np.mean(pred[non]==2)) if non.any() else None,class_error_rates=[float(np.mean(pred[g&(y==c)]!=c)) if (g&(y==c)).any() else None for c in range(3)])

def main():
    checks=tests();OUT.mkdir(exist_ok=True);assert not list(OUT.iterdir()),'Output must be empty'
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');a=np.load(ROOT/'runs/falsepath19_20261027/features.npz')
    ids,y=d['record_ids'],d['y'];np.testing.assert_array_equal(ids,a['record_ids']);original=a['temporal36'];fixed=original.copy()
    names=json.loads((ROOT/'runs/path33_audit_20261027/feature_names.json').read_text())['temporal36']
    ucix=[i for i,n in enumerate(names) if n.startswith('uc_') or n.startswith('fhr_uc_')]
    details=[];events=[];group=[]
    for i,x in enumerate(d['x']):
        before,fn=extract_features(x)
        np.testing.assert_allclose(before[[fn.index(n) for n in names[:26]]],original[i,:26],rtol=0,atol=0,equal_nan=True)
        z,removed,ev=mask_flat(x);after,_=extract_features(z)
        if not z[3].any():after[fn.index('uc_peak_count_proxy')]=np.nan
        for j in ucix:fixed[i,j]=after[fn.index(names[j])]
        group.append(bool(removed.any()));details.append(dict(record_id=int(ids[i]),label=int(y[i]),flagged=bool(removed.any()),removed_seconds=float(removed.sum()/4),old_valid_fraction=float(x[3].mean()),new_valid_fraction=float(z[3].mean())))
        events.extend(dict(record_id=int(ids[i]),**e) for e in ev)
    group=np.array(group);assert group.sum()==129
    np.testing.assert_allclose(fixed[:,[i for i in range(36) if i not in ucix]],original[:,[i for i in range(36) if i not in ucix]],rtol=0,atol=0,equal_nan=True)
    np.testing.assert_allclose(fixed[~group],original[~group],rtol=0,atol=0,equal_nan=True)
    assert sum(r['new_valid_fraction']==0 for r in details)==4
    plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'];lookup={int(r):i for i,r in enumerate(ids)}
    protocol=dict(plans=plans,primary='uc_mask36',rules='Before labels/predictions: any contiguous valid UC run with identical stored value (physical unit rounded4 decimals) lasting >=300seconds is masked in full. Existing invalid samples stay invalid. No interpolation or smoothing. Full record retained, no changes to FHR or labels. Same rule in train and test.',features='Same36 columns: recompute13 UC-related columns; preserve23 FHR-only columns. UC peak count NaN rather than0 if no usable UC. Other undefined summaries/correlations NaN. TabICL training-only preprocessors handle NaN; no dataset-wide imputation.',threshold='Fixed300seconds from previous129-record audit, no thresholds tuned on test outcomes.',learning='Frozen pretrained TabICL weights,8 estimators, training context and preprocessors fitted; no gradient update.',scope='10 matched repeated5fold splits, all468 evaluated each repeat. Repeatedly explored internal CTU cohort, not independent clinical validation.129 flagged recordings are flat-signal suspects, not confirmed sensor failures.',tests=checks,source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/falsepath19_20261027/features.npz',BASE/'protocol.json']})
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');write_csv(OUT/'mask_records.csv',details);write_csv(OUT/'masked_intervals.csv',events)
    np.savez_compressed(OUT/'features.npz',record_ids=ids,y=y,baseline36=original,uc_mask36=fixed,flagged=group);write_json(OUT/'feature_names.json',names)
    groups=[]
    for rep in range(1,11):
        c=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,c['record_ids'])
        groups.append(dict(repeat=rep,flagged=group_metrics(y,c['base'],group),other=group_metrics(y,c['base'],~group)))
    write_json(OUT/'baseline_group_analysis.json',groups)
    print('GROUP_ANALYSIS '+json.dumps(groups[0]),flush=True)
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    results=[];rows=[];audit=[];maxdelta=0;spec=dict(family='tabicl',mode='hard')
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');pp={'baseline36':old['base'],'uc_mask36':np.full((len(y),3),np.nan)}
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te);assert np.all(old['fold'][te]==k)
                path=root/f'fold_{k}_uc_mask36';m=fit(spec,fixed,y,np.eye(3)[y],tr,4000+k,path);p=predict(spec,m,fixed[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,fixed[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp['uc_mask36'][te]=p;del m;gc.collect();torch.cuda.empty_cache()
                audit.append(dict(repeat=rep,fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist()));print(f'Repeat {rep}/10 fold {k}/5 complete',flush=True)
            rr={};gg={}
            for name,p in pp.items():
                assert np.isfinite(p).all();rr[name]=summarize(y,pp['baseline36'],p);gg[name]=dict(flagged=group_metrics(y,p,group),other=group_metrics(y,p,~group))
                for i,r in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(r),flagged=bool(group[i]),method=name,true_class=int(y[i]),baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr,groups=gg));np.savez_compressed(root/'oof.npz',record_ids=ids,**pp);write_json(OUT/'results.json',results)
    assert maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,gpu=torch.cuda.get_device_name(0),gpu_contexts=50,reloaded=50,max_reload_difference=maxdelta,train_test_overlap=0,unchanged_nonUC_features=True,unchanged_unflagged_inputs=True,flagged_records=int(group.sum()),fully_masked_records=4,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
