"""Fixed clinical-context and multiscale additions, matched repeated record splits."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,zipfile,shutil
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ctg.data import load_config,load_dataset,read_record,write_json,write_csv,sha256
from ctg.audited_features import seconds,runs
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/information_additions_20261027'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'
SCALES=[2,5,10,30,60,120]
def dynamics(x):
    f,m=seconds(x);blocks=[f[a:b] for a,b in runs(m)]
    rms=[]
    for lag in SCALES:
        diffs=[v[lag:]-v[:-lag] for v in blocks if len(v)>lag]
        rms.append(float(np.sqrt(np.mean(np.concatenate(diffs)**2))) if diffs else np.nan)
    vals=np.array(rms);ok=np.isfinite(vals)&(vals>0)
    slope=float(np.polyfit(np.log(np.array(SCALES)[ok]),np.log(vals[ok]),1)[0]) if ok.sum()>=3 else np.nan
    return rms+[slope]
def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False)
    d,_=load_dataset(load_config(ROOT/'config.json'));ids=d['record_ids'];y=d['y'];a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');np.testing.assert_array_equal(ids,a['record_ids']);base=a['temporal36'];lookup={int(r):i for i,r in enumerate(ids)}
    plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'][:5]
    fields=['Age','Gest. weeks','Gravidity','Parity']
    protocol=dict(plans=plans,priority=['clinical40','dynamics43','combined47'],clinical_fields=fields,dynamics='Within each contiguous observed 1-second FHR block: RMS increments at lags 2,5,10,30,60,120 seconds plus log-log slope. Never bridge missing data, no interpolation. Exploratory scale features, not a reproduction of published Hurst estimator.',selection='All 3 arms fixed before outer predictions; no tuning or winner-driven thresholds. Five matched repeated 5-fold splits, same seeds4000+fold as baseline. All arms reported. Reused cohort: exploratory, not independent validation.',goal='Lower pathological FP with zero additional misses of baseline true-positive records; also total FN and newly recovered cases.',metadata='Only four pre-existing maternal history fields; no delivery outcomes, stage durations, record IDs, annotation votes or delivery interventions as inputs.',literature=['https://people.ciirc.cvut.cz/~spilkjir/files/spilka_dissertation.pdf','https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136661'],source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'runs/falsepath19_20261027/features.npz',ROOT/'artifacts/step2_plurality/dataset.npz',BASE/'protocol.json']},gpu=torch.cuda.get_device_name(0))
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py')
    clinical=[]
    with zipfile.ZipFile(load_config(ROOT/'config.json')['zip_path']) as z:
        for rid in ids:
            _,meta=read_record(z,int(rid));clinical.append([meta.get(k,np.nan) for k in fields])
    clinical=np.array(clinical);clinical[clinical<0]=np.nan
    # Zero age or gestation is missing; zero parity/gravidity is preserved as recorded.
    clinical[:,:2]=np.where(clinical[:,:2]>0,clinical[:,:2],np.nan)
    dyn=np.array([dynamics(x) for x in d['x']]);features=dict(clinical40=np.column_stack([base,clinical]),dynamics43=np.column_stack([base,dyn]),combined47=np.column_stack([base,clinical,dyn]))
    np.savez_compressed(OUT/'features.npz',record_ids=ids,y=y,**features)
    write_json(OUT/'feature_audit.json',dict(clinical_missing=dict(zip(fields,np.isnan(clinical).sum(0).tolist())),clinical_min=np.nanmin(clinical,0).tolist(),clinical_max=np.nanmax(clinical,0).tolist(),dynamic_missing=np.isnan(dyn).sum(0).tolist(),dynamic_names=[f'increment_rms_{s}s' for s in SCALES]+['log_scale_slope']))
    assert np.allclose(dynamics(np.vstack([np.zeros((2,7200)),np.ones((2,7200))]))[:6],0)
    results=[];rows=[];audit=[];maxdelta=0
    spec=dict(family='tabicl',mode='hard')
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,old['record_ids']);pp={'baseline36':old['base'],**{n:np.full((len(y),3),np.nan) for n in features}}
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te);assert np.all(old['fold'][te]==k)
                for name,x in features.items():
                    path=root/f'fold_{k}_{name}';m=fit(spec,x,y,np.eye(3)[y],tr,4000+k,path);p=predict(spec,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp[name][te]=p;del m;gc.collect();torch.cuda.empty_cache()
                audit.append(dict(repeat=rep,fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist(),overlap=0));print(f'Repeat {rep}/5 fold {k}/5: three GPU contexts and reloads complete',flush=True)
            rr={}
            for name,p in pp.items():
                assert np.isfinite(p).all();rr[name]=summarize(y,pp['baseline36'],p)
                for i,r in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(r),method=name,true_class=int(y[i]),baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr);np.savez_compressed(root/'oof.npz',record_ids=ids,**pp);write_json(OUT/'results.json',results)
    assert maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=75,reloaded=75,max_reload_difference=maxdelta,train_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
