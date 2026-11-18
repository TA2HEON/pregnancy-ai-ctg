"""Fixed ordered segment features appended to temporal36; record-held-out GPU evaluation."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import median_filter
from threadpoolctl import threadpool_limits
from ctg.data import load_config,load_dataset,write_json,write_csv,sha256
from ctg.audited_features import seconds,runs,maxrun
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/segment_sequence_20261027'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'
CHANNELS=['median_fhr','residual_range','low_residual_fraction','below110_fraction','above160_fraction','valid_fraction']
def segment_features(x):
    f,m=seconds(x);res=np.full(1800,np.nan)
    for a,b in runs(m):
        if b-a>=21:res[a:b]=f[a:b]-median_filter(f[a:b],size=21,mode='nearest')
    minute=np.full((30,6),np.nan)
    for j in range(30):
        sl=slice(j*60,(j+1)*60);v=f[sl];ok=m[sl];r=res[sl];r=r[np.isfinite(r)];minute[j,5]=ok.mean()
        if ok.sum()>=48:minute[j,[0,3,4]]=[np.median(v[ok]),np.mean(v[ok]<110),np.mean(v[ok]>160)]
        if len(r)>=48:minute[j,1]=np.percentile(r,95)-np.percentile(r,5);minute[j,2]=float(minute[j,1]<5)
    blocks=np.full((6,6),np.nan)
    for j in range(6):
        for c in range(6):
            v=minute[j*5:(j+1)*5,c];ok=np.isfinite(v)
            if ok.sum()>=3:blocks[j,c]=np.mean(v[ok])
    compact=[];names=[]
    for c,key in enumerate(CHANNELS):
        v=blocks[:,c];ok=np.isfinite(v);adj=np.diff(v);adj=adj[np.isfinite(adj)]
        compact.extend([float(np.polyfit(np.flatnonzero(ok),v[ok],1)[0]) if ok.sum()>=3 else np.nan,v[-1]-v[0],float(adj[np.argmax(abs(adj))]) if len(adj) else np.nan]);names.extend([key+'_slope_per5min',key+'_last_minus_first',key+'_largest_signed_adjacent_change'])
    low=np.isfinite(minute[:,2])&(minute[:,2]==1)
    compact.extend([maxrun(low),int(np.sum(np.cumprod(low[::-1]))),np.isfinite(minute[:,1]).mean()]);names.extend(['low_residual_longest_minutes','low_residual_trailing_minutes','residual_minute_coverage'])
    return np.array(compact),blocks.ravel(),names,[f'block{j+1}_{c}' for j in range(6) for c in CHANNELS]
def self_test():
    x=np.zeros((4,7200));x[2:]=1
    c,b,_,_=segment_features(x);assert c[-3]==30 and c[-2]==30
    x[2,14*240:16*240]=0;c,b,_,_=segment_features(x);assert c[-3]==14 and c[-2]==14
    x[2]=1;x[0]=np.repeat(np.arange(6)*.1,1200);c,b,_,_=segment_features(x);assert np.isclose(c[0],5) and np.isclose(c[1],25)
    rev=x[:,::-1].copy();c2,b2,_,_=segment_features(rev);assert np.isclose(c2[0],-5) and np.isclose(c2[1],-25);assert not np.allclose(b,b2,equal_nan=True)
    return ['constant_signal','missing_breaks_persistence','known_block_trend','order_reversal']
def main():
    tests=self_test();assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);d,_=load_dataset(load_config(ROOT/'config.json'));ids=d['record_ids'];y=d['y'];a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');np.testing.assert_array_equal(ids,a['record_ids']);lookup={int(r):i for i,r in enumerate(ids)}
    plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans']
    protocol=dict(plans=plans,arms=['trajectory57','ordered72'],primary='trajectory57',method='Original36 +21 compact trajectory/persistence descriptors, or original36 +36 ordered six-channel five-minute block values. Fixed GPU TabICL. Ordered tabular representation, not a recurrent neural network. No separate labels assigned to subwindows.',features='1-second FHR with >=2/4 valid samples; minute summaries require48 valid seconds; residual removes21-second median within valid blocks only; 5-minute block requires3/5 usable minutes. Missing minutes break low-variability runs. No imputation across gaps. Thresholds are research proxies.',selection='All settings fixed before evaluation, ten matched repeated fivefold record splits. No outer-based tuning, feature selection, thresholds or winner ensemble.',goal='Reduce pathological FN and FP; additionally protect every baseline pathological true positive.',baseline='Exact matched cached temporal36 splits and classifier seeds4000+fold.',scope='Previously repeatedly explored CTU cohort; no independent validation or clinical performance claim.',tests=tests,gpu=torch.cuda.get_device_name(0),source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'runs/falsepath19_20261027/features.npz',ROOT/'artifacts/step2_plurality/dataset.npz',BASE/'protocol.json']})
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py')
    extracted=[segment_features(x) for x in d['x']];features=dict(trajectory57=np.column_stack([a['temporal36'],np.array([e[0] for e in extracted])]),ordered72=np.column_stack([a['temporal36'],np.array([e[1] for e in extracted])]))
    np.savez_compressed(OUT/'features.npz',record_ids=ids,y=y,**features);write_json(OUT/'feature_schema.json',dict(trajectory_additions=extracted[0][2],ordered_additions=extracted[0][3],missing_counts={n:np.isnan(v).sum(0).tolist() for n,v in features.items()}))
    results=[];rows=[];audit=[];maxdelta=0;spec=dict(family='tabicl',mode='hard')
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,old['record_ids']);pp={'baseline36':old['base'],**{n:np.full((len(y),3),np.nan) for n in features}}
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te);assert np.all(old['fold'][te]==k)
                for name,x in features.items():
                    path=root/f'fold_{k}_{name}';m=fit(spec,x,y,np.eye(3)[y],tr,4000+k,path);p=predict(spec,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp[name][te]=p;del m;gc.collect();torch.cuda.empty_cache()
                audit.append(dict(repeat=rep,fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist()));print(f'Repeat {rep}/10 fold {k}/5 complete',flush=True)
            rr={}
            for name,p in pp.items():
                assert np.isfinite(p).all();rr[name]=summarize(y,pp['baseline36'],p)
                for i,r in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(r),method=name,true_class=int(y[i]),baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr);np.savez_compressed(root/'oof.npz',record_ids=ids,**pp);write_json(OUT/'results.json',results)
    assert maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=100,reloaded=100,max_reload_difference=maxdelta,train_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
