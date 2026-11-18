import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from ctg.audited_features import engineered
from ctg.morphology_detector import detect,self_test
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/detector_morphology_20261027/final_nonoverlap'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'

def prepare():
    OUT.mkdir(exist_ok=False);(OUT/'plots').mkdir()
    shutil.copy2(OUT.parent/'audit_selection.json',OUT/'audit_selection.json')
    shutil.copy2(OUT.parent/'synthetic_regression.json',OUT/'synthetic_regression.json')
    assert not (OUT/'protocol.json').exists()
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');np.testing.assert_array_equal(d['record_ids'],a['record_ids']);np.testing.assert_array_equal(d['y'],a['y'])
    plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'];sel=json.loads((OUT/'audit_selection.json').read_text(encoding='utf-8'))
    protocol=dict(plans=plans,arms=['old_detector48','revised_detector48'],primary='revised_detector48',baseline='Original temporal36, same record folds and4000+fold seed; cached probabilities. Original36 has NO event12 features. Old48 control appends original event12; revised48 appends matching12 summaries from repaired detector.',method='10-minute robust plateau reference;3-second median event signal;freeze reference per event;15-second onset with13seconds beyond15bpm;extend onset back up to90seconds until within5bpm;require10seconds sustained return within5bpm;missing/window-end recovery censored,600seconds unresolved shift/prolonged censored;exclude near-flat UC and use11-second median, width10..180s for contraction timing proxies. All cutoffs are research choices, NOT validated clinical implementation.',audit_selection=sel,selection='Fixed before new test predictions; no thresholds or feature selection using outer predictions. Ten repeated fivefold tests on previously explored cohort. Expert event boundaries unavailable; waveform audit is engineering review, not sensitivity/specificity validation of detector.',clinical_source='https://obgyn.onlinelibrary.wiley.com/doi/full/10.1016/j.ijgo.2015.06.020',tests=self_test(),source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'ctg/morphology_detector.py',ROOT/'ctg/audited_features.py',ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/falsepath19_20261027/features.npz',BASE/'protocol.json']})
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');shutil.copy2(ROOT/'ctg/morphology_detector.py',OUT/'detector_snapshot.py')
    old=[];new=[];rows=[];evrows=[];audit=[];selected=set(sel['selected_ids'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for i,(rid,x) in enumerate(zip(d['record_ids'],d['x'])):
        _,ov,od=engineered(x);nv,nd=detect(x);old.append(list(ov.values()));new.append(list(nv.values()))
        assert all(b['start']>=a['end'] for a,b in zip(nd['events'],nd['events'][1:])),int(rid)
        assert all(nd['m'][e['start']:e['end']].all() for e in nd['events']),int(rid)
        for e in nd['events']:evrows.append(dict(record_id=int(rid),**e))
        transient=0
        for aa,bb in od['episodes']:
            f,m,ref=od['f'],od['m'],od['ref'];nadir=aa+int(np.argmin(f[aa:bb]));hit=None
            for t in range(nadir,min(1800,bb+120)):
                if not m[t]:break
                if f[t]>=ref[aa]-5:hit=t;break
            if hit is not None and hit+10<=1800 and m[hit:hit+10].all() and np.any(f[hit:hit+10]<ref[aa]-5):transient+=1
        rows.append(dict(record_id=int(rid),**{'old_'+k:float(v) for k,v in ov.items()},**{'new_'+k:float(v) for k,v in nv.items()}))
        audit.append(dict(record_id=int(rid),old_events=len(od['episodes']),new_events=len(nd['events']),old_recovery_not_sustained10s=transient,new_right_censored=sum(e['right_censored'] for e in nd['events']),new_left_censored=sum(e['left_censored'] for e in nd['events']),uc_usable_seconds=int(nd['uc_usable'].sum()),uc_peaks=len(nd['uc_peaks'])))
        if int(rid) in selected:
            np.savez_compressed(OUT/'plots'/f'{rid}_detector_arrays.npz',f=nd['f'],mask=nd['m'],old_reference=od['ref'],new_reference=nd['ref'])
            fig,ax=plt.subplots(2,1,figsize=(16,6),sharex=True,gridspec_kw={'height_ratios':[3,1]});tt=np.arange(1800)/60
            ax[0].plot(tt,np.where(nd['m'],nd['f'],np.nan),color='#334155',lw=.6,label='Observed FHR');ax[0].plot(tt,od['ref'],color='#d97706',lw=1,label='Old reference');ax[0].plot(tt,nd['ref'],color='#2563eb',lw=1,label='Revised plateau reference')
            for aa,bb in od['episodes']:ax[0].axvspan(aa/60,bb/60,color='red',alpha=.12)
            for e in nd['events']:
                ax[0].plot([e['start']/60,e['end']/60],[e['reference']]*2,color='#15803d',lw=2);ax[0].axvspan(e['start']/60,e['end']/60,color='#2563eb',alpha=.09)
                if e['recovery'] is not None:ax[0].scatter(e['recovery']/60,nd['f'][e['recovery']],color='green',s=25)
                else:ax[0].axvline(e['end']/60,color='#64748b',ls=':',alpha=.6)
            ax[0].set_title(f'CTU {rid}: old cores(red), new intervals(blue); green=frozen event reference / sustained recovery; dotted=censored',fontsize=10);ax[0].set_ylabel('FHR bpm');ax[0].set_ylim(45,210);ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
            ax[1].plot(tt,np.where(nd['uc_mask'],nd['uc'],np.nan),lw=.7);pp=nd['uc_peaks'];ax[1].scatter(np.array(pp)/60,nd['uc'][pp],color='green',s=15);ax[1].set_xlabel('Minutes within labeled30min window');ax[1].set_ylabel('UC');ax[1].set_xlim(0,30);ax[1].grid(alpha=.2);fig.tight_layout();fig.savefig(OUT/'plots'/f'{rid}_comparison.png',dpi=120);plt.close(fig)
        if (i+1)%50==0:print(f'Detector feature audit {i+1}/468',flush=True)
    features=dict(old_detector48=np.column_stack([a['temporal36'],old]),revised_detector48=np.column_stack([a['temporal36'],new]));np.savez_compressed(OUT/'features.npz',record_ids=d['record_ids'],y=d['y'],**features);write_json(OUT/'feature_names.json',dict(old=list(ov),revised=list(nv)));write_csv(OUT/'feature_comparison.csv',rows);write_csv(OUT/'new_events.csv',evrows);write_csv(OUT/'all_record_detector_audit.csv',audit)

def train():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};features={n:a[n] for n in protocol['arms']};results=[];rows=[];audit=[];maxdelta=0;spec=dict(family='tabicl',mode='hard');uninspected=~np.isin(ids,protocol['audit_selection']['selected_ids'])
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(protocol['plans'],1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,old['record_ids']);pp={'baseline36':old['base'],**{n:np.full((len(y),3),np.nan) for n in features}}
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te);assert np.all(old['fold'][te]==k)
                for name,x in features.items():
                    path=root/f'fold_{k}_{name}';m=fit(spec,x,y,np.eye(3)[y],tr,4000+k,path);p=predict(spec,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp[name][te]=p;del m;gc.collect();torch.cuda.empty_cache()
                audit.append(dict(repeat=rep,fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist()));print(f'Repeat {rep}/10 fold {k}/5 complete',flush=True)
            rr={};sub={}
            for name,p in pp.items():
                assert np.isfinite(p).all();rr[name]=summarize(y,pp['baseline36'],p);sub[name]=summarize(y[uninspected],pp['baseline36'][uninspected],p[uninspected])
                for i,r in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(r),method=name,true_class=int(y[i]),baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr,not_visually_audited_460=sub));write_json(root/'results.json',rr);np.savez_compressed(root/'oof.npz',record_ids=ids,**pp);write_json(OUT/'results.json',results)
    assert maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=100,reloaded=100,max_reload_difference=maxdelta,train_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS,gpu=torch.cuda.get_device_name(0),all468_nonoverlapping_events=True,all468_no_missing_gap_crossing=True));print('COMPLETE',flush=True)
if __name__=='__main__':prepare();train()
