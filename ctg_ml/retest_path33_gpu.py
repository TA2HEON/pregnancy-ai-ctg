"""Prespecified ablation of trace-audited preprocessing and window features."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import json,gc,csv,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from ctg.features import extract_features
from ctg.audited_features import clean_isolated,engineered,self_test
from search_ctg_methods_gpu import fit,predict,reload,measures
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from train_threeclass_gpu import score3
from search_local_models import metrics
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/path33_audit_20261027'
SOURCE=ROOT/'runs/method_search_gpu_20261026'
VARIANTS=['base26','clean26','temporal36','events38','combined48']

def prepare():
    assert not (OUT/'protocol.json').exists()
    src=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'))
    write_json(OUT/'protocol.json',dict(variants=VARIANTS,primary='inner_selected',selection='Three fixed inner folds; maximum pooled Macro-F1 then minimum logloss. No pathological upweighting, no threshold tuning. Same seed 4000+fold for final full-development fit; 3000+10*fold+inner for inner fits.',outer_ids=src['outer_ids'],feature_names_base26=src['feature_names']['base26'],labels='Unchanged 468 original three-class plurality; binary majority evaluation excludes original two ties only',changes=dict(clean26='Mask isolated <=2s >25bpm deviations with stable surrounding samples; never interpolate',temporal36='Original26 +10 detrended local variability and sustained-duration summaries',events38='Original26 +12 partial-second-aware within-window event/recovery proxies; early five minutes included',combined48='Clean26 + temporal10 + event12'),alignment='Unchanged step2 interval; no outcome metadata, no out-of-window samples',limitations='Exploratory follow-up on previously inspected CTU errors, not independent confirmation. 33 target IDs used for audit and subgroup reporting only, never to customize features or train/test allocation.',source_hashes={str(p):sha256(p) for p in [SOURCE/'inputs.npz',ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'ctg/audited_features.py',Path(__file__)]}))
    write_json(OUT/'feature_unit_tests.json',self_test())
    a=np.load(SOURCE/'inputs.npz');d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');np.testing.assert_array_equal(a['record_ids'],d['record_ids'])
    base=a['base26'];names=src['feature_names']['base26'];fs={n:[] for n in VARIANTS};diagnostics=[];feature_names={}
    for i,x in enumerate(d['x']):
        clean,removed=clean_isolated(x);v,nn=extract_features(clean);cb=v[[nn.index(n) for n in names]]
        temporal,event,detail=engineered(x)
        if removed.any():ct,ce,_=engineered(clean)
        else:ct,ce=temporal,event
        values=dict(base26=base[i],clean26=cb,temporal36=np.r_[base[i],list(temporal.values())],events38=np.r_[base[i],list(event.values())],combined48=np.r_[cb,list(ct.values()),list(ce.values())])
        for n in fs:fs[n].append(values[n])
        diagnostics.append(dict(record_id=int(d['record_ids'][i]),isolated_removed_samples=int(removed.sum()),**temporal,**event))
        if (i+1)%40==0:print(f'Features audited {i+1}/468',flush=True)
    feature_names=dict(base26=names,clean26=names,temporal36=names+list(temporal),events38=names+list(event),combined48=names+list(temporal)+list(event))
    for n in fs:assert len(feature_names[n])==int(''.join(c for c in n if c.isdigit()))
    write_json(OUT/'feature_names.json',feature_names);write_csv(OUT/'engineered_features.csv',diagnostics)
    np.savez_compressed(OUT/'features.npz',record_ids=a['record_ids'],y=a['y'],binary_y=a['binary_y'],vote_targets=a['vote_targets'],**{n:np.array(v,dtype=np.float32) for n,v in fs.items()})
    write_json(OUT/'preparation_audit.json',dict(passed=True,features_sha256=sha256(OUT/'features.npz'),features_names_sha256=sha256(OUT/'feature_names.json'),unit_tests_passed=True,all468_retained=True))

def train():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];by=a['binary_y'];q=a['vote_targets'];lookup={int(r):i for i,r in enumerate(ids)}
    p={n:np.full((468,3),np.nan) for n in VARIANTS+['inner_selected']};choices=[];innerfits=0;reload_delta=0.
    with threadpool_limits(limits=8):
        # Freeze all five inner choices before evaluating any outer test record.
        for k,plan in enumerate(protocol['outer_ids'],1):
            folder=OUT/f'fold_{k}';folder.mkdir(exist_ok=False);(folder/'inner').mkdir();(folder/'final').mkdir()
            ip={n:np.full((468,3),np.nan) for n in VARIANTS};dev=np.array([lookup[r] for r in plan['development']]);test=np.array([lookup[r] for r in plan['test']]);assert not set(dev)&set(test)
            for j,s in enumerate(plan['inner'],1):
                tr=np.array([lookup[r] for r in s['train']]);va=np.array([lookup[r] for r in s['validation']]);assert not set(tr)&set(va) and set(tr)|set(va)==set(dev)
                for name in VARIANTS:
                    spec=dict(family='tabicl',feature=name,mode='hard',id=name);m=fit(spec,a[name],y,q,tr,3000+10*k+j,folder/'inner'/f'{name}_{j}');ip[name][va]=predict(spec,m,a[name][va]);del m;gc.collect();torch.cuda.empty_cache();innerfits+=1
                print(f'Inner fold {k}/5 part {j}/3 complete ({innerfits}/75)',flush=True)
            scores={n:measures(y[dev],ip[n][dev]) for n in VARIANTS};chosen=max(VARIANTS,key=lambda n:(scores[n]['macro_f1'],-scores[n]['logloss'],-VARIANTS.index(n)))
            choices.append(dict(fold=k,chosen=chosen,scores=scores));write_json(folder/'selection.json',choices[-1]);np.savez_compressed(folder/'inner_oof.npz',record_ids=ids[dev],**{n:ip[n][dev] for n in VARIANTS})
        write_json(OUT/'selection_lock.json',dict(choices=choices,locked_before_any_outer_prediction=True,features_sha256=sha256(OUT/'features.npz')))
        for k,plan in enumerate(protocol['outer_ids'],1):
            dev=np.array([lookup[r] for r in plan['development']]);te=np.array([lookup[r] for r in plan['test']]);folder=OUT/f'fold_{k}'/'final'
            for name in VARIANTS:
                spec=dict(family='tabicl',feature=name,mode='hard',id=name);m=fit(spec,a[name],y,q,dev,4000+k,folder/name);p[name][te]=predict(spec,m,a[name][te]);del m;gc.collect();torch.cuda.empty_cache()
                m=reload(spec,folder/name);pp=predict(spec,m,a[name][te]);reload_delta=max(reload_delta,float(abs(pp-p[name][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
            p['inner_selected'][te]=p[choices[k-1]['chosen']][te];print(f'Outer evaluation {k}/5 complete',flush=True)
    targets=json.loads((OUT/'audit.json').read_text(encoding='utf-8'))['target_ids'];tm=np.isin(ids,targets);results={}
    for name,pp in p.items():
        assert np.isfinite(pp).all();bp=pp[:,1:].sum(1);ok=by>=0;yp=pp.argmax(1)
        results[name]=dict(three_class=score3(y,pp),binary=metrics(by[ok],bp[ok],bp[ok]>=.5),original33_predictions=dict(normal=int(sum(yp[tm]==0)),suspicious=int(sum(yp[tm]==1)),pathological=int(sum(yp[tm]==2))))
        write_csv(OUT/f'{name}_predictions.csv',[dict(record_id=int(r),true_class=int(y[i]),predicted_class=int(yp[i]),p_normal=float(pp[i,0]),p_suspicious=float(pp[i,1]),p_pathological=float(pp[i,2])) for i,r in enumerate(ids)])
    with (ROOT/'runs/fixed_features_gpu_20261026/base26_predictions.csv').open(encoding='utf-8-sig') as f:old={int(r['record_id']):r for r in csv.DictReader(f)}
    oldp=np.array([[float(old[int(r)][n]) for n in ['p_normal','p_suspicious','p_pathological']] for r in ids]);control_delta=float(abs(oldp-p['base26']).max());assert control_delta<1e-6
    assert not NETWORK_ATTEMPTS and reload_delta<1e-6
    write_json(OUT/'results.json',results);write_json(OUT/'training_audit.json',dict(passed=True,gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),inner_fits=innerfits,final_fits=25,reloaded_models=25,reload_delta=reload_delta,baseline_probability_delta=control_delta,network_attempts=NETWORK_ATTEMPTS,selection_before_outer=True))
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    else:train()
