"""Retest suspect/pathological boundary with nested sensitivity-preserving selection."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import sys,json,csv,gc
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,f1_score
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from ctg.data import write_json,write_csv,sha256
from ctg.context_features import contextual,self_test
from evaluate_tabicl_local import model,disable_network,NETWORK_ATTEMPTS
from search_ctg_methods_gpu import fit,predict,reload
ROOT=Path(__file__).resolve().parent
PREV=ROOT/'runs/path33_audit_20261027'
OUT=ROOT/'runs/falsepath19_20261027'
SOURCES=['base26','events38','combined48','context46','specialist36','specialist46']

def read(p):
    with p.open(encoding='utf-8-sig') as f:return {int(r['record_id']):r for r in csv.DictReader(f)}
def conditional(p):return p[:,2]/np.maximum(p[:,1:].sum(1),1e-12)
def decision(base,ss,spec):
    yp=base.argmax(1);q=conditional(base);review=yp!=0
    if spec['type']=='baseline':return yp
    s=ss[spec['source']]
    if spec['type']=='blend':
        z=(1-spec['weight'])*q+spec['weight']*s;yp[review]=1+(z[review]>=spec['threshold'])
    else:
        # Separate conservative veto and promotion bands; normal gate unchanged.
        demote=(yp==2)&(s<spec['veto']);promote=(yp==1)&(s>=spec['promote']);yp[demote]=1;yp[promote]=2
    return yp
def candidates():
    opts=[dict(type='baseline')]
    for source in SOURCES:
        for weight in [.25,.5,.75,1.]:
            for threshold in [.35,.4,.45,.5,.55,.6,.65]:opts.append(dict(type='blend',source=source,weight=weight,threshold=threshold))
        for veto in [.15,.25,.35]:
            for promote in [.75,.9,1.01]:opts.append(dict(type='veto_promote',source=source,veto=veto,promote=promote))
    return opts
def scores(y,p):
    pr,re,f,s=precision_recall_fscore_support(y,p,labels=[0,1,2],zero_division=0)
    return dict(correct=int(sum(y==p)),accuracy=float(np.mean(y==p)),macro_f1=float(f1_score(y,p,average='macro')),path_tp=int(sum((y==2)&(p==2))),path_fp=int(sum((y!=2)&(p==2))),path_to_normal=int(sum((y==2)&(p==0))),path_precision=float(pr[2]),path_recall=float(re[2]),confusion_matrix=confusion_matrix(y,p,labels=[0,1,2]).tolist())

def prepare():
    OUT.mkdir(exist_ok=False);src=json.loads((PREV/'protocol.json').read_text(encoding='utf-8'));a=np.load(PREV/'features.npz');ids=a['record_ids'];y=a['y'];pp=read(PREV/'temporal36_predictions.csv');ar=read(PREV/'all_record_audit.csv');ef=read(PREV/'engineered_features.csv')
    target=[int(r) for r,t in zip(ids,y) if t==1 and int(pp[int(r)]['predicted_class'])==2];assert len(target)==19
    paths=[PREV/'features.npz',PREV/'temporal36_predictions.csv',ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'ctg/context_features.py',Path(__file__)]
    write_json(OUT/'protocol.json',dict(target_ids=target,outer_ids=src['outer_ids'],candidates=candidates(),primary='strict_retention',secondary='count_retention',training='Three variants: context46 multiclass; specialist36 and specialist46 trained on suspicious/pathological training records only, hard labels. TabICL pretrained frozen GPU context learning.',gate='Original temporal36 argmax normal gate is fixed. Only suspicious/pathological boundary changes. Original binary probability sum is kept unchanged and is not a new binary classifier.',selection='Use pooled threefold inner OOF. Strict: retain EVERY previously detected pathological inner record and do not reduce total TP. Secondary: total TP >= baseline only. Minimize pathological FP, then maximize TP, then Macro-F1, then minimize changed predictions, then prefer earlier candidate. Baseline fallback included. All five choices lock before new outer predictions.',fixed_tracks=['baseline','context46_boundary','specialist36_boundary','specialist46_boundary'],constraints='No records or labels removed; no test-target-specific exceptions. 19 IDs only for diagnostic subgroup reporting.',limitations='Exploratory repeated CTU evaluation; inner retention is NOT a guarantee of outer retention. Source models cached from prior matched splits. Context features use only the labeled window.',source_hashes={str(p):sha256(p) for p in paths}))
    write_json(OUT/'unit_tests.json',self_test())
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');np.testing.assert_array_equal(d['record_ids'],ids);extra=[]
    for i,x in enumerate(d['x']):
        f=contextual(x);extra.append(list(f.values()))
        if (i+1)%60==0:print(f'Context feature extraction {i+1}/468',flush=True)
    names=json.loads((PREV/'feature_names.json').read_text(encoding='utf-8'))['temporal36']+list(f);assert len(names)==46
    np.savez_compressed(OUT/'features.npz',record_ids=ids,y=y,vote_targets=a['vote_targets'],binary_y=a['binary_y'],temporal36=a['temporal36'],context46=np.column_stack([a['temporal36'],extra]).astype(np.float32))
    write_json(OUT/'feature_names.json',names);extra=np.array(extra)
    rr=[]
    for i,r in enumerate(ids):
        r=int(r);group='false_path19' if r in target else ('true_path30' if y[i]==2 and int(pp[r]['predicted_class'])==2 else 'other')
        rr.append(dict(record_id=r,group=group,true_class=int(y[i]),original_prediction=int(pp[r]['predicted_class']),**{k:ar[r][k] for k in ['normal_votes','suspicious_votes','pathological_votes','fhr_valid_fraction','longest_invalid_seconds','start_min','end_min','boundary_source']},**{k:ef[r][k] for k in ['residual_minute_range_median','residual_minute_low_fraction','v2_event_seconds','v2_event_max_seconds','low110_longest_seconds']},**{k:float(v) if np.isfinite(v) else None for k,v in zip(list(f),extra[i])}))
    write_csv(OUT/'record_audit.csv',rr);write_csv(OUT/'target19_audit.csv',[r for r in rr if r['record_id'] in target])
    summary={}
    for group in ['false_path19','true_path30']:
        rows=[r for r in rr if r['group']==group];summary[group]=dict(n=len(rows),median={k:float(np.nanmedian([float(r[k]) if r[k] not in [None,''] else np.nan for r in rows])) for k in ['fhr_valid_fraction','residual_minute_range_median','residual_minute_low_fraction','v2_event_max_seconds','low110_longest_seconds',*list(f)]},zero_path_votes=sum(int(r['pathological_votes'])==0 for r in rows))
    write_json(OUT/'group_summary.json',summary);write_json(OUT/'preparation_lock.json',dict(features_sha256=sha256(OUT/'features.npz'),protocol_sha256=sha256(OUT/'protocol.json')))
    print(json.dumps(summary,indent=2))

def train_one(name,a,tr,query,seed,path):
    y=a['y']
    if name=='context46':
        spec=dict(family='tabicl',feature=name,mode='hard',id=name);m=fit(spec,a[name],y,a['vote_targets'],tr,seed,path);pp=predict(spec,m,a[name][query]);del m;gc.collect();torch.cuda.empty_cache()
        return conditional(pp)
    feature='temporal36' if name=='specialist36' else 'context46';selected=tr[y[tr]>0];assert len(selected)>0 and set(y[selected])=={1,2}
    m=model(seed);m.set_params(device='cuda:0');m.fit(a[feature][selected],y[selected]-1);assert m.classes_.tolist()==[0,1]
    m.save(path.with_suffix('.pkl'),save_model_weights=False,save_training_data=True,save_kv_cache=False)
    write_json(path.with_suffix('.json'),dict(device='cuda:0',training_ids=a['record_ids'][selected].tolist(),seed=seed,feature=feature,classes=['suspicious','pathological']))
    pp=m.predict_proba(a[feature][query])[:,1];del m;gc.collect();torch.cuda.empty_cache();return pp

def train():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));a=np.load(OUT/'features.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};opts=protocol['candidates'];choices=[];innercount=0
    with threadpool_limits(limits=8):
        for k,plan in enumerate(protocol['outer_ids'],1):
            folder=OUT/f'fold_{k}';folder.mkdir(exist_ok=False);(folder/'inner').mkdir();(folder/'final').mkdir();dev=np.array([lookup[r] for r in plan['development']]);te=np.array([lookup[r] for r in plan['test']]);assert not set(dev)&set(te)
            cached=np.load(PREV/f'fold_{k}'/'inner_oof.npz');np.testing.assert_array_equal(cached['record_ids'],ids[dev]);base=cached['temporal36'];inner={n:np.full(468,np.nan) for n in ['context46','specialist36','specialist46']}
            for j,split in enumerate(plan['inner'],1):
                tr=np.array([lookup[r] for r in split['train']]);va=np.array([lookup[r] for r in split['validation']]);assert not set(tr)&set(va) and set(tr)|set(va)==set(dev)
                for name in inner:inner[name][va]=train_one(name,a,tr,va,3000+10*k+j,folder/'inner'/f'{name}_{j}');innercount+=1
                print(f'Inner {k}/5, part {j}/3 ({innercount}/45 new fits)',flush=True)
            ss={n:conditional(cached[n]) for n in ['base26','events38','combined48']}|{n:p[dev] for n,p in inner.items()};assert all(np.isfinite(p).all() for p in ss.values());yp=base.argmax(1);tp=(y[dev]==2)&(yp==2);records=[];strict=[];count=[]
            for i,spec in enumerate(opts):
                pred=decision(base,ss,spec);m=scores(y[dev],pred);lost=int(sum(tp&(pred!=2)));changed=int(sum(yp!=pred));valid=m['path_tp']>=int(tp.sum())
                records.append(dict(candidate=i,**m,lost_baseline_tp=lost,changed=changed,strict_eligible=valid and lost==0,count_eligible=valid))
                key=(m['path_fp'],-m['path_tp'],-m['macro_f1'],changed,i)
                if valid:count.append((key,i))
                if valid and lost==0:strict.append((key,i))
            si=min(strict)[1];ci=min(count)[1];choice=dict(fold=k,strict_index=si,count_index=ci,strict=opts[si],count=opts[ci],strict_inner=records[si],count_inner=records[ci],baseline_inner=records[0]);choices.append(choice)
            write_json(folder/'selection.json',choice);write_json(folder/'candidate_scores.json',records);np.savez_compressed(folder/'inner_oof.npz',record_ids=ids[dev],base=base,**ss)
        write_json(OUT/'selection_lock.json',dict(choices=choices,locked_before_new_outer_predictions=True))
        old=read(PREV/'temporal36_predictions.csv');base=np.array([[float(old[int(r)][n]) for n in ['p_normal','p_suspicious','p_pathological']] for r in ids]);byp=base.argmax(1);outputs={n:np.full(468,-1) for n in ['strict_retention','count_retention','context46_boundary','specialist36_boundary','specialist46_boundary']};outputs['baseline']=byp;reload_delta=0.;ssall={n:np.full(468,np.nan) for n in SOURCES}
        for name in ['base26','events38','combined48']:
            pp=read(PREV/f'{name}_predictions.csv');ssall[name]=conditional(np.array([[float(pp[int(r)][n]) for n in ['p_normal','p_suspicious','p_pathological']] for r in ids]))
        for k,plan in enumerate(protocol['outer_ids'],1):
            dev=np.array([lookup[r] for r in plan['development']]);te=np.array([lookup[r] for r in plan['test']]);folder=OUT/f'fold_{k}'/'final'
            for name in ['context46','specialist36','specialist46']:
                path=folder/name;ssall[name][te]=train_one(name,a,dev,te,4000+k,path)
                m=TabICLClassifier.load(path.with_suffix('.pkl'),device='cuda:0');feature='temporal36' if name=='specialist36' else 'context46';pp=m.predict_proba(a[feature][te]);pp=conditional(pp) if name=='context46' else pp[:,1];reload_delta=max(reload_delta,float(abs(pp-ssall[name][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
            ss={n:p[te] for n,p in ssall.items()};choice=choices[k-1]
            outputs['strict_retention'][te]=decision(base[te],ss,choice['strict']);outputs['count_retention'][te]=decision(base[te],ss,choice['count'])
            for name in ['context46','specialist36','specialist46']:outputs[name+'_boundary'][te]=decision(base[te],ss,dict(type='blend',source=name,weight=1.,threshold=.5))
            print(f'Outer evaluation {k}/5 complete',flush=True)
    target=np.isin(ids,protocol['target_ids']);btp=(y==2)&(byp==2);results={};assert btp.sum()==30
    for name,p in outputs.items():
        assert np.all(p>=0) and np.array_equal(p==0,byp==0)
        results[name]=scores(y,p)|dict(original19_corrected=int(sum(target&(p==1))),original19_remaining=int(sum(target&(p==2))),original30_path_retained=int(sum(btp&(p==2))),original30_path_lost=int(sum(btp&(p!=2))),new_path_detected=int(sum((y==2)&(byp!=2)&(p==2))),new_path_fp=int(sum((y!=2)&(byp!=2)&(p==2))),lost_ids=ids[btp&(p!=2)].tolist(),corrected19_ids=ids[target&(p==1)].tolist())
        write_csv(OUT/f'{name}_predictions.csv',[dict(record_id=int(r),true_class=int(y[i]),original_prediction=int(byp[i]),predicted_class=int(p[i]),original_binary_score=float(base[i,1:].sum())) for i,r in enumerate(ids)])
    np.savez_compressed(OUT/'outer_scores.npz',record_ids=ids,baseline=base,**ssall);write_json(OUT/'results.json',results)
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h,p
    assert reload_delta<1e-6 and not NETWORK_ATTEMPTS
    write_json(OUT/'training_audit.json',dict(passed=True,gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),inner_fits=innercount,final_fits=15,final_reload_delta=reload_delta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,selection_locked=True,normal_gate_unchanged_all_tracks=True,warning='Binary score intentionally retained; no claim of improved binary accuracy.'))
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    else:train()
