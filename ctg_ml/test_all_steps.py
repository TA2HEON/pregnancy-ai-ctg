"""Record-grouped all-step classification; variable-length whole Step3 features."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,zipfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.ndimage import median_filter
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from threadpoolctl import threadpool_limits
from ctg.data import read_record,annotation_votes,consensus,write_json,write_csv,sha256
from ctg.features import extract_features,runs
from ctg.audited_features import seconds,maxrun
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/all_steps_20261107';BASE=ROOT/'runs/consensus_repeated_splits_20261027'

def features(raw,names):
 f,u=raw.T;fm=np.isfinite(f)&(f>0)&(f<=250);um=np.isfinite(u)&(u>=0)&(u<=200)
 if not np.any(um&(u>0)):um[:]=False
 x=np.stack([np.where(fm,(f-140)/50,0),np.where(um,u/100,0),fm.astype(np.float32),um.astype(np.float32)]).astype(np.float32)
 base,bnames=extract_features(x);f,m=seconds(x);res=np.full(len(f),np.nan)
 for a,b in runs(m):
  if b-a>=21:res[a:b]=f[a:b]-median_filter(f[a:b],size=21,mode='nearest')
 ranges=[];medians=[];low=np.zeros(int(np.ceil(len(f)/60)),bool)
 for j,a in enumerate(range(0,len(f),60)):
  v=res[a:a+60];ok=np.isfinite(v)
  if ok.sum()>=48:
   spread=float(np.percentile(v[ok],95)-np.percentile(v[ok],5));ranges.append(spread);low[j]=spread<5
  mm=m[a:a+60]
  if mm.sum()>=48:medians.append((j,float(np.median(f[a:a+60][mm]))))
 mm=np.array(medians)
 temp=[float(np.median(ranges)) if ranges else np.nan,float(np.mean(np.array(ranges)<5)) if ranges else np.nan,maxrun(low),float(mm[:,1].min()) if len(mm) else np.nan,float(mm[:,1].max()) if len(mm) else np.nan,float(np.ptp(mm[:,1])) if len(mm) else np.nan,maxrun(m&(f<110)),maxrun(m&(f>160)),float(m.mean()),float(min(ranges)) if ranges else np.nan]
 return np.r_[base[[bnames.index(n) for n in names[:26]]],temp].astype(np.float32),float(fm.mean()),float(um.mean())

def metric(y,p):
 pred=p.argmax(1);return dict(n=len(y),class_counts=np.bincount(y,minlength=3).tolist(),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),path_fn=int(sum((y==2)&(pred!=2))),path_fp=int(sum((y!=2)&(pred==2))),confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist())

def main():
 OUT.mkdir(exist_ok=False);names=json.loads((ROOT/'runs/path33_audit_20261027/feature_names.json').read_text(encoding='utf-8'))['temporal36']
 old=np.load(ROOT/'runs/falsepath19_20261027/features.npz');origids=old['record_ids'];origlookup={int(r):i for i,r in enumerate(origids)}
 annot=ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv';vv={s:annotation_votes(annot,step=s) for s in [1,2,3]}
 zp=Path.home()/'Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip';z=zipfile.ZipFile(zp);rids=sorted(int(Path(n).stem) for n in z.namelist() if n.endswith('.hea') and Path(n).stem.isdigit());assert len(rids)==552
 manifests=[];xx=[];yy=[];rr=[];ss=[];dur=[]
 for rid in rids:
  raw,meta=read_record(z,rid);n=len(raw);pos=meta.get('Pos. II.st.',np.nan);end=n if pos==-1 else int(pos) if np.isfinite(pos) else -1
  for step in [1,2,3]:
   label,status=consensus(vv[step].get(rid,Counter()),'plurality',5);a,b=(end-14400,end-7200) if step==1 else (end-7200,end) if step==2 else (end,n)
   if step==3 and (pos<0 or n-end<1200):status='no_stage2_or_under5min'
   elif a<0 or b>n or b<=a:status='incomplete_or_invalid_window'
   row=dict(record_id=rid,step=step,label=label,status=status,start_sample=a,end_sample=b,boundary_source='record_end_convention' if pos==-1 else 'stage2_header',normal_votes=vv[step].get(rid,{}).get(1,0),suspicious_votes=vv[step].get(rid,{}).get(2,0),pathological_votes=vv[step].get(rid,{}).get(3,0))
   if status=='included':
    # Trim only trailing <1second to preserve 4Hz second aggregation; never stretch or pad.
    b-=((b-a)%4);row['end_sample']=b;vec,fq,uq=features(raw[a:b],names);row.update(fhr_valid_fraction=fq,uc_valid_fraction=uq,duration_minutes=(b-a)/240)
    if fq<.5 or uq<.5:row['status']='low_signal_coverage'
    else:
     if step==2:
      assert rid in origlookup;np.testing.assert_allclose(vec,old['temporal36'][origlookup[rid]],atol=0,rtol=0,equal_nan=True);assert label==old['y'][origlookup[rid]]
     xx.append(vec);yy.append(label);rr.append(rid);ss.append(step);dur.append((b-a)/240)
   manifests.append(row)
  if len(manifests)%150==0:print(f'Prepared {len(manifests)//3}/552 records',flush=True)
 x=np.array(xx);y=np.array(yy);ids=np.array(rr);steps=np.array(ss);duration=np.array(dur);assert set(ids[steps==2])==set(origids)
 x38=np.column_stack([x,duration,(steps==3).astype(float)]).astype(np.float32)
 summary={str(s):dict(n=int(sum(steps==s)),class_counts=np.bincount(y[steps==s],minlength=3).tolist(),duration_range=[float(duration[steps==s].min()),float(duration[steps==s].max())]) for s in [1,2,3]}
 summary.update(unique_records=len(set(ids)),total_windows=len(ids),status_counts=dict(Counter(r['status'] for r in manifests)))
 write_json(OUT/'dataset_summary.json',summary);write_csv(OUT/'manifest.csv',manifests);np.savez_compressed(OUT/'features.npz',record_ids=ids,steps=steps,y=y,duration=duration,temporal36=x,stage_duration38=x38);write_json(OUT/'feature_names.json',dict(temporal36=names,stage_duration38=names+['duration_minutes','is_stage2']))
 plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'][:3];plans_out=[]
 for plan in plans:
  mapping={rid:f['fold'] for f in plan['folds'] for rid in f['test_ids']};extra=sorted(set(ids)-set(mapping));rng=np.random.default_rng(plan['split_seed']+90000);rng.shuffle(extra)
  for j,rid in enumerate(extra):mapping[rid]=j%5+1
  plans_out.append(dict(seed=plan['split_seed'],folds=[dict(fold=k,train_records=sorted(int(r) for r in set(ids) if mapping[r]!=k),test_records=sorted(int(r) for r in set(ids) if mapping[r]==k)) for k in range(1,6)]))
 protocol=dict(plans=plans_out,primary='all_steps38',arms=['step2_only36','all_steps36','all_steps38'],label_policy='First reading per expert, >=5 valid experts, unique plurality. Each step own label. No copied labels.',windows='Full30min Step1/2. Step3 entire available second stage >=5min, trimmed trailing<1second only. No padding/interpolation. Existing FHR/UC >=50% numeric coverage policy retained; UC flatline mask not applied in this experiment.',features='36 existing features adapted to variable length; all original468 Step2 features exact-equality verified. Primary adds actual observed segment duration and stageII flag, never outcome/pH or future labels. Per-step classification, no preceding-window history fusion or onset-time detection.',splits='Original first3 seed Step2 folds retained; extra records assigned deterministically. All steps of a record remain together. Same-person identity across IDs cannot be independently guaranteed.',training='Each eligible window one training row; patients with more labeled steps contribute more rows. TabICL frozen pretrained weights,8 estimators; GPU context/preprocessor fitting, no gradient updates.',comparison='Step2-only arm fitted on original468 train folds and transferred to other held-out steps. Primary Step2 comparison on exactly468 same records. Overall accuracy is per-window not per-patient.',scope='Previously explored CTU internal evaluation, no clinical deployment validation.',source_hashes={str(p):sha256(p) for p in [Path(__file__),annot,ROOT/'runs/falsepath19_20261027/features.npz',BASE/'protocol.json']})
 write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');print('DATASET '+json.dumps(summary),flush=True)
 assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
 spec=dict(family='tabicl',mode='hard');results=[];audit=[];maxdelta=0;count=0
 with threadpool_limits(limits=8):
  for rep,plan in enumerate(plans_out,1):
   root=OUT/f'repeat_{rep:02d}';root.mkdir();pp={name:np.full((len(y),3),np.nan) for name in protocol['arms']}
   for fd in plan['folds']:
    k=fd['fold'];tr=np.flatnonzero(np.isin(ids,fd['train_records']));te=np.flatnonzero(np.isin(ids,fd['test_records']));assert not set(ids[tr])&set(ids[te])
    for name in pp:
     selected=tr[steps[tr]==2] if name=='step2_only36' else tr
     # Preserve original baseline context order for exact reproduction.
     if name=='step2_only36':selected=np.array(sorted(selected,key=lambda i:origlookup[int(ids[i])]))
     xx=x38 if name=='all_steps38' else x;path=root/f'fold_{k}_{name}';m=fit(spec,xx,y,np.eye(3)[y],selected,4000+k,path);p=predict(spec,m,xx[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,xx[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp[name][te]=p;del m;gc.collect();torch.cuda.empty_cache();count+=1
     audit.append(dict(repeat=rep,fold=k,arm=name,train_records=sorted(set(ids[selected].tolist())),test_records=sorted(set(ids[te].tolist())),train_rows=selected.tolist(),test_rows=te.tolist()))
    print(f'Repeat {rep}/3 fold {k}/5 complete ({count}/45 contexts)',flush=True)
   rr={}
   for name,p in pp.items():
    assert np.isfinite(p).all();rr[name]={'overall':metric(y,p),**{f'step{s}':metric(y[steps==s],p[steps==s]) for s in [1,2,3]}}
   cache=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');ix=np.array([np.flatnonzero((ids==rid)&(steps==2))[0] for rid in origids]);np.testing.assert_allclose(pp['step2_only36'][ix],cache['base'],atol=1e-5,rtol=1e-5)
   results.append(dict(seed=plan['seed'],methods=rr));np.savez_compressed(root/'oof.npz',record_ids=ids,steps=steps,y=y,**pp);write_json(OUT/'results.json',results)
 assert maxdelta<1e-6 and count==45 and not NETWORK_ATTEMPTS
 write_json(OUT/'split_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,gpu=torch.cuda.get_device_name(0),contexts=count,reloaded=count,max_reload_difference=maxdelta,baseline_step2_predictions_reproduced=True,record_overlap=0,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
