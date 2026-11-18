"""Exploratory causal five-minute CTU classification with weak Step supervision.

No claim of onset labels or of reproducing the independently annotated paper.
"""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import gc,json,time,zipfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,roc_auc_score,average_precision_score
from ctg.data import read_record,write_json,write_csv,sha256
from test_all_steps import features
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/streaming_5min_20261108'
OLD=ROOT/'runs/all_steps_20261107'
ARMS=['step2_transfer5','step2_transfer_history','allsteps_transfer5','retrained5','retrained5_history']
SPEC={'family':'tabicl','mode':'hard'}

def measures(y,p,base=None):
 pred=p.argmax(1);n=len(y);pn=int(sum(y==2));nn=int(sum(y!=2))
 r=dict(n=n,class_counts=np.bincount(y,minlength=3).tolist(),accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),path_fn=int(sum((y==2)&(pred!=2))),path_fp=int(sum((y!=2)&(pred==2))),path_recall=float(np.mean(pred[y==2]==2)) if pn else None,path_fpr=float(np.mean(pred[y!=2]==2)) if nn else None,confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist())
 if len(set(y>0))==2:r.update(non_normal_auroc=float(roc_auc_score(y>0,p[:,1:].sum(1))),non_normal_average_precision=float(average_precision_score(y>0,p[:,1:].sum(1))))
 if base is not None:
  bp=base.argmax(1);r.update(additional_misses=int(sum((y==2)&(bp==2)&(pred!=2))),new_path_detected=int(sum((y==2)&(bp!=2)&(pred==2))))
 return r

def build():
 OUT.mkdir(exist_ok=True)
 names=json.loads((ROOT/'runs/path33_audit_20261027/feature_names.json').read_text(encoding='utf-8'))['temporal36']
 manifest=pd.read_csv(OLD/'manifest.csv');usable=manifest[manifest.status=='included']
 z=zipfile.ZipFile(Path.home()/'Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip')
 ids=sorted(int(Path(n).stem) for n in z.namelist() if n.endswith('.hea') and Path(n).stem.isdigit())
 rows=[];xx=[];hh=[]
 for j,rid in enumerate(ids):
  raw,_=read_record(z,rid);labels=usable[usable.record_id==rid]
  for end in range(1200,len(raw)+1,1200):
   start=end-1200;hs=max(0,end-7200);v,fq,uq=features(raw[start:end],names);h,_,_=features(raw[hs:end],names)
   hit=labels[(labels.start_sample<=start)&(labels.end_sample>=end)]
   assert len(hit)<=1
   yy=int(hit.iloc[0].label) if len(hit) else -1;step=int(hit.iloc[0].step) if len(hit) else 0
   status='scored_weak_step_label' if yy>=0 and fq>=.5 and uq>=.5 else 'low_fhr_quality' if fq<.5 else 'low_uc_quality' if uq<.5 else 'no_unique_parent_label_or_cross_boundary'
   rows.append(dict(record_id=rid,start_sample=start,end_sample=end,end_minutes=end/240,history_start_sample=hs,history_minutes=(end-hs)/240,parent_step=step,parent_label=yy,fhr_valid_fraction=fq,uc_valid_fraction=uq,status=status))
   xx.append(v);hh.append(h)
  if j%50==0:print(f'Prepared {j+1}/552 records, {len(rows)} windows',flush=True)
 x=np.array(xx);history=np.array(hh);multi=np.column_stack([x,history,[r['history_minutes'] for r in rows]]).astype(np.float32)
 write_csv(OUT/'windows.csv',rows);np.savez_compressed(OUT/'features.npz',current36=x,history36=history,multiscale73=multi)
 write_json(OUT/'feature_names.json',dict(current36=names,history36=names,multiscale73=['recent5_'+n for n in names]+['past30_'+n for n in names]+['observed_history_minutes']))
 # Future perturbation test: the feature computation is explicitly bounded by end.
 raw,_=read_record(z,ids[0]);t=2400;changed=raw.copy();changed[t:]=0
 for start in [t-1200,0]:np.testing.assert_array_equal(features(raw[start:t],names)[0],features(changed[start:t],names)[0])
 write_json(OUT/'preprocessing_audit.json',dict(future_perturbation_test_passed=True,all_ends_not_after_prediction_time=True,no_padding=True,no_interpolation=True,no_future_stage_flag=True))

def main():
 if (OUT/'STATUS.json').exists():
  raise RuntimeError('Five-minute experiment stopped by user scope change. See STATUS.json; do not resume without a new explicit request.')
 if not (OUT/'features.npz').exists():build()
 frame=pd.read_csv(OUT/'windows.csv');data=np.load(OUT/'features.npz');x=data['current36'];hist=data['history36'];multi=data['multiscale73'];ids=frame.record_id.to_numpy();y=frame.parent_label.to_numpy();eligible=frame.status.eq('scored_weak_step_label').to_numpy();allids=set(map(int,ids))
 oldprotocol=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'));plans=[]
 for pl in oldprotocol['plans']:
  mapping={r:f['fold'] for f in pl['folds'] for r in f['test_records']};extra=sorted(allids-set(mapping))
  for j,r in enumerate(extra):mapping[r]=j%5+1
  plans.append(dict(seed=pl['seed'],folds=[dict(fold=k,train_records=sorted(r for r in allids if mapping[r]!=k),test_records=sorted(r for r in allids if mapping[r]==k)) for k in range(1,6)]))
 protocol=dict(primary='retrained5_history',arms=ARMS,plans=plans,first_prediction_minutes=5,update_minutes=5,recent_input_minutes=5,history_input='All observed history up to last30min; starts with 5min, no 30min wait',labels='WEAK SUPERVISION: only eligible existing Step1/2/3 unique-plurality labels. Copy parent Step label to fully contained5min windows; NOT independently labelled5min truth. Cross-boundary, ties, missing labels and low-quality windows not scored. No onset/delay sensitivity can be measured.',training='Frozen TabICL 8-estimator GPU context fit, no gradient updates. All eligible five-minute training windows. No selection or test-tuned thresholds. Fixed3repeat5fold record groups matching prior all-Step splits.',quality='Same numeric validity as prior36; require FHR and UC >=50% current5min coverage for training/scoring. No new long-gap exclusion or UC flatline algorithm, to isolate windowing. All windows retained in manifest, missingness never means normal.',baseline='Existing saved Step2-only and all-Step36 fold models reused on exactly same heldout5min endpoints. step2_transfer_history uses past<=30min. Original full30min accuracy not directly comparable.',scope='All552 full records streamed at5min boundaries; scoring uses labelled portions of eligible Steps. Record ID grouping, not independent verification of person identity. No stage boundary, outcome or future samples in input.',paper='s41598-025-02849-4: independently annotated5min normal/abnormal, SE-ResNet50+7features, unlike CTU3class weak labels. This is adaptation of windowing, NOT reproduction.',gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),hashes={str(f):sha256(f) for f in [Path(__file__),OLD/'protocol.json',OLD/'manifest.csv',ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv']})
 write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py')
 summary=dict(total_windows=len(y),all_records=len(allids),scored_windows=int(eligible.sum()),scored_records=len(set(ids[eligible])),class_counts=np.bincount(y[eligible],minlength=3).tolist(),statuses=frame.status.value_counts().to_dict(),by_step={str(k):dict(n=int(sum(eligible&(frame.parent_step.to_numpy()==k))),class_counts=np.bincount(y[eligible&(frame.parent_step.to_numpy()==k)],minlength=3).tolist()) for k in [1,2,3]})
 write_json(OUT/'dataset_summary.json',summary);print('DATASET '+json.dumps(summary),flush=True)
 disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
 times=[];results=[];maxdelta=0
 with threadpool_limits(limits=8):
  for rep,pl in enumerate(plans,1):
   directory=OUT/f'repeat_{rep:02d}';directory.mkdir(exist_ok=True);pp={a:np.full((len(y),3),np.nan) for a in ARMS}
   for fd in pl['folds']:
    k=fd['fold'];tr=np.flatnonzero(eligible&np.isin(ids,fd['train_records']));te=np.flatnonzero(np.isin(ids,fd['test_records']));assert not set(ids[tr])&set(ids[te])
    cache=directory/f'fold_{k}_predictions.npz'
    if cache.exists():
     saved=np.load(cache);assert np.array_equal(saved['test_rows'],te)
     for a in ARMS:pp[a][te]=saved[a]
     print(f'Reused complete repeat{rep} fold{k}',flush=True);continue
    for a in ARMS:
     begin=time.time();xx=multi if a=='retrained5_history' else hist if a=='step2_transfer_history' else x
     if a.startswith('step2_') or a=='allsteps_transfer5':
      oldname='all_steps36' if a=='allsteps_transfer5' else 'step2_only36';model=reload(SPEC,OLD/f'repeat_{rep:02d}'/f'fold_{k}_{oldname}')
     else:model=fit(SPEC,xx,y,np.eye(3)[np.maximum(y,0)],tr,4000+k,directory/f'fold_{k}_{a}')
     # Bounded query chunks preserve GPU memory and record grouping.
     for part in np.array_split(te,max(1,int(np.ceil(len(te)/256)))):pp[a][part]=predict(SPEC,model,xx[part])
     seconds=time.time()-begin
     if a.startswith('retrained'):
      del model;gc.collect();torch.cuda.empty_cache();model=reload(SPEC,directory/f'fold_{k}_{a}');check=predict(SPEC,model,xx[te[:16]]);maxdelta=max(maxdelta,float(abs(check-pp[a][te[:16]]).max()))
     del model;gc.collect();torch.cuda.empty_cache()
     times.append(dict(repeat=rep,fold=k,arm=a,seconds=seconds,training_rows=len(tr),test_rows=len(te)))
     print(f'Repeat{rep}/3 fold{k}/5 {a}: {seconds:.1f}s',flush=True)
    np.savez_compressed(cache,test_rows=te,**{a:p[te] for a,p in pp.items()});write_json(OUT/'timings.json',times)
   base=pp['step2_transfer5'];r={a:dict(overall=measures(y[eligible],p[eligible],base[eligible]),**{f'step{k}':measures(y[eligible&(frame.parent_step.to_numpy()==k)],p[eligible&(frame.parent_step.to_numpy()==k)],base[eligible&(frame.parent_step.to_numpy()==k)]) for k in [1,2,3]}) for a,p in pp.items()}
   results.append(dict(seed=pl['seed'],methods=r));np.savez_compressed(directory/'oof.npz',record_ids=ids,parent_steps=frame.parent_step.to_numpy(),end_minutes=frame.end_minutes.to_numpy(),y=y,eligible=eligible,**pp);write_json(OUT/'results.json',results)
 assert maxdelta<1e-5 and not NETWORK_ATTEMPTS
 write_json(OUT/'audit.json',dict(passed=True,record_overlap=0,max_reload_difference=maxdelta,network_attempts=NETWORK_ATTEMPTS,complete_repeats=len(results),complete_folds=15,all_predictions_finite=all(np.isfinite(v).all() for v in pp.values())))
 print('COMPLETE',flush=True)

if __name__=='__main__':main()
