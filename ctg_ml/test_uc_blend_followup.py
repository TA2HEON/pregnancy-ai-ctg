import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from ctg.data import write_json,sha256
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/uc_blend_followup_20261104'
def main():
 OUT.mkdir(exist_ok=False);a=np.load(ROOT/'runs/uc_missing_20261104/features.npz');ids,y=a['record_ids'],a['y'];plans=[]
 for seed in [1117,1213,1301,1409,1511]:
  folds=[]
  for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,y),1):folds.append(dict(fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist()))
  plans.append(dict(split_seed=seed,folds=folds))
 write_json(OUT/'protocol.json',dict(plans=plans,primary='equal_blend',formula='Fixed50:50 probability mean, argmax. No retuning. Baseline and masked models both refitted on same new outer training partitions.',context='Five new split seeds for these methods, same previously explored CTU468 patients. Not independent patient validation.',source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'runs/uc_missing_20261104/features.npz']}))
 assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
 lookup={int(r):i for i,r in enumerate(ids)};results=[];maxdelta=0;spec=dict(family='tabicl',mode='hard');count=0
 with threadpool_limits(limits=8):
  for rep,plan in enumerate(plans,1):
   root=OUT/f'repeat_{rep:02d}';root.mkdir();pp={n:np.full((len(y),3),np.nan) for n in ['baseline36','uc_mask36']}
   for fd in plan['folds']:
    k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te)
    for name in pp:
     x=a[name];path=root/f'fold_{k}_{name}';m=fit(spec,x,y,np.eye(3)[y],tr,4000+k,path);p=predict(spec,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));pp[name][te]=p;del m;gc.collect();torch.cuda.empty_cache();count+=1
    print(f'Repeat {rep}/5 fold {k}/5 complete ({count}/50 contexts)',flush=True)
   pp['equal_blend']=(pp['baseline36']+pp['uc_mask36'])/2;rr={}
   for name,p in pp.items():
    assert np.isfinite(p).all();rr[name]=summarize(y,pp['baseline36'],p);rr[name]['path_fn']=int(sum((y==2)&(p.argmax(1)!=2)))
   results.append(dict(seed=plan['split_seed'],methods=rr));write_json(OUT/'results.json',results);np.savez_compressed(root/'oof.npz',record_ids=ids,**pp)
 assert maxdelta<1e-6 and not NETWORK_ATTEMPTS
 write_json(OUT/'audit.json',dict(passed=True,gpu=torch.cuda.get_device_name(0),contexts=count,reloaded=count,max_reload_difference=maxdelta,train_test_overlap=0,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
