"""Ten predeclared repeated stratified CV runs of the fixed unanimous-veto rule."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import json,gc,shutil
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from ctg.data import write_json,write_csv,sha256
from retest_falsepath19 import train_one,scores,conditional
from search_ctg_methods_gpu import fit,predict
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/consensus_repeated_splits_20261027'
SOURCE=ROOT/'runs/falsepath19_20261027/features.npz'
SEEDS=[101,211,307,401,503,601,701,809,907,1009]
AUX=['context46','specialist36','specialist46']

def compare(y,old,new):
    return dict(baseline=scores(y,old),consensus=scores(y,new),fp_reduced=int(sum((y!=2)&(old==2)&(new==1))),additional_path_misses=int(sum((y==2)&(old==2)&(new==1))),net_correct_change=int(sum(y==new)-sum(y==old)),goal_met=bool(np.any((y!=2)&(old==2)&(new==1)) and not np.any((y==2)&(old==2)&(new==1))))

def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    a=np.load(SOURCE);ids=a['record_ids'];y=a['y'];assert len(ids)==468 and len(set(ids))==468 and sum(y==2)==62
    OUT.mkdir(exist_ok=False);plans=[]
    for seed in SEEDS:
        folds=[];seen=[]
        for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,y),1):
            assert not set(tr)&set(te);seen.extend(te.tolist());folds.append(dict(fold=k,train_ids=ids[tr].tolist(),test_ids=ids[te].tolist(),model_seed=4000+k))
        assert sorted(seen)==list(range(468));plans.append(dict(split_seed=seed,folds=folds))
    assert len({json.dumps(p['folds']) for p in plans})==10
    source_paths=[SOURCE,Path(__file__),ROOT/'retest_falsepath19.py',ROOT/'search_ctg_methods_gpu.py',ROOT/'evaluate_tabicl_local.py']
    protocol=dict(seeds=SEEDS,plans=plans,repeats=10,folds_per_repeat=5,model_context_fits=200,rule='Fixed: baseline temporal36 argmax pathological -> suspicious iff context46 conditional P(path|S/P), specialist36 P(path), specialist46 P(path) are ALL strictly < 0.5. No promotion. No threshold or feature selection.',baseline='Temporal36 multiclass, same training split and model seed as all three auxiliaries',model_seed_control='4000+fold held identical across repeats to focus on changed partitions; train rows retain original dataset order.',primary='For each full repeat: pathological additional misses = 0 AND pathological FP reduced > 0. Report both per-repeat and per-fold; no cherry-picking.',data='468 existing CTU records, original three-class plurality labels; no filtering or relabeling. Record is split unit; one window per record.',training='Frozen pretrained TabICL GPU in-context learning. All four models reconstructed on each new training split; no cached old test predictions reused.',limitations='Repeated evaluation of same 468 records, not 4680 independent patients. Previously inspected dataset; no external validation or independent confirmation of feature design. 0 observed extra misses would not guarantee no future misses.',source_hashes={str(p):sha256(p) for p in source_paths},gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(0))
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');lookup={int(r):i for i,r in enumerate(ids)};foldresults=[];repeatresults=[];predictionrows=[];maxdelta=0.;fits=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();base=np.full((468,3),np.nan);aux={n:np.full(468,np.nan) for n in AUX};foldof=np.full(468,-1)
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);folder=root/f'fold_{k}';folder.mkdir();seed=fd['model_seed'];spec=dict(family='tabicl',feature='temporal36',mode='hard',id='temporal36')
                m=fit(spec,a['temporal36'],y,a['vote_targets'],tr,seed,folder/'temporal36');base[te]=predict(spec,m,a['temporal36'][te]);del m;gc.collect();torch.cuda.empty_cache();fits+=1
                for name in AUX:aux[name][te]=train_one(name,a,tr,te,seed,folder/name);fits+=1
                for name in ['temporal36',*AUX]:
                    m=TabICLClassifier.load((folder/name).with_suffix('.pkl'),device='cuda:0');feature='temporal36' if name in ['temporal36','specialist36'] else 'context46';pp=m.predict_proba(a[feature][te]);reference=base[te] if name=='temporal36' else aux[name][te]
                    if name=='context46':pp=conditional(pp)
                    elif name.startswith('specialist'):pp=pp[:,1]
                    maxdelta=max(maxdelta,float(abs(pp-reference).max()));del m;gc.collect();torch.cuda.empty_cache()
                old=base[te].argmax(1);new=old.copy();downgrade=(old==2)&np.all(np.column_stack([aux[n][te] for n in AUX])<.5,axis=1);new[downgrade]=1;foldof[te]=k
                result=compare(y[te],old,new)|dict(repeat=rep,split_seed=plan['split_seed'],fold=k,n=len(te),lost_ids=ids[te][(y[te]==2)&downgrade].tolist(),corrected_ids=ids[te][(y[te]!=2)&downgrade].tolist());foldresults.append(result);write_json(folder/'evaluation.json',result)
                np.savez_compressed(folder/'test_scores.npz',record_ids=ids[te],base=base[te],**{n:aux[n][te] for n in AUX})
                write_json(OUT/'status.json',dict(status='running',completed_fits=fits,total_fits=200,repeat=rep,fold=k));print(f'Repeat {rep}/10 fold {k}/5 complete; {fits}/200 contexts',flush=True)
            assert np.isfinite(base).all() and all(np.isfinite(p).all() for p in aux.values()) and np.all(foldof>0)
            old=base.argmax(1);new=old.copy();veto=(old==2)&np.all(np.column_stack([aux[n] for n in AUX])<.5,axis=1);new[veto]=1;assert np.array_equal(new==0,old==0) and np.all(new[old!=2]==old[old!=2])
            result=compare(y,old,new)|dict(repeat=rep,split_seed=plan['split_seed'],lost_ids=ids[(y==2)&veto].tolist(),corrected_ids=ids[(y!=2)&veto].tolist());repeatresults.append(result);write_json(root/'evaluation.json',result);np.savez_compressed(root/'oof_scores.npz',record_ids=ids,fold=foldof,base=base,**aux)
            rows=[dict(repeat=rep,split_seed=plan['split_seed'],fold=int(foldof[i]),record_id=int(r),true_class=int(y[i]),baseline_prediction=int(old[i]),consensus_prediction=int(new[i]),downgraded=bool(veto[i]),p_normal=float(base[i,0]),p_suspicious=float(base[i,1]),p_pathological=float(base[i,2]),**{n:float(aux[n][i]) for n in AUX}) for i,r in enumerate(ids)];predictionrows.extend(rows);write_csv(root/'predictions.csv',rows)
    for path,h in protocol['source_hashes'].items():assert sha256(path)==h,path
    assert maxdelta<1e-6 and fits==200 and not NETWORK_ATTEMPTS
    write_csv(OUT/'all_predictions.csv',predictionrows);write_json(OUT/'results.json',dict(repeats=repeatresults,folds=foldresults));write_json(OUT/'audit.json',dict(passed=True,total_fits=fits,models_reloaded=200,maximum_reload_difference=maxdelta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,unique_records=468,record_test_appearances=4680,one_test_appearance_per_repeat=True))
    write_json(OUT/'status.json',dict(status='complete',completed_fits=fits,total_fits=200));print('All 10 predeclared repeats completed.',flush=True)
if __name__=='__main__':main()
