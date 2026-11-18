"""Fixed confirmation gates ONLY on new promotions, using matched held-out GPU contexts."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from retest_falsepath19 import conditional
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/promotion_fp_audit_20261029';SOURCE=ROOT/'runs/three_case_guarded_stack_20261028';AUX=ROOT/'runs/consensus_repeated_splits_20261027'
def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=a['record_ids'];y=a['y'];lookup={int(r):i for i,r in enumerate(ids)};sp=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'));ap=json.loads((AUX/'protocol.json').read_text(encoding='utf-8'));plans=sp['plans'];assert plans==ap['plans'][5:10]
    protocol=dict(plans=plans,primary='unanimous_veto',secondary=['specialist36_confirm','two_of_three_confirm'],scope='Only new promotions of guarded_rescue from previous experiment. Baseline P decisions untouched. Source guarded model used disjoint lower-model/meta/calibration records. Each auxiliary trained on matching outer training records only; all cached GPU models are reloaded to reproduce test scores.',rules='unanimous_veto: cancel a newP only if context46 conditional P, specialist36 P and specialist46 P ALL <0.5. specialist36_confirm: require specialist36 P>=0.5. two_of_three_confirm: require>=2 of3 scores>=0.5. Missing scores are an error, no imputation. Thresholds fixed before auxiliary scores examined; no IDs/votes used by gates.',goal='Retain every newly detected pathological occurrence from guarded_rescue AND reduce itsFP. Also compare FN/FP with original36 and report lost-newP IDs. Original baseline P must always remain P.',limitations='Exploratory followup on same CTU records after error inspection; not independent validation. Fixed gates were not tuned to outer labels. Cached auxiliaries were tested previously for other purposes, so repeated-use selection bias remains.',source_hashes={str(p):sha256(p) for p in [Path(__file__),SOURCE/'protocol.json',SOURCE/'results.json',AUX/'protocol.json',ROOT/'runs/falsepath19_20261027/features.npz']},gpu=torch.cuda.get_device_name(0))
    assert not (OUT/'protocol.json').exists();write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');results=[];rows=[];audit=[];maxdelta=0;loads=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();source=np.load(SOURCE/f'repeat_{rep:02d}/oof.npz');old=np.load(AUX/f'repeat_{rep+5:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,source['record_ids']);np.testing.assert_array_equal(ids,old['record_ids']);assert np.allclose(source['baseline36'],old['base']);aux=np.full((len(y),3),np.nan)
            for fd in plan['folds']:
                k=fd['fold'];te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(fd['train_ids'])&set(fd['test_ids']);assert np.all(old['fold'][te]==k)
                for j,name in enumerate(['context46','specialist36','specialist46']):
                    path=AUX/f'repeat_{rep+5:02d}/fold_{k}'/f'{name}.pkl';m=TabICLClassifier.load(path,device='cuda:0');f='temporal36' if name=='specialist36' else 'context46';p=m.predict_proba(a[f][te]);score=conditional(p) if name=='context46' else p[:,1];delta=float(abs(score-old[name][te]).max());maxdelta=max(maxdelta,delta);assert delta<1e-6;aux[te,j]=score;del m;gc.collect();torch.cuda.empty_cache();loads+=1;audit.append(dict(repeat=rep,fold=k,model=name,model_path=str(path),model_sha256=sha256(path),train_ids=fd['train_ids'],test_ids=fd['test_ids'],reload_difference=delta))
                print(f'Repeat {rep}/5 fold {k}/5: GPU reconfirmation complete ({loads}/75 models)',flush=True)
            assert np.isfinite(aux).all();base=source['baseline36'];bp=base.argmax(1);imp=source['guarded_rescue'];ip=imp.argmax(1);new=(bp!=2)&(ip==2);newtp=new&(y==2);newfp=new&(y!=2)
            keep=dict(unanimous_veto=~np.all(aux<.5,axis=1),specialist36_confirm=aux[:,1]>=.5,two_of_three_confirm=np.sum(aux>=.5,axis=1)>=2);pp=dict(baseline36=base,previous_guarded=imp)
            for n,allow in keep.items():
                pred=ip.copy();pred[new&~allow]=bp[new&~allow];assert np.array_equal(pred[bp==2],bp[bp==2]);pp[n]=np.eye(3)[pred]
            rr={}
            for n,p in pp.items():
                pred=p.argmax(1);lost=newtp&(pred!=2);corrected=newfp&(pred!=2);m=summarize(y,base,p);m.update(lost_new_path=int(lost.sum()),retained_new_path=int(sum(newtp&(pred==2))),corrected_new_fp=int(corrected.sum()),new_fp_remaining=int(sum(newfp&(pred==2))),retention_goal_met=bool(not lost.any() and corrected.any()),lost_new_path_ids=ids[lost].tolist(),corrected_new_fp_ids=ids[corrected].tolist());rr[n]=m
                for i,rid in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(rid),true_class=int(y[i]),method=n,baseline_prediction=int(bp[i]),previous_prediction=int(ip[i]),prediction=int(pred[i]),was_new_path=bool(newtp[i]),was_new_fp=bool(newfp[i]),context46=float(aux[i,0]),specialist36=float(aux[i,1]),specialist46=float(aux[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(OUT/'results.json',results);np.savez_compressed(root/'oof.npz',record_ids=ids,aux_scores=aux,**pp)
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    assert loads==75 and maxdelta<1e-6 and not NETWORK_ATTEMPTS;write_csv(OUT/'predictions.csv',rows);write_json(OUT/'model_audit.json',audit);write_json(OUT/'audit.json',dict(passed=True,matched_splits=True,gpu_models_reloaded=75,new_context_fits=0,maximum_reload_difference=maxdelta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True));print('COMPLETE',flush=True)
if __name__=='__main__':main()
