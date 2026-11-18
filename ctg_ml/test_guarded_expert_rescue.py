"""Preserve baseline P; train expert-output combiner with disjoint meta/calibration records."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch,joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/three_case_guarded_stack_20261028';CACHE=ROOT/'runs/expert_blend_repeated_20261028'
def meta_features(base,experts):return np.column_stack([base[:,1:],experts[:,:,1:].reshape(len(base),18)])
def rescue(base,score,threshold):
    pred=base.argmax(1).copy();promote=(pred==1)&(score>=threshold);pred[promote]=2
    return np.eye(3)[pred],promote
def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    a=np.load(CACHE/'inputs.npz');ids=a['record_ids'];y=a['y'];ey=a['expert_labels'];x=a['temporal36'];lookup={int(r):i for i,r in enumerate(ids)};plans=json.loads((CACHE/'protocol.json').read_text(encoding='utf-8'))['plans']
    protocol=dict(plans=plans,primary='guarded_rescue',secondary=['fixed_rescue','protected_blend'],method='Keep EVERY baseline pathological prediction and normal prediction. Only baseline suspicious may be promoted. Binary P-vs-nonP logistic combiner sees20 scores: baseline S/P + each9 expert S/P scores. StandardScaler and LogisticRegression C0.1 fixed. No record IDs, votes or outcomes as inference inputs.',inner='For each outer training set stratify60% base-training,20% meta-training,20% threshold-calibration.10 GPU contexts (baseline+9 experts) train ONLY base-training. Meta learner fits ONLY meta-training scores and labels. Threshold uses ONLY calibration scores/labels, none used in lower-level fitting or meta fitting. Outer test excluded from all3 stages. Outer test score inputs are saved full-outer-training expert/baseline predictions; refit-size distribution shift is a limitation.',guard='threshold=max(0.5,max(calibration score among baseline-suspicious nonP)+0.05), capped1.01; noeligible negative ->1.01(no promotions). Margin0.05 fixed before test. Calibration newFP must be0. This is empirical constraint not a guarantee on test.',secondary_rules='fixed_rescue uses0.5 instead. protected_blend keeps baseline P/normal, promotes baseline S only if old50:50 blend predictsP. No downgrades, therefore no additional baseline P misses by construction.',evaluation='5 existing matched split seeds601..1009. Previously explored CTU and3 audited cases; exploratory. Target lowerFN without higherFP; all variants reported, no outer tuning. Original3class labels unchanged.',source_hashes={str(p):sha256(p) for p in [Path(__file__),CACHE/'inputs.npz',CACHE/'protocol.json',ROOT/'test_expert_opinions.py']})
    assert not (OUT/'protocol.json').exists();write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');spec=dict(family='tabicl',mode='hard');results=[];splits=[];choices=[];rows=[];maxdelta=0;runs=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(CACHE/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(ids,old['record_ids']);base=old['baseline36'];pp={'baseline36':base,**{n:np.full((len(y),3),np.nan) for n in ['guarded_rescue','fixed_rescue','protected_blend']}};scores=np.full(len(y),np.nan);thresholds=np.full(len(y),np.nan)
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}';folder.mkdir();tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);bt,rest=train_test_split(tr,test_size=.4,stratify=y[tr],random_state=66000+rep*100+k);mt,cal=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=67000+rep*100+k)
                sets=list(map(set,[bt,mt,cal,te]));assert all(not sets[i]&sets[j] for i in range(4) for j in range(i));assert set(bt)|set(mt)|set(cal)==set(tr)
                query=np.r_[mt,cal];innerbase=None;ep=np.empty((len(query),9,3))
                for task in range(10):
                    labels=y if task==0 else ey[:,task-1];fitids=bt if task==0 else bt[labels[bt]>=0];path=folder/f'inner_task_{task}';m=fit(spec,x,labels,np.zeros((len(y),3)),fitids,4000+k,path);p=predict(spec,m,x[query]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[query]);maxdelta=max(maxdelta,float(abs(p-p2).max()));del m;gc.collect();torch.cuda.empty_cache();runs+=1
                    if task==0:innerbase=p
                    else:ep[:,task-1]=p
                mf=meta_features(innerbase,ep);nm=len(mt);meta=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,random_state=42));meta.fit(mf[:nm],(y[mt]==2).astype(int));joblib.dump(meta,folder/'meta.joblib');cp=meta.predict_proba(mf[nm:])[:,1];cb=innerbase[nm:];neg=(cb.argmax(1)==1)&(y[cal]!=2);threshold=min(1.01,max(.5,float(cp[neg].max())+.05)) if neg.any() else 1.01
                cal_pred,prom=rescue(cb,cp,threshold);assert not np.any(prom&(y[cal]!=2));tx=meta_features(base[te],old['expert_probabilities'][te]);score=meta.predict_proba(tx)[:,1];restored=joblib.load(folder/'meta.joblib');assert np.allclose(score,restored.predict_proba(tx)[:,1]);scores[te]=score;thresholds[te]=threshold
                pp['guarded_rescue'][te],_=rescue(base[te],score,threshold);pp['fixed_rescue'][te],_=rescue(base[te],score,.5);bp=base[te].argmax(1);v=bp.copy();v[(bp==1)&(old['baseline50_expert50'][te].argmax(1)==2)]=2;pp['protected_blend'][te]=np.eye(3)[v]
                np.savez_compressed(folder/'inner_outputs.npz',meta_ids=ids[mt],calibration_ids=ids[cal],base_probabilities=innerbase,expert_probabilities=ep,calibration_scores=cp)
                split=dict(repeat=rep,fold=k,base_training_ids=ids[bt].tolist(),meta_training_ids=ids[mt].tolist(),calibration_ids=ids[cal].tolist(),test_ids=ids[te].tolist());splits.append(split);choice=dict(repeat=rep,fold=k,threshold=threshold,calibration_new_tp=int(sum(prom&(y[cal]==2))),calibration_new_fp=0,eligible_calibration_negatives=int(neg.sum()));choices.append(choice);write_json(folder/'selection.json',choice);print(f'Repeat {rep}/5 fold {k}/5 complete ({runs}/250 GPU fits)',flush=True)
            rr={}
            for name,p in pp.items():
                assert np.isfinite(p).all();m=summarize(y,base,p);assert name=='baseline36' or m['additional_misses']==0;rr[name]=m
                for i,r in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(r),true_class=int(y[i]),method=name,baseline_prediction=int(base[i].argmax()),prediction=int(p[i].argmax()),meta_p_path=float(scores[i]),guard_threshold=float(thresholds[i])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(OUT/'results.json',results);np.savez_compressed(root/'oof.npz',record_ids=ids,meta_p_path=scores,guard_threshold=thresholds,**pp)
    assert runs==250 and maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',splits);write_json(OUT/'thresholds.json',choices);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=250,reloaded=250,meta_models_saved_and_reloaded=25,max_reload_difference=maxdelta,disjoint_inner_roles=True,outer_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
