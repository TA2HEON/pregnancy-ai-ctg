"""Fixed ensemble-size and agreement-context experiments on temporal36."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from evaluate_tabicl_local import model,disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/agreement_prior_followup_20261029';BASE=ROOT/'runs/consensus_repeated_splits_20261027'
ARMS=['agreement_context','random_matched_context']
def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);a=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz');ids=a['record_ids'];y=a['y'];x=a['temporal36'];ey=a['expert_labels'];votes=np.array([np.bincount(v[v>=0],minlength=3) for v in ey]);assert np.array_equal(votes.argmax(1),y);confident=3*votes.max(1)>=2*votes.sum(1);lookup={int(r):i for i,r in enumerate(ids)};plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'][:5]
    protocol=dict(plans=plans,priority=ARMS,followup='New expert-agreement-method split seeds101..503, selected after previous601..1009 showed class-prior shift. Fixed prior score correction = rawprob * full_outer_train_prior / selected_outer_train_prior then normalize. Only training labels. This is heuristic: selection depends on features and votes, so pure label-shift assumption need not hold. No external independent validation.',primary='agreement_context_prior_corrected',ensemble='Same fixed pretrained checkpoint, original36 features, labels, full outer training records and4000+fold seed. Change only n_estimators8->32/64. Default internal logit averaging retained. Does not guarantee nested permutation samples or clinical improvement.',agreement='Train only records with max expert vote fraction>=2/3 among valid opinions. ORIGINAL label unchanged. ALL468 records remain testable. Train-only selection does not inspect test votes or quality.8 estimators. Random control draws same class-specific record counts from outer training with seed88000+10*split_seed+fold.',evaluation='Five matched repeated5fold splits601..1009. Existing cached baseline8. All arms fixed before this followup evaluation, all results reported. No outer-based weighting, thresholds, feature or checkpoint selection. Previously explored CTU cohort, no independent patient validation.',goal='Reduce pathological FN and FP; separately report additional loss of baseline P true positives.',source='https://github.com/soda-inria/tabicl',gpu=torch.cuda.get_device_name(0),source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'evaluate_tabicl_local.py',ROOT/'runs/expert_opinions_20261027/inputs.npz',BASE/'protocol.json']})
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');write_json(OUT/'agreement_audit.json',dict(eligible_records=int(confident.sum()),eligible_class_counts=np.bincount(y[confident],minlength=3).tolist(),all_class_counts=np.bincount(y,minlength=3).tolist(),test_records_excluded=0))
    results=[];rows=[];splits=[];maxdelta=0;fits=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            folder=OUT/f'repeat_{rep:02d}';folder.mkdir();cache=np.load(BASE/f'repeat_{rep:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,cache['record_ids']);pp={'baseline36':cache['base'],**{n:np.full((len(y),3),np.nan) for n in ARMS+[v+'_prior_corrected' for v in ARMS]}}
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te) and np.all(cache['fold'][te]==k);ct=tr[confident[tr]];rng=np.random.default_rng(88000+10*plan['split_seed']+k);rt=np.sort(np.concatenate([rng.choice(tr[y[tr]==c],size=int(sum(y[ct]==c)),replace=False) for c in range(3)]));assert np.array_equal(np.bincount(y[ct],minlength=3),np.bincount(y[rt],minlength=3))
                for n in ARMS:
                    selected=ct if n=='agreement_context' else rt if n=='random_matched_context' else tr;ne=64 if n=='ensemble64' else 32 if n=='ensemble32' else 8;path=folder/f'fold_{k}_{n}.pkl';m=model(4000+k);m.set_params(device='cuda:0',n_estimators=ne);m.fit(x[selected],y[selected]);m.save(path,save_model_weights=False,save_training_data=True,save_kv_cache=False);p=m.predict_proba(x[te]);p/=p.sum(1,keepdims=True);pp[n][te]=p;del m;gc.collect();torch.cuda.empty_cache();m=TabICLClassifier.load(path,device='cuda:0');p2=m.predict_proba(x[te]);p2/=p2.sum(1,keepdims=True);maxdelta=max(maxdelta,float(abs(p-p2).max()));del m;gc.collect();torch.cuda.empty_cache();fits+=1
                    ratio=(np.bincount(y[tr],minlength=3)/len(tr))/(np.bincount(y[selected],minlength=3)/len(selected));adjusted=p*ratio;adjusted/=adjusted.sum(1,keepdims=True);pp[n+'_prior_corrected'][te]=adjusted
                    splits.append(dict(prior_ratio=ratio.tolist(),repeat=rep,seed=plan['split_seed'],fold=k,arm=n,n_estimators=ne,outer_train_ids=ids[tr].tolist(),fit_ids=ids[selected].tolist(),test_ids=ids[te].tolist(),class_counts=np.bincount(y[selected],minlength=3).tolist()))
                print(f'Repeat {rep}/5 fold {k}/5 completed ({fits}/50 GPU contexts)',flush=True)
            rr={}
            for n,p in pp.items():
                assert np.isfinite(p).all();rr[n]=summarize(y,pp['baseline36'],p)
                for i,rid in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(rid),true_class=int(y[i]),method=n,baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(OUT/'results.json',results);np.savez_compressed(folder/'oof.npz',record_ids=ids,**pp)
    assert maxdelta<1e-6 and fits==50 and not NETWORK_ATTEMPTS
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',splits);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=fits,reloaded=fits,max_reload_difference=maxdelta,test_records_excluded=0,train_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
