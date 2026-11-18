"""Nine expert-specific TabICL tasks; record-held-out aggregation, fixed rules."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,csv,shutil
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256,load_config
from search_ctg_methods_gpu import fit,predict,reload
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/expert_blend_repeated_20261028'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'
def annotations(path,ids):
    chosen={}
    for r in csv.DictReader(open(path,encoding='utf-8-sig')):
        key=int(r['rec_id']),int(r['expert_id']);chosen.setdefault(key,int(r['eval_step2']))
    labels=np.array([[chosen.get((int(r),e),-1)-1 for e in range(1,10)] for r in ids],int)
    assert set(np.unique(labels))<=set([-2,0,1,2]);return labels
def aggregate(ep):
    assert ep.ndim==3 and ep.shape[1:]==(9,3)
    mean=ep.mean(1);votes=np.eye(3)[ep.argmax(2)].sum(1)
    # Infinitesimal fixed tie-break by probability mean; never override a1-vote lead.
    vp=(votes+1e-6*mean);vp/=vp.sum(1,keepdims=True)
    return mean,vp
def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=a['record_ids'];y=a['y'];x=a['temporal36'];lookup={int(r):i for i,r in enumerate(ids)};ann=Path(load_config(ROOT/'config.json')['annotations_path']);ey=annotations(ann,ids)
    votes=np.array([np.bincount(v[v>=0],minlength=3) for v in ey]);assert np.array_equal(votes.argmax(1),y);assert (votes.sum(1)>=5).all();assert (np.sum(votes==votes.max(1,keepdims=True),1)==1).all()
    plans=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))['plans'][5:10]
    protocol=dict(plans=plans,previous_experiment='expert_opinions_20261027 seeds101,211,307,401,503; report separately from new seeds601,701,809,907,1009. These are new splits for expert method, not new patients and were used previously for other methods.',primary='baseline50_expert50',secondary=['expert_probability_mean','expert_predicted_vote'],method='Nine expert-specific3-class TabICL contexts with same original36 features and pretrained weights. Each expert uses only its valid first-repeat eval_step2 labels from outer TRAIN records. Predict nine opinions for each test waveform then fixed equal-probability average or predicted hard plurality. This is multi-annotator task ensemble, NOT jointly gradient-trained multihead network; no hard/soft consensus target in expert contexts.',labels='Original468 threeclass plurality unchanged as evaluation target. -1 uninterpretable is omitted only for that expert training task, never treated normal. No record excluded from evaluation. Test expert availability/labels never used for aggregation. Therefore model predicts9 opinions even where actual expert abstained; this limitation is reported.',aggregation='Fixed50/50 probability blend with matched baseline PRIMARY, selected in previous experiment and unchanged. Individual expert mean and predicted vote are descriptive secondary controls. All rules and five repeats fixed before evaluation. No expert weights or thresholds tuned on test.',splits='Entirerecord grouped; all expert opinions of test record excluded from all training contexts. Baseline same cached split IDs,seed4000+fold. Reused CTU exploratory cohort, not independent validation.',gpu=torch.cuda.get_device_name(0),source_hashes={str(p):sha256(p) for p in [Path(__file__),ROOT/'test_expert_opinions.py',ROOT/'runs/expert_opinions_20261027/results.json',ann,ROOT/'runs/falsepath19_20261027/features.npz',BASE/'protocol.json']})
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');np.savez_compressed(OUT/'inputs.npz',record_ids=ids,y=y,expert_labels=ey,temporal36=x)
    write_json(OUT/'annotation_audit.json',dict(records=468,experts=9,repeat_policy='first',step=2,plurality_matches_all468=True,experts_counts={str(e+1):dict(normal=int(sum(ey[:,e]==0)),suspicious=int(sum(ey[:,e]==1)),pathological=int(sum(ey[:,e]==2)),uninterpretable=int(sum(ey[:,e]<0))) for e in range(9)}))
    spec=dict(family='tabicl',mode='hard');results=[];rows=[];split_audit=[];expert_scores=[];maxdelta=0;runs=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(BASE/f'repeat_{rep+5:02d}/oof_scores.npz');np.testing.assert_array_equal(ids,old['record_ids']);ep=np.full((len(y),9,3),np.nan)
            for fd in plan['folds']:
                k=fd['fold'];tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te);assert np.all(old['fold'][te]==k)
                for e in range(9):
                    etr=tr[ey[tr,e]>=0];assert set(ey[etr,e])=={0,1,2};assert not set(ids[etr])&set(ids[te]);path=root/f'fold_{k}_expert_{e+1}'
                    m=fit(spec,x,ey[:,e],np.zeros((len(y),3)),etr,4000+k,path);p=predict(spec,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(spec,path);p2=predict(spec,m,x[te]);maxdelta=max(maxdelta,float(abs(p-p2).max()));ep[te,e]=p;del m;gc.collect();torch.cuda.empty_cache();runs+=1
                    split_audit.append(dict(repeat=rep,fold=k,expert=e+1,outer_train_ids=ids[tr].tolist(),expert_train_ids=ids[etr].tolist(),test_ids=ids[te].tolist(),train_class_counts=np.bincount(ey[etr,e],minlength=3).tolist()))
                print(f'Repeat {rep}/5 fold {k}/5 complete ({runs}/225 expert contexts)',flush=True)
            assert np.isfinite(ep).all();mean,vp=aggregate(ep);pp=dict(baseline36=old['base'],expert_probability_mean=mean,expert_predicted_vote=vp,baseline50_expert50=.5*old['base']+.5*mean);rr={}
            for name,p in pp.items():
                rr[name]=summarize(y,pp['baseline36'],p)
                for i,rid in enumerate(ids):rows.append(dict(repeat=rep,seed=plan['split_seed'],record_id=int(rid),method=name,true_class=int(y[i]),baseline_prediction=int(pp['baseline36'][i].argmax()),prediction=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
            for e in range(9):
                mask=ey[:,e]>=0;pred=ep[:,e].argmax(1);truth=ey[mask,e];cm=np.zeros((3,3),int);np.add.at(cm,(truth,pred[mask]),1);expert_scores.append(dict(repeat=rep,expert=e+1,valid_labels=int(mask.sum()),own_label_accuracy=float(np.mean(pred[mask]==truth)),own_label_confusion=cm.tolist(),predicted_pathological_count=int(sum(pred==2))))
            results.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr);np.savez_compressed(root/'oof.npz',record_ids=ids,expert_probabilities=ep,**pp);write_json(OUT/'results.json',results)
    assert maxdelta<1e-6 and not NETWORK_ATTEMPTS and runs==225
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h
    write_csv(OUT/'predictions.csv',rows);write_json(OUT/'split_audit.json',split_audit);write_json(OUT/'expert_scores.json',expert_scores);write_json(OUT/'audit.json',dict(passed=True,gpu_contexts=runs,reloaded=runs,max_reload_difference=maxdelta,record_train_test_overlap=0,source_hashes_unchanged=True,network_attempts=NETWORK_ATTEMPTS));print('COMPLETE',flush=True)
if __name__=='__main__':main()
