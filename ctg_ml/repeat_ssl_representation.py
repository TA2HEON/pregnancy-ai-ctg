"""Seven additional split seeds for fixed training-only CTU SSL +36 features."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
import numpy as np
import torch
import joblib
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from train_ctu_selfsupervised import ROOT,pretrain,representation_classifier,embeddings
from ctg.waveform_models import WaveTCN
from ctg.data import load_config,load_dataset,sha256,write_json,write_csv
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from train_threeclass_gpu import score3
OUT=ROOT/'runs/ssl_representation_repeated_20261027'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'
PREVIOUS=ROOT/'runs/ctu_selfsupervised_20261027'
TRACKS=['baseline36','ssl_representation52','blend25','blend50']

def summarize(y,base,p):
    old=base.argmax(1);pred=p.argmax(1);lost=(y==2)&(old==2)&(pred!=2);new=(y==2)&(old!=2)&(pred==2);fp=int(sum((y!=2)&(pred==2)));oldfp=int(sum((y!=2)&(old==2)));tp=int(sum((y==2)&(pred==2)))
    return score3(y,p/p.sum(1,keepdims=True))|dict(path_tp=tp,path_fp=fp,path_to_normal=int(sum((y==2)&(pred==0))),additional_misses=int(sum(lost)),new_path_detected=int(sum(new)),fp_reduced=oldfp-fp,strict_goal_met=bool(fp<oldfp and not lost.any()),count_goal_met=bool(fp<oldfp and tp>=sum((y==2)&(old==2))))

def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);d,ds=load_dataset(load_config(ROOT/'config.json'));a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=d['record_ids'];y=d['y'];np.testing.assert_array_equal(ids,a['record_ids']);lookup={int(r):i for i,r in enumerate(ids)};prior=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'));plans=prior['plans'][3:];assert [p['split_seed'] for p in plans]==[401,503,601,701,809,907,1009]
    sources=[ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/falsepath19_20261027/features.npz',ROOT/'train_ctu_selfsupervised.py',ROOT/'ctg/waveform_models.py',__file__,BASE/'protocol.json',PREVIOUS/'results.json']
    from pathlib import Path
    sources=list(map(Path,sources))
    for original_rep in range(4,11):sources.append(BASE/f'repeat_{original_rep:02d}'/'oof_scores.npz')
    protocol=dict(plans=plans,seeds=[p['split_seed'] for p in plans],new_repeats=7,folds=35,primary='ssl_representation52',secondary='Fixed score blends: 75% original36 +25% representation52, and 50/50; no tuning or post-hoc weight selection.',method='Same masked-reconstruction pretraining40epochs. Training-only160D embedding->training-only StandardScaler/PCA16->concat original36->GPU TabICL52. No classifier gradient fine-tuning.',pretraining_scope='Fresh encoder for every fold. Function receives ONLY outer training tensor and training IDs, explicitly excludes test IDs. No labels used in reconstruction. Fixed40epochs means no validation-driven pretraining selection required.',seeds_control='Pretrain seed102100+fold fixed across all seven new repeats to focus on partition variation. Classifier seed4000+fold matches baseline. Earlier three discovery repeats had varying SSL initialization and are reported separately.',baseline='Reuse temporal36 OOF probabilities from EXACT matching split IDs and classifier seed; no baseline classifier retraining needed.',goal='No additional pathological miss among baseline true positives AND lower total pathological FP, evaluated on all468records each repeat. Also report count-only recall changes and pathological->normal.',history='Previous three SSL splits101,211,307 are discovery context only. This new-seven block is the primary repeat analysis; all use same468records, not independent new patients.',source_hashes={str(p):sha256(p) for p in sources},gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),limitations='Repeated previously examined CTU cohort, no external or independent patient validation. A baseline pathological case relabeled suspicious still counts as an additional miss even if non-normal binary output stays positive.')
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');x=torch.tensor(d['x'],device='cuda');allresults=[];allrows=[];foldresults=[];leakage=[];maxdelta=0.;runs=0
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();original_rep=rep+3;old=np.load(BASE/f'repeat_{original_rep:02d}'/'oof_scores.npz');np.testing.assert_array_equal(old['record_ids'],ids);pp={n:np.full((468,3),np.nan) for n in TRACKS};pp['baseline36']=old['base'];foldnum=np.full(468,-1)
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}';folder.mkdir();tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert not set(tr)&set(te) and set(tr)|set(te)==set(range(468));assert np.all(old['fold'][te]==k);foldnum[te]=k
                encoder=pretrain(x[tr],ids[tr],ids[te],102100+k,folder/'ssl');pp['ssl_representation52'][te],_=representation_classifier(encoder,x,a['temporal36'],y,tr,te,4000+k,folder/'representation52');runs+=1
                # Reload encoder AND fitted PCA AND classifier, starting again at raw test waveform.
                del encoder;gc.collect();torch.cuda.empty_cache();saved=torch.load(folder/'ssl.pt',map_location='cpu',weights_only=False);m=WaveTCN().cuda();m.load_state_dict(saved['encoder'],strict=False);em=embeddings(m,x[te]);del m,saved;gc.collect();torch.cuda.empty_cache();prep=joblib.load(folder/'representation52.pca.joblib');xx=np.column_stack([a['temporal36'][te],prep['pca'].transform(prep['scaler'].transform(em))]);m=TabICLClassifier.load(folder/'representation52.pkl',device='cuda:0');p2=m.predict_proba(xx);p2/=p2.sum(1,keepdims=True);maxdelta=max(maxdelta,float(abs(p2-pp['ssl_representation52'][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
                for name,w in [('blend25',.25),('blend50',.5)]:pp[name][te]=(1-w)*pp['baseline36'][te]+w*pp['ssl_representation52'][te]
                meta=json.loads((folder/'ssl.json').read_text(encoding='utf-8'));clf=json.loads((folder/'representation52.json').read_text(encoding='utf-8'));assert set(meta['training_record_ids'])==set(ids[tr]) and set(meta['forbidden_record_ids'])==set(ids[te]) and meta['labels_used'] is False;assert set(ids[clf['training_indices']])==set(ids[tr]);assert not set(meta['training_record_ids'])&set(ids[te]);leakage.append(dict(repeat=rep,seed=plan['split_seed'],fold=k,pretrain_n=len(tr),test_n=len(te),pretrain_test_overlap=0,pca_training_n=len(tr),classifier_test_overlap=0,ssl_initial_seed=102100+k,epochs=meta['epochs']))
                for n in TRACKS:foldresults.append(dict(repeat=rep,seed=plan['split_seed'],fold=k,method=n,metrics=summarize(y[te],pp['baseline36'][te],pp[n][te])))
                write_json(OUT/'status.json',dict(status='running',repeat=rep,fold=k,pretraining_runs=runs,total_pretraining_runs=35));print(f'New repeat {rep}/7 fold {k}/5 completed ({runs}/35 SSL runs)',flush=True)
            rr={};basepred=pp['baseline36'].argmax(1)
            for n,p in pp.items():
                assert np.isfinite(p).all();pred=p.argmax(1);rr[n]=summarize(y,pp['baseline36'],p)|dict(lost_ids=ids[(y==2)&(basepred==2)&(pred!=2)].tolist(),new_path_ids=ids[(y==2)&(basepred!=2)&(pred==2)].tolist())
                rows=[dict(repeat=rep,seed=plan['split_seed'],fold=int(foldnum[i]),record_id=int(r),true_class=int(y[i]),baseline_prediction=int(basepred[i]),prediction=int(pred[i]),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2]),method=n) for i,r in enumerate(ids)];allrows.extend(rows);write_csv(root/f'{n}_predictions.csv',rows)
            write_json(root/'results.json',rr);np.savez_compressed(root/'oof_predictions.npz',record_ids=ids,fold=foldnum,**pp);allresults.append(dict(repeat=rep,seed=plan['split_seed'],original_baseline_repeat=original_rep,methods=rr))
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h,p
    assert runs==35 and maxdelta<1e-6 and not NETWORK_ATTEMPTS
    write_json(OUT/'results.json',allresults);write_json(OUT/'fold_results.json',foldresults);write_csv(OUT/'leakage_audit.csv',leakage);write_csv(OUT/'all_predictions.csv',allrows);write_json(OUT/'audit.json',dict(passed=True,gpu=protocol['gpu'],ssl_gradient_runs=35,tabicl_context_fits=35,entire_pipelines_reloaded=35,maximum_reload_difference=maxdelta,pretraining_test_overlap=0,classifier_test_overlap=0,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,all_epochs_features_blends_fixed=True));write_json(OUT/'status.json',dict(status='complete',pretraining_runs=runs));print('All seven new repeated SSL comparisons complete.',flush=True)
if __name__=='__main__':main()
