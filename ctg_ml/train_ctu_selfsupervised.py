"""Leakage-controlled CTU masked-waveform pretraining, fine-tuning and representations."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,time,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
from threadpoolctl import threadpool_limits
from ctg.waveform_models import WaveTCN
from ctg.data import load_dataset,load_config,write_json,write_csv,sha256
from train_waveform_comparison import seed,probability
from evaluate_tabicl_local import model,disable_network,NETWORK_ATTEMPTS
from search_ctg_methods_gpu import measures
from train_threeclass_gpu import score3
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'runs/raw_waveform_comparison_20261027'
OUT=ROOT/'runs/ctu_selfsupervised_20261027'
TRACKS=['baseline36','scratch_tcn','ssl_finetune','ssl_representation52','guarded_ssl_fusion']
SSL_EPOCHS=40

class Reconstructor(nn.Module):
    def __init__(self):
        super().__init__();backbone=WaveTCN();self.stem=backbone.stem;self.temporal=backbone.temporal;self.decoder=nn.Sequential(nn.ConvTranspose1d(32,16,16,stride=16),nn.GELU(),nn.Conv1d(16,2,9,padding=4))
    def forward(self,x):return self.decoder(self.temporal(self.stem(x)))

def corruption(x):
    # Exactly 18 of 60 thirty-second blocks, both channels; original invalid targets excluded.
    order=torch.rand(len(x),60,device=x.device).argsort(1)[:,:18];hidden=torch.zeros(len(x),60,device=x.device,dtype=torch.bool);hidden.scatter_(1,order,True);hidden=hidden.repeat_interleave(120,1)
    masked=x.clone();masked.masked_fill_(hidden[:,None,:],0);target_mask=hidden[:,None,:]&(x[:,2:4]>.5)
    return masked,target_mask
def reconstruction_loss(pred,target,mask):
    error=torch.nn.functional.smooth_l1_loss(pred,target,reduction='none',beta=.2);den=mask.sum((0,2));num=(error*mask).sum((0,2));available=den>0
    if not available.any():return pred.sum()*0
    return (num[available]/den[available]).mean()
def encode(m,x):
    z=m.temporal(m.stem(x));return torch.cat([torch.nn.functional.adaptive_avg_pool1d(z,4).flatten(1),z.amax(2)],1)
def embeddings(m,x):
    m.eval();parts=[]
    with torch.inference_mode():
        for i in range(0,len(x),32):parts.append(encode(m,x[i:i+32]).cpu().numpy())
    return np.concatenate(parts)
def probabilities(m,x,ix):
    p=probability(m,x,ix);return p/p.sum(1,keepdims=True)

def pretrain(training_x,training_record_ids,forbidden_ids,random_seed,path):
    # Function receives training-only waveform tensor, never labels or held-out waveforms.
    assert not set(map(int,training_record_ids))&set(map(int,forbidden_ids));assert len(training_x)==len(training_record_ids)
    seed(random_seed);m=Reconstructor().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=SSL_EPOCHS,eta_min=.0001);history=[];start=time.time()
    probe=training_x[:min(16,len(training_x))];masked_probe,probe_mask=corruption(probe)
    m.eval()
    with torch.no_grad():initial_probe=float(reconstruction_loss(m(masked_probe),probe[:,:2],probe_mask))
    for epoch in range(1,SSL_EPOCHS+1):
        m.train();loss_sum=0.;order=torch.randperm(len(training_x),device='cuda')
        for i in range(0,len(order),32):
            original=training_x[order[i:i+32]];masked,valid_targets=corruption(original);opt.zero_grad(set_to_none=True);loss=reconstruction_loss(m(masked),original[:,:2],valid_targets);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);p=next(m.parameters());assert p.is_cuda and p.grad.is_cuda;opt.step();loss_sum+=float(loss.detach())*len(original)
        schedule.step();history.append(dict(epoch=epoch,masked_reconstruction_loss=loss_sum/len(training_x)))
        if epoch%10==0:print(f'{path.parent.name}/{path.stem}: pretrain {epoch}/40 loss {history[-1]["masked_reconstruction_loss"]:.4f}',flush=True)
    m.eval()
    with torch.no_grad():final_probe=float(reconstruction_loss(m(masked_probe),probe[:,:2],probe_mask))
    encoder={k:v.detach().cpu().clone() for k,v in m.state_dict().items() if k.startswith(('stem.','temporal.'))}
    torch.save(dict(encoder=encoder,reconstructor=m.state_dict(),optimizer=opt.state_dict(),epochs=SSL_EPOCHS,seed=random_seed),path.with_suffix('.pt'))
    write_json(path.with_suffix('.json'),dict(training_record_ids=list(map(int,training_record_ids)),forbidden_record_ids=list(map(int,forbidden_ids)),labels_used=False,epochs=SSL_EPOCHS,seed=random_seed,device='cuda:0',cuda_gradients_verified=True,history=history,fixed_training_probe_initial_loss=initial_probe,fixed_training_probe_final_loss=final_probe,probe_is_training_only=True,seconds=time.time()-start))
    del m;gc.collect();torch.cuda.empty_cache();return encoder

def finetune(x,yt,y,tr,va,encoder,random_seed,path,epochs=None):
    # Same architecture, supervised optimizer/loss/noise/seed schedule as cached scratch TCN.
    seed(random_seed);m=WaveTCN().cuda();loaded=m.load_state_dict(encoder,strict=False);assert set(loaded.missing_keys)=={k for k in m.state_dict() if k.startswith('head.')} and not loaded.unexpected_keys
    opt=torch.optim.AdamW(m.parameters(),lr=.0007,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=50,eta_min=.00007);counts=np.bincount(y[tr],minlength=3);weights=np.sqrt(len(tr)/(3*counts));weights/=weights.mean();criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device='cuda',dtype=torch.float32),label_smoothing=.02)
    history=[];bestkey=None;bestepoch=0;stale=0;start=time.time()
    for epoch in range(1,(epochs if epochs is not None else 50)+1):
        m.train();order=np.random.permutation(tr);total=0.
        for k in range(0,len(order),32):
            ix=order[k:k+32];batch=x[ix].clone();batch[:,:2]+=torch.randn_like(batch[:,:2])*.01*batch[:,2:4];opt.zero_grad(set_to_none=True);loss=criterion(m(batch),yt[ix]);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert next(m.parameters()).grad.is_cuda;opt.step();total+=float(loss.detach())*len(ix)
        schedule.step();row=dict(epoch=epoch,training_loss=total/len(tr))
        if va is not None:
            metric=measures(y[va],probabilities(m,x,va));row['validation']=metric;key=(metric['macro_f1'],-metric['logloss'])
            if bestkey is None or key>bestkey:
                bestkey=key;bestepoch=epoch;stale=0;torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=epoch),path.with_suffix('.pt'))
            else:stale+=1
        history.append(row)
        if epoch%10==0:print(f'{path.parent.name}/{path.stem}: fine-tune {epoch} loss {row["training_loss"]:.4f}',flush=True)
        if va is not None and epoch>=12 and stale>=10:break
    if va is None:
        bestepoch=epochs;torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=epochs),path.with_suffix('.pt'))
    else:m.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cuda',weights_only=False)['model'])
    write_json(path.with_suffix('.json'),dict(training_indices=tr.tolist(),validation_indices=None if va is None else va.tolist(),best_epoch=bestepoch,epochs_completed=len(history),history=history,seed=random_seed,cuda_gradients_verified=True,weights=weights.tolist(),seconds=time.time()-start))
    return m,bestepoch

def representation_classifier(encoder,x,features,y,tr,query,random_seed,path):
    m=WaveTCN().cuda();m.load_state_dict(encoder,strict=False);embtrain=embeddings(m,x[tr]);embquery=embeddings(m,x[query]);del m;gc.collect();torch.cuda.empty_cache()
    scaler=StandardScaler().fit(embtrain);pca=PCA(n_components=16,svd_solver='full').fit(scaler.transform(embtrain));trainx=np.column_stack([features[tr],pca.transform(scaler.transform(embtrain))]);queryx=np.column_stack([features[query],pca.transform(scaler.transform(embquery))]);assert trainx.shape[1]==52
    joblib.dump(dict(scaler=scaler,pca=pca),path.with_suffix('.pca.joblib'));classifier=model(random_seed);classifier.set_params(device='cuda:0');classifier.fit(trainx,y[tr]);classifier.save(path.with_suffix('.pkl'),save_model_weights=False,save_training_data=True,save_kv_cache=False);p=classifier.predict_proba(queryx);p=p/p.sum(1,keepdims=True)
    write_json(path.with_suffix('.json'),dict(training_indices=tr.tolist(),query_indices=query.tolist(),pca_components=16,pca_explained_variance_sum=float(pca.explained_variance_ratio_.sum()),features=52,classifier_device='cuda:0',labels_used_only_for_classifier=True))
    del classifier;gc.collect();torch.cuda.empty_cache();return p,queryx

def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);d,ds=load_dataset(load_config(ROOT/'config.json'));a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=d['record_ids'];y=d['y'];np.testing.assert_array_equal(ids,a['record_ids']);lookup={int(r):i for i,r in enumerate(ids)};source=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'));plans=source['plans'];paths=[ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'ctg/waveform_models.py',Path(__file__),SOURCE/'protocol.json']
    for rep in range(1,4):paths.append(SOURCE/f'repeat_{rep:02d}'/'oof_predictions.npz')
    protocol=dict(plans=plans,tracks=TRACKS,primary='ssl_finetune',ssl_epochs=40,pretext='Reconstruct FHR and UC in18/60 randomly hidden30-second blocks. Hide value AND mask channels. Loss only on artificially hidden originally valid values; channel-wise mean smoothL1 beta.2.',leakage_control='Inner pretraining receives ONLY inner training waveforms, excludes inner validation and outer test. Final pretraining receives ONLY outer development waveforms, excludes outer test. Never use labels in SSL function. Fresh encoder initialization for every stage and fold.',supervised='Same TCN, head initialization seed, AdamW/lr/class weighting/smoothing/noise/early stopping as previous scratch comparator. Select epochs inner-only then fresh SSL+fine-tune refit on outer development.',representation='Frozen SSL encoder160D -> training-only StandardScaler/PCA16 -> concatenate original36 -> GPU TabICL52. Uses SSL checkpoint before supervised fine-tuning. PCA never fit to queries.',secondary='guarded fusion of baseline36 with SSL fine-tune or SSL52, weight0,.25,.5,.75,1 selected by inner preserved pathological TP, nonincrease pathological->normal, then minFP/maxTP/MacroF1. Original baseline fallback allowed.',gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),source_hashes={str(p):sha256(p) for p in paths},limitations='3 repeated splits of same previously examined468 CTU records. One masked-reconstruction pretext, fixed40epochs, not comprehensive SSL evaluation or external validation. Cached scratch control follows same supervised training protocol. No extra unlabeled CTU records used.')
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');x=torch.tensor(d['x'],device='cuda');yt=torch.tensor(y,device='cuda',dtype=torch.long)
    # Masking invariants, including natural missingness exclusion.
    probe=x[:2].clone();probe[0,2,0:120]=0;masked,mask=corruption(probe);assert torch.all(~mask| (probe[:,2:4]>.5));assert torch.all(masked[:,:2][mask]==0);assert mask.shape==(2,2,7200)
    write_json(OUT/'mask_tests.json',dict(passed=True,natural_missing_targets_excluded=True,masked_input_values_zero=True,labels_not_passed_to_pretrain=True))
    allresults=[];allrows=[];choices=[];pretrained=0;finetuned=0;maxdelta=0.
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(SOURCE/f'repeat_{rep:02d}'/'oof_predictions.npz');np.testing.assert_array_equal(old['record_ids'],ids);pp={n:np.full((468,3),np.nan) for n in TRACKS};pp['baseline36']=old['baseline36'];pp['scratch_tcn']=old['tcn'];foldof=old['fold']
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}';folder.mkdir();dev=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);tr=np.array([lookup[r] for r in fd['inner_train_ids']]);va=np.array([lookup[r] for r in fd['inner_validation_ids']]);assert not set(dev)&set(te) and set(tr)|set(va)==set(dev) and not set(tr)&set(va);assert np.all(foldof[te]==k)
                encoder=pretrain(x[tr],ids[tr],ids[np.r_[va,te]],101000+rep*100+k,folder/'inner_ssl');pretrained+=1
                m,epoch=finetune(x,yt,y,tr,va,encoder,92000+rep*100+k*10,folder/'finetune_selection');pv=probabilities(m,x,va);del m;gc.collect();torch.cuda.empty_cache();finetuned+=1
                pvrep,_=representation_classifier(encoder,x,a['temporal36'],y,tr,va,4000+k,folder/'inner_representation52');inner=np.load(SOURCE/f'repeat_{rep:02d}'/f'fold_{k}'/'validation_predictions.npz');np.testing.assert_array_equal(inner['record_ids'],ids[va]);pb=inner['baseline'];basepred=pb.argmax(1);protected=(y[va]==2)&(basepred==2);pn=int(sum((y[va]==2)&(basepred==0)));vp={'ssl_finetune':pv,'ssl_representation52':pvrep};options=[]
                for n,p in vp.items():
                    for w in [0.,.25,.5,.75,1.]:
                        blend=(1-w)*pb+w*p;pred=blend.argmax(1)
                        if np.all(pred[protected]==2) and sum((y[va]==2)&(pred==0))<=pn:
                            fp=int(sum((y[va]!=2)&(pred==2)));tp=int(sum((y[va]==2)&(pred==2)));options.append(((fp,-tp,-measures(y[va],blend)['macro_f1'],w,n),n,w))
                chosen=min(options);name,w=chosen[1:];choice=dict(repeat=rep,fold=k,fine_tune_epochs=epoch,fusion_model=name,fusion_weight=w,inner_scores={n:measures(y[va],p) for n,p in vp.items()});choices.append(choice);write_json(folder/'selection_lock.json',choice);np.savez_compressed(folder/'validation_predictions.npz',record_ids=ids[va],baseline=pb,**vp)
                del encoder;encoder=pretrain(x[dev],ids[dev],ids[te],102000+rep*100+k,folder/'final_ssl');pretrained+=1
                m,_=finetune(x,yt,y,dev,None,encoder,92000+rep*100+k*10,folder/'finetune_refit',epochs=epoch);pp['ssl_finetune'][te]=probabilities(m,x,te);del m;gc.collect();torch.cuda.empty_cache();finetuned+=1
                m=WaveTCN().cuda();m.load_state_dict(torch.load(folder/'finetune_refit.pt',map_location='cuda',weights_only=False)['model']);maxdelta=max(maxdelta,float(abs(probabilities(m,x,te)-pp['ssl_finetune'][te]).max()));del m;gc.collect();torch.cuda.empty_cache()
                pp['ssl_representation52'][te],queryx=representation_classifier(encoder,x,a['temporal36'],y,dev,te,4000+k,folder/'final_representation52')
                from tabicl import TabICLClassifier
                m=TabICLClassifier.load(folder/'final_representation52.pkl',device='cuda:0');reloadp=m.predict_proba(queryx);reloadp/=reloadp.sum(1,keepdims=True);maxdelta=max(maxdelta,float(abs(reloadp-pp['ssl_representation52'][te]).max()));del m,encoder;gc.collect();torch.cuda.empty_cache()
                pp['guarded_ssl_fusion'][te]=(1-w)*pp['baseline36'][te]+w*pp[name][te]
                write_json(OUT/'status.json',dict(status='running',repeat=rep,fold=k,pretraining_runs=pretrained,finetuning_runs=finetuned,total_gradient_runs=60));print(f'Completed repeat {rep}/3 fold {k}/5: SSL {pretrained}/30, fine-tuning {finetuned}/30',flush=True)
            rr={};basepred=pp['baseline36'].argmax(1)
            for n,p in pp.items():
                assert np.isfinite(p).all();pred=p.argmax(1);lost=(y==2)&(basepred==2)&(pred!=2);new=(y==2)&(basepred!=2)&(pred==2);fp=int(sum((y!=2)&(pred==2)));bfp=int(sum((y!=2)&(basepred==2)));tp=int(sum((y==2)&(pred==2)))
                rr[n]=score3(y,p/p.sum(1,keepdims=True))|dict(path_tp=tp,path_fp=fp,path_to_normal=int(sum((y==2)&(pred==0))),additional_misses=int(sum(lost)),new_path_detected=int(sum(new)),fp_reduced=bfp-fp,strict_goal_met=bool(fp<bfp and not lost.any()),count_goal_met=bool(fp<bfp and tp>=sum((y==2)&(basepred==2))),lost_ids=ids[lost].tolist())
                rows=[dict(repeat=rep,seed=plan['split_seed'],fold=int(foldof[i]),record_id=int(r),true_class=int(y[i]),baseline_prediction=int(basepred[i]),predicted_class=int(pred[i]),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2]),method=n) for i,r in enumerate(ids)];write_csv(root/f'{n}_predictions.csv',rows);allrows.extend(rows)
            np.savez_compressed(root/'oof_predictions.npz',record_ids=ids,fold=foldof,**pp);allresults.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr)
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h,p
    assert pretrained==30 and finetuned==30 and maxdelta<1e-6 and not NETWORK_ATTEMPTS
    write_json(OUT/'results.json',allresults);write_csv(OUT/'all_predictions.csv',allrows);write_json(OUT/'selections.json',choices);write_json(OUT/'audit.json',dict(passed=True,gpu=protocol['gpu'],ssl_gradient_runs=pretrained,supervised_gradient_runs=finetuned,tabicl_context_fits=30,final_classifiers_reloaded=30,reload_difference=maxdelta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,ssl_no_labels=True,test_excluded_from_all_pretraining=True,inner_validation_excluded_from_inner_pretraining=True));write_json(OUT/'status.json',dict(status='complete'));print('Self-supervised CTU experiment complete.',flush=True)
if __name__=='__main__':main()
