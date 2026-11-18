"""GPU gradient training of raw CTG TCN/Transformer with locked patient-level CV."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import json,time,gc,random,shutil
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from ctg.data import load_dataset,load_config,write_json,write_csv,sha256
from ctg.waveform_models import build
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from search_ctg_methods_gpu import fit,predict,measures
from train_threeclass_gpu import score3
from retest_falsepath19 import scores
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/raw_waveform_comparison_20261027'
SOURCE=ROOT/'runs/consensus_repeated_splits_20261027'
NAMES=['tcn','patch_transformer']
TRACKS=['baseline36','tcn','patch_transformer','raw_selected','guarded_fusion']
MAX_EPOCHS=50

def seed(v):
    random.seed(v);np.random.seed(v);torch.manual_seed(v);torch.cuda.manual_seed_all(v)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
def probability(m,x,ix):
    m.eval();p=[]
    with torch.inference_mode():
        for k in range(0,len(ix),32):p.append(torch.softmax(m(x[ix[k:k+32]]),1).cpu().numpy())
    return np.concatenate(p).astype(float)
def train(name,x,yt,y,tr,va,random_seed,path,epochs=None):
    seed(random_seed);m=build(name).cuda();lr=.0007 if name=='tcn' else .0004
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=MAX_EPOCHS,eta_min=lr*.1)
    counts=np.bincount(y[tr],minlength=3);weights=np.sqrt(len(tr)/(3*counts));weights/=weights.mean();criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device='cuda',dtype=torch.float32),label_smoothing=.02)
    history=[];bestkey=None;bestepoch=0;stale=0;train_gpu=True;start=time.time();parameter_count=sum(p.numel() for p in m.parameters())
    limit=epochs if epochs is not None else MAX_EPOCHS
    for epoch in range(1,limit+1):
        m.train();order=np.random.permutation(tr);loss_sum=0.
        for k in range(0,len(order),32):
            ix=order[k:k+32];batch=x[ix].clone();noise=torch.randn_like(batch[:,:2])*.01;batch[:,:2]+=noise*batch[:,2:4]
            opt.zero_grad(set_to_none=True);logits=m(batch);loss=criterion(logits,yt[ix]);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);parameter=next(m.parameters());assert parameter.is_cuda and parameter.grad is not None and parameter.grad.is_cuda;opt.step();loss_sum+=float(loss.detach())*len(ix)
        schedule.step();row=dict(epoch=epoch,training_loss=loss_sum/len(tr),lr=float(opt.param_groups[0]['lr']))
        if va is not None:
            p=probability(m,x,va);metric=measures(y[va],p);row.update(validation=metric);key=(metric['macro_f1'],-metric['logloss'])
            if bestkey is None or key>bestkey:
                bestkey=key;bestepoch=epoch;stale=0;torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=epoch,model_name=name,seed=random_seed),path.with_suffix('.pt'))
            else:stale+=1
        history.append(row)
        if epoch%10==0:print(f'{path.parent.name}/{path.stem}: epoch {epoch}, loss {row["training_loss"]:.4f}',flush=True)
        if va is not None and epoch>=12 and stale>=10:break
    if va is None:
        bestepoch=limit;torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),epoch=limit,model_name=name,seed=random_seed),path.with_suffix('.pt'))
    else:m.load_state_dict(torch.load(path.with_suffix('.pt'),map_location='cuda',weights_only=False)['model'])
    write_json(path.with_suffix('.json'),dict(model=name,parameter_count=parameter_count,seed=random_seed,training_indices=tr.tolist(),validation_indices=None if va is None else va.tolist(),best_epoch=bestepoch,epochs_completed=len(history),history=history,weights=weights.tolist(),device='cuda:0',gradient_device_verified=train_gpu,seconds=time.time()-start,optimizer='AdamW',input_shape=[4,7200]))
    return m,bestepoch

def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    OUT.mkdir(exist_ok=False);d,ds=load_dataset(load_config(ROOT/'config.json'));a=np.load(ROOT/'runs/falsepath19_20261027/features.npz');ids=d['record_ids'];y=d['y'];np.testing.assert_array_equal(ids,a['record_ids']);np.testing.assert_array_equal(y,a['y']);lookup={int(r):i for i,r in enumerate(ids)}
    source=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'));plans=source['plans'][:3]
    for rep,plan in enumerate(plans,1):
        for fd in plan['folds']:
            dev=np.array([lookup[r] for r in fd['train_ids']]);tr,va=train_test_split(dev,test_size=.2,stratify=y[dev],random_state=91000+rep*10+fd['fold']);fd['inner_train_ids']=ids[tr].tolist();fd['inner_validation_ids']=ids[va].tolist()
    paths=[ROOT/'artifacts/step2_plurality/dataset.npz',ROOT/'runs/falsepath19_20261027/features.npz',ROOT/'ctg/waveform_models.py',Path(__file__)]
    protocol=dict(plans=plans,architectures=NAMES,tracks=TRACKS,max_epochs=50,early_stopping='inner validation Macro-F1 then logloss; patience10, minimum12 epochs',refit='From scratch on all outer development records for selected number of epochs; original optimizer schedule T_max50 unchanged. No outer-test early stopping.',input='Full30min at4Hz, four channels FHR,UC,FHR_valid,UC_valid. Original fixed engineering scaling. No interpolation or label/window changes. Masks included. Patch model flattens every raw sample within20s patches; no precomputed waveform summary features.',training='CUDA gradient learning from random initialization. Train-only Gaussian noise .01 normalized units on valid value channels; masks unchanged. AdamW, sqrt inverse class weights, label smoothing .02, grad clip1. Batch32.',primary='raw_selected: architecture chosen on inner validation Macro-F1. Both fixed architectures reported.',secondary='guarded_fusion: mix inner raw+TabICL probabilities using weight0,.25,.5,.75,1; retain all baseline pathological TPs on inner validation, no increase pathological->normal, minimize FP then maximize TP then Macro-F1. Baseline fallback weight0. Outer rule locked before predicting that fold.',baseline='Existing temporal36 OOF probabilities from exact matching split/seed. Inner fusion baseline independently fit only on inner training IDs.',gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),source_hashes={str(p):sha256(p) for p in paths},limitations='Repeated previously inspected CTU cohort. Three repeat seeds, 15 held-out folds. Small randomly initialized models, not proof all waveform learning fails. Records are split before training; no patch-level train/test mixing.')
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');x=torch.tensor(d['x'],device='cuda');yt=torch.tensor(y,device='cuda',dtype=torch.long);allresults=[];allrows=[];maxdelta=0.;trained=0;choices=[]
    # Smoke check shape, finite gradients, and mask-channel input on both architectures.
    for name in NAMES:
        m=build(name).cuda();z=m(x[:2]);assert z.shape==(2,3) and torch.isfinite(z).all();z.sum().backward();assert next(m.parameters()).grad.is_cuda;del m
    write_json(OUT/'model_smoke_tests.json',dict(passed=True,input_shape=list(x.shape),output_classes=3,finite_outputs=True,cuda_gradients=True))
    with threadpool_limits(limits=8):
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir();old=np.load(SOURCE/f'repeat_{rep:02d}'/'oof_scores.npz');np.testing.assert_array_equal(old['record_ids'],ids);pp={n:np.full((468,3),np.nan) for n in TRACKS};pp['baseline36']=old['base'];foldnum=np.full(468,-1)
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}';folder.mkdir();dev=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);tr=np.array([lookup[r] for r in fd['inner_train_ids']]);va=np.array([lookup[r] for r in fd['inner_validation_ids']]);assert not set(tr)&set(va) and set(tr)|set(va)==set(dev) and not set(dev)&set(te);assert np.all(old['fold'][te]==k);foldnum[te]=k
                spec=dict(family='tabicl',feature='temporal36',mode='hard',id='temporal36');base_model=fit(spec,a['temporal36'],y,a['vote_targets'],tr,4000+k,folder/'inner_baseline36');vpbase=predict(spec,base_model,a['temporal36'][va]);del base_model;gc.collect();torch.cuda.empty_cache();vp={};epochs={}
                for j,name in enumerate(NAMES):
                    m,ep=train(name,x,yt,y,tr,va,92000+rep*100+k*10+j,folder/f'{name}_selection');vp[name]=probability(m,x,va);epochs[name]=ep;del m;gc.collect();torch.cuda.empty_cache();trained+=1
                selected=max(NAMES,key=lambda n:(measures(y[va],vp[n])['macro_f1'],-measures(y[va],vp[n])['logloss']));basepred=vpbase.argmax(1);protected=(y[va]==2)&(basepred==2);normalmiss=int(sum((y[va]==2)&(basepred==0)));options=[]
                for name in NAMES:
                    for w in [0.,.25,.5,.75,1.]:
                        blend=(1-w)*vpbase+w*vp[name];pred=blend.argmax(1);lost=int(sum(protected&(pred!=2)));pn=int(sum((y[va]==2)&(pred==0)))
                        if lost==0 and pn<=normalmiss:
                            fp=int(sum((y[va]!=2)&(pred==2)));tp=int(sum((y[va]==2)&(pred==2)));options.append(((fp,-tp,-measures(y[va],blend)['macro_f1'],w,NAMES.index(name)),name,w))
                choice=min(options);name,w=choice[1:];selection=dict(repeat=rep,fold=k,selected_raw=selected,epochs=epochs,fusion_model=name,fusion_weight=w,inner_scores={n:measures(y[va],p) for n,p in vp.items()},inner_baseline=measures(y[va],vpbase));choices.append(selection);write_json(folder/'selection_lock.json',selection);np.savez_compressed(folder/'validation_predictions.npz',record_ids=ids[va],baseline=vpbase,**vp)
                for j,n in enumerate(NAMES):
                    m,_=train(n,x,yt,y,dev,None,92000+rep*100+k*10+j,folder/f'{n}_refit',epochs=epochs[n]);pp[n][te]=probability(m,x,te);del m;gc.collect();torch.cuda.empty_cache();m=build(n).cuda();m.load_state_dict(torch.load(folder/f'{n}_refit.pt',map_location='cuda',weights_only=False)['model']);p2=probability(m,x,te);maxdelta=max(maxdelta,float(abs(p2-pp[n][te]).max()));del m;gc.collect();torch.cuda.empty_cache();trained+=1
                pp['raw_selected'][te]=pp[selected][te];pp['guarded_fusion'][te]=(1-w)*pp['baseline36'][te]+w*pp[name][te]
                write_json(OUT/'status.json',dict(status='running',repeat=rep,fold=k,gradient_training_runs=trained,total_gradient_runs=60));print(f'Completed repeat {rep}/3 fold {k}/5; {trained}/60 gradient runs',flush=True)
            rr={};oldpred=pp['baseline36'].argmax(1);ok=a['binary_y']>=0
            for name,p in pp.items():
                assert np.isfinite(p).all();pred=p.argmax(1);lost=(y==2)&(oldpred==2)&(pred!=2);new=(y==2)&(oldpred!=2)&(pred==2);fp=int(sum((y!=2)&(pred==2)));oldfp=int(sum((y!=2)&(oldpred==2)))
                rr[name]=score3(y,p)|dict(path_fp=fp,path_tp=int(sum((y==2)&(pred==2))),path_to_normal=int(sum((y==2)&(pred==0))),additional_misses=int(sum(lost)),new_path_detected=int(sum(new)),lost_ids=ids[lost].tolist(),new_path_ids=ids[new].tolist(),fp_reduced=oldfp-fp,strict_goal_met=bool(fp<oldfp and not lost.any()),count_goal_met=bool(fp<oldfp and sum((y==2)&(pred==2))>=sum((y==2)&(oldpred==2))),binary_accuracy=float(np.mean((p[ok,1:].sum(1)>=.5)==a['binary_y'][ok])))
                rows=[dict(repeat=rep,seed=plan['split_seed'],fold=int(foldnum[i]),record_id=int(r),true_class=int(y[i]),baseline_prediction=int(oldpred[i]),predicted_class=int(pred[i]),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2]),method=name) for i,r in enumerate(ids)];write_csv(root/f'{name}_predictions.csv',rows);allrows.extend(rows)
            np.savez_compressed(root/'oof_predictions.npz',record_ids=ids,fold=foldnum,**pp);allresults.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr)
    for p,h in protocol['source_hashes'].items():assert sha256(p)==h,p
    assert trained==60 and maxdelta<1e-6 and not NETWORK_ATTEMPTS
    write_json(OUT/'results.json',allresults);write_csv(OUT/'all_predictions.csv',allrows);write_json(OUT/'selections.json',choices);write_json(OUT/'audit.json',dict(passed=True,gpu=protocol['gpu'],gradient_training_runs=60,inner_tabicl_fits=15,final_neural_models_reloaded=30,reload_difference=maxdelta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,test_not_used_for_epoch_or_model_selection=True));write_json(OUT/'status.json',dict(status='complete',gradient_training_runs=trained));print('All raw-waveform comparisons complete.',flush=True)
if __name__=='__main__':main()
