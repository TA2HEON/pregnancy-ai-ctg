"""Alternative architectures on unchanged 36 features; nested conservative vetoes."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import gc,json,shutil
from pathlib import Path
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from ctg.data import write_json,write_csv,sha256
from evaluate_tabicl_local import disable_network,NETWORK_ATTEMPTS
from retest_falsepath19 import scores
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'runs/consensus_repeated_splits_20261027'
FEATURES=ROOT/'runs/falsepath19_20261027/features.npz'
OUT=ROOT/'runs/alternative_guards_20261027'
MODELS=['xgb_pair','cat_pair','gaussian_pair']
TRACKS=['baseline',*[n+'_fixed' for n in MODELS],*[n+'_protected' for n in MODELS],'protected_two_of_three','protected_all_three']

def prepare_numeric(x):
    median=np.nanmedian(x,axis=0);median=np.nan_to_num(median,nan=0);xx=np.where(np.isfinite(x),x,median);scale=np.std(xx,axis=0);scale=np.maximum(scale,1e-4)
    return median,scale
def train(name,x,y,train_ids,seed,path):
    tr=train_ids[y[train_ids]>0];yy=(y[tr]==2).astype(int);xx=x[tr];median,scale=prepare_numeric(xx);xx=np.where(np.isfinite(xx),xx,median)
    np.savez(path.with_suffix('.preprocess.npz'),median=median,scale=scale)
    if name=='xgb_pair':
        m=xgb.train(dict(objective='binary:logistic',device='cuda:0',tree_method='hist',max_depth=2,eta=.035,min_child_weight=6,reg_lambda=12,subsample=1.,colsample_bytree=1.,seed=seed,nthread=8),xgb.DMatrix(xx,label=yy),num_boost_round=300)
        assert json.loads(m.save_config())['learner']['generic_param']['device'].startswith('cuda');m.save_model(str(path.with_suffix('.ubj')))
    elif name=='cat_pair':
        m=CatBoostClassifier(iterations=300,depth=3,learning_rate=.035,l2_leaf_reg=12,loss_function='Logloss',task_type='GPU',devices='0',thread_count=8,random_seed=seed,verbose=False,allow_writing_files=False);m.fit(xx,yy);assert m.get_param('task_type')=='GPU';m.save_model(str(path.with_suffix('.cbm')))
    else:
        z=torch.tensor(np.clip((xx-median)/scale,-8,8),device='cuda',dtype=torch.float64);label=torch.tensor(yy,device='cuda');means=torch.stack([z[label==c].mean(0) for c in [0,1]]);center=z-means[label];cov=center.T@center/max(len(z)-2,1);cov=.3*cov+.7*torch.diag(torch.diag(cov))+torch.eye(z.shape[1],device='cuda',dtype=z.dtype)*.01;precision=torch.linalg.inv(cov);m=(means,precision)
        np.savez(path.with_suffix('.gaussian.npz'),means=means.cpu().numpy(),precision=precision.cpu().numpy())
    write_json(path.with_suffix('.json'),dict(model=name,seed=seed,training_indices=tr.tolist(),class_counts=np.bincount(yy).tolist(),device='cuda:0',features=36))
    return m,median,scale
def predict(name,pack,x):
    m,median,scale=pack;xx=np.where(np.isfinite(x),x,median)
    if name=='xgb_pair':p=m.predict(xgb.DMatrix(xx))
    elif name=='cat_pair':p=m.predict_proba(xx)[:,1]
    else:
        means,precision=m;z=torch.tensor(np.clip((xx-median)/scale,-8,8),device='cuda',dtype=torch.float64);delta=z[:,None,:]-means[None,:,:];dist=torch.einsum('ncd,de,nce->nc',delta,precision,delta);p=torch.sigmoid((dist[:,0]-dist[:,1])/(2*np.sqrt(x.shape[1]))).cpu().numpy()
    assert np.isfinite(p).all();return np.asarray(p,dtype=float)
def reload(name,path):
    prep=np.load(path.with_suffix('.preprocess.npz'))
    if name=='xgb_pair':m=xgb.Booster();m.load_model(str(path.with_suffix('.ubj')));m.set_param({'device':'cuda:0'})
    elif name=='cat_pair':m=CatBoostClassifier();m.load_model(str(path.with_suffix('.cbm')))
    else:
        g=np.load(path.with_suffix('.gaussian.npz'));m=(torch.tensor(g['means'],device='cuda'),torch.tensor(g['precision'],device='cuda'))
    return m,prep['median'],prep['scale']
def decide(old,s,thresholds):
    outputs={'baseline':old.copy()};votes=np.column_stack([s[n]<thresholds[n] for n in MODELS])
    for name in MODELS:
        for label,threshold in [('fixed',.1),('protected',thresholds[name])]:
            p=old.copy();p[(old==2)&(s[name]<threshold)]=1;outputs[name+'_'+label]=p
    for name,number in [('protected_two_of_three',2),('protected_all_three',3)]:
        p=old.copy();p[(old==2)&(votes.sum(1)>=number)]=1;outputs[name]=p
    return outputs

def main():
    assert torch.cuda.is_available();disable_network();torch.set_num_threads(8);OUT.mkdir(exist_ok=False)
    a=np.load(FEATURES);ids=a['record_ids'];y=a['y'];x=a['temporal36'];lookup={int(r):i for i,r in enumerate(ids)};prior=json.loads((SOURCE/'protocol.json').read_text(encoding='utf-8'));plans=prior['plans'][:5];hashes={str(p):sha256(p) for p in [FEATURES,SOURCE/'protocol.json',Path(__file__)]}
    for rep in range(1,6):hashes[str(SOURCE/f'repeat_{rep:02d}'/'oof_scores.npz')]=sha256(SOURCE/f'repeat_{rep:02d}'/'oof_scores.npz')
    protocol=dict(plans=plans,models=MODELS,tracks=TRACKS,primary='protected_two_of_three',threshold_rule='For each model use min(0.10, 0.5 * minimum score across ALL pathological records in pooled inner OOF). Strict less-than. No baseline TP subset conditioning. Thresholds frozen before outer predictions.',fixed_comparators='Path score <0.10; 3 individual architectures, diagnostic aggressive comparator, not selected on outer results.',features='Unchanged temporal36; pairwise models train on suspicious/pathological training records only. No record ID, outcome, expert vote fraction, or new waveform feature is an input.',models_detail=dict(xgb_pair='GPU binary logistic trees, 300 rounds, depth2, eta.035, minchild6, lambda12',cat_pair='GPU binary Logloss, 300 rounds, depth3, lr.035, l2=12',gaussian_pair='CUDA shrinkage common covariance Gaussian discriminant, 0.3 full +0.7 diagonal +.01I, equal priors, standardized clipped8; sigmoid score not calibrated probability'),folds='5 repeated seeds from prior fixed comparison, 5 outer folds each. Fresh three inner folds for auxiliary scores. Cached baseline is exact matching fold/seed. All 300 new model fits use CUDA; CPU only data prep/metrics.',goal='No new pathological miss relative to temporal36 baseline AND pathological false positives reduced for each whole-cohort repeat.',limitations='Previously inspected CTU cohort and partition choices. Nested threshold fitting prevents direct test threshold selection but does not constitute independent validation. Finite inner minimum cannot guarantee outer sensitivity.',source_hashes=hashes,gpu=torch.cuda.get_device_name(0),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write_json(OUT/'protocol.json',protocol);shutil.copy2(__file__,OUT/'runner.py');selections=[];fits=0;maxdelta=0.
    with threadpool_limits(limits=8):
        # All thresholds for all 25 folds fixed before generating new outer predictions.
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';root.mkdir()
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}';folder.mkdir();(folder/'inner').mkdir();(folder/'final').mkdir();dev=np.array([lookup[r] for r in fd['train_ids']]);test=set(fd['test_ids']);assert not set(ids[dev])&test
                inner={n:np.full(len(dev),np.nan) for n in MODELS};innerplans=[]
                for j,(ti,vi) in enumerate(StratifiedKFold(3,shuffle=True,random_state=70000+rep*100+k).split(dev,y[dev]),1):
                    tr=dev[ti];va=dev[vi];assert not set(tr)&set(va);innerplans.append(dict(train_ids=ids[tr].tolist(),validation_ids=ids[va].tolist()))
                    for name in MODELS:
                        m=train(name,x,y,tr,80000+rep*100+k*10+j,folder/'inner'/f'{name}_{j}');inner[name][vi]=predict(name,m,x[va]);del m;gc.collect();torch.cuda.empty_cache();fits+=1
                assert all(np.isfinite(p).all() for p in inner.values());thresholds={n:float(min(.1,.5*np.min(inner[n][y[dev]==2]))) for n in MODELS}
                assert all(np.all(inner[n][y[dev]==2]>=thresholds[n]) for n in MODELS)
                selection=dict(repeat=rep,fold=k,thresholds=thresholds,inner_folds=innerplans,inner_path_count=int(sum(y[dev]==2)),inner_path_score_min={n:float(np.min(inner[n][y[dev]==2])) for n in MODELS});selections.append(selection);write_json(folder/'selection.json',selection);np.savez_compressed(folder/'inner_scores.npz',record_ids=ids[dev],**inner)
                write_json(OUT/'status.json',dict(status='inner',fits=fits,total_fits=300,repeat=rep,fold=k));print(f'Inner protection repeat {rep}/5 fold {k}/5 ({fits}/300 fits)',flush=True)
        write_json(OUT/'selection_lock.json',dict(selections=selections,locked_before_new_outer_predictions=True));allresults=[];allpredictions=[]
        for rep,plan in enumerate(plans,1):
            root=OUT/f'repeat_{rep:02d}';priorp=np.load(SOURCE/f'repeat_{rep:02d}'/'oof_scores.npz');np.testing.assert_array_equal(ids,priorp['record_ids']);old=priorp['base'].argmax(1);outputs={n:np.full(468,-1) for n in TRACKS};ss={n:np.full(468,np.nan) for n in MODELS};foldnum=np.full(468,-1)
            for fd in plan['folds']:
                k=fd['fold'];folder=root/f'fold_{k}'/'final';tr=np.array([lookup[r] for r in fd['train_ids']]);te=np.array([lookup[r] for r in fd['test_ids']]);assert np.all(priorp['fold'][te]==k);foldnum[te]=k
                for name in MODELS:
                    path=folder/name;m=train(name,x,y,tr,fd['model_seed'],path);ss[name][te]=predict(name,m,x[te]);del m;gc.collect();torch.cuda.empty_cache();m=reload(name,path);pp=predict(name,m,x[te]);maxdelta=max(maxdelta,float(np.max(abs(pp-ss[name][te]))));del m;gc.collect();torch.cuda.empty_cache();fits+=1
                selected=next(z for z in selections if z['repeat']==rep and z['fold']==k);preds=decide(old[te],{n:ss[n][te] for n in MODELS},selected['thresholds'])
                for n,p in preds.items():outputs[n][te]=p
                print(f'Outer test repeat {rep}/5 fold {k}/5 ({fits}/300 fits)',flush=True)
                write_json(OUT/'status.json',dict(status='outer',fits=fits,total_fits=300,repeat=rep,fold=k))
            np.savez_compressed(root/'outer_scores.npz',record_ids=ids,fold=foldnum,baseline=priorp['base'],**ss);rr={}
            for name,p in outputs.items():
                assert np.all(p>=0) and np.array_equal(p==0,old==0) and np.all(p[old!=2]==old[old!=2]);downgraded=(old==2)&(p==1);lost=(y==2)&downgraded;fixed=(y!=2)&downgraded
                rr[name]=scores(y,p)|dict(fp_reduced=int(sum(fixed)),additional_path_misses=int(sum(lost)),goal_met=bool(sum(fixed)>0 and sum(lost)==0),lost_ids=ids[lost].tolist(),corrected_ids=ids[fixed].tolist())
                rows=[dict(repeat=rep,seed=plan['split_seed'],fold=int(foldnum[i]),record_id=int(r),true_class=int(y[i]),baseline_prediction=int(old[i]),predicted_class=int(p[i]),method=name) for i,r in enumerate(ids)];write_csv(root/f'{name}_predictions.csv',rows);allpredictions.extend(rows)
            allresults.append(dict(repeat=rep,seed=plan['split_seed'],methods=rr));write_json(root/'results.json',rr)
    assert fits==300 and maxdelta<1e-6 and not NETWORK_ATTEMPTS
    for p,h in hashes.items():assert sha256(p)==h,p
    write_json(OUT/'results.json',allresults);write_csv(OUT/'all_predictions.csv',allpredictions);write_json(OUT/'audit.json',dict(passed=True,gpu=protocol['gpu'],fits=fits,final_models_reloaded=75,max_reload_delta=maxdelta,network_attempts=NETWORK_ATTEMPTS,source_hashes_unchanged=True,all_thresholds_locked=True,baseline_predictions_reused_only_on_identical_test_splits=True));write_json(OUT/'status.json',dict(status='complete',fits=fits,total_fits=300));print('Completed all five repeated comparisons.',flush=True)
if __name__=='__main__':main()
