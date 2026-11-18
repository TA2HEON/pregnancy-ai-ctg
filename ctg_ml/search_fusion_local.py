"""Predefined CNN / signal-feature fusion candidates, same nested folds as tabular search."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from ctg.data import load_config, load_dataset, sha256, write_json, write_csv
from ctg.hybrid import TraceEncoder
from ctg.pipeline import seed_all
from evaluate_neural_local import publish, validate_folds
from search_local_models import choose_models, metrics, threshold_choice

ROOT=Path(__file__).resolve().parent
EPOCHS=[8,16,24,40]


class FusionCNN(nn.Module):
    def __init__(self, n_features):
        super().__init__(); self.encoder=TraceEncoder()
        self.feature_encoder=nn.Sequential(nn.Linear(n_features,32),nn.ReLU(),nn.Dropout(.5)) if n_features else None
        self.head=nn.Sequential(nn.Dropout(.5),nn.Linear(96 if n_features else 64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self, x, features):
        signal=self.encoder(x)
        if self.feature_encoder is not None:signal=torch.cat([signal,self.feature_encoder(features)],dim=1)
        return self.head(signal).squeeze(1)


def predict(model,x,features,indices,device):
    model.eval();values=[]
    with torch.inference_mode():
        for start in range(0,len(indices),32):
            j=indices[start:start+32]
            values.append(torch.sigmoid(model(torch.from_numpy(x[j]).to(device),torch.from_numpy(features[j]).to(device))).cpu().numpy())
    return np.concatenate(values)


def train(x,features,y,tr,va,seed,epochs,device,on_epoch):
    seed_all(seed)
    prep=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()) if features.shape[1] else None
    ff=prep.fit(features[tr]).transform(features).astype(np.float32) if prep else features
    model=FusionCNN(ff.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(ff[tr]),torch.tensor(y[tr],dtype=torch.float32)),
        batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(seed))
    weights=torch.tensor(len(tr)/(2*np.bincount(y[tr],minlength=2)),dtype=torch.float32,device=device)
    loss_fn=nn.BCEWithLogitsLoss(reduction='none');predictions={}
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for xb,fb,yb in loader:
            xb,fb,yb=xb.to(device),fb.to(device),yb.to(device);opt.zero_grad(set_to_none=True)
            loss=(loss_fn(model(xb,fb),yb)*weights[yb.long()]).mean();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach())*len(yb)
        if va is not None and epoch in EPOCHS:predictions[epoch]=predict(model,x,ff,va,device)
        on_epoch(epoch,total/len(tr))
    return model,prep,predictions


def run(root,source):
    root=Path(root).resolve();source=Path(source).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('New directory required')
    state=dict(status='preparing',started_at=time.time(),completed_runs=0,total_runs=45,
        message='로컬 GPU · CNN과 파형+통계 특징 결합 모델',current='',fits=[],results={});publish(root,state)
    try:
        d,ds=load_dataset(load_config(ROOT/'config.json'));x=d['x'];ids=d['record_ids'];y=(d['y']!=0).astype(int)
        base=json.loads((source/'protocol.json').read_text(encoding='utf-8'));assert base['dataset_sha256']==ds['dataset_sha256']
        fdata=np.load(source/'features.npz');np.testing.assert_array_equal(ids,fdata['record_ids'])
        features={'signal':np.empty((len(ids),0),dtype=np.float32),'fusion26':fdata['no_event26'],'fusion34':fdata['all34']}
        extra=[dict(id=f'n{i:03d}',family='cnn_fusion',feature=name,epochs=epoch) for i,(name,epoch) in
            enumerate((name,epoch) for name in features for epoch in EPOCHS)]
        specs=base['candidates']+extra;folds=validate_folds(ids,base['folds']);lookup={int(r):i for i,r in enumerate(ids)}
        protocol=dict(dataset_sha256=ds['dataset_sha256'],code_sha256=sha256(__file__),source_protocol_sha256=sha256(source/'protocol.json'),
            neural_candidates=extra,folds=base['folds'],inner_folds=base['inner_folds'],
            train=dict(lr=.0003,weight_decay=.01,dropout=.5,batch_size=16,balanced_loss=True,checkpoint_epochs=EPOCHS),
            selection='Same inner OOF selection rule as tabular search, over combined tabular+neural candidates. Fixed epochs selected using inner folds only.',
            primary='ensemble_tuned',preprocessing='No waveform interpolation, augmentation or label changes. Train-only median/scaling of derived features.',
            local_only=True,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
        write_json(root/'protocol.json',protocol);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        state.update(status='training',message=f'로컬 {protocol["device"]} · CNN 3종 × 내부 3분할 × 외부 5분할');publish(root,state)
        for k,plan in enumerate(base['inner_folds'],1):
            out=root/f'fold_{k}';out.mkdir();dev=np.array([lookup[r] for r in plan['development_ids']]);positions={j:i for i,j in enumerate(dev)}
            matrix=np.full((len(dev),len(extra)),np.nan);histories=[]
            for name in features:
                for j,split in enumerate(plan['splits']):
                    tr=np.array([lookup[r] for r in split['train']]);va=np.array([lookup[r] for r in split['validation']])
                    assert not set(ids[tr])&set(ids[va]) and not set(ids[np.r_[tr,va]])&set(ids[folds[k-1]['test']])
                    history=[]
                    def update(epoch,loss):
                        history.append(dict(epoch=epoch,train_loss=loss))
                        state['current']=f'{name} · 외부 {k}/5 · 내부 {j+1}/3 · epoch {epoch}/40';publish(root,state)
                    _,_,pp=train(x,features[name],y,tr,va,4000+k*10+j,40,device,update)
                    for col,spec in enumerate(extra):
                        if spec['feature']==name:matrix[[positions[v] for v in va],col]=pp[spec['epochs']]
                    histories.append(dict(feature=name,inner_fold=j+1,history=history));state['completed_runs']+=1;publish(root,state)
                print(f'neural outer={k} feature={name} completed',flush=True)
            assert np.isfinite(matrix).all();np.savez_compressed(out/'neural_inner_oof.npz',record_ids=ids[dev],probabilities=matrix,y=y[dev])
            write_json(out/'histories.json',histories)
            # Wait for source inner OOF only; never read its outer scores to select a model.
            if not (source/f'fold_{k}/inner_oof.npz').exists():raise RuntimeError('Run tabular search to completion first')
            classical=np.load(source/f'fold_{k}/inner_oof.npz');np.testing.assert_array_equal(classical['record_ids'],ids[dev])
            combined=np.column_stack([classical['probabilities'],matrix]);selection=choose_models(specs,combined,y[dev])
            write_json(out/'selection.json',selection)
            used=sorted(set(np.flatnonzero(selection['ensemble_weights']).tolist()+[selection['single_index'],selection['loss_single_index']]))
            artifacts=[]
            for i in used:
                spec=specs[i]
                if i<len(base['candidates']):
                    # A candidate not selected by the old ensemble still needs a local refit here.
                    from search_local_models import fit_model
                    model=fit_model(spec,fdata[spec['feature']],y,dev,3000+k);path=out/(spec['id']+'.joblib');joblib.dump(model,path)
                else:
                    def update(epoch,loss):
                        state['current']=f'{spec["id"]} · 외부 {k}/5 · 최종 재학습 epoch {epoch}/{spec["epochs"]}';publish(root,state)
                    model,prep,_=train(x,features[spec['feature']],y,dev,None,5000+k,spec['epochs'],device,update)
                    path=out/(spec['id']+'.pt');torch.save(model.cpu().state_dict(),path)
                    joblib.dump(prep,out/(spec['id']+'_preprocess.joblib'))
                artifacts.append(dict(index=i,id=spec['id'],path=path.name,sha256=sha256(path),train_ids=ids[dev].tolist()))
            write_json(out/'models.json',artifacts)
        lock={str(p.relative_to(root)):sha256(p) for p in root.glob('fold_*/*') if p.suffix in ['.json','.pt','.joblib']}
        write_json(root/'selection_lock.json',lock);state.update(status='evaluating',current='모든 선택 완료 · 외부 테스트 평가');publish(root,state)
        outputs={name:[] for name in ['ensemble_tuned','single_tuned','ensemble_half','single_logloss_half']}
        for k,f in enumerate(folds,1):
            out=root/f'fold_{k}';sel=json.loads((out/'selection.json').read_text());predictions={}
            for artifact in json.loads((out/'models.json').read_text()):
                i=artifact['index'];spec=specs[i];path=out/artifact['path'];assert sha256(path)==artifact['sha256']
                assert not set(artifact['train_ids'])&set(ids[f['test']].tolist())
                if i<len(base['candidates']):predictions[i]=joblib.load(path).predict_proba(fdata[spec['feature']][f['test']])[:,1]
                else:
                    prep=joblib.load(out/(spec['id']+'_preprocess.joblib'));ff=features[spec['feature']]
                    if prep:ff=prep.transform(ff).astype(np.float32)
                    model=FusionCNN(ff.shape[1]);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.to(device)
                    predictions[i]=predict(model,x,ff,f['test'],device)
            blend=sum(predictions[i]*w for i,w in enumerate(sel['ensemble_weights']) if w>0)
            variants=dict(ensemble_tuned=(blend,sel['ensemble_threshold']),ensemble_half=(blend,.5),
                single_tuned=(predictions[sel['single_index']],sel['single_threshold']),single_logloss_half=(predictions[sel['loss_single_index']],.5))
            for name,(pp,t) in variants.items():
                outputs[name]+=[dict(record_id=int(ids[j]),fold=k,true_class=int(y[j]),review_score=float(p),threshold=t,predicted_class=int(p>=t)) for j,p in zip(f['test'],pp)]
        for name,rows in outputs.items():
            rows.sort(key=lambda r:r['record_id']);assert len({r['record_id'] for r in rows})==len(ids)
            state['results'][name]=metrics(np.array([r['true_class'] for r in rows]),np.array([r['review_score'] for r in rows]),np.array([r['predicted_class'] for r in rows]))
            state['results'][name]['fold_accuracy']=[float(np.mean([r['true_class']==r['predicted_class'] for r in rows if r['fold']==k])) for k in range(1,6)]
            write_csv(root/(name+'_oof_predictions.csv'),rows)
        assert all(sha256(root/p)==digest for p,digest in lock.items())
        write_json(root/'results.json',state['results']);write_json(root/'audit.json',dict(passed=True,test_once=True,saved_models_reloaded=True,selection_lock_unchanged=True,neural_inner_fits=45,neural_epochs=1800))
        state.update(status='complete',finished_at=time.time(),message='CNN·특징 결합 및 통합 앙상블 로컬 평가 완료');publish(root,state)
        html=(ROOT/'search_dashboard.html').read_text(encoding='utf-8').replace('const FROZEN=null;',
            'const FROZEN='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';')
        (root/'snapshot.html').write_text(html,encoding='utf-8');print(json.dumps(state['results'],indent=2),flush=True)
    except BaseException as exc:
        state.update(status='failed',message=f'{type(exc).__name__}: {exc}');publish(root,state);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--source',required=True)
    args=parser.parse_args();run(args.output,args.source)
