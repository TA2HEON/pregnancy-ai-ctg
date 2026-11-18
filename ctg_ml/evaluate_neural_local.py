"""Local-only fixed-fold neural comparison with live JSON progress."""
import argparse
import csv
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import log_loss
from ctg.data import load_config,load_dataset,sha256,write_json,write_csv
from ctg.pipeline import seed_all
from ctg.binary_resnet import build_model
from evaluate_binary import evaluate

ROOT=Path(__file__).resolve().parent


def validate_folds(ids,folds):
    lookup={int(r):j for j,r in enumerate(ids)}
    if len(lookup)!=len(ids) or len(folds)!=5:raise ValueError('Expected unique IDs and five folds')
    splits=[];seen=np.zeros(len(ids),int)
    for f in folds:
        split={s:np.array([lookup[int(r)] for r in f[s]],dtype=int) for s in ['train','validation','test']}
        if not np.array_equal(np.sort(np.concatenate(list(split.values()))),np.arange(len(ids))):
            raise ValueError('Fold overlap or missing records')
        seen[split['test']]+=1;splits.append(split)
    if not np.all(seen==1):raise ValueError('OOF coverage must be exactly once')
    return splits


def scores(model,x,ix,device):
    model.eval();parts=[]
    with torch.inference_mode():
        for start in range(0,len(ix),32):
            parts.append(torch.sigmoid(model(torch.from_numpy(x[ix[start:start+32]]).to(device))).cpu().numpy())
    return np.concatenate(parts)


def publish(root,state):
    state['updated_at']=time.time()
    temp=root/'status.tmp'
    temp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    for attempt in range(10):
        try:os.replace(temp,root/'status.json');return
        except PermissionError:
            if attempt==9:raise
            time.sleep(.02)


def summary(y,p):
    if len(set(y))==2:return {'n':len(y),**evaluate(y,p)}
    return {'n':len(y),'accuracy':float(np.mean((p>=.5)==y)) if len(y) else None,
            'review_recall':None,'normal_fpr':None,'roc_auc':None}


def run(config,root,epochs,models=('cnn','resnet'),learning_rate=.001):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('Choose a fresh run folder')
    state={'status':'preparing','message':'원본 데이터와 기존 XGBoost 분할 검증 중','started_at':time.time(),
           'completed_runs':0,'total_runs':5*len(models),'histories':{},'results':{},'device':'확인 중'}
    publish(root,state)
    try:
        d,ds=load_dataset(config);x=d['x'];ids=d['record_ids'];y=(d['y']!=0).astype(int)
        baseline=ROOT/'runs/binary_cv5_seed42'
        old=json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
        if old['dataset_sha256']!=ds['dataset_sha256']:raise ValueError('Baseline dataset differs')
        folds=validate_folds(ids,old['folds'])
        br=list(csv.DictReader((baseline/'oof_predictions.csv').open(encoding='utf-8-sig')))
        by_id={int(r['record_id']):r for r in br}
        if len(br)!=len(ids) or set(by_id)!=set(map(int,ids)):raise ValueError('Baseline prediction IDs differ')
        fold_id=np.zeros(len(ids),int)
        for k,f in enumerate(folds,1):
            for j in f['test']:
                row=by_id[int(ids[j])]
                if int(row['binary_true'])!=y[j] or int(row['fold'])!=k:raise ValueError('Baseline label/fold differs')
            fold_id[f['test']]=k
        xp=np.array([float(by_id[int(r)]['review_score']) for r in ids])
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        params={'epochs':epochs,'patience':8,'learning_rate':learning_rate,'weight_decay':.001,'batch_size':16,'dropout':.3}
        write_json(root/'protocol.json',{'dataset_sha256':ds['dataset_sha256'],'source_sha256':ds['source_sha256'],
            'folds':old['folds'],'parameters':params,'seed_per_fold':'config.seed + fold (43..47)',
            'models':list(models),'threshold':.5,'label_mapping':'normal=0; suspicious/pathological=1',
            'selection':'Validation macro-F1, logloss tiebreak, patience 8. Evaluate test only after all requested fits.',
            'preprocessing':'Existing unchanged 4-channel 4Hz 30min data; no interpolation, augmentation, new labels or external pretraining',
            'baseline_path':str(baseline),'baseline_predictions_sha256':sha256(baseline/'oof_predictions.csv'),
            'baseline_protocol_sha256':sha256(baseline/'protocol.json'),
            'code_sha256':{p:sha256(ROOT/p) for p in ['evaluate_neural_local.py','ctg/binary_resnet.py','ctg/hybrid.py','ctg/model.py']},
            'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
            'torch_version':torch.__version__,'scope':'Previously inspected cohort; internal exploratory CV, not independent external or home validation. Record-level IDs; maternal independence unknown. All fitting local.'})
        state.update(device=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',status='training')
        for name in models:
            for k,f in enumerate(folds,1):
                seed_all(config['seed']+k)
                tr,va=f['train'],f['validation'];out=root/name/f'fold_{k}';out.mkdir(parents=True)
                model=build_model(name).to(device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.001)
                weights=len(tr)/(2*np.bincount(y[tr],minlength=2))
                wt=torch.tensor(weights,dtype=torch.float32,device=device)
                criterion=nn.BCEWithLogitsLoss(reduction='none')
                loader=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr]).float()),batch_size=16,
                    shuffle=True,generator=torch.Generator().manual_seed(config['seed']+k),num_workers=0)
                key=f'{name}/fold_{k}';history=[];best=(-1.,-float('inf'));stale=0;selected=0;started=time.time()
                state['histories'][key]=history
                state.update(current=key,epoch=0,max_epochs=epochs,train_count=len(tr),validation_count=len(va),test_count=len(f['test']),
                             parameter_count=sum(p.numel() for p in model.parameters()),message='학습 중 · 테스트 결과는 전체 학습 후 계산')
                publish(root,state)
                for epoch in range(1,epochs+1):
                    model.train();total=0.;n=0
                    for batch,(xb,yb) in enumerate(loader,1):
                        xb,yb=xb.to(device),yb.to(device);optimizer.zero_grad(set_to_none=True)
                        loss=(criterion(model(xb),yb)*wt[yb.long()]).mean()
                        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                        total+=float(loss.detach())*len(yb);n+=len(yb)
                    vp=scores(model,x,va,device);vm=evaluate(y[va],vp)
                    vl=float(log_loss(y[va],np.column_stack([1-vp,vp]),labels=[0,1]))
                    history.append({'epoch':epoch,'train_weighted_loss':total/n,'validation_logloss':vl,
                        'validation_macro_f1':vm['macro_f1'],'validation_accuracy':vm['accuracy']})
                    score=(vm['macro_f1'],-vl)
                    if score>best:
                        best=score;stale=0;selected=epoch
                        torch.save({'state_dict':{a:b.detach().cpu().clone() for a,b in model.state_dict().items()},'model':name,
                            'epoch':epoch,'fold':k,'dropout':.3,'dataset_sha256':ds['dataset_sha256']},out/'model.pt')
                    else:stale+=1
                    write_csv(out/'history.csv',history)
                    state.update(epoch=epoch,selected_epoch=selected,stale_epochs=stale,latest=history[-1],
                        gpu_memory_mb=round(torch.cuda.memory_allocated()/1024**2,1) if device.type=='cuda' else 0)
                    publish(root,state)
                    print(f'{key} epoch={epoch:02d}/{epochs} train_loss={total/n:.4f} val_F1={vm["macro_f1"]:.3f} best={selected}',flush=True)
                    if stale>=8:break
                write_json(out/'training_metadata.json',{'epochs_run':len(history),'selected_epoch':selected,'seed':config['seed']+k,
                    'parameters':params,'parameter_count':sum(p.numel() for p in model.parameters()),'training_seconds':time.time()-started,
                    'class_weights':weights.tolist(),'split_record_ids':old['folds'][k-1],'model_sha256':sha256(out/'model.pt')})
                state['completed_runs']+=1;publish(root,state)
        state.update(status='evaluating',message='학습 완료 · 선택된 모델로 기록별 OOF 평가 중');publish(root,state)
        all_scores={'xgboost':xp};all_fold_metrics={}
        for name in models:
            p=np.full(len(y),np.nan)
            for k,f in enumerate(folds,1):
                out=root/name/f'fold_{k}'
                checkpoint=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
                m=build_model(name);m.load_state_dict(checkpoint['state_dict']);m.to(device)
                p[f['test']]=scores(m,x,f['test'],device)
            if not np.isfinite(p).all():raise ValueError('Incomplete OOF predictions')
            all_scores[name]=p
        for name,p in all_scores.items():
            rows=[{'fold':k,**evaluate(y[f['test']],p[f['test']])} for k,f in enumerate(folds,1)]
            all_fold_metrics[name]=rows
            means={key:{'mean':float(np.mean([r[key] for r in rows])),'sd':float(np.std([r[key] for r in rows],ddof=1))} for key in ['accuracy','macro_f1','review_recall','normal_fpr','roc_auc']}
            missing=(d['x'][:,2]<.5).mean(axis=1)
            quality={label:summary(y[mask],p[mask]) for label,mask in [('missing_le_1pct',missing<=.01),
                ('missing_1_to_5pct',(missing>.01)&(missing<=.05)),('missing_gt_5pct',missing>.05)]}
            state['results'][name]={'pooled':evaluate(y,p),'fold_mean_sd':means,'quality_groups':quality}
            write_csv(root/f'{name}_fold_metrics.csv',[{k:v for k,v in r.items() if not isinstance(v,list)} for r in rows])
            write_csv(root/f'{name}_oof_predictions.csv',[{'record_id':int(r),'fold':int(fold_id[j]),'true_class':int(y[j]),
                'original_class':int(d['y'][j]),'review_score':float(p[j]),'predicted_class':int(p[j]>=.5),'fhr_missing_fraction':float(missing[j])} for j,r in enumerate(ids)])
            publish(root,state)
        write_json(root/'results.json',state['results'])
        lines=['# 로컬 CTG 이진 분류 5분할 비교','',
            '정상 190 / 확인 필요 278, 총 468개 기록. 동일한 기존 5분할에서 각 기록을 학습·선택에 쓰지 않은 모델로 한 번 평가했습니다. 결측 처리·라벨·임계값은 변경하지 않았습니다.',
            f'이번 학습 모델: {list(models)}, 학습률 {learning_rate}. CNN 구조는 이전과 동일합니다. XGBoost는 데이터 해시·분할·라벨을 확인한 기존 OOF 예측을 재사용했습니다. 모든 신경망은 이 PC에서 처음부터 학습했습니다.', '',
            '| 모델 | OOF 정확도 | 확인 필요 재현율 | 정상 오탐률 | ROC-AUC | 분할 정확도 평균 ± 표준편차 |','|---|---:|---:|---:|---:|---:|']
        for name,r in state['results'].items():
            m=r['pooled'];f=r['fold_mean_sd']['accuracy']
            lines.append(f'| {name} | {m["accuracy"]:.1%} | {m["review_recall"]:.1%} | {m["normal_fpr"]:.1%} | {m["roc_auc"]:.3f} | {f["mean"]:.1%} ± {f["sd"]:.1%}p |')
        lines+=['','## 결측량별 OOF 성능','', '| 모델 | FHR 결측률 | 기록 수 | 정확도 | 확인 필요 재현율 | 정상 오탐률 |','|---|---|---:|---:|---:|---:|']
        for name,r in state['results'].items():
            for group,m in r['quality_groups'].items():
                lines.append(f'| {name} | {group} | {m["n"]} | {m["accuracy"]:.1%} | {m["review_recall"]:.1%} | {m["normal_fpr"]:.1%} |')
        lines+=['','분할별 표준편차는 신뢰구간이 아닙니다. 작은 표본·이전에 확인한 데이터에 대한 탐색적 내부 비교이며 외부 병원이나 가정용 성능을 뜻하지 않습니다. 산모 ID 독립성은 확인되지 않았습니다.',
            '결측 그룹의 라벨 구성·난이도가 달라 결측의 인과효과를 나타내지 않습니다. 현재 테스트 결과로 임계값을 최적화하지 않았습니다. 학습 손실은 클래스 가중 손실이고 검증 손실은 비가중 손실이므로 값의 직접 비교에 주의하세요.',
            '최종 단일 배포 모델을 선택하거나 ONNX로 변환한 작업은 아닙니다. 각 fold 체크포인트·학습 기록·기록별 예측을 보관합니다.', '']
        (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        state.update(status='complete',message=f'{5*len(models)}개 학습과 OOF 평가 완료',finished_at=time.time());publish(root,state)
        print(json.dumps(state['results'],ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        state.update(status='failed',message=f'{type(exc).__name__}: {exc}');publish(root,state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default=str(ROOT/'config.json'))
    p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--models',nargs='+',choices=['cnn','resnet'],default=['cnn','resnet'])
    p.add_argument('--learning-rate',type=float,default=.001)
    a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    if not 0<a.learning_rate<1:p.error('learning rate must be between 0 and 1')
    if len(a.models)!=len(set(a.models)):p.error('Duplicate models')
    run(load_config(a.config),a.output,a.epochs,a.models,a.learning_rate)
