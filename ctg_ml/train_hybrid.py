"""Train or predict binary CTG with signal-only, image-only, and paired fusion models."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import log_loss
from ctg.data import load_config,load_dataset,preprocess,sha256,write_csv,write_json
from ctg.pipeline import seed_all
from ctg.hybrid import BinaryCTGModel,render_ctg,IMAGE_VERSION
from evaluate_binary import evaluate


def probabilities(model,x,images,device,batch=16):
    model.eval();output=[]
    with torch.inference_mode():
        for a in range(0,len(x),batch):
            output.append(torch.sigmoid(model(torch.from_numpy(x[a:a+batch]).to(device),
                          torch.from_numpy(images[a:a+batch,None].astype(np.float32)/255).to(device))).cpu().numpy())
    return np.concatenate(output)


def run(config,output,mode,epochs):
    root=Path(output).resolve()
    if root.exists():raise FileExistsError('Choose a fresh run folder')
    data,summary=load_dataset(config)
    x,ids,y=data['x'],data['record_ids'],(data['y']!=0).astype(int)
    tr,va,te=(data[s] for s in ['train','validation','test'])
    assert len(set(ids))==len(ids)
    np.testing.assert_array_equal(np.sort(np.concatenate([tr,va,te])),np.arange(len(y)))
    modes=['signal','image','hybrid'] if mode=='all' else [mode]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    params={'epochs':epochs,'patience':8,'learning_rate':.001,'weight_decay':.001,'batch_size':16,'dropout':.3}
    root.mkdir(parents=True)
    write_json(root/'protocol.json',{'config':config,'parameters':params,'modes':modes,'threshold':.5,
        'dataset_sha256':summary['dataset_sha256'],'source_sha256':summary['source_sha256'],
        'split_record_ids':{s:ids[ix].tolist() for s,ix in [('train',tr),('validation',va),('test',te)]},
        'image_version':IMAGE_VERSION,'image_shape':[1,128,512],
        'image_axes':'FHR top 0..250bpm, UC bottom 0..200 CTU units; x=30 minutes; fixed axes; no text, label, identifier or clinical metadata',
        'code_sha256':{'runner':sha256(__file__),'model':sha256(Path(__file__).parent/'ctg/hybrid.py')},
        'device':str(device),'torch_version':torch.__version__,'selection':'Validation macro-F1, logloss tiebreak; early-stop patience8; test only after all training; no threshold search',
        'scope':'Paired numerical and rendered representations of the SAME records. No new patients. Original previously inspected holdout; not independent hospital validation. No pretrained weights. Model sizes differ.'})
    print('Rendering paired images from numerical data only...',flush=True)
    images=np.stack([render_ctg(sample) for sample in x])
    np.savez_compressed(root/'paired_images.npz',images=images,record_ids=ids)
    # Preview only training records. Image pixels contain no labels/identifiers.
    for j in tr[:3]:Image.fromarray(images[j]).save(root/f'train_preview_{int(ids[j])}.png')
    write_json(root/'image_cache.json',{'sha256':sha256(root/'paired_images.npz'),'version':IMAGE_VERSION,'paired_records':len(ids)})
    print(f'Device={device}; train={len(tr)} validation={len(va)} test={len(te)}',flush=True)
    counts=np.bincount(y[tr],minlength=2);weights=len(tr)/(2*counts)
    for name in modes:
        seed_all(config['seed']);out=root/name;out.mkdir()
        model=BinaryCTGModel(name,params['dropout']).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
        criterion=nn.BCEWithLogitsLoss(reduction='none')
        ds=TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(images[tr,None].astype(np.float32)/255),torch.from_numpy(y[tr]).float())
        loader=DataLoader(ds,batch_size=params['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(config['seed']),num_workers=0)
        best=(-1.,-float('inf'));stale=0;history=[];start=time.perf_counter()
        for epoch in range(1,epochs+1):
            model.train();total=0.;n=0
            for xb,ib,yb in loader:
                xb,ib,yb=xb.to(device),ib.to(device),yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                sample_weights=torch.tensor(weights,dtype=torch.float32,device=device)[yb.long()]
                loss=(criterion(model(xb,ib),yb)*sample_weights).mean()
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                total+=float(loss.detach())*len(yb);n+=len(yb)
            vp=probabilities(model,x[va],images[va],device)
            vm=evaluate(y[va],vp);vl=float(log_loss(y[va],np.column_stack([1-vp,vp]),labels=[0,1]))
            history.append({'epoch':epoch,'train_weighted_loss':total/n,'validation_logloss':vl,'validation_macro_f1':vm['macro_f1'],'validation_accuracy':vm['accuracy']})
            print(f'{name} epoch={epoch:02d} train_loss={total/n:.4f} val_F1={vm["macro_f1"]:.3f} val_loss={vl:.4f}',flush=True)
            current=(vm['macro_f1'],-vl)
            if current>best:
                best=current;stale=0
                torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},'mode':name,
                    'dropout':params['dropout'],'epoch':epoch,'dataset_sha256':summary['dataset_sha256'],'image_version':IMAGE_VERSION},out/'model.pt')
            else:stale+=1
            if stale>=params['patience']:break
        write_csv(out/'history.csv',history)
        write_json(out/'training_metadata.json',{'parameters':params,'seed':config['seed'],'epochs_run':len(history),'parameter_count':sum(p.numel() for p in model.parameters()),
                 'training_seconds':time.perf_counter()-start,'class_weights':weights.tolist()})
    results={}
    for name in modes:
        out=root/name;checkpoint=torch.load(out/'model.pt',map_location='cpu',weights_only=True)
        model=BinaryCTGModel(name,checkpoint['dropout']);model.load_state_dict(checkpoint['state_dict']);model.to(device)
        result={}
        for split,ix in [('validation',va),('test',te)]:
            score=probabilities(model,x[ix],images[ix],device)
            result[split]=evaluate(y[ix],score)
            write_csv(out/f'{split}_predictions.csv',[{'record_id':int(ids[j]),'true_class':int(y[j]),'review_score':float(s),'predicted_class':int(s>=.5)} for j,s in zip(ix,score)])
        write_json(out/'metrics.json',result);results[name]=result['test']
        write_json(out/'contract.json',{'mode':name,'class_order':['normal','needs_review'],'threshold':.5,'image_version':IMAGE_VERSION,
            'model_sha256':sha256(out/'model.pt'),'implementation_sha256':sha256(Path(__file__).parent/'ctg/hybrid.py'),
            'min_fhr_valid_fraction':config['min_fhr_valid_fraction'],'min_uc_valid_fraction':config['min_uc_valid_fraction'],
            'input':'Raw FHR/UC .npy [7200,2] at 4Hz, CTU-compatible units; images generated internally, not arbitrary hospital scans',
            'research_only':True,'score_meaning':'Uncalibrated class scores, not clinical probabilities'})
        print(f'TEST {name}: accuracy={result["test"]["accuracy"]:.3f} recall={result["test"]["review_recall"]:.3f} FPR={result["test"]["normal_fpr"]:.3f}',flush=True)
    write_json(root/'comparison.json',results)
    lines=['# CTG 수치·이미지 이진 분류 비교','',
           '같은 30분 기록에서 수치 파형과 고정축 그래프 이미지를 생성했습니다. 원본 데이터와 라벨은 동일하며 환자 수는 늘지 않았습니다. 학습 280 / 검증 94 / 테스트 94건을 기존 단일분할과 동일하게 사용했습니다.', '',
           '| 입력 | 정확도 | 확인 필요 재현율 | 정상 오탐률 | Macro-F1 | ROC-AUC |','|---|---:|---:|---:|---:|---:|']
    for name,m in results.items():lines.append(f'| {name} | {m["accuracy"]:.1%} | {m["review_recall"]:.1%} | {m["normal_fpr"]:.1%} | {m["macro_f1"]:.3f} | {m["roc_auc"]:.3f} |')
    lines+=['','## 구조와 범위','',
            '- signal: 수치 파형 4채널(FHR, UC, 유효 마스크 2개)을 1D-CNN으로 처리합니다.',
            '- image: 같은 파형의 FHR·UC 두 패널 이미지를 2D-CNN으로 처리합니다. 이미지는 128×512 흑백이며 단위·축 범위를 모든 기록에 고정했습니다.',
            '- hybrid: 각 분기의 64차원 특징을 연결한 뒤 이진 분류합니다. 두 분기를 공동 학습하며 사전학습 가중치는 사용하지 않았습니다.',
            '- 이미지에 환자 ID, 정답, pH, 분만 결과, 문자는 포함하지 않았습니다. 결측 구간을 선으로 연결하지 않았습니다. 이미지 축소로 미세한 시간 정보가 손실될 수 있습니다.',
            '- 원본·이미지·라벨은 같은 기록 ID로 묶어 분리했습니다. 각각 다른 환자나 독립 샘플로 취급하지 않습니다.',
            '- 검증 Macro-F1(동률이면 logloss)로 체크포인트를 선택하고, 모든 모델 학습 완료 후 테스트를 평가했습니다. 임계값은 0.5로 고정했습니다. 모델 크기는 서로 다르므로 차이가 표현 방식만의 효과라고 단정할 수 없습니다.',
            '- 기존에 여러 번 살펴본 단일분할의 탐색적 비교입니다. 외부 검증·가정용·조산 예측·실제 병원 이미지 성능이 아닙니다. 수치 데이터에서 생성한 이미지이며 실제 병원 이미지와 별도 검증이 필요합니다.',
            '- ONNX 내보내기·휴대폰 속도 측정은 이번 실험에 포함하지 않았습니다.', '',
            '실행: `Train-Hybrid.cmd` 또는 `Train-Hybrid.ps1`. 각 모델 폴더에 model.pt, history.csv, metrics.json, contract.json을 저장했습니다.', '']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Results: '+str(root),flush=True)


def predict(model_dir,raw):
    root=Path(model_dir);c=json.loads((root/'contract.json').read_text(encoding='utf-8'))
    if sha256(root/'model.pt')!=c['model_sha256'] or sha256(Path(__file__).parent/'ctg/hybrid.py')!=c['implementation_sha256']:
        raise ValueError('Model or rendering implementation changed')
    x,q=preprocess(raw)
    if any(q[k]<c['min_'+k] for k in ['fhr_valid_fraction','uc_valid_fraction']):return {'status':'insufficient_signal',**q}
    checkpoint=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    if checkpoint['image_version']!=IMAGE_VERSION:raise ValueError('Image version mismatch')
    model=BinaryCTGModel(checkpoint['mode'],checkpoint['dropout']);model.load_state_dict(checkpoint['state_dict'])
    torch.set_num_threads(4)
    score=float(probabilities(model,x[None],render_ctg(x)[None],torch.device('cpu'))[0])
    return {'status':'research_prediction','class':c['class_order'][int(score>=.5)],'scores':{'normal':1-score,'needs_review':score},'research_only':True,**q}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train');p.add_argument('--config',default=str(Path(__file__).parent/'config.json'));p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['all','signal','image','hybrid'],default='all');p.add_argument('--epochs',type=int,default=40)
    p=sub.add_parser('predict');p.add_argument('--model-dir',required=True);p.add_argument('--input-npy',required=True)
    args=parser.parse_args()
    if args.command=='train':
        if args.epochs<1:parser.error('epochs must be positive')
        run(load_config(args.config),args.output,args.mode,args.epochs)
    else:print(json.dumps(predict(args.model_dir,np.load(args.input_npy,allow_pickle=False)),ensure_ascii=False,indent=2))
