"""Train six full-width CTG image patches as one binary record prediction."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import log_loss
from ctg.data import load_config, load_dataset, sha256, write_csv, write_json
from ctg.pipeline import seed_all
from ctg.highres import HighResCTG, render_patches, IMAGE_VERSION
from evaluate_binary import evaluate


def probabilities(model, images, indices, device, batch=16):
    model.eval()
    result=[]
    with torch.inference_mode():
        for start in range(0,len(indices),batch):
            ib=torch.from_numpy(images[indices[start:start+batch],:,None]).to(device).float()/255
            result.append(torch.sigmoid(model(ib)).cpu().numpy())
    return np.concatenate(result)


def run(config, output, epochs, baseline):
    root=Path(output).resolve()
    if root.exists():raise FileExistsError('Choose a fresh output directory')
    data,summary=load_dataset(config)
    x,ids,y=data['x'],data['record_ids'],(data['y']!=0).astype(int)
    tr,va,te=(data[s] for s in ['train','validation','test'])
    assert len(set(ids))==len(ids)
    np.testing.assert_array_equal(np.sort(np.concatenate([tr,va,te])),np.arange(len(y)))
    splits={s:ids[ix].tolist() for s,ix in [('train',tr),('validation',va),('test',te)]}
    base=Path(baseline)
    bp=json.loads((base/'protocol.json').read_text(encoding='utf-8'))
    if bp['dataset_sha256']!=summary['dataset_sha256'] or bp['split_record_ids']!=splits:
        raise ValueError('Baseline dataset/splits differ')
    params={'epochs':epochs,'patience':8,'learning_rate':.001,'weight_decay':.001,'batch_size':16,'dropout':.3}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root.mkdir(parents=True)
    write_json(root/'protocol.json',{'parameters':params,'seed':config['seed'],'dataset_sha256':summary['dataset_sha256'],
        'split_record_ids':splits,'threshold':.5,'image_version':IMAGE_VERSION,'record_image_shape':[6,1,128,1200],
        'selection':'Validation macro-F1; logloss tiebreak; patience8. Test once after training.',
        'baseline':str(base.resolve()),'code_sha256':{'runner':sha256(__file__),'model':sha256(Path(__file__).parent/'ctg/highres.py')},
        'scope':'One 30-minute record per label. Six chronological nonoverlapping 5-minute images; no patch labels. Same previously inspected holdout. Architecture and renderer both differ from baseline; exploratory, not external validation.',
        'device':str(device),'torch_version':torch.__version__})
    print('Rendering six full-width patches per record...',flush=True)
    images=np.stack([render_patches(sample) for sample in x])
    for j in tr[:3]:
        Image.fromarray(np.concatenate(images[j],axis=0)).save(root/f'train_preview_{int(ids[j])}.png')
    write_json(root/'image_manifest.json',{'shape':list(images.shape),'dtype':str(images.dtype),'record_ids':ids.tolist(),
        'pixel_sha256':__import__('hashlib').sha256(images.tobytes()).hexdigest(),'version':IMAGE_VERSION})
    seed_all(config['seed'])
    model=HighResCTG(params['dropout']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
    criterion=nn.BCEWithLogitsLoss(reduction='none')
    weights=len(tr)/(2*np.bincount(y[tr],minlength=2))
    wt=torch.tensor(weights,dtype=torch.float32,device=device)
    loader=DataLoader(TensorDataset(torch.from_numpy(tr)),batch_size=16,shuffle=True,
        generator=torch.Generator().manual_seed(config['seed']),num_workers=0)
    history=[];best=(-1.,-float('inf'));stale=0;start=time.perf_counter()
    print(f'Device={device}, train={len(tr)}, validation={len(va)}, test={len(te)}',flush=True)
    for epoch in range(1,epochs+1):
        model.train();total=0.;n=0
        for (indices,) in loader:
            ix=indices.numpy()
            ib=torch.from_numpy(images[ix,:,None]).to(device).float()/255
            yb=torch.from_numpy(y[ix]).to(device).float()
            optimizer.zero_grad(set_to_none=True)
            loss=(criterion(model(ib),yb)*wt[yb.long()]).mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(ix);n+=len(ix)
        vp=probabilities(model,images,va,device)
        vm=evaluate(y[va],vp);vl=float(log_loss(y[va],np.column_stack([1-vp,vp]),labels=[0,1]))
        history.append({'epoch':epoch,'train_weighted_loss':total/n,'validation_macro_f1':vm['macro_f1'],
                        'validation_logloss':vl,'validation_accuracy':vm['accuracy']})
        write_csv(root/'history.csv',history)
        print(f'epoch={epoch:02d} train_loss={total/n:.4f} val_F1={vm["macro_f1"]:.3f} val_loss={vl:.4f}',flush=True)
        current=(vm['macro_f1'],-vl)
        if current>best:
            best=current;stale=0
            torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                'epoch':epoch,'dropout':params['dropout'],'image_version':IMAGE_VERSION,'dataset_sha256':summary['dataset_sha256']},root/'model.pt')
        else:stale+=1
        if stale>=params['patience']:break
    checkpoint=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    write_json(root/'training_metadata.json',{'epochs_run':len(history),'selected_epoch':checkpoint['epoch'],
        'parameters':params,'parameter_count':sum(p.numel() for p in model.parameters()),'training_seconds':time.perf_counter()-start,
        'class_weights':weights.tolist(),'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else None})
    result={}
    for split,ix in [('validation',va),('test',te)]:
        scores=probabilities(model,images,ix,device)
        result[split]=evaluate(y[ix],scores)
        write_csv(root/f'{split}_predictions.csv',[{'record_id':int(ids[j]),'true_class':int(y[j]),
            'review_score':float(s),'predicted_class':int(s>=.5)} for j,s in zip(ix,scores)])
    write_json(root/'metrics.json',result)
    comparison=json.loads((base/'comparison.json').read_text(encoding='utf-8'))
    comparison['highres_image_cnn_gru']=result['test']
    write_json(root/'comparison.json',comparison)
    write_json(root/'contract.json',{'model_sha256':sha256(root/'model.pt'),'image_version':IMAGE_VERSION,
        'implementation_sha256':sha256(Path(__file__).parent/'ctg/highres.py'),'class_order':['normal','needs_review'],
        'threshold':.5,'input':'Preprocessed CTU 4Hz FHR/UC [4,7200] rendered by render_patches; not arbitrary hospital scans',
        'research_only':True,'score_meaning':'Uncalibrated classification score, not clinical probability'})
    lines=['# CTG 가로 해상도 보존 실험','',
        '같은 기록의 학습 280 / 검증 94 / 테스트 94 분할을 유지했습니다. 정상 대 확인 필요(의심+병적) 이진 분류입니다.',
        '30분을 1200픽셀 너비의 5분 이미지 6장으로 만들고 공유 CNN → 시간순 GRU → 기록 단위 분류로 학습했습니다. 가로 1픽셀은 원본 1샘플(0.25초)이며 세로 해상도는 128입니다.', '',
        '| 모델 | 정확도 | 확인 필요 재현율 | 정상 오탐률 | Macro-F1 | ROC-AUC |','|---|---:|---:|---:|---:|---:|']
    for name,m in comparison.items():
        lines.append(f'| {name} | {m["accuracy"]:.1%} | {m["review_recall"]:.1%} | {m["normal_fpr"]:.1%} | {m["macro_f1"]:.3f} | {m["roc_auc"]:.3f} |')
    lines += ['',f'학습 {len(history)} epoch; 검증 지표로 선택한 체크포인트 {checkpoint["epoch"]} epoch. 임계값 0.5 고정.',
        '', '기존 모델 결과는 동일 데이터 해시와 분할 ID를 확인한 이전 실행에서 가져왔습니다. 이미지 표현뿐 아니라 CNN 구조와 GRU도 달라 해상도만의 효과를 분리할 수 없습니다.',
        '여러 차례 확인한 기존 테스트 분할에서의 탐색적 결과입니다. 새로운 외부 검증 성능, 조산 위험 예측, 실제 병원 이미지 성능을 의미하지 않습니다. 패치 수가 늘어도 독립 기록 수는 468개입니다.',
        '모델 내부에는 합성곱과 특징 풀링이 있으며 모든 해상도를 끝까지 유지하는 구조는 아닙니다. 입력 단계에서 30분을 512픽셀로 압축하는 것을 제거한 실험입니다.', '']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('TEST '+json.dumps(result['test']),flush=True)
    print('Results: '+str(root),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(Path(__file__).parent/'config.json'))
    p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--baseline',default=str(Path(__file__).parent/'runs/hybrid_20261014_173558_204_fe85bf'))
    a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    run(load_config(a.config),a.output,a.epochs,a.baseline)
