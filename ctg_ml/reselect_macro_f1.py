"""Validation-only checkpoint reselection on local GPU, no optimization."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import csv,gc,json,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score,log_loss
from threadpoolctl import threadpool_limits
from tabicl import TabICLClassifier
from evaluate_tabicl_local import load_inputs,model,disable_network,NETWORK_ATTEMPTS,PRETRAINED
from evaluate_neural_local import validate_folds
from ctg.data import sha256,write_json,write_csv
from train_threeclass_gpu import score3
from search_local_models import metrics

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'runs/tabiclv2_threeclass_gpu1_20261026'
OUT=ROOT/'runs/tabiclv2_macro_f1_reselect_20261026'
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def clear():gc.collect();torch.cuda.empty_cache()
def main():
    OUT.mkdir(exist_ok=False);assert torch.cuda.is_available()
    torch.set_num_threads(8);torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.enable_cudnn_sdp(False)
    disable_network();d,ds,src,features,prov=load_inputs();ids=d['record_ids'];y=d['y'];x=features['no_event26'];folds=validate_folds(ids,src['folds']);lookup={int(r):i for i,r in enumerate(ids)}
    protocol=dict(date='2026-10-26',device='cuda:0',physical_gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),source=str(OLD),folds=src['folds'],feature='no_event26',candidate_policy='All saved epoch checkpoints plus pretrained epoch0; original logloss early-stopping horizon unchanged',selection='Highest validation Macro-F1, ties smallest validation logloss then earliest epoch',control='Smallest reconstructed validation logloss, ties earliest epoch; same candidates, contexts and seeds',validation_context='Original training subset only; 8 estimators, seed7000+fold; validation not in context. Recomputed fixed-context validation may differ from original training API validation.',test_context='After selection, original train+validation development IDs, same order; test excluded',no_training=True,threshold=.5,limitations='Exploratory repeated cohort; not a fresh test or a rerun with Macro-F1 early stopping',source_dataset_sha256=sha256(ROOT/'artifacts/step2_plurality/dataset.npz'))
    write_json(OUT/'protocol.json',protocol)
    choices=[];source_hashes={};candidate_count=0
    with threadpool_limits(limits=8):
        for k,fold in enumerate(folds,1):
            folder=OUT/f'fold_{k}';folder.mkdir();tr,va=fold['train'],fold['validation']
            candidates=[(0,PRETRAINED/prov['filename'])]+sorted([(int(p.stem[5:]),p) for p in (OLD/f'fold_{k}').glob('epoch*.ckpt')])
            values=[];predrows=[]
            for epoch,path in candidates:
                source_hashes[str(path)]=sha256(path)
                m=model(7000+k);m.set_params(device='cuda:0',model_path=str(path));m.fit(x[tr],y[tr]);assert m.classes_.tolist()==[0,1,2]
                p=m.predict_proba(x[va]);assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
                pn=p.astype(float);pn/=pn.sum(1,keepdims=True)
                values.append(dict(epoch=epoch,macro_f1=float(f1_score(y[va],p.argmax(1),labels=[0,1,2],average='macro',zero_division=0)),logloss=float(log_loss(y[va],pn,labels=[0,1,2])),path=str(path)))
                predrows.extend(dict(epoch=epoch,record_id=int(ids[i]),true_class=int(y[i]),p_normal=float(q[0]),p_suspicious=float(q[1]),p_pathological=float(q[2])) for i,q in zip(va,p))
                del m;clear();candidate_count+=1
                print(f'fold={k}/5 candidate epoch={epoch} F1={values[-1]["macro_f1"]:.4f}',flush=True)
            write_csv(folder/'validation_scores.csv',values);write_csv(folder/'validation_predictions.csv',predrows)
            select={'macro_f1':min(values,key=lambda r:(-r['macro_f1'],r['logloss'],r['epoch'])),'logloss_control':min(values,key=lambda r:(r['logloss'],r['epoch']))}
            dev=np.array([lookup[int(r)] for r in src['inner_folds'][k-1]['development_ids']]);assert set(dev)==set(np.r_[tr,va]) and not set(dev)&set(fold['test'])
            for kind,chosen in select.items():
                checkpoint=torch.load(chosen['path'],map_location='cpu',weights_only=False)
                cp=folder/f'{kind}_weights.ckpt';torch.save(dict(config=checkpoint['config'],state_dict=checkpoint['state_dict']),cp);del checkpoint;clear()
                m=model(7000+k);m.set_params(device='cuda:0',model_path=str(cp));m.fit(x[dev],y[dev]);m.save(folder/f'{kind}.pkl',save_model_weights=False,save_training_data=True,save_kv_cache=False);del m;clear()
            choice=dict(fold=k,selected=select,train_ids=ids[tr].tolist(),validation_ids=ids[va].tolist(),context_ids=ids[dev].tolist(),test_ids=ids[fold['test']].tolist())
            write_json(folder/'selection.json',choice);choices.append(choice)
            write_json(OUT/'status.json',dict(status='selecting',completed_folds=k,candidates=candidate_count))
    lock={str(p.relative_to(OUT)):sha256(p) for p in OUT.glob('fold_*/*')};write_json(OUT/'selection_lock.json',lock)
    ps={kind:np.full((468,3),np.nan) for kind in ['macro_f1','logloss_control']};foldids=np.zeros(468,int);maxdiff=0.
    with threadpool_limits(limits=8):
        for k,fold in enumerate(folds,1):
            te=fold['test'];foldids[te]=k;dev=np.array([lookup[r] for r in choices[k-1]['context_ids']])
            for kind in ps:
                path=OUT/f'fold_{k}'/f'{kind}.pkl';m=TabICLClassifier.load(path,device='cuda:0')
                np.testing.assert_array_equal(m.ensemble_generator_.y_,m.y_encoder_.transform(y[dev]))
                encoded=m.ensemble_generator_.unique_filter_.transform(m.X_encoder_.transform(x[dev]));np.testing.assert_array_equal(encoded,m.ensemble_generator_.X_)
                ps[kind][te]=m.predict_proba(x[te]);del m;clear()
                m=TabICLClassifier.load(path,device='cuda:0');again=m.predict_proba(x[te]);maxdiff=max(maxdiff,float(abs(again-ps[kind][te]).max()));del m;clear()
    results={}
    for kind,p in ps.items():
        assert np.isfinite(p).all();results[kind]=score3(y,p)
        write_csv(OUT/f'{kind}_oof_predictions.csv',[dict(record_id=int(r),fold=int(foldids[i]),true_class=int(y[i]),predicted_class=int(p[i].argmax()),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])) for i,r in enumerate(ids)])
    original=json.loads((OLD/'results.json').read_text())['finetuned'];results['original_logloss']=original
    br=read(ROOT/'runs/tabiclv2_binary_majority_20261021/finetuned_oof_predictions.csv');bi=np.array([lookup[int(r['record_id'])] for r in br]);by=np.array([int(r['true_class']) for r in br]);binary={}
    for kind,p in ps.items():
        q=p[bi,1:].sum(1);binary[kind]=metrics(by,q,q>=.5)
    binary['original_logloss']=json.loads((OLD/'comparison.json').read_text())['binary_merged_threeclass']
    comparison=dict(three_class=results,binary=binary,selections=[dict(fold=c['fold'],macro_f1_epoch=c['selected']['macro_f1']['epoch'],logloss_control_epoch=c['selected']['logloss_control']['epoch']) for c in choices])
    write_json(OUT/'comparison.json',comparison)
    # Recount validation metrics and selection independently from saved probabilities.
    for k in range(1,6):
        rr=read(OUT/f'fold_{k}'/'validation_predictions.csv');vv=[]
        for epoch in sorted({int(r['epoch']) for r in rr}):
            cc=[r for r in rr if int(r['epoch'])==epoch];yy=np.array([int(r['true_class']) for r in cc]);pp=np.array([[float(r[n]) for n in ['p_normal','p_suspicious','p_pathological']] for r in cc]);pp/=pp.sum(1,keepdims=True)
            vv.append(dict(epoch=epoch,macro_f1=f1_score(yy,pp.argmax(1),labels=[0,1,2],average='macro',zero_division=0),logloss=log_loss(yy,pp,labels=[0,1,2])))
        assert min(vv,key=lambda r:(-r['macro_f1'],r['logloss'],r['epoch']))['epoch']==choices[k-1]['selected']['macro_f1']['epoch']
    assert maxdiff<1e-6 and not NETWORK_ATTEMPTS
    assert all(sha256(p)==h for p,h in source_hashes.items()) and all(sha256(OUT/p)==h for p,h in lock.items())
    write_json(OUT/'audit.json',dict(passed=True,max_reload_difference=maxdiff,validation_selection_reproduced=True,context_verified=True,test_predictions_after_all_selections_locked=True,candidate_count=candidate_count,source_hashes_unchanged=True,no_training=True,source_hashes=source_hashes))
    labels={'original_logloss':'이전 GPU 학습의 log-loss 선택','logloss_control':'동일 문맥 재평가 log-loss 선택','macro_f1':'내부 검증 Macro-F1 선택'}
    table=''.join(f"<tr><td>{labels[k]}</td><td>{results[k]['correct']}/468</td><td>{results[k]['accuracy']:.2%}</td><td>{results[k]['macro_f1']:.3f}</td><td>{results[k]['recall'][2]:.2%}</td><td>{results[k]['precision'][2]:.2%}</td></tr>" for k in labels)
    bt=''.join(f"<tr><td>{labels[k]}</td><td>{binary[k]['correct']}/466</td><td>{binary[k]['accuracy']:.2%}</td><td>{binary[k]['confusion_matrix'][0][1]}</td><td>{binary[k]['confusion_matrix'][1][0]}</td></tr>" for k in labels)
    doc=f'''<!doctype html><meta charset="utf-8"><title>Macro-F1 기준 체크포인트 재선택</title><style>body{{max-width:1100px;margin:30px auto;padding:20px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#20354b}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}section{{margin:30px 0}}</style><h1>검증 Macro-F1로 체크포인트 재선택</h1><p>로컬 RTX A5000 GPU 평가 · 추가 학습 없음 · 저장된 {candidate_count}개 후보</p><p>각 분할의 학습 기록만 문맥으로 사용해 내부 검증을 예측했습니다. Macro-F1 최대, 동률은 log-loss 최소, 다시 동률은 이른 epoch를 선택했습니다. 모든 선택을 고정한 뒤 테스트를 평가했습니다. 기존 학습 API와 이번 고정 문맥 검증 조건이 다를 수 있어, 동일 문맥에서 log-loss로 선택한 대조 결과도 함께 제공합니다.</p><section><h2>3분류 비교</h2><table><tr><th>선택 방식</th><th>정답 수</th><th>정확도</th><th>Macro-F1</th><th>병적 재현율</th><th>병적 정밀도</th></tr>{table}</table></section><section><h2>의심·병적 확률 합산 / 같은 466건</h2><table><tr><th>선택 방식</th><th>정답 수</th><th>정확도</th><th>정상 오탐</th><th>확인 필요 누락</th></tr>{bt}</table></section><p>후보는 기존 log-loss 조기 종료 때까지 저장된 가중치입니다. Macro-F1 기준으로 학습을 새로 계속한 결과가 아닙니다. 기존에 반복 관찰한 코호트의 탐색적 내부 비교이며 독립 검증이 아닙니다.</p><p><a href="comparison.json">상세 수치·선택 epoch</a> · <a href="macro_f1_oof_predictions.csv">468건 예측</a> · <a href="protocol.json">규칙</a> · <a href="audit.json">재현 검증</a></p>'''
    (OUT/'REPORT.html').write_text(doc,encoding='utf-8');write_json(OUT/'status.json',dict(status='complete',candidates=candidate_count))
    print(json.dumps(comparison,indent=2),flush=True)
if __name__=='__main__':main()
