"""Separate binary-majority experiment, retaining original fold assignments."""
import copy,csv,gc,json
from pathlib import Path
import numpy as np
import torch
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits
import finetune_tabicl_local as ft
from ctg.data import annotation_votes,sha256,write_json,write_csv
from evaluate_neural_local import validate_folds
from search_local_models import metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/tabiclv2_binary_majority_20261021'
OLD=ROOT/'runs/tabiclv2_finetune_cpu_20261019'
original_loader=ft.load_inputs

def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def prepare():
    d,ds,source,features,provenance=original_loader()
    votes=annotation_votes(ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv','first',2)
    rows=[];keep=[];labels=[]
    for i,rid in enumerate(d['record_ids']):
        rid=int(rid);v=votes[rid];n=v.get(1,0);r=v.get(2,0)+v.get(3,0)
        old=int(d['y'][i]!=0);new=int(r>n) if r!=n else None
        rows.append(dict(record_id=rid,normal_votes=n,suspicious_votes=v.get(2,0),pathological_votes=v.get(3,0),review_votes=r,old_label=old,new_label=new,excluded=n==r,changed=new is not None and old!=new))
        if new is not None:keep.append(i);labels.append(new)
    assert len(keep)==466 and sum(r['changed'] for r in rows)==11
    keep=np.array(keep);y=np.array(labels);ids=d['record_ids'][keep];allowed=set(map(int,ids))
    derived={k:d[k][keep] for k in d.files if d[k].ndim and len(d[k])==468}
    derived['y']=y
    fnew={k:features[k][keep] for k in features.files if features[k].ndim and len(features[k])==468}
    fnew['y']=y
    newsource=copy.deepcopy(source)
    for fold in newsource['folds']:
        for key in ['train','validation','test']:fold[key]=[r for r in fold[key] if r in allowed]
    for plan in newsource['inner_folds']:
        plan['development_ids']=[r for r in plan['development_ids'] if r in allowed]
        for split in plan['splits']:
            for key in ['train','validation']:split[key]=[r for r in split[key] if r in allowed]
    validate_folds(ids,newsource['folds'])
    return (derived,ds,newsource,fnew,provenance),rows

def main():
    assert not OUT.exists(),'Use a fresh output directory'
    prepared,labels=prepare();d,ds,source,features,provenance=prepared
    OUT.mkdir(parents=True)
    write_csv(OUT/'label_changes_all468.csv',labels)
    np.savez_compressed(OUT/'derived_labels_and_features.npz',record_ids=d['record_ids'],y=d['y'],features=features['no_event26'])
    oldpaths=[OLD/'protocol.json',OLD/'results.json',OLD/'finetuned_oof_predictions.csv',ROOT/'artifacts/step2_plurality/dataset.npz',ROOT.parent/'ExpertAnnCTU-UHB-CTG_20150203.csv']
    oldpaths+=list(OLD.glob('fold_*/*.pkl'))+list(OLD.glob('fold_*/*weights.ckpt'))
    oldhashes={str(p):sha256(p) for p in oldpaths}
    rule=dict(date='2026-10-21 Asia/Seoul',population='Original included 468 only; previously excluded records not reintroduced',label_rule='Per expert first CSV row step2. normal=1 -> 0; suspicious=2 and pathological=3 -> 1; majority of valid votes; ties excluded',kept=len(d['y']),normal=int(sum(d['y']==0)),review=int(sum(d['y']==1)),excluded_ids=[r['record_id'] for r in labels if r['excluded']],changed_ids=[r['record_id'] for r in labels if r['changed']],fold_policy='Preserve prior memberships, remove the two ties from all roles; no reshuffle',training='Same original pretrained checkpoint, 26 features, seeds, learning rate, 30 epochs/patience 8, threshold .5; no old fine-tuned weights used',source_hashes=oldhashes,derived_sha256=sha256(OUT/'derived_labels_and_features.npz'),wrapper_sha256=sha256(__file__))
    write_json(OUT/'label_protocol.json',rule)
    (OUT/'experiment_runner.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(rule,ensure_ascii=True),flush=True)
    ft.load_inputs=lambda:prepared
    ft.run(OUT)
    # Disambiguate original source hash from the derived labels actually used.
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    protocol.update(label_changes=True,label_protocol='label_protocol.json',derived_labels_and_features_sha256=rule['derived_sha256'],dataset_sha256_meaning='Original unchanged waveform dataset; labels and membership overridden by label_protocol.json',context='Original train/validation/test memberships with binary ties removed. New binary-majority labels in gradients, validation, ICL context and test scoring.',selection='Fixed same 26 features and hyperparameters as prior run; no new feature search. Checkpoint selected by internal validation logloss.')
    write_json(OUT/'protocol.json',protocol)
    ids=d['record_ids'];y=d['y'];x=features['no_event26'];lookup={int(r):i for i,r in enumerate(ids)}
    folds=validate_folds(ids,source['folds']);lock=json.loads((OUT/'selection_lock.json').read_text())
    assert all(sha256(OUT/p)==h for p,h in lock.items())
    reloaded=0;max_delta=0.
    with threadpool_limits(limits=8):
        for kind in ['pretrained','finetuned']:
            pred={int(r['record_id']):r for r in csvrows(OUT/f'{kind}_oof_predictions.csv')}
            assert set(pred)==set(map(int,ids)) and len(pred)==466
            for k,fold in enumerate(folds,1):
                folder=OUT/f'fold_{k}';sel=json.loads((folder/'selection.json').read_text());history=json.loads((folder/'history.json').read_text())
                best=history['history'][0]['primary'];chosen=0
                for h in history['history'][1:]:
                    if h['primary']>best+.0001:best=h['primary'];chosen=h['epoch']
                assert chosen==sel['selected_epoch']
                assert sel['train_ids']==ids[fold['train']].tolist() and sel['validation_ids']==ids[fold['validation']].tolist()
                assert sel['optimizer_steps']>1 and any(s['sampled_parameter_delta']>0 for s in history['steps'])
                dev=np.array([lookup[r] for r in sel['context_ids']]);assert set(dev)==set(np.r_[fold['train'],fold['validation']])
                m=TabICLClassifier.load(folder/f'{kind}.pkl',device='cpu')
                encoded=m.ensemble_generator_.unique_filter_.transform(m.X_encoder_.transform(x[dev]))
                np.testing.assert_allclose(m.ensemble_generator_.X_,encoded,rtol=0,atol=0)
                np.testing.assert_array_equal(m.ensemble_generator_.y_,m.y_encoder_.transform(y[dev]))
                te=fold['test'];p=m.predict_proba(x[te])[:,1]
                for i,prob in zip(te,p):
                    r=pred[int(ids[i])];assert int(r['true_class'])==int(y[i]) and int(r['fold'])==k
                    assert int(r['predicted_class'])==int(prob>=.5)
                    max_delta=max(max_delta,abs(float(prob)-float(r['review_score'])))
                del m;gc.collect();reloaded+=1
    assert max_delta<1e-7 and not ft.NETWORK_ATTEMPTS
    assert all(sha256(p)==h for p,h in oldhashes.items())
    old={int(r['record_id']):r for r in csvrows(OLD/'finetuned_oof_predictions.csv')}
    new={int(r['record_id']):r for r in csvrows(OUT/'finetuned_oof_predictions.csv')}
    oldp=np.array([float(old[int(r)]['review_score']) for r in ids]);newp=np.array([float(new[int(r)]['review_score']) for r in ids])
    oldy=np.array([int(old[int(r)]['true_class']) for r in ids]);op=oldp>=.5;npred=newp>=.5
    comparison=dict(old_original_468=json.loads((OLD/'results.json').read_text())['finetuned'],old_same466_old_labels=metrics(oldy,oldp,op),old_same466_new_labels=metrics(y,oldp,op),retrained_same466_new_labels=metrics(y,newp,npred),newly_correct=int(np.sum((op!=y)&(npred==y))),newly_wrong=int(np.sum((op==y)&(npred!=y))))
    comparison['retraining_gain_percentage_points']=100*(comparison['retrained_same466_new_labels']['accuracy']-comparison['old_same466_new_labels']['accuracy'])
    write_json(OUT/'comparison.json',comparison)
    write_csv(OUT/'paired_predictions.csv',[dict(record_id=int(r),fold=int(new[int(r)]['fold']),old_label=int(oldy[i]),new_label=int(y[i]),old_score=float(oldp[i]),new_score=float(newp[i]),old_correct_new_label=bool(op[i]==y[i]),new_correct_new_label=bool(npred[i]==y[i])) for i,r in enumerate(ids)])
    write_json(OUT/'audit.json',dict(passed=True,reloaded_models=reloaded,context_features_and_new_labels_verified=True,each_record_tested_once=True,selection_reproduced=True,real_gradient_updates=True,max_prediction_delta=max_delta,old_files_unchanged=True,excluded_ids=rule['excluded_ids']))
    labels_table=[('이전 보고 결과 / 기존 정답 / 468건','old_original_468'),('기존 예측 / 기존 정답 / 466건','old_same466_old_labels'),('기존 예측 / 새 정답 / 466건','old_same466_new_labels'),('재학습 예측 / 새 정답 / 466건','retrained_same466_new_labels')]
    table=''.join(f"<tr><td>{name}</td><td>{comparison[key]['correct']}/{comparison[key]['n']}</td><td>{comparison[key]['accuracy']:.2%}</td><td>{comparison[key]['review_recall']:.2%}</td><td>{comparison[key]['normal_fpr']:.2%}</td></tr>" for name,key in labels_table)
    html=f'''<!doctype html><meta charset="utf-8"><title>이진 다수결 재학습 비교</title><style>body{{max-width:1100px;margin:35px auto;padding:20px;font:16px/1.7 'Malgun Gothic',sans-serif;color:#20354b}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}section{{margin:25px 0}}a{{color:#006e8d}}</style><h1>이진 다수결 정답으로 재학습한 결과</h1><p>2026-10-21 · 기존 모델·원본 보존 · TabICLv2 전체 가중치 미세조정</p><section><p>기존 468건에서 전문가별 의심·병적 표를 먼저 합쳤습니다. 정답 변경 {len(rule['changed_ids'])}건, 동률 제외 {rule['excluded_ids']}. 최종 정상 {rule['normal']}건 / 확인 필요 {rule['review']}건, 총 466건입니다.</p><p>기존 5분할 소속을 유지하고 동률 기록만 학습·검증·테스트·문맥에서 제거했습니다. 동일 26개 특징, 원래 사전학습 가중치에서 시작, 동일 seed와 학습 설정, 임계값 0.5를 사용했습니다. 각 테스트 기록은 자신을 학습·선택·문맥에 사용하지 않은 모델로 한 번 평가했습니다.</p></section><table><tr><th>비교 조건</th><th>정답 수</th><th>정확도</th><th>확인 필요 재현율</th><th>정상 오탐률</th></tr>{table}</table><p><b>같은 466건·새 정답 기준 재학습 효과: {comparison['retraining_gain_percentage_points']:+.2f}%p.</b> 기존 예측 대비 새로 맞힌 기록 {comparison['newly_correct']}건, 새로 틀린 기록 {comparison['newly_wrong']}건입니다.</p><p>이전 468건·기존 정답 결과와의 단순 차이에는 제외와 정답 변경 효과가 섞입니다. 기존 모델의 과거 학습에는 당시 규칙에 따른 동률 기록이 포함됐으므로, 위 비교는 기존 시스템 대비 새 규칙 재학습 효과이며 라벨 변경만의 순수 효과를 분리한 대조 실험은 아닙니다. 기존 데이터의 반복 내부 평가이며 독립 병원 검증 성능이 아닙니다.</p><p><a href="label_changes_all468.csv">전체 라벨 변경표</a> · <a href="paired_predictions.csv">기록별 전후 예측</a> · <a href="comparison.json">비교 수치</a> · <a href="audit.json">재로딩 검증</a> · <a href="label_protocol.json">실험 규칙</a> · <a href="snapshot.html">학습 과정</a></p>'''
    (OUT/'REPORT.html').write_text(html,encoding='utf-8')
    print(json.dumps(comparison,ensure_ascii=True,indent=2),flush=True)

if __name__=='__main__':main()
