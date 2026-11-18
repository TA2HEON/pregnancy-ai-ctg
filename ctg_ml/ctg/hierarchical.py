"""Two binary XGBoost models; fixed 0.5 hard routing, existing CV folds."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from xgboost import XGBClassifier

from .data import CLASS_NAMES, load_config, load_dataset, sha256, write_csv, write_json


def route(gate_scores, second_scores):
    gate_scores, second_scores = np.asarray(gate_scores), np.asarray(second_scores)
    passed = gate_scores >= .5
    if gate_scores.shape != second_scores.shape or not np.isfinite(gate_scores).all():
        raise ValueError('Invalid scores')
    if not np.isfinite(second_scores[passed]).all():
        raise ValueError('Routed records require second-stage scores')
    pred = np.zeros(len(gate_scores), dtype=int)
    pred[passed] = 1 + (second_scores[passed] >= .5).astype(int)
    return pred


def evaluate(y, pred):
    cm = confusion_matrix(y,pred,labels=[0,1,2])
    tp=int(cm[2,2]); fp=int(cm[:2,2].sum()); total=int(cm[2].sum())
    return {'n':len(y),'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)),
            'confusion_matrix_true_rows_pred_columns':cm.tolist(),
            'pathological_tp':tp,'pathological_fn':total-tp,'pathological_fp':fp,
            'pathological_recall':tp/total,'pathological_precision':tp/(tp+fp) if tp+fp else 0.,
            'pathological_fpr':fp/int(cm[:2].sum())}


def fit_binary(features, labels, tr, va, ids, params, seed, out):
    if set(labels[tr]) != {0,1} or set(labels[va]) != {0,1}:
        raise ValueError('Each binary fit/validation subset must contain both classes')
    counts=np.bincount(labels[tr],minlength=2)
    weights=len(tr)/(2*counts)
    model=XGBClassifier(**params,objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=4,random_state=seed)
    model.fit(features[tr],labels[tr],sample_weight=weights[labels[tr]],eval_set=[(features[va],labels[va])],verbose=False)
    booster=model.get_booster()[:int(model.best_iteration)+1]
    out.mkdir(parents=True)
    serialized=booster.save_raw(raw_format='json')
    (out/'model.json').write_bytes(serialized)
    restored=xgb.Booster();restored.load_model(bytearray((out/'model.json').read_bytes()))
    vp=restored.predict(xgb.DMatrix(features[va]))
    np.testing.assert_allclose(vp,model.predict_proba(features[va])[:,1],atol=1e-6)
    write_json(out/'metadata.json',{'seed':seed,'parameters':params,'class_weights':weights.tolist(),
                                  'train_record_ids':ids[tr].tolist(),'validation_record_ids':ids[va].tolist(),
                                  'train_class_counts':counts.tolist(),'best_iteration':int(model.best_iteration),
                                  'validation_logloss':float(log_loss(labels[va],np.column_stack([1-vp,vp]),labels=[0,1]))})
    write_csv(out/'history.csv',[{'iteration':i,'validation_logloss':float(v)} for i,v in enumerate(model.evals_result()['validation_0']['logloss'])])
    return restored


def run(config, baseline, output):
    baseline=Path(baseline).resolve(); output=Path(output).resolve()
    if output.exists(): raise FileExistsError('Use a new output folder')
    data,summary=load_dataset(config)
    old=json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
    if old['dataset_sha256']!=summary['dataset_sha256']: raise ValueError('Baseline dataset mismatch')
    if old['config']['xgboost']!=config['xgboost']: raise ValueError('Keep baseline XGBoost parameters fixed')
    ids,y,features=data['record_ids'],data['y'],data['features']
    if len(set(ids))!=len(ids): raise ValueError('Expected unique records')
    lookup={int(r):i for i,r in enumerate(ids)}
    folds=[]; seen=np.zeros(len(y),int)
    for f in old['folds']:
        splits={s:np.array([lookup[r] for r in f[s]],dtype=int) for s in ['train','validation','test']}
        if not np.array_equal(np.sort(np.concatenate(list(splits.values()))),np.arange(len(y))):
            raise ValueError('Each fold must partition all records without overlap')
        seen[splits['test']]+=1; folds.append(splits)
    if len(folds)!=5 or not np.all(seen==1): raise ValueError('Invalid OOF coverage')
    # Validate baseline provenance and predictions before any new training.
    prior_rows=list(csv.DictReader((baseline/'xgboost_oof_predictions.csv').open(encoding='utf-8-sig')))
    prior={int(r['record_id']):r for r in prior_rows}
    if len(prior_rows)!=len(y) or set(prior)!=set(ids): raise ValueError('Baseline IDs differ')
    flat=np.array([CLASS_NAMES.index(prior[int(r)]['predicted_class']) for r in ids])
    for rid,label in zip(ids,y):
        if prior[int(rid)]['true_class']!=CLASS_NAMES[label]: raise ValueError('Baseline labels differ')
    for i,f in enumerate(old['folds'],1):
        meta=json.loads((baseline/f'fold_{i}'/'xgboost'/'run_metadata.json').read_text(encoding='utf-8'))
        if meta['split_record_ids']!=f or meta['dataset_sha256']!=summary['dataset_sha256']:
            raise ValueError('Baseline fold provenance differs')
    output.mkdir(parents=True)
    plan={'protocol':'Hard hierarchical XGBoost: normal vs (suspicious,pathological), then suspicious vs pathological',
          'stage1_threshold':.5,'stage2_threshold':.5,'threshold_selection':'Fixed before evaluation; no tuning',
          'config':config,'dataset_sha256':summary['dataset_sha256'],'baseline_dir':str(baseline),
          'baseline_protocol_sha256':sha256(baseline/'protocol.json'),
          'baseline_predictions_sha256':sha256(baseline/'xgboost_oof_predictions.csv'),
          'code_sha256':sha256(__file__),'xgboost_version':importlib.metadata.version('xgboost'),
          'folds':old['folds'],'feature_names':summary['feature_names'],
          'stage2_training':'Only ground-truth suspicious/pathological in FIT and VALIDATION subsets',
          'stage2_inference':'Only records predicted non-normal by stage1; includes routed true normal records',
          'limitations':'Exploratory reuse of inspected cohort, not independent external validation. Fixed argmax/threshold comparison, not matched-FPR sensitivity comparison.'}
    write_json(output/'protocol.json',plan)
    gate=np.full(len(y),np.nan); second=np.full(len(y),np.nan); fold_id=np.zeros(len(y),int)
    fold_rows=[]
    for i,splits in enumerate(folds,1):
        tr,va,te=(splits[k] for k in ['train','validation','test'])
        stage1=fit_binary(features,(y!=0).astype(int),tr,va,ids,config['xgboost'],config['seed']+i,output/f'fold_{i}'/'stage1')
        tr2=tr[y[tr]!=0]; va2=va[y[va]!=0]
        stage2=fit_binary(features,(y==2).astype(int),tr2,va2,ids,config['xgboost'],config['seed']+i,output/f'fold_{i}'/'stage2')
        gate[te]=stage1.predict(xgb.DMatrix(features[te])); routed=te[gate[te]>=.5]
        if len(routed): second[routed]=stage2.predict(xgb.DMatrix(features[routed]))
        fold_id[te]=i; pred=route(gate[te],second[te]); m=evaluate(y[te],pred)
        write_json(output/f'fold_{i}'/'end_to_end_metrics.json',m)
        for name,pm in [('flat',evaluate(y[te],flat[te])),('hierarchical',m)]:
            fold_rows.append({'fold':i,'model':name,**{k:v for k,v in pm.items() if not isinstance(v,list)}})
        print(f'Fold {i}/5: stage2 fit={len(tr2)} val={len(va2)}; final accuracy={m["accuracy"]:.3f}, pathological={m["pathological_tp"]}/{int((y[te]==2).sum())}',flush=True)
    pred=route(gate,second)
    passed=gate>=.5; positive=y==2
    audit={'stage1_confusion_true_rows_pred_columns_normal_vs_non_normal':confusion_matrix(y!=0,passed,labels=[False,True]).tolist(),
           'pathological_total':int(positive.sum()),'pathological_pass_stage1':int((positive&passed).sum()),
           'pathological_lost_stage1':int((positive&~passed).sum()),
           'pathological_lost_stage2':int((positive&passed&(pred!=2)).sum()),
           'pathological_final_detected':int((positive&(pred==2)).sum()),
           'total_routed_to_stage2':int(passed.sum()),'true_normal_routed_to_stage2':int(((y==0)&passed).sum())}
    if audit['pathological_lost_stage1']+audit['pathological_lost_stage2']+audit['pathological_final_detected']!=audit['pathological_total']:
        raise AssertionError('Error accounting failed')
    results={'flat':evaluate(y,flat),'hierarchical':evaluate(y,pred),'stage_audit':audit,
             'paired_correctness':{'both_correct':int(((flat==y)&(pred==y)).sum()),
                                   'only_flat_correct':int(((flat==y)&(pred!=y)).sum()),
                                   'only_hierarchical_correct':int(((flat!=y)&(pred==y)).sum()),
                                   'both_wrong':int(((flat!=y)&(pred!=y)).sum())}}
    write_json(output/'results.json',results);write_csv(output/'fold_metrics.csv',fold_rows)
    rows=[{'record_id':int(r),'fold':int(fold_id[j]),'true_class':CLASS_NAMES[y[j]],
           'flat_predicted_class':CLASS_NAMES[flat[j]],'hierarchical_predicted_class':CLASS_NAMES[pred[j]],
           'stage1_non_normal_score':float(gate[j]),'routed_to_stage2':bool(passed[j]),
           'stage2_pathological_score':float(second[j]) if passed[j] else ''} for j,r in enumerate(ids)]
    write_csv(output/'oof_predictions.csv',rows)
    report(output,results)
    print(json.dumps(results,indent=2))


def report(output,r):
    a=r['stage_audit']
    lines=['# XGBoost 직접 3분류와 2단계 계층 분류 비교','',
           'CTU-UHB 468건(정상 190, 의심 216, 병적 62), 기존과 정확히 같은 5분할 및 내부 검증을 사용했습니다. 각 기록은 학습·조기종료에 사용되지 않은 모델로 한 번 평가했습니다.','',
           '1단계 정상/의심·병적, 2단계 의심/병적입니다. 두 단계 모두 점수 0.5를 기준으로 고정했습니다. 1단계 정상 판정은 2단계를 실행하지 않습니다. 2단계 학습·조기종료에는 해당 학습/검증 집합의 실제 의심·병적만 사용합니다. 평가에서는 실제 정답과 무관하게 1단계가 통과시킨 기록을 넣습니다.','',
           '| 방식 | 정확도 | Macro-F1 | 병적 재현율 | 병적 정밀도 | 비병적 406건 중 병적 오탐 |','|---|---:|---:|---:|---:|---:|']
    for key,label in [('flat','직접 3분류'),('hierarchical','2단계 계층 분류')]:
        m=r[key];lines.append(f'| {label} | {m["accuracy"]:.1%} | {m["macro_f1"]:.3f} | {m["pathological_recall"]:.1%} ({m["pathological_tp"]}/62) | {m["pathological_precision"]:.1%} | {m["pathological_fp"]}건 ({m["pathological_fpr"]:.1%}) |')
    lines+=['','## 병적 62건의 흐름','',
            f'- 1단계에서 정상으로 놓침: {a["pathological_lost_stage1"]}건',
            f'- 2단계로 전달된 병적: {a["pathological_pass_stage1"]}건',
            f'- 전달됐지만 2단계에서 의심으로 분류: {a["pathological_lost_stage2"]}건',
            f'- 최종 병적으로 분류: {a["pathological_final_detected"]}건','',
            '## 혼동행렬','', '행=실제, 열=예측.']
    for key in ['flat','hierarchical']:
        lines+=['',f'### {key}','','| 실제 / 예측 | 정상 | 의심 | 병적 |','|---|---:|---:|---:|']
        for label, row in zip(['정상','의심','병적'],r[key]['confusion_matrix_true_rows_pred_columns']):
            lines.append(f'| {label} | {row[0]} | {row[1]} | {row[2]} |')
    lines+=['','## 해석과 재현','',
            '- 두 모델은 기존 XGBoost와 같은 트리 설정을 사용하며, 각 단계 훈련 집합에서 이진 클래스 가중치를 별도로 계산합니다. 각 단계의 내부 검증 log-loss로 조기종료했습니다.',
            '- 기존 3분류는 최대 점수 클래스, 계층 분류는 각 단계 0.5 기준입니다. 오탐률을 동일하게 맞춘 비교는 아니며, 성능 차이는 구조뿐 아니라 결정 규칙·가중치 변경도 포함합니다.',
            '- 이번 평가를 보고 임계값이나 학습 설정을 재조정하지 않았습니다. 2단계 자체 성능을 전체 시스템 성능으로 제시하지 않습니다.',
            '- 이전에 살펴본 데이터의 탐색적 내부 검증입니다. 통계적 우월성·병원 외부 성능·실제 임상 경보 성능을 증명하지 않습니다.',
            '- 병적은 전문가 판독 라벨입니다. 의심+병적은 연구용 묶음이며 질환·응급 확정 라벨이 아닙니다. 신호 품질/라벨 제외와 분만 중 데이터라는 기존 한계가 유지됩니다.',
            '- `protocol.json`: 평가 전 고정 설정·기존 분할·출처 해시. `fold_metrics.csv`: 분할별 비교. `oof_predictions.csv`: 모든 기록의 단계별 점수와 최종 판정.',
            '- `fold_1`~`fold_5`에 각 단계 모델 JSON, 실제 학습/검증 기록 ID, 클래스 가중치, 학습 이력을 저장했습니다. 저장된 모델을 다시 불러온 뒤 추론했습니다.','',
            '```powershell',"# ctg_ml 폴더에서 새 폴더로 재실행", "& '..\\.venv-ctg\\Scripts\\python.exe' evaluate_hierarchical.py --output runs/hierarchical_new",'```','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'config.json'))
    p.add_argument('--baseline',default=str(Path(__file__).resolve().parents[1]/'runs/cv5_fixed_seed42'))
    p.add_argument('--output',required=True)
    a=p.parse_args();run(load_config(a.config),a.baseline,a.output)
