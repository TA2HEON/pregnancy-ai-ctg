"""Standalone normal vs needs-review XGBoost, original fixed five folds."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
from ctg.data import CLASS_NAMES, load_config, load_dataset, sha256, write_csv, write_json
from ctg.hierarchical import fit_binary


def evaluate(y, score):
    pred = np.asarray(score) >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,pred)), 'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'review_recall':float(tp/(tp+fn)), 'normal_specificity':float(tn/(tn+fp)),
            'normal_fpr':float(fp/(tn+fp)), 'review_precision':float(tp/(tp+fp)) if tp+fp else 0.,
            'roc_auc':float(roc_auc_score(y,score)), 'average_precision':float(average_precision_score(y,score)),
            'confusion_matrix_true_rows_pred_columns':[[int(tn),int(fp)],[int(fn),int(tp)]]}


def run(config, output):
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError('Use a fresh output directory')
    base=Path(__file__).parent/'runs/cv5_fixed_seed42'
    old=json.loads((base/'protocol.json').read_text(encoding='utf-8'))
    data,summary=load_dataset(config)
    if old['dataset_sha256']!=summary['dataset_sha256'] or old['config']['xgboost']!=config['xgboost']:
        raise ValueError('Baseline mismatch')
    ids, original, features=data['record_ids'],data['y'],data['features']
    y=(original!=0).astype(int)
    lookup={int(r):i for i,r in enumerate(ids)}
    folds=[]; seen=np.zeros(len(y),int)
    for fold in old['folds']:
        split={s:np.array([lookup[r] for r in fold[s]]) for s in ['train','validation','test']}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))),np.arange(len(y)))
        seen[split['test']]+=1; folds.append(split)
    assert np.all(seen==1)
    output.mkdir(parents=True)
    write_json(output/'protocol.json',{'config':config,'folds':old['folds'],'dataset_sha256':summary['dataset_sha256'],
               'source_sha256':summary['source_sha256'],'feature_names':summary['feature_names'],
               'code_sha256':{'runner':sha256(__file__),'fit':sha256(Path(__file__).parent/'ctg/hierarchical.py')},
               'xgboost_version':xgb.__version__, 'threshold':.5,
               'label_mapping':{'normal':0,'suspicious':1,'pathological':1},
               'selection':'Fixed 34 features and tree settings. Inner validation early stopping only; no threshold tuning.',
               'scope':'Step2 only, 468 records retained from original 3-class cohort. Original label ties remain excluded; no Step1 augmentation. Same formulation as former hierarchical stage1, now evaluated standalone. Previously inspected internal cohort, not external/home/preterm validation.'})
    score=np.full(len(y),np.nan); fold_id=np.zeros(len(y),int); metrics=[]
    for i,split in enumerate(folds,1):
        tr,va,te=(split[s] for s in ['train','validation','test'])
        model=fit_binary(features,y,tr,va,ids,config['xgboost'],config['seed']+i,output/f'fold_{i}')
        score[te]=model.predict(xgb.DMatrix(features[te])); fold_id[te]=i
        write_csv(output/f'fold_{i}'/'test_predictions.csv',[{'record_id':int(ids[j]),'label':int(y[j]),'review_score':float(score[j])} for j in te])
        metrics.append({'fold':i,**{k:v for k,v in evaluate(y[te],score[te]).items() if not isinstance(v,list)}})
        print(f'Fold {i}/5 complete',flush=True)
    assert np.isfinite(score).all() and np.all((score>=0)&(score<=1))
    result=evaluate(y,score)
    result['n']=len(y)
    result['class_counts']={'normal':int((y==0).sum()),'needs_review':int((y==1).sum())}
    result['always_review_accuracy']=float(y.mean())
    result['original_class_review_counts']={c:{'total':int((original==k).sum()),'flagged':int(np.sum((original==k)&(score>=.5)))} for k,c in enumerate(CLASS_NAMES)}
    prior=Path(__file__).parent/'runs/hierarchical_cv5_seed42/oof_predictions.csv'
    if prior.exists():
        with prior.open(encoding='utf-8-sig') as stream: rows={int(r['record_id']):r for r in csv.DictReader(stream)}
        np.testing.assert_allclose(score,[float(rows[int(r)]['stage1_non_normal_score']) for r in ids],rtol=1e-6,atol=1e-7)
        result['previous_stage1_reproduced']=True
    write_json(output/'results.json',result)
    write_csv(output/'fold_metrics.csv',metrics)
    write_csv(output/'oof_predictions.csv',[{'record_id':int(r),'fold':int(fold_id[j]),'original_class':CLASS_NAMES[original[j]],
              'binary_true':int(y[j]),'review_score':float(score[j]),'binary_predicted':int(score[j]>=.5)} for j,r in enumerate(ids)])
    tn,fp=result['confusion_matrix_true_rows_pred_columns'][0]; fn,tp=result['confusion_matrix_true_rows_pred_columns'][1]
    text=['# 정상 / 확인 필요 이진 분류 평가','',
          '기존 Step 2 468건(정상 190, 의심·병적 278)을 같은 5분할로 평가했습니다. XGBoost 특징 34개와 학습 설정, 점수 임계값 0.5를 고정했습니다. Step 1 추가 및 시간 구간 특징 확장은 적용하지 않았습니다.','',
          '| 지표 | 결과 |','|---|---:|']
    for label,key in [('정확도','accuracy'),('확인 필요 재현율','review_recall'),('정상 특이도','normal_specificity'),('정상 오탐률','normal_fpr'),('확인 필요 정밀도','review_precision')]:
        text.append(f'| {label} | {result[key]:.1%} |')
    text += [f'| Macro-F1 | {result["macro_f1"]:.3f} |',f'| ROC-AUC | {result["roc_auc"]:.3f} |',f'| Average precision | {result["average_precision"]:.3f} |','',
             '| 실제 / 예측 | 정상 | 확인 필요 |','|---|---:|---:|',f'| 정상 190건 | {tn} | {fp} |',f'| 확인 필요 278건 | {fn} | {tp} |','',
             '## 해석','',
             f'- 모두 확인 필요로 예측하는 단순 기준 정확도는 {result["always_review_accuracy"]:.1%}입니다.',
             '- 이전 계층 분류의 첫 단계와 동일한 문제·설정입니다. 새로 재학습하여 이전 첫 단계 점수 재현을 확인했습니다. 새로운 독립 데이터에서의 재현은 아닙니다.',
             '- 3분류 정확도와 직접 비교해 성능이 개선됐다고 주장할 수 없습니다. 목표가 2분류로 달라졌습니다.',
             '- 원래 병적 사례가 확인 필요로 분류된 비율은 병적 진단 성능이 아닙니다. 의심과 병적을 구분하지 않습니다.',
             '- 3분류 라벨을 만든 뒤 의심·병적을 묶었습니다. 전문가의 투표를 처음부터 이진으로 다시 집계하지 않았고 기존 동률·품질 제외를 유지했습니다.',
             '- 산모의 독립성을 보장할 식별자는 없습니다. 기록 단위 분리를 사용했습니다. 현재 상태의 전문가 판독 재현이며 조산·미래 응급상황·가정용 경보 검증이 아닙니다.',
             '- 모델 점수는 보정된 임상 위험 확률이 아닙니다. 평가 결과를 보고 임계값을 조정하지 않았습니다.','',
             '재현: `python evaluate_binary.py --output runs/binary_new`','']
    (output/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(Path(__file__).parent/'config.json'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args();run(load_config(args.config),args.output)
