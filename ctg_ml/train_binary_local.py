"""One binary model with a fixed train/validation/test split for local research."""
import argparse
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from ctg.data import load_config, load_dataset, sha256, write_csv, write_json
from ctg.hierarchical import fit_binary
from evaluate_binary import evaluate


def run(config, output, max_rounds):
    out=Path(output).resolve()
    if out.exists(): raise FileExistsError('Use a new output directory')
    data,summary=load_dataset(config)
    ids,y,f=data['record_ids'],(data['y']!=0).astype(int),data['features']
    tr,va,te=(data[k] for k in ['train','validation','test'])
    np.testing.assert_array_equal(np.sort(np.concatenate([tr,va,te])),np.arange(len(y)))
    params=dict(config['xgboost'],n_estimators=max_rounds)
    out.mkdir(parents=True)
    plan={'mode':'single_holdout','dataset_sha256':summary['dataset_sha256'],'config':config,
          'source_sha256':summary['source_sha256'],'parameters':params,'threshold':.5,
          'seed':config['seed'],'code_sha256':sha256(__file__),'xgboost_version':xgb.__version__,
          'split_record_ids':{k:ids[ix].tolist() for k,ix in [('train',tr),('validation',va),('test',te)]},
          'split_class_counts':{k:np.bincount(y[ix],minlength=2).tolist() for k,ix in [('train',tr),('validation',va),('test',te)]},
          'scope':'Original fixed single split, previously inspected cohort. Test excluded from fit and early stopping, but repeated local experiments are not new independent validation.'}
    write_json(out/'training_plan.json',plan)
    print(f'Train={len(tr)} Validation={len(va)} Test={len(te)}; max rounds={max_rounds}; early-stop patience={params["early_stopping_rounds"]}',flush=True)
    print('Training only on TRAIN; selecting stopping point only on VALIDATION...',flush=True)
    booster=fit_binary(f,y,tr,va,ids,params,config['seed'],out/'model')
    modelroot=out/'model'
    write_json(modelroot/'contract.json',{
        'class_order':['normal','needs_review'],'mapping':'needs_review = suspicious OR pathological',
        'threshold':.5,'feature_names':summary['feature_names'],
        'model_sha256':sha256(modelroot/'model.json'),
        'features_code_sha256':sha256(Path(__file__).parent/'ctg/features.py'),
        'raw_input':'numpy .npy [7200,2]: FHR bpm and CTU-compatible UC; 4Hz, 30 minutes',
        'min_fhr_valid_fraction':config['min_fhr_valid_fraction'],'min_uc_valid_fraction':config['min_uc_valid_fraction'],
        'score_meaning':'Uncalibrated model scores, not clinical risk probabilities','research_only':True})
    results={}
    for name,ix in [('validation',va),('test',te)]:
        score=booster.predict(xgb.DMatrix(f[ix]))
        results[name]=evaluate(y[ix],score)
        results[name]['n']=len(ix)
        write_csv(out/f'{name}_predictions.csv',[{'record_id':int(ids[j]),'true_class':int(y[j]),
                  'needs_review_score':float(s),'predicted_class':int(s>=.5)} for j,s in zip(ix,score)])
    write_json(out/'metrics.json',results)
    metadata=json.loads((modelroot/'metadata.json').read_text(encoding='utf-8'))
    rounds=metadata['best_iteration']+1
    m=results['test']; cm=m['confusion_matrix_true_rows_pred_columns']
    lines=['# 단일 모델 이진 분류 학습 결과','',
           f'정상 / 확인 필요(의심+병적)를 분류하는 XGBoost를 학습했습니다. 학습 {len(tr)}건, 검증 {len(va)}건, 테스트 {len(te)}건을 분리했습니다.', '',
           f'최대 {max_rounds}단계 중 검증 손실로 선택한 {rounds}단계의 모델을 저장했습니다. 테스트 데이터는 학습·조기 종료 선택에 사용하지 않았습니다.', '',
           '| 테스트 지표 | 결과 |','|---|---:|',
           f'| 정확도 | {m["accuracy"]:.1%} |', f'| 확인 필요 재현율 | {m["review_recall"]:.1%} |',
           f'| 정상 특이도 | {m["normal_specificity"]:.1%} |',f'| 정상 오탐률 | {m["normal_fpr"]:.1%} |',
           f'| ROC-AUC | {m["roc_auc"]:.3f} |','',
           '| 실제 / 예측 | 정상 | 확인 필요 |','|---|---:|---:|',
           f'| 정상 | {cm[0][0]} | {cm[0][1]} |',f'| 확인 필요 | {cm[1][0]} | {cm[1][1]} |','',
           '주의: 기존에 여러 번 살펴본 공개 데이터의 고정 단일분할입니다. 새 병원에서의 독립 성능이나 5분할 전체 성능이 아닙니다. 테스트 점수를 보고 설정을 반복 조정하면 평가에 과적합할 수 있습니다.', '',
           '모델과 학습 이력은 `model/`, 평가 결과는 `metrics.json`, 기록별 예측은 `test_predictions.csv`, 분할 명단과 설정은 `training_plan.json`에 있습니다. 점수는 보정된 임상 위험 확률이 아니며 조산·응급 알람을 판단하지 않습니다.', '']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Selected rounds: {rounds}',flush=True)
    print(json.dumps({'test':m,'output':str(out)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(Path(__file__).parent/'config.json'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--max-rounds',type=int,default=600)
    args=parser.parse_args()
    if args.max_rounds<1: parser.error('--max-rounds must be positive')
    run(load_config(args.config),args.output,args.max_rounds)
