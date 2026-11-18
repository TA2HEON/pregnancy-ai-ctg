"""Fit one research binary XGBoost on all development records, or infer on raw CTG."""
import argparse
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier
from ctg.data import load_config, load_dataset, preprocess, sha256, write_json
from ctg.features import extract_features


def train(config, cv, output):
    cv, output = Path(cv).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new model directory')
    data, summary = load_dataset(config)
    protocol = json.loads((cv/'protocol.json').read_text(encoding='utf-8'))
    if protocol['dataset_sha256'] != summary['dataset_sha256'] or protocol['config']['xgboost'] != config['xgboost']:
        raise ValueError('CV provenance mismatch')
    if protocol['feature_names'] != summary['feature_names']:
        raise ValueError('Feature schema mismatch')
    rounds = []
    for i, fold in enumerate(protocol['folds'], 1):
        metadata = json.loads((cv/f'fold_{i}'/'metadata.json').read_text(encoding='utf-8'))
        if metadata['train_record_ids'] != fold['train'] or metadata['validation_record_ids'] != fold['validation']:
            raise ValueError('CV fold provenance mismatch')
        rounds.append(int(metadata['best_iteration'])+1)
    # Fixed aggregation of INNER-validation choices, not outer-test optimization.
    n_estimators = int(np.median(rounds))
    params = dict(config['xgboost'])
    params.pop('early_stopping_rounds')
    params['n_estimators'] = n_estimators
    y = (data['y'] != 0).astype(int)
    counts = np.bincount(y, minlength=2)
    weights = len(y)/(2*counts)
    output.mkdir(parents=True)
    write_json(output/'training_plan.json', {
        'model': 'binary XGBoost', 'dataset_sha256': summary['dataset_sha256'],
        'training_records': data['record_ids'].tolist(), 'class_counts': counts.tolist(),
        'class_weights': weights.tolist(), 'config': config, 'parameters': params,
        'seed': config['seed'], 'cv_inner_selected_rounds': rounds,
        'round_selection': 'Integer median of the five inner-validation-selected boosting-round counts',
        'cv_protocol_sha256': sha256(cv/'protocol.json'),
        'code_sha256': sha256(__file__), 'xgboost_version': xgb.__version__,
        'scope': 'Final development fit on all 468 records. No new held-out performance estimate; no alarms or deployment.'})
    model = XGBClassifier(**params, objective='binary:logistic', eval_metric='logloss',
                          tree_method='hist', n_jobs=4, random_state=config['seed'])
    model.fit(data['features'], y, sample_weight=weights[y], verbose=False)
    path = output/'model.json'
    path.write_bytes(model.get_booster().save_raw(raw_format='json'))
    restored = xgb.Booster()
    restored.load_model(bytearray(path.read_bytes()))
    expected = model.predict_proba(data['features'])[:, 1]
    actual = restored.predict(xgb.DMatrix(data['features']))
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    schema = summary['feature_names']
    for i in range(len(y)):
        features, names = extract_features(data['x'][i])
        if names != schema: raise ValueError('Feature names differ')
        np.testing.assert_allclose(features, data['features'][i], rtol=0, atol=0, equal_nan=True)
    write_json(output/'contract.json', {
        'class_order': ['normal','needs_review'], 'mapping': 'needs_review = suspicious OR pathological',
        'threshold': .5, 'feature_names': schema, 'model_sha256': sha256(path),
        'features_code_sha256': sha256(Path(__file__).parent/'ctg/features.py'),
        'raw_input': 'numpy .npy float-compatible shape [7200,2]; columns FHR bpm, UC CTU device-relative units; 4Hz, full preceding 30 minutes',
        'min_fhr_valid_fraction': config['min_fhr_valid_fraction'],
        'min_uc_valid_fraction': config['min_uc_valid_fraction'],
        'score_meaning': 'Uncalibrated model scores, not clinical risk probabilities',
        'research_only': True, 'no_signal_action': 'insufficient_signal, no classification',
        'limitation': 'Not raw ECG/EHG input. Device-specific UC and antepartum/home data require validation.'})
    write_json(output/'serialization_check.json', {'records':len(y),'max_abs_error':float(np.max(np.abs(actual-expected))),
               'raw_feature_equivalence':'all 468 passed','not_a_performance_evaluation':True})
    report = ['# 정상 / 확인 필요 최종 개발용 모델', '',
              f'XGBoost를 Step 2의 468개 기록 전체(정상 190, 확인 필요 278)로 처음부터 학습했습니다. 특징은 기존 34개입니다. 학습 seed는 {config["seed"]}입니다.', '',
              f'교차검증 내부 검증에서 선택한 트리 수는 {rounds}이며, 중앙값 {n_estimators}개로 최종 학습했습니다. 별도 평가 자료를 보고 트리 수를 선택하지 않았습니다.', '',
              '**이 단일 모델에는 아직 새로운 독립 평가 성능이 없습니다.** 이전 5분할 정확도 76.5%, 확인 필요 재현율 77.3%, 정상 특이도 75.3%는 교차검증 모델들의 결과이며 이 파일의 독립 시험 성능이 아닙니다.', '',
              '모델은 `model.json`, 입력·출력 규격은 `contract.json`, 학습 근거는 `training_plan.json`에 저장했습니다. 저장 전후 예측과 원신호 특징 추출의 일치를 확인했습니다.', '',
              '## 입력과 출력', '',
              '- 입력: 4Hz의 연속 30분 FHR·UC 수치. numpy 배열 형태는 `[7200,2]`입니다. 원시 ECG/EHG를 바로 넣을 수 없습니다.',
              '- 출력: 정상 / 확인 필요 및 두 클래스 점수. 확인 필요는 의심·병적을 합친 연구용 라벨입니다. 점수는 보정된 임상 위험 확률이 아닙니다.',
              '- 신호 품질 기준을 충족하지 못하면 `insufficient_signal`을 반환하며 정상으로 처리하지 않습니다.',
              '- 새 데이터의 장치 단위·표본 주기·측정 환경을 먼저 확인해야 합니다. 조산·응급 판단·실시간 알람·ONNX 변환은 이번 작업에 포함하지 않았습니다.', '',
              '## 실행', '', '```powershell',
              "& '..\\.venv-ctg\\Scripts\\python.exe' binary_model.py predict --model-dir runs/binary_final_seed42 --input-npy 새CTG.npy", '```', '',
              '비상업적 연구용 전문가 라벨 이용 조건이 적용됩니다. 기존 연구 한계와 출처는 프로젝트 README를 참고하세요.', '']
    (output/'REPORT.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps({'trained_records':len(y),'feature_count':len(schema),'boosting_rounds':n_estimators,
                      'inner_selected_rounds':rounds,'model_bytes':path.stat().st_size,'output':str(output)},ensure_ascii=False))


def predict(model_dir, raw):
    root = Path(model_dir)
    c = json.loads((root/'contract.json').read_text(encoding='utf-8'))
    if sha256(root/'model.json') != c['model_sha256']:
        raise ValueError('Model file changed')
    if sha256(Path(__file__).parent/'ctg/features.py') != c['features_code_sha256']:
        raise ValueError('Feature implementation differs from training')
    x, quality = preprocess(raw)
    result = {'research_only':True, **quality}
    if any(quality[k] < c['min_'+k] for k in ['fhr_valid_fraction','uc_valid_fraction']):
        return dict(result, status='insufficient_signal')
    f, names = extract_features(x)
    if names != c['feature_names']: raise ValueError('Feature schema mismatch')
    model = xgb.Booster(); model.load_model(bytearray((root/'model.json').read_bytes()))
    score = float(model.predict(xgb.DMatrix(f[None]))[0])
    return dict(result, status='research_prediction', predicted_class=c['class_order'][int(score >= c['threshold'])],
                scores={'normal':1-score,'needs_review':score}, score_meaning=c['score_meaning'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train')
    p.add_argument('--config',default=str(Path(__file__).parent/'config.json'))
    p.add_argument('--cv',default=str(Path(__file__).parent/'runs/binary_cv5_seed42'))
    p.add_argument('--output',required=True)
    p=sub.add_parser('predict');p.add_argument('--model-dir',required=True);p.add_argument('--input-npy',required=True)
    args=parser.parse_args()
    if args.command=='train': train(load_config(args.config),args.cv,args.output)
    else: print(json.dumps(predict(args.model_dir,np.load(args.input_npy,allow_pickle=False)),ensure_ascii=False,indent=2))
