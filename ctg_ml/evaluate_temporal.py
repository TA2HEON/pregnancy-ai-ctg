"""Fixed three-arm feature experiment reusing the original five outer folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier

from ctg.cross_validation import compact
from ctg.data import CLASS_NAMES, load_config, load_dataset, sha256, write_csv, write_json
from ctg.pipeline import predictions_file
from ctg.temporal_features import extract_variant


def threshold_at_fpr(y, scores, target=.10):
    # Validation only. Smallest score threshold meeting the prespecified FPR cap.
    negatives = scores[y != 2]
    candidates = np.r_[np.unique(scores), np.inf]
    return float(next(t for t in candidates if np.mean(negatives >= t) <= target))


def run(config, baseline, output):
    output, baseline = Path(output).resolve(), Path(baseline).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    data, summary = load_dataset(config)
    old = json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
    if old['dataset_sha256'] != summary['dataset_sha256'] or old['config']['xgboost'] != config['xgboost']:
        raise ValueError('Baseline dataset or hyperparameters differ')
    y, ids = data['y'], data['record_ids']
    index = {int(r): i for i, r in enumerate(ids)}
    folds = [{s: np.array([index[int(r)] for r in records]) for s, records in fold.items()} for fold in old['folds']]
    coverage = np.zeros(len(y), int)
    for fold in folds:
        np.testing.assert_array_equal(np.sort(np.concatenate(list(fold.values()))), np.arange(len(y)))
        coverage[fold['test']] += 1
    assert np.all(coverage == 1)
    output.mkdir(parents=True)
    variants = ['baseline', 'temporal', 'temporal_events']
    write_json(output/'protocol.json', {
        'config': config, 'dataset_sha256': summary['dataset_sha256'], 'folds': old['folds'],
        'baseline_protocol_sha256': sha256(baseline/'protocol.json'), 'variants': variants,
        'code_sha256': {str(p): sha256(p) for p in [Path(__file__), Path(__file__).parent/'ctg/temporal_features.py', Path(__file__).parent/'ctg/features.py']},
        'selection': 'Fixed features and tree parameters; only early stopping uses inner validation. No outer-fold tuning.',
        'secondary_endpoint': 'Pathological score threshold selected separately in inner validation at FPR <= 10%; test FPR is not guaranteed to be 10%.',
        'event_definition': '1-second means only if all four samples valid. Prior 300s median with >=240 valid seconds. Deficit >=15bpm for >=15s; no gap bridging. Recovery to pre-event reference minus 5bpm, search until 120s after episode end, missing/end censored.',
        'scope': 'One 30-minute expert label per record; subwindows are features, not new labels. Exploratory previously inspected cohort, not clinical events or external validation.'})
    results, rows = {}, []
    with (baseline/'xgboost_oof_predictions.csv').open(encoding='utf-8-sig') as stream:
        old_predictions = {int(r['record_id']): r for r in csv.DictReader(stream)}
    for variant in variants:
        print('Extracting '+variant, flush=True)
        extracted = [extract_variant(x, variant) for x in data['x']]
        names = extracted[0][1]
        assert all(n == names for _, n in extracted)
        features = np.stack([f for f, _ in extracted])
        assert not np.isinf(features).any()
        if variant == 'baseline':
            np.testing.assert_allclose(features, data['features'], equal_nan=True, rtol=0, atol=0)
        root = output/variant
        root.mkdir()
        write_json(root/'feature_schema.json', {'names': names, 'variant': variant})
        np.savez_compressed(root/'features.npz', features=features, record_ids=ids)
        oof = np.full((len(y), 3), np.nan, np.float32)
        alerts = np.zeros(len(y), bool)
        decisions = []
        for i, split in enumerate(folds, 1):
            tr, va, te = (split[s] for s in ['train', 'validation', 'test'])
            weights = len(tr)/(3*np.bincount(y[tr], minlength=3))
            model = XGBClassifier(**config['xgboost'], objective='multi:softprob', num_class=3,
                                  eval_metric='mlogloss', tree_method='hist', n_jobs=4, random_state=config['seed']+i)
            model.fit(features[tr], y[tr], sample_weight=weights[y[tr]], eval_set=[(features[va], y[va])], verbose=False)
            booster = model.get_booster()[:int(model.best_iteration)+1]
            fold_dir = root/f'fold_{i}'
            fold_dir.mkdir()
            (fold_dir/'model.json').write_bytes(booster.save_raw(raw_format='json'))
            restored = xgb.Booster()
            restored.load_model(bytearray((fold_dir/'model.json').read_bytes()))
            pv = restored.predict(xgb.DMatrix(features[va]))
            pt = restored.predict(xgb.DMatrix(features[te]))
            np.testing.assert_allclose(pt, model.predict_proba(features[te]), atol=1e-6)
            threshold = threshold_at_fpr(y[va], pv[:, 2])
            oof[te] = pt
            alerts[te] = pt[:, 2] >= threshold
            predictions_file(fold_dir/'validation_predictions.csv', ids[va], y[va], pv)
            predictions_file(fold_dir/'test_predictions.csv', ids[te], y[te], pt)
            write_json(fold_dir/'metadata.json', {'seed': config['seed']+i, 'best_iteration': int(model.best_iteration),
                       'class_weights': weights.tolist(), 'split_record_ids': old['folds'][i-1],
                       'pathological_threshold': threshold if np.isfinite(threshold) else 'infinity',
                       'validation_fpr': float(np.mean(pv[y[va]!=2, 2] >= threshold)),
                       'validation_log_loss': model.evals_result()['validation_0']['mlogloss']})
            decisions.extend({'record_id': int(ids[j]), 'fold': i, 'pathological_alert': bool(alerts[j]),
                              'threshold': threshold, 'true_pathological': bool(y[j] == 2)} for j in te)
            m = compact(y[te], pt)
            rows.append({'variant': variant, 'fold': i, 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                         'pathological_tp': m['pathological_tp'], 'pathological_fp': m['pathological_fp']})
            print(f'{variant} fold {i}/5 complete', flush=True)
        assert np.isfinite(oof).all()
        np.testing.assert_allclose(oof.sum(1), 1, atol=1e-5)
        if variant == 'baseline':
            expected = np.array([[float(old_predictions[int(r)]['p_'+c]) for c in CLASS_NAMES] for r in ids])
            np.testing.assert_allclose(oof, expected, rtol=1e-6, atol=1e-7)
        predictions_file(root/'oof_predictions.csv', ids, y, oof)
        write_csv(root/'threshold_decisions.csv', decisions)
        m = compact(y, oof)
        m['feature_count'] = len(names)
        m['validation_selected_binary_threshold'] = {'tp': int(np.sum(alerts & (y==2))),
                                                    'fp': int(np.sum(alerts & (y!=2))),
                                                    'recall': float(np.mean(alerts[y==2])),
                                                    'fpr': float(np.mean(alerts[y!=2]))}
        results[variant] = m
    write_csv(output/'fold_metrics.csv', rows)
    write_json(output/'results.json', results)
    lines = ['# 시간 구간·지속·회복 특징 추가 실험', '',
             '기존과 동일한 468개 기록 및 5분할을 사용했습니다. 학습 설정은 고정했고, 학습 종료 시점만 내부 검증으로 선택했습니다. 기존 XGBoost 예측 재현도 확인했습니다.', '',
             '| 모델 | 특징 수 | 정확도 | Macro-F1 | 병적 발견 / 62 | 병적 오탐 / 406 |',
             '|---|---:|---:|---:|---:|---:|']
    for v, m in results.items():
        lines.append(f'| {v} | {m["feature_count"]} | {m["accuracy"]:.1%} | {m["macro_f1"]:.3f} | {m["pathological_tp"]} ({m["pathological_tp"]/62:.1%}) | {m["pathological_fp"]} ({m["pathological_fpr"]:.1%}) |')
    lines += ['', '## 내부 검증에서 병적 오탐률 10% 이하로 임계값 선택', '',
              '병적 점수에 대해 각 내부 검증 세트의 비병적 사례 오탐률을 10% 이하로 만드는 가장 낮은 임계값을 선택했습니다. 평가 세트의 오탐률을 10%로 맞춘 결과가 아니며, 실제 경보 정책도 아닙니다.', '',
              '| 모델 | 평가 병적 발견 / 62 | 평가 오탐 / 406 |', '|---|---:|---:|']
    for v, m in results.items():
        b = m['validation_selected_binary_threshold']
        lines.append(f'| {v} | {b["tp"]} ({b["recall"]:.1%}) | {b["fp"]} ({b["fpr"]:.1%}) |')
    lines += ['', '## 해석 범위', '',
              '- temporal: 기존 특징 + 마지막 5·10분/첫 10분 특징 + 전후 차이 + 5분 블록의 최소·최대·범위.',
              '- temporal_events: temporal + 과거 5분 중앙값 기준 하강 지속·깊이·회복·수축 피크 시차·신호 급변 특징. 임상적으로 검증된 기저선 또는 감속 검출기가 아닌 근사치입니다.',
              '- 신호가 끊기면 사건을 연결하지 않습니다. 회복 확인 중 신호가 끊기거나 기록이 끝나면 미회복 확정 대신 관찰 불완전으로 구분합니다. 급변 값을 자동 삭제하지 않습니다.',
              '- 30분 전체 정답을 유지합니다. 짧은 구간을 독립 사례로 늘리지 않았으며 시점별 정답, 발견 지연, 시간당 경보는 평가하지 않았습니다.',
              '- 이미 살펴본 공개 데이터의 탐색적 내부 비교이며 별도 병원·가정용 검증은 아닙니다. 동일 산모의 다른 기록 여부는 알 수 없습니다.',
              '- 결과를 본 뒤 특징·임계값을 재조정하지 않았습니다. 병적 62건, 동률 및 저품질 제외라는 한계가 유지됩니다.', '',
              '재현: `python evaluate_temporal.py --output runs/temporal_new`', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({v: {k: m[k] for k in ['accuracy', 'macro_f1', 'pathological_tp', 'pathological_fp']} for v, m in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent/'config.json'))
    parser.add_argument('--baseline', default=str(Path(__file__).parent/'runs/cv5_fixed_seed42'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(load_config(args.config), args.baseline, args.output)
