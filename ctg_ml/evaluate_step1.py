"""Train-only Step 1 expansion, fixed original Step 2 validation and test folds."""
import argparse
import csv
import importlib.metadata
import json
from collections import Counter
from pathlib import Path
import numpy as np
import xgboost as xgb
from xgboost import XGBClassifier
from ctg.cross_validation import compact
from ctg.data import CLASS_NAMES, load_config, load_dataset, sha256, write_csv, write_json
from ctg.pipeline import predictions_file
from ctg.step1 import prepare_step1, training_additions


def run(config, baseline, output):
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    data, summary = load_dataset(config)
    protocol = json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
    if protocol['dataset_sha256'] != summary['dataset_sha256'] or protocol['config']['xgboost'] != config['xgboost']:
        raise ValueError('Baseline data or parameters differ')
    ids, y, features = data['record_ids'], data['y'], data['features']
    index = {int(r): i for i, r in enumerate(ids)}
    coverage = Counter()
    for fold in protocol['folds']:
        all_ids = [r for values in fold.values() for r in values]
        assert len(all_ids) == len(set(all_ids)) == len(ids) and set(all_ids) == set(ids)
        coverage.update(fold['test'])
    assert set(coverage.values()) == {1} and set(coverage) == set(ids)
    output.mkdir(parents=True)
    write_json(output/'protocol.json', {
        'config': config, 'dataset_sha256': summary['dataset_sha256'], 'folds': protocol['folds'],
        'source_sha256': summary['source_sha256'], 'baseline_protocol_sha256': sha256(baseline/'protocol.json'),
        'code_sha256': {name: sha256(Path(__file__).parent/name) for name in ['evaluate_step1.py','ctg/step1.py','ctg/data.py','ctg/features.py']},
        'versions': {p: importlib.metadata.version(p) for p in ['numpy','scikit-learn','xgboost']},
        'arms': ['step2_only','step2_plus_step1'],
        'alignment': 'Step1=[stageI_end-14400,stageI_end-7200), Step2=[stageI_end-7200,stageI_end). Only full windows, no overlap. StageI_end=Pos. II.st.; when -1 use record end as existing research convention. Exclude incomplete Step1 rather than pad/shift.',
        'labels': 'Step1 uses eval_step1, same dedup/plurality/min-expert rules as Step2. No copied Step2 labels.',
        'selection': 'Existing 34 features and XGBoost parameters fixed. Step1 from TRAIN records only; validation/test remain original Step2. Early stop using validation mlogloss; no outer tuning.',
        'weighting': 'One sample per eligible window; inverse class-frequency weights recomputed using training windows only.',
        'scope': 'Non-commercial exploratory internal research; added windows are not independent pregnancies. No alarms or commercial deployment.',
        'annotation_source': 'https://people.ciirc.cvut.cz/~spilkjir/data.html',
        'citation': 'Hruban et al. Agreement on intrapartum cardiotocogram recordings between expert obstetricians. J Eval Clin Pract 21(4):694-702, 2015.'})
    step1, manifest = prepare_step1(config, ids)
    write_csv(output/'step1_manifest.csv', manifest)
    np.savez_compressed(output/'step1_dataset.npz', **step1)
    additions_summary = {'eligible_records': len(step1['y']), 'candidate_records': len(ids),
                         'status_counts': dict(Counter(r['status'] for r in manifest)),
                         'class_counts': dict(zip(CLASS_NAMES, np.bincount(step1['y'], minlength=3).tolist())),
                         'dataset_sha256': sha256(output/'step1_dataset.npz')}
    write_json(output/'step1_summary.json', additions_summary)
    print('Step1 '+json.dumps(additions_summary), flush=True)
    with (baseline/'xgboost_oof_predictions.csv').open(encoding='utf-8-sig') as stream:
        previous = {int(r['record_id']): r for r in csv.DictReader(stream)}
    results, fold_rows = {}, []
    for arm in ['step2_only', 'step2_plus_step1']:
        root = output/arm
        root.mkdir()
        write_json(root/'feature_schema.json', {'names': summary['feature_names']})
        oof = np.full((len(y), 3), np.nan, np.float32)
        for number, fold in enumerate(protocol['folds'], 1):
            tr, va, te = (np.array([index[r] for r in fold[s]]) for s in ['train','validation','test'])
            extra = training_additions(step1['record_ids'], fold) if arm == 'step2_plus_step1' else np.array([], int)
            fit_x = np.concatenate([features[tr], step1['features'][extra]])
            fit_y = np.concatenate([y[tr], step1['y'][extra]])
            counts = np.bincount(fit_y, minlength=3)
            weights = len(fit_y)/(3*counts)
            model = XGBClassifier(**config['xgboost'], objective='multi:softprob', num_class=3,
                                  eval_metric='mlogloss', tree_method='hist', n_jobs=4, random_state=config['seed']+number)
            model.fit(fit_x, fit_y, sample_weight=weights[fit_y], eval_set=[(features[va],y[va])], verbose=False)
            booster = model.get_booster()[:int(model.best_iteration)+1]
            out = root/f'fold_{number}'
            out.mkdir()
            (out/'model.json').write_bytes(booster.save_raw(raw_format='json'))
            restored = xgb.Booster()
            restored.load_model(bytearray((out/'model.json').read_bytes()))
            pv = restored.predict(xgb.DMatrix(features[va]))
            pt = restored.predict(xgb.DMatrix(features[te]))
            np.testing.assert_allclose(pt, model.predict_proba(features[te]), atol=1e-6)
            oof[te] = pt
            predictions_file(out/'validation_predictions.csv', ids[va], y[va], pv)
            predictions_file(out/'test_predictions.csv', ids[te], y[te], pt)
            write_json(out/'metadata.json', {'seed': config['seed']+number, 'split_record_ids': fold,
                       'step1_train_record_ids': step1['record_ids'][extra].tolist(),
                       'train_windows': len(fit_y), 'train_class_counts': counts.tolist(),
                       'train_class_weights': weights.tolist(), 'best_iteration': int(model.best_iteration),
                       'validation_log_loss': model.evals_result()['validation_0']['mlogloss']})
            m = compact(y[te], pt)
            fold_rows.append({'arm': arm, 'fold': number, 'step2_train': len(tr), 'step1_train': len(extra),
                              'train_windows': len(fit_y), 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'],
                              'pathological_tp': m['pathological_tp'], 'pathological_fp': m['pathological_fp']})
            print(f'{arm} fold {number}: train {len(tr)}+{len(extra)} complete', flush=True)
        assert np.isfinite(oof).all()
        np.testing.assert_allclose(oof.sum(1), 1, atol=1e-5)
        if arm == 'step2_only':
            expected = np.array([[float(previous[int(r)]['p_'+c]) for c in CLASS_NAMES] for r in ids])
            np.testing.assert_allclose(oof, expected, rtol=1e-6, atol=1e-7)
        predictions_file(root/'oof_predictions.csv', ids, y, oof)
        results[arm] = compact(y, oof)
    write_json(output/'results.json', results)
    write_csv(output/'fold_metrics.csv', fold_rows)
    lines = ['# Step 1 학습 구간 추가 실험', '',
             '기존 468개 기록의 Step 2 검증·평가 구간을 그대로 유지했습니다. 같은 기록의 Step 1은 해당 기록이 학습에 속하는 분할에서만 추가했습니다. 기준 모델의 이전 예측 재현을 확인했습니다.', '',
             f'추가 가능한 Step 1: {len(step1["y"])}개. 클래스별 수: {additions_summary["class_counts"]}. 이는 새 산모 수가 아닌 같은 기록의 앞선 구간 수입니다.', '',
             '| 방식 | 정확도 | Macro-F1 | 병적 발견 / 62 | 비병적 오탐 / 406 |', '|---|---:|---:|---:|---:|']
    for arm, m in results.items():
        lines.append(f'| {arm} | {m["accuracy"]:.1%} | {m["macro_f1"]:.3f} | {m["pathological_tp"]} ({m["pathological_tp"]/62:.1%}) | {m["pathological_fp"]} ({m["pathological_fpr"]:.1%}) |')
    lines += ['', '## 분할별 학습 구간 수', '', '| 분할 | 기존 Step 2 | 추가 Step 1 | 합계 |', '|---|---:|---:|---:|']
    for r in fold_rows:
        if r['arm'] == 'step2_plus_step1':
            lines.append(f'| {r["fold"]} | {r["step2_train"]} | {r["step1_train"]} | {r["train_windows"]} |')
    lines += ['', '## 해석과 제한', '',
              '- Step 1과 Step 2는 각각 해당 전문가 판독으로 학습했습니다. 반복 판독 중 첫 CSV 행, 유효 전문가 최소 5명, 유일한 최다 득표, FHR/UC 유효 비율 50% 기준을 유지했습니다.',
              '- Step 1은 분만 1기 종료 전 60~30분의 완전한 구간만 포함했습니다. 부족한 구간은 이동·패딩하지 않고 제외했습니다. 분만 2기 위치가 -1이면 기존과 같이 기록 끝을 1기 끝으로 간주한 연구용 정렬 가정입니다.',
              '- 특징 34개와 XGBoost 설정을 고정했습니다. 추가 구간을 포함한 학습 자료의 클래스 빈도로 가중치를 다시 계산했습니다. 결과는 구간 추가와 이에 따른 가중치 변화의 효과를 함께 포함합니다.',
              '- 기존 공개 자료를 재사용한 탐색적 내부 평가입니다. 동일 기록은 분리했으나 기록 간 동일 산모 여부는 확인할 수 없습니다. 외부 병원·가정용·시점별 경보 성능이 아닙니다.',
              '- 전문가 라벨은 비상업적 이용 및 Hruban et al., J Eval Clin Pract 21(4):694–702 (2015) 인용 조건입니다. 상업적 이용 권한을 확보했다는 의미가 아닙니다.',
              '- 출처: https://people.ciirc.cvut.cz/~spilkjir/data.html', '',
              '재현: `python evaluate_step1.py --output runs/step1_new`', '']
    (output/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({a:{k:m[k] for k in ['accuracy','macro_f1','pathological_tp','pathological_fp']} for a,m in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent/'config.json'))
    parser.add_argument('--baseline', default=str(Path(__file__).parent/'runs/cv5_fixed_seed42'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(load_config(args.config), args.baseline, args.output)
