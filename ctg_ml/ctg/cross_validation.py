"""Fixed-configuration outer CV with a separate inner early-stopping holdout."""
import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import CLASS_NAMES, load_config, load_dataset, sha256, write_csv, write_json
from .pipeline import metrics, predictions_file, train


def make_folds(y, record_ids, seed=42):
    if len(set(record_ids)) != len(y):
        raise ValueError('One window per unique record required; use grouped splits otherwise')
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    seen = np.zeros(len(y), dtype=int)
    for i, (development, test) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        fit, val = train_test_split(development, test_size=.25, stratify=y[development], random_state=seed+i)
        splits = {'train':np.sort(fit), 'validation':np.sort(val), 'test':np.sort(test)}
        joined = np.concatenate(list(splits.values()))
        if not np.array_equal(np.sort(joined), np.arange(len(y))):
            raise AssertionError('Fold overlap or missing records')
        seen[test] += 1
        folds.append(splits)
    if not np.all(seen == 1):
        raise AssertionError('Each record must be evaluated exactly once')
    return folds


def compact(y, p):
    m = metrics(y, p)
    cm = np.asarray(m['confusion_matrix_true_rows_pred_columns'])
    m['pathological_tp'] = int(cm[2,2])
    m['pathological_fn'] = int(cm[2,:2].sum())
    m['pathological_fp'] = int(cm[:2,2].sum())
    m['pathological_fpr'] = float(cm[:2,2].sum()/cm[:2].sum())
    return m


def run(config, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a fresh CV output folder; existing experiments are preserved')
    data, summary = load_dataset(config)
    y, ids = data['y'], data['record_ids']
    folds = make_folds(y, ids, config['seed'])
    plan = {'protocol':'five-fold stratified record-level outer CV, fixed hyperparameters, separate 25% inner validation for early stopping',
            'config':config, 'dataset_sha256':summary['dataset_sha256'],
            'code_sha256':{name:sha256(Path(__file__).parent/name) for name in ['cross_validation.py','pipeline.py','model.py','features.py','data.py']},
            'models':['cnn','xgboost'], 'class_names':CLASS_NAMES,
            'limitations':['Exploratory internal validation of previously inspected data, not a new independent test cohort.',
                          'One window per record; cross-record maternal identity is unknown.',
                          'Excludes annotation ties and low-quality signals; not whole-cohort performance.',
                          'No tuning on outer folds, no alarm threshold tuning, no augmentation, no external validation.'],
            'folds':[{s:ids[ix].tolist() for s,ix in fold.items()} for fold in folds]}
    output.mkdir(parents=True)
    write_json(output/'protocol.json', plan)
    fold_ids = np.zeros(len(y), dtype=int)
    oof = {model:np.full((len(y),3), np.nan, dtype=np.float32) for model in ['cnn','xgboost','majority']}
    fold_rows = []
    for i, splits in enumerate(folds, 1):
        test = splits['test']; fold_ids[test] = i
        fold_config = dict(config, run_dir=str(output/f'fold_{i}'))
        for model in ['cnn','xgboost','majority']:
            if model == 'majority':
                # Trained only on this fold's fit subset, same as learned models.
                counts = np.bincount(y[splits['train']], minlength=3)
                probs = np.tile(counts/counts.sum(), (len(test),1))
            else:
                print(f'Fold {i}/5 {model}: fit={len(splits["train"])} val={len(splits["validation"])} test={len(test)}', flush=True)
                log = output/f'fold_{i}_{model}.log'
                with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream):
                    probs = train(fold_config, model, split_override=splits, seed_override=config['seed']+i)
            oof[model][test] = probs
            m = compact(y[test], probs)
            fold_rows.append({'fold':i,'model':model,'n':len(test),'accuracy':m['accuracy'],'macro_f1':m['macro_f1'],
                              'pathological_recall':m['per_class']['pathological']['recall'],
                              'pathological_precision':m['per_class']['pathological']['precision'],
                              'pathological_tp':m['pathological_tp'],'pathological_fn':m['pathological_fn'],
                              'pathological_fp':m['pathological_fp'],'pathological_fpr':m['pathological_fpr']})
            print(f'{model}: accuracy={m["accuracy"]:.3f}, macroF1={m["macro_f1"]:.3f}', flush=True)
    write_csv(output/'fold_metrics.csv',fold_rows)
    write_csv(output/'oof_assignment.csv',[{'record_id':int(r),'outer_test_fold':int(f),'label':CLASS_NAMES[int(label)]} for r,f,label in zip(ids,fold_ids,y)])
    results = {}
    for model, probs in oof.items():
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1,atol=1e-5):
            raise AssertionError('OOF coverage or probabilities invalid')
        m = compact(y,probs)
        rows = [r for r in fold_rows if r['model']==model]
        m['fold_summary'] = {key:{'mean':float(np.mean([r[key] for r in rows])),
                                  'sd':float(np.std([r[key] for r in rows],ddof=1)),
                                  'min':float(min(r[key] for r in rows)), 'max':float(max(r[key] for r in rows))}
                             for key in ['accuracy','macro_f1','pathological_recall','pathological_precision','pathological_fpr']}
        results[model] = m
        predictions_file(output/f'{model}_oof_predictions.csv',ids,y,probs)
    write_json(output/'results.json',results)
    render_report(output,results,fold_rows)
    print(json.dumps({k:{'accuracy':v['accuracy'],'macro_f1':v['macro_f1'],'pathological_tp':v['pathological_tp'],
                         'pathological_fp':v['pathological_fp']} for k,v in results.items()},indent=2))


def render_report(output, results, fold_rows):
    lines = ['# CTG CNN·XGBoost 연구용 기준 성능 — 5분할 교차검증', '',
             '2026-10-13 실행. CTU-UHB 552건 중 사전 정의된 라벨·품질 조건을 통과한 468건(정상 190, 의심 216, 병적 62)을 평가했습니다.', '',
             '각 기록은 자신을 학습·조기 종료에 사용하지 않은 모델로 정확히 한 번 평가했습니다. 두 모델은 같은 분할을 사용했습니다. 각 분할에서 약 60% 학습, 20% 내부 검증, 20% 외부 평가이며, 여기서 외부 평가는 다른 병원이 아니라 해당 분할의 보류 데이터입니다.', '',
             '**아래 표는 468건 전체의 out-of-fold 예측을 모은 값입니다. 최종 단일 모델이나 가정용 임상 성능이 아닙니다.**', '',
             '| 모델 | 정확도 | Macro-F1 | 병적 재현율 | 병적 정밀도 | 병적 오탐 / 비병적 406건 |',
             '|---|---:|---:|---:|---:|---:|']
    for name,m in results.items():
        pc=m['per_class']['pathological']
        lines.append(f'| {name} | {m["accuracy"]:.1%} | {m["macro_f1"]:.3f} | {pc["recall"]:.1%} ({m["pathological_tp"]}/62) | {pc["precision"]:.1%} | {m["pathological_fp"]}/406 ({m["pathological_fpr"]:.1%}) |')
    lines += ['', 'majority는 각 학습 집합에서 가장 많은 클래스를 항상 선택하는 단순 비교 기준입니다. 오탐은 전문가 정답에 대한 병적 분류 오탐이며 실제 경보 횟수나 임상 오진률이 아닙니다.', '',
              '## 분할에 따른 변동', '', '| 모델 | 정확도 평균 ± 표준편차 | Macro-F1 평균 ± 표준편차 | 병적 재현율 범위 |', '|---|---:|---:|---:|']
    for name,m in results.items():
        s=m['fold_summary']; a=s['accuracy']; f=s['macro_f1']; r=s['pathological_recall']
        lines.append(f'| {name} | {a["mean"]:.1%} ± {a["sd"]:.1%} | {f["mean"]:.3f} ± {f["sd"]:.3f} | {r["min"]:.1%}–{r["max"]:.1%} |')
    lines += ['', '표준편차는 5개 분할 결과의 변동이며 신뢰구간이 아닙니다. 분할마다 학습·검증 구성 및 초기화 seed가 함께 달라지므로 변동의 원인을 분리하지 않습니다.', '',
              '## 혼동행렬', '', '행은 실제 전문가 라벨, 열은 예측입니다. 순서는 정상 / 의심 / 병적입니다.']
    for name,m in results.items():
        lines += ['',f'### {name}', '', '| 실제 / 예측 | 정상 | 의심 | 병적 |','|---|---:|---:|---:|']
        for label,row in zip(['정상','의심','병적'],m['confusion_matrix_true_rows_pred_columns']):
            lines.append(f'| {label} | {row[0]} | {row[1]} | {row[2]} |')
    lines += ['', '## 해석 범위', '',
              '- 기존 단일분할 실험에서 사용했던 설정을 고정했습니다. CNN 최대 60 epoch·patience 12, XGBoost 최대 600트리·조기종료 40입니다. CNN은 내부 검증 Macro-F1, XGBoost는 내부 검증 log-loss로 선택했습니다.',
              '- 평가 폴드로 학습 횟수·특징·경보 임계값을 선택하지 않았습니다. pH 및 분만 결과는 입력이 아닙니다.',
              '- 이 공개 데이터는 이전 실험에서 이미 살펴봤습니다. 이번 결과는 탐색적 내부 검증이며 완전히 새 독립 시험이나 병원 외부 검증은 아닙니다.',
              '- 기록 단위 분리입니다. 기록 간 동일 산모 여부는 확인할 식별자가 없습니다.',
              '- 552건 중 투표 동률 52건, 유효 판독 부족 1건, FHR 품질 부족 31건을 제외했습니다. 전체 환자군에서의 성능이 아닙니다.',
              '- 정답은 연구용 투표 집계로 만든 분만 중 전문가 3분류입니다. 산전 가정용·저산소증 확정·응급 판단 성능을 뜻하지 않습니다.',
              '- 병적 62건으로 제한적입니다. 이 결과를 보고 반복 튜닝할 경우 별도의 평가 계획과 최종 외부 검증이 필요합니다.', '',
              '## 재현과 산출물', '',
              '`protocol.json`: 평가 전 저장한 설정·코드 해시·데이터 해시·각 분할의 기록 ID.',
              '`fold_metrics.csv`: 모델별·분할별 지표. `results.json`: 전체 지표와 클래스별 결과.',
              '`*_oof_predictions.csv`: 기록별 정답과 평가 예측. `oof_assignment.csv`: 각 기록의 평가 폴드.',
              '`fold_1`~`fold_5`: 각 모델의 체크포인트·학습 이력·검증/평가 지표. `fold_*_*.log`: 학습 로그.', '',
              '```powershell', "# ctg_ml 폴더에서 새 출력 경로로 실행", "& '..\\.venv-ctg\\Scripts\\python.exe' evaluate_cv.py --output runs/cv5_new", '```', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'config.json'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    run(load_config(args.config),args.output)
