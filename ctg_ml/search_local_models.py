"""Local nested-CV search. Freeze candidates before inspecting any outer predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from pathlib import Path
import joblib
import numpy as np
import sklearn
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from ctg.data import load_config, load_dataset, sha256, write_json, write_csv
from ctg.temporal_features import extract_variant
from evaluate_feature_groups import feature_groups
from evaluate_neural_local import validate_folds, publish

ROOT = Path(__file__).resolve().parent
THRESHOLDS = np.round(np.arange(.30, .701, .025), 3)


def candidates():
    result = []
    for feature in ['all34', 'no_event26', 'basic_stats18', 'fhr_only19', 'temporal159', 'events175']:
        specs = []
        for depth in [2, 3, 4]:
            for trees, rate in [(200, .05), (600, .03)]:
                for balanced in [False, True]:
                    specs.append(('xgb', dict(max_depth=depth, n_estimators=trees, learning_rate=rate), balanced))
        specs += [('extra', dict(min_samples_leaf=n, n_estimators=300), True) for n in [1, 3]]
        specs += [('forest', dict(min_samples_leaf=2, n_estimators=300), True)]
        specs += [('svm', dict(C=c), True) for c in [.3, 1., 3., 10.]]
        specs += [('logistic', dict(C=c), True) for c in [.1, 1.]]
        specs += [('hist', dict(max_leaf_nodes=n), True) for n in [7, 15]]
        for family, params, balanced in specs:
            result.append(dict(id=f'c{len(result):03d}', feature=feature, family=family, params=params, balanced=balanced))
    return result


def estimator(spec, seed):
    family, params = spec['family'], spec['params']
    weight = 'balanced' if spec['balanced'] else None
    if family == 'xgb':
        return xgb.XGBClassifier(**params, min_child_weight=3, reg_lambda=5., subsample=.8,
            colsample_bytree=.8, objective='binary:logistic', eval_metric='logloss', tree_method='hist', n_jobs=1, random_state=seed)
    if family == 'extra':
        model = ExtraTreesClassifier(**params, max_features='sqrt', class_weight=weight, n_jobs=1, random_state=seed)
    elif family == 'forest':
        model = RandomForestClassifier(**params, max_features=.8, class_weight=weight, n_jobs=1, random_state=seed)
    elif family == 'svm':
        model = SVC(**params, gamma='scale', probability=True, class_weight=weight, random_state=seed)
    elif family == 'logistic':
        model = LogisticRegression(**params, class_weight=weight, max_iter=3000, random_state=seed)
    elif family == 'hist':
        model = HistGradientBoostingClassifier(**params, max_iter=250, learning_rate=.04, l2_regularization=5.,
            min_samples_leaf=15, early_stopping=False, class_weight=weight, random_state=seed)
    else:
        raise ValueError(family)
    # Only derived feature NaNs are filled; waveform values/masks remain untouched.
    steps = [SimpleImputer(strategy='median', keep_empty_features=True)]
    if family in ['svm', 'logistic']:
        steps.append(StandardScaler())
    return make_pipeline(*steps, model)


def fit_model(spec, features, y, train, seed):
    model = estimator(spec, seed)
    kwargs = {}
    if spec['family'] == 'xgb' and spec['balanced']:
        kwargs['sample_weight'] = compute_sample_weight('balanced', y[train])
    model.fit(features[train], y[train], **kwargs)
    return model


def threshold_choice(y, p):
    return float(max(THRESHOLDS, key=lambda t: (accuracy_score(y, p >= t), -abs(t-.5))))


def candidate_cv(spec, features, y, splits, seed):
    p = np.full(len(y), np.nan)
    for k, (train, val) in enumerate(splits):
        model = fit_model(spec, features, y, train, seed+k)
        p[val] = model.predict_proba(features[val])[:, 1]
    assert np.isfinite(p).all()
    threshold = threshold_choice(y, p)
    return spec['id'], p, dict(id=spec['id'], family=spec['family'], feature=spec['feature'],
        accuracy=float(accuracy_score(y, p >= threshold)), threshold=threshold,
        accuracy_at_half=float(accuracy_score(y, p >= .5)), logloss=float(log_loss(y, p)))


def choose_models(specs, matrix, y):
    rows = []
    for i, spec in enumerate(specs):
        t = threshold_choice(y, matrix[:, i])
        rows.append((accuracy_score(y, matrix[:, i] >= t), -log_loss(y, matrix[:, i]), i, t))
    best = max(rows, key=lambda r: (r[0], r[1], -r[2]))
    loss_best = min(range(len(specs)), key=lambda i: log_loss(y, matrix[:, i]))
    # Greedy averaging, selected by inner OOF logloss only. Fixed 30 steps; retain best prefix.
    selected, running, history = [], np.zeros(len(y)), []
    for step in range(30):
        losses = [log_loss(y, (running+matrix[:, i])/(step+1)) for i in range(len(specs))]
        pick = int(np.argmin(losses)); selected.append(pick); running += matrix[:, pick]
        history.append(float(losses[pick]))
    selected = selected[:int(np.argmin(history))+1]
    weights = np.bincount(selected, minlength=len(specs))/len(selected)
    blend = matrix @ weights
    return dict(single_index=int(best[2]), single_threshold=float(best[3]),
        loss_single_index=int(loss_best), ensemble_weights=weights.tolist(),
        ensemble_threshold=threshold_choice(y, blend), ensemble_inner_logloss=float(log_loss(y, blend)),
        ensemble_inner_accuracy=float(accuracy_score(y, blend >= threshold_choice(y, blend))),
        greedy_logloss_history=history)


def metrics(y, p, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, prediction)), macro_f1=float(f1_score(y, prediction, average='macro')),
        review_recall=float(tp/(tp+fn)), normal_fpr=float(fp/(tn+fp)), roc_auc=float(roc_auc_score(y, p)),
        correct=int(tp+tn), n=len(y), confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def prepare_features(d, ds):
    names = ds['feature_names']; groups = feature_groups(names)
    features = {k:d['features'][:, [names.index(n) for n in groups[k]]]
                for k in ['all34', 'no_event26', 'basic_stats18', 'fhr_only19']}
    contracts = {k:groups[k] for k in features}
    cache = ROOT/'runs/temporal_cv5_seed42_v2'
    old = json.loads((cache/'protocol.json').read_text(encoding='utf-8'))
    assert old['dataset_sha256'] == ds['dataset_sha256']
    for variant, name in [('temporal', 'temporal159'), ('temporal_events', 'events175')]:
        data = np.load(cache/variant/'features.npz')
        np.testing.assert_array_equal(data['record_ids'], d['record_ids'])
        for j in [0, 123, len(d['y'])-1]:
            values, keys = extract_variant(d['x'][j], variant)
            np.testing.assert_allclose(data['features'][j], values, equal_nan=True)
        features[name] = data['features']; contracts[name] = keys
    return features, contracts


def run(root, workers=8):
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=True)
    if (root/'protocol.json').exists():
        raise FileExistsError('Choose a new output directory')
    state = dict(status='preparing', started_at=time.time(), completed_runs=0, total_runs=0,
                 message='원본 데이터 검증 중', current='', fits=[], results={})
    publish(root, state)
    try:
        d, ds = load_dataset(load_config(ROOT/'config.json'))
        ids = d['record_ids']; y = (d['y'] != 0).astype(int)
        old = json.loads((ROOT/'runs/binary_cv5_seed42/protocol.json').read_text(encoding='utf-8'))
        assert old['dataset_sha256'] == ds['dataset_sha256']
        folds = validate_folds(ids, old['folds']); specs = candidates()
        features, contracts = prepare_features(d, ds)
        np.savez_compressed(root/'features.npz', record_ids=ids, y=y, **features)
        inner_plans = []
        for k, f in enumerate(folds):
            dev = np.sort(np.r_[f['train'], f['validation']])
            splits = list(StratifiedKFold(3, shuffle=True, random_state=1042+k).split(dev, y[dev]))
            inner_plans.append((dev, splits))
        protocol = dict(dataset_sha256=ds['dataset_sha256'], source_sha256=ds['source_sha256'],
            code_sha256=sha256(__file__), feature_code_sha256=sha256(ROOT/'ctg/temporal_features.py'),
            folds=old['folds'], candidates=specs, feature_names=contracts, threshold_grid=THRESHOLDS.tolist(),
            inner_folds=[dict(development_ids=ids[dev].tolist(), splits=[dict(train=ids[dev[a]].tolist(),
                validation=ids[dev[b]].tolist()) for a, b in splits]) for dev, splits in inner_plans],
            selection='3-fold inner OOF: single maximizes accuracy with logloss tiebreak. Ensemble greedy 30-step logloss averaging, best prefix. Threshold maximizes inner OOF accuracy with closest-to-0.5 tiebreak.',
            primary='ensemble_tuned', secondary=['single_tuned','ensemble_half','single_logloss_half'],
            final_refit='Each selected candidate refitted on complete outer development train+validation; test excluded.',
            preprocessing='Unchanged waveform/masks, labels and all 468 records. Non-XGB derived-feature NaNs filled by inner-training medians; SVM/logistic scaled on inner-training only. No waveform interpolation.',
            limitations='Previously inspected cohort: exploratory internal nested CV, not independent external verification. Larger development refit than previous 280/281-record training; gains are not attributable to algorithm alone.',
            local_only=True, workers=workers, versions=dict(sklearn=sklearn.__version__, xgboost=xgb.__version__))
        write_json(root/'protocol.json', protocol)
        state.update(status='training', total_runs=5*len(specs),
            message=f'로컬 CPU · {len(specs)}개 후보 × 내부 3분할 × 외부 5분할 · 테스트 결과는 마지막에 계산')
        publish(root, state)
        with threadpool_limits(limits=1):
            for k, (dev, splits) in enumerate(inner_plans, 1):
                out = root/f'fold_{k}'; out.mkdir()
                state['current'] = f'외부 분할 {k}/5 · 내부 검증'; publish(root, state)
                matrix = np.full((len(dev), len(specs)), np.nan); records = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(candidate_cv, spec, features[spec['feature']][dev], y[dev], splits, 2000+k*10)
                               for spec in specs]
                    for future in as_completed(futures):
                        candidate_id, p, row = future.result(); index = int(candidate_id[1:]); matrix[:, index] = p
                        records.append(row); state['completed_runs'] += 1
                        state['fits'].append(dict(fold=k, **row)); publish(root, state)
                        if len(records) % 12 == 0:
                            print(f'fold={k} candidates={len(records)}/{len(specs)} inner_best={max(r["accuracy"] for r in records):.3f}', flush=True)
                write_csv(out/'inner_scores.csv', sorted(records, key=lambda r:r['id']))
                np.savez_compressed(out/'inner_oof.npz', record_ids=ids[dev], probabilities=matrix, y=y[dev])
                selection = choose_models(specs, matrix, y[dev]); write_json(out/'selection.json', selection)
                used = sorted(set(np.flatnonzero(selection['ensemble_weights']).tolist()+
                                  [selection['single_index'], selection['loss_single_index']]))
                state['current'] = f'외부 분할 {k}/5 · 선택한 {len(used)}개 모델 전체 개발 데이터로 재학습'; publish(root, state)
                artifacts = []
                for i in used:
                    model = fit_model(specs[i], features[specs[i]['feature']], y, dev, 3000+k)
                    path = out/(specs[i]['id']+'.joblib'); joblib.dump(model, path)
                    artifacts.append(dict(id=specs[i]['id'], sha256=sha256(path), train_ids=ids[dev].tolist()))
                write_json(out/'models.json', artifacts)
        # All selections/model files are frozen before any outer test prediction.
        lock = {str(p.relative_to(root)):sha256(p) for p in root.glob('fold_*/*') if p.suffix in ['.json','.joblib']}
        write_json(root/'selection_lock.json', lock)
        state.update(status='evaluating', current='全468개 외부 테스트 예측', message='모든 후보 검증·선택·재학습 완료. 테스트 평가 및 저장 모델 재검증 중.'); publish(root, state)
        methods = ['ensemble_tuned', 'single_tuned', 'ensemble_half', 'single_logloss_half']
        output = {name:[] for name in methods}
        for k, f in enumerate(folds, 1):
            out = root/f'fold_{k}'; selection = json.loads((out/'selection.json').read_text())
            predictions = {}
            for artifact in json.loads((out/'models.json').read_text()):
                i = int(artifact['id'][1:]); path = out/(artifact['id']+'.joblib')
                assert sha256(path) == artifact['sha256']
                assert not set(artifact['train_ids']) & set(ids[f['test']].tolist())
                model = joblib.load(path)
                predictions[i] = model.predict_proba(features[specs[i]['feature']][f['test']])[:, 1]
            blend = sum(predictions[i]*w for i, w in enumerate(selection['ensemble_weights']) if w > 0)
            variants = dict(ensemble_tuned=(blend, selection['ensemble_threshold']), ensemble_half=(blend, .5),
                single_tuned=(predictions[selection['single_index']], selection['single_threshold']),
                single_logloss_half=(predictions[selection['loss_single_index']], .5))
            for name, (p, threshold) in variants.items():
                output[name] += [dict(record_id=int(ids[j]), fold=k, true_class=int(y[j]), review_score=float(score),
                    threshold=float(threshold), predicted_class=int(score >= threshold)) for j, score in zip(f['test'], p)]
        for name, rows in output.items():
            rows.sort(key=lambda r:r['record_id'])
            assert len(rows)==len(ids) and len(set(r['record_id'] for r in rows))==len(ids)
            yy=np.array([r['true_class'] for r in rows]); pp=np.array([r['review_score'] for r in rows]); pred=np.array([r['predicted_class'] for r in rows])
            state['results'][name]=metrics(yy, pp, pred)
            state['results'][name]['fold_accuracy']=[float(np.mean([r['true_class']==r['predicted_class'] for r in rows if r['fold']==k])) for k in range(1,6)]
            write_csv(root/(name+'_oof_predictions.csv'), rows)
        assert all(sha256(root/p)==digest for p, digest in lock.items())
        write_json(root/'results.json', state['results'])
        write_json(root/'audit.json', dict(passed=True, unique_records=len(ids), test_once=True,
            saved_models_reloaded=True, selection_lock_unchanged=True, training_local=True,
            inner_fits=5*len(specs)*3, selected_refits=sum(len(json.loads(p.read_text())) for p in root.glob('fold_*/models.json'))))
        state.update(status='complete', finished_at=time.time(), message='로컬 학습 및 평가 완료'); publish(root, state)
        html=(ROOT/'search_dashboard.html').read_text(encoding='utf-8').replace('const FROZEN=null;',
            'const FROZEN='+json.dumps(state, ensure_ascii=False).replace('</','<\\/')+';')
        (root/'snapshot.html').write_text(html, encoding='utf-8')
        print(json.dumps(state['results'], ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        state.update(status='failed', message=f'{type(exc).__name__}: {exc}'); publish(root,state); raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True); parser.add_argument('--workers', type=int, default=8)
    args=parser.parse_args(); run(args.output, args.workers)
