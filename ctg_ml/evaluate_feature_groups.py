"""Predefined XGBoost feature ablations, unchanged data and fixed five folds."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import xgboost as xgb
from ctg.data import load_config,load_dataset,sha256,write_csv,write_json
from ctg.hierarchical import fit_binary
from evaluate_binary import evaluate
from evaluate_neural_local import validate_folds,publish

ROOT=Path(__file__).resolve().parent


def feature_groups(names):
    quality=[n for n in names if n.endswith('_valid_fraction') or n.endswith('_longest_invalid_seconds')]
    events=[n for n in names if n.startswith(('below_median_','above_median_'))]
    basic=[n for n in names if n not in quality+events and not n.startswith('fhr_uc_') and n!='uc_peak_count_proxy']
    fhr=[n for n in names if (n.startswith('fhr_') and not n.startswith('fhr_uc_') and n not in quality) or n in events]
    groups={'all34':names,'no_quality30':[n for n in names if n not in quality],
        'fhr_only19':fhr,'basic_stats18':basic,'no_event26':[n for n in names if n not in events],
        'quality_only4':quality}
    expected=[34,30,19,18,26,4]
    assert [len(v) for v in groups.values()]==expected
    assert all(len(v)==len(set(v)) and set(v)<=set(names) for v in groups.values())
    return groups


def run(config,root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'protocol.json').exists():raise FileExistsError('Use a fresh run directory')
    state={'status':'preparing','started_at':time.time(),'completed_runs':0,'total_runs':30,'current':'데이터 검증',
        'message':'로컬 CPU에서 XGBoost 학습 · 데이터와 라벨 변경 없음','fits':[],'results':{}}
    publish(root,state)
    try:
        d,s=load_dataset(config);ids=d['record_ids'];y=(d['y']!=0).astype(int);features=d['features'];names=s['feature_names']
        baseline=ROOT/'runs/binary_cv5_seed42';old=json.loads((baseline/'protocol.json').read_text(encoding='utf-8'))
        assert old['dataset_sha256']==s['dataset_sha256'] and old['config']['xgboost']==config['xgboost']
        folds=validate_folds(ids,old['folds']);groups=feature_groups(names)
        columns={k:[names.index(n) for n in v] for k,v in groups.items()}
        labels={'all34':'전체 특징','no_quality30':'결측 특징 제외','fhr_only19':'심박수 특징만 (결측 제외)',
            'basic_stats18':'심박수·수축 기본 통계','no_event26':'상승·하강 이벤트 특징 제외','quality_only4':'결측 특징만 — 진단용'}
        candidates=[k for k in groups if k!='quality_only4']
        write_json(root/'protocol.json',{'dataset_sha256':s['dataset_sha256'],'source_sha256':s['source_sha256'],
            'folds':old['folds'],'feature_groups':groups,'column_indices':columns,'group_labels':labels,
            'parameters':config['xgboost'],'seed':config['seed'],'threshold':.5,
            'selection':'Groups defined before training. Per-fold group selected by minimum inner validation logloss; quality-only excluded. All outer tests evaluated after all fits.',
            'selection_candidates':candidates,'code_sha256':sha256(__file__),'fit_sha256':sha256(ROOT/'ctg/hierarchical.py'),
            'baseline_predictions_sha256':sha256(baseline/'oof_predictions.csv'),'xgboost_version':xgb.__version__,
            'limitations':'Previously inspected internal cohort, descriptive ablations. Highest outer score is not independent evidence of an optimal feature set. No interpolation or label changes. Removing quality columns does not remove missingness effects from remaining features.'})
        validation={k:[] for k in groups};state['status']='training'
        for group,cols in columns.items():
            for k,f in enumerate(folds,1):
                state.update(current=f'{labels[group]} / fold {k}',feature_count=len(cols));publish(root,state)
                out=root/group/f'fold_{k}'
                fit_binary(features[:,cols],y,f['train'],f['validation'],ids,config['xgboost'],config['seed']+k,out)
                meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
                loss=meta['validation_logloss'];validation[group].append(loss)
                write_json(out/'feature_contract.json',{'feature_names':groups[group],'column_indices':cols,
                    'model_sha256':sha256(out/'model.json'),'dataset_sha256':s['dataset_sha256'],'threshold':.5})
                state['fits'].append({'group':labels[group],'fold':k,'features':len(cols),'trees':meta['best_iteration']+1,'validation_logloss':loss})
                state['completed_runs']+=1;publish(root,state)
                print(f'{group} fold={k}/5 trees={meta["best_iteration"]+1} val_logloss={loss:.4f}',flush=True)
        selected=[min(candidates,key=lambda g:validation[g][k]) for k in range(5)]
        write_json(root/'validation_selection.json',{'validation_logloss':validation,'selected_group_per_fold':selected})
        state.update(status='evaluating',message='30개 학습 완료 · 테스트 평가 중');publish(root,state)
        fold_ids=np.zeros(len(y),int);predictions={}
        for group,cols in columns.items():
            p=np.full(len(y),np.nan)
            for k,f in enumerate(folds,1):
                booster=xgb.Booster();booster.load_model(root/group/f'fold_{k}/model.json')
                p[f['test']]=booster.predict(xgb.DMatrix(features[f['test']][:,cols]));fold_ids[f['test']]=k
            assert np.isfinite(p).all();predictions[group]=p
        br=list(csv.DictReader((baseline/'oof_predictions.csv').open(encoding='utf-8-sig')))
        byid={int(r['record_id']):r for r in br}
        assert len(br)==len(ids) and set(byid)==set(map(int,ids))
        for j,rid in enumerate(ids):assert int(byid[int(rid)]['binary_true'])==y[j] and int(byid[int(rid)]['fold'])==fold_ids[j]
        np.testing.assert_allclose(predictions['all34'],[float(byid[int(r)]['review_score']) for r in ids],rtol=1e-6,atol=1e-7)
        chosen=np.full(len(y),np.nan)
        for k,f in enumerate(folds):chosen[f['test']]=predictions[selected[k]][f['test']]
        predictions['validation_selected']=chosen;labels['validation_selected']='내부 검증으로 조합 선택'
        for group,p in predictions.items():
            fm=[{'fold':k,**evaluate(y[f['test']],p[f['test']])} for k,f in enumerate(folds,1)]
            state['results'][group]={'label':labels[group],'features':len(columns[group]) if group in columns else '분할별 선택',
                'pooled':evaluate(y,p),'fold_accuracy_sd':float(np.std([m['accuracy'] for m in fm],ddof=1))}
            write_csv(root/f'{group}_fold_metrics.csv',[{k:v for k,v in m.items() if not isinstance(v,list)} for m in fm])
            write_csv(root/f'{group}_oof_predictions.csv',[{'record_id':int(rid),'fold':int(fold_ids[j]),'true_class':int(y[j]),
                'review_score':float(p[j]),'predicted_class':int(p[j]>=.5)} for j,rid in enumerate(ids)])
        write_json(root/'results.json',state['results'])
        write_json(root/'audit.json',{'baseline_all34_reproduced':True,'unique_records':len(ids),'all_test_records_covered_once':True,
            'feature_groups_defined_before_training':True,'selection_uses_validation_only':True})
        lines=['# XGBoost 특징 조합 비교','',
            '기존 468개 기록과 5분할을 그대로 사용했습니다. 조합은 학습 전에 정의했고 XGBoost 파라미터·클래스 가중치 방식·시드·임계값은 동일합니다. 결측 보간이나 라벨 변경은 없습니다. 모든 학습은 이 PC의 CPU에서 수행했습니다.', '',
            '| 조합 | 특징 수 | 정확도 | 확인 필요 재현율 | 정상 오탐률 | AUC |','|---|---:|---:|---:|---:|---:|']
        for group,r in state['results'].items():
            m=r['pooled'];lines.append(f'| {r["label"]} | {r["features"]} | {m["accuracy"]:.1%} | {m["review_recall"]:.1%} | {m["normal_fpr"]:.1%} | {m["roc_auc"]:.3f} |')
        lines+=['','## 조합의 의미','',
            '- 전체 34개: 기존 기준 모델을 새로 학습하고 이전 예측 재현을 검증했습니다.',
            '- 결측 제외 30개: FHR/UC 유효 비율과 최장 결측 시간 4개를 제외합니다. 남은 특징에서도 결측의 영향이 완전히 사라지는 것은 아닙니다.',
            '- 심박수 19개: FHR 분포·변화·범위·추세·상승하강 대리지표만 사용합니다. UC 및 결측 특징은 제외합니다.',
            '- 기본 통계 18개: FHR/UC 분위수·표준편차·연속 차이, FHR 범위 밖 비율·분 단위 변화·추세를 사용합니다.',
            '- 이벤트 제외 26개: 전체에서 기준 중앙값 대비 상승하강의 횟수·길이·면적 대리지표 8개만 제외합니다.',
            '- 결측만 4개: 품질 정보 자체와 라벨의 연관성을 보는 진단용 실험이며 실제 판독 모델로 권장하지 않습니다.',
            '- 내부 검증 선택: 각 fold의 검증 logloss가 가장 낮은 조합을 선택해 해당 fold 테스트에 적용합니다. 결측만 조합은 후보에서 제외했습니다.', '',
            '조합별 최고 테스트 점수는 탐색적 관찰입니다. 여러 조합 중 점수가 높은 것을 고른 뒤 그 점수를 독립 검증 성능으로 주장할 수 없습니다. 내부 검증 선택 결과도 이미 여러 번 확인한 코호트의 결과이며 외부 검증이 필요합니다.',
            '상승하강·수축 특징은 연구용 대리지표이며 검증된 임상 이벤트 판독이 아닙니다. 전처리·추가 환자·데이터 양은 바뀌지 않았습니다.','']
        (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
        state.update(status='complete',message='30개 학습과 특징 조합 평가 완료',finished_at=time.time());publish(root,state)
        html=(ROOT/'feature_dashboard.html').read_text(encoding='utf-8').replace('const FROZEN=null;',
            'const FROZEN='+json.dumps(state,ensure_ascii=False).replace('</','<\\/')+';')
        (root/'snapshot.html').write_text(html,encoding='utf-8')
        print('\n'.join(lines[:16]),flush=True)
    except BaseException as exc:
        state.update(status='failed',message=f'{type(exc).__name__}: {exc}');publish(root,state);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--config',default=str(ROOT/'config.json'));a=p.parse_args();run(load_config(a.config),a.output)
