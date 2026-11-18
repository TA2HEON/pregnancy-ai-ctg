"""Summarize all predeclared searches without changing any trained model."""
import csv
import json
import math
import os
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv

ROOT=Path(__file__).resolve().parent
RUNS={'특징 기반 모델 탐색':'broad_nested_local_v1','CNN·특징 결합 확장':'fusion_nested_local_v1','CatBoost 확장':'catboost_nested_local_v1'}
METHODS={'ensemble_tuned':'앙상블 / 검증 임계값 [주 평가]','single_tuned':'단일 모델 / 검증 임계값',
         'ensemble_half':'앙상블 / 고정 임계값 0.5','single_logloss_half':'최저 검증 logloss 단일 모델 / 0.5'}


def run():
    out=ROOT/'reports/local_model_search_20261017';out.mkdir(parents=True,exist_ok=True)
    manifest={int(r['record_id']):r for r in csv.DictReader((ROOT/'artifacts/step2_plurality/manifest.csv').open(encoding='utf-8-sig')) if r['status']=='included'}
    summaries=[];timing=[];selection_rows=[];refits=0
    base=json.loads((ROOT/'runs/broad_nested_local_v1/protocol.json').read_text(encoding='utf-8'))
    for label,name in RUNS.items():
        root=ROOT/'runs'/name;results=json.loads((root/'results.json').read_text())
        audit=json.loads((root/'independent_audit.json').read_text());assert audit['passed'];refits+=audit['models_reloaded']
        status=json.loads((root/'status.json').read_text(encoding='utf-8'));assert status['status']=='complete'
        timing.append(dict(experiment=label,seconds=status['finished_at']-status['started_at']))
        protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
        specs=base['candidates']+protocol.get('neural_candidates',protocol.get('extension_candidates',[]))
        for k in range(1,6):
            sel=json.loads((root/f'fold_{k}/selection.json').read_text())
            for i,w in enumerate(sel['ensemble_weights']):
                if w:selection_rows.append(dict(experiment=label,fold=k,candidate=specs[i]['id'],family=specs[i]['family'],
                    feature=specs[i]['feature'],weight=w,threshold=sel['ensemble_threshold']))
        for method,m in results.items():
            summaries.append(dict(experiment=label,run=name,method=method,**m))
    write_csv(out/'ensemble_composition.csv',selection_rows)
    best=max(summaries,key=lambda r:r['accuracy']);target=math.floor(.88*468)+1
    rows=list(csv.DictReader((ROOT/'runs'/best['run']/(best['method']+'_oof_predictions.csv')).open(encoding='utf-8-sig')))
    label_flags=[];diagnostics=[]
    for row in rows:
        rid=int(row['record_id']);r=manifest[rid];normal=int(r['normal_votes']);review=int(r['suspicious_votes'])+int(r['pathological_votes'])
        label=int(row['true_class']);agreement=(normal if label==0 else review)/(normal+review)
        mismatch=(normal<review and label==0) or (normal>review and label==1)
        item=dict(record_id=rid,true_class=label,predicted_class=int(row['predicted_class']),correct=label==int(row['predicted_class']),
            review_score=float(row['review_score']),fhr_missing_fraction=1-float(r['fhr_valid_fraction']),
            original_class=int(r['label']),normal_votes=normal,review_votes=review,label_support_fraction=agreement,
            binary_vote_definition_disagrees=mismatch,binary_vote_tie=normal==review)
        diagnostics.append(item)
        if mismatch or normal==review:label_flags.append(item)
    write_csv(out/'prediction_diagnostics.csv',diagnostics);write_csv(out/'label_definition_review.csv',label_flags)
    comparisons={}
    for filename,source in [('original34','all34'),('previous26','no_event26')]:
        old={int(r['record_id']):r for r in csv.DictReader((ROOT/'runs/feature_groups_v1'/f'{source}_oof_predictions.csv').open(encoding='utf-8-sig'))}
        old_only=sum(int(old[r['record_id']]['predicted_class'])==r['true_class'] and not r['correct'] for r in diagnostics)
        new_only=sum(int(old[r['record_id']]['predicted_class'])!=r['true_class'] and r['correct'] for r in diagnostics)
        comparisons[filename]=dict(old_only_correct=old_only,new_only_correct=new_only,net_change=new_only-old_only)
    by_class={str(c):dict(n=sum(r['original_class']==c for r in diagnostics),correct=sum(r['correct'] for r in diagnostics if r['original_class']==c)) for c in range(3)}
    summary=dict(n=468,normal=190,review=278,target_accuracy_strictly_above=.88,target_correct=target,
        best_observed=best,additional_correct_needed=target-best['correct'],all_results=summaries,
        paired_comparison=comparisons,original_class_diagnostics=by_class,
        label_definition_disagreements=sum(r['binary_vote_definition_disagrees'] for r in label_flags),
        binary_vote_ties=sum(r['binary_vote_tie'] for r in label_flags),timing=timing,
        candidate_configurations=174,inner_training_runs=2475,selected_model_refits=refits,
        local_only=True,all_three_independent_audits_passed=True)
    write_json(out/'summary.json',summary)
    previous=json.loads((ROOT/'runs/feature_groups_v1/results.json').read_text(encoding='utf-8'))
    lines=['# CTG 로컬 확장 학습 결과','',
        f'**이번 탐색에서 관찰된 최고 정확도는 {best["accuracy"]:.2%} ({best["correct"]}/468)입니다. '+
        ('88% 초과 목표를 달성하지 못했습니다.**' if best['accuracy']<=.88 else '88% 초과를 관찰했지만 독립 검증이 필요합니다.**'),'',
        f'88%를 넘으려면 최소 {target}개를 맞혀야 합니다. 최고 관찰 결과에서 {max(0,target-best["correct"])}개를 추가로 맞혀야 합니다.', '',
        '최고값은 여러 사전 정의 비교 중 관찰한 결과입니다. 이 값을 최적 모델의 독립 검증 성능으로 주장하면 안 됩니다. 각 실험의 주 평가 방법은 검증 임계값 앙상블이며 아래에 별도로 표시했습니다. 테스트 점수를 보고 모델 설정·임계값·데이터를 바꾸지는 않았습니다.', '',
        '## 결과','',
        '| 실험 | 방법 | 정확도 | 확인 필요 재현율 | 정상 오탐률 | ROC-AUC |','|---|---|---:|---:|---:|---:|']
    for key in ['all34','no_event26']:
        m=previous[key]['pooled'];lines.append(f'| 이전 XGBoost | {key} | {m["accuracy"]:.2%} | {m["review_recall"]:.2%} | {m["normal_fpr"]:.2%} | {m["roc_auc"]:.3f} |')
    for r in summaries:
        lines.append(f'| {r["experiment"]} | {METHODS[r["method"]]} | {r["accuracy"]:.2%} | {r["review_recall"]:.2%} | {r["normal_fpr"]:.2%} | {r["roc_auc"]:.3f} |')
    cm=best['confusion_matrix']
    lines+=['','## 최고 관찰 결과의 오류','',
        f'- 정상 190개: 정상으로 판정 {cm[0][0]}개, 확인 필요로 오탐 {cm[0][1]}개.',
        f'- 확인 필요 278개: 확인 필요로 판정 {cm[1][1]}개, 정상으로 놓침 {cm[1][0]}개.',
        f'- 기존 26개 특징 XGBoost 대비 새로 맞힌 기록 {comparisons["previous26"]["new_only_correct"]}개, 반대로 틀리게 된 기록 {comparisons["previous26"]["old_only_correct"]}개.',
        '- ROC-AUC는 정확도가 아닙니다. AUC가 0.88에 가깝다는 것으로 정확도 88% 달성을 주장하지 않습니다.', '',
        '## 실제 수행한 학습','',
        '- 기존 특징 18/19/26/34개와 시간대별 특징 159/175개를 비교했습니다.',
        '- XGBoost, ExtraTrees, RandomForest, SVM, 로지스틱 회귀, HistGradientBoosting: 138개 설정 × 내부 3분할 × 외부 5분할 = 2,070회 학습.',
        '- CNN 단독 / 파형+26개 특징 / 파형+34개 특징: 45회 × 40 epoch = 1,800 epoch. 각 8/16/24/40 epoch 체크포인트를 검증 후보로 사용했습니다.',
        '- CatBoost: 깊이 3/5/7, 클래스 가중치 유무, 특징 4종 = 24개 설정 × 15개 내부 분할 = 360회 학습.',
        f'- 총 174개 설정, 내부 학습 2,475회 및 선택 모델 재학습 {refits}회. CNN은 이 PC의 RTX A5000, 나머지는 이 PC의 CPU에서 학습했습니다.',
        '- 외부 사전학습 모델이나 클라우드 학습을 사용하지 않았습니다. 공개 패키지 설치 외에 학습 데이터 전송은 하지 않았습니다.', '',
        '## 평가와 재현','',
        '- 정상 190 / 확인 필요 278, 총 468개를 모두 유지하고 기존 외부 테스트 5분할을 보존했습니다.',
        '- 각 외부 테스트를 제외한 374/375개 개발 기록을 내부 3분할로 다시 나눠 모델·가중치·임계값을 선택했습니다. 선택 후 개발 기록 전체로 재학습했습니다.',
        '- 이전 실험은 각 외부 분할에서 약 280개 학습 / 94개 검증을 사용했습니다. 이번에는 재학습에 사용하는 기록도 늘었으므로 차이를 모델 종류만의 효과로 해석할 수 없습니다.',
        '- 모든 선택을 저장한 뒤 외부 테스트 예측을 계산했습니다. 각 기록은 자신을 학습·선택에 사용하지 않은 모델로 한 번 평가했습니다.',
        '- 통계 특징의 NaN은 필요한 모델에서 해당 학습 분할 중앙값으로 채웠고, SVM/회귀의 표준화도 학습 분할에서만 계산했습니다. CTG 파형의 결측 구간은 보간하지 않았습니다.',
        '- 별도 검증 코드로 내부 선택 재현, 테스트 중복·누수 검사, 저장 모델 전체 재로딩, 예측·지표 재계산 및 파일 해시 불변 검사를 모두 통과했습니다.',
        '- 이미 여러 번 살펴본 같은 코호트의 탐색적 내부 결과입니다. 병원 외부 검증이나 가정용 성능을 의미하지 않습니다.', '',
        '## 다음에 확인할 사항','',
        f'- 라벨 방식 확인: 3개 클래스의 최다 득표를 정한 뒤 이진화하는 현재 방식과, 처음부터 이진 투표를 합치는 방식 사이에 판정 차이 {summary["label_definition_disagreements"]}개, 이진 투표 동률 {summary["binary_vote_ties"]}개가 있습니다. 기존 라벨이 틀렸다는 뜻은 아니며 판정 기준의 차이입니다. 이번에는 바꾸지 않았습니다.',
        '- 모델을 더 복잡하게 만들거나 학습 횟수만 늘린다고 88%가 보장되지는 않습니다. 같은 데이터에서 테스트 점수를 반복 확인하며 설정을 고르면 실제 성능보다 좋아 보일 수 있습니다.',
        '- 다음 회의에서는 정상/확인 필요 판정 기준과 경계 사례를 확인하고, 그 기준으로 별도 병원 평가 자료를 확보하는 것이 우선입니다. 정답 정의나 파형 보간 정책을 바꾸려면 별도 실험으로 명시해야 합니다.',
        '- 현재 분류는 분만 중 CTG의 전문가 패턴 라벨입니다. 조산 예측이나 응급 신고의 검증 결과가 아닙니다.', '',
        '## 파일','',
        '- `summary.json`: 모든 결과와 학습 횟수.',
        '- `ensemble_composition.csv`: 분할별 선택 모델, 특징, 가중치, 임계값.',
        '- `prediction_diagnostics.csv`: 최고 관찰 결과의 전체 468개 예측 및 전문가 투표 정보.',
        '- `label_definition_review.csv`: 라벨 정의를 교수님과 검토할 13개 기록.',
        '- `comparison.png`: 고정 임계값 0.5 비교 그래프. 주 평가 방법과 구분해서 보세요.',
        '- 각 `runs/*_nested_local_v1` 폴더: 모델·내부 예측·외부 예측·실험 설정·독립 검증 결과.', '',
        '## 내 PC에서 다시 실행','',
        '`ctg_ml/Train-Advanced-Search.cmd`를 실행하면 특징 모델 → CNN 결합 → CatBoost 순서로 새 폴더에서 학습하고 각각 검증합니다. 로컬 브라우저 화면에서 진행률을 확인할 수 있습니다. 기존 결과는 덮어쓰지 않습니다.',
        '실행 결과는 `ctg_ml/runs/advanced_실행시각/`에 저장됩니다. 터미널에서 Ctrl+C를 누르면 진행 중인 학습과 해당 대시보드 서버를 종료합니다. 같은 설정을 반복 실행하는 것만으로 성능이 개선되는 것은 아닙니다.', '']
    report='\n'.join(lines);(out/'REPORT.md').write_text(report,encoding='utf-8')
    for name in RUNS.values():
        (ROOT/'runs'/name/'REPORT.md').write_text(report,encoding='utf-8')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Malgun Gothic'
    values=[previous['all34']['pooled']['accuracy'],previous['no_event26']['pooled']['accuracy']]+[
        next(r for r in summaries if r['run']==name and r['method']=='ensemble_half')['accuracy'] for name in RUNS.values()]
    fig,ax=plt.subplots(figsize=(11,5.8),layout='constrained')
    bars=ax.bar(['이전 XGB\n34개 특징','이전 XGB\n26개 특징','특징 모델\n앙상블','CNN 결합\n앙상블','CatBoost 확장\n앙상블'],np.array(values)*100,color=['#9ca3af','#6b7280','#2563eb','#14b8a6','#8b5cf6'])
    ax.axhline(88,color='#dc2626',linestyle='--',label='목표 88% 초과');ax.set_ylim(0,100);ax.set_ylabel('외부 5분할 통합 정확도 (%)')
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in values],padding=4);ax.legend(loc='upper left')
    ax.set_title('CTG 이진 분류 · 468개 전체 기록\n고정 임계값 0.5 비교 — 탐색적 내부 평가',pad=18);ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.svg');plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['best_observed','additional_correct_needed','selected_model_refits']},ensure_ascii=False,indent=2))


if __name__=='__main__':run()
