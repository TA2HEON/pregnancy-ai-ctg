"""Report the frozen TabICLv2 experiment, including its primary and secondary results."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from ctg.data import write_json

ROOT=Path(__file__).resolve().parent
LABELS={'validation_selected_half':'TabICLv2 · 검증으로 특징 선택 / 0.5 [주 평가]',
    'validation_selected_tuned':'TabICLv2 · 검증으로 특징·임계값 선택',
    'equal_blend_half':'TabICLv2 · 4개 특징 구성 평균 / 0.5',
    'basic_stats18':'TabICLv2 · 기본 통계 18개','no_event26':'TabICLv2 · 26개 특징',
    'all34':'TabICLv2 · 34개 특징','events175':'TabICLv2 · 시간대·이벤트 175개'}


def run(root):
    root=Path(root).resolve();results=json.loads((root/'results.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text());state=json.loads((root/'status.json').read_text(encoding='utf-8'))
    for name in ['independent_audit.json','context_audit.json']:assert json.loads((root/name).read_text())['passed']
    previous=json.loads((ROOT/'runs/broad_nested_local_v1/results.json').read_text())['ensemble_half']
    baseline=json.loads((ROOT/'runs/feature_groups_v1/results.json').read_text(encoding='utf-8'))['no_event26']['pooled']
    primary=results['validation_selected_half'];cm=primary['confusion_matrix'];selected=[]
    for k in range(1,6):selected.append(json.loads((root/f'fold_{k}/selection.json').read_text())['feature'])
    old={int(r['record_id']):r for r in csv.DictReader((ROOT/'runs/broad_nested_local_v1/ensemble_half_oof_predictions.csv').open(encoding='utf-8-sig'))}
    rows=list(csv.DictReader((root/'validation_selected_half_oof_predictions.csv').open(encoding='utf-8-sig')))
    gained=sum(int(r['true_class'])==int(r['predicted_class']) and int(old[int(r['record_id'])]['predicted_class'])!=int(r['true_class']) for r in rows)
    lost=sum(int(r['true_class'])!=int(r['predicted_class']) and int(old[int(r['record_id'])]['predicted_class'])==int(r['true_class']) for r in rows)
    best=max(results,key=lambda name:results[name]['accuracy'])
    write_json(root/'comparison.json',dict(primary_accuracy=primary['accuracy'],previous_best_accuracy=previous['accuracy'],
        difference_percentage_points=100*(primary['accuracy']-previous['accuracy']),new_only_correct=gained,old_only_correct=lost,
        selected_features=selected,best_observed_method=best,best_observed_accuracy=results[best]['accuracy'],
        target_correct=412,additional_correct_needed=max(0,412-primary['correct'])))
    lines=['# TabICLv2 로컬 재평가 결과','',
        f'**사전에 정한 주 평가 정확도: {primary["accuracy"]:.2%} ({primary["correct"]}/468). 이전 최고 앙상블은 {previous["accuracy"]:.2%}였습니다.**','',
        '2026년 공개된 TabICLv2의 공식 사전학습 가중치를 실제로 불러와 기존 CTG 자료를 평가했습니다. 이전 GPU 실행 검사에서 오류가 발생했으므로 이번 전체 평가는 사용자 PC의 CPU에서 수행했습니다.', '',
        '## 비교 결과','',
        '| 방법 | 정확도 | 확인 필요 재현율 | 정상 오탐률 | ROC-AUC |','|---|---:|---:|---:|---:|',
        f'| 이전 XGBoost / 26개 특징 | {baseline["accuracy"]:.2%} | {baseline["review_recall"]:.2%} | {baseline["normal_fpr"]:.2%} | {baseline["roc_auc"]:.3f} |',
        f'| 이전 특징 모델 앙상블 / 0.5 | {previous["accuracy"]:.2%} | {previous["review_recall"]:.2%} | {previous["normal_fpr"]:.2%} | {previous["roc_auc"]:.3f} |']
    for name in LABELS:
        r=results[name];lines.append(f'| {LABELS[name]} | {r["accuracy"]:.2%} | {r["review_recall"]:.2%} | {r["normal_fpr"]:.2%} | {r["roc_auc"]:.3f} |')
    lines+=['','## 주 평가의 의미','',
        '- 각 외부 테스트를 제외한 개발 기록을 내부 3분할로 나눴습니다. 내부 예측의 logloss가 가장 낮은 특징 구성을 고르고, 판정 임계값은 0.5로 고정했습니다.',
        f'- 분할별 선택 특징: {", ".join(selected)}.',
        f'- 정상 190개 중 정상 판정 {cm[0][0]}개 / 오탐 {cm[0][1]}개. 확인 필요 278개 중 검출 {cm[1][1]}개 / 놓침 {cm[1][0]}개.',
        f'- 이전 최고 앙상블과 비교해 새로 맞힌 기록 {gained}개, 반대로 틀린 기록 {lost}개입니다.',
        f'- 이번 실험에서 관찰된 최고값은 {LABELS[best]}의 {results[best]["accuracy"]:.2%}입니다. 여러 테스트 결과 중 가장 높은 값은 독립적으로 검증된 최적 성능이 아닙니다.',
        '- 정확도와 ROC-AUC는 다른 지표입니다. AUC 0.88을 정확도 88%로 해석하지 않습니다.', '',
        '## 무엇을 학습했나','',
        '- 모델: TabICLv2, 약 2,755만 파라미터, 체크포인트 `tabicl-classifier-v2-20260212.ckpt`, 패키지 `tabicl==2.2.0`.',
        '- 모델 가중치는 이미 합성 데이터로 사전학습되어 있습니다. 이번에는 가중치를 갱신하는 미세조정이나 epoch 학습을 하지 않았습니다.',
        '- `fit`은 해당 학습 분할의 CTG 특징·정답 예시를 저장하고 특징 전처리를 맞춥니다. `predict`에서 이 예시를 참고하는 in-context learning을 수행합니다.',
        '- 내부 예시 구성 60회와 외부 개발 기록 구성 20회, 총 80회 `fit`을 수행했습니다. 각 구성은 기본 앙상블 8개를 사용합니다. 이는 80회 신경망 재학습이나 80 epoch를 의미하지 않습니다.',
        '- 최신 사전학습 모델의 기본 사용법을 시험한 결과이며, CTG로 가중치를 미세조정했을 때의 성능까지 검증한 결과는 아닙니다.', '',
        '## 공정성 및 제한','',
        '- 동일한 468개 기록(정상 190, 확인 필요 278), 동일한 외부 5분할 및 기존 내부 3분할을 사용했습니다. 어려운 기록을 제외하지 않았습니다.',
        '- 모든 선택과 모델 파일을 저장한 뒤 테스트를 평가했습니다. 테스트 정답을 모델 입력이나 특징 선택에 사용하지 않았습니다.',
        '- 기존 CTG 파형의 결측 처리와 라벨을 유지했습니다. 모델의 통계 특징 전처리는 학습 예시에 대해서만 맞췄습니다.',
        '- 주 평가는 통계 특징을 입력하는 모델입니다. 원시 CTG 파형·그래프 이미지를 직접 읽는 시계열 사전학습 모델을 평가한 것은 아닙니다.',
        '- 공식 설명의 사전학습 범위는 300개 이상 학습 행 및 2~100개 특징입니다. 내부 학습 행 249/250개와 175개 특징 후보는 이 범위를 벗어나므로 결과를 직접 확인해야 합니다.',
        '- 이전 최고 앙상블과 동일하게 외부 개발 기록 374/375개를 사용합니다. 초기 XGBoost 실험의 약 280개 학습 기록과는 학습 규모가 다릅니다.',
        '- 이미 반복 확인한 같은 코호트의 탐색적 내부 평가입니다. 외부 병원·가정용 센서 성능을 의미하지 않습니다.', '',
        '## 로컬 실행과 검증','',
        '- 사전학습 파일만 공개 저장소에서 내려받았습니다. CTG 예시 구성·예측·재검증은 모두 이 PC에서 수행했습니다.',
        '- 자동 모델 다운로드를 끄고 로컬 경로를 지정했습니다. 평가 프로세스에서는 Hugging Face 오프라인 설정과 소켓 연결 차단을 적용했습니다. 외부 연결 시도는 0회였습니다.',
        '- 별도 실행으로 저장한 20개 모델을 다시 불러와 예측·지표·내부 선택을 재현했습니다. 저장된 학습 예시의 특징과 정답이 허용된 개발 기록과 정확히 일치하는지도 확인했습니다.',
        '- `protocol.json`: 고정 실험 설정, 데이터·코드·체크포인트 해시 및 모델 출처.',
        '- `results.json`, `*_oof_predictions.csv`: 전체 지표 및 기록별 외부 예측.',
        '- `independent_audit.json`, `context_audit.json`: 재현 및 학습 예시 검사.',
        '- `snapshot.html`: 서버 없이 열 수 있는 저장된 결과 화면.', '',
        '## 출처','',
        '- [공식 구현 및 사용법](https://github.com/soda-inria/tabicl)',
        '- [TabICLv2 논문, 2026](https://arxiv.org/abs/2602.11139)',
        '- [공식 모델 가중치](https://huggingface.co/jingang/TabICL)', '']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Malgun Gothic'
    labels=['이전 XGBoost\n26개 특징','이전 앙상블\n임계값 0.5','TabICLv2\n주 평가','TabICLv2 / 18개\n참고 비교','TabICLv2\n4개 구성 평균']
    values=[baseline['accuracy'],previous['accuracy'],primary['accuracy'],results['basic_stats18']['accuracy'],results['equal_blend_half']['accuracy']]
    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained');bars=ax.bar(labels,np.array(values)*100,color=['#94a3b8','#64748b','#2563eb','#60a5fa','#14b8a6'])
    ax.axhline(88,color='#dc2626',linestyle='--',label='목표 88% 초과');ax.set_ylim(0,100);ax.set_ylabel('전체 468개 기록 정확도 (%)')
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in values],padding=4);ax.legend(loc='upper left');ax.spines[['top','right']].set_visible(False)
    ax.set_title('TabICLv2 · 로컬 CPU / 외부 5분할 평가\n동일 기록·라벨 유지, 탐색적 내부 비교',pad=15)
    fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.svg');plt.close(fig)
    print(json.dumps({'primary':primary,'selected_features':selected,'new_only_correct':gained,'old_only_correct':lost,'best_observed':best},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args();run(args.run)
