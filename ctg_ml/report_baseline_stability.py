import json
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/baseline_stability_20261029'
LABELS=dict(baseline36='기존36·내부8개',ensemble64='기존36·내부64개',ensemble32='기존36·내부32개',agreement_context='전문가2/3 동의 학습·내부8개',random_matched_context='같은 클래스별 학습 수의 무작위 대조군')
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(rr)==5;au=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert au['passed'];summary={};rows=[]
    for n in LABELS:
        mm=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']};mean['path_fn']=62-mean['path_tp'];summary[n]=dict(mean=mean,both_fn_fp_lower_repeats=sum(m['path_tp']>r['methods']['baseline36']['path_tp'] and m['path_fp']<r['methods']['baseline36']['path_fp'] for r,m in zip(rr,mm)),strict_goal_repeats=sum(m['strict_goal_met'] for m in mm),additional_miss_range=[min(m['additional_misses'] for m in mm),max(m['additional_misses'] for m in mm)])
        for r,m in zip(rr,mm):rows.append(dict(seed=r['seed'],method=n,path_fn=62-m['path_tp'],**{k:m[k] for k in ['accuracy','macro_f1','path_fp','additional_misses','new_path_detected']}))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows)
    z=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz');ids=z['record_ids'];y=z['y'];records=[]
    for n in list(LABELS)[1:]:
        lost=np.zeros(len(y),int);gain=lost.copy();fix=lost.copy();added=lost.copy()
        for rep in range(1,6):
            o=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=o['baseline36'].argmax(1);p=o[n].argmax(1);lost+=(y==2)&(b==2)&(p!=2);gain+=(y==2)&(b!=2)&(p==2);fix+=(y!=2)&(b==2)&(p!=2);added+=(y!=2)&(b!=2)&(p==2)
        for i,rid in enumerate(ids):records.append(dict(method=n,record_id=int(rid),true_class=int(y[i]),additional_miss_repeats=int(lost[i]),new_path_repeats=int(gain[i]),fp_corrected_repeats=int(fix[i]),fp_added_repeats=int(added[i])))
    write_csv(OUT/'record_changes.csv',records)
    body=['<h1>CTU 기존36 모델: 실험 종합 및 안정화·학습 의견 일치도 비교</h1><h2>이전 결과를 종합한 판단</h2><p>단순 모델 교체, 특징 확대, 병적 판정 승격·취소 규칙을 반복했지만 병적 누락과 오탐을 동시에 줄이는 안정적인 결과는 없었습니다. 다음 표는 서로 다른 실험을 동일 조건처럼 순위화하지 않고, 각 실험의 해당 기준 모델 대비 확인한 한계를 요약합니다.</p><table><tr><th>접근</th><th>기존 결과에서 확인한 점</th></tr><tr><td>시간·사건·산모 정보 추가</td><td>오탐 감소가 병적 누락 증가와 함께 나타나거나, 반복 분할에서 이득이 일관되지 않았습니다.</td></tr><tr><td>원본 파형 신경망·CTU 사전학습</td><td>기존36을 안정적으로 넘지 못했습니다. 사전학습 표현 결합의 추가7회도 병적 발견이 줄고 오탐은 거의 같았습니다.</td></tr><tr><td>전문가별 판독 모델</td><td>확률 평균은 병적 발견을 늘리지만 오탐도 늘었습니다. 기존 모델과50:50 결합은 최초5회 작은 동시 개선이 있었으나 추가5회에서는 누락0.4건 감소·오탐0.8건 증가였습니다.</td></tr><tr><td>기존 병적 유지 + 승격 제한</td><td>기존 정답 보호는 가능했으나 새 병적을 찾는 과정에서 오탐이 늘었습니다. 내부 검증의 오탐0 제약이 평가 자료에서 유지되지 않았습니다.</td></tr><tr><td>새 승격만 보조 모델로 재확인</td><td>완만한 규칙도 새 오탐6회를 줄이는 대신 새 병적7/8회를 잃었습니다.</td></tr></table><h2>이번 우선순위</h2><ol><li><strong>기존 모델의 내부 앙상블 확대(주 평가64, 보조32):</strong> 이전 대부분의 실험에서8로 고정했던 입력 변환·순열 앙상블 수를 늘립니다. 원래36개 특징·정답·전체 학습 기록을 그대로 두고 예측의 수치적 변동을 줄인다는 가설입니다. 공식 구현에서 지원하지만 CTU에서 개선된다는 보장은 없습니다.</li><li><strong>의견이 더 일치하는 학습 문맥:</strong> 유효 전문가 중2/3 이상이 같은 정답을 지지하는 기록만 학습에 사용합니다. 전체468건 중271건(정상134·의심99·병적38)이 해당하며 실제 각 분할에서는 해당 외부 학습 기록만 씁니다. 평가 기록은468건 모두 유지합니다.</li><li><strong>무작위 대조군:</strong> 두 번째 방법과 정상·의심·병적별 학습 수가 정확히 같은 무작위 학습 부분집합입니다. 단순 학습량·클래스 비율 변화와 의견 일치도 선택 효과를 구분하기 위한 대조군이며 별도 추천 후보는 아닙니다.</li></ol><p>5개 시드601·701·809·907·1009×5분할. 모든 후보·동의율 기준·모델 설정은 평가 예측 전에 고정했습니다. 결과를 보고 임계값이나 결합 비율을 고르지 않았고 모든 결과를 공개합니다.</p><h2>이번 반복 평균</h2><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>병적 누락/62</th><th>오탐/406</th><th>추가 누락</th><th>새로 발견</th><th>누락·오탐 동시 감소</th></tr>']
    for n,s in summary.items():
        m=s['mean'];body.append(f'<tr><td>{LABELS[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td><td>{s["both_fn_fp_lower_repeats"]}/5</td></tr>')
    body.append('</table><p>추가 누락은 기존 모델이 맞혔던 병적을 새 모델이 놓친 경우입니다. 다른 병적을 새로 맞혀도 상쇄하지 않습니다. 병적 누락은 병적→정상/의심, 오탐은 정상/의심→병적입니다.</p><h2>후보별 판단</h2>')
    b=summary['baseline36']['mean']
    for n in list(LABELS)[1:]:
        s=summary[n];m=s['mean'];body.append(f'<p>{LABELS[n]}: 기존 대비 평균 누락 {m["path_fn"]-b["path_fn"]:+.1f}건, 오탐 {m["path_fp"]-b["path_fp"]:+.1f}건. 기존 병적을 추가로 놓치지 않으며 오탐을 줄인 반복은{s["strict_goal_repeats"]}/5입니다.</p>')
    body.append('<h2>분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>정확도</th><th>누락</th><th>오탐</th><th>추가 누락</th></tr>')
    for r in rows:body.append(f'<tr><td>{r["seed"]}</td><td>{LABELS[r["method"]]}</td><td>{r["accuracy"]:.2%}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td></tr>')
    body.append('</table><h2>검증과 한계</h2><p>100개 GPU TabICL 학습 문맥을 저장하고 모두 재로딩했습니다. 재로딩 최대 확률 차이는'+str(au['max_reload_difference'])+'입니다. 고정 사전학습 가중치에 학습 문맥·전처리를 적합하는 방식이며 신경망 가중치를 새로 경사학습한 것은 아닙니다. 각 평가 기록은 어떤 학습 부분집합에도 포함되지 않았고 어려운 평가 기록도 제외하지 않았습니다. 동일 분할의 기존8개 앙상블 예측과 비교했습니다.</p><p>의견 일치도 선택은 학습을 안정화할 수도 있지만 유용한 경계 사례를 제거할 수도 있습니다. 무작위 대조군과 함께 봐야 하며, 이 실험에서 효과가 있어도 일반적인 데이터 삭제를 권하는 근거가 아닙니다. 같은 CTU를 여러 차례 탐색한 내부 평가로 독립 환자 검증이 아닙니다. 단일 최고 수치를 실제 병원 성능으로 해석하지 않으며 기존 모델은 교체하지 않았습니다.</p><p><a href="https://github.com/soda-inria/tabicl">TabICL 공식 구현</a>:n_estimators와 입력 변환 앙상블 설정 참고. 현재 설치 버전과 기존 체크포인트를 그대로 사용했습니다.</p>')
    (OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>CTU 안정화 및 학습 의견 일치도</title><style>body{font:16px/1.7 sans-serif;max-width:1350px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #cbd5e1;text-align:right}td:first-child{text-align:left}th{background:#e9f1f8}</style>'+''.join(body)+'</html>',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
