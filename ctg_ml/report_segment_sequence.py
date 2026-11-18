import json
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/segment_sequence_20261027'
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(rr)==10
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed']
    labels=dict(baseline36='기존 36개',trajectory57='36개 + 추세·지속 정보 21개',ordered72='36개 + 순서별 구간 정보 36개')
    rows=[];summary={}
    for n in labels:
        mm=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']};mean['path_fn']=62-mean['path_tp']
        summary[n]=dict(mean=mean,strict_goal_repeats=sum(m['strict_goal_met'] for m in mm),count_goal_repeats=sum(m['count_goal_met'] for m in mm),both_fn_fp_strictly_lower=sum(m['path_tp']>r['methods']['baseline36']['path_tp'] and m['path_fp']<r['methods']['baseline36']['path_fp'] for m,r in zip(mm,rr)),additional_miss_range=[min(m['additional_misses'] for m in mm),max(m['additional_misses'] for m in mm)])
        for r,m in zip(rr,mm):rows.append(dict(seed=r['seed'],method=n,path_fn=62-m['path_tp'],**{k:m[k] for k in ['accuracy','macro_f1','path_fp','additional_misses','new_path_detected','strict_goal_met']}))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows)
    changes=[];z=np.load(OUT/'features.npz');ids=z['record_ids'];y=z['y']
    for n in list(labels)[1:]:
        lost=np.zeros(len(y),int);gain=lost.copy();fpfix=lost.copy();fpadd=lost.copy()
        for rep in range(1,11):
            p=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=p['baseline36'].argmax(1);v=p[n].argmax(1)
            lost+=(y==2)&(b==2)&(v!=2);gain+=(y==2)&(b!=2)&(v==2);fpfix+=(y!=2)&(b==2)&(v!=2);fpadd+=(y!=2)&(b!=2)&(v==2)
        for i,rid in enumerate(ids):changes.append(dict(method=n,record_id=int(rid),true_class=int(y[i]),additional_miss_repeats=int(lost[i]),new_path_repeats=int(gain[i]),fp_corrected_repeats=int(fpfix[i]),fp_added_repeats=int(fpadd[i])))
    write_csv(OUT/'record_changes.csv',changes)
    body=['<h1>CTU 구간별 변화 정보 결합: 반복 평가</h1><p>468개 기록(정상190·의심216·병적62), 10개 시드 × 5분할. 같은 기록은 학습과 평가에 중복되지 않습니다. 두 후보의 입력·분류기·판정 방법은 평가 전에 고정했습니다.</p><h2>평균 결과</h2><p>누락: 병적 정답을 정상 또는 의심으로 예측. 오탐: 정상·의심 정답을 병적으로 예측. 추가 누락: 기존에 맞혔던 병적을 새로 놓친 경우이며, 다른 기록을 새로 맞혀도 상쇄하지 않습니다.</p><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>누락/62</th><th>오탐/406</th><th>추가 누락</th><th>새로 발견</th><th>추가 누락0 + 오탐감소</th></tr>']
    for n,s in summary.items():
        m=s['mean'];body.append(f'<tr><td>{labels[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td><td>{s["strict_goal_repeats"]}/10</td></tr>')
    body+=['</table><h2>방법</h2><p>추세·지속 모델: 5분 단위의 심박 중앙값, 21초 중앙값을 제거한 잔차 변동폭, 낮은 잔차 변동 비율, 110미만·160초과 심박 비율, 유효 신호 비율의 기울기·마지막과 처음 차이·최대 인접 변화 18개에 낮은 변동의 최장 지속·끝부분 지속·측정 가능 비율 3개를 더했습니다.</p><p>순서별 구간 모델: 위 6개 측정치를 여섯 개 5분 구간의 시간 순서대로 넣었습니다. 전체 평균이 같아도 발생 시점과 전후 구간이 다른 입력이 됩니다. 별도 순환신경망이 아니라 기존 GPU TabICL에 순서가 정해진 열을 추가한 방식입니다.</p><p>FHR 1초 값은 원본4개 표본 중2개 이상 유효할 때 계산합니다. 분 단위 측정은48초 이상, 5분 단위 요약은3개 이상 유효 분을 요구합니다. 결측을 보간하거나 가로질러 지속 시간을 이어붙이지 않습니다. 낮은 잔차 변동 기준5는 실험용 특징이며 임상 STV가 아닙니다. 구간별 정답을 새로 만들지 않고 원래30분 판독만 학습합니다.</p><h2>분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>정확도</th><th>누락</th><th>오탐</th><th>추가 누락</th><th>새로 발견</th></tr>']
    for r in rows:body.append(f'<tr><td>{r["seed"]}</td><td>{labels[r["method"]]}</td><td>{r["accuracy"]:.2%}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td><td>{r["new_path_detected"]}</td></tr>')
    body+=['</table><h2>판단</h2>']
    for n in list(labels)[1:]:
        s=summary[n];m=s['mean'];b=summary['baseline36']['mean'];body.append(f'<p>{labels[n]}: 평균 누락 변화 {m["path_fn"]-b["path_fn"]:+.1f}건, 오탐 변화 {m["path_fp"]-b["path_fp"]:+.1f}건. 누락·오탐이 모두 엄격하게 줄어든 반복 {s["both_fn_fp_strictly_lower"]}/10, 기존 병적 정답을 하나도 추가로 놓치지 않으며 오탐을 줄인 반복 {s["strict_goal_repeats"]}/10. 추가 누락 범위 {s["additional_miss_range"]}건.</p>')
    body+=['<p>기존 모델은 교체하지 않았습니다. 반복별 결과와 개별 기록의 변화까지 함께 보고 채택해야 합니다. 정확도가 높아져도 병적 누락이 늘면 이 과제의 성공으로 보지 않습니다.</p><h2>재현성 및 제한</h2><p>GPU에서 새100개 TabICL 학습 문맥을 저장하고100개를 모두 재로딩했습니다. 사전학습 가중치의 경사학습이 아닌, 고정 가중치 모델의 학습 자료·전처리 적합입니다. '+f'재로딩 최대 확률 차이 {audit["max_reload_difference"]:.3g}.'+' 동일 분할·분류기 시드의 기존36개 예측과 비교했습니다. 기록별 예측, 입력 특징, 모델, 프로토콜, 원본 해시, 분할 목록, 기록별 오답 변화를 저장했습니다.</p><p>상수 파형·결측 시 지속 시간 단절·알려진 구간 추세·시간 반전 테스트를 통과했습니다. 동일 CTU 기록을 이전 실험에서도 반복 사용했으므로 탐색적 내부 비교입니다. 10회 반복은 독립 환자군10개가 아니며, 평가 구간이 포함된 기록의 모든 구간은 해당 분할 학습에서 제외됩니다. 외부 병원 성능이나 임상적 안전성을 입증하지 않습니다.</p>']
    (OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>CTU 구간 변화 결합</title><style>body{font:16px/1.7 sans-serif;max-width:1150px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #cbd5e1;text-align:right}td:first-child{text-align:left}th{background:#e9f1f8}</style>'+''.join(body)+'</html>',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
