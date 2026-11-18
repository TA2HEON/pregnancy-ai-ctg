import json
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/expert_opinions_20261027'
LABELS=dict(baseline36='기존36 다수결 정답 학습',expert_probability_mean='전문가별9개 예측 확률 평균',expert_predicted_vote='전문가별9개 예측 다수결',baseline50_expert50='기존36·전문가 평균 50:50 결합')
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(rr)==5
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed']
    aa=json.loads((OUT/'annotation_audit.json').read_text(encoding='utf-8'));ee=json.loads((OUT/'expert_scores.json').read_text(encoding='utf-8'));summary={};rows=[]
    for n in LABELS:
        mm=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']};mean['path_fn']=62-mean['path_tp']
        summary[n]=dict(mean=mean,strict_goal_repeats=sum(m['strict_goal_met'] for m in mm),count_goal_repeats=sum(m['count_goal_met'] for m in mm),both_fn_fp_lower=sum(m['path_tp']>r['methods']['baseline36']['path_tp'] and m['path_fp']<r['methods']['baseline36']['path_fp'] for m,r in zip(mm,rr)),additional_miss_range=[min(m['additional_misses'] for m in mm),max(m['additional_misses'] for m in mm)])
        for r,m in zip(rr,mm):rows.append(dict(seed=r['seed'],method=n,path_fn=62-m['path_tp'],**{k:m[k] for k in ['accuracy','macro_f1','path_fp','additional_misses','new_path_detected','strict_goal_met']}))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows)
    z=np.load(OUT/'inputs.npz');ids=z['record_ids'];y=z['y'];changes=[]
    for n in list(LABELS)[1:]:
        lost=np.zeros(len(y),int);gain=lost.copy();fix=lost.copy();add=lost.copy()
        for rep in range(1,6):
            p=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=p['baseline36'].argmax(1);v=p[n].argmax(1);lost+=(y==2)&(b==2)&(v!=2);gain+=(y==2)&(b!=2)&(v==2);fix+=(y!=2)&(b==2)&(v!=2);add+=(y!=2)&(b!=2)&(v==2)
        for i,rid in enumerate(ids):changes.append(dict(method=n,record_id=int(rid),true_class=int(y[i]),additional_miss_repeats=int(lost[i]),new_path_repeats=int(gain[i]),fp_corrected_repeats=int(fix[i]),fp_added_repeats=int(add[i])))
    write_csv(OUT/'record_changes.csv',changes)
    body=['<h1>CTU 전문가별 판독 학습: 기존36개 특징 반복 비교</h1><p>기존468개 기록의36개 특징으로 전문가9명의 개별 판독을 각각 예측하는 GPU TabICL 학습 문맥을 만들었습니다. 전문가 정체성을 보존한9개 판독 과제의 앙상블이며, 공유 신경망의 다중 출력 경사학습은 아닙니다. 기존 모델은 동일 특징으로 최다 득표 정답 하나를 학습합니다.</p><h2>비교 조건</h2><ul><li>같은5개 시드×5분할. 각 분할마다 전문가9명×25분할=225개 모델 문맥을 적합·저장했습니다.</li><li>원래30분 구간(Step2), 반복 판독 첫 행, 동일468개 평가 정답을 유지했습니다. 전문가별 의견으로 원래 정답을 바꾸거나 어려운 평가 기록을 제외하지 않았습니다.</li><li>해당 평가 기록의 모든 전문가 의견을 모든 학습 문맥에서 제외했습니다. 평가 기록의 실제 전문가 의견·판독 가능 여부는 예측 결합에 사용하지 않았습니다.</li><li>판독 불가(-1)는 해당 전문가 학습에서만 제외합니다. 모델은 평가 시9명 모두의 정상·의심·병적 의견을 예측하므로, 실제 판독 불가 선택까지 학습한 모델은 아닙니다.</li><li>주 평가:9명 예측 확률의 동등 평균. 보조:9명 예측 다수결(동률은 확률 평균으로 해소), 기존36과 확률 평균의 고정50:50 결합. 모든 규칙을 평가 전에 고정했으며 전문가 가중치나 임계값을 결과에 맞춰 조정하지 않았습니다.</li></ul><h2>반복 평균 결과</h2><p>누락은 병적 정답→정상/의심, 오탐은 정상/의심 정답→병적입니다. 추가 누락은 기존에 맞혔던 병적을 새로 놓치는 경우이며, 다른 기록을 새로 맞혀도 상쇄하지 않습니다.</p><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>누락/62</th><th>오탐/406</th><th>추가 누락</th><th>새로 발견</th><th>추가 누락0+오탐감소</th></tr>']
    for n,s in summary.items():
        m=s['mean'];body.append(f'<tr><td>{LABELS[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td><td>{s["strict_goal_repeats"]}/5</td></tr>')
    body.append('</table><h2>판단</h2>')
    b=summary['baseline36']['mean']
    for n in list(LABELS)[1:]:
        s=summary[n];m=s['mean'];body.append(f'<p>{LABELS[n]}: 기존 대비 평균 누락 변화 {m["path_fn"]-b["path_fn"]:+.1f}건, 오탐 변화 {m["path_fp"]-b["path_fp"]:+.1f}건. 누락·오탐이 모두 감소한 반복 {s["both_fn_fp_lower"]}/5, 추가 누락 없이 오탐을 줄인 반복 {s["strict_goal_repeats"]}/5입니다.</p>')
    body.append('<p><strong>50:50 결합은 추가 검증할 후보입니다.</strong> 평균 누락32.8→31.6건, 오탐17.6→17.4건으로 둘 다 줄었지만 오탐 감소 폭은 작고, 시드101·503에서는 오탐이 증가했습니다. CTU1390은 두 반복에서 기존의 병적 정답을 추가로 놓쳤습니다. 총 누락 감소와 개별 기존 정답 보호는 다른 기준입니다.</p><p>기존 모델은 교체하지 않았습니다. 동일 CTU를 이미 여러 차례 탐색했으므로 결과는 내부 비교이며,5회 반복은 새로운 독립 환자군5개를 의미하지 않습니다. 전문가별 의견 수가 많아져도 독립 파형은468개로 같습니다. 이 실험은 전문가별 예측 앙상블 한 가지 계열을 평가했으며 가능한 모든 다중 판독자 학습법의 성능을 결론내리지는 않습니다.</p><h2>전문가별 판독 성향과 예측</h2><p>각 전문가는 같은 기록에도 다른 판독 분포를 보였습니다. 자신의 판독과 일치하는 비율은 전문가의 임상 정확도가 아니라 모델의 해당 의견 재현 정도입니다. 전문가별 모델을 다른 전문가의 정답으로 평가한 수치가 아닙니다.</p><table><tr><th>전문가</th><th>정상</th><th>의심</th><th>병적</th><th>판독 불가</th><th>자기 의견 예측 정확도</th><th>병적 예측 수 평균</th></tr>')
    for e in range(1,10):
        c=aa['experts_counts'][str(e)];scores=[r for r in ee if r['expert']==e];acc=np.mean([r['own_label_accuracy'] for r in scores]);pc=np.mean([r['predicted_pathological_count'] for r in scores]);body.append(f'<tr><td>{e}</td><td>{c["normal"]}</td><td>{c["suspicious"]}</td><td>{c["pathological"]}</td><td>{c["uninterpretable"]}</td><td>{acc:.2%}</td><td>{pc:.1f}</td></tr>')
    body.append('</table><h2>분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>정확도</th><th>누락</th><th>오탐</th><th>추가 누락</th></tr>')
    for r in rows:body.append(f'<tr><td>{r["seed"]}</td><td>{LABELS[r["method"]]}</td><td>{r["accuracy"]:.2%}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td></tr>')
    body.append('</table><h2>저장 및 검증</h2><p>225개 GPU 학습 문맥을 모두 저장·재로딩했으며 '+f'최대 확률 차이는 {audit["max_reload_difference"]:.3g}입니다.'+' 입력 특징, 전문가 라벨 행렬, 전문가별 학습 기록, 기록별 예측 확률, 분할별 비교, 전문가별 혼동행렬, 추가 누락·오탐 변화, 원본 해시를 저장했습니다. 고정 사전학습 TabICL 가중치를 사용하며 학습 문맥과 전처리를 적합합니다. 평가 전문가 의견은 결과 평가에만 사용했습니다.</p>')
    (OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>CTU 전문가별 판독 학습</title><style>body{font:16px/1.7 sans-serif;max-width:1250px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #cbd5e1;text-align:right}td:first-child{text-align:left}th{background:#e9f1f8}</style>'+''.join(body)+'</html>',encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
