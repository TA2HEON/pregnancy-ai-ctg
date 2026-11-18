import json,html
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/information_additions_20261027'
def main():
    rr=json.loads((OUT/'results.json').read_text(encoding='utf-8'));assert len(rr)==5
    audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed']
    labels=dict(baseline36='기존 36개 특징',clinical40='36개 + 산모 정보 4개',dynamics43='36개 + 시간 간격별 변화 7개',combined47='36개 + 두 정보 모두')
    metrics=['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']
    summary={};rows=[]
    for n in labels:
        ms=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in ms])) for k in metrics};mean['path_fn']=62-mean['path_tp']
        summary[n]=dict(mean=mean,strict_goal_repeats=sum(m['strict_goal_met'] for m in ms),count_goal_repeats=sum(m['count_goal_met'] for m in ms),additional_misses_range=[min(m['additional_misses'] for m in ms),max(m['additional_misses'] for m in ms)])
        for r,m in zip(rr,ms):rows.append(dict(seed=r['seed'],method=n,**{k:m[k] for k in metrics},path_fn=62-m['path_tp'],strict_goal_met=m['strict_goal_met'],count_goal_met=m['count_goal_met']))
    write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows)
    record_rows=[]
    for n in list(labels)[1:]:
        z=np.load(OUT/'features.npz');ids=z['record_ids'];y=z['y'];lost=np.zeros(len(y),int);fixed=np.zeros(len(y),int);new=np.zeros(len(y),int);addedfp=np.zeros(len(y),int)
        for rep in range(1,6):
            p=np.load(OUT/f'repeat_{rep:02d}/oof.npz');b=p['baseline36'].argmax(1);v=p[n].argmax(1)
            lost+=(y==2)&(b==2)&(v!=2);new+=(y==2)&(b!=2)&(v==2);fixed+=(y!=2)&(b==2)&(v!=2);addedfp+=(y!=2)&(b!=2)&(v==2)
        for i,rid in enumerate(ids):
            record_rows.append(dict(method=n,record_id=int(rid),true_class=int(y[i]),additional_miss_repeats=int(lost[i]),new_path_detected_repeats=int(new[i]),fp_corrected_repeats=int(fixed[i]),fp_added_repeats=int(addedfp[i])))
    write_csv(OUT/'record_changes.csv',record_rows)
    body=['<h1>CTU: 기존 36개 특징의 정보 보완 실험</h1><p>468개 기록(정상 190, 의심 216, 병적 62), 동일한 5개 시드 × 5분할. GPU TabICL 75개 문맥을 적합·저장하고 모두 재로딩했습니다. TabICL 사전학습 가중치를 갱신하는 실험이 아니라 입력 특징을 추가하는 실험입니다.</p>',
    '<h2>판단</h2><p><strong>이번 세 후보도 기존 36개 모델을 대체할 근거가 부족합니다.</strong> 시간 간격별 변화 및 결합 모델은 평균 오탐을 17.6→15.4건 줄였으나 병적 누락은 32.8→33.6건 늘었습니다. 결합 모델의 정확도가 73.29→73.63%로 조금 높아져도 요청한 병적 누락 방지 목표를 충족하지 않습니다. 산모 정보 추가는 평균 병적 누락이 같고 오탐이 약간 늘었습니다.</p><p>남은 우선 방향은 새 분류기보다 파형 사건 측정의 정확성입니다. 감속과 기저선 이동을 구별하는 기저선 추정, 실제 자궁수축에 대한 감속 시점·회복 관계를 수작업 점검 가능한 특징으로 만드는 것이 후보입니다. 기존 단순 사건 특징 및 context46이 안정적 개선에 실패했으므로, 비슷한 특징을 더 붙이기 전에 검출 오류를 표본 파형에서 검증해야 합니다. 이 후속 개선은 이번 실험에서 구현·검증한 결과가 아닙니다.</p>',
    '<h2>평가 기준</h2><p>병적 누락은 병적 정답을 정상 또는 의심으로 예측한 경우입니다. 오탐은 정상·의심 정답을 병적으로 예측한 경우입니다. “추가 누락”은 기존 모델이 맞혔던 병적 기록을 새 모델이 놓친 경우이며, 다른 병적 기록을 새로 맞혀도 상쇄하지 않습니다. 엄격 목표는 추가 누락 0건이면서 오탐 감소입니다. 총 누락 수 유지와 개별 기록 보호를 따로 평가했습니다.</p>',
    '<h2>결과: 468건 전체 예측을 합친 반복별 수치의 평균</h2><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>병적 누락/62</th><th>병적 오탐/406</th><th>추가 누락</th><th>새로 발견</th><th>엄격 목표</th></tr>']
    for n,s in summary.items():
        m=s['mean'];body.append(f'<tr><td>{labels[n]}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td><td>{s["strict_goal_repeats"]}/5</td></tr>')
    body+=['</table><h2>분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>누락</th><th>오탐</th><th>추가 누락</th><th>새로 발견</th><th>목표 충족</th></tr>']
    for r in rows:body.append(f'<tr><td>{r["seed"]}</td><td>{labels[r["method"]]}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td><td>{r["new_path_detected"]}</td><td>{r["strict_goal_met"]}</td></tr>')
    body+=['</table><h2>왜 이 방법들을 선택했는가</h2><p>우선순위 1: 전문가에게 제공됐지만 기존 파형 모델에는 없던 산모 나이·임신 주수·임신 횟수·출산력을 추가했습니다. 실제 판독의 정보 차이를 좁힌다는 가설이며, 특정 임상 효과를 전제하지 않았습니다. 임신 횟수 4건 결측은 모델의 학습 자료 기반 결측 처리를 사용했습니다. pH, Apgar, 출생 체중, 분만 방법, 분만 시간 등은 입력하지 않았습니다.</p>',
    '<p>우선순위 2: 2·5·10·30·60·120초 간격의 FHR 차이 RMS와 로그 시간 간격 대비 변화량의 기울기를 추가했습니다. 여러 시간 척도의 변동 정보를 직접 보완한다는 가설입니다. 연속 유효 구간 내부만 계산하며 보간하지 않습니다. 발표된 Hurst 추정기를 그대로 재현한 것이 아니고, 임상 STV나 진단 규칙도 아닙니다. 해당 논문의 산증 예측과 이번 전문가 3분류는 목표가 다릅니다.</p><p>우선순위 3: 위 두 정보를 결합했습니다. 모든 후보·시간 간격·분할은 외부 평가 예측 전에 고정했으며, 평가 결과에 맞춰 임계값을 조정하지 않았습니다.</p>',
    '<h2>이전 결과를 종합하면</h2><ul><li>사건·시간 특징을 보완한 36개 모델은 초기 26개 모델보다 병적 발견을 늘렸지만 오탐도 증가했습니다.</li><li>세 보조 모델의 동의로 병적을 의심으로 낮추는 방식은 10회 반복 모두 추가 누락이 생겼습니다.</li><li>보수적인 보조 분류기 규칙은 오탐을 줄이면 누락이 늘거나, 누락을 막으면 예측을 바꾸지 못했습니다.</li><li>원본 파형 신경망 및 CTU 사전학습은 소규모 자료에서 기존 36개 모델을 안정적으로 넘지 못했습니다.</li><li>사전학습 표현을 36개에 더한 최근 7회 반복은 병적 발견 29→27.1건, 오탐 18→17.9건으로 실익이 없었습니다.</li><li>앞선 Step 1 판독 구간 추가는 예전 34개 XGBoost 실험에서 정확도가 같고 병적 발견이 32→29건이어서 이번 첫 우선순위로 두지 않았습니다.</li></ul>',
    '<h2>검증과 해석 범위</h2><p>같은 기록의 입력은 학습과 평가에 중복되지 않았습니다. 기준 예측은 동일 기록 분할·동일 분류기 시드의 저장값을 사용했습니다. '+f'75개 모델 재로딩 최대 확률 차이 {audit["max_reload_difference"]:.3g}.'+' 모델 및 분할별 예측, 특징, 코드, 원본 해시를 보관했습니다. 기존 모델은 교체하지 않았습니다.</p><p>이 결과는 여러 번 탐색해 온 동일 CTU 자료의 내부 비교입니다. 분할 반복은 독립 환자군을 5개 확보했다는 뜻이 아니며, 방법을 많이 비교한 만큼 최고 수치를 새 자료의 성능으로 해석할 수 없습니다. 전문가 다수결 정답과의 일치도를 평가하며 출생 결과 예측이나 외부 병원의 안전성을 검증한 것은 아닙니다.</p>',
    '<h2>근거</h2><p><a href="https://people.ciirc.cvut.cz/~spilkjir/files/spilka_dissertation.pdf">Spilka 학위논문 6.1절: 전문가 판독 구간 및 제공 정보</a><br><a href="https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136661">Doret 등 2015: 태아 심박 변동의 여러 시간 척도 분석</a></p>']
    document='<html lang="ko"><meta charset="utf-8"><title>CTU 정보 보완 실험</title><style>body{font:16px/1.7 sans-serif;max-width:1150px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border:1px solid #cbd5e1;text-align:right}td:nth-child(2),th:first-child{text-align:left}th{background:#e9f1f8}h1,h2{color:#17466c}</style>'+''.join(body)+'</html>'
    (OUT/'REPORT.html').write_text(document,encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
