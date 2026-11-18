import json
from pathlib import Path
import numpy as np
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/expert_blend_repeated_20261028';OLD=ROOT/'runs/expert_opinions_20261027'
METHODS=['baseline36','baseline50_expert50']
def summary(rr):
    result={}
    for n in METHODS:
        mm=[r['methods'][n] for r in rr];mean={k:float(np.mean([m[k] for m in mm])) for k in ['accuracy','macro_f1','path_tp','path_fp','additional_misses','new_path_detected','path_to_normal']};mean['path_fn']=62-mean['path_tp']
        result[n]=dict(mean=mean,strict_goal_repeats=sum(m['strict_goal_met'] for m in mm),count_goal_repeats=sum(m['count_goal_met'] for m in mm),both_fn_fp_lower=sum(m['path_tp']>r['methods']['baseline36']['path_tp'] and m['path_fp']<r['methods']['baseline36']['path_fp'] for r,m in zip(rr,mm)),extra_miss_repeats=sum(m['additional_misses']>0 for m in mm),fp_reduction_repeats=sum(m['path_fp']<r['methods']['baseline36']['path_fp'] for r,m in zip(rr,mm)))
    for n in METHODS:
        df=[r['methods']['baseline36']['path_tp']-r['methods'][n]['path_tp'] for r in rr]
        dp=[r['methods'][n]['path_fp']-r['methods']['baseline36']['path_fp'] for r in rr]
        result[n]['delta_fn_range']=[min(df),max(df)];result[n]['delta_fp_range']=[min(dp),max(dp)]
    return result
def main():
    old=json.loads((OLD/'results.json').read_text(encoding='utf-8'));new=json.loads((OUT/'results.json').read_text(encoding='utf-8'));audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert len(new)==5 and audit['passed'];s=dict(previous5=summary(old),new5=summary(new),descriptive_all10=summary(old+new));write_json(OUT/'summary.json',s)
    z=np.load(OUT/'inputs.npz');ids=z['record_ids'];y=z['y'];recordrows=[];cases=[];comparisons=[]
    for block,root,rr in [('previous5',OLD,old),('new5',OUT,new)]:
        lost=np.zeros(len(y),int);gain=lost.copy();fix=lost.copy();add=lost.copy();base_tp=lost.copy()
        for rep,r in enumerate(rr,1):
            o=np.load(root/f'repeat_{rep:02d}/oof.npz');b=o['baseline36'].argmax(1);v=o['baseline50_expert50'].argmax(1);l=(y==2)&(b==2)&(v!=2);g=(y==2)&(b!=2)&(v==2);lost+=l;gain+=g;fix+=(y!=2)&(b==2)&(v!=2);add+=(y!=2)&(b!=2)&(v==2);base_tp+=(y==2)&(b==2)
            for name in METHODS:
                m=r['methods'][name];comparisons.append(dict(block=block,seed=r['seed'],method=name,path_fn=62-m['path_tp'],**{k:m[k] for k in ['accuracy','path_fp','additional_misses','new_path_detected','strict_goal_met']}))
            for i in np.flatnonzero(l|(ids==1390)):
                cases.append(dict(block=block,seed=r['seed'],record_id=int(ids[i]),true_class=int(y[i]),baseline_prediction=int(b[i]),blend_prediction=int(v[i]),additional_miss=bool(l[i]),baseline_p_path=float(o['baseline36'][i,2]),expert_mean_p_path=float(o['expert_probability_mean'][i,2]),blend_p_normal=float(o['baseline50_expert50'][i,0]),blend_p_suspicious=float(o['baseline50_expert50'][i,1]),blend_p_path=float(o['baseline50_expert50'][i,2]),expert_path_votes=int(sum(o['expert_probabilities'][i].argmax(1)==2))))
        for i,rid in enumerate(ids):recordrows.append(dict(block=block,record_id=int(rid),true_class=int(y[i]),baseline_path_true_positive_repeats=int(base_tp[i]),additional_miss_repeats=int(lost[i]),new_path_repeats=int(gain[i]),fp_corrected_repeats=int(fix[i]),fp_added_repeats=int(add[i])))
    write_csv(OUT/'record_stability.csv',recordrows);write_csv(OUT/'additional_misses_and_1390.csv',cases);write_csv(OUT/'repeat_comparison.csv',comparisons)
    harms=[r for r in recordrows if r['block']=='new5' and r['additional_miss_repeats']];write_json(OUT/'harm_summary.json',dict(unique_additionally_missed_records=len(harms),additional_miss_occurrences=sum(r['additional_miss_repeats'] for r in harms),records=harms,record1390=[r for r in cases if r['record_id']==1390]))
    body=['<h1>기존36 + 전문가 확률 평균50:50: 추가 분할 검증</h1><p>결합 비율·원래36개 특징·전문가별 학습 방식·분류기 시드를 바꾸지 않고 전문가 실험에 쓰지 않았던601·701·809·907·1009의5개 시드×5분할을 평가했습니다. 각 분할의9개 전문가 모델을 새로 적합해225개 GPU 학습 문맥을 저장했습니다. 기존 모델은 정확히 같은 분할·분류기 시드의 저장 예측을 사용했습니다.</p><p>새로운 환자 자료가 아니라 같은468개 CTU 기록의 분할을 바꾼 평가입니다. 이 시드들은 다른 방법의 이전 실험에서는 사용됐습니다. 이전5회는 후보 발견 결과, 이번5회는 추가 반복 결과로 구분합니다.</p>']
    body.append('<p><strong>결론: 이전의 누락·오탐 동시 감소는 추가5회에서 재현되지 않았습니다.</strong> 평균 병적 누락은0.4건 줄었지만 오탐은0.8건 늘었습니다. CTU1078은 기존이5회 모두 맞혔으나 결합에서2회 놓쳤고,1175는 기존이 맞혔던1회를 결합이 놓쳤습니다. CTU1390은 이번5회 모두 두 모델이 의심으로 예측해 병적을 놓쳤습니다. 따라서 추가 누락이 없었다고 문제가 해결된 것은 아닙니다. 기존 모델을 유지합니다.</p>')
    for block,title in [('previous5','이전5회: 후보 발견'),('new5','이번 추가5회: 주 평가'),('descriptive_all10','전체10회: 참고 합계')]:
        body.append(f'<h2>{title}</h2><table><tr><th>방법</th><th>정확도</th><th>Macro-F1</th><th>누락/62</th><th>오탐/406</th><th>추가 누락</th><th>새로 발견</th></tr>')
        for n in METHODS:
            m=s[block][n]['mean'];body.append(f'<tr><td>{"기존36" if n=="baseline36" else "50:50 결합"}</td><td>{m["accuracy"]:.2%}</td><td>{m["macro_f1"]:.3f}</td><td>{m["path_fn"]:.1f}</td><td>{m["path_fp"]:.1f}</td><td>{m["additional_misses"]:.1f}</td><td>{m["new_path_detected"]:.1f}</td></tr>')
        body.append('</table>')
    m=s['new5']['baseline50_expert50'];b=s['new5']['baseline36']['mean'];v=m['mean'];body.append(f'<h2>추가5회 판단</h2><p>기존 대비 평균 누락 변화 {v["path_fn"]-b["path_fn"]:+.1f}건, 오탐 변화 {v["path_fp"]-b["path_fp"]:+.1f}건입니다. 누락·오탐이 모두 엄격히 줄어든 반복 {m["both_fn_fp_lower"]}/5, 기존 병적 정답을 하나도 추가로 놓치지 않으면서 오탐이 줄어든 반복 {m["strict_goal_repeats"]}/5입니다. 추가 누락이 생긴 반복은 {m["extra_miss_repeats"]}/5입니다.</p><p>추가 누락은 기존에 맞혔던 병적 기록을 새로 정상/의심으로 예측하는 경우입니다. 다른 병적을 새로 맞혀도 상쇄하지 않습니다. 이번 추가 누락은 총'+str(sum(r['additional_miss_repeats'] for r in harms))+'회 발생했으며 서로 다른'+str(len(harms))+'개 기록에 해당합니다. 기존 모델은 교체하지 않았습니다.</p>')
    body.append('<h2>추가로 놓친 병적 기록: 이번5회</h2><table><tr><th>기록</th><th>기존 병적 정답 횟수</th><th>추가 누락 횟수</th><th>새로 병적 발견 횟수</th></tr>')
    for r in sorted(harms,key=lambda r:(-r['additional_miss_repeats'],r['record_id'])):body.append(f'<tr><td>{r["record_id"]}</td><td>{r["baseline_path_true_positive_repeats"]}/5</td><td>{r["additional_miss_repeats"]}</td><td>{r["new_path_repeats"]}</td></tr>')
    body.append('</table><h2>CTU1390 추적</h2><p>정답은 병적입니다. 클래스 숫자는0=정상,1=의심,2=병적입니다. 아래 확률은 모델 출력이며 보정된 임상 위험도가 아닙니다.</p><table><tr><th>구분</th><th>시드</th><th>기존 예측</th><th>결합 예측</th><th>추가 누락</th><th>기존 병적 확률</th><th>전문가 평균 병적 확률</th><th>결합 의심 확률</th><th>결합 병적 확률</th></tr>')
    for r in cases:
        if r['record_id']==1390:body.append(f'<tr><td>{r["block"]}</td><td>{r["seed"]}</td><td>{r["baseline_prediction"]}</td><td>{r["blend_prediction"]}</td><td>{r["additional_miss"]}</td><td>{r["baseline_p_path"]:.3f}</td><td>{r["expert_mean_p_path"]:.3f}</td><td>{r["blend_p_suspicious"]:.3f}</td><td>{r["blend_p_path"]:.3f}</td></tr>')
    body.append('</table><h2>추가 분할별 결과</h2><table><tr><th>시드</th><th>방법</th><th>누락</th><th>오탐</th><th>추가 누락</th><th>새로 발견</th></tr>')
    for r in comparisons:
        if r['block']=='new5':body.append(f'<tr><td>{r["seed"]}</td><td>{r["method"]}</td><td>{r["path_fn"]}</td><td>{r["path_fp"]}</td><td>{r["additional_misses"]}</td><td>{r["new_path_detected"]}</td></tr>')
    body.append('</table><h2>검증과 한계</h2><p>각 평가 기록의 모든 전문가 의견을 모든 학습 문맥에서 제외했습니다. 판독 불가 의견은 해당 전문가의 학습에서만 제외했고, 평가468건은 모두 유지했습니다. 실제 평가 전문가 의견이나 판독 가능 여부로 결합 가중치를 바꾸지 않았습니다. 전문가들은 서로 독립된 환자군이 아니며, 여러 번 분할해도 독립 검증 자료가 늘지는 않습니다.</p><p>225개 모델을 모두 재로딩했고 최대 확률 차이는'+str(audit['max_reload_difference'])+'입니다. 모델·전문가별 예측·학습 기록·특징·분할·비교표·1390 및 추가 누락 사례를 저장했습니다. TabICL은 고정 사전학습 가중치와 학습 문맥을 이용하며, 이번 실험은 신경망 가중치를 새로 경사학습한 것은 아닙니다.</p>')
    (OUT/'REPORT.html').write_text('<html lang="ko"><meta charset="utf-8"><title>전문가50:50 추가 검증</title><style>body{font:16px/1.7 sans-serif;max-width:1250px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border:1px solid #cbd5e1;text-align:right}td:first-child{text-align:left}th{background:#e9f1f8}</style>'+''.join(body)+'</html>',encoding='utf-8');print(json.dumps(s,indent=2));print(json.dumps(harms,indent=2))
if __name__=='__main__':main()
