import json,csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
from ctg.data import write_json,write_csv,sha256
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/all_steps_20261107'
def main():
 read=lambda p:json.loads(p.read_text(encoding='utf-8'))
 a=np.load(OUT/'features.npz');ids,y,steps=a['record_ids'],a['y'],a['steps'];results=read(OUT/'results.json');audit=read(OUT/'audit.json');protocol=read(OUT/'protocol.json');ds=read(OUT/'dataset_summary.json');splits=read(OUT/'split_audit.json');assert len(results)==3 and audit['passed'] and len(splits)==45
 for path,h in protocol['source_hashes'].items():assert sha256(path)==h
 assert len(set(zip(ids.tolist(),steps.tolist())))==len(ids)
 rows=[];predrows=[];extra=[];summary={}
 for name in protocol['arms']:summary[name]={}
 for rep,res in enumerate(results,1):
  c=np.load(OUT/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(c['record_ids'],ids);np.testing.assert_array_equal(c['steps'],steps)
  for name in protocol['arms']:
   p=c[name];pr=p.argmax(1);assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
   cover=np.zeros(len(ids),int)
   for s in [s for s in splits if s['repeat']==rep and s['arm']==name]:
    tr,te=np.array(s['train_rows']),np.array(s['test_rows']);assert not set(ids[tr])&set(ids[te]);cover[te]+=1
    assert set(ids[tr])==set(s['train_records']) and set(ids[te])==set(s['test_records'])
   assert np.all(cover==1)
   for group in ['overall','step1','step2','step3']:
    mask=np.ones(len(y),bool) if group=='overall' else steps==int(group[-1]);yy=y[mask];pp=pr[mask]
    m=dict(n=int(mask.sum()),accuracy=float(accuracy_score(yy,pp)),macro_f1=float(f1_score(yy,pp,labels=[0,1,2],average='macro',zero_division=0)),path_fn=int(sum((yy==2)&(pp!=2))),path_fp=int(sum((yy!=2)&(pp==2))))
    for k,v in m.items():assert np.isclose(v,res['methods'][name][group][k])
    rows.append(dict(repeat=rep,seed=res['seed'],method=name,group=group,**m))
   record_mean=float(np.mean([np.mean(pr[ids==rid]==y[ids==rid]) for rid in np.unique(ids)]));extra.append(dict(repeat=rep,method=name,record_equal_weight_accuracy=record_mean))
   for i,rid in enumerate(ids):predrows.append(dict(repeat=rep,seed=res['seed'],record_id=int(rid),step=int(steps[i]),true_class=int(y[i]),method=name,prediction=int(pr[i]),p_normal=float(p[i,0]),p_suspicious=float(p[i,1]),p_pathological=float(p[i,2])))
 for name in summary:
  for group in ['overall','step1','step2','step3']:
   rr=[r for r in rows if r['method']==name and r['group']==group]
   summary[name][group]={k:float(np.mean([r[k] for r in rr])) for k in ['accuracy','macro_f1','path_fn','path_fp']}
   summary[name][group]['accuracy_range']=[min(r['accuracy'] for r in rr),max(r['accuracy'] for r in rr)]
  summary[name]['record_equal_weight_accuracy']=float(np.mean([e['record_equal_weight_accuracy'] for e in extra if e['method']==name]))
 write_json(OUT/'summary.json',summary);write_csv(OUT/'comparison.csv',rows);write_csv(OUT/'predictions.csv',predrows);write_json(OUT/'independent_audit.json',dict(passed=True,records=len(set(ids)),windows=len(ids),split_checks=45,each_window_tested_once_per_repeat=True,metrics_recomputed=True,source_hashes_unchanged=True))
 labels={'step2_only36':'Step 2만 학습 · 기존36','all_steps36':'전체 Step 학습 · 36개 특징','all_steps38':'전체 Step 학습 · 38개 특징 (주 비교)'}
 parts=['<h1>CTU 전체 Step 학습·평가</h1><p>2026-11-07 · 3개 시드(101·211·307) × 5-fold · 모든 Step을 기록별로 묶어 분리</p><h2>데이터와 평가 단위</h2><p>원본552개 기록을 검토해549개 기록의1,268개 구간을 사용했습니다. 구간마다 해당 Step의 전문가 판독을 연결했고, 한 기록의 모든 구간은 같은 fold에 배정했습니다. 1,268명의 독립 환자가 아닙니다.</p><table><tr><th>구간</th><th>개수</th><th>정상</th><th>의심</th><th>병적</th><th>길이(분)</th></tr>']
 for step in [1,2,3]:
  q=ds[str(step)];parts.append(f'<tr><td>Step {step}</td><td>{q["n"]}</td>'+''.join(f'<td>{v}</td>' for v in q['class_counts'])+f'<td>{q["duration_range"][0]:.2f}–{q["duration_range"][1]:.2f}</td></tr>')
 parts.append('</table><p>최소5명의 유효 판독, 유일한 최다 의견, 기존 FHR/UC 수치 유효 비율50% 기준을 사용했습니다. 동률·유효 판독 부족·신호 부족·Step3 부재/5분 미만은 제외했습니다. 동일 전문가 반복 판독은 첫 행만 사용했습니다. UC 장시간 고정 마스크 실험은 이번에는 적용하지 않아 기존36개 모델의 전처리와 비교 조건을 유지했습니다.</p><h2>고정 비교 방법</h2><p>① 기존 Step2-only36: 원래468건의 Step2만 학습하고 다른 Step에도 전이 평가. ② all_steps36: 모든 적격 Step을36개 특징으로 함께 학습. ③ 주 비교 all_steps38:36개 특징에 실제 구간 길이와 분만2기 여부를 추가. Step3를30분으로 늘리거나 잘라내지 않았고, 초 단위 집계를 위해 끝의1초 미만만 잘랐습니다. Step2의468개 특징은 이전 캐시와 완전히 같으며 기준 예측도 재현했습니다. 전체 Step 학습에는 기존 Step2 집합 밖의81개 기록도 포함되므로 개선이 있다면 추가 Step과 추가 기록의 효과가 함께 들어갑니다.</p><p>각 구간에 학습 가중치1을 부여하므로 유효 Step이 많은 기록이 더 많은 학습 행을 제공합니다. 38개 모델의 분만 단계는 알려져 있다는 전제입니다. 이전 구간의 파형을 연결하거나 이상 시작 시점을 검출하는 모델은 아닙니다. 각 구간이 끝난 시점의 분류 성능입니다.</p><h2>전체 정확도 비교</h2><table><tr><th>모델</th><th>전체 구간 정확도</th><th>분할별 범위</th><th>Macro-F1</th><th>병적 누락/151</th><th>오탐/1117</th><th>기록 균등 가중 정확도</th></tr>')
 for n,label in labels.items():
  q=summary[n]['overall'];parts.append(f'<tr><td>{label}</td><td>{q["accuracy"]:.2%}</td><td>{q["accuracy_range"][0]:.2%}–{q["accuracy_range"][1]:.2%}</td><td>{q["macro_f1"]:.3f}</td><td>{q["path_fn"]:.1f}</td><td>{q["path_fp"]:.1f}</td><td>{summary[n]["record_equal_weight_accuracy"]:.2%}</td></tr>')
 parts.append('</table><h2>Step별 비교</h2><table><tr><th>구간</th><th>모델</th><th>정확도</th><th>Macro-F1</th><th>병적 누락</th><th>병적 오탐</th></tr>')
 for step in [1,2,3]:
  for n,label in labels.items():
   q=summary[n][f'step{step}'];parts.append(f'<tr><td>Step {step}</td><td>{label}</td><td>{q["accuracy"]:.2%}</td><td>{q["macro_f1"]:.3f}</td><td>{q["path_fn"]:.1f}/{ds[str(step)]["class_counts"][2]}</td><td>{q["path_fp"]:.1f}</td></tr>')
 parts.append('</table><h2>검증 및 한계</h2><p>RTX A5000에서45개 모델의 학습 문맥·전처리를 적합하고 저장·재로딩했습니다. TabICL의 사전학습 가중치는 고정이며 경사학습은 아닙니다. 같은 기록의 Step 간 학습/평가 중복은0, 모든 구간은 각 반복에서 정확히1회 평가됐습니다. 같은 공개 자료를 반복 탐색한 내부 평가이고 독립 병원 성능이 아닙니다. 서로 다른 기록ID 간 동일 산모 여부는 독립적으로 확인할 수 없습니다. 경계가 없는 기록의 분만1기 끝은 기존과 같이 기록 끝을 사용하는 재구성 가정입니다. 기존 모델은 교체하지 않았습니다.</p><p><a href="comparison.csv">분할별 수치</a> · <a href="predictions.csv">구간별 예측</a> · <a href="manifest.csv">552개 기록의 구간 포함·제외 사유</a> · <a href="protocol.json">실험 설정</a></p>')
 (OUT/'REPORT.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU 전체 Step 평가</title><style>body{font:17px/1.7 sans-serif;max-width:1250px;margin:40px auto;padding:20px;color:#21344a}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd7e1;padding:9px;text-align:right}th{background:#edf3f8}</style>'+''.join(parts)+'</html>',encoding='utf-8')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
