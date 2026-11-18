import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ctg.data import write_json,write_csv
from repeat_ssl_representation import summarize
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/uc_routing_20261104';FOLLOW=ROOT/'runs/uc_blend_followup_20261104'
def main():
 read=lambda p:json.loads(p.read_text(encoding='utf-8'))
 s=read(OUT/'summary.json');cases=read(OUT/'additional_miss_cases.json');f=np.load(ROOT/'runs/uc_missing_20261104/features.npz');ids,y,g=f['record_ids'],f['y'],f['flagged'];d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');names=read(ROOT/'runs/uc_missing_20261104/feature_names.json')
 plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
 fig,ax=plt.subplots(4,1,figsize=(16,10),sharex=True,gridspec_kw={'height_ratios':[3,1,3,1]})
 for k,rid in enumerate([1180,1175]):
  i=list(ids).index(rid);x=d['x'][i];t=np.arange(7200)/240
  ax[k*2].plot(t,np.where(x[2]>.5,x[0]*50+140,np.nan),lw=.7);ax[k*2].set_ylim(50,220);ax[k*2].set_ylabel('심박수 (bpm)')
  ax[k*2].set_title(f'CTU {rid} · 결측 처리 전후 36개 입력 특징 동일 · 전문가 다수결: 병적',loc='left',fontsize=14)
  ax[k*2+1].plot(t,np.where(x[3]>.5,x[1]*100,np.nan),lw=.7,color='#76508d');ax[k*2+1].set_ylabel('자궁수축');ax[k*2+1].set_ylim(0,110)
 for a in ax:a.grid(alpha=.2);a.set_xlim(0,30)
 ax[-1].set_xlabel('입력 구간 시작 후 시간 (분)');fig.tight_layout();fig.savefig(OUT/'case_waveforms.png',dpi=150);plt.close(fig)
 labels=dict(baseline36='기존36',uc_mask36='결측 처리36',quality_route='결측 대상에만 수정 모델',protect_unaffected_path='미처리 기록의 기존 병적 보존',equal_blend='기존+결측 처리 50:50 평균')
 parts=['<h1>UC 결측 처리 후 추가 병적 누락 분석</h1><p>2026-11-04 · 기존10개 분할 탐색 및 새로운5개 시드 후속 비교</p><h2>1180·1175는 왜 달라졌나?</h2><p>추가 누락은8개 기록에서 총10회였습니다. 이 중6개 기록·8회는 본인의 입력36개 특징이 전혀 바뀌지 않았습니다. 1180과1175도 이에 해당합니다. 따라서 본인의 수축 정보를 삭제해서 생긴 변화가 아니라, 다른 학습 기록의 특징 변경이 학습 문맥·전처리와 예측 점수에 영향을 준 경우입니다. 문맥 효과와 전처리 효과 중 어느 쪽이 얼마나 기여했는지는 분리하지 않았습니다.1254와2034는 본인의 특징도 바뀌었으므로 두 영향이 함께 있을 수 있습니다.</p><p>1180 전문가 표: 정상1·의심2·병적6. 심박수 중앙값137, 유효 심박수 중110미만18.0%, 심박수 유효 비율100%.1175: 정상0·의심4·병적5, 중앙값143.25, 유효 비율92.4%, 잔차 변동폭 중앙값3.17. 잔차 변동폭은21초 중앙값 제거 후 분별95–5백분위 범위로 임상 STV가 아닙니다. 파형에서 관찰되는 수치이며 전문가의 실제 판독 이유나 모델의 인과적 설명을 확정하지 않습니다.</p><img src="case_waveforms.png" style="width:100%"><h2>추가 누락 시 예측 점수</h2><table><tr><th>기록</th><th>반복</th><th>자기 입력 변경</th><th>기존 병적 점수</th><th>결측 처리 병적 점수</th><th>결측 처리 의심 점수</th></tr>']
 for c in cases:parts.append(f'<tr><td>{c["record_id"]}</td><td>{c["repeat"]}</td><td>{"있음" if c["flagged"] else "없음"}</td><td>{c["baseline_prob"][2]:.4f}</td><td>{c["masked_prob"][2]:.4f}</td><td>{c["masked_prob"][1]:.4f}</td></tr>')
 parts.append('</table><h2>기존10개 분할에서 고정 보완 규칙 비교</h2><p>① 품질 분기: 자신의 UC가 결측 처리 대상일 때만 수정 모델, 그 외 기존 모델. ② 병적 보호: 수정 모델을 사용하되 자기 UC가 처리 대상이 아니고 기존 모델이 병적이면 기존 예측 유지. ③ 두 모델 확률50:50 평균. 기록 ID·전문가 표·정답을 분기 조건으로 쓰지 않았으며 가중치나 임계값을 탐색하지 않았습니다.</p>')
 def table(means):
  text='<table><tr><th>방법</th><th>정확도</th><th>병적 누락</th><th>병적 오탐</th><th>기존 병적 추가 누락</th></tr>'
  for n,v in means.items():text+=f'<tr><td>{labels[n]}</td><td>{v["accuracy"]:.2%}</td><td>{v["path_fn"]:.1f}</td><td>{v["path_fp"]:.1f}</td><td>{v["additional_misses"]:.1f}</td></tr>'
  return text+'</table>'
 parts.append(table(s['means']));parts.append('<p>50:50 평균은 기존10회에서 추가 누락0, 평균 누락32.1·오탐17.7입니다. 결측 처리 모델이 제거했던 오탐20회 중6회만 유지하고14회는 다시 오탐이 됩니다. 따라서 평균 오탐 수만 보고 원래 줄인 오탐을 그대로 보존했다고 할 수 없습니다. 결측 처리로 새로 찾았던 병적13회 중4회도 잃었습니다.</p>')
 r=read(FOLLOW/'results.json');audit=read(FOLLOW/'audit.json');assert len(r)==5 and audit['passed'];means={};newcases=[];rows=[]
 for rep,rr in enumerate(r,1):
  c=np.load(FOLLOW/f'repeat_{rep:02d}/oof.npz');np.testing.assert_array_equal(ids,c['record_ids']);b=c['baseline36'].argmax(1)
  for name in ['baseline36','uc_mask36','equal_blend']:
   p=c[name];m=summarize(y,c['baseline36'],p)
   for k,v in m.items():assert np.allclose(v,rr['methods'][name][k])
   rows.append(dict(seed=rr['seed'],method=name,accuracy=float(np.mean(p.argmax(1)==y)),path_fn=int(sum((y==2)&(p.argmax(1)!=2))),path_fp=int(sum((y!=2)&(p.argmax(1)==2))),additional_misses=int(m['additional_misses'])))
   for i in np.flatnonzero((y==2)&(b==2)&(p.argmax(1)!=2)):newcases.append(dict(seed=rr['seed'],method=name,record_id=int(ids[i]),flagged=bool(g[i])))
 for name in ['baseline36','uc_mask36','equal_blend']:means[name]={k:float(np.mean([row[k] for row in rows if row['method']==name])) for k in ['accuracy','path_fn','path_fp','additional_misses']}
 write_json(FOLLOW/'summary.json',means);write_csv(FOLLOW/'comparison.csv',rows);write_csv(FOLLOW/'additional_misses.csv',newcases)
 parts.append('<h2>別の5分割シードでの追加評価</h2>'.replace('別の5分割シードでの追加評価','새로운5개 시드의 후속 평가'))
 parts.append('<p>1117·1213·1301·1409·1511의5-fold 분할에서 기존·결측 처리 모델 모두 GPU로 새로 적합했습니다.50:50 평균은 고정했습니다. 같은 CTU 환자들의 다른 분할이며 독립 환자 검증은 아닙니다.</p>'+table(means))
 parts.append('<h2>해석과 저장</h2><p>새 분할 결과는 앞10회와 각자의 기준 모델을 사용해 비교해야 합니다. 결측 처리의 오탐 감소를 모두 유지하면서 추가 누락을 안정적으로 없앴다는 근거는 확보되지 않았습니다. 기존 모델은 교체하지 않았습니다. 이번 후속 비교에서50개 GPU 학습 문맥과 전처리를 새로 적합·저장·재로딩했고, 재로딩 확률 차이는0입니다. 고정 사전학습 가중치를 사용하는 TabICL이며 경사학습은 아닙니다.</p><p><a href="case_features.csv">8개 기록의 전후 특징</a> · <a href="additional_miss_cases.json">추가 누락 당시 점수와 전문가 표</a> · <a href="summary.json">기존10회 비교</a> · <a href="../uc_blend_followup_20261104/comparison.csv">새5회 비교</a> · <a href="../uc_blend_followup_20261104/additional_misses.csv">새5회 추가 누락 목록</a></p>')
 (OUT/'REPORT.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>UC 추가 누락 보완 실험</title><style>body{font:17px/1.7 sans-serif;max-width:1200px;margin:40px auto;padding:20px;color:#243047}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:9px;text-align:right}th{background:#edf2f8}</style>'+''.join(parts)+'</html>',encoding='utf-8')
 write_json(FOLLOW/'independent_audit.json',dict(passed=True,OOF_predictions_recomputed=468*5*3,metrics_verified=True))
 print(json.dumps(dict(followup=means,additional_cases=newcases),indent=2))
if __name__=='__main__':main()
