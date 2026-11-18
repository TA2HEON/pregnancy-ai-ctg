"""Report weakly supervised streaming experiment without claiming onset accuracy."""
import json,html,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ctg.data import read_record,write_json
from test_streaming_5min import ARMS,measures
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/streaming_5min_20261108'
LABELS={'step2_transfer5':'Step 2 기존 모델 · 최근 5분 적용','step2_transfer_history':'Step 2 기존 모델 · 과거 최대 30분 적용','allsteps_transfer5':'전체 Step 기존 모델 · 최근 5분 적용','retrained5':'전체 Step의 5분 구간으로 재학습','retrained5_history':'5분 + 과거 최대 30분 결합 재학습'}
COLORS=['#168575','#D48B12','#C94538'];plt.rcParams['font.family']='Malgun Gothic';plt.rcParams['axes.unicode_minus']=False

def main():
 if (OUT/'STATUS.json').exists():
  raise RuntimeError('Five-minute results are not authorized for publication; see STATUS.json.')
 r=json.loads((OUT/'results.json').read_text(encoding='utf-8'));audit=json.loads((OUT/'audit.json').read_text(encoding='utf-8'));assert audit['passed'] and len(r)==3
 ds=json.loads((OUT/'dataset_summary.json').read_text(encoding='utf-8'));frame=pd.read_csv(OUT/'windows.csv');caches=[np.load(OUT/f'repeat_{i:02d}/oof.npz') for i in range(1,4)];y=caches[0]['y'];valid=caches[0]['eligible'];ids=caches[0]['record_ids'];rows=[];per=[];summary={}
 for a in ARMS:
  ms=[z['methods'][a]['overall'] for z in r];stats={k:float(np.mean([z[k] for z in ms])) for k in ['accuracy','macro_f1','path_fn','path_fp','path_recall','path_fpr','additional_misses','new_path_detected','non_normal_auroc','non_normal_average_precision']};stats['accuracy_range']=[min(z['accuracy'] for z in ms),max(z['accuracy'] for z in ms)];summary[a]=stats
  rows.append({'방법':LABELS[a],'정확도 %':round(stats['accuracy']*100,2),'Macro-F1':round(stats['macro_f1'],3),'병적 누락 구간':round(stats['path_fn'],1),'병적 오탐 구간':round(stats['path_fp'],1),'병적 재현율 %':round(stats['path_recall']*100,2),'추가 누락 구간':round(stats['additional_misses'],1)})
  for step in [1,2,3]:
   ms=[z['methods'][a][f'step{step}'] for z in r];per.append(dict(method=a,step=step,n=ms[0]['n'],accuracy=np.mean([z['accuracy'] for z in ms]),path_fn=np.mean([z['path_fn'] for z in ms]),path_fp=np.mean([z['path_fp'] for z in ms])))
 pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig');pd.DataFrame(per).to_csv(OUT/'per_step.csv',index=False,encoding='utf-8-sig')
 # Record-cluster bootstrap; average repeated appearances before resampling records.
 boot=[];rng=np.random.default_rng(8801);unique=np.unique(ids[valid]);primary='retrained5_history'
 for baseline in ['step2_transfer5','allsteps_transfer5','retrained5']:
  agg=[]
  for rid in unique:
   mask=valid&(ids==rid);yy=y[mask];v=[]
   for c in caches:
    p=c[primary][mask].argmax(1);b=c[baseline][mask].argmax(1);v.append([len(yy),sum(yy==2),sum(yy!=2),sum(p==yy)-sum(b==yy),sum((yy==2)&(p!=2))-sum((yy==2)&(b!=2)),sum((yy!=2)&(p==2))-sum((yy!=2)&(b==2))])
   agg.append(np.mean(v,axis=0))
  agg=np.array(agg);bs=np.array([agg[rng.integers(0,len(agg),len(agg))].sum(0) for _ in range(1000)]);tot=agg.sum(0)
  for name,num,den in [('accuracy_pp',3,0),('path_miss_rate_pp',4,1),('path_false_positive_rate_pp',5,2)]:
   vv=100*bs[:,num]/bs[:,den];boot.append(dict(primary=primary,baseline=baseline,metric=name,difference=100*tot[num]/tot[den],lower=float(np.percentile(vv,2.5)),upper=float(np.percentile(vv,97.5))))
 pd.DataFrame(boot).to_csv(OUT/'record_cluster_bootstrap.csv',index=False,encoding='utf-8-sig')
 # Coherent secondary target: pool observed 5-minute predictions within each parent Step.
 grouped=[]
 for rep,c in enumerate(caches,1):
  for a in ARMS:
   q=pd.DataFrame(c[a],columns=['p0','p1','p2']);q['id']=ids;q['step']=frame.parent_step;q['label']=y;q=q[valid];g=q.groupby(['id','step']).agg({'p0':'mean','p1':'mean','p2':'mean','label':'first'});m=measures(g.label.to_numpy(),g[['p0','p1','p2']].to_numpy());grouped.append(dict(repeat=rep,method=a,**m))
 write_json(OUT/'parent_step_aggregation.json',grouped)
 # Export every out-of-fold prediction, keeping unknown labels and quality states explicit.
 predrows=[]
 for rep,c in enumerate(caches,1):
  q=frame.copy();q['repeat']=rep
  for a in ARMS:
   q[a+'_prediction']=c[a].argmax(1)
   for j in range(3):q[a+f'_prob_{j}']=c[a][:,j]
  predrows.append(q)
 pd.concat(predrows).to_csv(OUT/'all_oof_predictions.csv',index=False,encoding='utf-8-sig')
 (OUT/'figures').mkdir(exist_ok=True)
 fig,ax=plt.subplots(1,2,figsize=(15,5));names=['Step2\n최근5분','Step2\n과거정보','전체Step\n최근5분','5분\n재학습','5분+과거\n재학습']
 for j,(key,title) in enumerate([('path_fn','병적 누락 구간 / 638개 병적 라벨 구간'),('path_fp','병적 오탐 구간 / 5,300개 비병적 라벨 구간')]):
  vals=[summary[a][key] for a in ARMS];ax[j].bar(names,vals,color=['#AAB3C1']*3+['#648CBA','#167C70']);ax[j].set_title(title);ax[j].set_ylim(0,max(vals)*1.2)
  for i,v in enumerate(vals):ax[j].text(i,v+max(vals)*.025,f'{v:.1f}',ha='center')
 fig.suptitle('3회 반복 평균 · Step 라벨을 빌린 탐색 평가 · 실제 위험 발생 시점 정답 아님',fontsize=14);fig.tight_layout();fig.savefig(OUT/'figures/comparison.png',dpi=150);plt.close(fig)
 z=zipfile.ZipFile(Path.home()/'Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip');manifest=pd.read_csv(ROOT/'runs/all_steps_20261107/manifest.csv');cases=[]
 for rid in [1092,1103,1101,1109,1175,1180]:
  raw,_=read_record(z,rid);t=np.arange(len(raw))/240;f=raw[:,0].copy();u=raw[:,1].copy();f[(f<=0)|(f>250)]=np.nan;u[(u<0)|(u>200)]=np.nan
  fig,axes=plt.subplots(5,1,figsize=(16,8),sharex=True,gridspec_kw={'height_ratios':[3,1.5,1,1,1]});axes[0].plot(t[::4],f[::4],lw=.65,color='#245E83');axes[0].set_ylim(50,210);axes[0].set_ylabel('FHR (bpm)');axes[1].plot(t[::4],u[::4],lw=.65,color='#8260A9');axes[1].set_ylabel('UC\n장비값');axes[1].set_ylim(0,120)
  subset=manifest[(manifest.record_id==rid)&(manifest.status=='included')]
  for _,v in subset.iterrows():axes[2].barh(0,(v.end_sample-v.start_sample)/240,left=v.start_sample/240,color=COLORS[int(v.label)],height=.7);axes[2].text((v.end_sample+v.start_sample)/480,0,f'Step {int(v.step)}',ha='center',va='center',color='white')
  axes[2].set_ylabel('전문가\nStep 판독')
  mask=ids==rid;ix=np.flatnonzero(mask)
  for k,a in enumerate(['retrained5','retrained5_history'],3):
   for row in ix:
    color=COLORS[int(caches[0][a][row].argmax())] if frame.iloc[row].fhr_valid_fraction>=.5 and frame.iloc[row].uc_valid_fraction>=.5 else '#D3D7DD';axes[k].barh(0,5,left=frame.iloc[row].end_minutes-5,color=color,height=.7,edgecolor='white',linewidth=.4)
   axes[k].set_ylabel('5분 모델' if k==3 else '5분+과거')
  for aa in axes[2:]:aa.set_yticks([]);aa.set_ylim(-.6,.6)
  for aa in axes:aa.grid(axis='x',alpha=.2)
  axes[-1].set_xlabel('기록 시작 후 시간(분) · 각 5분 블록의 예측은 오른쪽 끝 시점에 생성');axes[-1].set_xlim(0,len(raw)/240)
  fig.suptitle(f'CTU {rid} | 초록 정상 · 주황 의심 · 빨강 병적 · 회색 품질 부족\n첫 번째 반복의 학습 제외 예측. 위 Step 판독은 5분별 정답이 아니며, 아래 색은 연구용 모델 출력.',fontsize=13)
  fig.tight_layout();name=f'figures/CTU{rid}_timeline.png';fig.savefig(OUT/name,dpi=140);plt.close(fig);cases.append((rid,name))
 write_json(OUT/'summary.json',dict(methods=summary,dataset=ds,bootstrap=boot,scope='Weak parent-Step agreement only. Not independent5min clinical accuracy or alert-onset validation.'))
 table=pd.DataFrame(rows).to_html(index=False,border=0);pert=pd.DataFrame(per).replace({'method':LABELS}).to_html(index=False,border=0,float_format=lambda v:f'{v:.3f}')
 report=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><title>CTU 전체 기록 5분 간격 실험</title><style>body{{font-family:Malgun Gothic,sans-serif;max-width:1250px;margin:45px auto;padding:0 25px;color:#243246;line-height:1.7}}h1,h2{{color:#123c7b}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:11px;border:1px solid #d4dce5}}th{{background:#e9eff8}}img{{max-width:100%}}.notice{{padding:20px;background:#fff3d8;border-left:5px solid #dc9b20}}code{{background:#edf1f6}}a{{color:#165ca3}}</style>
 <h1>CTU 전체 기록을 5분마다 평가한 탐색 실험</h1><p>2026-11-08 · GPU RTX A5000 · 3회 반복 5분할 · Step 1·2·3 포함</p>
 <div class="notice"><b>이 결과는 실시간 알림의 임상 정확도가 아닙니다.</b> CTU에는 5분별 정답이 없어 부모 Step의 판독을 5분 구간에 부여했습니다. 실제 위험 시작 시점, 경보 지연, 실제 시간당 오경보는 이 라벨로 검증할 수 없습니다. 동일 기록의 모든 구간은 같은 분할에 배치했습니다.</div>
 <h2>1. 첨부 논문과 이번 실험의 차이</h2><table><tr><th></th><th>논문</th><th>이번 CTU 실험</th></tr><tr><td>정답</td><td>각 5분을 의료진이 직접 정상/비정상 판독</td><td>Step별 정상/의심/병적을 짧은 구간에 빌려 씀</td></tr><tr><td>자료</td><td>14개 병원 22,522건, 외부 병원 평가 포함</td><td>CTU 552개 기록의 반복 내부 평가</td></tr><tr><td>모델</td><td>SE-ResNet50 + 7개 특징</td><td>기존 TabICL와 동일한 계열, 입력 길이·학습 구간 변경</td></tr><tr><td>주요 지표</td><td>내부 AUROC 0.880 (정확도 88%라는 뜻 아님)</td><td>3분류 Step 라벨 일치도, 병적 누락/오탐</td></tr></table><p>논문 p.3의 Outcome labeling/Model development, p.7의 한계와 후속 방향 참조. 논문도 실시간 임상 효과는 아직 검증하지 않았다고 명시합니다. <a href="https://doi.org/10.1038/s41598-025-02849-4">논문 원문</a></p>
 <h2>2. 측정 시작부터 예측하는 구조</h2><p><b>5분 시점:</b> 0~5분으로 첫 예측. <b>10분 시점:</b> 최근 5분 또는 최근 5분+관찰된 10분. <b>35분 시점:</b> 최근 5분+과거 최대 30분. 30분이 될 때까지 예측을 미루지 않습니다. 모든 입력은 해당 시점 이전 값만 사용하며 미래 데이터, 분만 단계 위치, 출생 결과는 입력하지 않습니다.</p><p>5분 간격 일괄 평가는 지속 감시 경보와 같지 않습니다. 업데이트 간격 및 경보 지속/해제 규칙은 별도 검증이 필요합니다. 첫 5분 전에는 이 모델의 분류 결과가 없으며 정상으로 간주하지 않습니다.</p>
 <h2>3. 평가 대상</h2><p>전체 {ds['all_records']}개 기록, {ds['total_windows']:,}개 5분 구간 중 {ds['scored_records']}개 기록의 {ds['scored_windows']:,}개 구간 평가. 정상/의심/병적 라벨 구간 수 = {ds['class_counts']}. 동일 환자의 여러 구간을 신규 환자 수로 세지 않습니다.</p><pre>{html.escape(json.dumps(ds['statuses'],ensure_ascii=False,indent=2))}</pre><p>기존 품질·합의 기준을 통과한 Step 안에 최근 5분이 완전히 포함될 때만 점수화했습니다. 경계를 가로지르는 구간과 합의 정답이 없는 부분은 평가하지 않았습니다. 품질 부족은 정상 판정이 아닙니다. 따라서 전체 기록의 모든 순간에 대한 성능을 입증한 것은 아닙니다.</p>
 <h2>4. 같은 5분 시점에서 비교한 결과</h2>{table}<p>건수는 3회 평균 <b>구간 수</b>입니다. 추가 누락은 Step 2 기존 모델을 최근5분에 적용했을 때 맞혔던 병적 라벨 구간 중 새 방법이 놓친 구간입니다. 과거 Step2 468건의 73.23%와 직접 비교하면 안 됩니다.</p><img src="figures/comparison.png"><h2>5. Step별 결과</h2>{pert}
 <h2>6. 해석 범위와 재현 자료</h2><p>5분 재학습 및 과거 정보 결합의 유용성은 위의 동일 조건 비교로 판단합니다. 이 자료에서 높은 수치가 나와도 논문처럼 5분 단위 전문가 판독을 맞혔다고 말할 수 없습니다. 반대로 짧은 정상 구간을 병적 Step 라벨과 다르게 예측한 것이 반드시 임상 오답도 아닙니다.</p><p>재학습은 사전학습된 TabICL 가중치를 고정한 채 새로운 학습 문맥을 구성하는 방식이며, 신경망 가중치 미세조정을 한 것은 아닙니다. SE-ResNet50 재현 실험으로 명명하지 않습니다. 모델 선택·임계값 최적화는 테스트에서 수행하지 않았습니다.</p><p>신뢰구간은 기록 단위로 묶어 부트스트랩했습니다. 반복은 같은 CTU의 재사용이며 독립 외부 검증이 아닙니다. 실제 임상 알림 성능을 평가하려면 시간별 판독과 이벤트 시작/종료 주석이 필요합니다.</p><p><a href="comparison.csv">비교표 CSV</a> · <a href="record_cluster_bootstrap.csv">기록 단위 불확실성</a> · <a href="parent_step_aggregation.json">Step 단위 평균 확률 평가</a> · <a href="all_oof_predictions.csv">모든 시점 예측 CSV</a> · <a href="protocol.json">실험 기준</a> · <a href="audit.json">검증 기록</a></p>
 <h2>7. 실제 전체 파형과 시간별 예측 예시</h2><p>아래 기록은 결과를 보기 전에 지정한 예시입니다. 색상은 임상 경보가 아닌 모델의 3분류 출력이며, 위 Step 판독과 아래 5분 출력을 구분해 보세요.</p>'''
 for rid,name in cases:report+=f'<h3>CTU {rid}</h3><img src="{name}" loading="lazy">'
 report+='</html>';(OUT/'REPORT.html').write_text(report,encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
