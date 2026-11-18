import json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/ppt_examples_20261103'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':13,'svg.fonttype':'none'})
d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz')
e=np.load(ROOT/'runs/expert_opinions_20261027/inputs.npz')
ids,y,x=d['record_ids'],d['y'],d['x']
np.testing.assert_array_equal(ids,e['record_ids'])
caches=[np.load(ROOT/f'runs/consensus_repeated_splits_20261027/repeat_{r:02d}/oof_scores.npz') for r in range(1,11)]
for c in caches: np.testing.assert_array_equal(ids,c['record_ids'])
pred=np.array([c['base'].argmax(1) for c in caches])
names=['정상','의심','병적']; rows=[]; images=[]
pairs=[(0,0,'normal_correct'),(1,1,'suspicious_correct'),(2,2,'pathological_correct'),(1,2,'suspicious_to_pathological'),(2,1,'pathological_to_suspicious'),(0,1,'normal_to_suspicious')]
for n,(a,b,slug) in enumerate(pairs,1):
    candidates=np.flatnonzero((y==a)&(pred[0]==b))
    assert len(candidates)
    i=sorted(candidates,key=lambda j:(-int((pred[:,j]==b).sum()),-float(x[j,2].mean()),int(ids[j])))[0]
    rid=int(ids[i]); correct=a==b; color='#147D64' if correct else '#C34836'
    votes=np.bincount(e['expert_labels'][i][e['expert_labels'][i]>=0],minlength=3)
    fig,axes=plt.subplots(2,1,figsize=(16,9),sharex=True,gridspec_kw={'height_ratios':[3,1]})
    fig.subplots_adjust(left=.075,right=.975,top=.76,bottom=.15,hspace=.12)
    fig.text(.075,.925,('정답 사례' if correct else '오답 사례')+f'  |  CTU {rid}',fontsize=25,weight='bold',color=color)
    fig.text(.075,.865,f'전문가 다수결: {names[a]}     →     모델 예측: {names[b]}',fontsize=24,weight='bold')
    fig.text(.075,.807,f'전문가 표  정상 {votes[0]} · 의심 {votes[1]} · 병적 {votes[2]}    |    기존 36개 특징 모델',fontsize=14,color='#526171')
    t=np.arange(7200)/240
    f=np.where(x[i,2]>0,x[i,0]*50+140,np.nan)
    uc=np.where(x[i,3]>0,x[i,1]*100,np.nan)
    axes[0].plot(t,f,color='#173D60',lw=.8)
    axes[1].plot(t,uc,color='#765A91',lw=.8)
    axes[0].set(ylabel='태아 심박수 (bpm)',ylim=(50,250),yticks=np.arange(50,251,25))
    axes[1].set(ylabel='자궁수축\n(장비 기록값)',ylim=(0,200),yticks=[0,100,200],xlabel='모델 입력 구간 시작 후 시간 (분)',xlim=(0,30))
    for ax in axes:
        ax.xaxis.set_major_locator(MultipleLocator(5));ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(which='major',color='#d3dce5',lw=.8);ax.grid(which='minor',axis='x',color='#edf1f5',lw=.5)
        ax.spines[['top','right']].set_visible(False)
    fig.text(.075,.064,'CTU-UHB · Step 2 입력 30분 · 공백은 유효하지 않은 신호 · 파형 보간/평활화 없음',fontsize=12,color='#526171')
    fig.text(.075,.029,'학습에서 제외된 기록의 예측 예시 (시드 101, 5-fold OOF). 정답은 전문가 다수결이며 임상 확진을 뜻하지 않음.',fontsize=11,color='#526171')
    stem=f'{n:02d}_{slug}_CTU{rid}'
    fig.savefig(OUT/f'{stem}.png',dpi=200,facecolor='white')
    fig.savefig(OUT/f'{stem}.svg',facecolor='white');plt.close(fig)
    rows.append(dict(file=stem+'.png',record_id=rid,label=names[a],prediction=names[b],votes=votes.tolist(),repeat_prediction_count=int((pred[:,i]==b).sum()),fold=int(caches[0]['fold'][i]),probabilities=caches[0]['base'][i].tolist(),fhr_valid_fraction=float(x[i,2].mean())))
    images.append(OUT/f'{stem}.png')
from PIL import Image,ImageOps
grid=Image.new('RGB',(1600,1350),'#e6ebf0')
for k,p in enumerate(images):
    im=Image.open(p); im.thumbnail((800,450));grid.paste(im,((k%2)*800,(k//2)*450))
grid.save(OUT/'overview.jpg',quality=95)
metadata=dict(model='baseline temporal36, n_estimators8',evaluation='repeat01, split seed101, 5-fold out-of-fold',selection='Within each true/predicted pair in repeat01, maximize same prediction count across10 repeats; tie: higher valid FHR fraction, then lower record ID. Illustrative selected examples, not an unbiased performance sample.',cases=rows)
(OUT/'examples.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'README.txt').write_text('PPT용 CTU 파형 예시\nPNG: 3200 x 1800, 16:9. SVG: 확대 편집용(Malgun Gothic 글꼴).\n정답 3종 및 오답 3종. 기존 36개 특징 모델, 시드 101의 5-fold OOF 예측.\n정답은 전문가 Step 2 다수결이며 임상 확진/출생결과가 아님.\n예시 선정: 해당 정답/예측 조합 중 10회 반복에서 같은 예측이 가장 많이 나온 기록, 동률이면 신호 유효 비율, 기록 ID 순.\n성능을 대표하는 무작위 표본이 아님. 모든 그림은 동일 30분·동일 축. 입력 신호를 단위 복원해 표시하며 결측 보간이나 평활화 없음.\n기록별 표·예측확률·fold 등은 examples.json 참조.\n',encoding='utf-8')
with zipfile.ZipFile(OUT/'CTU_PPT_examples.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in images+[p.with_suffix('.svg') for p in images]+[OUT/'overview.jpg',OUT/'examples.json',OUT/'README.txt']:
        z.write(p,p.name)
print(json.dumps(rows,ensure_ascii=False,indent=2))
