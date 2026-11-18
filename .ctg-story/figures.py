import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':15,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#CBD3DF'})
root=Path('ctg_ml/reports/ctu_all_traces_20261104/data')
def read(n):
 t=(root/f'{n}.js').read_text(encoding='utf-8');return json.loads(t[t.index('{'):t.rindex('}')+1])
d=read(1109);fs=d['fs'];v=np.array([np.nan if x is None or x==0 else x for x in d['fhr']],float);v=v[-30*60*fs:];t=np.arange(len(v))/fs/60-30
fig,axes=plt.subplots(3,1,figsize=(15,6.3),sharex=True,sharey=True)
for ax,m,c in zip(axes,[5,10,30],['#167C70','#8160AD','#001CA0']):
 mask=t>=-m;ax.plot(t[mask],v[mask],lw=.8,color=c);ax.set_ylim(60,200);ax.set_xlim(-30,0);ax.set_yticks([80,140,200]);ax.set_ylabel(f'{m}분 관찰\nFHR (bpm)',fontsize=16);ax.axvspan(-m,0,color=c,alpha=.035);ax.grid(alpha=.16)
axes[-1].set_xlabel('동일한 판단 시점을 기준으로 이전 시간 (분)',fontsize=16)
fig.tight_layout();fig.savefig('.ctg-story/window-comparison.png',dpi=160,facecolor='white');plt.close(fig)
d=read(1103);fs=d['fs'];a=np.array([np.nan if x is None or x==0 else x for x in d['fhr']],float)[-30*60*fs:];b=np.array([np.nan if x is None else x for x in d['uc']],float)[-len(a):];t=np.arange(len(a))/fs/60
fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
axs[0].plot(t,a,color='#235D86',lw=.8);axs[0].set_ylim(60,200);axs[0].set_ylabel('FHR (bpm)');axs[1].plot(t,b,color='#8160AD',lw=.8);axs[1].set_ylim(0,150);axs[1].set_ylabel('UC');axs[1].set_xlabel('기록 마지막 30분 내 경과 시간 (분)')
for ax in axs:ax.grid(alpha=.15);ax.set_xlim(0,30)
fig.tight_layout();fig.savefig('.ctg-story/bridge-ctg.png',dpi=160,facecolor='white');plt.close(fig)
print('Rendered 2 actual CTU trace figures; no interpolation or smoothing')
