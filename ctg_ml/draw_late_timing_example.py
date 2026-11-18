import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).parent
out=root/'reports/uc_fhr_explanation_20261107'
s=(root/'reports/ctu_all_traces_20261104/data/1109.js').read_text()
d=json.loads(s[s.index('(')+1:s.rindex(')')])
t=np.arange(d['n'])/240
f=np.array(d['fhr'],float);u=np.array(d['uc'],float)
def extreme(v,lo,hi,fn):
 ix=np.flatnonzero((t>=lo)&(t<=hi));return int(ix[fn(v[ix])])
p=extreme(u,56.9,57.5,np.nanargmax)
n=extreme(f,57.5,58.4,np.nanargmin)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':12})
fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
fig.subplots_adjust(left=.09,right=.97,top=.77,bottom=.18,hspace=.15)
ax[0].plot(t,f,color='#245e83',lw=1.4)
ax[1].plot(t,u,color='#8260a9',lw=1.6)
for a in ax:
 a.set_xlim(56.5,59.2);a.grid(alpha=.22);a.spines[['top','right']].set_visible(False)
 a.axvline(t[p],color='#8260a9',ls='--',lw=1.5)
 a.axvline(t[n],color='#c34e3f',ls='--',lw=1.5)
 a.axvspan(t[p],t[n],color='#f0b64e',alpha=.12)
ax[0].set(ylim=(110,175),ylabel='태아 심박수 FHR (bpm)')
ax[1].set(ylim=(0,75),ylabel='자궁수축 UC\n장비 기록값',xlabel='원본 기록 시작 후 시간 (분)')
ax[0].scatter([t[n]],[f[n]],color='#c34e3f',zorder=5)
ax[1].scatter([t[p]],[u[p]],color='#8260a9',zorder=5)
ax[1].annotate(f'① 수축 정점\n{t[p]:.2f}분',xy=(t[p],u[p]),xytext=(56.65,58),arrowprops={'arrowstyle':'->'},fontsize=12)
ax[0].annotate(f'② 심박수 최저점\n{t[n]:.2f}분 · {f[n]:.0f} bpm',xy=(t[n],f[n]),xytext=(58.15,112),arrowprops={'arrowstyle':'->'},fontsize=12)
ax[0].annotate('③ 이후 150~160 부근으로 회복',xy=(58.72,f[np.argmin(abs(t-58.72))]),xytext=(57.75,167),arrowprops={'arrowstyle':'->'},fontsize=12)
fig.text(.09,.94,'CTU 1109 | 수축보다 늦게 나타나는 심박수 감소',fontsize=21,fontweight='bold')
fig.text(.09,.875,f'수축 정점 → 약 {(t[n]-t[p])*60:.0f}초 뒤 심박수 최저점 → 이후 회복',fontsize=16,color='#444b55')
fig.text(.09,.09,'실제 CTU 원본 파형 · 보간·평활화 없음 · UC는 실제 수축 압력을 뜻하지 않음',fontsize=11,color='#5f6670')
fig.text(.09,.045,'후기 감속의 시간 관계를 살펴보는 후보 예시입니다. 이 감속의 유형을 확정한 전문가 구간 주석은 없습니다.',fontsize=11,color='#5f6670')
fig.savefig(out/'ctu1109_delayed_timing.png',dpi=160)
(out/'ctu1109_delayed_timing.json').write_text(json.dumps({'record':1109,'uc_peak_min':t[p],'fhr_nadir_min':t[n],'fhr_nadir_bpm':f[n],'lag_seconds':(t[n]-t[p])*60,'expert_event_type_available':False},indent=2))
print((t[p],t[n],f[n],(t[n]-t[p])*60))
