import json,zipfile,re,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ctg.data import read_record
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/ctu_all_traces_20261104'
OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
z=zipfile.ZipFile(Path.home()/'Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip')
ids=sorted(int(Path(n).stem) for n in z.namelist() if n.endswith('.hea') and Path(n).stem.isdigit())
assert len(ids)==552 and len(set(ids))==552
records=[]
for k,rid in enumerate(ids):
 raw,_=read_record(z,rid);f,u=raw.T;t=np.arange(len(f))/240
 # Show recorded UC zeros and constants faithfully. FHR zero is unavailable.
 fm=np.isfinite(f)&(f>0)&(f<=250);um=np.isfinite(u)&(u>=0)&(u<=200)
 values=lambda v,m:[round(float(a),2) if b else None for a,b in zip(v,m)]
 obj=dict(id=rid,fs=4,n=len(f),fhr=values(f,fm),uc=values(u,um))
 (OUT/'data'/f'{rid}.js').write_text('showTrace('+json.dumps(obj,separators=(',',':'))+');',encoding='utf-8')
 fig,ax=plt.subplots(2,1,figsize=(16,6),sharex=True,gridspec_kw={'height_ratios':[3,1]})
 ax[0].plot(t,np.where(fm,f,np.nan),lw=.55,color='#214b70');ax[0].set(ylabel='태아 심박수 (bpm)',ylim=(50,250),title=f'CTU {rid} · 전체 기록 {len(f)/240:.2f}분')
 ax[1].plot(t,np.where(um,u,np.nan),lw=.55,color='#76508d');ax[1].set(ylabel='자궁수축\n(장비 기록값)',ylim=(0,200),xlabel='원본 기록 시작 후 시간 (분)',xlim=(0,len(f)/240))
 for a in ax:a.grid(alpha=.25)
 fig.tight_layout();fig.savefig(OUT/'images'/f'CTU_{rid}.png',dpi=120);plt.close(fig)
 records.append(dict(id=rid,minutes=round(len(f)/240,3),samples=len(f)))
 if (k+1)%50==0:print(f'{k+1}/552 complete',flush=True)
(OUT/'records.js').write_text('const records='+json.dumps(records)+';',encoding='utf-8')
(OUT/'audit.json').write_text(json.dumps(dict(records=len(records),unique_ids=len(ids),source='Original WFDB full record,4Hz; not30min model windows',data_files=len(list((OUT/'data').glob('*.js'))),images=len(list((OUT/'images').glob('*.png'))),minimum_minutes=min(r['minutes'] for r in records),maximum_minutes=max(r['minutes'] for r in records),labels_included=False,interpolation=False),indent=2),encoding='utf-8')
print('COMPLETE',flush=True)
