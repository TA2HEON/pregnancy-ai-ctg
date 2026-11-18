import sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from ctg.data import read_record
plt.rcParams['font.family']='Malgun Gothic';plt.rcParams['axes.unicode_minus']=False
manifest=pd.read_csv(ROOT/'runs/all_steps_20261107/manifest.csv')
z=zipfile.ZipFile(Path.home()/'Downloads/ctu-chb-intrapartum-cardiotocography-database-1.0.0.zip')
for name,records in [('normal_suspicious',[1092,1103]),('pathological_cases',[1101,1109])]:
 fig,ax=plt.subplots(2,2,figsize=(17,5.4),sharex=True,sharey='row',gridspec_kw={'height_ratios':[3,1]})
 for c,rid in enumerate(records):
  row=manifest[(manifest.record_id==rid)&(manifest.step==2)].iloc[0];raw,_=read_record(z,rid);data=raw[int(row.start_sample):int(row.end_sample)].copy();f,u=data.T;f[(f<=0)|(f>250)]=np.nan;u[(u<0)|(u>200)]=np.nan;t=np.arange(len(data))/240
  ax[0,c].plot(t,f,color='#245E83',lw=.55);ax[1,c].plot(t,u,color='#8260A9',lw=.65);ax[0,c].set_ylim(50,200);ax[1,c].set_ylim(0,200);ax[0,c].set_title(f'CTU {rid}',fontsize=15);ax[1,c].set_xlabel('Step 2 시작 후 시간(분)',fontsize=12)
  for a in ax[:,c]:a.grid(alpha=.25);a.set_xlim(0,30);a.spines[['top','right']].set_visible(False)
 ax[0,0].set_ylabel('태아 심박수 (bpm)',fontsize=12);ax[1,0].set_ylabel('UC (장비값)',fontsize=12);fig.tight_layout();fig.savefig(Path(__file__).parent/f'{name}.png',dpi=160);plt.close(fig)
