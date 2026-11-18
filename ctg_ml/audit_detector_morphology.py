import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ctg.audited_features import engineered,seconds
from ctg.data import write_json,write_csv
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/detector_morphology_20261027'
BASE=ROOT/'runs/consensus_repeated_splits_20261027'
def main():
    OUT.mkdir(exist_ok=False);(OUT/'plots').mkdir()
    d=np.load(ROOT/'artifacts/step2_plurality/dataset.npz');ids=d['record_ids'];y=d['y'];pred=np.array([np.load(BASE/f'repeat_{r:02d}/oof_scores.npz')['base'].argmax(1) for r in range(1,11)])
    fn=((y==2)&(pred!=2)).sum(0);fp=((y!=2)&(pred==2)).sum(0)
    selected=sorted(np.flatnonzero(fn),key=lambda i:(-fn[i],ids[i]))[:4]+sorted(np.flatnonzero(fp),key=lambda i:(-fp[i],ids[i]))[:4]
    rows=[dict(record_id=int(ids[i]),true_class=int(y[i]),path_miss_repeats=int(fn[i]),path_fp_repeats=int(fp[i]),selected_for_visual_audit=bool(i in selected)) for i in range(len(ids))]
    write_csv(OUT/'baseline_errors.csv',rows);write_json(OUT/'audit_selection.json',dict(rule='Top4 baseline pathological misses and top4 false pathological calls across10 old repeats; ties by record ID. Chosen before revised detector or candidate evaluation. Error-focused exploratory inspection, NOT independent event annotation.',selected_ids=ids[selected].tolist()))
    details=[]
    for i in selected:
        _,events,dd=engineered(d['x'][i]);f,m,ref=dd['f'],dd['m'],dd['ref'];uc,um=seconds(d['x'][i],1)
        fig,ax=plt.subplots(2,1,figsize=(16,5),sharex=True,gridspec_kw={'height_ratios':[3,1]});t=np.arange(1800)/60
        ax[0].plot(t,np.where(m,f,np.nan),lw=.6,color='#334155',label='FHR');ax[0].plot(t,ref,lw=1.3,color='#d97706',label='Old centered75th-percentile reference')
        for a,b in dd['episodes']:
            ax[0].axvspan(a/60,b/60,color='red',alpha=.18);trough=a+int(np.argmin(f[a:b]));target=ref[a]-5;hit=None
            for tt in range(trough,min(1800,b+120)):
                if not m[tt]:break
                if f[tt]>=target:hit=tt;break
            transient=bool(hit is not None and hit+10<=1800 and np.all(m[hit:hit+10]) and np.any(f[hit:hit+10]<target))
            details.append(dict(record_id=int(ids[i]),start_s=int(a),end_s=int(b),nadir_s=int(trough),old_recovery_s=hit,one_point_recovery_not_sustained10s=transient,reference_change_during_event=float(ref[b-1]-ref[a])))
            if hit is not None:ax[0].scatter(hit/60,f[hit],marker='x',color='purple',s=35)
        ax[0].set_title(f'CTU {ids[i]} | label {y[i]} | baseline FN {fn[i]}/10, FP {fp[i]}/10 | red: old15bpm/15s cores; purple: first-sample recovery');ax[0].set_ylabel('FHR bpm');ax[0].legend(fontsize=8);ax[0].set_ylim(50,210);ax[0].grid(alpha=.25)
        ax[1].plot(t,np.where(um,uc,np.nan),lw=.7);ax[1].set_ylabel('UC');ax[1].set_xlabel('Minutes within labeled30min window');ax[1].set_xlim(0,30);ax[1].grid(alpha=.25);fig.tight_layout();fig.savefig(OUT/'plots'/f'{ids[i]}_old.png',dpi=130);plt.close(fig)
    write_csv(OUT/'old_event_audit.csv',details);print(json.dumps(dict(selected_ids=ids[selected].tolist(),events=len(details),transient_recoveries=sum(r['one_point_recovery_not_sustained10s'] for r in details)),indent=2))
if __name__=='__main__':main()
