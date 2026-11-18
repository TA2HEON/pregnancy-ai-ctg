"""Auditable retrospective research detector; not expert-validated clinical annotations."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from .audited_features import seconds,runs

def stable_reference(f,m):
    """10min local robust plateau estimate; >=60% coverage and120s plateau support."""
    ref=np.full(len(f),np.nan)
    for t in range(len(f)):
        a=max(0,t-300);b=min(len(f),t+301);v=f[a:b][m[a:b]]
        if len(v)<max(120,.6*(b-a)):continue
        center=np.percentile(v,70)
        for _ in range(3):
            plateau=v[abs(v-center)<=10]
            if len(plateau)<120:break
            center=float(np.median(plateau))
        if len(plateau)>=120:ref[t]=center
    return ref

def detect(x):
    f,m=seconds(x);u,um=seconds(x,1);smooth=np.full(len(f),np.nan)
    for a,b in runs(m):smooth[a:b]=median_filter(f[a:b],size=3,mode='nearest')
    ref=stable_reference(smooth,m);events=[]
    for aa,bb in runs(m):
        t=aa;floor=aa
        while t+15<=bb:
            if not np.isfinite(ref[t]) or ref[t]-smooth[t]<15:t+=1;continue
            level=float(ref[t]);check=smooth[t:t+15]
            # Sustained threshold crossing with at most2 observed reversal seconds.
            if np.sum(level-check>=15)<13:t+=1;continue
            start=t
            while start>max(floor,t-90) and smooth[start-1]<level-5:start-=1
            left_censored=bool(start==aa and smooth[start]<level-5)
            end=None;recovery=None;reason='missing_or_window_end'
            limit=min(bb,t+600)
            for q in range(t+15,limit):
                if q+10<=bb and np.all(smooth[q:q+10]>=level-5):end=q;recovery=q;reason='sustained_recovery';break
            if end is None:end=limit;reason='baseline_shift_or_prolonged' if limit<bb else 'missing_or_window_end'
            if end<=start:t+=1;continue
            nadir=start+int(np.argmin(smooth[start:end]));deficit=np.maximum(level-smooth[start:end],0)
            events.append(dict(start=int(start),end=int(end),core_start=int(t),nadir=int(nadir),reference=level,depth=float(deficit.max()),area=float(deficit.sum()),recovery=None if recovery is None else int(recovery),recovery_seconds=None if recovery is None else int(recovery-nadir),left_censored=left_censored,right_censored=recovery is None,end_reason=reason))
            t=max(t+15,end+10 if recovery is not None else end)
            floor=t
    peaks=[];usable_uc=np.zeros(len(f),bool)
    # Flat/near-flat chunks cannot establish contraction timing even with valid numeric samples.
    for a,b in runs(um):
        if b-a<60:continue
        v=u[a:b]
        if np.percentile(v,95)-np.percentile(v,5)<5:continue
        sv=median_filter(v,size=11,mode='nearest');pp,props=find_peaks(sv,distance=45,prominence=10,width=(10,180))
        usable_uc[a:b]=True;peaks.extend((pp+a).tolist())
    lags=[]
    for e in events:
        near=[p for p in peaks if abs(p-e['nadir'])<=120 and np.all(m[min(p,e['nadir']):max(p,e['nadir'])+1]&usable_uc[min(p,e['nadir']):max(p,e['nadir'])+1])]
        e['uc_peak']=int(min(near,key=lambda p:abs(p-e['nadir']))) if near else None
        if near:lags.append(e['nadir']-e['uc_peak'])
    recovery=[e['recovery_seconds'] for e in events if e['recovery_seconds'] is not None]
    values=dict(event_count=len(events),event_seconds=sum(e['end']-e['start'] for e in events),event_max_seconds=max([e['end']-e['start'] for e in events] or [0]),event_area=sum(e['area'] for e in events),event_max_depth=max([e['depth'] for e in events] or [0]),event_long120_count=sum(e['end']-e['start']>=120 for e in events),event_uc_positive_lag_fraction=float(np.mean(np.array(lags)>0)) if lags else np.nan,event_uc_lag_median=float(np.median(lags)) if lags else np.nan,recovery_median_seconds=float(np.median(recovery)) if recovery else np.nan,unobserved_recovery_count=sum(e['right_censored'] for e in events),reference_coverage=float(np.mean(m&np.isfinite(ref))),first5_event_seconds=sum(max(0,min(e['end'],300)-e['start']) for e in events if e['start']<300))
    return values,dict(f=f,m=m,ref=ref,smooth=smooth,events=events,uc=u,uc_mask=um,uc_usable=usable_uc,uc_peaks=peaks)

def self_test():
    def sample(f):
        x=np.zeros((4,7200));x[2:]=1;x[0]=np.repeat((f-140)/50,4);return x
    f=np.full(1800,140.);v,d=detect(sample(f));assert not d['events'] and not d['uc_peaks']
    f[600:840]=100;v,d=detect(sample(f));assert len(d['events'])==1 and d['events'][0]['end']-d['events'][0]['start']==240 and d['events'][0]['reference']==140
    f[700]=140;v,d=detect(sample(f));assert len(d['events'])==1 and d['events'][0]['recovery']==840
    x=sample(f);x[2,720*4:730*4]=0;v,d=detect(x);assert all(not(e['start']<720 and e['end']>730) for e in d['events']);assert any(e['right_censored'] for e in d['events'])
    f=np.full(1800,140.);f[600:660]=170;v,d=detect(sample(f));assert not d['events']
    f[:]=140;f[1770:]=100;v,d=detect(sample(f));assert d['events'][-1]['right_censored']
    return dict(passed=True,tests=['constant_no_events','prolonged_drop_reference_preserved','one_sample_not_recovery','missing_gap_censors','acceleration_not_deceleration','window_end_censors','flat_uc_no_contraction'])
