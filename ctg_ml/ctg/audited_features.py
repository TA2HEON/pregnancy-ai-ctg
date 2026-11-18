"""Deterministic retrospective window features. Research proxies, not clinical measurements.

No interpolation. All computations stay inside the labeled 30-minute window.
Missingness breaks episodes; observed short threshold reversals may be joined.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from .features import runs,extract_features

def clean_isolated(x):
    """Mask <=2s abrupt islands only when valid neighbors agree; preserve sustained falls."""
    z=x.copy();f=x[0]*50+140;m=x[2]>.5;remove=np.zeros(len(m),bool)
    for a,b in runs(m):
        if b-a<24:continue
        local=median_filter(f[a:b],size=21,mode='nearest');candidate=abs(f[a:b]-local)>25
        for u,v in runs(candidate):
            u+=a;v+=a
            if v-u<=8 and u-a>=4 and b-v>=4:
                left=np.median(f[u-4:u]);right=np.median(f[v:v+4])
                if abs(left-right)<=10 and min(abs(np.median(f[u:v])-left),abs(np.median(f[u:v])-right))>25:remove[u:v]=True
    z[2,remove]=0;z[0,remove]=0
    return z,remove

def seconds(x,ch=0):
    values=x[ch]*(50 if ch==0 else 100)+(140 if ch==0 else 0);mask=x[ch+2]>.5
    v=values.reshape(-1,4);m=mask.reshape(-1,4);n=m.sum(1);valid=n>=2
    return np.divide((v*m).sum(1),n,out=np.full(len(n),np.nan),where=valid),valid

def maxrun(m):return max([b-a for a,b in runs(m)] or [0])

def reference(f,m):
    # Centered local upper quartile, no data outside this evaluation window.
    ref=np.full(len(f),np.nan)
    for t in range(len(f)):
        a=max(0,t-150);b=min(len(f),t+151);mm=m[a:b]
        if mm.sum()>=.6*(b-a):ref[t]=np.percentile(f[a:b][mm],75)
    return ref

def episodes(f,m,ref):
    eligible=m&np.isfinite(ref);below=eligible&(ref-f>=15)
    for a,b in runs(~below):
        if b-a<=2 and a>0 and b<len(f) and below[a-1] and below[b] and eligible[a:b].all():below[a:b]=True
    return [(a,b) for a,b in runs(below) if b-a>=15]

def engineered(x):
    f,m=seconds(x);u,um=seconds(x,1);ref=reference(f,m);ev=episodes(f,m,ref)
    residual=np.full(len(f),np.nan)
    for a,b in runs(m):
        if b-a>=21:residual[a:b]=f[a:b]-median_filter(f[a:b],size=21,mode='nearest')
    ranges=[];medians=[];low=np.zeros(30,bool)
    for j,a in enumerate(range(0,len(f),60)):
        v=residual[a:a+60];ok=np.isfinite(v)
        if ok.sum()>=48:
            spread=float(np.percentile(v[ok],95)-np.percentile(v[ok],5));ranges.append(spread);low[j]=spread<5
        mm=m[a:a+60]
        if mm.sum()>=48:medians.append((j,float(np.median(f[a:a+60][mm]))))
    mm=np.array(medians)
    temporal=dict(residual_minute_range_median=float(np.median(ranges)) if ranges else np.nan,
        residual_minute_low_fraction=float(np.mean(np.array(ranges)<5)) if ranges else np.nan,
        residual_low_longest_minutes=maxrun(low),minute_median_min=float(mm[:,1].min()) if len(mm) else np.nan,
        minute_median_max=float(mm[:,1].max()) if len(mm) else np.nan,
        minute_median_range=float(np.ptp(mm[:,1])) if len(mm) else np.nan,
        low110_longest_seconds=maxrun(m&(f<110)),high160_longest_seconds=maxrun(m&(f>160)),
        usable_second_fraction=float(m.mean()),residual_minute_range_min=float(min(ranges)) if ranges else np.nan)
    peaks=[]
    for a,b in runs(um):
        if b-a>=3:peaks.extend((find_peaks(u[a:b],distance=60,prominence=10)[0]+a).tolist())
    lags=[];recoveries=[];censored=0
    for a,b in ev:
        trough=a+int(np.argmin(f[a:b]));target=ref[a]-5;limit=min(len(f),b+120);recovered=False
        for t in range(trough,limit):
            if not m[t]:break
            if f[t]>=target:recoveries.append(t-trough);recovered=True;break
        if not recovered:censored+=1
        nearby=[p for p in peaks if abs(p-trough)<=120 and np.all(m[min(p,trough):max(p,trough)+1]&um[min(p,trough):max(p,trough)+1])]
        if nearby:lags.append(trough-min(nearby,key=lambda p:abs(p-trough)))
    events=dict(v2_event_count=len(ev),v2_event_seconds=sum(b-a for a,b in ev),v2_event_max_seconds=max([b-a for a,b in ev] or [0]),
        v2_event_area=float(sum(np.maximum(ref[a:b]-f[a:b],0).sum() for a,b in ev)),
        v2_event_max_depth=max([float(np.max(ref[a:b]-f[a:b])) for a,b in ev] or [0]),
        v2_event_long120_count=sum(b-a>=120 for a,b in ev),
        v2_event_uc_positive_lag_fraction=float(np.mean(np.array(lags)>0)) if lags else np.nan,
        v2_event_uc_lag_median=float(np.median(lags)) if lags else np.nan,
        v2_recovery_median_seconds=float(np.median(recoveries)) if recoveries else np.nan,
        v2_unobserved_recovery_count=censored,v2_reference_coverage=float(np.mean(m&np.isfinite(ref))),
        v2_first5_event_seconds=sum(max(0,min(b,300)-a) for a,b in ev if a<300))
    return temporal,events,dict(f=f,m=m,ref=ref,episodes=ev,residual=residual)

def self_test():
    x=np.zeros((4,7200),np.float32);x[2:]=1
    x[0,200:204]=1.2
    z,r=clean_isolated(x);assert r.sum()==4 and np.all(z[2,200:204]==0)
    x[0]=0;x[0,1000:1480]=-.8
    z,r=clean_isolated(x);assert not r.any(),'Sustained fall must remain'
    x[2,0]=0;f,m=seconds(x);assert m[0] and f[0]==140
    x[2,1:3]=0;f,m=seconds(x);assert not m[0] and np.isnan(f[0])
    f=np.full(1800,140.);m=np.ones(1800,bool);f[60:90]=110;ref=reference(f,m);ev=episodes(f,m,ref);assert (60,90) in ev,'Early-window episode retained'
    f[:]=140;f[600:640]=110;m[620:623]=False
    ev=episodes(f,m,reference(f,m));assert all(not(a<620 and b>623) for a,b in ev),'Never bridge missing samples'
    return dict(passed=True,tests=['isolated_spike_mask','sustained_fall_preserved','partial_second_aggregation','insufficient_second_missing','early_window_event','no_gap_bridging'])
