"""Within-window morphology context; research proxies, no clinical cutoffs asserted."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from .audited_features import engineered,seconds
from .features import runs

def contextual(x):
    _,_,d=engineered(x);f,m,ref,res=d['f'],d['m'],d['ref'],d['residual'];ev=d['episodes'];n=len(f)
    event_mask=np.zeros(n,bool)
    for a,b in ev:event_mask[a:b]=True
    # Do not interpret variation during large falls/recoveries as quiet variability.
    active=m&np.isfinite(ref)&(np.abs(f-ref)>=15)
    quiet=m&np.isfinite(res)&~maximum_filter1d(active.astype(int),size=21).astype(bool)
    spans=[]
    for a in range(0,n,60):
        good=quiet[a:a+60]
        if good.sum()>=48:
            v=res[a:a+60][good];spans.append(float(np.percentile(v,95)-np.percentile(v,5)))
    recovered=0;not_recovered=0;censored=0;times=[];products=[];long_area=0.;total_area=0.
    for a,b in ev:
        deficit=np.maximum(ref[a:b]-f[a:b],0);area=float(deficit.sum());total_area+=area
        if b-a>=120:long_area+=area
        products.append(float(deficit.max()*(b-a)))
        trough=a+int(np.argmin(f[a:b]));target=ref[a]-5;limit=min(n,b+120);hit=False;interrupted=False
        for t in range(trough,limit):
            if not m[t]:interrupted=True;break
            if f[t]>=target:recovered+=1;times.append(t-trough);hit=True;break
        if not hit:
            if interrupted or limit==n:censored+=1
            else:not_recovered+=1
    assessed=recovered+not_recovered
    return dict(quiet_residual_range_median=float(np.median(spans)) if spans else np.nan,
        quiet_low_minute_fraction=float(np.mean(np.array(spans)<5)) if spans else np.nan,
        quiet_coverage=float(quiet.mean()),long120_event_area_fraction=long_area/total_area if total_area else 0.,
        max_depth_duration_product=max(products or [0.]),recovery_observed_fraction=recovered/assessed if assessed else np.nan,
        recovery_median_observed_seconds=float(np.median(times)) if times else np.nan,
        event_max5min_fraction=max(float(event_mask[a:a+300].mean()) for a in range(0,n-299,60)),
        event_recovery_censored_fraction=censored/len(ev) if ev else 0.,event_long60_count=sum(b-a>=60 for a,b in ev))

def self_test():
    x=np.zeros((4,7200),np.float32);x[2:]=1
    f=contextual(x);assert f['quiet_coverage']==1 and f['event_max5min_fraction']==0 and f['quiet_residual_range_median']==0
    x[0,1200:1680]=-.8;f=contextual(x);assert f['quiet_coverage']<1 and f['event_long60_count']>=1 and f['recovery_observed_fraction']==1
    x[2,:]=0;f=contextual(x);assert f['quiet_coverage']==0 and np.isnan(f['quiet_residual_range_median']) and f['event_max5min_fraction']==0
    return dict(passed=True,tests=['constant_signal','sustained_event_excluded_from_quiet','recovery_observed','missing_not_zero_variability'])
