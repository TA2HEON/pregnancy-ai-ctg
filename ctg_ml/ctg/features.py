"""Transparent statistical baseline features, NOT FIGO/NICHD measurements.

Event proxies use a window median and run lengths; they are not validated
baseline/acceleration/deceleration detectors. Never call RMSSD here fetal ECG
HRV or clinical STV. No outcome, stage position or record ID is used as a feature.
"""
import numpy as np
from scipy.signal import find_peaks


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def extract_features(x):
    fhr, uc = x[0] * 50 + 140, x[1] * 100
    fm, um = x[2] > .5, x[3] > .5
    features = {}
    for name, values, mask in [('fhr', fhr, fm), ('uc', uc, um)]:
        valid = values[mask]
        features[name + '_valid_fraction'] = float(mask.mean())
        features[name + '_longest_invalid_seconds'] = max([b-a for a,b in runs(~mask)] or [0]) / 4
        for q in [5, 25, 50, 75, 95]:
            features[f'{name}_p{q}'] = float(np.percentile(valid, q)) if valid.size else np.nan
        features[name + '_std'] = float(np.std(valid)) if valid.size else np.nan
        adjacent = mask[1:] & mask[:-1]
        delta = np.diff(values)[adjacent]
        features[name + '_successive_difference_rms'] = float(np.sqrt(np.mean(delta**2))) if delta.size else np.nan
    valid = fhr[fm]
    median = float(np.median(valid)) if valid.size else 140
    features['fhr_fraction_below_110'] = float(np.mean(valid < 110)) if valid.size else np.nan
    features['fhr_fraction_above_160'] = float(np.mean(valid > 160)) if valid.size else np.nan
    minute_ranges = []
    minute_medians = []
    for a in range(0, len(fhr), 240):
        mask = fm[a:a+240]
        values = fhr[a:a+240][mask]
        if mask.mean() >= .8:
            minute_ranges.append(float(np.percentile(values, 95) - np.percentile(values, 5)))
            minute_medians.append((a/240, float(np.median(values))))
    features['fhr_median_minute_p90_range'] = float(np.median(minute_ranges)) if minute_ranges else np.nan
    features['fhr_minute_median_slope'] = float(np.polyfit(*np.array(minute_medians).T, 1)[0]) if len(minute_medians) >= 2 else np.nan
    # Aggregate within each second only when all four samples are valid.
    sec_f = fhr.reshape(-1, 4).mean(axis=1)
    sec_u = uc.reshape(-1, 4).mean(axis=1)
    sec_fm = fm.reshape(-1, 4).all(axis=1)
    sec_um = um.reshape(-1, 4).all(axis=1)
    for name, sign in [('below_median', -1), ('above_median', 1)]:
        deviation = sign * (sec_f - median)
        events = [(a,b) for a,b in runs(sec_fm & (deviation >= 15)) if b-a >= 15]
        features[name + '_event_count_proxy'] = len(events)
        features[name + '_event_seconds_proxy'] = sum(b-a for a,b in events)
        features[name + '_max_event_seconds_proxy'] = max([b-a for a,b in events] or [0])
        features[name + '_event_area_proxy'] = float(sum(deviation[a:b].sum() for a,b in events))
    # UC peaks confined to contiguous valid blocks, no bridging across missingness.
    peaks = []
    for a,b in runs(sec_um):
        if b-a >= 3:
            local,_ = find_peaks(sec_u[a:b], distance=60, prominence=10)
            peaks.extend((local+a).tolist())
    features['uc_peak_count_proxy'] = len(peaks)
    correlations = []
    for lag in [0,30,60]:
        f = sec_f[lag:]
        u = sec_u[:len(sec_u)-lag] if lag else sec_u
        mask = sec_fm[lag:] & (sec_um[:len(sec_um)-lag] if lag else sec_um)
        corr = float(np.corrcoef(f[mask],u[mask])[0,1]) if mask.sum() >= 60 and np.std(f[mask]) > 0 and np.std(u[mask]) > 0 else np.nan
        features[f'fhr_uc_correlation_lag_{lag}s'] = corr
    names = list(features)
    return np.array(list(features.values()), dtype=np.float32), names
