"""Past-window research features; event proxies are NOT clinical CTG annotations."""
import numpy as np
from scipy.signal import find_peaks

from .features import extract_features, runs


def temporal_features(x):
    if x.shape != (4, 7200):
        raise ValueError('Expected a complete 30-minute window at 4 Hz')
    base, names = extract_features(x)
    result = dict(zip(names, base))
    parts = {}
    for label, region in [('last5', x[:, -1200:]), ('last10', x[:, -2400:]), ('first10', x[:, :2400])]:
        values, keys = extract_features(region)
        parts[label] = dict(zip(keys, values))
        result.update({label + '_' + key: value for key, value in parts[label].items()})
    for key in ['fhr_p50', 'fhr_std', 'fhr_median_minute_p90_range',
                'fhr_valid_fraction', 'below_median_event_seconds_proxy']:
        result['last10_minus_first10_' + key] = parts['last10'][key] - parts['first10'][key]
    blocks = []
    for start in range(0, 7200, 1200):
        values, keys = extract_features(x[:, start:start+1200])
        blocks.append(dict(zip(keys, values)))
    for key in ['fhr_p5', 'fhr_p50', 'fhr_std', 'fhr_valid_fraction',
                'below_median_max_event_seconds_proxy', 'below_median_event_area_proxy']:
        values = np.array([block[key] for block in blocks])
        valid = values[np.isfinite(values)]
        for stat, fn in [('min', np.min), ('max', np.max), ('range', np.ptp)]:
            result['blocks5_' + stat + '_' + key] = float(fn(valid)) if len(valid) else np.nan
    return result


def trailing_reference(fhr, valid):
    """Median of preceding 300 seconds, requiring 240 valid seconds. No lookahead."""
    reference = np.full(len(fhr), np.nan)
    for t in range(300, len(fhr)):
        v = valid[t-300:t]
        if v.sum() >= 240:
            reference[t] = np.median(fhr[t-300:t][v])
    return reference


def event_features(x):
    fhr = (x[0]*50+140).reshape(-1, 4).mean(1)
    uc = (x[1]*100).reshape(-1, 4).mean(1)
    fm = x[2].reshape(-1, 4).min(1) > .5
    um = x[3].reshape(-1, 4).min(1) > .5
    reference = trailing_reference(fhr, fm)
    eligible = fm & np.isfinite(reference)
    deficit = reference - fhr
    episodes = [(a, b) for a, b in runs(eligible & (deficit >= 15)) if b-a >= 15]
    result = {'event_reference_coverage': float(eligible.mean()),
              'event_count_proxy': len(episodes),
              'event_seconds_proxy': sum(b-a for a, b in episodes),
              'event_max_seconds_proxy': max([b-a for a, b in episodes] or [0]),
              'event_max_depth_proxy': max([float(deficit[a:b].max()) for a, b in episodes] or [0]),
              'event_area_proxy': sum(float(deficit[a:b].sum()) for a, b in episodes)}
    recovered, recovery_times, descents, censored, observed_no_recovery = [], [], [], 0, 0
    peaks = []
    for a, b in runs(um):
        if b-a >= 3:
            p, _ = find_peaks(uc[a:b], distance=60, prominence=10)
            peaks.extend((p+a).tolist())
    peak_lags = []
    for a, b in episodes:
        trough = a + int(np.argmin(fhr[a:b]))
        descents.append(trough-a)
        # Freeze the pre-event reference; do not let a sustained fall redefine recovery.
        target = reference[a]-5
        horizon = min(len(fhr), b+120)
        found = False
        interrupted = False
        for t in range(trough, horizon):
            if not fm[t]:
                interrupted = True
                break
            if fhr[t] >= target:
                recovered.append(1)
                recovery_times.append(t-trough)
                found = True
                break
        if not found:
            if interrupted or horizon == len(fhr):
                censored += 1
            else:
                observed_no_recovery += 1
        nearby = [p for p in peaks if abs(p-trough) <= 120 and
                  np.all(fm[min(p, trough):max(p, trough)+1] & um[min(p, trough):max(p, trough)+1])]
        if nearby:
            peak = min(nearby, key=lambda p: abs(p-trough))
            peak_lags.append(trough-peak)
    result.update(event_recovered_count_proxy=len(recovered), event_censored_count_proxy=censored,
                  event_not_recovered_within_horizon_proxy=observed_no_recovery,
                  event_max_recovery_seconds_proxy=max(recovery_times) if recovery_times else np.nan,
                  event_mean_recovery_seconds_proxy=float(np.mean(recovery_times)) if recovery_times else np.nan,
                  event_max_descent_seconds_proxy=max(descents) if descents else np.nan,
                  event_uc_peak_matched_count_proxy=len(peak_lags),
                  event_uc_peak_lag_median_proxy=float(np.median(peak_lags)) if peak_lags else np.nan,
                  event_uc_peak_lag_max_proxy=max(peak_lags) if peak_lags else np.nan,
                  signal_jump_over25_count=int(np.sum((np.abs(np.diff(fhr)) > 25) & fm[:-1] & fm[1:])))
    return result


def extract_variant(x, variant):
    if variant == 'baseline':
        return extract_features(x)
    if variant not in ['temporal', 'temporal_events']:
        raise ValueError(variant)
    result = temporal_features(x)
    if variant == 'temporal_events':
        result.update(event_features(x))
    return np.array(list(result.values()), dtype=np.float32), list(result)
