from itertools import combinations

import numpy as np


def max_lag(dist_m, vs=3500.0):
    max_lag = int(np.ceil(dist_m / vs))
    return max_lag


def ncc(sta_a, sta_b, max_lag):
    normal_a = sta_a - np.mean(sta_a)
    normal_b = sta_b - np.mean(sta_b)
    denom = np.sqrt(np.sum(normal_a**2) * np.sum(normal_b**2))

    lags = np.arange(-max_lag, max_lag + 1)
    if denom == 0.0:
        return lags, np.zeros_like(lags, dtype=np.float64)

    n = len(normal_a)

    cc = np.empty(len(lags), dtype=np.float64)
    for i, lag in enumerate(lags):
        if lag >= 0:
            cc[i] = np.dot(normal_a[: n - lag], normal_b[lag:]) / denom
        else:
            cc[i] = np.dot(normal_a[-lag:], normal_b[: n + lag]) / denom
    return lags, cc


def sliding_ncc(stream, dists, win_sec=120, step_sec=60, edge_sec=60):
    traces = {tr.stats.station: tr for tr in stream}
    stations = sorted(traces.keys())

    sample_rate = traces[stations[0]].stats.sampling_rate
    window = round(win_sec * sample_rate)
    step = round(step_sec * sample_rate)
    npts = min(len(traces[i]) for i in stations)

    results = {}
    for sta_a, sta_b in combinations(stations, 2):
        lag_lim = max_lag(dists[(sta_a, sta_b)])
        data_a = traces[sta_a].data[:npts]
        data_b = traces[sta_b].data[:npts]

        edge = round(edge_sec * sample_rate)
        start = np.arange(edge, npts - edge - window + 1, step)
        center_time = (start + window / 2) / sample_rate
        max_cc = np.empty(len(start), dtype=np.float64)
        best_lag = np.empty(len(start), dtype=np.int64)

        for i, s in enumerate(start):
            ncc_slice = slice(s, s + window)
            lags, cc = ncc(data_a[ncc_slice], data_b[ncc_slice], lag_lim)
            peak_i = np.argmax(cc)
            max_cc[i] = cc[peak_i]
            best_lag[i] = lags[peak_i]

        results[(sta_a, sta_b)] = {
            "times": center_time,
            "max_cc": max_cc,
            "best_lag": best_lag,
            "max_lag": lag_lim,
        }

    return results


def adaptive_cc_thresh(mean_cc, k=1.5, floor=0.45):
    med = np.median(mean_cc)
    mad = np.median(np.abs(mean_cc - med))
    robust_std = 1.4826 * mad
    return max(float(med + k * robust_std), floor)


def compute_lag_tol(sample_rate=1.0, multiplier=2.0):
    dt = 1.0 / sample_rate
    return int(np.ceil(multiplier * dt * sample_rate))  # i.e. ceil(multiplier)


def combine_network_ncc(
    ncc_results,
    cc_thresh=None,
    lag_tol=None,
    sample_rate=1.0,
    mad_k=3.0,
    cc_floor=0.45,
):

    pairs = sorted(ncc_results.keys())
    times = ncc_results[pairs[0]]["times"]

    cc_mat = np.vstack([ncc_results[p]["max_cc"] for p in pairs])
    mean_cc = np.mean(cc_mat, axis=0)

    if cc_thresh is None:
        cc_thresh = adaptive_cc_thresh(mean_cc, k=mad_k, floor=cc_floor)
    if lag_tol is None:
        lag_tol = compute_lag_tol(sample_rate=sample_rate)

    n_pass = np.sum(cc_mat >= cc_thresh, axis=0)

    stations = sorted({s for pair in pairs for s in pair})
    if len(stations) == 3:
        a, b, c = stations
        lag_ab = ncc_results[(a, b)]["best_lag"]
        lag_bc = ncc_results[(b, c)]["best_lag"]
        lag_ac = ncc_results[(a, c)]["best_lag"]
        closure_err = np.abs(lag_ab + lag_bc - lag_ac)
        closure_ok = closure_err <= lag_tol
    else:
        closure_err = np.zeros_like(mean_cc)
        closure_ok = np.ones_like(mean_cc, dtype=bool)

    detected = (n_pass == len(pairs)) & (mean_cc >= cc_thresh) & closure_ok

    return {
        "times": times,
        "mean_cc": mean_cc,
        "n_pass": n_pass,
        "closure_err": closure_err,
        "detected": detected,
        "cc_thresh": cc_thresh,
        "lag_tol": lag_tol,
    }


def extract_events(net_results, step_sec=60, min_windows=1):
    times = net_results["times"]
    mean_cc = net_results["mean_cc"]
    detected = net_results["detected"]

    events = []
    idx = np.where(detected)[0]
    if len(idx) == 0:
        return events

    breaks = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, breaks)

    for g in groups:
        if len(g) < min_windows:
            continue
        start_s = float(times[g[0]] - step_sec / 2.0)
        end_s = float(times[g[-1]] + step_sec / 2.0)
        events.append(
            {
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": end_s - start_s,
                "n_windows": len(g),
                "peak_cc": float(np.max(mean_cc[g])),
            }
        )

    return events
