import numpy as np
from obspy import Stream, Trace
from scipy.signal import butter, sosfiltfilt


def _group_horizontals(stream):
    stations = {}

    for tr in stream:
        sta = tr.stats.station
        component = tr.stats.channel[-1].upper()
        if component in ("N", "E"):
            stations.setdefault(sta, {})[component] = tr

    return stations


def _lowpass(data, samp_rate, cutoff=0.2, corners=4):
    secos = butter(corners, cutoff, btype="low", fs=samp_rate, output="sos")

    smooth_data = sosfiltfilt(secos, data)

    return smooth_data


def _downsample(data, samp_rate, target_rate):
    step = round(samp_rate / target_rate)
    down_data = data[::step]

    return down_data


def _env_trace(data, ref_tr, target_rate, method):
    header = {
        "network": ref_tr.stats.network,
        "station": ref_tr.stats.station,
        "location": ref_tr.stats.location,
        "channel": "Envelope",
        "Method": method,
        "starttime": ref_tr.stats.starttime,
        "sampling_rate": target_rate,
        "npts": len(data),
    }

    trace = Trace(data=data.astype(np.float64), header=header)

    return trace


def rms_envelopes(stream, lp_freq=0.2, target_rate=1.0):
    stations = _group_horizontals(stream)
    env_traces = []

    for sta, comp in sorted(stations.items()):
        tr_n, tr_e = comp["N"], comp["E"]
        sample_rate = tr_n.stats.sampling_rate

        npts = min(len(tr_n), len(tr_e))
        squared_v = tr_n.data[:npts] ** 2 + tr_e.data[:npts] ** 2

        smooth = _lowpass(squared_v, sample_rate, cutoff=lp_freq, corners=4)
        down = _downsample(smooth, sample_rate, target_rate)
        envelope = np.sqrt(np.maximum(down, 0.0))

        env_traces.append(_env_trace(envelope, tr_n, target_rate, "RMS"))

    return Stream(env_traces)
