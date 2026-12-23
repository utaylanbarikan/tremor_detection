

def preprocess_stream(
    stream,
    inventory,
    freqmin=2.0,
    freqmax=8.0,
    taper_sec=30.0,
    corners=4,
    fft_taper=(0.01, 0.05, 35.0, 45.0),
    water_level=60,
):

    stream = stream.copy()
    sampling_rates = set()

    for tr in stream:
        tr.detrend("demean")
        tr.detrend("linear")

        tr.taper(max_length=taper_sec, max_percentage=0.05, type="cosine")

        nyq = 0.5 * tr.stats.sampling_rate
        # note to self tuple has 4 elements for cli/json config dont forget to fix
        # that stuff
        pre_filt = (fft_taper[0], fft_taper[1], nyq * 0.8, nyq * 0.95)
        tr.remove_response(
            inventory=inventory,
            output="VEL",
            pre_filt=pre_filt,
            water_level=water_level,
        )

        tr.filter(
            "bandpass",
            freqmin=freqmin,
            freqmax=freqmax,
            corners=corners,
            zerophase=True,
        )

        sampling_rates.add(tr.stats.sampling_rate)

    if len(sampling_rates) > 1:
        target_rate = min(sampling_rates)
        for tr in stream:
            if tr.stats.sampling_rate != target_rate:
                tr.resample(target_rate)

    return stream
