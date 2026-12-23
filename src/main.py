from pathlib import Path

from detector import combine_network_ncc, extract_events, sliding_ncc
from envelopes import rms_envelopes
from fetch_data import fetch_data, station_distance
from plot import plot_detections
from preprocessor import preprocess_stream


def main(use_cache: bool = True) -> None:
    project_root = Path(__file__).resolve().parent.parent
    plot_path = project_root / 'output' / 'tremor_detections.png'
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    st, inv = fetch_data(use_cache=use_cache)
    dists = station_distance(inv)
    clean = preprocess_stream(st, inv)
    env = rms_envelopes(clean)

    ncc_results = sliding_ncc(env, dists, win_sec=120, step_sec=60, edge_sec=180)
    net = combine_network_ncc(ncc_results, sample_rate=1.0, mad_k=1.5)
    events = extract_events(net, step_sec=60, min_windows=2)

    print(
        f'Adaptive cc_thresh = {net["cc_thresh"]:.3f} | '
        f'lag_tol = {net["lag_tol"]} samples'
    )
    print(f'Flagged windows: {net["detected"].sum()} / {len(net["times"])}')
    print(f'Events: {len(events)}')
    for i, ev in enumerate(events, 1):
        print(
            f'  #{i:02d} | {ev["start_s"] / 3600:.2f}-{ev["end_s"] / 3600:.2f} h '
            f'| dur={ev["duration_s"] / 60:.0f} min | peak={ev["peak_cc"]:.3f}'
        )

    plot_detections(env, ncc_results, net, events, save_path=plot_path)


if __name__ == '__main__':
    main()
