import matplotlib.pyplot as plt
import numpy as np


def plot_detections(env, ncc_results, net, events, save_path=None):
    times_h = net['times'] / 3600.0
    pairs = sorted(ncc_results.keys())
    cc_mat = np.vstack([ncc_results[p]['max_cc'] for p in pairs])
    mean_cc = np.mean(cc_mat, axis=0)

    _fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=(12, 8),
        sharex=True,
        gridspec_kw={'height_ratios': [1.3, 1.3, 0.8]},
    )

    for i, tr in enumerate(env):
        t_h = tr.times() / 3600.0
        data = tr.data.astype(float)
        peak = np.max(np.abs(data)) or 1.0
        norm = data / peak
        ax1.plot(t_h, norm + i * 1.15, lw=0.7, label=tr.stats.station)
    ax1.set_yticks([i * 1.15 for i in range(len(env))])
    ax1.set_yticklabels([tr.stats.station for tr in env])
    ax1.set_ylabel('Station (norm.)')
    ax1.set_title('Seismic Tremor Detection — Envelopes, Network NCC & Closure')
    ax1.grid(alpha=0.25)

    for p, row in zip(pairs, cc_mat):
        ax2.plot(times_h, row, lw=0.6, alpha=0.45, label=f'{p[0]}-{p[1]}')
    ax2.plot(times_h, mean_cc, color='black', lw=1.2, label='mean CC')
    ax2.axhline(
        net['cc_thresh'],
        color='crimson',
        ls='--',
        lw=1.1,
        label=f'thresh = {net["cc_thresh"]:.3f}',
    )
    ax2.set_ylabel('Max NCC')
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc='upper right', ncol=3, fontsize=8, framealpha=0.85)
    ax2.grid(alpha=0.25)

    ax3.plot(
        times_h, net['closure_err'], lw=0.7, color='steelblue', label='closure error'
    )
    ax3.axhline(
        net['lag_tol'],
        color='darkorange',
        ls='--',
        lw=1.0,
        label=f'lag_tol = {net["lag_tol"]} s',
    )
    ax3.set_ylabel('Closure err (s)')
    ax3.set_xlabel('Time (hours)')
    ax3.set_ylim(bottom=-0.5)
    ax3.legend(loc='upper right', fontsize=8, framealpha=0.85)
    ax3.grid(alpha=0.25)

    for ev in events:
        t0, t1 = ev['start_s'] / 3600.0, ev['end_s'] / 3600.0
        for ax in (ax1, ax2, ax3):
            ax.axvspan(t0, t1, color='gold', alpha=0.28, lw=0)

    ax3.set_xlim(0, max(times_h[-1], env[0].times()[-1] / 3600.0))
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
