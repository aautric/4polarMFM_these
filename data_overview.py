# -*- coding: utf-8 -*-
"""
Summary figure of one acquisition for the data_overview folder (OneDrive\\Amaury\\data_overview\\<type>\\<acquisition>\\,
user 2026-12-01): the best valid csv (drift corrected and linked, same name as in DATA), the config file of its run if it
exists, and this figure:
    left: all the localisations (x, y), coloured by rho (hsv 0-180, no edge, black background; point size s = 1 below
          100 000 points, 0.5 below 200 000, 0.1 up to 800 000, 0.05 above: user 2026-12-03, was 0.1 for all), as the "plot rho" cell
    right top: z histogram | delta histogram
    right bottom: polar histogram of eta (mirrored, hls 30-150 colour ring, A sin^2 eta reference), as the "plot eta" cell
Filters (user, 2026-12-01): only 50 < delta < 150 deg and N > 600, + deviance < 2 (2026-12-02) (no other cut, no lasso: whole field). The z histogram
is drawn between the 0.5 and 99.5 percentiles of z (display only, no localisation removed).

usage (python of the environment, e.g. /home/amaury/exit/envs/env_linux/bin/python):
    python data_overview.py <csv> <output folder> [--config <config file>] [--title "<text>"] [--replace] [--s <point size>]
        -> <output folder>/<csv name>, config file (same name), overview_<csv stem>.png
    --s: scatter point size given by hand instead of scatter_size() (2026-12-03, SLB: --s 2)
"""
import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

DELTA_RANGE, N_MIN = (50., 150.), 600.
DEV_MAX = 2.  # 2026-12-02 (user): deviance per pixel < 2 (the drift_linked csv are made with the same cut)
def scatter_size(n):
    """scatter point size (pt^2, no edge) from the number of points shown (user, 2026-12-03; was 0.1 for all)"""
    return 1. if n < 100_000 else 0.5 if n < 200_000 else 0.1 if n <= 800_000 else 0.05


def load(csv):
    d = pd.read_csv(csv, sep=';', comment='#')
    keep = ((d.delta > DELTA_RANGE[0]) & (d.delta < DELTA_RANGE[1]) & (d.N_photon > N_MIN)).to_numpy()
    filt = f"{DELTA_RANGE[0]:g} < delta < {DELTA_RANGE[1]:g}, N > {N_MIN:g}"
    if 'deviance' in d.columns:
        keep &= (d.deviance < DEV_MAX).to_numpy()
        filt += f", deviance < {DEV_MAX:g}"
    return d[keep], len(d), filt


def figure(d, n_all, filt, title, out_png, s=None):
    x, y, z, rho, eta, delta = (d[c].to_numpy() for c in ('x', 'y', 'z', 'rho', 'eta', 'delta'))
    plt.rcParams.update({'font.size': 13})
    fig = plt.figure(figsize=(22, 11))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1, 1], height_ratios=[1, 1.35], wspace=0.3, hspace=0.3)
    # left: scatter coloured by rho
    a = fig.add_subplot(gs[:, 0]); a.set_facecolor('black')
    s = scatter_size(len(x)) if s is None else s  # --s: point size given by hand (SLB: 2, user 2026-12-03)
    a.scatter(x/1000, y/1000, c=rho % 180/180, cmap='hsv', vmin=0, vmax=1, s=s, rasterized=True, linewidths=0)  # no edge: the visible size is s
    a.set_aspect('equal'); a.set(xlabel='x ($\\mu$m)', ylabel='y ($\\mu$m)')
    a.set_title(f'{len(x)} localisations, coloured by $\\rho$ (point size {s:g})')
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 180), 'hsv'), ax=a, fraction=0.035, pad=0.02, ticks=[0, 45, 90, 135, 180])
    cb.set_label('$\\rho$ (°)')
    # right top: z and delta histograms
    a = fig.add_subplot(gs[0, 1])
    z_lo, z_hi = np.percentile(z, [0.5, 99.5])
    a.hist(z/1000, bins=np.arange(z_lo, z_hi + 20, 20)/1000, color='tab:blue', edgecolor='none')
    a.set(xlim=(z_lo/1000, z_hi/1000), xlabel='$z$ ($\\mu$m, 0.5-99.5 % shown)', ylabel='Count',
          title=f'$z$: median {np.median(z):.0f} nm, std {np.std(z):.0f} nm')
    a = fig.add_subplot(gs[0, 2])
    a.hist(delta, bins=40, range=DELTA_RANGE, color='tab:blue', edgecolor='black', lw=0.3)
    a.set(xlim=DELTA_RANGE, xlabel='$\\delta$ (°)', ylabel='Count', title=f'$\\delta$: median {np.median(delta):.0f}°')
    # right bottom: polar histogram of eta (plot eta cell of analyse_SGD.py)
    cmap = mcolors.ListedColormap(sns.color_palette('hls', 256)); norm = plt.Normalize(30, 150)
    a = fig.add_subplot(gs[1, 1:], projection='polar')
    e = np.deg2rad(eta); counts, edges = np.histogram(np.concatenate([e, e + np.pi]), bins=np.linspace(0, 2*np.pi, 201))
    centers = (edges[:-1] + edges[1:])/2
    a.bar(centers, counts, width=edges[1] - edges[0], bottom=0, color=cmap(norm(np.rad2deg(centers % np.pi))), edgecolor='none', alpha=0.95)
    iso = counts.sum()/np.sum(np.sin(centers)**2); th = np.linspace(0, 2*np.pi, 721)
    a.plot(th, iso*np.sin(th)**2, color='k', lw=1.5, label='A sin$^2\\eta$ (same counts)')
    a.legend(loc='lower left', bbox_to_anchor=(-0.35, -0.08), fontsize=10, frameon=False)
    a.set_theta_zero_location('N'); a.set_theta_direction(-1)
    a.set_thetagrids(np.arange(0, 360, 60), labels=[f'{v % 180}°' for v in np.arange(0, 360, 60)])
    r_max = max(counts.max(), iso)*1.05; ring = np.linspace(0, 2*np.pi, 1024)
    a.pcolormesh(*np.meshgrid(ring, [r_max, r_max*1.08]), np.tile(np.rad2deg(ring) % 180, (2, 1)), cmap=cmap, norm=norm, shading='auto')
    a.set_ylim(0, r_max*1.08)
    a.set_rticks(np.round(np.linspace(0, counts.max(), 4)[1:], -int(np.floor(np.log10(counts.max()))) + 1))
    a.spines['polar'].set_visible(False); a.set_title(f'$\\eta$: median {np.median(eta):.0f}°')
    fig.suptitle(f'{title}\n{len(x)} of {n_all} localisations kept ({filt})', fontsize=14)
    fig.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    def opt(name):
        if name in args:
            i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    replace = '--replace' in args  # overwrite the copy of the csv (not the config) in the output folder
    if replace:
        args.remove('--replace')
    config, title, s = opt('--config'), opt('--title'), opt('--s')
    csv, out = Path(args[0]), Path(args[1]); out.mkdir(parents=True, exist_ok=True)
    for f in [csv] + ([Path(config)] if config else []):
        if (out / f.name).exists() and not (replace and f == csv):
            print('exists, not overwritten:', out / f.name)
        else:
            shutil.copy2(f, out / f.name)
    d, n_all, filt = load(csv)
    png = out / f'overview_{csv.stem}.png'
    figure(d, n_all, filt, title or csv.name, png, None if s is None else float(s))
    print(f'{len(d)} of {n_all} localisations ({filt}) -> {png}')
