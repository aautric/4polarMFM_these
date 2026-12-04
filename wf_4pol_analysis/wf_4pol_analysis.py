# -*- coding: utf-8 -*-
"""
Widefield (wf) 4polar analysis of reconstructed frames (Claude, 2026-12-04, user: "a version usable by a user where you
just call the script in the terminal, it shows a window to select the files to analyse and it saves the plot next to
the file"). Same processing as the analysis of 2026_11_18_RPE1_on_substrat (D:\\AMAURY\\analysis_claude\\
2026-11-19_wf3D_test_lendemain: look.py, orientation.py, rho_map.py, render_v5_deltacut.py):
    1. mean of the selected frames (reconstruction\\<n>.tif, 6 channels each; a stack T x 6 x H x W also works)
    2. background per channel = median of the darkest 3 % pixels of the sum of the 6 channels, subtracted
    3. pixel-wise P0 = (I0 - I90)/(I0 + I90), P45 = (I45 - I135)/(I45 + I135), rho = 0.5 atan2(P45, P0) + RHO_OFFSET,
       delta from sinc(delta) = sqrt(P0^2 + P45^2), wf = I0 + I90 + I45 + I135 (channels 4, 5 not used)
    4. figure: wf (asinh stretch K) | rho (hsv wheel, brightness = wf) | delta (viridis 120-180, brightness = wf);
       in the rho and delta panels the pixels with delta >= DCUT (almost unpolarised) are black.

usage (python of env_linux, or of the minimal environment of environment.yml in this folder:
conda env create -f environment.yml; conda activate wf_4pol):
    python wf_4pol_analysis.py                 -> a window opens: select the frames (Ctrl+A in the reconstruction folder)
    python wf_4pol_analysis.py <tif> [<tif> ...] -> no window
Output: wf_4pol_<first>-<last>.png in the folder of the first selected file (nothing is overwritten: _2, _3, ... added).

Channel order: CHANNELS below. Default = the order of the last renders of 2026-11-19 (render_v3/v4/v5: I0 = ch0,
I90 = ch1, I135 = ch2, I45 = ch3, rho offset -30 deg, 0 = x, anticlockwise). rho_map.py of 2026-11-18 used
I45 = ch2, I135 = ch3 and no offset. NOT SETTLED (to be confirmed by the user).
"""
import sys
from pathlib import Path
import numpy as np
import tifffile
import matplotlib
import matplotlib.pyplot as plt

# ---- settings ----
CHANNELS = dict(I0=0, I90=1, I45=3, I135=2)   # index of each polarisation in the 6 reconstructed channels
RHO_OFFSET = -30.   # deg, added to 0.5 atan2(P45, P0)
CROP = 4            # px removed at each border (warp border)
K = 30.             # asinh stretch of the wf brightness
DCUT = 170.         # deg, pixels with delta >= DCUT are black in the rho and delta panels
DLO, DHI = 120., 180.   # delta colour range (deg)
BG_PERCENT = 3.     # background = median of the darkest BG_PERCENT % pixels of the sum


def select_files():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    files = filedialog.askopenfilenames(title='Select the reconstructed frames to average (Ctrl+A for all)',
                                        filetypes=[('tif', '*.tif *.tiff'), ('all', '*.*')])
    root.destroy()
    return [Path(f) for f in files]


def mean_frames(files):
    total, n = None, 0
    for f in files:
        a = tifffile.imread(f).astype(np.float64)
        if a.ndim == 3:
            a = a[None]
        if a.ndim != 4 or a.shape[1] < 4:
            raise ValueError(f'{f.name}: shape {a.shape}, expected 6 x H x W (or T x 6 x H x W)')
        total = a.sum(0) if total is None else total + a.sum(0); n += len(a)
    return total/n, n


def analyse(m):
    s0 = m.sum(0); dark = s0 < np.percentile(s0, BG_PERCENT)
    bg = np.array([np.median(c[dark]) for c in m]); I = m - bg[:, None, None]
    I0, I90, I45, I135 = (I[CHANNELS[k]] for k in ('I0', 'I90', 'I45', 'I135'))
    with np.errstate(divide='ignore', invalid='ignore'):
        P0 = (I0 - I90)/(I0 + I90); P45 = (I45 - I135)/(I45 + I135)
    sl = (slice(CROP, -CROP), slice(CROP, -CROP)) if CROP else (slice(None), slice(None))
    P0, P45, wf = P0[sl], P45[sl], (I0 + I90 + I45 + I135)[sl]
    rho = (np.rad2deg(0.5*np.arctan2(P45, P0)) + RHO_OFFSET) % 180
    x = np.linspace(1e-6, np.pi, 20001)
    P = np.nan_to_num(np.clip(np.hypot(P0, P45), 0, 1), nan=0.)
    delta = np.rad2deg(np.interp(P, (np.sin(x)/x)[::-1], x[::-1]))
    rho = np.nan_to_num(rho, nan=0.)
    return wf, rho, delta, bg


def figure(wf, rho, delta, title, out_png):
    lo, hi = np.percentile(wf, [1, 99.9])
    v = np.arcsinh(K*np.clip((wf - lo)/(hi - lo), 0, 1))/np.arcsinh(K)
    vc = v*(delta < DCUT)
    h, w = wf.shape; W = 0.25; H = W*16/7.5*h/w
    fig = plt.figure(figsize=(16, 7.5)); y0 = 0.08
    a0 = fig.add_axes([0.01, y0, W, H]); a1 = fig.add_axes([0.35, y0, W, H]); a2 = fig.add_axes([0.66, y0, W, H])
    a0.imshow(v, cmap='gray'); a0.set_title(f'wf (I0 + I90 + I45 + I135), asinh stretch K = {K:g}')
    a1.imshow(matplotlib.colors.hsv_to_rgb(np.stack([rho/180, np.ones_like(rho), vc], -1)))
    a1.set_title(f'rho = 0.5 atan2(P45, P0) {RHO_OFFSET:+g} deg (wheel: 0 = x, anticlockwise)\n'
                 f'brightness = wf, black where delta >= {DCUT:g} deg')
    a2.imshow(plt.cm.viridis(np.clip((delta - DLO)/(DHI - DLO), 0, 1))[..., :3]*vc[..., None])
    a2.set_title(f'delta (sinc(delta) = |P|), brightness = wf\nblack where delta >= {DCUT:g} deg')
    for a in (a0, a1, a2):
        a.axis('off')
    c0 = fig.add_axes([0.01 + W + 0.008, y0 + H*0.15, 0.012, H*0.7])
    fig.colorbar(plt.cm.ScalarMappable(matplotlib.colors.Normalize(0, 1), 'gray'), cax=c0, label='asinh(K wf)/asinh(K)')
    c2 = fig.add_axes([0.66 + W + 0.008, y0 + H*0.15, 0.012, H*0.7])
    fig.colorbar(plt.cm.ScalarMappable(matplotlib.colors.Normalize(DLO, DHI), 'viridis'), cax=c2, label='delta (deg)')
    ws = 0.055
    wh = fig.add_axes([0.35 + W - ws - 0.016, y0 + H - ws*16/7.5 - 0.035, ws, ws*16/7.5], projection='polar')
    th = np.linspace(0, 2*np.pi, 721); T, R = np.meshgrid(th, np.linspace(0.45, 1, 2))
    wh.pcolormesh(T, R, (np.rad2deg(T) % 180)/180, cmap='hsv', vmin=0, vmax=1, shading='auto')
    wh.set_ylim(0, 1); wh.set_yticks([]); wh.grid(False); wh.set_xticks(np.deg2rad([0, 45, 90, 135]))
    wh.set_xticklabels(['0', '45', '90', '135'], fontsize=7, color='w'); wh.tick_params(pad=-1)
    wh.patch.set_alpha(0); wh.spines['polar'].set_color('w')
    fig.suptitle(title, y=0.98)
    fig.savefig(out_png, dpi=100); plt.close(fig)


def free_name(folder, stem):
    p, k = folder/f'{stem}.png', 2
    while p.exists():
        p, k = folder/f'{stem}_{k}.png', k + 1
    return p


if __name__ == '__main__':
    files = [Path(a) for a in sys.argv[1:]] or select_files()
    if not files:
        sys.exit('no file selected')
    files = sorted(files, key=lambda f: (len(f.stem), f.stem))   # 2.tif before 10.tif
    matplotlib.use('Agg')
    m, n = mean_frames(files)
    wf, rho, delta, bg = analyse(m)
    folder = files[0].parent
    tag = files[0].stem if len(files) == 1 else f'{files[0].stem}-{files[-1].stem}'
    out = free_name(folder, f'wf_4pol_{tag}')
    order = ', '.join(f'{k} = ch{v}' for k, v in CHANNELS.items())
    acq = folder.parents[2].name if folder.name == 'reconstruction' and len(folder.parents) > 2 else folder.name
    figure(wf, rho, delta, f'{acq}: mean of {n} frames ({tag});  {order}', out)
    print(f'{n} frames averaged, background per channel {np.round(bg, 1)}')
    print(f'delta median {np.median(delta):.1f} deg; figure: {out}')
