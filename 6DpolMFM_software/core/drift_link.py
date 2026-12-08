# Copy of D:\AMAURY\DATA\1_nuclei\claude_scripts\drift_link.py (2026-12-07, for the 6DpolMFM software): only the
# path of analyse_SGD.py changed (the analyse_SGD.py of this repository, found from this file). Run as a separate process
# by the post-processing window, with the same arguments and environment variables.
#
# Drift correction by redundant cross-correlation + linking of the same molecule over frames (Claude, 2026-11-04),
# with the code of analyse_SGD.py itself: the cells "drift correction by cross-correlation (no fiducial)" (rcc_drift,
# drift_curves, same parameters) and "correction doublons" (link_localizations, same parameters) are read from the file
# and executed, so that the processing is the same as in the interactive analysis.
# Localisations used: deviance < DEVIANCE_MAX (default 2 since 2026-12-02, was 1.5), N > 200; the drift is measured on all of them (whole
# field), applied as x - xcorr[frame], y - ycorr[frame], and z - zcorr[frame] (z drift: z_drift of analyse_SGD.py,
# localisations of the blocks matched in xy after the xy correction, 2026-11-05; DRIFT_Z=0: xy only, as before).
# usage: [SEGMENT_FRAMES=n] [DRIFT_Z=0] [DEVIANCE_MAX=x] python drift_link.py <fit csv> <title>   (SEGMENT_FRAMES: frames per block, default 2000)
# writes next to the csv: <csv stem>_drift.csv (all the columns of the good localisations, x y drift corrected),
# <csv stem>_drift_linked.csv (the same after link_localizations: duplicates of the same frame and tracks merged),
# <csv stem>_drift.png (drift curves, two random halves for the uncertainty) and <csv stem>_drift.txt
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

f = Path(sys.argv[1]); title = sys.argv[2]
src = (Path(__file__).resolve().parents[2] / 'analyse_SGD.py').read_text(encoding='utf-8')
def cell(start, end):
    i = src.index(start); j = src.index(end, i)
    return src[i:j]
rcc_code = cell('from scipy.fft import rfft2, irfft2', 'sel_rcc = mask if')
frames_code = cell('def drift_curves(d_seg, centres):', 'd_seg, centres, counts_seg, keep, resid = rcc_drift')
link_code = cell('#%% correction doublons', '\nx, y, z, rho, eta, delta, N_photons, score, frame, stdx')
ns = {'np': np}
exec(rcc_code, ns)
import os
if 'SEGMENT_FRAMES' in os.environ: # longer blocks than analyse_SGD.py (2000) when the drift is noisy
    ns['segment_frames'] = int(os.environ['SEGMENT_FRAMES'])

d = pd.read_csv(f, sep=';', comment='#')
DEV_MAX = float(os.environ.get('DEVIANCE_MAX', '2'))  # 2026-12-02 (user): deviance cut 2 (was 1.5)
n_fit = len(d)
d = d[(d.deviance < DEV_MAX) & (d.N_photon > 200)].reset_index(drop=True)
x, y, frame = d.x.values.astype(float), d.y.values.astype(float), d.frame.values.astype(int)
f_first, f_last = int(frame.min()), int(frame.max())
ns.update(frames_all=np.arange(f_last + 1), f_first=f_first, f_last=f_last)
DZ = os.environ.get('DRIFT_Z', '1') != '0'
exec(frames_code, ns)
d_seg, centres, counts_seg, keep, resid = ns['rcc_drift'](x, y, frame, f_first, f_last)
xcorr, ycorr = ns['drift_curves'](d_seg, centres)
z = d.z.values.astype(float)
if DZ:
    zcorr, dz_seg, zcentres, n_match, zres = ns['z_curve'](x - xcorr[frame], y - ycorr[frame], z, frame)
half = np.random.default_rng(0).random(len(x)) < 0.5
curves_h = [ns['drift_curves'](*ns['rcc_drift'](x[h], y[h], frame[h], f_first, f_last)[:2]) for h in (half, ~half)]
if DZ:
    curves_h = [c + (ns['z_curve'](x[h] - c[0][frame[h]], y[h] - c[1][frame[h]], z[h], frame[h])[0],)
                for c, h in zip(curves_h, (half, ~half))]
sl = slice(f_first, f_last + 1)
err = [np.std(curves_h[0][k][sl] - curves_h[1][k][sl])/2 for k in range(3 if DZ else 2)]
log = (f'{title}: {len(centres)} blocks of {ns["segment_frames"]} frames ({np.median(counts_seg):.0f} localisations per block, '
       f'median), {keep.sum()}/{len(keep)} pairs kept, residual {np.median(resid[keep]):.1f} nm (median); drift range '
       f'x {np.ptp(xcorr[sl]):.0f} nm, y {np.ptp(ycorr[sl]):.0f} nm; uncertainty (two halves) x {err[0]:.1f} nm, y {err[1]:.1f} nm')
if DZ:
    log += (f'\nz drift (z_drift of analyse_SGD.py, match {ns["z_match_xy"]:g} nm in xy): {len(n_match)} pairs of blocks, '
            f'{np.median(n_match):.0f} matches per pair (median), residual {np.median(np.abs(zres)):.1f} nm (median); '
            f'drift range z {np.ptp(zcorr[sl]):.0f} nm; uncertainty (two halves) z {err[2]:.1f} nm')
else:
    log += '\nz not corrected (DRIFT_Z=0)'
if np.median(counts_seg) < 8000:
    log += '\nWARNING (analyse_SGD.py): less than 8000 localisations per block, the drift may be noisy'
fig, ax = plt.subplots(1, 3 if DZ else 2, figsize=(18 if DZ else 12, 4))
for k, lab in enumerate('xyz' if DZ else 'xy'):
    for h, c in enumerate(curves_h):
        ax[k].plot(ns['frames_all'][sl], c[k][sl], lw=.8, alpha=.6, label=f'half {"AB"[h]}')
    ax[k].plot(ns['frames_all'][sl], (xcorr, ycorr, zcorr if DZ else None)[k][sl], 'k-', lw=1.5, label='all')
    pts, cen = (d_seg[:, k], centres) if k < 2 else (dz_seg, zcentres)
    ax[k].plot(cen, pts - np.interp(f_first, cen, pts), 'ko', ms=4)
    ax[k].set(xlabel='frame', ylabel=f'drift {lab} (nm)'); ax[k].grid(alpha=.4); ax[k].legend(fontsize=9)
fig.suptitle(f'{title}: drift by redundant cross-correlation' + (', z by matching in xy' if DZ else '') + ' (analyse_SGD.py)', fontsize=10); fig.tight_layout()
stem = f.with_suffix('')
fig.savefig(f'{stem}_drift.png', dpi=100)

d['x'] = x - xcorr[frame]; d['y'] = y - ycorr[frame]
if DZ:
    d['z'] = z - zcorr[frame]
d.to_csv(f'{stem}_drift.csv', sep=';', index=False)
# linking (analyse_SGD.py "correction doublons"), on the drift corrected positions
exec(link_code, ns)
cols = dict(x=d.x.values.copy(), y=d.y.values.copy(), z=d.z.values.astype(float), rho=d.rho.values.astype(float),
            eta=d.eta.values.astype(float), delta=d.delta.values.astype(float), N_photons=d.N_photon.values.astype(float),
            score=d.score.values.astype(float), frame=d.frame.values.astype(float), deviance=d.deviance.values.astype(float))
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    r = ns['link_localizations'](cols['x'], cols['y'], cols['z'], cols['rho'], cols['eta'], cols['delta'], cols['N_photons'],
                                 cols['score'], cols['frame'], deviance=cols['deviance'])
log += '\nlinking (analyse_SGD.py, link_xy %g nm, link_z %g nm, max_gap %d, same_frame_xy %g nm): %s' % (
    ns['link_xy'], ns['link_z'], ns['max_gap'], ns['same_frame_xy'], buf.getvalue().strip())
keep_l = np.isfinite(r[0])
lk = pd.DataFrame({'frame': r[8], 'x': r[0], 'y': r[1], 'z': r[2], 'rho': r[3], 'eta': r[4], 'delta': r[5],
                   'N_photon': r[6], 'score': r[7], 'deviance': cols['deviance']})[keep_l]
lk.to_csv(f'{stem}_drift_linked.csv', sep=';', index=False)
log += f'\n{n_fit} fits -> {len(d)} good localisations (deviance < {DEV_MAX:g}, N > 200) -> {len(lk)} after linking'
Path(f'{stem}_drift.txt').write_text(log + '\n', encoding='utf-8'); print(log)
