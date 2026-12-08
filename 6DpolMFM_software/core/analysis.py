# basic analysis of a localisation csv (fit_*.csv or *_drift_linked.csv): filters and the plots of data_overview.py /
# analyse_SGD.py (map coloured by rho / z / eta / delta, z and delta histograms, polar histogram of eta), drawn on the
# axes given by the window
from pathlib import Path
import numpy as np
import pandas as pd

# default filters = data_overview.py (user 2026-12-01 / 12-02)
DEFAULT_FILTERS = {'delta_min': 50., 'delta_max': 150., 'N_min': 600., 'deviance_max': 2., 'z_min': None, 'z_max': None}
COLOURS = {'rho': ('hsv', 0, 180, '$\\rho$ (°)'), 'eta': ('hls', 30, 150, '$\\eta$ (°)'), 'z': ('viridis', None, None, 'z (nm)'),
           'delta': ('magma', 50, 150, '$\\delta$ (°)'), 'N_photon': ('viridis', None, None, 'N (photons)'),
           'frame': ('viridis', None, None, 'frame')}


def load(csv):
    d = pd.read_csv(csv, sep=';', comment='#')
    return d


def config_lines(csv):
    """the config of the run copied on top of a fit csv (lines starting with #)"""
    out = []
    with open(csv, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.startswith('#'):
                break
            out.append(line[1:].strip())
    return out


def mask(d, f):
    m = np.ones(len(d), bool)
    if f.get('delta_min') is not None: m &= (d.delta > f['delta_min']).to_numpy()
    if f.get('delta_max') is not None: m &= (d.delta < f['delta_max']).to_numpy()
    if f.get('N_min') is not None: m &= (d.N_photon > f['N_min']).to_numpy()
    if f.get('deviance_max') is not None and 'deviance' in d.columns: m &= (d.deviance < f['deviance_max']).to_numpy()
    if f.get('z_min') is not None: m &= (d.z > f['z_min']).to_numpy()
    if f.get('z_max') is not None: m &= (d.z < f['z_max']).to_numpy()
    return m


def filter_text(f, d=None):
    parts = []
    if f.get('delta_min') is not None or f.get('delta_max') is not None:
        parts.append(f"{f.get('delta_min', '')} < delta < {f.get('delta_max', '')}")
    if f.get('N_min') is not None: parts.append(f"N > {f['N_min']:g}")
    if f.get('deviance_max') is not None and (d is None or 'deviance' in d.columns): parts.append(f"deviance < {f['deviance_max']:g}")
    if f.get('z_min') is not None: parts.append(f"z > {f['z_min']:g}")
    if f.get('z_max') is not None: parts.append(f"z < {f['z_max']:g}")
    return ', '.join(parts) if parts else 'no filter'


def scatter_size(n):
    """data_overview.py: 1 below 100 000 points, 0.5 below 200 000, 0.1 up to 800 000, 0.05 above"""
    return 1. if n < 100_000 else 0.5 if n < 200_000 else 0.1 if n <= 800_000 else 0.05


def cmap_of(name):
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    if name == 'hls':
        import seaborn as sns
        return mcolors.ListedColormap(sns.color_palette('hls', 256))
    return plt.get_cmap(name)


def draw_map(fig, ax, d, colour='rho', s=None):
    import matplotlib.colors as mcolors
    x, y = d.x.to_numpy()/1000, d.y.to_numpy()/1000
    cname, vmin, vmax, label = COLOURS[colour]
    c = d[colour].to_numpy().astype(float)
    if colour == 'rho':
        c = c % 180
    if vmin is None:
        vmin, vmax = np.percentile(c, [1, 99]) if len(c) else (0, 1)
    s = scatter_size(len(x)) if s is None else s
    ax.set_facecolor('black')
    sc = ax.scatter(x, y, c=c, cmap=cmap_of(cname), vmin=vmin, vmax=vmax, s=s, rasterized=True, linewidths=0)
    ax.set_aspect('equal'); ax.set(xlabel='x ($\\mu$m)', ylabel='y ($\\mu$m)')
    ax.set_title(f'{len(x)} localisations, coloured by {label.split(" (")[0]} (point size {s:g})', fontsize=10)
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label=label)


def draw_z(ax, d):
    z = d.z.to_numpy()
    if len(z) == 0:
        return
    z_lo, z_hi = np.percentile(z, [0.5, 99.5])
    ax.hist(z/1000, bins=np.arange(z_lo, z_hi + 20, 20)/1000, color='tab:blue', edgecolor='none')
    ax.set(xlim=(z_lo/1000, z_hi/1000), xlabel='$z$ ($\\mu$m, 0.5-99.5 % shown)', ylabel='Count')
    ax.set_title(f'$z$: median {np.median(z):.0f} nm, std {np.std(z):.0f} nm', fontsize=10)


def draw_delta(ax, d, rng=(50., 150.)):
    delta = d.delta.to_numpy()
    if len(delta) == 0:
        return
    ax.hist(delta, bins=40, range=rng, color='tab:blue', edgecolor='black', lw=0.3)
    ax.set(xlim=rng, xlabel='$\\delta$ (°)', ylabel='Count')
    ax.set_title(f'$\\delta$: median {np.median(delta):.0f}°', fontsize=10)


def draw_eta(ax, d):
    """polar histogram of eta as data_overview.py (mirrored, hls colour ring 30-150, A sin^2 eta reference); ax polar"""
    import matplotlib.pyplot as plt
    eta = d.eta.to_numpy()
    if len(eta) == 0:
        return
    cmap = cmap_of('hls'); norm = plt.Normalize(30, 150)
    e = np.deg2rad(eta); counts, edges = np.histogram(np.concatenate([e, e + np.pi]), bins=np.linspace(0, 2*np.pi, 201))
    centers = (edges[:-1] + edges[1:])/2
    ax.bar(centers, counts, width=edges[1] - edges[0], bottom=0, color=cmap(norm(np.rad2deg(centers % np.pi))), edgecolor='none', alpha=0.95)
    iso = counts.sum()/np.sum(np.sin(centers)**2); th = np.linspace(0, 2*np.pi, 721)
    ax.plot(th, iso*np.sin(th)**2, color='k', lw=1.5, label='A sin$^2\\eta$ (same counts)')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.35, -0.08), fontsize=8, frameon=False)
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0, 360, 60), labels=[f'{v % 180}°' for v in np.arange(0, 360, 60)])
    r_max = max(counts.max(), iso)*1.05; ring = np.linspace(0, 2*np.pi, 1024)
    ax.pcolormesh(*np.meshgrid(ring, [r_max, r_max*1.08]), np.tile(np.rad2deg(ring) % 180, (2, 1)), cmap=cmap, norm=norm, shading='auto')
    ax.set_ylim(0, r_max*1.08)
    if counts.max() > 0:
        ax.set_rticks(np.round(np.linspace(0, counts.max(), 4)[1:], -int(np.floor(np.log10(counts.max()))) + 1))
    ax.spines['polar'].set_visible(False); ax.set_title(f'$\\eta$: median {np.median(eta):.0f}°', fontsize=10)


def summary(d, n_all, f):
    if len(d) == 0:
        return f'0 of {n_all} localisations ({filter_text(f)})'
    return (f'{len(d)} of {n_all} localisations ({filter_text(f, d)}); median z {np.median(d.z):.0f} nm, '
            f'delta {np.median(d.delta):.0f}°, eta {np.median(d.eta):.0f}°, N {np.median(d.N_photon):.0f}')
