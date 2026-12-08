# pre-localisation: the functions of reconstruction_preloc.py (old pre-loc with vmin tuned on sample frames, new
# pre-loc on the sum of the 6 channels with thresholds at anchor frames, combined list), called with the parameters
# set by the window (module constants of reconstruction_preloc.py, set before each call), plus a preview of one frame.
import shutil
from pathlib import Path
import numpy as np
import tifffile
from .repo import rj, rp

# parameters of reconstruction_preloc.py that the window can change (name: description)
PARAMETERS = {
    'SAMPLE': 'old pre-loc: frames sampled to tune vmin',
    'LO': 'old pre-loc: fewest pre-localisations wanted per frame',
    'HI': 'old pre-loc: most pre-localisations wanted per frame',
    'OLD_MAX_SIZE': 'old pre-loc: largest island (px)',
    'K': 'new pre-loc: threshold = K x noise at the anchors',
    'BLOCK': 'new pre-loc: frames per block of the temporal median background',
    'SAMPLES': 'new pre-loc: frames per block used for the median',
    'SMOOTH': 'new pre-loc: gaussian smoothing (px)',
    'BORDER': 'new pre-loc and combination: edge left out (px)',
    'MATCH': 'combination: same molecule if closer than (px)',
    'NEAR': 'combination: fixed object test, radius (px)',
    'WIN': 'combination: fixed object test, +- frames',
    'MAX_ON': 'combination: fixed object if on in more frames than',
}


def defaults():
    m = rp()
    d = {k: getattr(m, k) for k in PARAMETERS}
    d['ANCHORS'] = list(m.ANCHORS)
    return d


def set_parameters(params):
    m = rp()
    for k, v in params.items():
        setattr(m, k, v)


def deltaz_of(calib_npz):
    return float(np.load(calib_npz)['deltaz'])


def csv_name(deltaz):
    return f'pre_loc_deltaz_{int(deltaz)}.csv'


def move_previous_lists(rec, log=print):
    """the fit reads the ONLY csv of reconstruction/: earlier lists are moved to reconstruction/preloc_previous/ (as
    reconstruction_preloc.py)"""
    for f in Path(rec).glob('*.csv'):
        (Path(rec) / 'preloc_previous').mkdir(exist_ok=True)
        if (Path(rec) / 'preloc_previous' / f.name).exists():
            raise FileExistsError(f'{Path(rec) / "preloc_previous" / f.name} exists already: move it by hand first')
        shutil.move(str(f), str(Path(rec) / 'preloc_previous' / f.name))
        log(f'previous list moved to preloc_previous/{f.name}')


def run_old(raw, deltaz, params):
    set_parameters(params)
    m = rp(); rec = Path(raw) / 'reconstruction'
    out = rec / 'preloc_old' / csv_name(deltaz)
    m.preloc_old(Path(raw), deltaz, out)
    return out


def suggest_thresholds(raw, params):
    """thresholds K x noise at the anchor frames -> reconstruction/preloc_sum_thresholds.txt (+ preloc_sum_anchors.png)"""
    set_parameters(params)
    m = rp(); rec = Path(raw) / 'reconstruction'
    frames = m.frame_list(rec)
    return m.preloc_sum_suggest(rec, frames, m.Background(rec, frames))


def write_thresholds(raw, table):
    """thresholds edited in the window: (frame, threshold) rows -> reconstruction/preloc_sum_thresholds.txt"""
    path = Path(raw) / 'reconstruction' / 'preloc_sum_thresholds.txt'
    lines = '\n'.join(f'{int(f)} {float(t):.1f}' for f, t in sorted(table))
    path.write_text('# frame threshold (summed image, smoothed, background subtracted); set in the 6DpolMFM window, '
                    'linear in between\n' + lines + '\n')
    return path


def read_thresholds(path):
    a = np.loadtxt(path, comments='#', ndmin=2)
    return [(int(f), float(t)) for f, t in a[np.argsort(a[:, 0])]]


def run_sum(raw, deltaz, params, thresholds_file):
    set_parameters(params)
    m = rp(); rec = Path(raw) / 'reconstruction'
    frames = m.frame_list(rec)
    out = rec / 'preloc_sum' / csv_name(deltaz)
    m.preloc_sum_run(rec, frames, m.Background(rec, frames), Path(thresholds_file), out)
    return out


def run_combine(raw, deltaz, params):
    set_parameters(params)
    m = rp(); rec = Path(raw) / 'reconstruction'; name = csv_name(deltaz)
    m.combine(rec / 'preloc_old' / name, rec / 'preloc_sum' / name, rec / name)
    return rec / name


def run_all(raw, calib_npz, params, thresholds_file=None, log=print):
    """the main of reconstruction_preloc.py with --skip-reconstruction: old pre-loc, new pre-loc (thresholds_file, or
    suggested), combined list reconstruction/pre_loc_deltaz_<dz>.csv"""
    rec = Path(raw) / 'reconstruction'
    move_previous_lists(rec, log)
    deltaz = deltaz_of(calib_npz)
    run_old(raw, deltaz, params)
    thr = thresholds_file or suggest_thresholds(raw, params)
    run_sum(raw, deltaz, params, thr)
    return run_combine(raw, deltaz, params)


# ------------------------------------------------------------------ preview of one frame
class Preview:
    """detections of the old and new pre-loc on one frame, with the current parameters (no file written)"""
    def __init__(self, raw):
        m = rp()
        self.rec = Path(raw) / 'reconstruction'
        self.frames = m.frame_list(self.rec)
        self.bg = m.Background(self.rec, self.frames)

    def mip(self, f):
        fr = tifffile.imread(self.rec / f'{f}.tif')
        return np.maximum(np.maximum(fr[0] + fr[1], fr[2] + fr[3]), fr[4] + fr[5])

    def new(self, f, threshold, params):
        set_parameters(params)
        m = rp()
        Rs, Rr = m.residual(self.rec, self.bg, f, raw=True)
        return Rs, m.detect(Rs, threshold, raw=Rr)  # (row, col, amplitude), px

    def old(self, f, vmin, params):
        set_parameters(params)
        fr = tifffile.imread(self.rec / f'{f}.tif')
        return rj().pre_loc_single_frame(fr, vmin, max_size=params['OLD_MAX_SIZE'])/120  # (row, col), px

    def threshold_at(self, f, table):
        a = np.array(sorted(table), dtype=float)
        return float(np.interp(f, a[:, 0], a[:, 1]))


def counts_per_frame(csv_path):
    import pandas as pd
    d = pd.read_csv(csv_path)
    return d.groupby('frame').size(), d
