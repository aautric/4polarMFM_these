# post-processing of a fit: csv of the NPZ folder (post_process_SGD.py through SGD_batch.run_post_process), drift
# correction + linking (drift_link.py, copy in this folder), summary figure (data_overview.py). The first two run as
# separate processes started by the window (a crash, e.g. the segfault of 2026-12-06, does not close the window).
import os
from pathlib import Path
from .repo import REPO, PYTHON

HERE = Path(__file__).resolve().parent


def csv_of(npz_folder):
    """fit_<date>.csv written next to NPZ_<date> by post_process_SGD.py"""
    npz_folder = Path(npz_folder)
    return npz_folder.parent / ('fit' + npz_folder.name.replace('NPZ', '') + '.csv')


def post_process_command(npz_folder):
    code = ('import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import SGD_batch; '
            'SGD_batch.run_post_process(Path(sys.argv[2]))')
    return [PYTHON, '-u', '-c', code, str(REPO), str(npz_folder)]


def drift_link_command(csv, title):
    return [PYTHON, '-u', str(HERE / 'drift_link.py'), str(csv), title]


def drift_link_env(segment_frames=None, drift_z=True, deviance_max=2.):
    env = dict(os.environ, MPLBACKEND='Agg', DEVIANCE_MAX=f'{deviance_max:g}', DRIFT_Z='1' if drift_z else '0')
    if segment_frames:
        env['SEGMENT_FRAMES'] = str(int(segment_frames))
    return env


def outputs(csv):
    """files written by drift_link.py next to the csv"""
    stem = Path(csv).with_suffix('')
    return {k: Path(f'{stem}_{k}') for k in ('drift.csv', 'drift_linked.csv', 'drift.png', 'drift.txt')}
