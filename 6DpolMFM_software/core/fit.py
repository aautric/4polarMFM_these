# fit (SGD / CNN + LM) of a reconstructed data set: SGD_batch.py run, started as a separate process by the window (the
# fit runs for hours on the GPU; the window only follows its output). The parameters shown are the top-level
# assignments of the parameter cells of SGD_jax_CNN.py / SGD_jax.py, read from the script itself; the changed ones are
# given to SGD_batch.py as name=value (it replaces these assignments before running the script).
import ast
import re
import subprocess
from pathlib import Path
from .repo import REPO, PYTHON

# settings of the last runs on real data (queues of 2026-12-01 / 12-03), proposed as starting values
CNN_NET = '/mnt/d/AMAURY/cnn_training/first_guess_net_jax_2026-11-16_Jplanes.pt'
RECOMMENDED = {'middle_plane': '1.0', 'lambda_emission': '620', 'loss2': 'huber', 'registration_z': 'None',
               'cnn_checkpoint': repr(CNN_NET)}
# cells whose top-level assignments are the parameters (headers of SGD_jax_CNN.py / SGD_jax.py)
PARAMETER_CELLS = ('PARAMETERS TO BE DEFINED', 'defining useful variables', 'calibration data', 'SGD PARANETERS TO DEFINE',
                   'SGD PARAMETERS TO DEFINE')
NOT_PARAMETERS = {'look_up_folder', 'save_folder', 'path', 'd', 'J_dichroic', 'zern_fitted', 'photon_scale'}


def script(cnn=True):
    return REPO / ('SGD_jax_CNN.py' if cnn else 'SGD_jax.py')


def parameters(cnn=True):
    """[(name, value as written in the script, comment)] of the simple top-level assignments of the parameter cells
    (numbers, strings, booleans, None, lists, jax.device_put(<number>)); the last assignment of a name wins"""
    src = script(cnn).read_text(encoding='utf-8')
    cells = re.split(r'^# ?%%', src, flags=re.M)
    out = {}
    for cell in cells:
        header, _, body = cell.partition('\n')  # the rest of the '#%%' line is the title of the cell
        if not any(h in header for h in PARAMETER_CELLS):
            continue
        lines = body.split('\n')
        try:
            tree = ast.parse(body)
        except SyntaxError:
            continue
        for node in tree.body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                continue
            name = node.targets[0].id
            if name in NOT_PARAMETERS:
                continue
            v = node.value
            if (isinstance(v, ast.Call) and ast.unparse(v.func) == 'jax.device_put' and len(v.args) == 1):
                v = v.args[0]
            try:
                ast.literal_eval(v)
            except ValueError:
                if not (isinstance(v, ast.BinOp) and all(isinstance(n, (ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop))
                                                         for n in ast.walk(v))):
                    continue
            line = lines[node.lineno - 1]
            comment = line.split('#', 1)[1].strip() if '#' in line[node.end_col_offset:] else ''
            out[name] = (ast.unparse(v), comment)
    return [(k, v, c) for k, (v, c) in out.items()]


def command(data_folder, overrides, cnn=True, post_process=True, figures=False):
    """argument list of SGD_batch.py run (overrides: {name: value text})"""
    args = [PYTHON, '-u', str(REPO / 'SGD_batch.py'), 'run', str(data_folder)]
    args += [f'{k}={v}' for k, v in overrides.items()]
    if not figures:
        args.append('--no-figures')
    if post_process:
        args.append('--post-process')
    if cnn:
        args.append('--cnn')
    return args


def check_value(value):
    """SGD_batch.py splits the arguments on spaces: no space inside a value"""
    return ' ' not in value.strip()


def gpu_busy():
    """processes on the GPU (nvidia-smi), [] if none or no nvidia-smi"""
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20).stdout
        return [l for l in out.strip().split('\n') if l.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return []


def newest_npz_folder(data_folder):
    folders = sorted(Path(data_folder).glob('NPZ_*'), key=lambda p: p.stat().st_mtime)
    return folders[-1] if folders else None


def n_npz(folder):
    return len([f for f in Path(folder).glob('*.npz') if f.stem.isdigit()]) if folder else 0


def n_candidates(data_folder):
    """number of pre-localisations of the csv read by the fit (the only csv of reconstruction/)"""
    csvs = list((Path(data_folder) / 'reconstruction').glob('*.csv'))
    if len(csvs) != 1:
        return None, csvs
    with open(csvs[0], encoding='utf-8', errors='replace') as fh:
        return sum(1 for _ in fh) - 1, csvs
