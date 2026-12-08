# access to the scripts of the repository (the folder above 6DpolMFM_software), imported unchanged
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PYTHON = sys.executable  # python of the environment that runs the software (env_linux): also used for the subprocesses


def _agg():
    # the scripts choose their matplotlib backend at import (reconstruction_functions.py: TkAgg + plt.ion()). The
    # software draws in its own Qt canvases (matplotlib.figure.Figure, no pyplot window), so pyplot is set back to Agg:
    # a pyplot figure of a script is never shown, only saved
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    plt.ioff()


def _import(name):
    # reconstruction_functions.py calls matplotlib.use('TkAgg') at import, which matplotlib refuses while the Qt
    # window runs: that call is ignored during the import (the module is not changed; its pyplot windows are not used)
    import importlib
    import matplotlib
    use = matplotlib.use
    matplotlib.use = lambda *a, **k: None
    try:
        module = importlib.import_module(name)
    finally:
        matplotlib.use = use
    _agg()
    return module


def rj():
    """reconstruction_functions.py"""
    return _import('reconstruction_functions')


def rp():
    """reconstruction_preloc.py (imports reconstruction_functions.py)"""
    return _import('reconstruction_preloc')


def data_overview():
    """data_overview.py"""
    import data_overview as d
    _agg()
    return d
