# core of the 6DpolMFM software: the computations, without any window. Each module calls the functions of the scripts
# of the repository (reconstruction_functions.py, reconstruction_preloc.py, SGD_batch.py, data_overview.py), which are
# imported unchanged (repo.py); only the steps that open tk dialogs in the scripts are written again here, with the
# same computations and explicit arguments.
