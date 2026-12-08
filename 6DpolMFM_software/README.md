# 6DpolMFM software

Windows for the processing of the 4polar MFM data, one tab per step:
calibration → reconstruction → pre-localisation → fit → post-processing → analysis.

The software sits on top of the scripts of this repository. It imports them without changing them.
- **Same computations as the scripts.** Only the steps that open tk dialogs (`calibration()` and
  `reconstruction_stack()` of `reconstruction_functions.py`) are written again in `core/`, with the same operations
  and with explicit arguments.
- **Checked against the scripts** (2026-12-07, data `2026_11_19_RPE1_actin_mEOS`):
  - the reconstructed frames, `calibration_used.txt` and `dark_variance.txt` are identical to the ones of the script;
  - the new pre-localisation of the preview gives the same detections as the run.
- **Raw data are only read.** Nothing is overwritten: when an output exists, the window stops and says so.

## Start

```
/home/amaury/exit/envs/env_linux/bin/python 6DpolMFM_software/main.py
```

Python environments (conda, from the root of the repository):
- **Linux / WSL, all the tabs:** `conda env create -f 6DpolMFM_software/environment_linux.yml`. The fit needs an
  NVIDIA GPU (jax with CUDA 12). `env_linux` of the analysis PC works too.
- **Windows, all the tabs except the fit:** `conda env create -f 6DpolMFM_software/environment_windows.yml`, then
  `python 6DpolMFM_software\main.py`. The fit needs jax on the GPU, which runs only on Linux / WSL; Start in the Fit
  tab says so.

On WSL the window opens through WSLg, with the Wayland plugin of Qt. The X11 (xcb) plugins need system libraries that
are not installed; `main.py` chooses Wayland when `WAYLAND_DISPLAY` is set.

Each button that needs an explanation has a small **?** next to it: hover for a tooltip, click for the full text.
The texts are in `gui/help_texts.py`.

## The tabs

| Tab | What it does | Code used |
|---|---|---|
| 1 Calibration | Choose the bead z-stacks and the lamp file, and check the 6 channels detected. Click the beads (left click to add, right click to remove), then compute: δz per file, residuals of the homographies, normalisation. Save `calibration.npz` (and `registration_z.npz` if asked). Overlay of the 6 channels of any file with a calibration. | `reconstruction_functions.py` (`detect_plateau_*`, `fit_one_image`, `delta_z`, `beads_location_same_z`, `find_normalization`, `measure_registration_z`), sequence of `calibration()` in `core/calibration.py` |
| 2 Reconstruction | RAW_DATA folder and calibration; preview of one raw frame (channel boxes + 6 reconstructed channels); run with progress and Stop; viewer of the reconstructed frames | loop of `reconstruction_stack()` in `core/reconstruction.py` |
| 3 Pre-localisation | Parameters of `reconstruction_preloc.py`; thresholds of the new pre-loc per anchor frame (suggested K × noise, editable); preview of one frame (new = green, old = red); run (old + new + combined list); pre-localisations per frame | `reconstruction_preloc.py` (`preloc_old`, `preloc_sum_*`, `combine`) |
| 4 Fit | Table of the parameters of `SGD_jax_CNN.py` (or `SGD_jax.py`), read from the script; only the changed ones are passed. The recommended values of the last real-data runs are filled in. Started as a separate process, with a log file, npz count and Stop | `SGD_batch.py run [--cnn] [--post-process]` |
| 5 Post-processing | NPZ folder → fit csv; drift correction + linking (block size, deviance cut, z drift); summary figure | `SGD_batch.run_post_process` (`post_process_SGD.py`), `core/drift_link.py`, `data_overview.py` |
| 6 Analysis | Any localisation csv: filters (δ, N, deviance, z), map coloured by ρ / η / z / δ / N / frame, z and δ histograms, polar η histogram; export of the figure and of the filtered csv | drawings of `data_overview.py` in `core/analysis.py` |

The tabs pass the data set to each other: a RAW_DATA folder chosen in tab 2 appears in tabs 3 and 4, the NPZ folder
of a finished fit in tab 5, and the csv of tab 5 in tab 6.

## Points to know
- **Calibration, "first frames left out":** 0 = `calibration()` of the script. In the bead stacks of 2026-11-04,
  frame 0 was taken before the stage moved, which gives a wrong δz for that file. That calibration used 1
  (`DROP_FIRST` of `calibration_headless.py`). Check the δz per file in the figure.
- **The fit reads the only csv of `reconstruction/`.** The pre-localisation moves the earlier lists to
  `reconstruction/preloc_previous/`, as `reconstruction_preloc.py` does.
- **The fit starts after `last_frame_processed` (2000 in the script).** This is why the csv start at frame 2001.
- **`core/drift_link.py`** is a copy of `D:\AMAURY\DATA\1_nuclei\claude_scripts\drift_link.py`. Only the path of
  `analyse_SGD.py` changed: it now points to the one of this repository.
- **Only one computation at a time inside the window.** The fit and the post-processing are separate processes.

## Files
- `main.py`: launcher.
- `core/`: computations, no window (`repo.py` imports the scripts of the repository).
- `gui/`: `main_window.py` (tabs, log, data shared between the tabs), `widgets.py`, one `tab_*.py` per step,
  `help_texts.py` (texts of the ? buttons).
- `environment_linux.yml`, `environment_windows.yml`: conda environments.

## Later
- Job runner and queue (several data sets, one GPU job at a time).
- Faster display of large maps (pyqtgraph).
