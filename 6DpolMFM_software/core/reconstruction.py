# reconstruction of the raw frames into the 6 registered channels: the loop of reconstruction_stack() of
# reconstruction_functions.py (same operations, same output files: reconstruction/<n>.tif, calibration_used.txt,
# dark_variance.txt), with the files, the calibration and the output folder as arguments instead of tk dialogs, a
# progress callback and a stop flag. The raw files are only read.
import re
import shutil
from pathlib import Path
import numpy as np
import tifffile
from .repo import rj
from . import calibration as calib_mod

ORDER = [0, 3, 1, 4, 2, 5]  # order of the channels in the reconstructed frames (plane 0 x/y, plane 1 x/y, plane 2 x/y)


def raw_files(raw_dir):
    """image_Pos0.ome.tif, image_Pos0_1.ome.tif, ... in this order (as reconstruction_preloc.py)"""
    files = Path(raw_dir).glob('image_Pos0*.ome.tif')
    return sorted(files, key=lambda p: int(m.group(1)) if (m := re.search(r'_(\d+)\.ome\.tif$', p.name)) else 0)


def n_frames(files):
    n = []
    for f in files:
        with tifffile.TiffFile(f) as tif:
            n.append(len(tif.pages))
    return n


def read_raw_frame(files, counts, index):
    """raw frame number index (0 = first frame of the first file) and its file"""
    for f, n in zip(files, counts):
        if index < n:
            with tifffile.TiffFile(f) as tif:
                return tif.pages[index].asarray(), f
        index -= n
    raise IndexError('frame out of the data')


def reconstruct_frame(raw_frame, baseline, cal):
    """one frame as in reconstruction_stack: (raw - baseline) cut in 6 channels, warped, normalised, ORDER"""
    import cv2
    deformation, X, Y, vecteurs, normalisation = cal[:5]
    r = rj()
    canaux = r.subcanals(raw_frame.astype(np.float32) - baseline, X, Y, vecteurs)
    canaux_corriges = [cv2.warpPerspective(canaux[i], deformation[i], canaux[i].shape[:2][::-1], flags=cv2.INTER_CUBIC)
                       for i in range(6)]
    canaux_normalises = [canaux_corriges[i]/normalisation[i] for i in range(6)]
    return np.stack([canaux_normalises[0], canaux_normalises[3], canaux_normalises[1], canaux_normalises[4],
                     canaux_normalises[2], canaux_normalises[5]], axis=0)


def copy_calibration(calib_path, raw_dir, log=print):
    """copy of the calibration (and its registration_z / figures) into <RAW_DATA>/calibr/, as reconstruction_preloc.py:
    the later steps read the calibration of the data set there. A file already there is not overwritten"""
    calib_path, dest = Path(calib_path), Path(raw_dir) / 'calibr'
    dest.mkdir(exist_ok=True)
    for name in ('calibration.npz', 'registration_z.npz', 'registration_z.png', 'calibration_beads.png'):
        src = calib_path.parent / name
        if src.exists() and src.resolve() != (dest / name).resolve():
            if (dest / name).exists():
                log(f'{dest / name} exists already: not overwritten')
            else:
                shutil.copy2(src, dest / name)
                log(f'copied {src} -> {dest / name}')


def reconstruct(files, calib_path, output_dir, progress=None, stop=None, log=print):
    """reconstruction_stack() with arguments. files: raw ome.tif in their order; output_dir must not exist.
    progress(done, total) is called every 100 frames; stop() -> True stops after the current frame (the frames written
    stay, dark_variance.txt is then not written). Returns the number of frames written"""
    r = rj()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'{output_dir} exists already: not overwritten')
    cal = calib_mod.load(calib_path)
    deformation, X, Y, vecteurs, normalisation, deltaz = cal
    total = sum(n_frames(files))
    output_dir.mkdir(parents=True)
    # calibration of this reconstruction (path and sha256), as reconstruction_stack
    (output_dir / 'calibration_used.txt').write_text(f'{calib_path}\n{r.calibration_fingerprint(calib_path)}\n')
    count = 0
    dark_variances = []
    channel_shape = None
    for input_file in files:
        log(f'input file: {input_file}')
        baseline = r.baseline_of_file(input_file)
        log(f'baseline removed: {baseline} ADU')
        with tifffile.TiffFile(input_file) as tif:
            n = len(tif.pages)
            middle = np.stack([tif.pages[i].asarray() for i in range(max(0, n//2 - 50), min(n, n//2 + 50))])
            dark_variances.append(r.dark_variance(middle))
            channel_shape = r.subcanals(middle[0], X, Y, vecteurs)[0].shape
            for ii in range(n):
                if stop is not None and stop():
                    log(f'stopped after {count} frames: {output_dir} is incomplete (no dark_variance.txt)')
                    return count
                data_corr = reconstruct_frame(tif.pages[ii].asarray(), baseline, cal)
                tifffile.imwrite(output_dir / f'{count}.tif', data_corr)
                count += 1
                if progress is not None and count % 100 == 0:
                    progress(count, total)
    factor = r.interpolation_factor(deformation, channel_shape)
    v_channels = np.mean(dark_variances)*factor[ORDER]/np.asarray(normalisation)[ORDER]**2
    np.savetxt(output_dir / 'dark_variance.txt', v_channels.reshape(1, 6), fmt='%.4f',
               header='variance without light (ADU^2) of the 6 channels of the reconstructed frames: read noise + clock '
                      'induced charge of the raw dark rows x interpolation factor / normalisation^2')
    log('variance without light of the channels (ADU^2): ' + ', '.join(f'{v:.1f}' for v in v_channels))
    if progress is not None:
        progress(count, total)
    log(f'{count} reconstructed frames in {output_dir}')
    return count


def reconstructed_frames(rec_dir):
    """numbers of the frames of a reconstruction folder, sorted"""
    return sorted(int(p.stem) for p in Path(rec_dir).glob('*.tif') if p.stem.isdigit())
