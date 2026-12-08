# calibration of the 6 channels (geometry, delta z between the planes, normalisation): the steps of calibration() of
# reconstruction_functions.py, which asks for the files and the beads with tk dialogs and plt.ginput. Here the files and
# the clicked beads are arguments; every computation is a call to the same functions, in the same order, so that the
# calibration.npz is the one the script would write with the same files and the same clicks.
from pathlib import Path
import numpy as np
from .repo import rj


def load_stack(path, drop_first=0):
    """raw ome.tif (frames, 512, 512), as extract_raw_ome. drop_first: first frames left out (DROP_FIRST of
    calibration_headless.py: in the bead stacks of 2026-11-04 frame 0 was taken before the stage moved to the start of
    the stack, which gives a wrong delta z for that file). 0 = calibration() of reconstruction_functions.py"""
    data = rj().extract_raw_ome(str(path))
    if data is None:
        raise IOError(f'{path} could not be read')
    if data.shape[1:] != (512, 512):  # as calibration(): parts of the code assume 512 x 512 images
        raise ValueError(f'{path}: unexpected size {data.shape[1:]}, expected (512, 512)')
    return data[drop_first:]


def detect_channels(lamp_frame):
    """borders of the channels (X, Y) on the first frame of the lamp file, and the approximate vectors from the
    reference channel (1) to the others, from the borders (as calibration())"""
    r = rj()
    X = r.detect_plateau_0(lamp_frame)
    Y = r.detect_plateau_1(lamp_frame)
    v0 = [X[0]-X[2], 0]
    v1 = [0, 0]
    v2 = [X[4]-X[2], 0]
    v3 = [X[0]-X[2], Y[2]-Y[0]]
    v4 = [0, Y[2]-Y[0]]
    v5 = [X[4]-X[2], Y[2]-Y[0]]
    return X, Y, [v0, v1, v2, v3, v4, v5]


def channel_boxes(X, Y, vecteurs):
    """rectangles (x0, y0, width, height) of the 6 channels in the raw image, as cut by subcanals"""
    boxes = []
    for v in vecteurs:
        x0 = X[2] + int(round(v[0])); y0 = Y[0] + int(round(v[1]))
        boxes.append((x0, y0, X[3] - X[2], Y[1] - Y[0]))
    return boxes


def reference_view(data_beads, X, Y):
    """maximum projection of the z-stack and its part shown for the selection of the beads (reference channel, as
    select_points_subimage(max, X[2], X[3], Y[0], Y[1]))"""
    max_beads = np.max(data_beads, axis=0)
    return max_beads, max_beads[Y[0]:Y[1], X[2]:X[3]]


def locate_beads(data_beads, X, Y, vecteurs, clicks):
    """beads_location() with the clicks given: clicks (N, 2) = (x, y) in the image of reference_view (sub-image of
    the reference channel). Returns the positions of the beads in the 6 channels and their number"""
    r = rj()
    max_beads = np.max(data_beads, axis=0)
    canaux = r.subcanals(max_beads, X, Y, vecteurs)
    points = np.array([(x + X[2], y + Y[0]) for x, y in clicks])  # as select_points_subimage
    coord_beads_approx = points - [X[0], Y[0]] + vecteurs[0]
    m, n = canaux[0].shape
    P_list = [r.fit_one_image(canal, coord_beads_approx, n, m) for canal in canaux]
    coord_beads_loc = [np.array(p_list[:, 1:3].astype(np.float64)) for p_list in P_list]
    ok = np.all([np.all(np.isfinite(c), axis=1) for c in coord_beads_loc], axis=0)  # beads fitted in the 6 channels
    left_out = int((~ok).sum())
    coord_beads_loc = [c[ok] for c in coord_beads_loc]
    return coord_beads_loc, int(ok.sum()), left_out


def compute(bead_files, data_beads, lamp, X, Y, vecteurs, clicks, log=print):
    """the rest of calibration() once the beads are clicked: delta z per file, positions at the same stage z,
    normalisation (lamp), homographies (RANSAC). data_beads: list of stacks (bead_files order), lamp: lamp stack,
    clicks: list of (N, 2) clicks per file. Returns a dict with everything save() needs and the checks"""
    import cv2
    r = rj()
    all_locs, Deltaz, per_file = [], [], []
    for f, data, c in zip(bead_files, data_beads, clicks):
        loc, nb_billes, left_out = locate_beads(data, X, Y, vecteurs, c)
        if left_out:
            log(f'{Path(f).name}: {left_out} bead(s) not fitted in all the channels, left out')
        if nb_billes == 0:
            raise ValueError(f'{Path(f).name}: no bead fitted in the 6 channels')
        all_locs.append(loc)
        dz = r.delta_z(data, X, Y, vecteurs, nb_billes, loc)
        Deltaz.append(dz)
        per_file.append((Path(f).name, nb_billes, float(dz)))
        log(f'{Path(f).name}: {nb_billes} beads, delta z {dz:.1f} nm')
    deltaz = np.mean(np.array(Deltaz))
    log(f'delta z (mean of the files) = {deltaz:.1f} nm')
    # positions of the beads at the SAME stage z in the 6 channels (frames around the focus of the middle plane)
    all_locs = [r.beads_location_same_z(data, X, Y, vecteurs, loc) for data, loc in zip(data_beads, all_locs)]
    coord_par_canal = [np.concatenate([all_locs[f][i] for f in range(len(bead_files))], axis=0) for i in range(6)]
    ok = np.all([np.all(np.isfinite(c), axis=1) for c in coord_par_canal], axis=0)
    coord_par_canal = [c[ok] for c in coord_par_canal]
    normalisation = r.find_normalization(lamp, X, Y, vecteurs)  # prints the normalisation
    deformation, residuals, inliers_n = [], [], []
    for i in range(6):
        H, inliers = cv2.findHomography(coord_par_canal[i], coord_par_canal[1], method=cv2.RANSAC, ransacReprojThreshold=1.)
        deformation.append(H)
        moved = cv2.perspectiveTransform(coord_par_canal[i][None].astype(np.float64), H)[0]
        res = np.linalg.norm(moved - coord_par_canal[1], axis=1)*120
        residuals.append(res); inliers_n.append((int(inliers.sum()), len(inliers)))
        log(f'channel {i}: {int(inliers.sum())}/{len(inliers)} beads kept, residual median {np.median(res):.1f} nm, max {res.max():.1f} nm')
    return dict(deformation=deformation, X=X, Y=Y, vecteurs=vecteurs, normalisation=normalisation, deltaz=deltaz,
                per_file=per_file, coord_par_canal=coord_par_canal, residuals=residuals, inliers=inliers_n,
                bead_files=[str(f) for f in bead_files])


def default_output_folder(bead_files):
    """folder where calibration() saves calibration.npz: 4 levels above the first bead file"""
    return Path(bead_files[0]).parents[4]


def save(result, folder, registration_z=False, drop_first=0, log=print):
    """calibration.npz as save_calibration (same keys), in folder; then registration_z.npz / .png next to it if asked
    (measure_registration_z, as calibration() does; it reads the bead stacks itself: the same first frames are left
    out, as calibration_headless.py). An existing calibration.npz is never overwritten"""
    folder = Path(folder)
    path = folder / 'calibration.npz'
    if path.exists():
        raise FileExistsError(f'{path} exists already: not overwritten (choose another folder)')
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=result['X'], Y=result['Y'], vecteurs=result['vecteurs'], normalisation=result['normalisation'],
             deltaz=result['deltaz'], **{f'M_{i}': result['deformation'][i] for i in range(len(result['deformation']))})
    log(f'calibration saved: {path}')
    if registration_z:
        log('registration vs z (measure_registration_z): reconstruction of the bead stacks, can take several minutes')
        r = rj()
        extract = r.extract_raw_ome
        if drop_first:  # as calibration_headless.py: the reading function of the module is wrapped during the call
            r.extract_raw_ome = lambda f, *a, **k: (lambda d: None if d is None else d[drop_first:])(extract(f, *a, **k))
        try:
            r.measure_registration_z(str(path), result['bead_files'])
        finally:
            r.extract_raw_ome = extract
        log(f'registration_z.npz / .png saved in {folder}')
    return path


def load(path):
    """calibration.npz -> deformation, X, Y, vecteurs, normalisation, deltaz (as load_calibration, without dialog)"""
    cal = np.load(path, allow_pickle=True)
    X, Y, vecteurs, normalisation, deltaz = cal['X'], cal['Y'], cal['vecteurs'].tolist(), cal['normalisation'], cal['deltaz']
    n = len([k for k in cal.files if k.startswith('M_')])
    deformation = [cal[f'M_{i}'] for i in range(n)]
    return deformation, X, Y, vecteurs, normalisation, deltaz


def warped_channels(image, cal):
    """the 6 channels of a raw image cut and warped with a calibration (subcanals + warpPerspective), for the check of
    the overlay; channel order 0..5 of the calibration"""
    import cv2
    deformation, X, Y, vecteurs = cal[:4]
    canaux = rj().subcanals(np.asarray(image, dtype=np.float32), X, Y, vecteurs)
    return [cv2.warpPerspective(canaux[i], deformation[i], canaux[i].shape[:2][::-1], flags=cv2.INTER_CUBIC) for i in range(6)]
