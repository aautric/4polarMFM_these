# texts of the small '?' buttons of the windows (shown when the '?' is clicked, and as a tooltip): one entry per
# button, grouped by tab. Edit here to change a help text.

HELP = {
    # ------------------------------------------------------------------ 1 Calibration
    'cal_beads': (
        'Bead z-stacks used for the calibration (beads on a coverslip, stage moved in 100 nm steps).\n'
        'Several files can be added: their beads are pooled for the homographies, and the delta z between the planes is '
        'the mean of the files.'),
    'cal_drop': (
        'Number of first frames left out of each bead stack.\n'
        '0 = what calibration() of reconstruction_functions.py does.\n'
        'In the bead stacks of 2026-11-04, frame 0 was taken before the stage moved to the start of the stack: this '
        'gives a wrong delta z for that file (-940 nm instead of +357 nm). Use 1 for such stacks. The delta z per file '
        'plotted after "2. Compute" shows a bad file at once.'),
    'cal_load': (
        'Reads the bead stacks and the lamp file, and finds the borders of the 6 channels on the first lamp frame '
        '(detect_plateau_0/1).\n'
        'Check that the 6 boxes drawn on the lamp image surround the 6 channels. Then the maximum projection of the '
        'reference channel of each bead stack is shown, to click the beads.'),
    'cal_clicks': (
        'Left click on a bead: adds it. Right click: removes the nearest one.\n'
        'Choose isolated beads, spread over the whole field, in each file (the combo box above changes the file).\n'
        'Each bead is then fitted in the 6 channels; a bead not found in one channel is left out (said in the log).'),
    'cal_clear': 'Removes all the beads clicked on the file shown.',
    'cal_compute': (
        'Computes the calibration from the clicked beads, as calibration() of the script:\n'
        '- delta z between the planes, for each file (delta_z), and their mean;\n'
        '- positions of the beads at the same stage z in the 6 channels;\n'
        '- homography of each channel onto the reference channel (RANSAC, 1 px);\n'
        '- normalisation of the channels from the lamp (find_normalization).\n'
        'Plots: residuals of the homographies (nm) and delta z per file. Nothing is written.'),
    'cal_registration': (
        'After saving calibration.npz, measures how the 3 planes still shift with respect to each other as a function '
        'of z (measure_registration_z: the bead stacks are reconstructed). Writes registration_z.npz / .png next to '
        'calibration.npz. The fit can use it (parameter registration_z). Takes several minutes.'),
    'cal_save': (
        'Writes calibration.npz (same keys as the script: X, Y, vecteurs, normalisation, deltaz, M_0..M_5) in the '
        'folder above. An existing calibration.npz is never overwritten: choose another folder.'),
    'cal_check': (
        'Overlay of the 6 channels of a file (maximum projection) once warped with a calibration: each channel in '
        'magenta on the reference channel in green. White = good overlap; magenta and green side by side = shift.\n'
        'Works with any calibration.npz and any raw ome.tif. Nothing is written.'),

    # ------------------------------------------------------------------ 2 Reconstruction
    'rec_count': 'Reads the number of frames of each raw file (image_Pos0*.ome.tif) of the RAW_DATA folder.',
    'rec_preview': (
        'Reconstructs one raw frame, without writing anything: raw image with the 6 channel boxes, and the 6 '
        'reconstructed channels (rows = polarisation x / y, columns = planes 0, 1, 2).\n'
        'Use it to check the calibration on the data before the full run.'),
    'rec_copy': (
        'Copies calibration.npz (and registration_z.npz / .png if present) into <RAW_DATA>/calibr/, where the '
        'pre-localisation and the fit look for the calibration of the data set. A file already there is not '
        'overwritten.'),
    'rec_run': (
        'Reconstructs all the frames: <RAW_DATA>/reconstruction/<n>.tif (6 channels per frame), with '
        'calibration_used.txt (path + fingerprint of the calibration) and dark_variance.txt.\n'
        'Same computation as reconstruction_stack() of reconstruction_functions.py.\n'
        'Refuses to start if reconstruction/ exists already (nothing is overwritten).'),
    'rec_stop': (
        'Stops after the frame being written. The reconstruction/ folder is then incomplete (no dark_variance.txt): '
        'rename or remove it before a new run.'),
    'rec_show': 'Shows a reconstructed frame of <RAW_DATA>/reconstruction/ (the slider moves through the frames).',

    # ------------------------------------------------------------------ 3 Pre-localisation
    'pre_defaults': 'Puts back the values of reconstruction_preloc.py in all the parameters (the tooltip of each one says what it is).',
    'pre_anchors': (
        'Frames where the threshold of the new pre-localisation is set; between two anchors the threshold is linear '
        'in the frame number (it follows the bleaching of the background).'),
    'pre_suggest': (
        'Measures the noise of the summed image at the anchor frames and proposes threshold = K x noise. Writes '
        'reconstruction/preloc_sum_thresholds.txt and preloc_sum_anchors.png (detections at the anchors), and fills the '
        'table. The values can then be edited by hand.'),
    'pre_rows': '+ row: adds an empty row to the table. - row: removes the selected row.',
    'pre_save': (
        'Writes the table to reconstruction/preloc_sum_thresholds.txt (replaces the file). The Run button also does it.'),
    'pre_preview': (
        'Pre-localisation of one frame, without writing anything:\n'
        '- new (green circles): on the residual of the sum of the 6 channels, with the threshold of the table at that '
        'frame;\n'
        '- old (red +): islands above vmin on the image.\n'
        'The old preview is without the mask of the fixed objects, which is made during the run.'),
    'pre_run': (
        'Full pre-localisation, as reconstruction_preloc.py: old pre-loc (vmin tuned automatically, preloc_vmin.txt), '
        'new pre-loc with the thresholds of the table (or the suggested ones), and the combined list '
        'reconstruction/pre_loc_deltaz_<dz>.csv.\n'
        'The fit reads the ONLY csv of reconstruction/: earlier csv are moved to reconstruction/preloc_previous/.'),
    'pre_counts': 'Plots the number of pre-localisations per frame of the csv in reconstruction/.',

    # ------------------------------------------------------------------ 4 Fit
    'fit_cnn': (
        'Checked: SGD_jax_CNN.py (start from the CNN first guess, then fit of each PSF), the method of the recent '
        'real-data runs.\n'
        'Unchecked: SGD_jax.py (SGD only).\n'
        'The table of parameters changes with the script.'),
    'fit_pp': 'At the end of the fit, writes the fit csv from the npz files (post_process_SGD.py), as tab 5 step 1.',
    'fit_figures': 'Saves the png figures that the script draws during the fit (slower; off by default).',
    'fit_start': (
        'Starts SGD_batch.py run on the RAW_DATA folder, as a separate process (the window stays usable; the output '
        'goes to the log panel and to the log file).\n'
        'Only the parameters with a "value for this run" are changed; the others keep the value of the script.\n'
        'Needs the GPU (jax): not possible on Windows. Several hours.'),
    'fit_stop': (
        'Kills the fit. The npz files already written are kept; "SGD_batch.py resume" can continue the run from them.'),
    'fit_table': (
        'Parameters read from the script itself (simple top-level assignments).\n'
        '"value for this run": python literal or expression, no space (e.g. 620, \'huber\', None, [0,1]).\n'
        'Recommended values: those of the last real-data runs (yellow). Clear the changes: script values only.'),

    # ------------------------------------------------------------------ 5 Post-processing
    'pp_csv': (
        'Reads the npz files of the fit and writes the fit csv (post_process_SGD.py, one row per localisation, the '
        'config of the run on top). Separate process. Refuses if the csv exists.'),
    'pp_drift': (
        'drift_link.py on the fit csv:\n'
        '- only the localisations with deviance < the cut and N > 200 are kept;\n'
        '- drift correction by cross-correlation of blocks of frames (frames per block), in x, y and z if checked;\n'
        '- linking of the localisations of the same molecule in consecutive frames.\n'
        'Writes _drift.csv, _drift_linked.csv, .png and .txt next to the csv; refuses if they exist.'),
    'pp_overview': (
        'Summary figure of data_overview.py (map coloured by rho, z and delta histograms, polar eta histogram) for the '
        'csv; filters 50 < delta < 150, N > 600, deviance < 2. Saved to the png path above.'),
    'pp_open': 'Loads this csv in tab 6 Analysis.',

    # ------------------------------------------------------------------ 6 Analysis
    'an_load': 'Reads the csv (fit_*.csv, *_drift.csv or *_drift_linked.csv) and the config of the run in its header.',
    'an_draw': (
        'Applies the filters (empty field = no cut) and draws: map coloured by the chosen quantity, z and delta '
        'histograms, polar histogram of eta. Point size: empty = automatic (as data_overview.py).'),
    'an_save_fig': 'Saves the figure shown (png or pdf).',
    'an_save_csv': (
        'Writes the localisations that pass the filters to a new csv (the filters in a comment line on top). The input '
        'csv cannot be overwritten.'),
}
