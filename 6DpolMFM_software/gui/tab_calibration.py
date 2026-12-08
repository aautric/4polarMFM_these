# 1 Calibration: bead z-stacks + white lamp -> calibration.npz (as calibration() of reconstruction_functions.py), with
# the beads clicked in the window instead of plt.ginput, and a check of the overlay of the 6 channels
from pathlib import Path
import numpy as np
from PyQt5 import QtCore, QtWidgets
from matplotlib.colors import LogNorm
from .main_window import Tab
from .widgets import MplCanvas, PathEdit, Worker, error, message, HelpButton, with_help, DATA_START
from core import calibration as cal

TIF = 'OME tif (*.ome.tif *.tif);;All files (*)'


class CalibrationTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.stacks, self.lamp, self.channels, self.result = {}, None, None, None
        self.clicks = {}  # bead file -> list of (x, y) in the reference view
        self.mode = None  # 'beads' when the clicks are recorded
        # files
        g = self.group('Files')
        g.addWidget(QtWidgets.QLabel('Bead z-stacks (100 nm steps):'))
        self.bead_list = QtWidgets.QListWidget(); self.bead_list.setMinimumHeight(90)
        g.addWidget(self.bead_list)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Add...'); b.clicked.connect(self.add_beads); row.addWidget(b)
        b = QtWidgets.QPushButton('Remove'); b.clicked.connect(self.remove_bead); row.addWidget(b)
        row.addWidget(HelpButton('cal_beads'))
        g.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('first frames of each bead stack left out'))
        self.drop_spin = QtWidgets.QSpinBox(); self.drop_spin.setRange(0, 50); row.addWidget(self.drop_spin)
        row.addWidget(HelpButton('cal_drop'))
        self.drop_spin.setToolTip('0 = calibration() of the script. 2026-11-04: 1 (frame 0 taken before the stage moved, '
                                  'wrong delta z for that file)')
        g.addLayout(row)
        g.addWidget(QtWidgets.QLabel('White lamp file (no polariser):'))
        self.lamp_edit = PathEdit('file', TIF); g.addWidget(self.lamp_edit)
        b = QtWidgets.QPushButton('1. Load the files and detect the channels'); b.clicked.connect(self.load_files)
        g.addWidget(with_help(b, 'cal_load'))
        # beads
        g = self.group('Beads (reference channel, log scale)')
        self.bead_combo = QtWidgets.QComboBox(); self.bead_combo.currentIndexChanged.connect(self.show_bead_view)
        g.addWidget(self.bead_combo)
        g.addWidget(QtWidgets.QLabel('Left click: add a bead, right click: remove the nearest.\n'
                                     'Click isolated beads spread over the field, in each file.'))
        self.click_label = QtWidgets.QLabel('0 beads'); g.addWidget(with_help(self.click_label, 'cal_clicks'))
        b = QtWidgets.QPushButton('Clear the beads of this file'); b.clicked.connect(self.clear_clicks); g.addWidget(with_help(b, 'cal_clear'))
        b = QtWidgets.QPushButton('2. Compute the calibration'); b.clicked.connect(self.compute); g.addWidget(with_help(b, 'cal_compute'))
        self.result_label = QtWidgets.QLabel(''); self.result_label.setWordWrap(True); g.addWidget(self.result_label)
        # save
        g = self.group('Save')
        g.addWidget(QtWidgets.QLabel('Folder of calibration.npz (default: as the script, 4 levels above the first bead file):'))
        self.out_edit = PathEdit('dir'); g.addWidget(self.out_edit)
        self.reg_check = QtWidgets.QCheckBox('also measure registration_z (slow)'); self.reg_check.setChecked(True)
        g.addWidget(with_help(self.reg_check, 'cal_registration'))
        b = QtWidgets.QPushButton('3. Save calibration.npz'); b.clicked.connect(self.save); g.addWidget(with_help(b, 'cal_save'))
        # check
        g = self.group('Check a calibration (overlay of the channels)')
        g.addWidget(QtWidgets.QLabel('calibration.npz:'))
        self.check_cal = PathEdit('file', 'Calibration (*.npz)'); g.addWidget(self.check_cal)
        g.addWidget(QtWidgets.QLabel('Bead (or any) ome.tif, maximum projection shown:'))
        self.check_file = PathEdit('file', TIF); g.addWidget(self.check_file)
        b = QtWidgets.QPushButton('Show the overlay'); b.clicked.connect(self.check); g.addWidget(with_help(b, 'cal_check'))
        self.controls_layout.addStretch()
        # display
        self.canvas = MplCanvas()
        self.display_layout.addWidget(self.canvas)
        self.canvas.canvas.mpl_connect('button_press_event', self.on_click)
        self.session.calibration.connect(lambda p: self.check_cal.setText(p) if not self.check_cal.text() else None)

    # ------------------------------------------------------------ files
    def add_beads(self):
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Bead z-stacks', DATA_START, TIF)
        for f in files:
            if not self.bead_list.findItems(f, QtCore.Qt.MatchExactly):
                self.bead_list.addItem(f)
        if files and not self.out_edit.text():
            try:
                self.out_edit.setText(str(cal.default_output_folder([self.bead_list.item(0).text()])))
            except IndexError:
                pass

    def remove_bead(self):
        for it in self.bead_list.selectedItems():
            self.clicks.pop(it.text(), None); self.stacks.pop(it.text(), None)
            self.bead_list.takeItem(self.bead_list.row(it))

    def bead_files(self):
        return [self.bead_list.item(i).text() for i in range(self.bead_list.count())]

    def load_files(self):
        files, lamp = self.bead_files(), self.lamp_edit.text()
        if not files or not lamp:
            error(self, 'Add at least one bead z-stack and the lamp file.'); return
        drop = self.drop_spin.value(); self.loaded_drop = drop

        def job(log):
            stacks = {}
            for f in files:
                log(f'reading {f}' + (f' (first {drop} frame(s) left out)' if drop else '')); stacks[f] = cal.load_stack(f, drop)
            log(f'reading {lamp}'); lamp_data = cal.load_stack(lamp)
            channels = cal.detect_channels(lamp_data[0])
            return stacks, lamp_data, channels

        def done(res):
            self.stacks, self.lamp, self.channels = res
            X, Y, vec = self.channels
            self.log(f'channels detected: X {list(map(int, X))}, Y {list(map(int, Y))}')
            self.bead_combo.blockSignals(True); self.bead_combo.clear()
            self.bead_combo.addItems([Path(f).name for f in files]); self.bead_combo.blockSignals(False)
            self.show_lamp()
        self.run_worker(Worker(job, with_log=True), done)

    def show_lamp(self):
        X, Y, vec = self.channels
        f = self.canvas.figure; f.clear(); ax = f.add_subplot(111)
        ax.imshow(self.lamp[0], cmap='gray')
        for i, (x0, y0, w, h) in enumerate(cal.channel_boxes(X, Y, vec)):
            ax.add_patch(__import__('matplotlib').patches.Rectangle((x0, y0), w, h, fill=False, ec='lime', lw=1.5))
            ax.text(x0 + 5, y0 + 15, f'channel {i}', color='lime', fontsize=10)
        ax.set_title('lamp, first frame: the 6 channels detected (check the boxes), then choose a bead file above')
        self.mode = None; self.canvas.draw()

    # ------------------------------------------------------------ beads
    def current_file(self):
        i = self.bead_combo.currentIndex()
        files = self.bead_files()
        return files[i] if 0 <= i < len(files) else None

    def show_bead_view(self):
        f = self.current_file()
        if f is None or f not in self.stacks or self.channels is None:
            return
        X, Y, vec = self.channels
        _, sub = cal.reference_view(self.stacks[f], X, Y)
        fig = self.canvas.figure; fig.clear(); ax = fig.add_subplot(111)
        ax.imshow(sub, cmap='gray', norm=LogNorm(vmin=max(sub.min(), 1), vmax=sub.max()))
        pts = np.array(self.clicks.get(f, [])).reshape(-1, 2)
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], 'o', mfc='none', mec='red', ms=12, mew=1.5)
            for k, (x, y) in enumerate(pts):
                ax.text(x + 4, y - 4, str(k + 1), color='red', fontsize=8)
        ax.set_title(f'{Path(f).name}: maximum projection, reference channel - click the beads')
        self.click_label.setText(f'{len(pts)} beads clicked in this file; '
                                 f'{sum(len(v) for v in self.clicks.values())} in all')
        self.mode = 'beads'; self.canvas.draw()

    def on_click(self, event):
        if self.mode != 'beads' or event.inaxes is None or self.canvas.toolbar.mode:
            return
        f = self.current_file()
        pts = self.clicks.setdefault(f, [])
        if event.button == 1:
            pts.append((event.xdata, event.ydata))
        elif event.button == 3 and pts:
            d = [np.hypot(x - event.xdata, y - event.ydata) for x, y in pts]
            pts.pop(int(np.argmin(d)))
        self.show_bead_view()

    def clear_clicks(self):
        f = self.current_file()
        if f:
            self.clicks[f] = []; self.show_bead_view()

    # ------------------------------------------------------------ compute / save
    def compute(self):
        files = self.bead_files()
        if self.channels is None or any(f not in self.stacks for f in files):
            error(self, 'Load the files first (button 1).'); return
        missing = [Path(f).name for f in files if not self.clicks.get(f)]
        if missing:
            error(self, 'No bead clicked in: ' + ', '.join(missing)); return
        X, Y, vec = self.channels
        job = lambda log: cal.compute(files, [self.stacks[f] for f in files], self.lamp, X, Y, vec,
                                      [np.array(self.clicks[f]) for f in files], log=log)
        self.run_worker(Worker(job, with_log=True), self.show_result)

    def show_result(self, res):
        self.result = res
        fig = self.canvas.figure; fig.clear(); self.mode = None
        ax = fig.add_subplot(1, 2, 1)
        ax.boxplot([r for r in res['residuals']], labels=[f'{i}' for i in range(6)], showfliers=True)
        ax.set(xlabel='channel', ylabel='residual after the homography (nm)', title='beads of all the files, vs channel 1')
        ax.grid(alpha=0.3)
        ax = fig.add_subplot(1, 2, 2)
        names = [p[0] for p in res['per_file']]; dz = [p[2] for p in res['per_file']]
        ax.bar(range(len(dz)), dz, color='tab:blue'); ax.axhline(res['deltaz'], color='k', lw=1)
        ax.set_xticks(range(len(dz))); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
        ax.set(ylabel='delta z between planes (nm)', title=f'delta z per file, mean {res["deltaz"]:.1f} nm')
        fig.tight_layout(); self.canvas.draw()
        kept = ', '.join(f'{a}/{b}' for a, b in res['inliers'])
        self.result_label.setText(f'delta z {res["deltaz"]:.1f} nm; beads kept per channel {kept}; normalisation '
                                  + ', '.join(f'{v:.3f}' for v in res['normalisation']) + '. Not saved yet.')

    def save(self):
        if self.result is None:
            error(self, 'Compute the calibration first (button 2).'); return
        folder = self.out_edit.text()
        if not folder:
            error(self, 'Choose the folder of calibration.npz.'); return
        if (Path(folder) / 'calibration.npz').exists():
            error(self, f'{Path(folder) / "calibration.npz"} exists already: it is not overwritten. Choose another folder.')
            return
        job = lambda log: cal.save(self.result, folder, self.reg_check.isChecked(), getattr(self, 'loaded_drop', 0), log=log)

        def done(path):
            message(self, f'Calibration saved:\n{path}')
            self.session.calibration.emit(str(path)); self.check_cal.setText(str(path))
        self.run_worker(Worker(job, with_log=True), done)

    # ------------------------------------------------------------ check
    def check(self):
        c, f = self.check_cal.text(), self.check_file.text()
        if not c or not f:
            error(self, 'Choose a calibration.npz and an ome.tif.'); return

        def job(log):
            calib = cal.load(c)
            data = cal.load_stack(f)
            return cal.warped_channels(np.max(data, axis=0), calib), float(calib[5])

        def done(res):
            ch, dz = res
            fig = self.canvas.figure; fig.clear(); self.mode = None
            ref = ch[1]
            norm = lambda a: np.clip((a - np.percentile(a, 1))/(np.percentile(a, 99.8) - np.percentile(a, 1) + 1e-9), 0, 1)
            for i in range(6):
                ax = fig.add_subplot(2, 3, i + 1)
                rgb = np.dstack([norm(ch[i]), norm(ref), norm(ch[i])])  # channel i magenta, channel 1 green
                ax.imshow(rgb); ax.set_title(f'channel {i} (magenta) on channel 1 (green)', fontsize=9); ax.axis('off')
            fig.suptitle(f'{Path(f).name} with {Path(c).parent.name}/calibration.npz (delta z {dz:.0f} nm): '
                         'white = aligned', fontsize=10)
            fig.tight_layout(); self.canvas.draw()
        self.run_worker(Worker(job, with_log=True), done)
