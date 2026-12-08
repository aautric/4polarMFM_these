# 2 Reconstruction: raw ome.tif of a RAW_DATA folder + calibration.npz -> RAW_DATA/reconstruction/<n>.tif (as
# reconstruction_stack), with a preview of one frame before the run and a viewer of the reconstructed frames
from pathlib import Path
import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets
import matplotlib.patches as mpatches
from .main_window import Tab
from .widgets import MplCanvas, PathEdit, Worker, error, message, spin, HelpButton, with_help
from core import reconstruction as rec_mod, calibration as cal

LABELS = ['plane 0, x', 'plane 0, y', 'plane 1, x', 'plane 1, y', 'plane 2, x', 'plane 2, y']  # ORDER of the frames


def draw_channels(fig, frame6, title, contrast=99.8):
    """6 reconstructed channels: rows = polarisation (x, y), columns = planes"""
    fig.clear()
    vmax = np.percentile(frame6, contrast); vmin = np.percentile(frame6, 1)
    for k in range(6):
        plane, pol = k // 2, k % 2
        ax = fig.add_subplot(2, 3, 1 + plane + 3*pol)
        ax.imshow(frame6[k], cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(LABELS[k], fontsize=9); ax.axis('off')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()


class ReconstructionTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.files, self.counts = [], []
        g = self.group('Data')
        g.addWidget(QtWidgets.QLabel('RAW_DATA folder (image_Pos0*.ome.tif):'))
        self.raw_edit = PathEdit('dir'); self.raw_edit.changed.connect(self.raw_changed); g.addWidget(self.raw_edit)
        self.files_label = QtWidgets.QLabel(''); self.files_label.setWordWrap(True); g.addWidget(self.files_label)
        b = QtWidgets.QPushButton('Count the frames'); b.clicked.connect(self.count); g.addWidget(with_help(b, 'rec_count'))
        g.addWidget(QtWidgets.QLabel('calibration.npz:'))
        self.cal_edit = PathEdit('file', 'Calibration (*.npz)'); g.addWidget(self.cal_edit)
        self.session.calibration.connect(lambda p: self.cal_edit.setText(p) if not self.cal_edit.text() else None)
        # preview
        g = self.group('Preview of one raw frame (nothing written)')
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel('frame'))
        self.preview_frame = spin(1000, 0, 10_000_000); row.addWidget(self.preview_frame)
        b = QtWidgets.QPushButton('Preview'); b.clicked.connect(self.preview); row.addWidget(b)
        row.addWidget(HelpButton('rec_preview'))
        g.addLayout(row)
        # run
        g = self.group('Run')
        self.out_label = QtWidgets.QLabel('output: <RAW_DATA>/reconstruction'); self.out_label.setWordWrap(True)
        g.addWidget(self.out_label)
        self.copy_check = QtWidgets.QCheckBox('copy the calibration into <RAW_DATA>/calibr')
        self.copy_check.setChecked(True); g.addWidget(with_help(self.copy_check, 'rec_copy'))
        row = QtWidgets.QHBoxLayout()
        self.run_button = QtWidgets.QPushButton('Reconstruct'); self.run_button.clicked.connect(self.run); row.addWidget(self.run_button); row.addWidget(HelpButton('rec_run'))
        b = QtWidgets.QPushButton('Stop'); b.clicked.connect(self.stop); row.addWidget(b); row.addWidget(HelpButton('rec_stop'))
        g.addLayout(row)
        self.progress = QtWidgets.QProgressBar(); g.addWidget(self.progress)
        # viewer
        g = self.group('Reconstructed frames')
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel('frame'))
        self.view_spin = spin(0, 0, 10_000_000); row.addWidget(self.view_spin)
        b = QtWidgets.QPushButton('Show'); b.clicked.connect(self.show_frame); row.addWidget(b); row.addWidget(HelpButton('rec_show'))
        g.addLayout(row)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.slider.setRange(0, 0)
        self.slider.sliderReleased.connect(lambda: (self.view_spin.setValue(self.slider.value()), self.show_frame()))
        g.addWidget(self.slider)
        self.rec_label = QtWidgets.QLabel(''); self.rec_label.setWordWrap(True); g.addWidget(self.rec_label)
        self.controls_layout.addStretch()
        self.canvas = MplCanvas(); self.display_layout.addWidget(self.canvas)
        self.worker_ref = None
        self.session.raw_dir.connect(lambda p: self.raw_edit.setText(p) if p != self.raw_edit.text() else None)

    def raw(self):
        return Path(self.raw_edit.text()) if self.raw_edit.text() else None

    def raw_changed(self, text):
        raw = self.raw()
        if raw is None or not raw.is_dir():
            return
        self.files = rec_mod.raw_files(raw); self.counts = []
        self.files_label.setText(f'{len(self.files)} raw files: ' + ', '.join(f.name for f in self.files))
        if (raw / 'calibr' / 'calibration.npz').exists() and not self.cal_edit.text():
            self.cal_edit.setText(str(raw / 'calibr' / 'calibration.npz'))
        self.out_label.setText(f'output: {raw / "reconstruction"}' + ('  (EXISTS: not overwritten)' if (raw / 'reconstruction').exists() else ''))
        self.update_viewer()
        self.session.raw_dir.emit(str(raw))

    def update_viewer(self):
        raw = self.raw()
        frames = rec_mod.reconstructed_frames(raw / 'reconstruction') if raw and (raw / 'reconstruction').is_dir() else []
        self.slider.setRange(0, max(frames[-1] if frames else 0, 0))
        extra = ''
        if raw and (raw / 'reconstruction' / 'calibration_used.txt').exists():
            extra = '; calibration: ' + (raw / 'reconstruction' / 'calibration_used.txt').read_text().split('\n')[0]
        self.rec_label.setText(f'{len(frames)} reconstructed frames' + extra if frames else 'no reconstruction yet')

    def count(self):
        if not self.files:
            error(self, 'Choose a RAW_DATA folder with image_Pos0*.ome.tif files.'); return
        def done(counts):
            self.counts = counts
            self.files_label.setText(f'{len(self.files)} raw files, {sum(counts)} frames: ' +
                                     ', '.join(f'{f.name} ({n})' for f, n in zip(self.files, counts)))
        self.run_worker(Worker(rec_mod.n_frames, self.files), done)

    def preview(self):
        if not self.files or not self.cal_edit.text():
            error(self, 'Choose the RAW_DATA folder and the calibration.'); return
        index = self.preview_frame.value(); files, c = self.files, self.cal_edit.text()

        def job(log):
            calib = cal.load(c)
            counts = self.counts or rec_mod.n_frames(files)
            raw_frame, f = rec_mod.read_raw_frame(files, counts, index)
            baseline = rj_baseline(f)
            return counts, raw_frame, rec_mod.reconstruct_frame(raw_frame, baseline, calib), calib, baseline

        def rj_baseline(f):
            from core.repo import rj
            return rj().baseline_of_file(f)

        def done(res):
            self.counts, raw_frame, frame6, calib, baseline = res
            fig = self.canvas.figure; fig.clear()
            gs = fig.add_gridspec(2, 4)
            ax = fig.add_subplot(gs[:, :2]); ax.imshow(raw_frame, cmap='gray', vmax=np.percentile(raw_frame, 99.8))
            X, Y, vec = calib[1], calib[2], calib[3]
            for i, (x0, y0, w, h) in enumerate(cal.channel_boxes(X, Y, vec)):
                ax.add_patch(mpatches.Rectangle((x0, y0), w, h, fill=False, ec='lime', lw=1))
                ax.text(x0 + 4, y0 + 14, str(i), color='lime', fontsize=9)
            ax.set_title(f'raw frame {index} (baseline {baseline:.0f} ADU) and the channels', fontsize=9); ax.axis('off')
            vmax, vmin = np.percentile(frame6, 99.8), np.percentile(frame6, 1)
            # the 6 channels on the right half: rows = planes, columns = polarisations
            sub = gs[:, 2:].subgridspec(3, 2)
            for k in range(6):
                plane, pol = k // 2, k % 2
                a = fig.add_subplot(sub[plane, pol]); a.imshow(frame6[k], cmap='gray', vmin=vmin, vmax=vmax)
                a.set_title(LABELS[k], fontsize=8); a.axis('off')
            fig.suptitle('preview: reconstruction of one frame with the calibration (nothing written)', fontsize=10)
            fig.tight_layout(); self.canvas.draw()
        self.run_worker(Worker(job, with_log=True), done)

    def run(self):
        raw = self.raw(); c = self.cal_edit.text()
        if raw is None or not self.files or not c:
            error(self, 'Choose the RAW_DATA folder and the calibration.'); return
        out = raw / 'reconstruction'
        if out.exists():
            error(self, f'{out} exists already: it is not overwritten (rename or move it first).'); return
        copy = self.copy_check.isChecked(); files = self.files

        def job(progress, stop, log):
            calib_path = c
            if copy:
                rec_mod.copy_calibration(c, raw, log)
                if (raw / 'calibr' / 'calibration.npz').exists():
                    calib_path = str(raw / 'calibr' / 'calibration.npz')
            return rec_mod.reconstruct(files, calib_path, out, progress=progress, stop=stop, log=log)

        self.worker_ref = Worker(job, with_progress=True, with_stop=True, with_log=True)
        def done(n):
            self.update_viewer(); message(self, f'{n} frames reconstructed in {out}')
        self.run_worker(self.worker_ref, done, progress_bar=self.progress)

    def stop(self):
        if self.worker_ref is not None and self.worker_ref.isRunning():
            self.worker_ref.request_stop(); self.log('stop requested: the reconstruction stops after the current frame')

    def show_frame(self):
        raw = self.raw()
        if raw is None:
            return
        f = raw / 'reconstruction' / f'{self.view_spin.value()}.tif'
        if not f.exists():
            error(self, f'{f} does not exist'); return
        frame6 = tifffile.imread(f)
        self.slider.setValue(self.view_spin.value())
        draw_channels(self.canvas.figure, frame6, f'reconstructed frame {self.view_spin.value()} ({f.parent})')
        self.canvas.draw()

    def busy(self):
        return self.worker_ref is not None and self.worker_ref.isRunning()

    def stop_all(self):
        self.stop()
