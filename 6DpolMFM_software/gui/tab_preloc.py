# 3 Pre-localisation: the method of reconstruction_preloc.py (old pre-loc + new pre-loc on the sum of the channels +
# combined list) with its parameters and the thresholds of the new pre-loc in the window, and a preview of one frame
from pathlib import Path
import numpy as np
from PyQt5 import QtCore, QtWidgets
from .main_window import Tab
from .widgets import MplCanvas, PathEdit, Worker, error, message, spin, HelpButton, with_help
from core import preloc


class PrelocTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.preview_obj = None
        g = self.group('Data')
        g.addWidget(QtWidgets.QLabel('RAW_DATA folder (with reconstruction/):'))
        self.raw_edit = PathEdit('dir'); self.raw_edit.changed.connect(self.raw_changed); g.addWidget(self.raw_edit)
        g.addWidget(QtWidgets.QLabel('calibration.npz (for delta z, name of the csv):'))
        self.cal_edit = PathEdit('file', 'Calibration (*.npz)'); g.addWidget(self.cal_edit)
        self.info = QtWidgets.QLabel(''); self.info.setWordWrap(True); g.addWidget(self.info)
        self.session.raw_dir.connect(lambda p: self.raw_edit.setText(p) if p != self.raw_edit.text() else None)
        # parameters
        g = self.group('Parameters (reconstruction_preloc.py)')
        d = preloc.defaults()
        self.param_widgets = {}
        form = QtWidgets.QFormLayout()
        for k, desc in preloc.PARAMETERS.items():
            v = d[k]
            w = spin(v, 0, 1e6, 0.5 if isinstance(v, float) else 1, 2 if isinstance(v, float) else 0)
            w.setToolTip(desc); form.addRow(k, w); self.param_widgets[k] = w
        g.addLayout(form)
        b = QtWidgets.QPushButton('Default values'); b.clicked.connect(self.reset_parameters); g.addWidget(with_help(b, 'pre_defaults'))
        # thresholds
        g = self.group('Thresholds of the new pre-loc')
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel('anchors'))
        self.anchors_edit = QtWidgets.QLineEdit(' '.join(str(a) for a in d['ANCHORS'])); row.addWidget(self.anchors_edit); row.addWidget(HelpButton('pre_anchors'))
        g.addLayout(row)
        self.table = QtWidgets.QTableWidget(0, 2); self.table.setHorizontalHeaderLabels(['frame', 'threshold'])
        self.table.horizontalHeader().setStretchLastSection(True); self.table.setMinimumHeight(140)
        g.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Suggest (K x noise)'); b.clicked.connect(self.suggest); row.addWidget(b); row.addWidget(HelpButton('pre_suggest'))
        b = QtWidgets.QPushButton('+ row'); b.clicked.connect(lambda: self.table.insertRow(self.table.rowCount())); row.addWidget(b)
        b = QtWidgets.QPushButton('- row'); b.clicked.connect(lambda: self.table.removeRow(self.table.currentRow())); row.addWidget(b); row.addWidget(HelpButton('pre_rows'))
        g.addLayout(row)
        b = QtWidgets.QPushButton('Save the thresholds'); b.clicked.connect(self.save_thresholds)
        g.addWidget(with_help(b, 'pre_save'))
        # preview
        g = self.group('Preview of one frame (nothing written)')
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel('frame'))
        self.frame_spin = spin(1000, 0, 10_000_000); row.addWidget(self.frame_spin)
        row.addWidget(QtWidgets.QLabel('old vmin')); self.vmin_spin = spin(100., 0, 1e7, 10, 1); row.addWidget(self.vmin_spin)
        g.addLayout(row)
        b = QtWidgets.QPushButton('Preview: new (green), old (red)'); b.clicked.connect(self.preview); g.addWidget(with_help(b, 'pre_preview'))
        g.addWidget(QtWidgets.QLabel('Old: without the mask of the fixed objects (made during the run); vmin is tuned\n'
                                     'automatically in the run (preloc_vmin.txt), the value here is for the preview.'))
        # run
        g = self.group('Run')
        b = QtWidgets.QPushButton('Run the pre-localisation'); b.clicked.connect(self.run); g.addWidget(with_help(b, 'pre_run'))
        self.run_label = QtWidgets.QLabel(''); self.run_label.setWordWrap(True); g.addWidget(self.run_label)
        b = QtWidgets.QPushButton('Show the pre-localisations per frame'); b.clicked.connect(self.show_counts); g.addWidget(with_help(b, 'pre_counts'))
        self.controls_layout.addStretch()
        self.canvas = MplCanvas(); self.display_layout.addWidget(self.canvas)

    def raw(self):
        return Path(self.raw_edit.text()) if self.raw_edit.text() else None

    def raw_changed(self, text):
        raw = self.raw()
        if raw is None or not raw.is_dir():
            return
        self.preview_obj = None
        if (raw / 'calibr' / 'calibration.npz').exists():
            self.cal_edit.setText(str(raw / 'calibr' / 'calibration.npz'))
        rec = raw / 'reconstruction'
        txt = []
        if not rec.is_dir():
            txt.append('no reconstruction/ in this folder')
        else:
            csvs = sorted(p.name for p in rec.glob('*.csv'))
            txt.append(f'pre-loc csv in reconstruction/: {", ".join(csvs) if csvs else "none"}')
            if (rec / 'preloc_vmin.txt').exists():
                txt.append('old pre-loc: ' + (rec / 'preloc_vmin.txt').read_text().strip())
                try:
                    self.vmin_spin.setValue(float((rec / 'preloc_vmin.txt').read_text().split('vmin ')[1].split()[0]))
                except (IndexError, ValueError):
                    pass
            thr = rec / 'preloc_sum_thresholds.txt'
            if thr.exists():
                self.set_table(preloc.read_thresholds(thr)); txt.append('thresholds read from preloc_sum_thresholds.txt')
        self.info.setText('\n'.join(txt))

    def params(self):
        p = {k: (float(w.value()) if isinstance(w, QtWidgets.QDoubleSpinBox) else int(w.value())) for k, w in self.param_widgets.items()}
        p['ANCHORS'] = [int(a) for a in self.anchors_edit.text().replace(',', ' ').split()]
        return p

    def reset_parameters(self):
        d = preloc.defaults()
        for k, w in self.param_widgets.items():
            w.setValue(d[k])
        self.anchors_edit.setText(' '.join(str(a) for a in d['ANCHORS']))

    def set_table(self, rows):
        self.table.setRowCount(0)
        for f, t in rows:
            r = self.table.rowCount(); self.table.insertRow(r)
            self.table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(int(f))))
            self.table.setItem(r, 1, QtWidgets.QTableWidgetItem(f'{t:.1f}'))

    def table_rows(self):
        rows = []
        for r in range(self.table.rowCount()):
            a, b = self.table.item(r, 0), self.table.item(r, 1)
            if a and b and a.text().strip() and b.text().strip():
                rows.append((int(float(a.text())), float(b.text())))
        return rows

    def check_data(self):
        raw = self.raw()
        if raw is None or not (raw / 'reconstruction').is_dir():
            error(self, 'Choose a RAW_DATA folder with a reconstruction/ folder.'); return None
        return raw

    def suggest(self):
        raw = self.check_data()
        if raw is None:
            return
        params = self.params()

        def done(path):
            self.set_table(preloc.read_thresholds(path)); self.log(f'thresholds suggested -> {path}')
            img = Path(path).parent / 'preloc_sum_anchors.png'
            if img.exists():
                self.show_image(img, 'detections at the anchor frames with the suggested thresholds')
        self.run_worker(Worker(preloc.suggest_thresholds, raw, params), done)

    def save_thresholds(self):
        raw = self.check_data()
        if raw is None:
            return
        rows = self.table_rows()
        if not rows:
            error(self, 'The table of thresholds is empty.'); return
        p = preloc.write_thresholds(raw, rows); self.log(f'thresholds saved: {p}')

    def preview(self):
        raw = self.check_data()
        if raw is None:
            return
        rows = self.table_rows()
        if not rows:
            error(self, 'No threshold for the new pre-loc: "Suggest" or fill the table.'); return
        f, vmin, params = self.frame_spin.value(), self.vmin_spin.value(), self.params()

        def job(log):
            if self.preview_obj is None:
                self.preview_obj = preloc.Preview(raw)
            p = self.preview_obj
            if f not in set(p.frames):
                raise ValueError(f'frame {f} is not in the reconstruction ({p.frames[0]}-{p.frames[-1]})')
            T = p.threshold_at(f, rows)
            R, new = p.new(f, T, params)
            old = p.old(f, vmin, params)
            return p.mip(f), R, new, old, T

        def done(res):
            mip, R, new, old, T = res
            fig = self.canvas.figure; fig.clear()
            ax = fig.add_subplot(1, 2, 1)
            ax.imshow(np.clip(R - np.median(R), 0, None), cmap='gray', vmax=np.percentile(R, 99.9))
            ax.plot(new[:, 1], new[:, 0], 'o', mfc='none', mec='lime', ms=12)
            ax.set_title(f'new: sum of the 6 channels - background, smoothed; threshold {T:.0f}: {len(new)} detections', fontsize=9)
            ax = fig.add_subplot(1, 2, 2)
            ax.imshow(mip, cmap='gray', vmax=np.percentile(mip, 99.9))
            if len(old):
                ax.plot(old[:, 1], old[:, 0], '+', color='red', ms=12, mew=1.5)
            ax.plot(new[:, 1], new[:, 0], 'o', mfc='none', mec='lime', ms=12)
            ax.set_title(f'max projection of the 3 planes: old (red, vmin {vmin:g}) {len(old)}, new (green) {len(new)}', fontsize=9)
            fig.suptitle(f'frame {f}', fontsize=10); fig.tight_layout(); self.canvas.draw()
        self.run_worker(Worker(job, with_log=True), done)

    def run(self):
        raw = self.check_data()
        if raw is None:
            return
        c = self.cal_edit.text()
        if not c:
            error(self, 'Choose the calibration.npz (delta z).'); return
        rows = self.table_rows(); params = self.params()
        thr = preloc.write_thresholds(raw, rows) if rows else None
        if not rows and not QtWidgets.QMessageBox.question(self, '6DpolMFM', 'No thresholds in the table: use the '
                                                           'suggested ones (K x noise)?') == QtWidgets.QMessageBox.Yes:
            return
        self.log(f'pre-localisation of {raw}, parameters {params}' + (f', thresholds {thr}' if thr else ''))

        def done(out):
            self.run_label.setText(f'pre-localisation done: {out}')
            self.raw_changed(str(raw)); self.show_counts()
        self.run_worker(Worker(preloc.run_all, raw, c, params, thr, with_log=True), done)

    def show_counts(self):
        raw = self.check_data()
        if raw is None:
            return
        csvs = list((raw / 'reconstruction').glob('pre_loc_deltaz_*.csv'))
        if len(csvs) != 1:
            error(self, f'{len(csvs)} pre-loc csv in reconstruction/ (the fit needs exactly one).'); return
        counts, d = preloc.counts_per_frame(csvs[0])
        fig = self.canvas.figure; fig.clear()
        ax = fig.add_subplot(1, 2, 1)
        ax.plot(counts.index, counts.values, '.', ms=1, alpha=0.5)
        ax.set(xlabel='frame', ylabel='pre-localisations per frame', title=f'{csvs[0].name}: {len(d)} in total')
        ax = fig.add_subplot(1, 2, 2)
        if 'source' in d.columns:
            for s, c in (('new', 'tab:green'), ('old', 'tab:red')):
                sel = d[d.source == s]
                ax.hist(sel.frame, bins=100, histtype='step', color=c, label=f'{s}: {len(sel)}')
            ax.legend()
        else:
            ax.hist(d.frame, bins=100, histtype='step')
        ax.set(xlabel='frame', ylabel='pre-localisations per bin', title='by source (combined list)')
        fig.tight_layout(); self.canvas.draw()

    def show_image(self, path, title=''):
        import matplotlib.image as mpimg
        fig = self.canvas.figure; fig.clear(); ax = fig.add_subplot(111)
        ax.imshow(mpimg.imread(str(path))); ax.axis('off'); ax.set_title(title, fontsize=9)
        fig.tight_layout(); self.canvas.draw()
