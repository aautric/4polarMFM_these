# 5 Post-processing: NPZ folder -> fit csv (post_process_SGD.py) -> drift correction + linking (drift_link.py) ->
# summary figure (data_overview.py); the first two as separate processes
from pathlib import Path
from PyQt5 import QtWidgets
import matplotlib.image as mpimg
from .main_window import Tab
from .widgets import MplCanvas, PathEdit, Process, Worker, error, message, spin, HelpButton, with_help
from core import postprocess as pp
from core.repo import data_overview


class PostProcessTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.process = Process(self)
        self.process.message.connect(self.log)
        self.after = None
        self.process.finished.connect(lambda code: self.after(code) if self.after else None)
        g = self.group('1. Fit csv (post_process_SGD.py)')
        g.addWidget(QtWidgets.QLabel('NPZ folder of the fit:'))
        self.npz_edit = PathEdit('dir'); self.npz_edit.changed.connect(self.npz_changed); g.addWidget(self.npz_edit)
        self.csv_label = QtWidgets.QLabel(''); self.csv_label.setWordWrap(True); g.addWidget(self.csv_label)
        b = QtWidgets.QPushButton('Write the fit csv'); b.clicked.connect(self.make_csv); g.addWidget(with_help(b, 'pp_csv'))
        self.session.npz_folder.connect(self.npz_edit.setText)
        g = self.group('2. Drift correction + linking (drift_link.py)')
        g.addWidget(QtWidgets.QLabel('fit csv:'))
        self.csv_edit = PathEdit('file', 'csv (*.csv)'); g.addWidget(self.csv_edit)
        form = QtWidgets.QFormLayout()
        self.seg_spin = spin(2000, 100, 100000, 500); form.addRow('frames per block', self.seg_spin)
        self.dev_spin = spin(2., 0.1, 100., 0.1, 2); form.addRow('deviance <', self.dev_spin)
        self.z_check = QtWidgets.QCheckBox('also the z drift'); self.z_check.setChecked(True); form.addRow('', self.z_check)
        self.title_edit = QtWidgets.QLineEdit(); form.addRow('title', self.title_edit)
        g.addLayout(form)
        b = QtWidgets.QPushButton('Drift correction + linking'); b.clicked.connect(self.drift); g.addWidget(with_help(b, 'pp_drift'))
        self.drift_text = QtWidgets.QPlainTextEdit(); self.drift_text.setReadOnly(True); self.drift_text.setMaximumHeight(160)
        g.addWidget(self.drift_text)
        g = self.group('3. Summary figure (data_overview.py)')
        g.addWidget(QtWidgets.QLabel('localisation csv (drift_linked):'))
        self.ov_csv = PathEdit('file', 'csv (*.csv)'); g.addWidget(self.ov_csv)
        g.addWidget(QtWidgets.QLabel('output png:'))
        self.ov_png = PathEdit('save', 'png (*.png)'); g.addWidget(self.ov_png)
        self.ov_csv.changed.connect(lambda t: self.ov_png.setText(str(Path(t).parent / f'overview_{Path(t).stem}.png')) if t else None)
        b = QtWidgets.QPushButton('Make the summary figure'); b.clicked.connect(self.overview); g.addWidget(with_help(b, 'pp_overview'))
        b = QtWidgets.QPushButton('Open this csv in 6 Analysis'); b.clicked.connect(lambda: self.session.csv.emit(self.ov_csv.text()))
        g.addWidget(with_help(b, 'pp_open'))
        self.controls_layout.addStretch()
        self.canvas = MplCanvas(); self.display_layout.addWidget(self.canvas)

    def npz_changed(self, text):
        if not text:
            return
        csv = pp.csv_of(text)
        self.csv_label.setText(f'csv: {csv}' + ('  (exists)' if csv.exists() else ''))
        if csv.exists():
            self.csv_edit.setText(str(csv))
        if not self.title_edit.text():
            self.title_edit.setText(f'{Path(text).parent.name} {Path(text).name.replace("NPZ_", "")}')

    def make_csv(self):
        npz = self.npz_edit.text()
        if not npz or not Path(npz).is_dir():
            error(self, 'Choose the NPZ folder of a fit.'); return
        csv = pp.csv_of(npz)
        if csv.exists():
            error(self, f'{csv} exists already: not overwritten.'); return
        if self.process.running():
            error(self, 'A process is already running.'); return
        def after(code):
            self.after = None
            if csv.exists():
                self.csv_edit.setText(str(csv)); self.csv_label.setText(f'csv: {csv}  (written, exit {code})')
            else:
                error(self, f'post-processing exit {code}: no csv written (see the log)')
        self.after = after
        self.process.start(pp.post_process_command(npz), env=dict(__import__('os').environ, MPLBACKEND='Agg'))

    def drift(self):
        csv = self.csv_edit.text()
        if not csv or not Path(csv).exists():
            error(self, 'Choose the fit csv.'); return
        out = pp.outputs(csv)
        if any(p.exists() for p in out.values()):
            error(self, 'Drift / linking files exist already next to this csv (not overwritten):\n' +
                  '\n'.join(str(p) for p in out.values() if p.exists())); return
        if self.process.running():
            error(self, 'A process is already running.'); return
        title = self.title_edit.text() or Path(csv).stem
        def after(code):
            self.after = None
            if out['drift.txt'].exists():
                self.drift_text.setPlainText(out['drift.txt'].read_text())
            if out['drift.png'].exists():
                self.show_png(out['drift.png'])
            if out['drift_linked.csv'].exists():
                self.ov_csv.setText(str(out['drift_linked.csv']))
            else:
                error(self, f'drift_link.py exit {code}: no linked csv (see the log)')
        self.after = after
        self.process.start(pp.drift_link_command(csv, title),
                           env=pp.drift_link_env(self.seg_spin.value(), self.z_check.isChecked(), self.dev_spin.value()))

    def overview(self):
        csv, png = self.ov_csv.text(), self.ov_png.text()
        if not csv or not Path(csv).exists() or not png:
            error(self, 'Choose the csv and the output png.'); return
        if Path(png).exists() and QtWidgets.QMessageBox.question(self, '6DpolMFM', f'{png} exists. Replace it?') != QtWidgets.QMessageBox.Yes:
            return
        title = self.title_edit.text() or Path(csv).name

        def job():
            d = data_overview()
            dd, n_all, filt = d.load(csv)
            d.figure(dd, n_all, filt, title, png)
            return f'{len(dd)} of {n_all} localisations ({filt}) -> {png}'
        self.run_worker(Worker(job), lambda text: (self.log(text), self.show_png(png)))

    def show_png(self, path):
        fig = self.canvas.figure; fig.clear(); ax = fig.add_subplot(111)
        ax.imshow(mpimg.imread(str(path))); ax.axis('off')
        fig.tight_layout(); self.canvas.draw()

    def busy(self):
        return self.process.running()

    def stop_all(self):
        self.process.kill()
