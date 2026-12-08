# 4 Fit: SGD_batch.py run (SGD_jax_CNN.py with --cnn, else SGD_jax.py) started as a separate process, parameters in a
# table (the top-level assignments of the script; only the changed ones are passed), output followed in the log
from datetime import datetime
from pathlib import Path
from PyQt5 import QtCore, QtGui, QtWidgets
from .main_window import Tab
from .widgets import PathEdit, Process, error, message, confirm, HelpButton, with_help
from core import fit


class FitTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.process = Process(self)
        self.process.message.connect(self.log)
        self.process.finished.connect(self.finished)
        self.start_time = None
        g = self.group('Data')
        g.addWidget(QtWidgets.QLabel('RAW_DATA folder (with reconstruction/ and its pre-loc csv):'))
        self.raw_edit = PathEdit('dir'); self.raw_edit.changed.connect(self.raw_changed); g.addWidget(self.raw_edit)
        self.info = QtWidgets.QLabel(''); self.info.setWordWrap(True); g.addWidget(self.info)
        self.session.raw_dir.connect(lambda p: self.raw_edit.setText(p) if p != self.raw_edit.text() else None)
        g = self.group('Options')
        self.cnn_check = QtWidgets.QCheckBox('CNN start + per-PSF fit (SGD_jax_CNN.py)'); self.cnn_check.setChecked(True)
        self.cnn_check.toggled.connect(self.fill_table); g.addWidget(with_help(self.cnn_check, 'fit_cnn'))
        self.pp_check = QtWidgets.QCheckBox('fit csv at the end (post-processing)'); self.pp_check.setChecked(True)
        g.addWidget(with_help(self.pp_check, 'fit_pp'))
        self.fig_check = QtWidgets.QCheckBox('save the figures of the script (png)'); g.addWidget(with_help(self.fig_check, 'fit_figures'))
        g.addWidget(QtWidgets.QLabel('log file of the run:'))
        self.log_edit = PathEdit('save', 'Log (*.log)'); g.addWidget(self.log_edit)
        g = self.group('Run')
        row = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton('Start the fit'); self.start_button.clicked.connect(self.start); row.addWidget(self.start_button); row.addWidget(HelpButton('fit_start'))
        b = QtWidgets.QPushButton('Stop'); b.clicked.connect(self.stop); row.addWidget(b); row.addWidget(HelpButton('fit_stop'))
        g.addLayout(row)
        self.progress = QtWidgets.QProgressBar(); g.addWidget(self.progress)
        self.status = QtWidgets.QLabel('not running'); self.status.setWordWrap(True); g.addWidget(self.status)
        self.controls_layout.addStretch()
        # parameter table on the right
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel('Parameters of the script: fill "value for this run" to change one (python '
                                       'literal or expression, no space). Recommended values of the last real-data runs '
                                       'are pre-filled (yellow).'))
        b = QtWidgets.QPushButton('Recommended values'); b.clicked.connect(self.fill_table); top.addWidget(b)
        b = QtWidgets.QPushButton('Clear the changes'); b.clicked.connect(self.clear_changes); top.addWidget(b); top.addWidget(HelpButton('fit_table'))
        self.display_layout.addLayout(top)
        self.filter_edit = QtWidgets.QLineEdit(); self.filter_edit.setPlaceholderText('filter the names...')
        self.filter_edit.textChanged.connect(self.filter_rows); self.display_layout.addWidget(self.filter_edit)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['parameter', 'value in the script', 'value for this run', 'comment'])
        self.table.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self.display_layout.addWidget(self.table)
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.update_progress)
        self.fill_table()

    # ------------------------------------------------------------ parameters
    def fill_table(self):
        params = fit.parameters(self.cnn_check.isChecked())
        self.table.setRowCount(0)
        for name, value, comment in params:
            r = self.table.rowCount(); self.table.insertRow(r)
            for c, text in enumerate((name, value, fit.RECOMMENDED.get(name, ''), comment)):
                it = QtWidgets.QTableWidgetItem(text)
                if c != 2:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if c == 2 and text:
                    it.setBackground(QtGui.QColor(255, 245, 180))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(2, min(max(self.table.columnWidth(2), 160), 480))
        self.filter_rows(self.filter_edit.text())

    def clear_changes(self):
        for r in range(self.table.rowCount()):
            self.table.item(r, 2).setText(''); self.table.item(r, 2).setBackground(QtGui.QColor(255, 255, 255))

    def filter_rows(self, text):
        for r in range(self.table.rowCount()):
            self.table.setRowHidden(r, text.lower() not in self.table.item(r, 0).text().lower())

    def overrides(self):
        out = {}
        for r in range(self.table.rowCount()):
            v = self.table.item(r, 2).text().strip()
            if v:
                out[self.table.item(r, 0).text()] = v
        return out

    # ------------------------------------------------------------ data
    def raw(self):
        return Path(self.raw_edit.text()) if self.raw_edit.text() else None

    def raw_changed(self, text):
        raw = self.raw()
        if raw is None or not raw.is_dir():
            return
        n, csvs = fit.n_candidates(raw) if (raw / 'reconstruction').is_dir() else (None, [])
        if not (raw / 'reconstruction').is_dir():
            self.info.setText('no reconstruction/ in this folder')
        elif n is None:
            self.info.setText(f'{len(csvs)} csv in reconstruction/: the fit needs exactly one pre-loc csv')
        else:
            self.info.setText(f'{csvs[0].name}: {n} pre-localisations')
        self.log_edit.setText(str(raw / f'sgd_6dpolmfm_{datetime.now():%Y-%m-%d_%Hh%M}.log'))

    # ------------------------------------------------------------ run
    def start(self):
        raw = self.raw()
        if raw is None or not (raw / 'reconstruction').is_dir():
            error(self, 'Choose a RAW_DATA folder with reconstruction/.'); return
        import importlib.util
        if importlib.util.find_spec('jax') is None:
            error(self, 'jax is not installed in this python environment: the fit runs only in the Linux / WSL '
                        'environment with the GPU (environment_linux.yml). The other tabs work here.'); return
        n, csvs = fit.n_candidates(raw)
        if n is None:
            error(self, f'{len(csvs)} csv in reconstruction/: the fit needs exactly one pre-loc csv.'); return
        if self.process.running():
            error(self, 'A fit is already running.'); return
        ov = self.overrides()
        bad = [k for k, v in ov.items() if not fit.check_value(v)]
        if bad:
            error(self, 'No space allowed inside a value: ' + ', '.join(bad)); return
        busy = fit.gpu_busy()
        if busy and not confirm(self, 'The GPU is used by:\n' + '\n'.join(busy) + '\nStart anyway (one GPU job at a time is advised)?'):
            return
        args = fit.command(raw, ov, self.cnn_check.isChecked(), self.pp_check.isChecked(), self.fig_check.isChecked())
        if not confirm(self, f'Start the fit of\n{raw}\nwith the changes\n' +
                       ('\n'.join(f'  {k} = {v}' for k, v in ov.items()) or '  none') + '\n(several hours on the GPU)?'):
            return
        self.npz_before = set(p.name for p in raw.glob('NPZ_*'))
        self.n_cand = n; self.start_time = datetime.now()
        logfile = self.log_edit.text() or None
        env = dict(__import__('os').environ, MPLBACKEND='Agg', XLA_PYTHON_CLIENT_PREALLOCATE='false')
        self.process.start(args, env=env, logfile=logfile, cwd=str(fit.REPO))
        self.status.setText(f'running since {self.start_time:%H:%M} (log: {logfile})')
        self.timer.start(30000)

    def npz_folder(self):
        raw = self.raw()
        new = [p for p in raw.glob('NPZ_*') if p.name not in self.npz_before] if raw else []
        return max(new, key=lambda p: p.stat().st_mtime) if new else None

    def update_progress(self):
        folder = self.npz_folder()
        k = fit.n_npz(folder)
        expected = max(1, (self.n_cand or 0)//100)  # NPSF = 100 PSF per npz file
        self.progress.setMaximum(expected); self.progress.setValue(min(k, expected))
        el = (datetime.now() - self.start_time).total_seconds()/3600 if self.start_time else 0
        self.status.setText(f'running {el:.2f} h: {k} npz files' + (f' in {folder.name}' if folder else '') +
                            f' (~{expected} expected for {self.n_cand} pre-localisations)')

    def finished(self, code):
        self.timer.stop(); self.update_progress()
        folder = self.npz_folder()
        self.status.setText(f'finished, exit {code}' + (f': {folder}' if folder else ''))
        if folder:
            self.session.npz_folder.emit(str(folder))
        message(self, f'The fit finished (exit {code}).' + (f'\nNPZ folder: {folder}' if folder else ''))

    def stop(self):
        if self.process.running() and confirm(self, 'Stop the fit? (the npz files written are kept; SGD_batch.py resume can continue it)'):
            self.process.kill(); self.log('fit stopped by the user')

    def busy(self):
        return self.process.running()

    def stop_all(self):
        self.process.kill()
