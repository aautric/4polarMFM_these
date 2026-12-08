# 6 Analysis: a localisation csv, filters, map coloured by rho / eta / z / delta / N / frame, z and delta histograms,
# polar histogram of eta (as data_overview.py), export of the figure and of the filtered csv
from pathlib import Path
import numpy as np
from PyQt5 import QtWidgets
from .main_window import Tab
from .widgets import MplCanvas, PathEdit, Worker, error, message, HelpButton, with_help
from core import analysis as an


def optional_float(edit):
    t = edit.text().strip()
    return float(t) if t else None


class AnalysisTab(Tab):
    def __init__(self, main):
        super().__init__(main)
        self.data = None; self.sel = None
        g = self.group('Data')
        g.addWidget(QtWidgets.QLabel('localisation csv (fit_*.csv or *_drift_linked.csv):'))
        self.csv_edit = PathEdit('file', 'csv (*.csv)'); g.addWidget(self.csv_edit)
        b = QtWidgets.QPushButton('Load'); b.clicked.connect(self.load); g.addWidget(with_help(b, 'an_load'))
        self.info = QtWidgets.QLabel(''); self.info.setWordWrap(True); g.addWidget(self.info)
        self.session.csv.connect(lambda p: (self.csv_edit.setText(p), self.load()))
        g = self.group('Filters (empty = no cut)')
        form = QtWidgets.QFormLayout(); self.filters = {}
        for k, label in (('delta_min', 'delta >'), ('delta_max', 'delta <'), ('N_min', 'N >'), ('deviance_max', 'deviance <'),
                         ('z_min', 'z > (nm)'), ('z_max', 'z < (nm)')):
            e = QtWidgets.QLineEdit('' if an.DEFAULT_FILTERS[k] is None else f'{an.DEFAULT_FILTERS[k]:g}')
            form.addRow(label, e); self.filters[k] = e
        g.addLayout(form)
        g = self.group('Display')
        form = QtWidgets.QFormLayout()
        self.colour = QtWidgets.QComboBox(); self.colour.addItems(list(an.COLOURS)); form.addRow('map coloured by', self.colour)
        self.size_edit = QtWidgets.QLineEdit(); self.size_edit.setPlaceholderText('auto (data_overview.py)')
        form.addRow('point size', self.size_edit)
        g.addLayout(form)
        b = QtWidgets.QPushButton('Apply the filters and draw'); b.clicked.connect(self.draw); g.addWidget(with_help(b, 'an_draw'))
        self.summary = QtWidgets.QLabel(''); self.summary.setWordWrap(True); g.addWidget(self.summary)
        g = self.group('Export')
        b = QtWidgets.QPushButton('Save the figure...'); b.clicked.connect(self.save_figure); g.addWidget(with_help(b, 'an_save_fig'))
        b = QtWidgets.QPushButton('Save the filtered localisations (csv)...'); b.clicked.connect(self.save_csv); g.addWidget(with_help(b, 'an_save_csv'))
        g = self.group('Config of the run (header of a fit csv)')
        self.config = QtWidgets.QPlainTextEdit(); self.config.setReadOnly(True); self.config.setMaximumHeight(200)
        g.addWidget(self.config)
        self.controls_layout.addStretch()
        self.canvas = MplCanvas(); self.display_layout.addWidget(self.canvas)

    def current_filters(self):
        try:
            return {k: optional_float(e) for k, e in self.filters.items()}
        except ValueError:
            error(self, 'A filter is not a number.'); return None

    def load(self):
        csv = self.csv_edit.text()
        if not csv or not Path(csv).exists():
            error(self, 'Choose a csv file.'); return
        def done(res):
            self.data, cfg = res
            self.info.setText(f'{len(self.data)} localisations, columns: {", ".join(self.data.columns[:12])}'
                              + (' ...' if len(self.data.columns) > 12 else ''))
            self.config.setPlainText('\n'.join(cfg) if cfg else '(no config in this csv: see config.txt of the NPZ folder)')
            self.draw()
        self.run_worker(Worker(lambda: (an.load(csv), an.config_lines(csv))), done)

    def draw(self):
        if self.data is None:
            return
        f = self.current_filters()
        if f is None:
            return
        try:
            s = float(self.size_edit.text()) if self.size_edit.text().strip() else None
        except ValueError:
            error(self, 'The point size is not a number.'); return
        m = an.mask(self.data, f); self.sel = self.data[m]
        d = self.sel
        fig = self.canvas.figure; fig.clear()
        gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1, 1], height_ratios=[1, 1.35], wspace=0.35, hspace=0.35)
        if len(d):
            an.draw_map(fig, fig.add_subplot(gs[:, 0]), d, self.colour.currentText(), s)
            an.draw_z(fig.add_subplot(gs[0, 1]), d)
            rng = (f['delta_min'] if f['delta_min'] is not None else 0., f['delta_max'] if f['delta_max'] is not None else 180.)
            an.draw_delta(fig.add_subplot(gs[0, 2]), d, rng)
            an.draw_eta(fig.add_subplot(gs[1, 1:], projection='polar'), d)
        text = an.summary(d, len(self.data), f)
        fig.suptitle(f'{Path(self.csv_edit.text()).name}\n{text}', fontsize=10)
        self.summary.setText(text); self.canvas.draw()

    def save_figure(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save the figure', str(Path(self.csv_edit.text() or '.').parent), 'png (*.png);;pdf (*.pdf)')
        if p:
            self.canvas.figure.savefig(p, dpi=150, bbox_inches='tight'); self.log(f'figure saved: {p}')

    def save_csv(self):
        if self.sel is None:
            error(self, 'Load and draw first.'); return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save the filtered localisations', str(Path(self.csv_edit.text()).with_name(Path(self.csv_edit.text()).stem + '_filtered.csv')), 'csv (*.csv)')
        if p:
            if Path(p).resolve() == Path(self.csv_edit.text()).resolve():
                error(self, 'This is the loaded csv: choose another name.'); return
            f = self.current_filters()
            with open(p, 'w', encoding='utf-8') as fh:
                fh.write(f'# filtered from {self.csv_edit.text()} ({an.filter_text(f, self.data)}) by 6DpolMFM\n')
            self.sel.to_csv(p, sep=';', index=False, mode='a'); self.log(f'{len(self.sel)} localisations saved: {p}')
