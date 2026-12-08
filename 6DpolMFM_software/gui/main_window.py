# main window: one tab per step of the pipeline, a log panel shared by all, and the data set shared between the tabs
from datetime import datetime
from PyQt5 import QtCore, QtWidgets
from .widgets import error


class Session(QtCore.QObject):
    """what the steps pass to each other: RAW_DATA folder, calibration, NPZ folder of a fit, localisation csv"""
    raw_dir = QtCore.pyqtSignal(str)
    calibration = QtCore.pyqtSignal(str)
    npz_folder = QtCore.pyqtSignal(str)
    csv = QtCore.pyqtSignal(str)


class Tab(QtWidgets.QWidget):
    """base of the tabs: a control column on the left (scrollable), a display on the right"""
    def __init__(self, main):
        super().__init__()
        self.main, self.session = main, main.session
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.controls = QtWidgets.QWidget()
        self.controls_layout = QtWidgets.QVBoxLayout(self.controls)
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(self.controls)
        scroll.setMinimumWidth(500)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)  # the column follows the width of the window part
        self.display = QtWidgets.QWidget()
        self.display_layout = QtWidgets.QVBoxLayout(self.display); self.display_layout.setContentsMargins(0, 0, 0, 0)
        split.addWidget(scroll); split.addWidget(self.display); split.setStretchFactor(1, 1); split.setSizes([520, 1080])
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(4, 4, 4, 4); lay.addWidget(split)

    def group(self, title):
        g = QtWidgets.QGroupBox(title); l = QtWidgets.QVBoxLayout(g)
        self.controls_layout.addWidget(g)
        return l

    def log(self, text):
        self.main.log(text)

    def run_worker(self, worker, on_done=None, on_failed=None, progress_bar=None):
        return self.main.run_worker(worker, on_done, on_failed, progress_bar)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('6DpolMFM - calibration, reconstruction, pre-localisation, fit, analysis')
        self.resize(1600, 1000)
        self.session = Session()
        self.worker = None
        # log panel
        self.log_view = QtWidgets.QPlainTextEdit(); self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(20000)
        dock = QtWidgets.QDockWidget('Log', self); dock.setWidget(self.log_view)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable | QtWidgets.QDockWidget.DockWidgetFloatable)
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dock)
        # tabs
        from .tab_calibration import CalibrationTab
        from .tab_reconstruction import ReconstructionTab
        from .tab_preloc import PrelocTab
        from .tab_fit import FitTab
        from .tab_postprocess import PostProcessTab
        from .tab_analysis import AnalysisTab
        self.tabs = QtWidgets.QTabWidget()
        for name, cls in (('1 Calibration', CalibrationTab), ('2 Reconstruction', ReconstructionTab),
                          ('3 Pre-localisation', PrelocTab), ('4 Fit', FitTab),
                          ('5 Post-processing', PostProcessTab), ('6 Analysis', AnalysisTab)):
            tab = cls(self)
            for label in tab.controls.findChildren(QtWidgets.QLabel):  # long texts wrap instead of widening the column
                label.setWordWrap(True)
            self.tabs.addTab(tab, name)
        self.setCentralWidget(self.tabs)
        self.status = self.statusBar()
        self.log('6DpolMFM started')

    def log(self, text):
        self.log_view.appendPlainText(f'{datetime.now():%H:%M:%S}  {text}')
        self.log_view.verticalScrollBar().setValue(self.log_view.verticalScrollBar().maximum())

    def run_worker(self, worker, on_done=None, on_failed=None, progress_bar=None):
        """one computation at a time in the window (its prints go to the log)"""
        if self.worker is not None and self.worker.isRunning():
            error(self, 'A computation is already running (see the log): wait for its end.')
            return False
        self.worker = worker
        worker.message.connect(self.log)
        if progress_bar is not None:
            progress_bar.setValue(0)
            worker.progressed.connect(lambda a, b: (progress_bar.setMaximum(max(b, 1)), progress_bar.setValue(a)))
        def finished_ok(result):
            self.status.showMessage('done', 5000)
            if on_done:
                on_done(result)
        def finished_bad(text):
            self.log('ERROR ' + text)
            self.status.showMessage('error, see the log', 10000)
            if on_failed:
                on_failed(text)
            else:
                error(self, text.split('\n')[0])
        worker.done.connect(finished_ok)
        worker.failed.connect(finished_bad)
        self.status.showMessage('running...')
        worker.start()
        return True

    def closeEvent(self, event):
        running = [self.tabs.widget(i) for i in range(self.tabs.count())
                   if getattr(self.tabs.widget(i), 'busy', lambda: False)()]
        if (self.worker is not None and self.worker.isRunning()) or running:
            if QtWidgets.QMessageBox.question(self, '6DpolMFM', 'A computation or a process is running. Quit anyway? '
                                              '(a running fit is stopped)') != QtWidgets.QMessageBox.Yes:
                event.ignore(); return
            for t in running:
                t.stop_all()
        event.accept()
