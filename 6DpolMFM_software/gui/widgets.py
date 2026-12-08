# widgets shared by the windows: matplotlib canvas, path selector, background worker (thread) and external process
import io
import os
import sys
import contextlib
import traceback
from pathlib import Path
from PyQt5 import QtCore, QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT


# first folder of the file dialogs: the data folder on WSL or Windows, else the home folder
DATA_START = next((p for p in ('/mnt/d/AMAURY/DATA', 'D:/AMAURY/DATA') if Path(p).is_dir()), str(Path.home()))


class MplCanvas(QtWidgets.QWidget):
    """matplotlib figure with its toolbar (zoom, pan, save)"""
    def __init__(self, parent=None, figsize=(8, 6)):
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, constrained_layout=False)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar); lay.addWidget(self.canvas)

    def clear(self):
        self.figure.clear()

    def draw(self):
        self.canvas.draw_idle()


class HelpButton(QtWidgets.QToolButton):
    """small round '?' button: its text appears as a tooltip, and in a window when clicked. key: entry of HELP
    (help_texts.py)"""
    def __init__(self, key, parent=None):
        super().__init__(parent)
        from .help_texts import HELP
        self.help = HELP[key]
        self.setText('?'); self.setToolTip(self.help); self.setFixedSize(20, 20)
        self.setCursor(QtCore.Qt.WhatsThisCursor)
        self.setStyleSheet('QToolButton {border: 1px solid #7a8fa6; border-radius: 10px; color: #2f5d8a; '
                           'font-weight: bold; background: #eef3f8;} QToolButton:hover {background: #d6e4f2;}')
        self.clicked.connect(lambda: QtWidgets.QMessageBox.information(self, 'Help', self.help))


def with_help(widget, key):
    """the widget followed by its '?' button, in one row (to add to a layout instead of the widget)"""
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box); lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(widget, 1); lay.addWidget(HelpButton(key))
    return box


class PathEdit(QtWidgets.QWidget):
    """line edit + 'Browse' button. mode: 'file', 'files', 'dir', 'save'"""
    changed = QtCore.pyqtSignal(str)

    def __init__(self, mode='file', filter='All files (*)', start=DATA_START, parent=None):
        super().__init__(parent)
        self.mode, self.filter, self.start = mode, filter, start
        self.edit = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton('Browse...')
        b.clicked.connect(self.browse)
        lay = QtWidgets.QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.edit); lay.addWidget(b)
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.text()))

    def text(self):
        return self.edit.text().strip()

    def setText(self, t):
        self.edit.setText(str(t)); self.changed.emit(str(t))

    def _start_dir(self):
        t = self.text()
        if t and Path(t).exists():
            return str(Path(t) if Path(t).is_dir() else Path(t).parent)
        return self.start

    def browse(self):
        if self.mode == 'dir':
            p = QtWidgets.QFileDialog.getExistingDirectory(self, 'Choose a folder', self._start_dir())
        elif self.mode == 'save':
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save as', self._start_dir(), self.filter)
        else:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Choose a file', self._start_dir(), self.filter)
        if p:
            self.setText(p)


class _Stream(io.TextIOBase):
    def __init__(self, emit):
        self.emit = emit
    def write(self, s):
        if s.strip():
            self.emit(s.rstrip())
        return len(s)


class Worker(QtCore.QThread):
    """runs fn(*args, **kwargs) in a thread; its prints and the log() calls go to the log panel. If fn has the keyword
    arguments progress / stop / log, they are given (progress(done, total), stop() -> True when Stop was pressed)"""
    message = QtCore.pyqtSignal(str)
    progressed = QtCore.pyqtSignal(int, int)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn, *args, with_progress=False, with_stop=False, with_log=False, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, dict(kwargs)
        self._stop = False
        if with_progress: self.kwargs['progress'] = lambda a, b: self.progressed.emit(int(a), int(b))
        if with_stop: self.kwargs['stop'] = lambda: self._stop
        if with_log: self.kwargs['log'] = lambda s: self.message.emit(str(s))

    def request_stop(self):
        self._stop = True

    def run(self):
        stream = _Stream(self.message.emit)
        try:
            with contextlib.redirect_stdout(stream):
                result = self.fn(*self.args, **self.kwargs)
            self.done.emit(result)
        except Exception as e:
            self.failed.emit(f'{type(e).__name__}: {e}\n{traceback.format_exc()}')


class Process(QtCore.QObject):
    """external command (QProcess): output line by line to the log panel and to a log file (if given)"""
    message = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc = None
        self.logfile = None

    def running(self):
        return self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning

    def start(self, args, env=None, logfile=None, cwd=None):
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = dict(os.environ if env is None else env)
        env.setdefault('PYTHONIOENCODING', 'utf-8')  # Windows: the output of the scripts is read as utf-8
        e = QtCore.QProcessEnvironment()
        for k, v in env.items():
            e.insert(k, v)
        self.proc.setProcessEnvironment(e)
        if cwd:
            self.proc.setWorkingDirectory(str(cwd))
        self.logfile = open(logfile, 'a', encoding='utf-8') if logfile else None
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.message.emit('$ ' + ' '.join(args))
        if self.logfile:
            self.logfile.write('$ ' + ' '.join(args) + '\n'); self.logfile.flush()
        self.proc.start(args[0], args[1:])

    def _read(self):
        text = bytes(self.proc.readAllStandardOutput()).decode(errors='replace')
        if self.logfile:
            self.logfile.write(text); self.logfile.flush()
        for line in text.replace('\r', '\n').split('\n'):
            if line.strip():
                self.message.emit(line)

    def _finished(self, code, status):
        if self.logfile:
            self.logfile.write(f'exit {code}\n'); self.logfile.close(); self.logfile = None
        self.message.emit(f'exit {code}')
        self.finished.emit(int(code))

    def kill(self):
        if self.running():
            self.proc.kill()


def form(rows):
    """QFormLayout from [(label, widget)]"""
    f = QtWidgets.QFormLayout()
    for label, w in rows:
        f.addRow(label, w)
    return f


def spin(value, lo, hi, step=1., decimals=0, suffix=''):
    if decimals == 0 and float(step).is_integer():
        w = QtWidgets.QSpinBox(); w.setRange(int(lo), int(hi)); w.setSingleStep(int(step)); w.setValue(int(value))
    else:
        w = QtWidgets.QDoubleSpinBox(); w.setDecimals(decimals); w.setRange(lo, hi); w.setSingleStep(step); w.setValue(value)
    if suffix:
        w.setSuffix(' ' + suffix)
    return w


def message(parent, text, title='6DpolMFM'):
    QtWidgets.QMessageBox.information(parent, title, text)


def error(parent, text, title='6DpolMFM'):
    QtWidgets.QMessageBox.warning(parent, title, text)


def confirm(parent, text, title='6DpolMFM'):
    return QtWidgets.QMessageBox.question(parent, title, text) == QtWidgets.QMessageBox.Yes
