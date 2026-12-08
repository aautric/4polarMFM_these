# 6DpolMFM software: windows for the calibration, reconstruction, pre-localisation, fit, post-processing and analysis of
# the 4polar MFM data, on top of the scripts of this repository (imported unchanged).
# usage (python of the environment that runs the scripts, e.g. /home/amaury/exit/envs/env_linux/bin/python):
#     python 6DpolMFM_software/main.py
import os
import sys
from pathlib import Path

# WSLg: the X11 (xcb) plugins of Qt (PyQt5 and the copy of opencv) need system libraries that are not installed
# (libxcb-icccm, libxkbcommon-x11, libSM...); the Wayland plugin of PyQt5 works. Set QT_QPA_PLATFORM to choose another
if os.environ.get('WAYLAND_DISPLAY') and 'QT_QPA_PLATFORM' not in os.environ:
    os.environ['QT_QPA_PLATFORM'] = 'wayland'

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use('Agg')  # pyplot of the scripts: no window; the software draws in its own Qt canvases
from PyQt5 import QtWidgets


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName('6DpolMFM')
    from gui.main_window import MainWindow
    w = MainWindow()
    w.show()
    return app.exec_()


if __name__ == '__main__':
    sys.exit(main())
