"""Entry point: DIC Ncorr post-processor GUI.

Usage: python main.py [optional_path_to_ncorr.mat]
"""
import sys

from PySide6.QtWidgets import QApplication

from src.gui_main import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        win.load_file(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
