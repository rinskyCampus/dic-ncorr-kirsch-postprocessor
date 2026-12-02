"""GUI: Ncorr .mat loader, raw maps viewer, and Stage 2 raw-vs-corrected comparison."""
from __future__ import annotations

import csv
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QDoubleValidator, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QRadioButton, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QDialog, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .displacement_correction import CorrectionError
from .mat_loader import NcorrData, NcorrFrame, NcorrLoadError, load_ncorr_mat
from .pipeline import (
    Params, ProfileResult, Processed, compute_kirsch_profile, correct_frame, detect_hole,
    export_results, kirsch_ratio, process_frame, verify_against_ncorr,
)

if getattr(sys, "frozen", False):  # PyInstaller build: look for Data/ next to the .exe
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
NO_HOVER = "x: -   y: -   value: -"


def default_data_dir() -> Path:
    for name in ("Data", "data"):
        p = PROJECT_ROOT / name
        if p.is_dir():
            return p
    return PROJECT_ROOT


def make_figure() -> Figure:
    """Figure that uses constrained layout only (never tight_layout/subplots_adjust)."""
    return Figure(figsize=(6, 6), layout="constrained")


def make_toolbar(canvas: FigureCanvasQTAgg, parent: QWidget) -> NavigationToolbar2QT:
    """Navigation toolbar without 'Configure subplots' (it calls subplots_adjust /
    tight_layout, which conflicts with the constrained layout engine and warns) and
    without the Back/Forward view-history arrows (plots are rebuilt on every change,
    so the history is not meaningful; 'Home' still resets the view)."""
    tb = NavigationToolbar2QT(canvas, parent)
    for action in list(tb.actions()):
        if action.text() in ("Subplots", "Back", "Forward"):
            tb.removeAction(action)
    return tb


class CaptionLabel(QLabel):
    """Word-wrapped label that always reserves the full height of its wrapped text."""

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        h = self.heightForWidth(self.width())
        if h > 0 and self.minimumHeight() != h:
            self.setMinimumHeight(h)


def caption(text: str, indent: int = 0) -> QLabel:
    """Small grey wrapped explanatory line shown under a control."""
    lab = CaptionLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: #666666; font-size: 8pt;")
    lab.setContentsMargins(indent, 0, 0, 4)
    return lab


def bounds_edit() -> QLineEdit:
    e = QLineEdit()
    v = QDoubleValidator()
    v.setNotation(QDoubleValidator.ScientificNotation)
    e.setValidator(v)
    e.setMaximumWidth(110)
    return e


def finite_range(*arrays: Optional[np.ndarray]) -> tuple[float, float]:
    vals = [a[np.isfinite(a)] for a in arrays if a is not None]
    vals = [v for v in vals if v.size]
    if not vals:
        return 0.0, 1.0
    lo = float(min(v.min() for v in vals))
    hi = float(max(v.max() for v in vals))
    if hi <= lo:
        hi = lo + 1e-12
    return lo, hi


def stats_text(arr: Optional[np.ndarray]) -> str:
    if arr is None:
        return "not available"
    v = arr[np.isfinite(arr)]
    if not v.size:
        return "no valid data"
    return (f"min {v.min():.6g}  max {v.max():.6g}  mean {v.mean():.6g}  "
            f"std {v.std():.6g}  N {v.size}")


def roi_limits(roi: np.ndarray, step: float, margin: int = 5):
    rows, cols = np.where(roi)
    if not rows.size:
        return None
    h, w = roi.shape
    return (((max(cols.min() - margin, 0) - 0.5) * step,
             (min(cols.max() + margin, w - 1) + 0.5) * step),
            ((min(rows.max() + margin, h - 1) + 0.5) * step,
             (max(rows.min() - margin, 0) - 0.5) * step))


def image_extent(shape: tuple[int, int], step: float):
    h, w = shape
    return (-0.5 * step, (w - 0.5) * step, (h - 0.5) * step, -0.5 * step)


# --------------------------------------------------------------------------- #
# Single-map viewer (Stage 1)
# --------------------------------------------------------------------------- #
class MapPanel(QWidget):
    """One map viewer: component selector, canvas, colorbar bounds, stats, hover."""

    def __init__(self, components: dict[str, tuple[str, str]], is_strain: bool):
        """components: display name -> (NcorrFrame attribute, colorbar label)."""
        super().__init__()
        self.components = components
        self.is_strain = is_strain
        self.data: Optional[NcorrData] = None
        self.frame: Optional[NcorrFrame] = None
        self.arr: Optional[np.ndarray] = None
        self.im = None
        self.ax = None

        self.combo = QComboBox()
        self.combo.addItems(list(components))
        self.combo.currentIndexChanged.connect(self.refresh)

        self.lo_edit, self.hi_edit = bounds_edit(), bounds_edit()
        for e in (self.lo_edit, self.hi_edit):
            e.editingFinished.connect(self.apply_bounds)
        auto_btn = QPushButton("Auto")
        auto_btn.clicked.connect(self.auto_bounds)

        self.stats_label = QLabel("Min: -   Max: -   Mean: -")
        self.stats_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.hover_label = QLabel(NO_HOVER)
        self.hover_label.setStyleSheet("font-family: Consolas, monospace;")

        self.fig = make_figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = make_toolbar(self.canvas, self)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("axes_leave_event",
                                lambda _e: self.hover_label.setText(NO_HOVER))

        top = QHBoxLayout()
        top.addWidget(QLabel("Quantity:"))
        top.addWidget(self.combo)
        top.addSpacing(20)
        top.addWidget(QLabel("Lowerbound:"))
        top.addWidget(self.lo_edit)
        top.addWidget(QLabel("Upperbound:"))
        top.addWidget(self.hi_edit)
        top.addWidget(auto_btn)
        top.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.stats_label)
        layout.addWidget(self.hover_label)

    def set_data(self, data: NcorrData, frame: NcorrFrame) -> None:
        self.data, self.frame = data, frame
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the plot for the current quantity/frame."""
        self.fig.clear()
        self.im = self.ax = self.arr = None
        if self.data is None or self.frame is None:
            self.canvas.draw_idle()
            return
        attr, cbar_label = self.components[self.combo.currentText()]
        arr = getattr(self.frame, attr)
        if arr is None:
            self.stats_label.setText("Not available in this file.")
            self.lo_edit.clear()
            self.hi_edit.clear()
            self.canvas.draw_idle()
            return
        self.arr = arr
        units, step = self.data.units, self.data.grid_step
        lo, hi = finite_range(arr)

        self.ax = self.fig.add_subplot(111)
        self.im = self.ax.imshow(arr, cmap="jet", vmin=lo, vmax=hi, interpolation="nearest",
                                 extent=image_extent(arr.shape, step))
        self.ax.set_facecolor("#e8e8e8")
        self.ax.set_xlabel(f"x [{units}]")
        self.ax.set_ylabel(f"y [{units}]")
        cb_unit = "" if self.is_strain else f" [{units}]"
        self.fig.colorbar(self.im, ax=self.ax).set_label(cbar_label + cb_unit)

        lim = roi_limits(np.isfinite(arr), step)
        if lim:
            self.ax.set_xlim(*lim[0])
            self.ax.set_ylim(*lim[1])
        self.toolbar.update()  # reset the Home view for the new axes

        self.lo_edit.setText(f"{lo:.6g}")
        self.hi_edit.setText(f"{hi:.6g}")
        self.stats_label.setText(stats_text(arr))
        self.canvas.draw_idle()

    def auto_bounds(self) -> None:
        if self.arr is None:
            return
        lo, hi = finite_range(self.arr)
        self.lo_edit.setText(f"{lo:.6g}")
        self.hi_edit.setText(f"{hi:.6g}")
        self.apply_bounds()

    def apply_bounds(self) -> None:
        if self.im is None:
            return
        try:
            lo, hi = float(self.lo_edit.text()), float(self.hi_edit.text())
        except ValueError:
            return
        if lo >= hi:
            return
        self.im.set_clim(lo, hi)
        self.canvas.draw_idle()

    def on_hover(self, event) -> None:
        if self.arr is None or event.inaxes is not self.ax or event.xdata is None:
            return
        step = self.data.grid_step
        col, row = int(round(event.xdata / step)), int(round(event.ydata / step))
        h, w = self.arr.shape
        if 0 <= row < h and 0 <= col < w:
            val = self.arr[row, col]
            vtxt = "NaN (outside ROI)" if not np.isfinite(val) else f"{val:.6g}"
            self.hover_label.setText(
                f"x: {col * step:.4g}   y: {row * step:.4g}   "
                f"[col {col}, row {row}]   value: {vtxt}")


# --------------------------------------------------------------------------- #
# Side-by-side comparison (Stage 2)
# --------------------------------------------------------------------------- #
class ComparePanel(QWidget):
    """'Raw Ncorr' vs 'Corrected' maps with a shared colorbar and linked zoom/pan."""

    # name -> (NcorrFrame attr, Processed attr, label, is_strain)
    QUANTITIES = {
        "U": ("U", "U", "U", False),
        "V": ("V", "V", "V", False),
        "Exx": ("exx", "exx", "Exx", True),
        "Eyy": ("eyy", "eyy", "Eyy", True),
        "Exy": ("exy", "exy", "Exy", True),
    }

    def __init__(self) -> None:
        super().__init__()
        self.data: Optional[NcorrData] = None
        self.frame: Optional[NcorrFrame] = None
        self.proc: Optional[Processed] = None
        self.raw: Optional[np.ndarray] = None
        self.cor: Optional[np.ndarray] = None
        self.axes: Optional[tuple] = None
        self.ims: list = []
        self.band_lines: list = []
        self._key = None

        self.combo = QComboBox()
        self.combo.addItems(list(self.QUANTITIES))
        self.combo.currentIndexChanged.connect(lambda _i: self.refresh())

        self.lo_edit, self.hi_edit = bounds_edit(), bounds_edit()
        for e in (self.lo_edit, self.hi_edit):
            e.editingFinished.connect(self.apply_bounds)
        auto_btn = QPushButton("Auto")
        auto_btn.clicked.connect(self.auto_bounds)
        self.lock_chk = QCheckBox("Lock bounds on recalculation")
        self.sync_chk = QCheckBox("Sync colorbars")
        self.sync_chk.setChecked(True)
        self.sync_chk.toggled.connect(self._on_sync_toggled)

        self.raw_stats = QLabel("-")
        self.cor_stats = QLabel("-")
        for lab in (self.raw_stats, self.cor_stats):
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.hover_label = QLabel(NO_HOVER)
        self.hover_label.setStyleSheet("font-family: Consolas, monospace;")

        self.fig = make_figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = make_toolbar(self.canvas, self)
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("axes_leave_event",
                                lambda _e: self.hover_label.setText(NO_HOVER))

        top = QHBoxLayout()
        top.addWidget(QLabel("Quantity:"))
        top.addWidget(self.combo)
        top.addSpacing(20)
        top.addWidget(QLabel("Lowerbound:"))
        top.addWidget(self.lo_edit)
        top.addWidget(QLabel("Upperbound:"))
        top.addWidget(self.hi_edit)
        top.addWidget(auto_btn)
        top.addWidget(self.lock_chk)
        top.addWidget(self.sync_chk)
        top.addStretch(1)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.raw_stats)
        layout.addWidget(self.cor_stats)
        layout.addWidget(self.hover_label)

    # ------------------------------------------------------------------ #
    def set_state(self, data: Optional[NcorrData], frame: Optional[NcorrFrame],
                  proc: Optional[Processed]) -> None:
        if frame is not self.frame:  # different file / frame: force a full rebuild
            self._key = None
        self.data, self.frame, self.proc = data, frame, proc
        self.refresh()

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        raw_attr, proc_attr, _, _ = self.QUANTITIES[self.combo.currentText()]
        nan = np.full(self.frame.U.shape, np.nan)
        raw = getattr(self.frame, raw_attr)
        cor = getattr(self.proc, proc_attr) if self.proc is not None else None
        return (nan if raw is None else raw), (nan if cor is None else cor)

    def refresh(self) -> None:
        if self.data is None or self.frame is None:
            self.fig.clear()
            self.axes = None
            self.ims = []
            self.band_lines = []
            self.raw = self.cor = None
            self._key = None
            for w in (self.lo_edit, self.hi_edit):
                w.clear()
            self.raw_stats.setText("-")
            self.cor_stats.setText("-")
            self.hover_label.setText(NO_HOVER)
            self.canvas.draw_idle()
            return
        self.raw, self.cor = self._arrays()
        key = (id(self.frame), self.combo.currentText(), self.sync_chk.isChecked())
        if self.axes is None or key != self._key:
            self._rebuild()
            self._key = key
        else:
            self._update_in_place()

    def _on_sync_toggled(self, synced: bool) -> None:
        for w in (self.lo_edit, self.hi_edit, self.lock_chk):
            w.setEnabled(synced)
        self.refresh()

    def _bounds_for_update(self) -> tuple[float, float]:
        if self.lock_chk.isChecked():
            try:
                lo, hi = float(self.lo_edit.text()), float(self.hi_edit.text())
                if lo < hi:
                    return lo, hi
            except ValueError:
                pass
        return finite_range(self.raw, self.cor)

    def _band_rows(self) -> list[float]:
        if self.proc is None:
            return []
        c = self.proc.correction
        return [c.top_edge * self.data.grid_step, c.bot_edge * self.data.grid_step]

    def _draw_band_lines(self) -> None:
        for ln in self.band_lines:
            ln.remove()
        self.band_lines = []
        for ax in self.axes:
            for y in self._band_rows():
                self.band_lines.append(ax.axhline(y, color="k", ls="--", lw=1.0))

    def _rebuild(self) -> None:
        _, _, label, is_strain = self.QUANTITIES[self.combo.currentText()]
        units, step = self.data.units, self.data.grid_step
        sync = self.sync_chk.isChecked()
        lo, hi = finite_range(self.raw, self.cor)
        self.fig.clear()
        self.fig.suptitle(self.data.path.name, fontsize=10)
        ax_r, ax_c = self.fig.subplots(1, 2, sharex=True, sharey=True)
        self.axes = (ax_r, ax_c)
        self.ims = []
        self.band_lines = []
        extent = image_extent(self.raw.shape, step)
        cb_label = label + ("" if is_strain else f" [{units}]")
        for ax, arr, title in ((ax_r, self.raw, "Raw Ncorr"), (ax_c, self.cor, "Corrected")):
            vlo, vhi = (lo, hi) if sync else finite_range(arr)
            im = ax.imshow(arr, cmap="jet", vmin=vlo, vmax=vhi, interpolation="nearest",
                           extent=extent)
            ax.set_facecolor("#e8e8e8")
            ax.set_title(f"{title}: {label}")
            ax.set_xlabel(f"x [{units}]")
            self.ims.append(im)
        self._draw_band_lines()
        ax_r.set_ylabel(f"y [{units}]")
        if sync:
            cb = self.fig.colorbar(self.ims[1], ax=list(self.axes), location="right",
                                   shrink=0.85)
            cb.set_label(cb_label)
        else:
            for ax, im in zip(self.axes, self.ims):
                self.fig.colorbar(im, ax=ax, shrink=0.85).set_label(cb_label)
        lim = roi_limits(self.frame.roi, step)
        if lim:
            ax_r.set_xlim(*lim[0])
            ax_r.set_ylim(*lim[1])
        self.toolbar.update()
        self._set_texts(lo, hi)
        self.canvas.draw_idle()

    def _update_in_place(self) -> None:
        lo, hi = self._bounds_for_update()
        for im, arr in zip(self.ims, (self.raw, self.cor)):
            im.set_data(arr)
            im.set_clim(*((lo, hi) if self.sync_chk.isChecked() else finite_range(arr)))
        self._draw_band_lines()
        self._set_texts(lo, hi)
        self.canvas.draw_idle()

    def _set_texts(self, lo: float, hi: float) -> None:
        if self.sync_chk.isChecked():
            self.lo_edit.setText(f"{lo:.6g}")
            self.hi_edit.setText(f"{hi:.6g}")
        else:
            self.lo_edit.clear()
            self.hi_edit.clear()
        self.raw_stats.setText("Raw Ncorr:  " + stats_text(self.raw))
        self.cor_stats.setText("Corrected:  " + stats_text(self.cor))

    def auto_bounds(self) -> None:
        if self.raw is None:
            return
        if not self.sync_chk.isChecked():
            self.refresh()
            return
        lo, hi = finite_range(self.raw, self.cor)
        self.lo_edit.setText(f"{lo:.6g}")
        self.hi_edit.setText(f"{hi:.6g}")
        self.apply_bounds()

    def apply_bounds(self) -> None:
        if not self.ims or not self.sync_chk.isChecked():
            return
        try:
            lo, hi = float(self.lo_edit.text()), float(self.hi_edit.text())
        except ValueError:
            return
        if lo >= hi:
            return
        for im in self.ims:
            im.set_clim(lo, hi)
        self.canvas.draw_idle()

    def on_hover(self, event) -> None:
        if self.axes is None or event.inaxes not in self.axes or event.xdata is None:
            return
        step = self.data.grid_step
        col, row = int(round(event.xdata / step)), int(round(event.ydata / step))
        h, w = self.raw.shape
        if 0 <= row < h and 0 <= col < w:
            def fmt(a: np.ndarray) -> str:
                v = a[row, col]
                return "NaN" if not np.isfinite(v) else f"{v:.6g}"
            self.hover_label.setText(
                f"x: {col * step:.4g}   y: {row * step:.4g}   [col {col}, row {row}]   "
                f"raw: {fmt(self.raw)}   corrected: {fmt(self.cor)}")


# --------------------------------------------------------------------------- #
# Kirsch profile: 3 datasets (subset radii) x 3 strain radii parameter matrix
# --------------------------------------------------------------------------- #
DATASET_COLORS = ("#0072B2", "#D55E00", "#009E73")
RADIUS_STYLES = ("-", "--", ":")
RADIUS_STYLE_NAMES = ("solid", "dashed", "dotted")
MAX_FILES = 3
DEFAULT_RADII = (10, 18, 25)
TABLE_HEADERS = ("Dataset / Subset Radius", "Strain Radius", "Eyy_nom",
                 "K (top-3 near-edge)", "K (peak, \u03b8 = 90\u00b0)",
                 "RMSE vs Kirsch", "MAE vs Kirsch")
TABLE_TOOLTIPS = (
    "Dataset slot and the subset radius read from the Ncorr metadata.",
    "Strain radius [grid steps] used to recompute Eyy.",
    "Nominal strain: mean recomputed Eyy over the top and bottom far-field bands.",
    "Mean of the 3 highest Eyy / Eyy_nom values with 1.0 <= r/a <= 1.35.",
    "Maximum of the Eyy / Eyy_nom profile along theta = 90 deg.",
    "Root-mean-square difference to Kirsch Formula (3) over the sampled r/a points.",
    "Mean absolute difference to Kirsch Formula (3) over the sampled r/a points.",
)
HIGHLIGHT_BG = QColor("#fff3b0")


class KirschPanel(QWidget):
    """Eyy / Eyy_nom vs r/a for up to 3 datasets x 3 strain radii vs Kirsch Formula (3)."""

    def __init__(self, load_cb: Callable[[int], None],
                 clear_cb: Callable[[int], None]) -> None:
        super().__init__()
        # The three dataset slots are shared with the main window (load / clear callbacks).
        self._load_cb, self._clear_cb = load_cb, clear_cb
        self.slots: list[Optional[NcorrData]] = [None, None, None]
        self.frame_idxs: list[int] = [0, 0, 0]
        self.params: Optional[Params] = None
        self._param_sig: tuple = ()
        self._cache: dict[int, dict] = {}
        self._dirty = True
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.refresh)

        # ---- top control bar ------------------------------------------------
        bar = QGroupBox("Parameter matrix: datasets (subset radius) x strain radii")
        grid = QGridLayout(bar)
        grid.setVerticalSpacing(2)
        self.vis_chks: list[QCheckBox] = []
        self.slot_labels: list[QLabel] = []
        self.load_btns: list[Optional[QPushButton]] = [None, None, None]
        self.clear_btns: list[Optional[QPushButton]] = [None, None, None]
        self.radius_spins: list[QSpinBox] = []
        for i in range(3):
            chk = QCheckBox(f"Dataset {i + 1}")
            chk.setChecked(True)
            chk.setStyleSheet(f"QCheckBox {{ color: {DATASET_COLORS[i]}; font-weight: bold; }}")
            chk.setToolTip("Show / hide this dataset in the plot.")
            chk.toggled.connect(self._on_visibility_changed)
            self.vis_chks.append(chk)
            lab = QLabel()
            lab.setMinimumWidth(330)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.slot_labels.append(lab)
            grid.addWidget(chk, i, 0)
            grid.addWidget(lab, i, 1)
            if i > 0:
                load = QPushButton("Load...")
                clear = QPushButton("Clear")
                load.clicked.connect(lambda _c=False, k=i: self._load_cb(k))
                clear.clicked.connect(lambda _c=False, k=i: self._clear_cb(k))
                self.load_btns[i], self.clear_btns[i] = load, clear
                grid.addWidget(load, i, 2)
                grid.addWidget(clear, i, 3)
            spin = QSpinBox()
            spin.setRange(1, 100)
            spin.setValue(DEFAULT_RADII[i])
            spin.setToolTip("Strain radius [grid steps], applied to every loaded dataset.")
            spin.valueChanged.connect(lambda _v: self._timer.start())
            self.radius_spins.append(spin)
            rl = QLabel(f"Strain R{i + 1} ({RADIUS_STYLE_NAMES[i]}):")
            grid.addWidget(rl, i, 5, Qt.AlignRight)
            grid.addWidget(spin, i, 6)
        grid.setColumnMinimumWidth(4, 30)
        grid.setColumnStretch(7, 1)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #b00000;")

        # ---- plot -----------------------------------------------------------
        self.fig = make_figure()
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(200)
        self.toolbar = make_toolbar(self.canvas, self)
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self._popup: Optional[QDialog] = None
        self.popup_btn = QPushButton("Open plot in separate window")
        self.popup_btn.setToolTip(
            "Open this plot in a larger window with a navigation / save toolbar "
            "(double-click on the plot does the same).")
        self.popup_btn.clicked.connect(self.open_plot_window)

        # ---- table + export -------------------------------------------------
        self.table = QTableWidget(9, len(TABLE_HEADERS))
        self.table.setHorizontalHeaderLabels(TABLE_HEADERS)
        for c, tip in enumerate(TABLE_TOOLTIPS):
            self.table.horizontalHeaderItem(c).setToolTip(tip)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + 9 * 22 + 2)
        self.export_btn = QPushButton("Export 3x3 Matrix CSV...")
        self.export_btn.clicked.connect(self.export_csv)
        self.export_btn.setEnabled(False)

        bottom = QHBoxLayout()
        bottom.addWidget(self.table, 1)
        side = QVBoxLayout()
        side.addStretch(1)
        side.addWidget(self.export_btn)
        bottom.addLayout(side)

        layout = QVBoxLayout(self)
        layout.addWidget(bar)
        layout.addWidget(self.status_label)
        tool_row = QHBoxLayout()
        tool_row.addWidget(self.toolbar)
        tool_row.addWidget(self.popup_btn)
        tool_row.addStretch(1)
        layout.addLayout(tool_row)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(bottom)
        self._update_labels()
        self._draw_plot()
        self._fill_table()

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    def _slot_data(self, i: int) -> Optional[NcorrData]:
        return self.slots[i]

    def set_state(self, slots: list[Optional[NcorrData]], frame_idxs: list[int],
                  params: Optional[Params]) -> None:
        """Called by the main window after every (re)calculation / file change."""
        for i in range(3):
            if slots[i] is not self.slots[i]:  # loaded / replaced / cleared
                self._cache.pop(i, None)
                if slots[i] is not None:
                    self.vis_chks[i].setChecked(True)
        self.slots, self.frame_idxs, self.params = list(slots), list(frame_idxs), params
        self._param_sig = () if params is None else tuple(
            v for k, v in asdict(params).items() if k != "strain_radius")
        self._dirty = True
        if self.isVisible():
            self.refresh()
        else:
            self._update_labels()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def _on_visibility_changed(self, _checked: bool) -> None:
        self._draw_plot()

    # ------------------------------------------------------------------ #
    # Computation (cached per dataset; strain radii cached individually)
    # ------------------------------------------------------------------ #
    def refresh(self) -> None:
        self._timer.stop()
        self._dirty = False
        if self.params is not None and any(d is not None for d in self.slots):
            radii = [s.value() for s in self.radius_spins]
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                for i in range(3):
                    self._compute_slot(i, radii)
            finally:
                QApplication.restoreOverrideCursor()
        else:
            self._cache.clear()
        self._update_labels()
        self._draw_plot()
        self._fill_table()

    def _compute_slot(self, i: int, radii: list[int]) -> None:
        data = self._slot_data(i)
        if data is None:
            self._cache.pop(i, None)
            return
        fi = min(self.frame_idxs[i], data.n_frames - 1)
        frame = data.frames[fi]
        sig = (id(data), fi, self._param_sig)
        entry = self._cache.get(i)
        if entry is None or entry["sig"] != sig:
            entry = {"sig": sig, "corr": None, "hole": None, "profiles": {}, "error": None}
            self._cache[i] = entry
            try:
                entry["hole"] = detect_hole(frame.roi)
                entry["corr"] = correct_frame(data, frame, self.params)
            except (ValueError, CorrectionError) as exc:
                entry["error"] = str(exc)
        if entry["error"]:
            return
        for r in set(radii):
            if r not in entry["profiles"]:
                entry["profiles"][r] = compute_kirsch_profile(
                    data, frame, entry["corr"], entry["hole"], self.params, r)

    def _result(self, i: int, k: int) -> Optional[ProfileResult]:
        entry = self._cache.get(i)
        if entry is None or entry["error"]:
            return None
        return entry["profiles"].get(self.radius_spins[k].value())

    # ------------------------------------------------------------------ #
    # Views
    # ------------------------------------------------------------------ #
    def _update_labels(self) -> None:
        errors = []
        for i in range(3):
            data = self._slot_data(i)
            lab, chk = self.slot_labels[i], self.vis_chks[i]
            if data is None:
                lab.setText("(empty)" if i else "No file loaded.")
                lab.setStyleSheet("color: #888888;")
                lab.setToolTip("")
            else:
                lab.setText(f"{data.path.name}   |   Subset Radius: {data.subset_radius}")
                lab.setStyleSheet("")
                lab.setToolTip(str(data.path))
            chk.setEnabled(data is not None)
            if i > 0:
                self.clear_btns[i].setEnabled(data is not None)
            entry = self._cache.get(i)
            if entry is not None and entry["error"]:
                errors.append(f"Dataset {i + 1}: {entry['error']}")
        self.status_label.setText("   ".join(errors))

    def _on_canvas_click(self, event) -> None:
        if event.dblclick and event.button == 1:
            self.open_plot_window()

    def open_plot_window(self) -> None:
        """Show a snapshot of the current profile plot in a larger, non-modal window."""
        if self._popup is not None:
            self._popup.close()
        dlg = QDialog(self)
        dlg.setWindowTitle("Strain profile along \u03b8 = 90\u00b0")
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        dlg.resize(1200, 850)
        fig = Figure(figsize=(12, 8.5), layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        toolbar = make_toolbar(canvas, dlg)
        lay = QVBoxLayout(dlg)
        lay.addWidget(toolbar)
        lay.addWidget(canvas, 1)
        self._render_plot(fig)
        dlg.destroyed.connect(lambda *_: setattr(self, "_popup", None))
        self._popup = dlg
        dlg.show()

    def _draw_plot(self) -> None:
        self._render_plot(self.fig)
        self.toolbar.update()
        self.canvas.draw_idle()

    def _render_plot(self, fig: Figure) -> None:
        fig.clear()
        ax = fig.add_subplot(111)
        rho = np.arange(1.0, 3.5 + 1e-9, 0.02)
        ax.plot(rho, kirsch_ratio(rho), color="black", lw=3.2, zorder=5)
        ax.axvline(1.0, color="0.6", lw=0.8, ls="-", zorder=1)
        ax.axhline(1.0, color="0.6", lw=0.8, ls="-", zorder=1)

        handles = [Line2D([], [], color="black", lw=3.2, label="Kirsch, Formula (3)")]
        for i in range(3):
            data = self._slot_data(i)
            if data is None or not self.vis_chks[i].isChecked():
                continue
            handles.append(Line2D([], [], color=DATASET_COLORS[i], lw=2.2,
                                  label=f"Dataset {i + 1} (subset R = {data.subset_radius})"))
            for k in range(3):
                res = self._result(i, k)
                if res is not None:
                    ax.plot(res.rho, res.ratio, color=DATASET_COLORS[i], ls=RADIUS_STYLES[k],
                            lw=1.8, zorder=3)
        for k in range(3):
            handles.append(Line2D([], [], color="0.3", ls=RADIUS_STYLES[k], lw=1.8,
                                  label=f"Strain R{k + 1} = {self.radius_spins[k].value()}"))

        ax.set_xlim(0.9, 3.5)
        ax.set_xlabel("r / a")
        ax.set_ylabel("Eyy / Eyy_nom")
        ax.set_title("Strain profile along \u03b8 = 90\u00b0 (normalized by nominal strain)")
        ax.grid(True, color="0.9", lw=0.6, zorder=0)
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.92)

    def _fill_table(self) -> None:
        results: list[Optional[ProfileResult]] = []
        for i in range(3):
            for k in range(3):
                results.append(self._result(i, k))
        rmse = [r.rmse if r is not None and np.isfinite(r.rmse) else np.inf for r in results]
        best = int(np.argmin(rmse)) if np.isfinite(min(rmse)) else -1

        def fmt(x: float, spec: str) -> str:
            return "-" if not np.isfinite(x) else format(x, spec)

        for row, res in enumerate(results):
            i, k = divmod(row, 3)
            data = self._slot_data(i)
            if data is None:
                first = f"Dataset {i + 1} / -"
            else:
                first = f"Dataset {i + 1} / Subset R = {data.subset_radius}"
            cells = [first, str(self.radius_spins[k].value())]
            if res is None:
                cells += ["-"] * 5
            else:
                cells += [fmt(res.eyy_nom, ".3e"), fmt(res.k_near, ".3f"),
                          fmt(res.k_peak, ".3f"), fmt(res.rmse, ".4f"),
                          fmt(res.mae, ".4f")]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignVCenter | (Qt.AlignLeft if c == 0 else Qt.AlignCenter))
                font = QFont(item.font())
                if data is None or res is None:
                    item.setForeground(QBrush(QColor("#aaaaaa")))
                elif c == 0:
                    item.setForeground(QBrush(QColor(DATASET_COLORS[i])))
                    font.setBold(True)
                if row == best:
                    item.setBackground(QBrush(HIGHLIGHT_BG))
                    font.setBold(True)
                item.setFont(font)
                self.table.setItem(row, c, item)
        self.export_btn.setEnabled(any(r is not None for r in results))

    # ------------------------------------------------------------------ #
    def export_csv(self) -> None:
        first = next((d for d in self.slots if d is not None), None)
        if first is None:
            return
        base = default_data_dir() / (first.path.stem + "_kirsch_matrix.csv")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3x3 Matrix CSV", str(base), "CSV files (*.csv)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".csv":
            p = p.with_suffix(".csv")
        try:
            self.write_csv(p)
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", f"{type(exc).__name__}: {exc}")
            return
        QMessageBox.information(self, "Export", f"Written:\n{p}")

    def write_csv(self, path: Path) -> None:
        header = ["dataset", "file", "subset_radius", "strain_radius", "Eyy_nom",
                  "K_top3_near_edge", "K_peak_theta90", "RMSE_vs_Kirsch", "MAE_vs_Kirsch",
                  "n_profile_points"]
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i in range(3):
                data = self._slot_data(i)
                for k in range(3):
                    res = self._result(i, k)
                    if data is None or res is None:
                        continue
                    w.writerow([f"Dataset {i + 1}", data.path.name, data.subset_radius,
                                res.strain_radius, f"{res.eyy_nom:.6e}", f"{res.k_near:.6f}",
                                f"{res.k_peak:.6f}", f"{res.rmse:.6f}", f"{res.mae:.6f}",
                                res.n_points])


# --------------------------------------------------------------------------- #
WORKFLOW_HTML = (
    "<ol style='margin:0; padding-left:16px'>"
    "<li><b>ROI masking</b> \u2013 only points inside the Ncorr region of interest are "
    "used; outside points stay empty (NaN).</li>"
    "<li><b>Smoothing U and V</b> \u2013 Gaussian filter (sigma) inside the ROI to reduce "
    "noise.</li>"
    "<li><b>Identifying camera / setup artifacts</b> \u2013 the raw Ncorr U and V are "
    "<i>measured displacement fields</i> (not deformations). They combine the true "
    "specimen displacements (rigid motion + elastic deformation) with camera / setup "
    "artifacts: rigid shifts <i>u0</i>, <i>v0</i>; in-plane rotation <i>theta</i>; "
    "apparent scale changes <i>c0x</i> (in U) and <i>c0y</i> (in V); and out-of-plane "
    "tilt <i>cx</i>, <i>cy</i> (linear gradients across the field). In the far-field "
    "top and bottom bands (away from the hole, dashed lines in the plots) the true "
    "displacement field is dominated by a simple uniform elastic stretch, so these "
    "artifact terms can be estimated by least-squares fitting of U and V in those "
    "bands.</li>"
    "<li><b>Separating and removing the artifacts</b> \u2013 the fitted models are "
    "evaluated over the whole ROI, giving artifact fields U<sub>fake</sub> and "
    "V<sub>fake</sub>. They are subtracted: U<sub>clean</sub> = U \u2212 U<sub>fake</sub>, "
    "V<sub>clean</sub> = V \u2212 V<sub>fake</sub>. Only the enabled corrections are "
    "fitted and removed. The fit results are listed under Diagnostics.</li>"
    "<li><b>Strain recomputation</b> \u2013 Green-Lagrangian Exx, Eyy, Exy are computed from "
    "the cleaned U<sub>clean</sub>, V<sub>clean</sub> by local plane fitting within the "
    "strain radius.</li>"
    "<li><b>Kirsch comparison</b> \u2013 Eyy / Eyy_nom along the line through the hole "
    "centre is compared with the Kirsch solution; K = peak strain concentration "
    "(see Kirsch Profile tab).</li></ol>"
)

DIAG_HELP_TIP = (
    "Results of the far-field fit (see the legend below the readout). 'off' means the "
    "matching correction is disabled.")
DIAG_HELP_HTML = (
    "<b>eps_theo</b>: expected strain from the load.<br>"
    "<b>eps_0</b>: far-field strain fitted from the data (Auto mode).<br>"
    "<b>c_0 / c_0x, c_0y</b>: fake stretch from out-of-plane motion (known-load mode: "
    "separate for U and V).<br>"
    "<b>theta</b>: in-plane rotation removed.<br>"
    "<b>u0, v0</b>: rigid shift in x and y removed.<br>"
    "<b>c_x, c_y</b>: out-of-plane tilt terms removed.<br>"
    "<b>band points</b>: number of far-field points used in the fit (more = more reliable).<br>"
    "<b>fit RMS residual</b>: typical misfit left in the bands; small = the model "
    "explains the far field well."
)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DIC Ncorr Post-Processor")
        self.resize(1500, 1000)
        # Up to MAX_FILES loaded .mat files; one of them is 'active' (shown on Tab 1,
        # described by the metadata / diagnostics, used by Verify and Export).
        self.slots: list[Optional[NcorrData]] = [None] * MAX_FILES
        self.frame_idxs: list[int] = [0] * MAX_FILES
        self.proc: Optional[Processed] = None  # result for the active file
        self.active = 0

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.recalculate)

        self.frame_combo = QComboBox()
        self.frame_combo.currentIndexChanged.connect(self.on_frame_changed)
        self.frame_label = QLabel("Frame:")
        self.frame_label.setVisible(False)
        self.frame_combo.setVisible(False)

        files_box = QGroupBox("Loaded .mat files (up to 3) - select one to view on Tab 1")
        fgrid = QGridLayout(files_box)
        fgrid.setVerticalSpacing(2)
        self.slot_group = QButtonGroup(self)
        self.slot_radios: list[QRadioButton] = []
        self.slot_file_labels: list[QLabel] = []
        self.slot_load_btns: list[QPushButton] = []
        self.slot_clear_btns: list[QPushButton] = []
        for i in range(MAX_FILES):
            radio = QRadioButton(f"File {i + 1}")
            radio.setStyleSheet(f"QRadioButton {{ color: {DATASET_COLORS[i]}; font-weight: bold; }}")
            radio.setToolTip("Show this file's original and improved images on Tab 1.")
            self.slot_group.addButton(radio, i)
            lab = QLabel()
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            load = QPushButton("Load...")
            clear = QPushButton("Clear")
            load.clicked.connect(lambda _c=False, k=i: self.open_slot_dialog(k))
            clear.clicked.connect(lambda _c=False, k=i: self.clear_slot(k))
            self.slot_radios.append(radio)
            self.slot_file_labels.append(lab)
            self.slot_load_btns.append(load)
            self.slot_clear_btns.append(clear)
            fgrid.addWidget(radio, i, 0)
            fgrid.addWidget(lab, i, 1)
            fgrid.addWidget(load, i, 2)
            fgrid.addWidget(clear, i, 3)
        fgrid.setColumnStretch(1, 1)
        self.slot_group.idToggled.connect(self._on_slot_selected)
        fgrid.addWidget(self.frame_label, 0, 4, Qt.AlignRight)
        fgrid.addWidget(self.frame_combo, 0, 5)

        top = QHBoxLayout()
        top.addWidget(files_box, 1)

        self.meta_labels: dict[str, QLabel] = {}
        meta_box = QGroupBox("File metadata")
        keys = ["MAT format", "Grid size (h x w)", "Subset spacing", "Subset radius",
                "pixtounits", "Units", "Grid step", "Strain radius",
                "Valid ROI points", "Frames"]
        grid = QHBoxLayout()
        left, right = QFormLayout(), QFormLayout()
        for i, k in enumerate(keys):
            lab = QLabel("-")
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.meta_labels[k] = lab
            (left if i < len(keys) // 2 else right).addRow(k + ":", lab)
        grid.addLayout(left)
        grid.addSpacing(40)
        grid.addLayout(right)
        grid.addStretch(1)
        meta_box.setLayout(grid)
        info_row = QHBoxLayout()
        info_row.addWidget(meta_box, 0)
        info_row.addWidget(self._build_workflow_box(), 1)

        self.compare_panel = ComparePanel()
        self.kirsch_panel = KirschPanel(self.open_slot_dialog, self.clear_slot)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.compare_panel, "Original vs. Improved Images")
        self.tabs.addTab(self.kirsch_panel, "Kirsch Profile")

        right_col = QVBoxLayout()
        right_col.addLayout(top)
        right_col.addLayout(info_row)
        right_col.addWidget(self.tabs, 1)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.addWidget(self._build_controls())
        lay.addLayout(right_col, 1)
        self.setCentralWidget(central)
        self._set_controls_enabled(False)
        self._update_slot_widgets()

    # ------------------------------------------------------------------ #
    def _build_controls(self) -> QWidget:
        box = QGroupBox("Correction controls")
        box.setFixedWidth(300)
        v = QVBoxLayout(box)

        form = QFormLayout()
        self.nu_spin = QDoubleSpinBox()
        self.nu_spin.setRange(-0.99, 0.499)
        self.nu_spin.setDecimals(3)
        self.nu_spin.setSingleStep(0.01)
        self.nu_spin.setValue(0.33)
        self.top_spin = QDoubleSpinBox()
        self.bot_spin = QDoubleSpinBox()
        for s in (self.top_spin, self.bot_spin):
            s.setRange(1.0, 45.0)
            s.setDecimals(1)
            s.setSingleStep(1.0)
            s.setSuffix(" %")
            s.setValue(15.0)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.0, 5.0)
        self.sigma_spin.setDecimals(2)
        self.sigma_spin.setSingleStep(0.1)
        self.sigma_spin.setValue(1.5)
        self.radius_spin = QSpinBox()
        self.radius_spin.setRange(1, 100)
        self.radius_spin.setValue(15)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Auto (Poisson only, isotropic c0)",
                                  "Known Load (F, E, W, t)"])
        self.mode_combo.setCurrentIndex(1)
        self.mode_combo.setToolTip(
            "Auto: the far-field strain eps_0 is fitted from the data (only Poisson's ratio is used).\n"
            "Known Load: the expected strain is computed from F, E, W, t and held fixed, "
            "which makes the fit more stable.")
        form.addRow("Calibration mode:", self.mode_combo)
        form.addRow(caption("Auto = fit the far-field strain from the data. "
                            "Known Load = compute it from the test load below."))
        self.load_widgets: list[QWidget] = []
        self.load_spins: dict[str, QDoubleSpinBox] = {}
        for key, label, default, dec, hint in (
                ("F", "Force F [N]:", 8000.0, 1, "Tensile force applied to the specimen."),
                ("E", "Young's modulus E [GPa]:", 68.9, 2,
                 "Material stiffness: stress needed per unit strain."),
                ("W", "Width W [mm]:", 48.0, 3, "Specimen width (cross-section)."),
                ("t", "Thickness t [mm]:", 4.0, 3, "Specimen thickness (cross-section).")):
            s = QDoubleSpinBox()
            s.setRange(1e-6, 1e9)
            s.setDecimals(dec)
            s.setValue(default)
            s.setToolTip(hint)
            self.load_spins[key] = s
            form.addRow(label, s)
            cap = caption(hint)
            form.addRow(cap)
            self.load_widgets += [s, form.labelForField(s), cap]
        self.eps_theo_label = QLabel()
        self.eps_theo_label.setToolTip("Expected far-field strain = F / (E * W * t).")
        form.addRow("eps_theo:", self.eps_theo_label)
        cap = caption("Expected far-field strain = F / (E\u00b7W\u00b7t); used as the nominal strain.")
        form.addRow(cap)
        self.load_widgets += [self.eps_theo_label, form.labelForField(self.eps_theo_label), cap]

        def add_param(label: str, widget: QWidget, hint: str, tip: str = "") -> None:
            widget.setToolTip(tip or hint)
            form.addRow(label, widget)
            form.addRow(caption(hint))

        add_param("Poisson's ratio nu:", self.nu_spin,
                  "Ratio of lateral to axial strain of the material; sets how much U "
                  "(sideways) accompanies V (stretch).")
        add_param("Top band:", self.top_spin,
                  "Top share of the ROI height treated as far field (uniform strain, "
                  "away from the hole) and used for the fit.",
                  "Percent of the ROI height, measured from the top edge, used as far-field "
                  "band for the least-squares fit. Keep it clear of the hole.")
        add_param("Bottom band:", self.bot_spin,
                  "Same as the top band, measured from the bottom edge.",
                  "Percent of the ROI height, measured from the bottom edge, used as far-field "
                  "band for the least-squares fit. Keep it clear of the hole.")
        add_param("Gaussian sigma [grid]:", self.sigma_spin,
                  "Smoothing width of U and V in grid points (0 = off). Larger = less noise "
                  "but flatter peaks.")
        add_param("Strain radius [grid]:", self.radius_spin,
                  "Radius (grid points) of the local window used to compute strain from U, V. "
                  "Larger = smoother strain, coarser detail.")
        v.addLayout(form)

        self.shift_chk = QCheckBox("Shift (u0, v0) && rotation (theta)")
        self.z_chk = QCheckBox("Out-of-plane Z-scale (c0)")
        self.tilt_chk = QCheckBox("Out-of-plane tilt (cx, cy)")
        for c, hint in (
                (self.shift_chk, "Removes rigid translation (u0, v0) and in-plane rotation "
                                 "(theta) of the specimen or camera."),
                (self.z_chk, "Removes the fake stretch (c0) caused by the specimen moving "
                             "toward/away from the camera."),
                (self.tilt_chk, "Removes the fake bending-like distortion (cx, cy) caused by "
                                "out-of-plane tilt.")):
            c.setChecked(True)
            c.setToolTip(hint)
            v.addWidget(c)
            v.addWidget(caption(hint, indent=20))

        for w in (self.nu_spin, self.top_spin, self.bot_spin, self.sigma_spin, self.radius_spin,
                  *self.load_spins.values()):
            w.valueChanged.connect(self._schedule)
        for c in (self.shift_chk, self.z_chk, self.tilt_chk):
            c.toggled.connect(self._schedule)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        for s in self.load_spins.values():
            s.valueChanged.connect(self._update_eps_label)
        self._on_mode_changed()

        diag = QGroupBox("Diagnostics")
        dv = QVBoxLayout(diag)
        self.diag_label = QLabel("-")
        self.diag_label.setStyleSheet("font-family: Consolas, monospace;")
        self.diag_label.setWordWrap(True)
        self.diag_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.diag_label.setToolTip(DIAG_HELP_TIP)
        dv.addWidget(self.diag_label)
        dv.addWidget(caption(DIAG_HELP_HTML))
        v.addWidget(diag)

        self.verify_btn = QPushButton("Verify vs Ncorr strains")
        self.verify_btn.setToolTip("sigma = 0, all camera corrections off, "
                                   "Ncorr's strain radius")
        self.verify_btn.clicked.connect(self.verify)
        self.export_btn = QPushButton("Export corrected data...")
        self.export_btn.setToolTip("Save the corrected U, V and recomputed strains to a file.")
        self.export_btn.clicked.connect(self.export)
        v.addWidget(self.verify_btn)
        v.addWidget(self.export_btn)
        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(box)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(box.width() + 20)
        return scroll

    @staticmethod
    def _build_workflow_box() -> QGroupBox:
        gb = QGroupBox("Post-processing workflow (displacement matrices U, V)")
        lab = QLabel(WORKFLOW_HTML)
        lab.setWordWrap(True)
        lab.setTextFormat(Qt.RichText)
        lab.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lab.setStyleSheet("font-size: 8.5pt;")
        QVBoxLayout(gb).addWidget(lab)
        return gb

    def _on_mode_changed(self, *_args) -> None:
        known = self.mode_combo.currentIndex() == 1
        for w in self.load_widgets:
            w.setVisible(known)
        self._update_eps_label()
        self._schedule()

    def _update_eps_label(self, *_args) -> None:
        self.eps_theo_label.setText(f"{self._params().eps_theo:.4e}")

    def _set_controls_enabled(self, on: bool) -> None:
        for w in (self.mode_combo, *self.load_spins.values(), self.nu_spin, self.top_spin, self.bot_spin, self.sigma_spin,
                  self.radius_spin, self.shift_chk, self.z_chk, self.tilt_chk,
                  self.export_btn, self.verify_btn):
            w.setEnabled(on)

    def _params(self) -> Params:
        return Params(
            sigma=self.sigma_spin.value(), nu=self.nu_spin.value(),
            p_top=self.top_spin.value(), p_bot=self.bot_spin.value(),
            strain_radius=self.radius_spin.value(),
            shift_rot=self.shift_chk.isChecked(), zscale=self.z_chk.isChecked(),
            tilt=self.tilt_chk.isChecked(),
            known_load=self.mode_combo.currentIndex() == 1,
            force_N=self.load_spins["F"].value(), E_GPa=self.load_spins["E"].value(),
            width_mm=self.load_spins["W"].value(), thickness_mm=self.load_spins["t"].value())

    @property
    def data(self) -> Optional[NcorrData]:
        return self.slots[self.active]

    @property
    def frame_idx(self) -> int:
        return self.frame_idxs[self.active]

    @property
    def frame(self) -> NcorrFrame:
        return self.data.frames[self.frame_idx]

    def _schedule(self, *_args) -> None:
        if self.data is not None:
            self._timer.start()

    # ------------------------------------------------------------------ #
    def recalculate(self) -> None:
        """Recompute the active file's improved images and refresh both tabs."""
        self._timer.stop()
        if self.data is None:
            self.proc = None
            self.diag_label.setText("-")
            self.compare_panel.set_state(None, None, None)
        else:
            try:
                self.proc = process_frame(self.data, self.frame, self._params())
            except CorrectionError as exc:
                self.proc = None
                self.diag_label.setText(f"<span style='color:#b00000'>{exc}</span>")
            else:
                self.diag_label.setText(self._diag_text(self.proc))
            self.compare_panel.set_state(self.data, self.frame, self.proc)
        self.kirsch_panel.set_state(self.slots, self.frame_idxs, self._params())

    def _diag_text(self, proc: Processed) -> str:
        f = proc.correction.fit
        u = self.data.units
        en = f.enabled
        if f.known_load:
            head = [f"eps_theo (known)  = {f.eps_theo:.4e}"]
            head += ([f"c_0x (on U)       = {f.c0x:.4e}",
                      f"c_0y (on V)       = {f.c0y:.4e}"] if en["zscale"]
                     else ["c_0x, c_0y = off"])
        else:
            head = [f"eps_0 (far-field) = {f.eps0:.4e}",
                    f"c_0 (apparent)    = {f.c0:.4e}" if en["zscale"] else "c_0 = off"]
        lines = [
            *head,
            f"theta             = {f.theta_deg:.4e} deg" if en["shift_rot"] else "theta = off",
            f"u0, v0            = {f.u0:.4g}, {f.v0:.4g} {u}" if en["shift_rot"]
            else "u0, v0 = off",
            f"c_x, c_y          = {f.cx:.3e}, {f.cy:.3e} 1/{u}" if en["tilt"]
            else "c_x, c_y = off",
            f"band points       = {f.n_points}",
            f"fit RMS residual  = {f.rms_residual:.3e} {u}",
        ]
        return "<br>".join(ln.replace(" ", "&nbsp;") for ln in lines)

    def verify(self) -> None:
        if self.data is None:
            return
        if self.frame.exx is None:
            QMessageBox.information(self, "Verify", "This file has no Ncorr strains.")
            return
        r = self.data.strain_radius or self.radius_spin.value()
        res = verify_against_ncorr(self.data, self.frame, r)
        lines = [f"sigma = 0, no camera corrections, strain radius = {r}", ""]
        for k, s in res.items():
            lines.append(
                f"{k.capitalize()}: RMS diff {s['rms_diff']:.3e}, max |diff| "
                f"{s['max_abs_diff']:.3e}, relative RMS {s['rel_rms']:.2e}, "
                f"corr {s['corr']:.9f}, N {s['n']}/{s['n_ncorr']}")
        QMessageBox.information(self, "Verification vs Ncorr", "\n".join(lines))

    def export(self) -> None:
        if self.data is None:
            return
        if self.proc is None:
            self.recalculate()
        if self.proc is None:
            QMessageBox.warning(self, "Export", "No valid corrected data to export.")
            return
        base = self.data.path.with_name(self.data.path.stem + "_corrected")
        path, filt = QFileDialog.getSaveFileName(
            self, "Export corrected data", str(base),
            "NumPy archive (*.npz);;MATLAB file (*.mat);;CSV matrices (*.csv)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in (".npz", ".mat", ".csv"):
            ext = {"npz": ".npz", "mat": ".mat", "csv": ".csv"}
            p = p.with_suffix(next((e for k, e in ext.items() if f"*.{k}" in filt), ".npz"))
        try:
            written = export_results(p, self.data, self.frame, self.proc)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", f"{type(exc).__name__}: {exc}")
            return
        QMessageBox.information(self, "Export", "Written:\n" + "\n".join(str(w) for w in written))

    # ------------------------------------------------------------------ #
    def open_slot_dialog(self, slot: int) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, f"Open Ncorr .mat file for File {slot + 1}", str(default_data_dir()),
            "MATLAB files (*.mat);;All files (*)")
        if path:
            self.load_file(path, slot)

    def clear_slot(self, slot: int) -> None:
        if self.slots[slot] is None:
            return
        self.slots[slot] = None
        self.frame_idxs[slot] = 0
        if self.active == slot:
            self.active = next((i for i, d in enumerate(self.slots) if d is not None), 0)
        self._after_slots_changed()

    def _on_slot_selected(self, slot: int, checked: bool) -> None:
        if not checked or slot == self.active:
            return
        self.active = slot
        self._after_slots_changed(reload_radius=False)

    def _update_slot_widgets(self) -> None:
        self.slot_group.blockSignals(True)
        for i in range(MAX_FILES):
            data = self.slots[i]
            self.slot_radios[i].setEnabled(data is not None)
            self.slot_radios[i].setChecked(i == self.active and data is not None)
            self.slot_clear_btns[i].setEnabled(data is not None)
            self.slot_load_btns[i].setText("Load..." if data is None else "Replace...")
            lab = self.slot_file_labels[i]
            if data is None:
                lab.setText("(empty)")
                lab.setStyleSheet("color: #888888;")
                lab.setToolTip("")
            else:
                lab.setText(str(data.path))
                lab.setStyleSheet("")
                lab.setToolTip(str(data.path))
        self.slot_group.blockSignals(False)

    def _update_metadata(self) -> None:
        m = self.meta_labels
        data = self.data
        if data is None:
            for lab in m.values():
                lab.setText("-")
            self.frame_label.setVisible(False)
            self.frame_combo.setVisible(False)
            return
        h, w = data.shape
        m["MAT format"].setText(f"{data.mat_version}, root '{data.root_name}'")
        m["Grid size (h x w)"].setText(f"{h} x {w}")
        m["Subset spacing"].setText(str(data.spacing))
        m["Subset radius"].setText(str(data.subset_radius))
        m["pixtounits"].setText(f"{data.pixtounits:g}")
        m["Units"].setText(data.units)
        m["Grid step"].setText(f"{data.grid_step:g} {data.units}")
        m["Strain radius"].setText(
            "n/a" if data.strain_radius is None else str(data.strain_radius))
        m["Frames"].setText(str(data.n_frames))
        m["Valid ROI points"].setText(str(int(self.frame.roi.sum())))

        self.frame_combo.blockSignals(True)
        self.frame_combo.clear()
        self.frame_combo.addItems([str(i + 1) for i in range(data.n_frames)])
        self.frame_combo.setCurrentIndex(self.frame_idx)
        self.frame_combo.blockSignals(False)
        multi = data.n_frames > 1
        self.frame_label.setVisible(multi)
        self.frame_combo.setVisible(multi)

    def _after_slots_changed(self, reload_radius: bool = True) -> None:
        """Refresh widgets and recompute immediately after a load / replace / clear / switch."""
        data = self.data
        self._update_slot_widgets()
        self._update_metadata()
        if data is not None and reload_radius and data.strain_radius:
            self.radius_spin.blockSignals(True)
            self.radius_spin.setValue(int(data.strain_radius))
            self.radius_spin.blockSignals(False)
        self._set_controls_enabled(data is not None)
        self.verify_btn.setEnabled(data is not None and data.has_strains)
        self.recalculate()

    def load_file(self, path: str, slot: Optional[int] = None) -> bool:
        """Load a file into `slot` (default: first empty slot, else File 1)."""
        if slot is None:
            slot = next((i for i, d in enumerate(self.slots) if d is None), 0)
        try:
            data = load_ncorr_mat(path)
        except NcorrLoadError as exc:
            QMessageBox.critical(self, "Cannot load file", str(exc))
            return False
        except Exception as exc:  # unexpected: report instead of crashing the GUI
            QMessageBox.critical(
                self, "Unexpected error",
                f"Failed to read '{Path(path).name}':\n{type(exc).__name__}: {exc}")
            return False

        self.slots[slot] = data  # replaces any previous file in this slot
        self.frame_idxs[slot] = 0
        self.active = slot
        self._after_slots_changed()
        return True

    def on_frame_changed(self, idx: int) -> None:
        if self.data is not None and idx >= 0:
            self.frame_idxs[self.active] = idx
            self.show_frame(idx)

    def show_frame(self, idx: int) -> None:
        self.frame_idxs[self.active] = idx
        self.meta_labels["Valid ROI points"].setText(str(int(self.frame.roi.sum())))
        self.recalculate()
