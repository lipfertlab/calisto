# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Pieces every step page shares: canvas + inspector layout and palette-coloured plots."""
import time
import zlib

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPalette, QPen, QUndoCommand
from PySide6.QtWidgets import QHBoxLayout, QMenu, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..plotstyle import AXIS_WIDTH
from ..uiloader import load_ui

INSPECTOR_WIDTH = 320  # wide enough for the longest label + spin box; same on every page
CANVAS_MARGIN = 20     # HIG window margin; the canvas is the page's main surface


def click_clears_selection(table, event):
    """A click below the last row, or a second click on the selected row, clears the table's selection.

    Clicks on check boxes keep their normal meaning. Returns True when the click was used here.
    """
    if event.type() != QEvent.Type.MouseButtonPress:
        return False
    index = table.indexAt(event.position().toPoint())
    if not index.isValid():
        table.clearSelection()
        return False
    item = table.item(index.row(), index.column())
    checkable = item is not None and bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
    if not checkable and table.selectionModel().isRowSelected(index.row(), index.parent()):
        table.clearSelection()
        return True
    return False


def build_panes(page, canvas_ui, inspector_ui):
    """Load the page's canvas and inspector .ui files and lay them out side by side."""
    canvas = load_ui(canvas_ui)
    canvas.layout().setContentsMargins(*[CANVAS_MARGIN] * 4)
    ui = load_ui(inspector_ui)
    inspector = QScrollArea()
    inspector.setWidget(ui)
    inspector.setWidgetResizable(True)
    inspector.setFrameShape(QScrollArea.Shape.NoFrame)
    inspector.setFixedWidth(INSPECTOR_WIDTH)
    # the inspector scrolls vertically only; its contents are laid out to its width
    inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    inspector.setBackgroundRole(QPalette.ColorRole.Window)
    row = QHBoxLayout(page)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(0)
    row.addWidget(canvas, 1)
    row.addWidget(inspector)
    return canvas, ui, inspector


class OpaqueGridAxis(pg.AxisItem):
    """Axis whose faded grid lines are pre-mixed with the background instead of drawn translucent.

    Same look on the plot background, but Qt no longer alpha-blends every grid line across the plot,
    which was most of the time a plot repaint took.
    """

    def generateDrawSpecs(self, p):
        specs = super().generateDrawSpecs(p)
        if specs is None:
            return specs
        axis_spec, tick_specs, text_specs = specs
        base = QPalette().color(QPalette.ColorRole.Base)
        opaque = []
        for pen, p1, p2 in tick_specs:
            colour = pen.color()
            if colour.alpha() < 255:
                a = colour.alphaF()
                pen = QPen(pen)
                pen.setColor(QColor.fromRgbF(*(a * c + (1 - a) * b for c, b in
                                               zip(colour.getRgbF()[:3], base.getRgbF()[:3]))))
            opaque.append((pen, p1, p2))
        return axis_spec, opaque, text_specs


class Envelope:
    """Min/max pyramid of a long time series, so a redraw costs about one min/max pair per pixel column.

    Level k holds the minimum and maximum of every block of 4**k samples (NaNs ignored). A view that
    needs bins of `ds` samples (a power of 2) starts from the largest level with 4**k <= ds and merges
    at most two blocks per bin. Bins are fixed in sample index, so panning does not make them shimmer.
    The drawn result is the same per-bin max/min envelope pyqtgraph's "peak" downsampling draws.
    """

    STEP = 4

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.levels = []  # (factor, mins, maxs)
        lo = hi = np.asarray(y, dtype=float)
        factor = 1
        while lo.size >= 2 * self.STEP:
            n = -(-lo.size // self.STEP) * self.STEP
            lo = np.pad(lo, (0, n - lo.size), constant_values=np.nan).reshape(-1, self.STEP)
            hi = np.pad(hi, (0, n - hi.size), constant_values=np.nan).reshape(-1, self.STEP)
            with np.errstate(invalid="ignore"):
                lo, hi = np.fmin.reduce(lo, axis=1), np.fmax.reduce(hi, axis=1)
            factor *= self.STEP
            self.levels.append((factor, lo, hi))

    def view(self, x_lo, x_hi, pixels):
        """x and y to draw for the time range [x_lo, x_hi] on a plot `pixels` wide."""
        x, y = self.x, self.y
        i = max(int(np.searchsorted(x, x_lo)) - 1, 0)
        j = min(int(np.searchsorted(x, x_hi, side="right")) + 1, x.size)
        # bins: the largest power of 2 that still gives at least one bin (a min/max pair) per pixel column
        ds = 1 << max(int(np.floor(np.log2(max((j - i) / max(pixels, 1), 1)))), 0)
        if ds < 2 or not self.levels:
            return x[i:j], y[i:j]
        i, j = i // ds * ds, -(-j // ds) * ds  # whole bins
        factor, lo, hi = max((lv for lv in self.levels if lv[0] <= ds), key=lambda lv: lv[0],
                             default=(1, np.asarray(y, dtype=float), np.asarray(y, dtype=float)))
        r = ds // factor
        a, b = i // factor, min(j // factor, lo.size)
        b = a + (b - a) // r * r
        with np.errstate(invalid="ignore"):
            lo = np.fmin.reduce(lo[a:b].reshape(-1, r), axis=1)
            hi = np.fmax.reduce(hi[a:b].reshape(-1, r), axis=1)
        centre = np.minimum(np.arange(lo.size) * ds + i + ds // 2, x.size - 1)
        xs = np.repeat(x[centre], 2)
        ys = np.empty(2 * lo.size)
        ys[0::2], ys[1::2] = hi, lo
        return xs, ys


def style_axis(axis):
    """Axis line, ticks and labels in palette colours (also for colour bars, which have their own axis)."""
    pal = QPalette()
    # Mid is nearly the background colour in dark mode: mix text into the background instead
    base, text = pal.color(QPalette.ColorRole.Base), pal.color(QPalette.ColorRole.Text)
    ink = QColor.fromRgbF(*(0.4 * b + 0.6 * t for b, t in zip(base.getRgbF()[:3], text.getRgbF()[:3])))
    axis.setPen(pg.mkPen(ink, width=AXIS_WIDTH))
    axis.setTickPen(pg.mkPen(ink, width=1))  # the grid is drawn with the tick pen: keep it hairline
    axis.setTextPen(text)


class PalettePlot(pg.PlotWidget):
    """A pyqtgraph plot in the palette's colours; recolours itself when light/dark mode changes.

    Navigation (same in every plot): vertical scroll or the wheel zooms around the pointer, horizontal
    trackpad scroll pans, Left/Right pan by 20 %, Home fits all. With time_axis=True zooming changes
    time only and the y axis fits the data that is visible.
    """

    ZOOM_PER_PIXEL = 0.004              # trackpad: pixel deltas
    ZOOM_PER_DEGREE = np.log(1.15) / 15  # mouse wheel: 15 degrees per notch, 15 % per notch

    def __init__(self, time_axis=False):
        super().__init__(axisItems={name: OpaqueGridAxis(name) for name in ("left", "bottom")})
        for name in ("left", "bottom"):  # opaque grid must lie under the data, as translucent lines seemed to
            self.getPlotItem().getAxis(name).setZValue(-1000)
        self.time_axis = time_axis
        self.envelopes = {}  # curve -> Envelope, for curves added with add_long_curve
        self.getViewBox().sigXRangeChanged.connect(self._redraw_long)
        self.clip_fraction = 0.0  # >0: y range ignores this fraction of extreme points at each end together
        self.linked = []  # plots sharing this plot's time axis: their y is refitted along with this one
        self.getPlotItem().showGrid(x=True, y=True, alpha=0.15)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._fit_timer = QTimer(self, singleShot=True, interval=40)  # y fit at most every 40 ms while scrolling
        self._fit_timer.timeout.connect(self.fit_y_linked)
        self._recolour()

    def _recolour(self):
        self.setBackground(QPalette().color(QPalette.ColorRole.Base))
        for name in ("left", "bottom", "right", "top"):
            style_axis(self.getPlotItem().getAxis(name))
        legend = self.getPlotItem().legend  # pyqtgraph draws legend text black by default
        if legend is not None:
            text = QPalette().color(QPalette.ColorRole.Text)
            legend.setLabelTextColor(text)  # for labels added later
            for _, label in legend.items:  # existing labels only redraw on setText
                label.setText(label.text, color=text)

    def addLegend(self, *args, **kwargs):
        """Legend whose text follows the palette (also after a light/dark switch, via _recolour)."""
        legend = self.getPlotItem().addLegend(*args, **kwargs)
        self._recolour()
        return legend

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and self.getPlotItem() is not None:  # may come during init
            self._recolour()
        super().changeEvent(event)

    def add_long_curve(self, x, y, envelope=None):
        """Plot a long time series through a min/max pyramid instead of pyqtgraph's downsampling,
        which rebuilds the envelope from every visible sample on each zoom or pan.

        Building the pyramid of a long recording takes a noticeable time: pass one built in the
        background (`Envelope(x, y)` in a worker) to keep the window responsive."""
        curve = self.plot()
        self.envelopes[curve] = envelope if envelope is not None else Envelope(x, y)
        self._redraw_long()
        return curve

    def _redraw_long(self, *_):
        if not getattr(self, "envelopes", None):  # resize and range signals also come during __init__
            return
        lo, hi = self.getViewBox().viewRange()[0]
        pixels = int(self.getViewBox().width()) or 1000
        for curve, env in self.envelopes.items():
            if curve.isVisible():
                curve.setData(*env.view(lo, hi, pixels))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._redraw_long()

    def _full_data(self):
        for item in self.getPlotItem().listDataItems():  # bands etc. have no xData: skipped
            env = self.envelopes.get(item)
            x, y = (env.x, env.y) if env else (getattr(item, "xData", None), getattr(item, "yData", None))
            if x is not None and y is not None and len(x) and item.isVisible():
                yield x, y, item.pos().y()  # curves may be shifted with setPos instead of copying the data

    def fit_y(self):
        """Fit y to the full data inside the visible time range (clip-to-view curves report only part of it)."""
        lo, hi = self.getViewBox().viewRange()[0]
        ys, pooled = [], []
        for x, y, shift in self._full_data():
            # time series are sorted in time: slice instead of masking millions of points on every scroll
            i, j = np.searchsorted(x, lo), np.searchsorted(x, hi, side="right")
            inside = y[i:j]
            if self.clip_fraction:
                # shortcut: quantiles from at most ~20k evenly spaced points per curve, enough for an axis range
                inside = inside[::max(1, inside.size // 20_000)]
                pooled.append(inside[np.isfinite(inside)] + shift)
                continue
            inside = inside[np.isfinite(inside)]
            if inside.size:
                ys += [inside.min() + shift, inside.max() + shift]
        if pooled:
            pooled = np.concatenate(pooled)
            if pooled.size:
                ys = list(np.quantile(pooled, [self.clip_fraction / 2, 1 - self.clip_fraction / 2]))
        if ys:
            self.getViewBox().setYRange(min(ys), max(ys))

    def fit_y_linked(self):
        for plot in [self, *self.linked]:
            plot.fit_y()

    def fit_all(self):
        vb = self.getViewBox()
        if not self.time_axis:
            vb.enableAutoRange(x=True, y=True)
            vb.autoRange()
            return
        xs = [v for plot in [self, *self.linked] for x, _, _ in plot._full_data() for v in (np.nanmin(x), np.nanmax(x))]
        if xs:
            vb.setXRange(min(xs), max(xs))
            self.fit_y_linked()

    def wheelEvent(self, event):
        vb = self.getViewBox()
        pixels = event.pixelDelta()
        if not pixels.isNull():
            dx, dy, rate = pixels.x(), pixels.y(), self.ZOOM_PER_PIXEL
        else:
            dx, dy, rate = event.angleDelta().x() / 8, event.angleDelta().y() / 8, self.ZOOM_PER_DEGREE
        if dx == dy == 0:
            event.accept()
            return
        vb.disableAutoRange()
        (x0, x1), (y0, y1) = vb.viewRange()
        if abs(dx) > abs(dy):  # horizontal swipe: pan
            shift = -dx * (x1 - x0) / max(vb.width(), 1)
            vb.setXRange(x0 + shift, x1 + shift, padding=0)
        else:
            scale = float(np.exp(-dy * rate))
            centre = vb.mapSceneToView(self.mapToScene(event.position().toPoint()))
            vb.setXRange(centre.x() + (x0 - centre.x()) * scale, centre.x() + (x1 - centre.x()) * scale, padding=0)
            if not self.time_axis:
                vb.setYRange(centre.y() + (y0 - centre.y()) * scale, centre.y() + (y1 - centre.y()) * scale,
                             padding=0)
        if self.time_axis and not self._fit_timer.isActive():
            self._fit_timer.start()
        event.accept()

    def mousePressEvent(self, event):
        panel = self.parentWidget()
        while panel is not None and not isinstance(panel, PlotPanel):
            panel = panel.parentWidget()
        PlotPanel.last = panel  # File ▸ Export Figure exports the plot last clicked
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        vb = self.getViewBox()
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            lo, hi = vb.viewRange()[0]
            step = 0.2 * (hi - lo) * (1 if event.key() == Qt.Key.Key_Right else -1)
            vb.disableAutoRange()
            vb.setXRange(lo + step, hi + step, padding=0)
            if self.time_axis:
                self.fit_y_linked()
        elif event.key() == Qt.Key.Key_Home:
            self.fit_all()
        else:
            super().keyPressEvent(event)


class PlotPanel(QWidget):
    """PalettePlots with a permanent Fit All button and a rectangle-zoom tool above them.

    With count > 1 the plots are stacked and share the time axis (zoom one, all follow); only the
    bottom plot shows time values. `stretch` gives the relative heights.
    """

    last = None  # the panel last clicked (File ▸ Export Figure)

    def __init__(self, time_axis=True, parent=None, count=1, stretch=None):
        super().__init__(parent)
        self.stretch = stretch
        self.plots = [PalettePlot(time_axis) for _ in range(count)]
        for plot in self.plots:
            plot.getPlotItem().setMenuEnabled(False)  # our own menu (contextMenuEvent) replaces pyqtgraph's
        self.plot = self.plots[0]
        for plot in self.plots:
            plot.linked = [p for p in self.plots if p is not plot]
            if plot is not self.plot:
                plot.setXLink(self.plot.getViewBox())
        for plot in self.plots[:-1]:
            plot.getPlotItem().getAxis("bottom").setStyle(showValues=False)
        self.bar = bar = QHBoxLayout()  # pages may put plot controls at its left end
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addStretch(1)
        self.fit_button = self._tool(QIcon.ThemeIcon.ZoomFitBest, "Fit All",
                                     "Show the whole recording (Home)", self.plot.fit_all)
        self.zoom_button = self._tool(QIcon.ThemeIcon.ZoomIn, "Zoom to Rectangle",
                                      "Drag a rectangle in the plot to zoom into it. "
                                      "Turn off to drag the plot instead.", self._rect_mode)
        self.zoom_button.setCheckable(True)
        for button in (self.zoom_button, self.fit_button):
            bar.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        for plot, factor in zip(self.plots, stretch or [1] * count):
            layout.addWidget(plot, factor)

    def contextMenuEvent(self, event):
        from .. import figure_export
        PlotPanel.last = self
        menu = QMenu(self)
        menu.addAction("Export Figure…", lambda: figure_export.export_figure(self))
        menu.addAction("Copy Figure", lambda: figure_export.copy_figure(self))
        menu.exec(event.globalPos())

    def _tool(self, icon, text, tip, slot):
        button = QToolButton(self)
        button.setIcon(QIcon.fromTheme(icon))
        button.setText(text)
        button.setToolTip(tip)
        button.setAccessibleName(text)
        button.setAutoRaise(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.clicked.connect(slot)
        return button

    def _rect_mode(self, on):
        for plot in self.plots:
            vb = plot.getViewBox()
            vb.setMouseMode(vb.RectMode if on else vb.PanMode)


def measurements_or_build(state_manager, worker_manager, retry):
    """The plateau measurements if they can be had quickly, else None after starting their build in a worker.

    Building them from the traces (new data, new plateaus) takes seconds; it must not run on the GUI thread.
    When the build is done, `retry` is called and prepare_multibeadmeasurement uses the built measurements.
    """
    from ...engines import calibration_engine as ce
    job = ce.measurement_job(state_manager)
    if job is None:
        return ce.prepare_multibeadmeasurement(state_manager)
    key = tuple(id(a) for a in job[:4]) + (job[4].tobytes(), job[6].tobytes(), job[7], len(job[1]))
    # built in the worker: assemble (fast); or the build failed: let prepare raise the error for the caller
    if key in (getattr(state_manager, "_measurement_built", None), getattr(state_manager, "_measurement_failed", None)):
        return ce.prepare_multibeadmeasurement(state_manager)
    building = getattr(state_manager, "_measurement_build", None)
    if building != key:  # one build per input set, shared by every page that asks
        state_manager._measurement_build = key
        retries = state_manager.__dict__.setdefault("_measurement_retries", [])  # every waiting page, kept

        def done(built):
            if getattr(state_manager, "_measurement_build", None) == key:
                ce.store_built_measurements(state_manager, built)
                state_manager._measurement_build, state_manager._measurement_built = None, key
                _call_retries(retries)

        worker_manager.run_async(ce.build_measurements, *job, on_result=done,
                                 on_error=lambda msg, _tb: _build_failed(state_manager, key, retries))
    retries = state_manager.__dict__.setdefault("_measurement_retries", [])
    if retry not in retries:
        retries.append(retry)
    return None


def _build_failed(state_manager, key, retries):
    """After a failed build the callers run prepare themselves once, which raises the error they report."""
    if getattr(state_manager, "_measurement_build", None) == key:
        state_manager._measurement_build, state_manager._measurement_failed = None, key
        _call_retries(retries)


def _call_retries(retries):
    """Call every waiting page's retry, dropping those whose page is gone (a new analysis replaces the
    pages; a bound method of a deleted QObject, e.g. its QTimer.start, would raise RuntimeError)."""
    from shiboken6 import isValid
    for callback in list(retries):
        owner = getattr(callback, "__self__", None)
        if owner is not None and hasattr(owner, "metaObject") and not isValid(owner):
            retries.remove(callback)
            continue
        callback()


def on_screen(page):
    """False while `page` sits on a page of the main window that is not shown (a stack's other page).

    Pages that refit on every change do that work only when they are looked at; otherwise changes made
    elsewhere (each plateau tick on the Noise test page) would start refits nobody sees, and they piled up.
    """
    from PySide6.QtWidgets import QStackedWidget
    child, parent = page, page.parentWidget()
    while parent is not None:
        if isinstance(parent, QStackedWidget) and parent.currentWidget() is not child:
            return False
        child, parent = parent, parent.parentWidget()
    return True


def fit_table_height(table):
    """Fix a small read-only table's height to its rows, so it neither scrolls nor takes extra space."""
    from PySide6.QtWidgets import QSizePolicy
    table.verticalHeader().setDefaultSectionSize(table.fontMetrics().height() + 6)  # compact rows
    height = table.horizontalHeader().sizeHint().height() if not table.horizontalHeader().isHidden() else 0
    height += sum(table.rowHeight(r) for r in range(table.rowCount())) + 2 * table.frameWidth()
    table.setFixedHeight(height)
    table.setSizePolicy(table.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Fixed)


def shrinkable_list(view, rows=2):
    """A list that takes the inspector's spare height and gives it up first when the window is short:
    it shrinks down to `rows` rows (it scrolls) before the inspector itself would need to scroll."""
    from PySide6.QtWidgets import QSizePolicy
    view.setMinimumHeight(rows * view.fontMetrics().height() + 2 * view.frameWidth() + 6)
    view.setSizePolicy(view.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Ignored)


class ValueEdit(QUndoCommand):
    """Undoable change of one setting. apply(value) sets it, normally through its widget, so the widget's own
    handlers run as for a user change. Changes of the same setting within 2 s merge into one step (typing).
    done: the change has already been made, so the first redo (on push) does nothing."""
    applying = False  # True while a ValueEdit applies a value: widget signals then record no new step

    def __init__(self, text, apply, before, after, merge=None, done=False):
        super().__init__(text)
        self.apply, self.before, self.after, self.merge, self._done = apply, before, after, merge, done
        self.time = time.monotonic()

    def id(self):
        return -1 if self.merge is None else zlib.crc32(self.merge.encode()) & 0x7FFFFFFF

    def mergeWith(self, other):
        if getattr(other, "merge", None) != self.merge or other.time - self.time > 2.0:
            return False
        self.after, self.time = other.after, other.time
        self.setObsolete(self.after == self.before)
        return True

    def _set(self, value):
        before, ValueEdit.applying = ValueEdit.applying, True
        try:
            self.apply(value)
        finally:
            ValueEdit.applying = before

    def redo(self):
        if self._done:
            self._done = False
        else:
            self._set(self.after)

    def undo(self):
        self._set(self.before)


def record_changes(undo_stack, signal, text, get, set_, merge=None):
    """Make a widget's changes undoable: each emission of `signal` pushes a ValueEdit from the previous value
    to get(); undo/redo set it back with set_. Changes made while a ValueEdit applies are not recorded."""
    last = [get()]

    def changed(*_):
        value = get()
        if not ValueEdit.applying and value != last[0]:
            undo_stack.push(ValueEdit(text(value) if callable(text) else text, set_, last[0], value, merge,
                                      done=True))
        last[0] = value
    signal.connect(changed)
