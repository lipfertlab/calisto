# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Pieces every step page shares: canvas + inspector layout and palette-coloured plots."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPalette, QPen
from PySide6.QtWidgets import QHBoxLayout, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..plotstyle import AXIS_WIDTH
from ..uiloader import load_ui

INSPECTOR_WIDTH = 320  # wide enough for the longest label + spin box; same on every page
CANVAS_MARGIN = 20     # HIG window margin; the canvas is the page's main surface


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
        self.getPlotItem().showGrid(x=True, y=True, alpha=0.15)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._fit_timer = QTimer(self, singleShot=True, interval=40)  # y fit at most every 40 ms while scrolling
        self._fit_timer.timeout.connect(self.fit_y)
        self._recolour()

    def _recolour(self):
        pal = QPalette()
        self.setBackground(pal.color(QPalette.ColorRole.Base))
        for name in ("left", "bottom", "right", "top"):
            axis = self.getPlotItem().getAxis(name)
            # Mid is nearly the background colour in dark mode: mix text into the background instead
            base, text = pal.color(QPalette.ColorRole.Base), pal.color(QPalette.ColorRole.Text)
            ink = QColor.fromRgbF(*(0.4 * b + 0.6 * t for b, t in zip(base.getRgbF()[:3], text.getRgbF()[:3])))
            axis.setPen(pg.mkPen(ink, width=AXIS_WIDTH))
            axis.setTickPen(pg.mkPen(ink, width=1))  # the grid is drawn with the tick pen: keep it hairline
            axis.setTextPen(pal.color(QPalette.ColorRole.Text))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and self.getPlotItem() is not None:  # may come during init
            self._recolour()
        super().changeEvent(event)

    def _full_data(self):
        for item in self.getPlotItem().listDataItems():  # bands etc. have no xData: skipped
            x, y = getattr(item, "xData", None), getattr(item, "yData", None)
            if x is not None and y is not None and len(x):
                yield x, y

    def fit_y(self):
        """Fit y to the full data inside the visible time range (clip-to-view curves report only part of it)."""
        lo, hi = self.getViewBox().viewRange()[0]
        ys = []
        for x, y in self._full_data():
            # time series are sorted in time: slice instead of masking millions of points on every scroll
            i, j = np.searchsorted(x, lo), np.searchsorted(x, hi, side="right")
            inside = y[i:j]
            inside = inside[np.isfinite(inside)]
            if inside.size:
                ys += [inside.min(), inside.max()]
        if ys:
            self.getViewBox().setYRange(min(ys), max(ys))

    def fit_all(self):
        vb = self.getViewBox()
        if not self.time_axis:
            vb.enableAutoRange(x=True, y=True)
            vb.autoRange()
            return
        xs = [v for x, _ in self._full_data() for v in (np.nanmin(x), np.nanmax(x))]
        if xs:
            vb.setXRange(min(xs), max(xs))
            self.fit_y()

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

    def keyPressEvent(self, event):
        vb = self.getViewBox()
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            lo, hi = vb.viewRange()[0]
            step = 0.2 * (hi - lo) * (1 if event.key() == Qt.Key.Key_Right else -1)
            vb.disableAutoRange()
            vb.setXRange(lo + step, hi + step, padding=0)
            if self.time_axis:
                self.fit_y()
        elif event.key() == Qt.Key.Key_Home:
            self.fit_all()
        else:
            super().keyPressEvent(event)


class PlotPanel(QWidget):
    """A PalettePlot with a permanent Fit All button and a rectangle-zoom tool above it."""

    def __init__(self, time_axis=True, parent=None):
        super().__init__(parent)
        self.plot = PalettePlot(time_axis)
        bar = QHBoxLayout()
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
        layout.addWidget(self.plot, 1)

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
        vb = self.plot.getViewBox()
        vb.setMouseMode(vb.RectMode if on else vb.PanMode)
