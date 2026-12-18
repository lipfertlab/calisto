# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Plateaus step: find the magnet-position plateaus (tolerance, minimum length), then adjust them by hand."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPalette, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QHeaderView, QMenu, QTableWidgetItem, QWidget

from ...engines import magposplotter_engine as engine
from ..uiloader import secondary, style_header
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH
from .common import PlotPanel, build_panes

DEFAULT_TOLERANCE = 3.5e-4  # mm
DEFAULT_MIN_LENGTH = 15.0  # s
COLUMNS = ["Plateau", "Magnet (mm)", "Start (s)", "Duration (s)", "Samples"]
SNAPSHOT_KEYS = ("plateaus", "inclusion", "tolerance", "minplateau", "plateau_trim", "plateaus_edited")


class PlateauEdit(QUndoCommand):
    """One undoable change of the plateaus: the state before and after, applied as a whole."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after = page, before, after

    def redo(self):
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


def plateau_colours(pal):
    """Two plateau colours from the palette: the accent, and the accent shifted towards the text colour."""
    accent = pal.color(QPalette.ColorRole.Accent)
    return accent, blend(accent, pal.color(QPalette.ColorRole.Text), 0.55)


def blend(a, b, f):
    """Colour a moved a fraction f towards b."""
    return QColor.fromRgbF(*((1 - f) * x + f * y for x, y in zip(a.getRgbF()[:3], b.getRgbF()[:3])))


def plateau_shading(t, mag, plateaus, tolerance, pal, y0, y1):
    """Background items from y0 to y1: every second plateau in a band like the table's alternate rows,
    and a tint towards the accent where the magnet moves (readings change by at least `tolerance`)."""
    items = []
    odd = plateaus[1::2]
    if odd:
        # AlternateBase is not what the macOS style paints for alternate rows: blend Base towards Text instead
        band = blend(pal.color(QPalette.ColorRole.Base), pal.color(QPalette.ColorRole.Text), 0.06)
        items.append(pg.BarGraphItem(x0=[t[pl[0]] for pl in odd], x1=[t[pl[-1]] for pl in odd],
                                     y0=y0, y1=y1, brush=band, pen=pg.mkPen(None)))
        items[-1].setZValue(-20)
    moving = np.flatnonzero(np.abs(np.diff(mag)) >= tolerance)
    if moving.size:
        runs = np.split(moving, np.flatnonzero(np.diff(moving) > 1) + 1)
        tint = blend(pal.color(QPalette.ColorRole.Base), pal.color(QPalette.ColorRole.Accent), 0.18)
        items.append(pg.BarGraphItem(x0=[t[r[0]] for r in runs], x1=[t[min(r[-1] + 1, len(t) - 1)] for r in runs],
                                     y0=y0, y1=y1, brush=tint, pen=pg.mkPen(None)))
        items[-1].setZValue(-19)
    return items


class PlateausPage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self._split_at = None  # time of the last click inside the selected plateau
        self.canvas, self.ui, self.inspector = build_panes(self, "plateaus_canvas", "plateaus_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (ui.toleranceNote, ui.minLengthNote, ui.editNote, ui.statusLabel):
            secondary(label)
        for header in (c.plotHeader, c.tableHeader):
            font = header.font()
            font.setBold(True)
            header.setFont(font)
        form = ui.detectionForm
        form.setFieldGrowthPolicy(form.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.panel = PlotPanel()
        self.plot = self.panel.plot
        self.plot.setLabel("left", "Magnet position", units="mm")
        self.plot.setLabel("bottom", "Time", units="s")
        for axis in ("left", "bottom"):
            self.plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
        c.plotLayout.addWidget(self.panel)
        # the selected plateau: its edges can be dragged, its body cannot (that would move it in time)
        self.highlight = pg.LinearRegionItem(movable=True)
        self.highlight.mouseDragEvent = lambda ev: ev.ignore()
        # handled after the drag event returns: the redraw replaces the plot items the event belongs to
        self.highlight.sigRegionChangeFinished.connect(lambda: QTimer.singleShot(0, self._edges_moved))
        self._colour_highlight()
        self.highlight.hide()
        self.plot.scene().sigMouseClicked.connect(self._plot_clicked)
        self.plot.addItem(self.highlight)
        c.canvasLayout.setStretchFactor(c.plotHolder, 3)
        c.canvasLayout.setStretchFactor(c.plateauTable, 2)

        table = c.plateauTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.itemSelectionChanged.connect(self._highlight_selected)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._table_menu)

        self.split_action = QAction(QIcon.fromTheme(QIcon.ThemeIcon.EditCut), "Split Plateau", self)
        self.split_action.setToolTip("Split the selected plateau where you last clicked in it, or in the middle")
        self.split_action.triggered.connect(self.split_selected)
        self.remove_action = QAction(QIcon.fromTheme(QIcon.ThemeIcon.EditDelete), "Remove Plateau", self)
        self.remove_action.setToolTip("Remove the selected plateau (Delete)")
        self.remove_action.setShortcuts([QKeySequence(QKeySequence.StandardKey.Delete), QKeySequence(Qt.Key.Key_Backspace)])
        self.remove_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.remove_action.triggered.connect(self.remove_selected)
        self.canvas.addAction(self.remove_action)
        for button, action in ((ui.splitButton, self.split_action), (ui.removeButton, self.remove_action)):
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        # redetect once typing has paused for a second (every later page refits on new plateaus),
        # or at once on Return / leaving the field
        self._timer = QTimer(self, singleShot=True, interval=1000)
        self._timer.timeout.connect(self._detect)
        for spin in (ui.toleranceSpin, ui.minLengthSpin, ui.trimSpin):
            spin.valueChanged.connect(self._timer.start)
            spin.editingFinished.connect(self._detect_now)
        ui.continueButton.clicked.connect(self.finished)
        self.refresh()

    def _colour_highlight(self):
        accent = QPalette().color(QPalette.ColorRole.Accent)
        fill = QColor(accent)
        fill.setAlpha(50)
        self.highlight.setBrush(fill)
        for line in self.highlight.lines:  # default edge lines are yellow
            line.setPen(pg.mkPen(accent, width=LINE_WIDTH))
            line.setHoverPen(pg.mkPen(accent, width=2 * EMPHASIS_WIDTH))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and self.state_manager.get_state("plateaus") is not None:
            self._colour_highlight()
            self._show()  # curves and bands take their colours from the palette
        super().changeEvent(event)

    def refresh(self):
        """Show the current data; detect plateaus with the stored (or default) settings if none exist."""
        sm = self.state_manager
        fs = sm.get_state("fsample")
        if sm.get_state("mag_pos") is None or not fs:
            return
        tolerance = sm.get_state("tolerance") or DEFAULT_TOLERANCE
        min_samples = sm.get_state("minplateau") or int(round(DEFAULT_MIN_LENGTH * fs))
        trim = sm.get_state("plateau_trim") or 0
        for spin, value in ((self.ui.toleranceSpin, tolerance * 1000), (self.ui.minLengthSpin, min_samples / fs),
                            (self.ui.trimSpin, trim / fs)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        if sm.get_state("plateaus") is None:
            self._detect()
        else:
            self._show()

    def _detect_now(self):
        if self._timer.isActive():
            self._timer.stop()
            self._detect()

    def _detect(self):
        sm = self.state_manager
        tolerance = self.ui.toleranceSpin.value() / 1000  # µm on screen, mm in the state
        min_samples = int(round(self.ui.minLengthSpin.value() * sm.get_state("fsample")))
        trim = int(round(self.ui.trimSpin.value() * sm.get_state("fsample")))
        plateaus = engine.identify_plateaus(sm.get_state("mag_pos"), tolerance, min_samples, trim)
        after = {"plateaus": plateaus, "tolerance": tolerance, "minplateau": min_samples, "plateau_trim": trim,
                 "plateaus_edited": 0,
                 # new plateaus reset every per-plateau inclusion, as before the redesign; Undo brings them back
                 "inclusion": engine.get_bead_inclusion_array(sm, plateaus)}
        if sm.get_state("plateaus") is None:
            self.apply(after)  # first detection is not an edit
        else:
            self._push("Detect Plateaus", after)

    # editing ---------------------------------------------------------------
    def _snapshot(self):
        return {k: self.state_manager.get_state(k) for k in SNAPSHOT_KEYS}

    def _push(self, text, changes, select=None):
        before = self._snapshot()
        after = {**before, **changes}
        self._select_after = select
        self.undo_stack.push(PlateauEdit(self, text, before, after))

    def apply(self, snapshot):
        """Set a plateau snapshot in the state and show it (used by detection, edits, undo and redo)."""
        sm = self.state_manager
        for key, value in snapshot.items():
            sm.set_state(key, value)
        fs = sm.get_state("fsample")
        for spin, value in ((self.ui.toleranceSpin, snapshot["tolerance"] * 1000),
                            (self.ui.minLengthSpin, snapshot["minplateau"] / fs),
                            (self.ui.trimSpin, (snapshot.get("plateau_trim") or 0) / fs)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._show()
        row, self._select_after = getattr(self, "_select_after", None), None
        if row is not None and row < self.canvas.plateauTable.rowCount():
            self.canvas.plateauTable.selectRow(row)
        self._highlight_selected()  # the selection may survive the redraw without a selection signal

    def _selected(self):
        rows = self.canvas.plateauTable.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def _edited(self, changes):
        return {**changes, "plateaus_edited": (self.state_manager.get_state("plateaus_edited") or 0) + 1}

    def _with_inclusion(self, plateaus, columns):
        """Inclusion for the new plateau list: column i of the new array is column columns[i] of the old."""
        inclusion = self.state_manager.get_state("inclusion")
        return {"plateaus": plateaus, "inclusion": None if inclusion is None else inclusion[:, columns]}

    def remove_selected(self):
        i, plateaus = self._selected(), self.state_manager.get_state("plateaus")
        if i is None:
            return
        keep = [j for j in range(len(plateaus)) if j != i]
        self._push(f"Remove Plateau {i + 1}",
                   self._edited(self._with_inclusion([plateaus[j] for j in keep], keep)),
                   select=min(i, len(plateaus) - 2) if len(plateaus) > 1 else None)

    def split_selected(self):
        i, plateaus, t = self._selected(), self.state_manager.get_state("plateaus"), self._time()
        if i is None or len(plateaus[i]) < 4:
            return
        pl = plateaus[i]
        k = len(pl) // 2
        if self._split_at is not None and t[pl[1]] < self._split_at < t[pl[-2]]:
            k = int(np.searchsorted(t[pl], self._split_at))
        new = plateaus[:i] + [pl[:k], pl[k:]] + plateaus[i + 1:]
        columns = list(range(i + 1)) + list(range(i, len(plateaus)))  # both halves keep the old inclusion
        self._split_at = None
        self._push(f"Split Plateau {i + 1}", self._edited(self._with_inclusion(new, columns)), select=i)

    def _edges_moved(self):
        i, sm, t = self._selected(), self.state_manager, self._time()
        plateaus = sm.get_state("plateaus")
        if i is None or not self.highlight.isVisible():
            return
        lo, hi = self.highlight.getRegion()
        first = int(np.searchsorted(t, lo))
        last = int(np.searchsorted(t, hi, side="right")) - 1
        # plateaus may not overlap: stop at the neighbours
        if i > 0:
            first = max(first, int(plateaus[i - 1][-1]) + 1)
        if i < len(plateaus) - 1:
            last = min(last, int(plateaus[i + 1][0]) - 1)
        first, last = max(first, 0), min(last, len(t) - 1)
        pl = plateaus[i]
        if last - first < 1 or (first, last) == (int(pl[0]), int(pl[-1])):
            self._highlight_selected()  # nothing to change: snap the region back
            return
        new = plateaus[:i] + [np.arange(first, last + 1)] + plateaus[i + 1:]
        self._push(f"Adjust Plateau {i + 1}", self._edited({"plateaus": new}), select=i)

    def _plot_clicked(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        plateaus = self.state_manager.get_state("plateaus") or []
        x = self.plot.getViewBox().mapSceneToView(ev.scenePos()).x()
        t = self._time()
        hit = next((i for i, pl in enumerate(plateaus) if t[pl[0]] <= x <= t[pl[-1]]), None)
        if hit is None:
            self.canvas.plateauTable.clearSelection()
            return
        self._split_at = x
        if hit != self._selected():
            self.canvas.plateauTable.selectRow(hit)

    def _table_menu(self, pos):
        menu = QMenu(self)
        menu.addAction(self.split_action)
        menu.addAction(self.remove_action)
        menu.exec(self.canvas.plateauTable.viewport().mapToGlobal(pos))

    def _time(self):
        sm = self.state_manager
        t = sm.get_state("time")
        return t if t is not None else np.arange(len(sm.get_state("mag_pos"))) / sm.get_state("fsample")

    def _show(self):
        sm, c, loc = self.state_manager, self.canvas, QLocale()
        mag, plateaus, t = sm.get_state("mag_pos"), sm.get_state("plateaus"), self._time()
        pal = QPalette()
        self.plot.clear()
        self.plot.addItem(self.highlight)
        lo, hi = float(np.nanmin(mag)), float(np.nanmax(mag))
        pad = (hi - lo) * 10 + 1
        for item in plateau_shading(t, mag, plateaus, sm.get_state("tolerance"), pal, lo - pad, hi + pad):
            self.plot.addItem(item, ignoreBounds=True)
        raw = self.plot.plot(t, mag, pen=pg.mkPen(pal.color(QPalette.ColorRole.PlaceholderText), width=LINE_WIDTH))
        raw.setDownsampling(auto=True, method="peak")
        raw.setClipToView(True)
        # each plateau is flat: drawn as one segment at its mean, two points instead of thousands
        for p, colour in enumerate(plateau_colours(pal)):
            segments = [(t[pl[0]], t[pl[-1]], mag[pl].mean()) for pl in plateaus[p::2]]
            if segments:
                x0, x1, y = np.array(segments).T
                self.plot.plot(np.column_stack([x0, x1]).ravel(), np.repeat(y, 2),
                               pen=pg.mkPen(colour, width=EMPHASIS_WIDTH), connect="pairs")

        n, total = len(plateaus), t[-1] - t[0]
        on_time = sum(t[pl[-1]] - t[pl[0]] for pl in plateaus)
        if n:
            levels = [float(np.median(mag[pl])) for pl in plateaus]
            c.subtitleLabel.setText(
                f"{n} plateaus · magnet {loc.toString(min(levels), 'f', 2)}–{loc.toString(max(levels), 'f', 2)} mm"
                f" · {loc.toString(100 * on_time / total, 'f', 0)} % of the recording")
            edited = sm.get_state("plateaus_edited") or 0
            self.ui.statusLabel.setText(
                f"{n} plateaus found." if not edited else
                f"{n} plateaus, {edited} edit{'s' if edited > 1 else ''} by hand. "
                "Changing a detection setting replaces them; Undo brings them back.")
        else:
            c.subtitleLabel.setText("No plateaus found")
            self.ui.statusLabel.setText("No plateaus found. Increase the tolerance or shorten the minimum length.")
        self.ui.continueButton.setEnabled(n > 0)

        table = c.plateauTable
        table.setRowCount(n)
        for i, pl in enumerate(plateaus):
            start, duration = t[pl[0]], t[pl[-1]] - t[pl[0]]
            cells = [str(i + 1), loc.toString(float(np.median(mag[pl])), "f", 3), loc.toString(float(start), "f", 1),
                     loc.toString(float(duration), "f", 1), loc.toString(len(pl))]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment((Qt.AlignmentFlag.AlignLeft if j == 0 else Qt.AlignmentFlag.AlignRight)
                                      | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, j, item)
        self.highlight.hide()
        self._update_actions()

    def _update_actions(self):
        i = self._selected()
        plateaus = self.state_manager.get_state("plateaus") or []
        self.remove_action.setEnabled(i is not None)
        self.split_action.setEnabled(i is not None and len(plateaus[i]) >= 4)

    def _highlight_selected(self):
        i, plateaus = self._selected(), self.state_manager.get_state("plateaus")
        self._update_actions()
        if i is None or not plateaus:
            self.highlight.hide()
            return
        pl, t = plateaus[i], self._time()
        self.highlight.blockSignals(True)
        self.highlight.setRegion((t[pl[0]], t[pl[-1]]))
        self.highlight.blockSignals(False)
        self.highlight.show()
