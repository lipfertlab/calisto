# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Traces step: look at every bead's X, Y and Z trace against the magnet, and set its type and inclusion."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QHeaderView, QLabel, QMenu, QTableWidgetItem,
                               QToolButton, QWidget)

from ...engines.engine import BeadType, TestResult
from ..plotstyle import LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import Envelope, PlotPanel, build_panes, click_clears_selection
from .plateaus import blend, plateau_shading

COLUMNS = ["Bead", "Show", "Type", "Include"]
BEAD, SHOW, TYPE, INCLUDE = range(len(COLUMNS))
AXES = "XYZ"
# beads drawn when data are loaded; more by the Show filters or column. Each shown bead is three curves, and
# repainting a curve costs a few ms: 10 beads keep zooming smooth, and more traces than distinguishable
# colours cannot be told apart anyway (100 beads: about 1 s per repaint, the window seemed to hang)
AUTO_SHOWN = 10
TRACE_WIDTH = 1  # a cosmetic 1-px pen paints about 5 times faster than LINE_WIDTH with many curves


def bead_envelopes(time, pos):
    """Background job: min/max pyramids of one bead's X, Y, Z (frames x 3) and its X/Y medians."""
    return [Envelope(time, pos[:, a]) for a in range(pos.shape[1])], [float(np.nanmedian(pos[:, a])) for a in range(2)]


class BeadEdit(QUndoCommand):
    """One undoable change of the bead table: the whole table before and after."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after = page, before, after

    def redo(self):
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class TracesPage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.curves = {}      # (bead, axis) -> curve, made when the bead is first shown
        self.shown = set()
        self.selected = None
        self._applying = False
        self.canvas, self.ui, self.inspector = build_panes(self, "traces_canvas", "traces_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.centreNote, ui.beadNote, ui.statusLabel):
            secondary(label)
        ui.inspectorLayout.setStretchFactor(ui.beadGroup, 1)

        self.panel = PlotPanel(count=4, stretch=[1, 2, 2, 2])
        self.magnet_plot, *self.axis_plots = self.panel.plots
        self.magnet_plot.setLabel("left", "Magnet (mm)")
        for plot, axis in zip(self.axis_plots, AXES):
            plot.setLabel("left", f"{axis} (nm)")
            plot.clip_fraction = 0.001  # tracking glitches would otherwise flatten the traces
        self.axis_plots[-1].setLabel("bottom", "Time (s)")
        for plot in self.panel.plots:
            for axis in ("left", "bottom"):
                plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
            plot.getPlotItem().getAxis("left").setWidth(80)  # same width: the time axes line up
        c.plotLayout.addWidget(self.panel)
        for plot in self.panel.plots:
            plot.getViewBox().disableAutoRange()  # re-measuring after every added curve took seconds

        table = ui.beadTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        for col in (BEAD, SHOW, INCLUDE):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(TYPE, QHeaderView.ResizeMode.Stretch)
        table.itemChanged.connect(self._item_changed)
        table.itemSelectionChanged.connect(self._row_selected)
        table.viewport().installEventFilter(self)  # a click below the last bead clears the selection
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

        # which beads to show: a segmented control above the plots, since it changes what they show
        self.filters = {"All": lambda b: True,
                        "Magnetic": lambda b: self._type(b) == BeadType.MAGNETIC,
                        "Reference": lambda b: self._type(b) == BeadType.REFERENCE,
                        "None": lambda b: False}
        self.filter_group = QButtonGroup(self)
        self.panel.bar.insertWidget(0, QLabel("Show:"))
        for k, (name, which) in enumerate(self.filters.items(), start=1):
            button = QToolButton(text=name, checkable=True, autoRaise=False)
            button.setToolTip({"All": "Show every bead", "None": "Hide every bead"}.get(
                name, f"Show only the {name.lower()} beads"))
            button.setAccessibleName({"None": "Show no beads"}.get(name, f"Show {name.lower()} beads"))
            button.clicked.connect(lambda _=False, w=which: self.show_beads(w))
            self.filter_group.addButton(button)
            self.panel.bar.insertWidget(k, button)
        table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        table.customContextMenuRequested.connect(self._context_menu)
        ui.continueButton.clicked.connect(self.finished)
        state_manager.stateChanged.connect(self._state_changed)
        self._drawn = False  # traces are drawn when the page is first shown, not while the data load
        # each bead takes ~0.1 s to add: one bead per event-loop turn keeps the window responsive
        self._to_draw = []
        self._draw_timer = QTimer(self, singleShot=True, interval=0)
        self._draw_timer.timeout.connect(self._draw_next)
        self.worker_manager = WorkerManager(self)
        self._building = None    # bead whose envelopes are being built in the background
        self._draw_run = 0       # results for older data are dropped

    def showEvent(self, event):
        super().showEvent(event)
        if not self._drawn:
            self._drawn = True
            self.refresh()

    # data ------------------------------------------------------------------
    def _specs(self):
        return self.state_manager.get_state("bead_specs")

    def _type(self, bead):
        return self._specs()["Type"].iloc[bead]

    def _note(self, bead):
        survey = self.state_manager.get_state("bead_survey")
        notes = getattr(survey, "notes", None) or []
        return notes[bead] if bead < len(notes) else ""

    def refresh(self):
        """Draw the magnet trace and fill the bead table; every bead is shown at first."""
        sm = self.state_manager
        if sm.get_state("bead_pos") is None or self._specs() is None:
            return
        mag, mag_time = sm.get_state("mag_pos"), sm.get_state("mag_time")
        if mag_time is None:
            mag_time = sm.get_state("time")
        self.magnet_plot.clear()
        if mag is not None:
            self.magnet_curve = self.magnet_plot.add_long_curve(mag_time, mag)
        self._colour_magnet()
        self._shade()
        self._fill_table()
        if self.ui.beadTable.rowCount() > AUTO_SHOWN:
            self.show_beads(lambda b: b < AUTO_SHOWN)
        else:
            self.show_beads(self.filters["All"])
        self.panel.plot.fit_all()

    def _colour_magnet(self):
        if getattr(self, "magnet_curve", None) is not None:
            self.magnet_curve.setPen(pg.mkPen(QPalette().color(QPalette.ColorRole.PlaceholderText), width=LINE_WIDTH))

    def _shade(self):
        """Plateau bands and magnet-moving tint behind every plot, as on the Plateaus page."""
        for plot, item in getattr(self, "_shading", []):
            plot.removeItem(item)
        self._shading = []
        sm = self.state_manager
        mag, plateaus, t = sm.get_state("mag_pos"), sm.get_state("plateaus"), sm.get_state("time")
        if mag is None or plateaus is None or t is None:
            return
        for plot in self.panel.plots:
            # y far beyond any trace: the shading fills the plot at every zoom
            for item in plateau_shading(t, mag, plateaus, sm.get_state("tolerance"), QPalette(), -1e9, 1e9):
                plot.addItem(item, ignoreBounds=True)
                self._shading.append((plot, item))

    def _state_changed(self, state):
        changed = state.get("last_modified")
        if not self._drawn:
            return
        if changed == "bead_specs" and not self._applying:
            self._fill_table()  # changed on another page
        elif changed in ("plateaus", "tolerance"):
            self._shade()

    # bead table ------------------------------------------------------------
    def _swatch(self, bead):
        pixmap = QPixmap(12, 12)
        pixmap.fill(bead_colour(bead, QPalette()))
        return QIcon(pixmap)

    def _fill_table(self):
        specs = self._specs()
        table = self.ui.beadTable
        table.blockSignals(True)
        table.setRowCount(len(specs))
        for b in range(len(specs)):
            note = self._note(b)
            name = QTableWidgetItem(self._swatch(b), f"{b + 1}" + ("  ⚠" if note else ""))
            name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            name.setToolTip(note or f"Bead {b + 1}")
            table.setItem(b, BEAD, name)
            for col, checked, tip in ((SHOW, b in self.shown, "Show this bead's traces"),
                                      (INCLUDE, bool(specs["Include"].iloc[b]),
                                       f"{specs['Test Result'].iloc[b]}. Use this bead in the next steps.")):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                              | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                item.setToolTip(tip)
                table.setItem(b, col, item)
            combo = table.cellWidget(b, TYPE)
            if combo is None:
                combo = QComboBox()
                combo.addItems(["Magnetic", "Reference"])
                combo.setAccessibleName(f"Type of bead {b + 1}")
                combo.currentIndexChanged.connect(lambda index, bead=b: self._type_changed(bead, index))
                table.setCellWidget(b, TYPE, combo)
            combo.blockSignals(True)
            combo.setCurrentIndex(specs["Type"].iloc[b].value)
            combo.blockSignals(False)
        table.blockSignals(False)
        self._update_status()

    def _item_changed(self, item):
        bead, col = item.row(), item.column()
        checked = item.checkState() == Qt.CheckState.Checked
        if col == SHOW:
            self._mark_filter(None)
            self._set_shown(bead, checked)
        elif col == INCLUDE:
            after = self._specs().copy()
            after.loc[after.index[bead], "Include"] = checked
            after.loc[after.index[bead], "Test Result"] = (TestResult.INCLUDED_BY_USER_TRACEPLOTTER if checked
                                                           else TestResult.EXCLUDED_BY_USER_TRACEPLOTTER)
            self._push(f"{'Include' if checked else 'Exclude'} Bead {bead + 1}", after)

    def _type_changed(self, bead, index):
        after = self._specs().copy()
        after.loc[after.index[bead], "Type"] = BeadType(index)
        self._push(f"Set Bead {bead + 1} to {BeadType(index).name.title()}", after)

    def _push(self, text, after):
        self.undo_stack.push(BeadEdit(self, text, self._specs().copy(), after))

    def apply(self, specs):
        """Make `specs` the bead table (undo and redo come through here)."""
        self._applying = True
        try:
            self.state_manager.set_state("bead_specs", specs.copy())
        finally:
            self._applying = False
        self._fill_table()

    def _update_status(self):
        specs = self._specs()
        magnetic = int((specs["Type"] == BeadType.MAGNETIC).sum())
        excluded = int((~specs["Include"].astype(bool)).sum())
        self.ui.statusLabel.setText(
            f"{magnetic} magnetic and {len(specs) - magnetic} reference beads. "
            + (f"{excluded} excluded." if excluded else "All included."))
        self.canvas.subtitleLabel.setText(f"{len(specs)} beads, {len(self.shown)} shown")

    # plots -----------------------------------------------------------------
    def _context_menu(self, pos):
        row = self.ui.beadTable.indexAt(pos).row()
        menu = QMenu(self)
        if row >= 0:
            menu.addAction(f"Show Only Bead {row + 1}", lambda: self.show_beads(lambda b: b == row))
        menu.addAction("Show All Beads", lambda: self.show_beads(self.filters["All"]))
        menu.exec(self.ui.beadTable.viewport().mapToGlobal(pos))

    def _mark_filter(self, which):
        """Check the filter button that matches the shown beads; none when the user picked beads by hand."""
        self.filter_group.setExclusive(False)
        for button, w in zip(self.filter_group.buttons(), self.filters.values()):
            button.setChecked(w is which)
        self.filter_group.setExclusive(True)

    def show_beads(self, which):
        self._mark_filter(which)
        table = self.ui.beadTable
        table.blockSignals(True)
        for b in range(table.rowCount()):
            on = which(b)
            table.item(b, SHOW).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self._set_shown(b, on, fit=False)
        table.blockSignals(False)
        self._fit_y()

    def _set_shown(self, bead, on, fit=True):
        if on and (bead, 0) not in self.curves:
            if bead not in self._to_draw:
                self._to_draw.append(bead)
                self._draw_timer.start()
        for axis in range(len(AXES)):
            if (bead, axis) in self.curves:
                self.curves[bead, axis].setVisible(on)
                if on:  # hidden curves are not redrawn while the view moves
                    self.axis_plots[axis]._redraw_long()
        (self.shown.add if on else self.shown.discard)(bead)
        if bead == self.selected:  # the others fade only while the selected bead is visible
            for b in {b for b, _ in self.curves}:
                self._style_bead(b)
        self.canvas.subtitleLabel.setText(f"{len(self._specs())} beads, {len(self.shown)} shown")
        if fit:
            self._fit_y()

    def _draw_next(self):
        if self._building is not None:
            return  # one bead at a time; the next starts when it is drawn
        while self._to_draw:
            bead = self._to_draw.pop(0)
            if bead in self.shown and (bead, 0) not in self.curves:
                sm = self.state_manager
                self._building, run = bead, self._draw_run
                self.worker_manager.run_async(
                    bead_envelopes, sm.get_state("time"), sm.get_state("bead_pos")[:, bead, :],
                    on_result=lambda built, b=bead: run == self._draw_run and self._built(b, built),
                    on_error=lambda *_: setattr(self, "_building", None))
                break
        self._report_drawing()

    def _built(self, bead, built):
        self._building = None
        if bead in self.shown and (bead, 0) not in self.curves:
            self._make_curves(bead, built)
            self._fit_y()
        self._draw_next()

    def _report_drawing(self):
        if self._to_draw or self._building is not None:
            pending = len(self._to_draw) + (self._building is not None)
            self.ui.statusLabel.setText(f"Drawing traces: {len(self.curves) // len(AXES)} of "
                                        f"{len(self.curves) // len(AXES) + pending} beads…")
        elif self.selected is None:
            self._update_status()

    def _fit_y(self):
        for plot in self.axis_plots:
            plot.fit_y()

    def _make_curves(self, bead, built):
        time, pos = self.state_manager.get_state("time"), self.state_manager.get_state("bead_pos")
        envelopes, medians = built
        for axis, plot in enumerate(self.axis_plots):
            curve = plot.add_long_curve(time, pos[:, bead, axis], envelopes[axis])
            if axis < 2:  # X and Y relative to the bead's median: shifted, the data are not copied
                curve.setPos(0, -medians[axis])
            curve.setCurveClickable(True, width=8)
            curve.sigClicked.connect(lambda *_, b=bead: self.ui.beadTable.selectRow(b))
            self.curves[bead, axis] = curve
        self._style_bead(bead)

    def _style_bead(self, bead):
        """The selected bead is drawn on top; while one is selected the others fade."""
        chosen = bead == self.selected
        pal = QPalette()
        colour = bead_colour(bead, pal)
        if self.selected in self.shown and not chosen:  # opaque mix: translucent pens on long traces paint slowly
            colour = blend(colour, pal.color(QPalette.ColorRole.Base), 0.8)
        pen = pg.mkPen(colour, width=LINE_WIDTH if chosen else TRACE_WIDTH)
        for axis in range(len(AXES)):
            curve = self.curves.get((bead, axis))
            if curve is not None:
                curve.setPen(pen)
                curve.setZValue(10 if chosen else 0)

    def _row_selected(self):
        rows = self.ui.beadTable.selectionModel().selectedRows()
        self.selected = rows[0].row() if rows else None
        for bead in {b for b, _ in self.curves}:
            self._style_bead(bead)
        note = self._note(self.selected) if self.selected is not None else ""
        if note:
            self.ui.statusLabel.setText(f"Bead {self.selected + 1}: {note}")
        else:
            self._update_status()

    def eventFilter(self, obj, event):
        table = self.ui.beadTable
        if obj is table.viewport() and click_clears_selection(table, event):
            return True
        return super().eventFilter(obj, event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and self._specs() is not None:
            self._colour_magnet()
            self._shade()
            for bead in {b for b, _ in self.curves}:
                self._style_bead(bead)
            for b in range(self.ui.beadTable.rowCount()):
                item = self.ui.beadTable.item(b, BEAD)
                if item is not None:
                    item.setIcon(self._swatch(b))
        super().changeEvent(event)
