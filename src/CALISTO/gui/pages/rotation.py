# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Rotation test page: tether type of each magnetic bead from how its height follows the magnet turns."""
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QTableWidgetItem,
                               QWidget)

from ...engines import fcalibration_engine as fce
from ...engines import rotation_engine as re_
from ...engines.reference_engine import masked_positions
from ...engines.engine import BeadType, TestResult, TetherType
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import Envelope, PlotPanel, build_panes, click_clears_selection, record_changes, style_axis

COLUMNS = ["Bead", "Use", "Tether type", "From", "ρ low force", "ρ high force",
           "Δz low (nm)", "Δz high (nm)", "Note"]
BEAD, USE, TYPE, FROM, RHO_LOW, RHO_HIGH, DZ_LOW, DZ_HIGH, NOTE = range(len(COLUMNS))
TYPES = (TetherType.NICKED, TetherType.SUPERCOILABLE, TetherType.DOUBLETETHERED)
REVIEW_NOTE = "Height follows the turns at high force only: check the trace, then set the tether type"


def classify(pos, time, mag_pos, mag_rot, magnetic, references, mask):
    """Background job: the bead positions used (glitches replaced if mask) and the classification table."""
    if mask:  # same per-bead rule as on the Reference beads page
        beads = np.r_[magnetic, references].astype(int)
        clean, _ = masked_positions(pos, 1 / np.median(np.diff(time)), beads)
        pos = pos.copy()
        pos[:, beads, :] = clean
    return pos, re_.classify_rotation_test(pos[:, :, 2], mag_pos, mag_rot, magnetic, references)


def trace_envelope(time, z):
    return Envelope(time, z)


class RotationEdit(QUndoCommand):
    """One undoable change: tether types, inclusion and the review list, before and after."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after, self.first = page, before, after, True

    def redo(self):
        if self.first:  # the change is already applied when the command is pushed
            self.first = False
            return
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class RotationPage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.results = {}        # mask glitches? -> (bead positions used, classification table)
        self.envelopes = {}      # (bead, mask) -> Envelope of its z trace
        self.selected = None
        self._inputs = None      # what the classification was computed from
        self._run = 0
        self._applying = False
        self.setAcceptDrops(True)

        self.canvas, self.ui, self.inspector = build_panes(self, "rotation_canvas", "rotation_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyLabel, ui.traceLabel, ui.motorLabel, ui.reasonLabel, ui.statusLabel):
            secondary(label)
        # inherits the Reference beads page's choice until set here
        mask = state_manager.get_state("mask_rotation_glitches")
        from ..settings import preference  # default of a new analysis: Settings ▸ New Analyses
        ui.maskCheck.setChecked(bool(preference("mask_rotation_glitches") if mask is None else mask))
        ui.maskCheck.toggled.connect(self._mask_toggled)
        record_changes(self.undo_stack, ui.maskCheck.toggled,
                       lambda on: f"{'Mask' if on else 'Keep'} Rotation Glitches", ui.maskCheck.isChecked,
                       ui.maskCheck.setChecked)

        # x-y of the bead in the visible time window, coloured by time: shows off-centre attachment
        self.xy_panel = PlotPanel(time_axis=False)
        self.xy_plot = self.xy_panel.plot
        self.xy_plot.setLabel("bottom", "x (nm)")
        self.xy_plot.setLabel("left", "y (nm)")
        self.xy_plot.getPlotItem().setAspectLocked(True)
        self.xy_colours = pg.ColorBarItem(colorMap=pg.colormap.get("viridis"), interactive=False, width=12,
                                          label="Time (s)")
        self.xy_scatter = pg.ScatterPlotItem(size=4, pen=None)
        self.xy_plot.addItem(self.xy_scatter)
        self.xy_colours.setImageItem([], insert_in=self.xy_plot.getPlotItem())
        self.rot_panel = PlotPanel()
        self.time_panel = PlotPanel()
        self.rot_plot, self.z_plot = self.rot_panel.plot, self.time_panel.plot
        # turns and z share the time axis: zoom one, both follow
        # pyqtgraph's x-link aligns plots by screen position, wrong for plots of different widths: copy the range
        for source, target in ((self.z_plot, self.rot_plot), (self.rot_plot, self.z_plot)):
            source.getViewBox().sigXRangeChanged.connect(
                lambda _vb, rng, t=target: t.getViewBox().viewRange()[0] != list(rng) and t.setXRange(*rng, padding=0))
        self.rot_plot.linked, self.z_plot.linked = [self.z_plot], [self.rot_plot]
        self.rot_plot.setLabel("bottom", "Time (s)")
        self.rot_plot.setLabel("left", "Magnet turns")
        self.z_plot.setLabel("left", "z (nm)")
        self.z_plot.setLabel("bottom", "Time (s)")
        # magnet position on a second y axis of the turns plot (user's choice)
        item = self.rot_plot.getPlotItem()
        self.pos_view = pg.ViewBox()
        item.showAxis("right")
        item.scene().addItem(self.pos_view)
        item.getAxis("right").linkToView(self.pos_view)
        item.getAxis("right").setLabel("Magnet position (mm)")
        self.pos_view.setXLink(item.getViewBox())
        item.getViewBox().sigResized.connect(
            lambda: self.pos_view.setGeometry(item.getViewBox().sceneBoundingRect()))
        self.rot_legend = self.rot_plot.addLegend(offset=(10, 5))
        self._restyle()
        for plot in (self.xy_plot, self.rot_plot, self.z_plot):
            for axis in ("left", "bottom", "right"):
                plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
        self._xy_timer = QTimer(self, singleShot=True, interval=80)
        self._xy_timer.timeout.connect(self._plot_xy)
        self.z_plot.getViewBox().sigXRangeChanged.connect(lambda *_: self._xy_timer.start())
        # x-y and turns side by side on top, sharing the width (height set in _fit_squares); z, which needs the width, below
        self.top_row = QWidget()
        top = QHBoxLayout(self.top_row)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.xy_panel)
        top.addWidget(self.rot_panel)
        c.traceLayout.addWidget(self.top_row)
        c.traceLayout.addWidget(self.time_panel, 1)
        layout = c.layout()
        layout.setStretchFactor(c.traceHolder, 3)
        layout.setStretchFactor(c.beadTable, 1)
        c.installEventFilter(self)
        c.traceHolder.hide()

        self.type_group = QButtonGroup(self)
        for k, button in enumerate((ui.nickedButton, ui.supercoilableButton, ui.multipleButton)):
            self.type_group.addButton(button, k)
        self.type_group.idClicked.connect(lambda k: self.set_type(self.selected, TYPES[k]))
        ui.traceButton.clicked.connect(lambda: self._choose("trace"))
        ui.motorButton.clicked.connect(lambda: self._choose("motor"))
        ui.suggestButton.clicked.connect(self.use_automatic)
        ui.continueButton.clicked.connect(self.finished.emit)

        table = c.beadTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        for col in range(len(COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch if col == NOTE
                                        else QHeaderView.ResizeMode.ResizeToContents)
        table.itemSelectionChanged.connect(self._row_selected)
        table.itemChanged.connect(self._use_changed)
        table.viewport().installEventFilter(self)
        for key, slot in ((Qt.Key.Key_U, self._toggle_use), (Qt.Key.Key_Space, self._next_flagged),
                          (Qt.Key.Key_1, lambda: self.set_type(self.selected, TYPES[0])),
                          (Qt.Key.Key_2, lambda: self.set_type(self.selected, TYPES[1])),
                          (Qt.Key.Key_3, lambda: self.set_type(self.selected, TYPES[2]))):
            shortcut = QShortcut(QKeySequence(key), table, slot)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        table.setToolTip("1, 2, 3: Nicked, Supercoilable, Multiple tethered. U: use or exclude. "
                         "Space: next bead to check.")

        self._recompute_timer = QTimer(self, singleShot=True, interval=300)
        self._recompute_timer.timeout.connect(self.refresh)
        state_manager.stateChanged.connect(self._state_changed)
        self._show_files()
        QTimer.singleShot(0, self.refresh)

    def closeEvent(self, event):
        self.worker_manager.cleanup()
        event.accept()

    # state -------------------------------------------------------------------
    def _specs(self):
        return self.state_manager.get_state("bead_specs")

    def _magnetic(self):
        specs = self._specs()
        if specs is None:
            return np.array([], dtype=int)
        return np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())

    def _references(self):
        specs = self._specs()
        return np.flatnonzero((specs["Type"] == BeadType.REFERENCE).to_numpy() & specs["Include"].to_numpy(bool))

    def _table(self):
        return self.state_manager.get_state("rotation_classification")

    def _review(self):
        return list(self.state_manager.get_state("rotation_review") or [])

    def _automatic(self, bead):
        table = self._table()
        if table is None:
            return None
        row = table.loc[table["#Bead_ID"] == bead]
        return None if row.empty else row["Class"].iloc[0]

    def snapshot(self):
        return self._specs().copy(), self._review()

    def apply(self, snap):
        specs, review = snap
        self._applying = True
        try:
            self.state_manager.set_state("rotation_review", list(review))
            self.state_manager.set_state("bead_specs", specs.copy())
        finally:
            self._applying = False
        self._show()

    def _commit(self, text, change):
        before = self.snapshot()
        self._applying = True
        try:
            change()
        finally:
            self._applying = False
        self.undo_stack.push(RotationEdit(self, text, before, self.snapshot()))
        self._show()

    # inputs ------------------------------------------------------------------
    def _rotation_inputs(self):
        sm = self.state_manager
        keys = ("rot_bead_pos", "rot_mag_rot", "rot_mag_pos", "rot_time", "bead_specs")
        values = [sm.get_state(k) for k in keys]
        if any(v is None for v in values):
            return None
        specs = values[-1]
        return (id(values[0]), id(values[1]), tuple(self._magnetic()), tuple(self._references()),
                len(specs))

    def refresh(self):
        """Classify every magnetic bead in the background once the rotation test is loaded."""
        inputs = self._rotation_inputs()
        if inputs == self._inputs:
            self._show()
            return
        self._inputs = inputs
        self._run += 1
        self.results, self.envelopes = {}, {}
        if inputs is None:
            self._show()
            return
        sm = self.state_manager
        try:
            fce.verify_rot_data_consistency(sm)  # magnet resampled to the bead frames
        except ValueError as e:
            self.ui.statusLabel.setText(f"The rotation test does not match the data: {e}")
            return
        self._inputs = self._rotation_inputs()
        run, magnetic = self._run, self._magnetic()
        self.ui.statusLabel.setText(f"Classifying {len(magnetic)} magnetic beads…")
        current = self.ui.maskCheck.isChecked()
        for mask in (current, not current):  # both ready, so the mask toggle switches at once
            self.worker_manager.run_async(
                classify, sm.get_state("rot_bead_pos"), sm.get_state("rot_time"), sm.get_state("rot_mag_pos"),
                sm.get_state("rot_mag_rot"), magnetic, self._references(), mask,
                on_result=lambda result, m=mask: run == self._run and self._classified(m, *result),
                on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"Automatic classification failed: {msg}"))
        self._show()

    def _classified(self, mask, pos, table):
        self.results[mask] = (pos, table)
        if mask == self.ui.maskCheck.isChecked():
            self._use_result()

    def _mask_toggled(self, on):
        self.state_manager.set_state("mask_rotation_glitches", on)
        if on in self.results:
            self._use_result()
        elif self._inputs is not None:
            self.ui.statusLabel.setText("Classifying…")

    def _use_result(self):
        _pos, table = self.results[self.ui.maskCheck.isChecked()]
        first = self._table() is None
        self._applying = True
        try:
            self.state_manager.set_state("rotation_classification", table)
            if first:  # the automatic types are applied once per loaded test; your changes are kept after that
                self._apply_automatic(table)
        finally:
            self._applying = False
        self._show()
        if self.selected is None and len(self._magnetic()):
            self.canvas.beadTable.selectRow(0)
        else:
            self._plot_selected()

    def _pos(self):
        """Bead positions of the rotation test as used for the current mask choice, None until ready."""
        result = self.results.get(self.ui.maskCheck.isChecked())
        return None if result is None else result[0]

    def _apply_automatic(self, table):
        specs = self._specs().copy()
        review = []
        for b, cls in zip(table["#Bead_ID"], table["Class"]):
            if cls == re_.REVIEW:
                review.append(int(b))  # stays included with a mark until the user sets its type
            else:
                specs.loc[specs.index[b], "Tether Type"] = cls
        self.state_manager.set_state("rotation_review", review)
        self.state_manager.set_state("bead_specs", specs)

    def use_automatic(self):
        table = self._table()
        if table is not None:
            self._commit("Use Automatic Tether Types", lambda: self._apply_automatic(table))

    def _choose(self, role):
        caption = "Choose the Rotation Trace File" if role == "trace" else "Choose the Rotation Motor File"
        filters = "Data files (*.txt *.h5 *.hdf5);;All files (*)" if role == "trace" else "Text files (*.txt);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, caption, "", filters)
        if path:
            self.load(role, Path(path))

    def load(self, role, path):
        if role == "trace" and path.suffix.lower() in (".h5", ".hdf5"):
            loader = fce.load_rot_hdfdatafile
        else:
            loader = fce.load_rot_datafile if role == "trace" else fce.load_rot_motor_datafile
        label = self.ui.traceLabel if role == "trace" else self.ui.motorLabel
        label.setText(f"Reading {path.name}…")
        self.worker_manager.run_async(loader, path, self.state_manager,
                                      on_result=lambda _: self._show_files(),
                                      on_error=lambda msg, _tb: self._load_failed(label, msg))

    def _load_failed(self, label, msg):
        label.setText("No file chosen")
        QMessageBox.warning(self, "File Could Not Be Read", msg)

    def _show_files(self):
        files = self.state_manager.get_state("data_files") or {}
        for roles, label in ((("rotation_trace", "rotation_hdf"), self.ui.traceLabel),
                             (("rotation_motor", "rotation_hdf"), self.ui.motorLabel)):
            info = next((files[r] for r in roles if r in files), None)
            label.setText(Path(info["path"]).name if info else "No file chosen")
            label.setToolTip(info["path"] if info else "")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            self.load("motor" if "motor" in path.stem.lower() else "trace", path)

    # changes -----------------------------------------------------------------
    def set_type(self, bead, tether):
        if bead is None or self._specs().loc[self._specs().index[bead], "Tether Type"] == tether \
                and bead not in self._review():
            return

        def change():
            specs = self._specs().copy()
            specs.loc[specs.index[bead], "Tether Type"] = tether
            self.state_manager.set_state("rotation_review", [b for b in self._review() if b != bead])
            self.state_manager.set_state("bead_specs", specs)
        self._commit(f"Set Bead {bead + 1} to {tether}", change)

    def _use_changed(self, item):
        if self._applying or item.column() != USE:
            return
        self.set_use(int(item.data(Qt.ItemDataRole.UserRole)), item.checkState() == Qt.CheckState.Checked)

    def _toggle_use(self):
        if self.selected is not None:
            self.set_use(self.selected, not bool(self._specs()["Include"].iloc[self.selected]))

    def set_use(self, bead, use):
        if bool(self._specs()["Include"].iloc[bead]) == use:
            return

        def change():
            specs = self._specs().copy()
            specs.loc[specs.index[bead], "Include"] = use
            specs.loc[specs.index[bead], "Test Result"] = (TestResult.INCLUDED_BY_USER_ROTATION if use
                                                           else TestResult.EXCLUDED_BY_USER_ROTATION)
            self.state_manager.set_state("bead_specs", specs)
        self._commit(f"{'Use' if use else 'Exclude'} Bead {bead + 1}", change)

    def _state_changed(self, state):
        if self._applying:
            return
        changed = state.get("last_modified")
        if changed in ("rot_bead_pos", "rot_mag_rot", "rot_mag_pos", "rot_time"):
            self._show_files()
            self._recompute_timer.start()
        elif changed == "bead_specs":
            if self._rotation_inputs() != self._inputs:
                self._recompute_timer.start()
            else:
                self._show()

    # display -----------------------------------------------------------------
    def _reason(self, bead):
        table = self._table()
        if table is None:
            return ""
        row = table.loc[table["#Bead_ID"] == bead]
        if row.empty:
            return ""
        r = row.iloc[0]
        loc = QLocale()

        def part(name, label):
            rho, p, dz, ref = (r[f"Rho_{name}"], r[f"P_{name}"], r[f"Z_Change_{name}"],
                               r[f"Reference_Z_Change_{name}"])
            if not np.isfinite(rho):
                return f"{label}: too few turns"
            return (f"{label}: ρ = {loc.toString(float(rho), 'f', 2)}, z change "
                    f"{loc.toString(float(dz), 'f', 0)} nm (reference beads up to {loc.toString(float(ref), 'f', 0)} nm)")
        return part("low", "Low force") + "\n" + part("high", "High force")

    def _show(self):
        c, ui = self.canvas, self.ui
        specs, magnetic, table = self._specs(), self._magnetic(), self._table()
        loaded = self._inputs is not None
        c.emptyLabel.setVisible(not loaded)
        c.traceHolder.setVisible(loaded)
        ui.suggestButton.setEnabled(table is not None)
        review = self._review()
        self._applying = True
        try:
            self._fill_table(specs, magnetic, table, review)
        finally:
            self._applying = False
        if table is None:
            if loaded:
                ui.statusLabel.setText(f"Classifying {len(magnetic)} magnetic beads…")
            else:
                ui.statusLabel.setText("Load the rotation test to classify the tethers.")
        else:
            counts = {t: int((specs["Tether Type"].iloc[magnetic] == t).sum()) for t in TYPES}
            text = ", ".join(f"{n} {str(t).lower()}" for t, n in counts.items() if n)
            ui.statusLabel.setText(f"{len(magnetic)} magnetic beads: {text or 'none classified'}."
                                   + (f" {len(review)} to check." if review else ""))
        self._show_selected_inputs()

    def _fill_table(self, specs, magnetic, table, review):
        tbl, loc = self.canvas.beadTable, QLocale()
        tbl.setRowCount(len(magnetic))
        rows = {} if table is None else {int(r["#Bead_ID"]): r for _, r in table.iterrows()}
        for row, bead in enumerate(magnetic):
            r = rows.get(int(bead))
            tether = specs["Tether Type"].iloc[bead]
            auto = None if r is None else r["Class"]
            if bead in review:
                origin, note = "Automatic", "⚠ " + REVIEW_NOTE
            elif auto is None:
                origin, note = ("…" if self._inputs is not None else ""), ""
            elif auto == tether:
                origin, note = "Automatic", ""
            else:
                origin, note = "Changed by you", ""

            def num(name, digits):
                v = np.nan if r is None else r[name]
                return "…" if r is None and self._inputs is not None else (
                    "" if not np.isfinite(v) else loc.toString(float(v), "f", digits))
            cells = {BEAD: str(bead + 1), TYPE: str(tether) if tether is not None else "", FROM: origin,
                     RHO_LOW: num("Rho_low", 2), RHO_HIGH: num("Rho_high", 2),
                     DZ_LOW: num("Z_Change_low", 0), DZ_HIGH: num("Z_Change_high", 0), NOTE: note}
            for col in range(len(COLUMNS)):
                item = tbl.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    if col == USE:
                        flags |= Qt.ItemFlag.ItemIsUserCheckable
                    item.setFlags(flags)
                    if col not in (BEAD, TYPE, FROM, NOTE, USE):
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    tbl.setItem(row, col, item)
                item.setData(Qt.ItemDataRole.UserRole, int(bead))
                if col == USE:
                    item.setCheckState(Qt.CheckState.Checked if specs["Include"].iloc[bead]
                                       else Qt.CheckState.Unchecked)
                    item.setToolTip(str(specs["Test Result"].iloc[bead]))
                    continue
                if item.text() != cells[col]:
                    item.setText(cells[col])
                if col == BEAD and item.icon().isNull():
                    pixmap = QPixmap(10, 10)
                    pixmap.fill(bead_colour(int(bead), QPalette()))
                    item.setIcon(QIcon(pixmap))
                if col == NOTE:
                    item.setToolTip(note)

    def _row_selected(self):
        rows = self.canvas.beadTable.selectionModel().selectedRows()
        magnetic = self._magnetic()
        self.selected = int(magnetic[rows[0].row()]) if rows and rows[0].row() < len(magnetic) else None
        self._show_selected_inputs()
        self._plot_selected()

    def _show_selected_inputs(self):
        ui, bead = self.ui, self.selected
        has = bead is not None and self._specs() is not None
        ui.beadGroup.setEnabled(has)
        ui.beadGroup.setTitle(f"Bead {bead + 1}" if bead is not None else "Selected bead")
        self.type_group.setExclusive(False)
        for button in self.type_group.buttons():
            button.setChecked(False)
        self.type_group.setExclusive(True)
        if not has:
            ui.reasonLabel.setText("Select a bead in the table.")
            return
        tether = self._specs()["Tether Type"].iloc[bead]
        if tether in TYPES and bead not in self._review():
            self.type_group.button(TYPES.index(tether)).setChecked(True)
        reason = self._reason(bead)
        if bead in self._review():
            reason = REVIEW_NOTE + ".\n" + reason
        ui.reasonLabel.setText(reason)

    def _plot_selected(self):
        sm, bead = self.state_manager, self.selected
        self.xy_scatter.clear()
        self.rot_plot.clear()
        self.pos_view.clear()
        self.rot_legend.clear()
        self.z_plot.clear()
        if bead is None or self._inputs is None:
            return
        pal = QPalette()
        text = pal.color(QPalette.ColorRole.Text)
        time = sm.get_state("rot_time")
        mag_rot = sm.get_state("rot_mag_rot")
        pos = self._pos()
        if time is None or mag_rot is None or len(mag_rot) != len(time) or pos is None:
            return
        turns = self.rot_plot.plot(time, mag_rot, pen=pg.mkPen(text, width=LINE_WIDTH))
        mag_pos = sm.get_state("rot_mag_pos")
        position = pg.PlotDataItem(time, mag_pos, pen=pg.mkPen(pal.color(QPalette.ColorRole.Accent), width=LINE_WIDTH,
                                                                   style=Qt.PenStyle.DashLine))
        self.pos_view.addItem(position)
        self.pos_view.enableAutoRange(axis=pg.ViewBox.YAxis)
        self.rot_legend.addItem(turns, "Turns")
        self.rot_legend.addItem(position, "Magnet position")
        key = (bead, self.ui.maskCheck.isChecked())
        if key in self.envelopes:
            self._plot_trace(bead, self.envelopes[key])
        else:
            run = self._run
            self.worker_manager.run_async(trace_envelope, time, pos[:, bead, 2],
                                          on_result=lambda env: run == self._run and self._envelope_ready(key, env))

    def _envelope_ready(self, key, envelope):
        self.envelopes[key] = envelope
        if key == (self.selected, self.ui.maskCheck.isChecked()):
            self._plot_trace(key[0], envelope)

    def _plot_trace(self, bead, envelope):
        curve = self.z_plot.add_long_curve(self.state_manager.get_state("rot_time"), self._pos()[:, bead, 2], envelope)
        curve.setPen(pg.mkPen(bead_colour(bead, QPalette()), width=LINE_WIDTH))
        self.time_panel.plot.fit_all()
        self._plot_xy()

    def _plot_xy(self):
        """x-y of the selected bead in the time window the z plot shows, coloured early to late."""
        sm, bead = self.state_manager, self.selected
        time, pos = sm.get_state("rot_time"), self._pos()
        if bead is None or time is None or pos is None:
            return
        lo, hi = self.z_plot.getViewBox().viewRange()[0]
        a, b = np.searchsorted(time, [lo, hi])
        # shortcut: every n-th frame above 20 000 points keeps the redraw fast; draw all if detail is needed
        step = max(1, (b - a) // 20000)
        t, x, y = time[a:b:step], pos[a:b:step, bead, 0], pos[a:b:step, bead, 1]
        ok = np.isfinite(x) & np.isfinite(y)
        t, x, y = t[ok], x[ok], y[ok]
        if t.size == 0:
            self.xy_scatter.clear()
            return
        cmap = self.xy_colours.colorMap()
        span = max(t[-1] - t[0], 1e-12)
        self.xy_scatter.setData(x, y, brush=cmap.map((t - t[0]) / span, mode="qcolor"))
        self.xy_colours.setLevels((t[0], t[-1]))
        self.xy_plot.fit_all()

    def _next_flagged(self):
        review, magnetic = self._review(), [int(b) for b in self._magnetic()]
        if not review:
            return
        start = magnetic.index(self.selected) + 1 if self.selected in magnetic else 0
        bead = next(b for b in magnetic[start:] + magnetic[:start] if b in review)
        self.canvas.beadTable.selectRow(magnetic.index(bead))

    def _restyle(self):
        """Colour-bar text in palette colours (pyqtgraph defaults to fixed grey; legends: PalettePlot)."""
        for name in ("left", "right", "top", "bottom"):  # the label sits on the left axis, the values on the right
            style_axis(self.xy_colours.getAxis(name))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "rot_legend"):
            self._restyle()
            self._plot_selected()  # curve pens take palette colours when drawn
        super().changeEvent(event)

    def _fit_squares(self):
        """x-y and turns plots share the width; their height is half the width (square) but at most 42 % of
        the canvas height, so in a wide window they stretch into rectangles instead of leaving space empty."""
        m = self.canvas.layout().contentsMargins()
        width = self.canvas.width() - m.left() - m.right() - self.top_row.layout().spacing()
        side = max(150, min(width // 2, int(0.42 * self.canvas.height())))
        self.top_row.setFixedHeight(side)

    def eventFilter(self, obj, event):
        if obj is self.canvas and event.type() == QEvent.Type.Resize:
            self._fit_squares()
        table = self.canvas.beadTable
        if obj is table.viewport() and click_clears_selection(table, event):
            return True
        return super().eventFilter(obj, event)
