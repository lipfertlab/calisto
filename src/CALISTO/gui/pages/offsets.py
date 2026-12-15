# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Offsets step: the height of each magnetic bead at the surface, from an offset recording,
one value for all magnetic beads, or an offset table."""
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QDoubleValidator, QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHeaderView, QMessageBox, QSizePolicy, QTableWidgetItem,
                               QWidget)

from ...engines import fcalibration_engine as fce
from ...engines import offset_engine as oe
from ...engines.engine import BeadType, FileType, TestResult
from ...engines.fcalibration_engine import OffsetType
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import Envelope, PlotPanel, build_panes, click_clears_selection

COLUMNS = ["Bead", "Use", "Offset (nm)", "From", "Minimum (nm)", "GMM (nm)", "Difference (nm)", "u (nm)", "Note"]
BEAD, USE, OFFSET, FROM, MINIMUM, GMM, DIFF, UNC, NOTE = range(len(COLUMNS))
RECORDING_COLUMNS = (MINIMUM, GMM, DIFF)
METHODS = ("Minimum", "GMM", "Manual")
SOURCES = (OffsetType.OFFSET_DATA, OffsetType.OFFSET_CONSTANT, OffsetType.OFFSET_TABLE)
SOURCE_NAMES = {OffsetType.OFFSET_DATA: "Offset recording", OffsetType.OFFSET_CONSTANT: "One value",
                OffsetType.OFFSET_TABLE: "Offset table"}


def recording_traces(rawdata, time, specs, mask):
    """Background job: reference-subtracted z of every bead in the offset recording, and the smoothing of the
    Minimum method from its reference beads (None with fewer than two)."""
    return (oe.offset_traces(rawdata, time, specs, mask),
            oe.reference_smoothing(oe.reference_z(rawdata, time, specs, mask)))


def recording_offsets(traces, beads, out, smoothing=None, progress_callback=None):
    """Background job: Minimum, GMM and u_stat of each bead, filled into `out` as beads finish."""
    def done(bead, result):
        out[bead] = result
        if progress_callback:
            progress_callback(int(100 * len(out) / max(len(beads), 1)), str(bead))
    oe.bead_offsets(traces, beads, done, smoothing)
    return out


def trace_envelopes(time, trace, smoothing=None):
    """Background job: zoom pyramids of the trace and of the moving average the Minimum method uses, and
    (window, u, from references) of that average; NaN and None for a trace with tracking gaps."""
    trace = np.asarray(trace, dtype=float)
    if not np.isfinite(trace).all():
        smooth, used = np.full(trace.shape, np.nan), None
    else:
        used = (*smoothing, True) if smoothing else (*oe.own_smoothing(trace), False)
        smooth = oe.moving_average(trace, used[0])
    return Envelope(time, trace), smooth, Envelope(time, smooth), used


class OffsetEdit(QUndoCommand):
    """One undoable change of the offsets: the whole offset state before and after."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after, self.first = page, before, after, True

    def redo(self):
        if self.first:  # already applied when pushed
            self.first = False
            return
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class OffsetsPage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.traces = None       # reference-subtracted z of the offset recording (frames, beads)
        self.smoothing = None    # (window, u_track) of the Minimum method from the reference beads
        self.results = {}        # bead -> (Minimum, GMM, u_stat), filled as beads finish
        self.envelopes = {}      # bead -> Envelope of its offset trace
        self.table_offsets = None  # offsets of all beads from the last offset table
        self.selected = None     # bead shown in the plot
        self._inputs = None      # what the current traces were computed from
        self._run = 0            # results of superseded background jobs are dropped
        self._applying = False
        self.setAcceptDrops(True)

        self.canvas, self.ui, self.inspector = build_panes(self, "offsets_canvas", "offsets_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyLabel, ui.recordingFileLabel, ui.tableFileLabel, ui.statusLabel):
            secondary(label)
        # per-bead choices only exist for a recording
        ui.sourceStack.currentChanged.connect(self._fit_source_panel)
        self._fit_source_panel(ui.sourceStack.currentIndex())

        self.trace_panel = PlotPanel()
        self.plot = self.trace_panel.plot
        self.plot.setLabel("bottom", "Time (s)")
        self.plot.setLabel("left", "z − reference (nm)")
        for axis in ("left", "bottom"):
            self.plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
        c.traceLayout.addWidget(self.trace_panel)
        c.traceHolder.hide()

        self.source_group = QButtonGroup(self)
        for k, button in enumerate((ui.recordingButton, ui.valueButton, ui.tableButton)):
            self.source_group.addButton(button, k)
        self.source_group.idClicked.connect(self._source_clicked)
        self.method_group = QButtonGroup(self)
        for k, button in enumerate((ui.minimumButton, ui.gmmButton, ui.manualButton)):
            self.method_group.addButton(button, k)
        self.method_group.idClicked.connect(lambda k: self.set_method(METHODS[k]))
        ui.manualSpin.valueChanged.connect(lambda v: self.set_method("Manual", v))
        ui.uncertaintySpin.valueChanged.connect(self._uncertainty_changed)
        ui.valueSpin.valueChanged.connect(self._value_changed)
        ui.recordingChooseButton.clicked.connect(self._choose_recording)
        ui.tableChooseButton.clicked.connect(self._choose_table)
        validator = QDoubleValidator(self)
        for edit in (ui.rangeMinEdit, ui.rangeMaxEdit):
            edit.setValidator(validator)
            edit.editingFinished.connect(self._range_changed)
        ui.saveButton.clicked.connect(self._save_table)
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
        use = QShortcut(QKeySequence(Qt.Key.Key_U), table, self._toggle_use)
        use.setContext(Qt.ShortcutContext.WidgetShortcut)
        table.viewport().installEventFilter(self)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        flagged = QShortcut(QKeySequence(Qt.Key.Key_Space), table, self._next_flagged)
        flagged.setContext(Qt.ShortcutContext.WidgetShortcut)
        table.setToolTip("Space: next bead with a note. U: use or exclude the selected bead.")

        self._recompute_timer = QTimer(self, singleShot=True, interval=300)
        self._recompute_timer.timeout.connect(self.refresh)
        state_manager.stateChanged.connect(self._state_changed)
        self._restore_inputs()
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

    def _methods(self):
        return dict(self.state_manager.get_state("offset_methods") or {})

    def _choice(self, bead):
        return self._methods().get(int(bead), {"method": "Minimum", "manual": np.nan, "u": np.nan})

    def _source(self):
        return self.state_manager.get_state("offset_type")

    def snapshot(self):
        sm = self.state_manager
        return {"specs": self._specs().copy(), "type": sm.get_state("offset_type"),
                "methods": self._methods(), "constant": sm.get_state("offset_constant"),
                "filter": sm.get_state("offset_filter"), "saved": dict(sm.get_state("offset_filter_saved") or {}),
                "table_offsets": self.table_offsets}

    def apply(self, snap):
        """Make `snap` the offset state (undo and redo come through here)."""
        sm = self.state_manager
        self._applying = True
        try:
            self.table_offsets = snap["table_offsets"]
            for key, value in (("offset_type", snap["type"]), ("offset_methods", snap["methods"]),
                               ("offset_constant", snap["constant"]), ("offset_filter", snap["filter"]),
                               ("offset_filter_saved", snap["saved"]), ("bead_specs", snap["specs"])):
                sm.set_state(key, value)
            sm.set_state("measurements_outdated", True)
        finally:
            self._applying = False
        self._restore_inputs()
        self._show()

    def _commit(self, text, change):
        """Run `change()` on the state, re-apply the offset range, and push it as one undo step."""
        before = self.snapshot()
        self._applying = True
        try:
            change()
            lo, hi = self._range()
            fce.process_offset_filter(self.state_manager, lo, hi)
            self.state_manager.set_state("offset_filter", (lo, hi))
            self.state_manager.set_state("offset_traces", self.traces)
            self.state_manager.set_state("measurements_outdated", True)
        finally:
            self._applying = False
        self.undo_stack.push(OffsetEdit(self, text, before, self.snapshot()))
        self._show()

    def _set_offsets(self, offsets, source):
        """offsets: bead -> value (magnetic beads, or all beads for a table)."""
        specs = self._specs().copy()
        for bead, value in offsets.items():
            specs.at[specs.index[bead], "Offset"] = value
        self.state_manager.set_state("bead_specs", specs)
        self.state_manager.set_state("offset_type", source)

    def _recording_offsets(self):
        offsets = {}
        for bead in self._magnetic():
            choice, result = self._choice(bead), self.results.get(int(bead))
            if choice["method"] == "Manual":
                offsets[bead] = choice["manual"]
            elif result is not None:
                offsets[bead] = result[0] if choice["method"] == "Minimum" else result[1]
        return offsets

    def _state_changed(self, state):
        if self._applying:
            return
        changed = state.get("last_modified")
        if changed in (None, "bead_specs", "mask_reference_glitches", "offset_rawdata", "offset_time"):
            if self._trace_inputs() != self._inputs:
                self._recompute_timer.start()
            elif changed == "bead_specs":
                self._show()

    def _trace_inputs(self):
        """What the offset traces depend on: the recording, reference beads in use, glitch masking."""
        sm, specs = self.state_manager, self._specs()
        raw = sm.get_state("offset_rawdata")
        if raw is None or specs is None:
            return None
        refs = tuple(np.flatnonzero(((specs["Type"] == BeadType.REFERENCE) & specs["Include"].astype(bool)).to_numpy()))
        return (id(raw), refs, sm.get_state("mask_reference_glitches") is not False)

    # background work ---------------------------------------------------------
    def refresh(self):
        """Recompute the offset traces and both offsets of every magnetic bead in the background."""
        inputs = self._trace_inputs()
        self._inputs = inputs
        self._run += 1
        if inputs is None:
            self.traces, self.results, self.envelopes = None, {}, {}
            self._show()
            return
        run, sm = self._run, self.state_manager
        self.ui.statusLabel.setText("Subtracting the reference beads from the offset recording…")
        self.worker_manager.run_async(
            recording_traces, sm.get_state("offset_rawdata"), sm.get_state("offset_time"), self._specs().copy(),
            inputs[2],
            on_result=lambda result: run == self._run and self._traces_ready(*result),
            on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"The offset recording could not be read: {msg}"))

    def _traces_ready(self, traces, smoothing):
        self.traces, self.smoothing, self.results, self.envelopes = traces, smoothing, {}, {}
        self.state_manager.set_state("offset_traces", traces)
        beads = [int(b) for b in self._magnetic()]
        run, out = self._run, {}
        self._show()
        self.worker_manager.run_async(
            recording_offsets, traces, beads, out, smoothing, use_progress=True,
            on_progress=lambda _p, bead: run == self._run and self._bead_ready(int(bead), out),
            on_result=lambda _: run == self._run and self._all_ready(out),
            on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"Offsets could not be found: {msg}"))
        if self.selected is not None:
            self._draw_selected()

    def _bead_ready(self, bead, out):
        self.results[bead] = out[bead]
        self._show()

    def _all_ready(self, out):
        self.results = dict(out)
        if self._source() in (None, OffsetType.OFFSET_DATA):
            # the recording is the source: put its offsets in use as soon as they are known
            self._commit("Offsets from Recording", lambda: self._set_offsets(self._recording_offsets(),
                                                                            OffsetType.OFFSET_DATA))
        else:
            self._show()

    def _fit_source_panel(self, k):
        """The source panel takes the height of the shown page only, not of the tallest one;
        per-bead choices only exist for a recording."""
        stack = self.ui.sourceStack
        for i in range(stack.count()):
            policy = QSizePolicy.Policy.Preferred if i == k else QSizePolicy.Policy.Ignored
            stack.widget(i).setSizePolicy(QSizePolicy.Policy.Preferred, policy)
        stack.adjustSize()
        self.ui.beadGroup.setVisible(k == 0)

    # inputs ------------------------------------------------------------------
    def _source_clicked(self, k):
        source = SOURCES[k]
        self.ui.sourceStack.setCurrentIndex(k)
        if source == self._source():
            return
        if source == OffsetType.OFFSET_DATA and self.results:
            self._commit("Offsets from Recording", lambda: self._set_offsets(self._recording_offsets(), source))
        elif source == OffsetType.OFFSET_CONSTANT and self.state_manager.get_state("offset_constant") is not None:
            self._value_changed(self.ui.valueSpin.value())
        elif source == OffsetType.OFFSET_TABLE and self.table_offsets is not None:
            offsets = dict(enumerate(self.table_offsets))
            self._commit("Offsets from Table", lambda: self._set_offsets(offsets, source))
        else:
            self._show()  # nothing to use yet: the panel asks for it

    def _value_changed(self, value):
        if self._applying:
            return
        def change():
            self.state_manager.set_state("offset_constant", float(value))
            self._set_offsets({b: float(value) for b in self._magnetic()}, OffsetType.OFFSET_CONSTANT)
        self._commit(f"Offset {QLocale().toString(float(value), 'f', 1)} nm for All Magnetic Beads", change)

    def set_method(self, method, manual=None):
        bead = self.selected
        if self._applying or bead is None:
            return
        choice = dict(self._choice(bead))
        result = self.results.get(bead)
        if method == "Manual" and manual is None:
            current = self._specs()["Offset"].iloc[bead]
            manual = current if np.isfinite(current) else (result[0] if result else 0.0)
        if method == choice["method"] and (manual is None or manual == choice["manual"]):
            return
        choice["method"] = method
        if manual is not None:
            choice["manual"] = float(manual)
        methods = self._methods()
        methods[bead] = choice

        def change():
            self.state_manager.set_state("offset_methods", methods)
            self._set_offsets(self._recording_offsets(), OffsetType.OFFSET_DATA)
        self._commit(f"{method} Offset for Bead {bead + 1}", change)

    def _uncertainty_changed(self, value):
        bead = self.selected
        if self._applying or bead is None:
            return
        methods = self._methods()
        methods[bead] = dict(self._choice(bead), u=float(value) if value > 0 else np.nan)
        self._commit(f"Offset Uncertainty for Bead {bead + 1}",
                     lambda: self.state_manager.set_state("offset_methods", methods))

    def _range(self):
        def number(edit, default):
            text = edit.text().strip()
            if not text:
                return default
            value, ok = QLocale().toDouble(text)
            return value if ok else default
        return number(self.ui.rangeMinEdit, -np.inf), number(self.ui.rangeMaxEdit, np.inf)

    def _range_changed(self):
        if self._applying or self._range() == tuple(self.state_manager.get_state("offset_filter") or (-np.inf, np.inf)):
            return
        self._commit("Change Offset Range", lambda: None)

    def _choose_recording(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Offset Recording", "",
                                              "Recordings (*.txt *.h5);;Text files (*.txt);;HDF5 files (*.h5)")
        if path:
            self.load_recording(Path(path))

    def load_recording(self, path):
        file_type = FileType.HDF5 if path.suffix == ".h5" else FileType.PLAINTEXT
        self.ui.recordingFileLabel.setText(path.name)
        self.ui.recordingFileLabel.setToolTip(str(path))
        self.ui.statusLabel.setText(f"Reading {path.name}…")
        self.worker_manager.run_async(
            fce.offset_data_load, path, file_type, self.state_manager,
            on_result=lambda _: self.refresh(),
            on_error=lambda msg, _tb: self._load_failed(path, msg))

    def _load_failed(self, path, msg):
        self.ui.recordingFileLabel.setText("No file chosen")
        QMessageBox.warning(self, "Offset Recording Not Loaded",
                            f"{path.name} could not be read: {msg}\nChoose a recording with the same beads as the data.")

    def _choose_table(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose Offset Table", "", "Text files (*.txt)")
        if not path:
            return
        path = Path(path)
        before = self.snapshot()
        try:
            self._applying = True
            fce.offset_table_load(path, self.state_manager)
        except Exception as e:
            self._applying = False
            self.apply(before)
            QMessageBox.warning(self, "Offset Table Not Loaded",
                                f"{path.name} could not be read: {e}\n"
                                "The table needs one line per bead: bead number, then offset in nm.")
            return
        finally:
            self._applying = False
        self.table_offsets = self._specs()["Offset"].to_numpy(dtype=float).copy()
        self.ui.tableFileLabel.setText(f"{path.name}: {len(self.table_offsets)} beads")
        self.ui.tableFileLabel.setToolTip(str(path))
        self.apply(before)  # take the loaded offsets through the undo stack
        offsets = dict(enumerate(self.table_offsets))
        self._commit("Offsets from Table", lambda: self._set_offsets(offsets, OffsetType.OFFSET_TABLE))

    def _save_table(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Offset Table", "offsets.txt", "Text files (*.txt)")
        if not path:
            return
        offsets = self._specs()["Offset"].to_numpy(dtype=float)
        np.savetxt(path, np.column_stack((np.arange(len(offsets)), offsets)),
                   header="Bead ID, Offset (nm)", fmt="%d %.6f")
        self.ui.statusLabel.setText(f"Saved {Path(path).name}.")

    def dragEnterEvent(self, event):
        if any(u.toLocalFile().endswith((".txt", ".h5")) for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        path = Path(event.mimeData().urls()[0].toLocalFile())
        self.source_group.button(0).click()
        self.load_recording(path)
        event.acceptProposedAction()

    def _restore_inputs(self):
        """Show the state's choices in the inspector without making new undo steps."""
        sm, ui = self.state_manager, self.ui
        self._applying = True
        try:
            source = self._source()
            k = SOURCES.index(source) if source in SOURCES else 0
            self.source_group.button(k).setChecked(True)
            ui.sourceStack.setCurrentIndex(k)
            if sm.get_state("offset_constant") is not None:
                ui.valueSpin.setValue(float(sm.get_state("offset_constant")))
            lo, hi = sm.get_state("offset_filter") or (-np.inf, np.inf)
            ui.rangeMinEdit.setText("" if not np.isfinite(lo) else QLocale().toString(float(lo)))
            ui.rangeMaxEdit.setText("" if not np.isfinite(hi) else QLocale().toString(float(hi)))
            files = sm.get_state("data_files") or {}
            if "offset_data" in files:
                ui.recordingFileLabel.setText(Path(files["offset_data"]["path"]).name)
        finally:
            self._applying = False

    # display -----------------------------------------------------------------
    def _show(self):
        self._fill_table()
        self._show_selected_inputs()
        self._update_status()

    def _notes(self):
        """bead -> (short note, full reason) for beads that need a look."""
        specs, notes = self._specs(), {}
        if specs is None:
            return notes
        table = None
        if self.traces is not None and len(self.results) == len(self._magnetic()) and len(self.results):
            table = oe.offset_table(self.traces, specs, [self.results[int(b)] for b in self._magnetic()],
                                    smoothing=self.smoothing)
            table = table.set_index("#Bead_ID")
        for bead in self._magnetic():
            parts = []
            if specs["Test Result"].iloc[bead] == TestResult.EXCLUDED_BY_OFFSET_FILTER:
                parts.append("Excluded: offset outside the allowed range")
            if table is not None:
                row = table.loc[bead]
                if row["Methods_Disagree"]:
                    parts.append(f"Minimum and GMM differ by {abs(row['Method_Difference']):.0f} nm: check the trace")
                if row["Far_From_Median"]:
                    parts.append(f"{abs(row['Distance_From_Median']):.0f} nm from the median of the beads")
                if row["Tracking_Gaps"]:
                    parts.append("The trace has tracking gaps")
            if parts:
                notes[int(bead)] = (parts[0] + (f" (+{len(parts) - 1})" if len(parts) > 1 else ""), ". ".join(parts) + ".")
        return notes

    def _fill_table(self):
        table, specs = self.canvas.beadTable, self._specs()
        beads = self._magnetic()
        source, has_recording = self._source(), self.traces is not None
        self.canvas.emptyLabel.setVisible(source is None and not has_recording)
        self.canvas.traceHolder.setVisible(has_recording)
        for col in RECORDING_COLUMNS:
            table.setColumnHidden(col, not has_recording)
        notes = self._notes()
        num = lambda v, d=1: "—" if v is None or not np.isfinite(v) else QLocale().toString(float(v), "f", d)
        table.blockSignals(True)
        table.setRowCount(len(beads))
        for row, bead in enumerate(beads):
            bead = int(bead)
            result, choice = self.results.get(bead), self._choice(bead)
            pending = has_recording and result is None
            if source == OffsetType.OFFSET_DATA:
                origin = choice["method"]
            else:
                origin = SOURCE_NAMES.get(source, "Not set")
            if source == OffsetType.OFFSET_DATA and choice["method"] == "Minimum" and result is not None:
                u = self._minimum_uncertainty(bead)
            elif source == OffsetType.OFFSET_DATA and choice["method"] == "Manual":
                u = choice["u"]
            else:
                u = np.nan
            note, reason = notes.get(bead, ("", ""))
            cells = [str(bead + 1), "",
                     "…" if pending and source == OffsetType.OFFSET_DATA else num(specs["Offset"].iloc[bead]),
                     origin,
                     "…" if pending else num(result[0] if result else None),
                     "…" if pending else num(result[1] if result else None),
                     "…" if pending else num(result[0] - result[1] if result else None),
                     num(u),
                     ("⚠ " + note) if note else ""]
            for col, text in enumerate(cells):
                old = table.item(row, col)
                if col == USE:
                    state = Qt.CheckState.Checked if specs["Include"].iloc[bead] else Qt.CheckState.Unchecked
                    if old is None:
                        old = QTableWidgetItem()
                        old.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                        old.setData(Qt.ItemDataRole.UserRole, bead)
                        table.setItem(row, col, old)
                    old.setData(Qt.ItemDataRole.UserRole, bead)
                    old.setCheckState(state)
                    old.setToolTip(str(specs["Test Result"].iloc[bead]))
                    continue
                if old is not None and old.text() == text and old.toolTip() == reason:
                    continue
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, bead)
                if col != NOTE and col != FROM:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if col == BEAD:
                    pixmap = QPixmap(10, 10)
                    pixmap.fill(bead_colour(bead, QPalette()))
                    item.setIcon(QIcon(pixmap))
                if col == UNC and text == "—":
                    item.setToolTip("Known only for the Minimum offset of a recording, or when you enter it "
                                    "for a manual offset. Not given when Minimum and GMM disagree.")
                elif reason:
                    item.setToolTip(reason)
                table.setItem(row, col, item)
        table.blockSignals(False)

    def _minimum_uncertainty(self, bead):
        """Offset_Error for one bead: u_stat and u_method, NaN when the methods disagree."""
        minimum, gmm, u_stat = self.results[bead]
        diff = abs(minimum - gmm)
        if not np.isfinite(diff) or diff > oe.METHOD_TOLERANCE_NM:
            return np.nan
        return float(np.hypot(u_stat, diff / (2 * np.sqrt(3))))

    def _show_selected_inputs(self):
        ui, bead = self.ui, self.selected
        has = bead is not None and self.traces is not None
        ui.beadGroup.setEnabled(has)
        ui.beadGroup.setTitle(f"Bead {bead + 1}" if bead is not None else "Selected bead")
        self._show_smoothing()
        if not has:
            return
        choice = self._choice(bead)
        self._applying = True
        try:
            self.method_group.button(METHODS.index(choice["method"])).setChecked(True)
            current = self._specs()["Offset"].iloc[bead]
            ui.manualSpin.setValue(float(current) if np.isfinite(current) else 0.0)
            ui.uncertaintySpin.setValue(choice["u"] if np.isfinite(choice["u"]) else 0.0)
        finally:
            self._applying = False
        manual = choice["method"] == "Manual"
        ui.uncertaintySpin.setEnabled(manual)
        ui.uncertaintyLabel.setEnabled(manual)
        self._update_lines()

    def _update_status(self):
        beads, specs = self._magnetic(), self._specs()
        if specs is None or not len(beads):
            self.ui.statusLabel.setText("No magnetic beads.")
            self.ui.continueButton.setEnabled(False)
            return
        if self.traces is not None and len(self.results) < len(beads):
            self.ui.statusLabel.setText(f"Finding offsets: {len(self.results)} of {len(beads)} beads…")
        else:
            offsets = specs["Offset"].to_numpy(dtype=float)[beads]
            notes = self._notes()
            parts = [f"{int(np.isfinite(offsets).sum())} of {len(beads)} magnetic beads have an offset"]
            if notes:
                parts.append(f"{len(notes)} with a note")
            self.ui.statusLabel.setText(", ".join(parts) + ".")
        self.ui.continueButton.setEnabled(self._source() is not None)

    # plot --------------------------------------------------------------------
    def _row_selected(self):
        rows = self.canvas.beadTable.selectionModel().selectedRows()
        item = self.canvas.beadTable.item(rows[0].row(), BEAD) if rows else None
        self.selected = int(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None
        self._show_selected_inputs()
        self._draw_selected()

    def _draw_selected(self):
        self.plot.clear()
        self._lines = {}
        bead = self.selected
        if bead is None or self.traces is None:
            return
        if bead in self.envelopes:
            self._plot_trace(bead, self.envelopes[bead])
            return
        run = self._run
        time = self.state_manager.get_state("offset_time")
        self.worker_manager.run_async(trace_envelopes, time, self.traces[:, bead], self.smoothing,
                                      on_result=lambda built: run == self._run and self._envelope_ready(bead, built))

    def _envelope_ready(self, bead, built):
        self.envelopes[bead] = built
        if bead == self.selected:
            self._plot_trace(bead, built)
            self._show_smoothing()

    def _show_smoothing(self):
        built, label = self.envelopes.get(self.selected), self.ui.smoothingLabel
        smoothing = built[3] if built is not None else None
        time = self.state_manager.get_state("offset_time")
        if smoothing is None or time is None or len(time) < 2:
            label.setText("")
            return
        window, u, from_references = smoothing
        loc = QLocale()
        seconds = window * float(np.median(np.diff(time)))
        source = "reference beads" if from_references else "this bead (no reference beads)"
        label.setText(f"Minimum: moving average over {loc.toString(seconds, 'g', 3)} s ({window} frames), "
                      f"from the {source}; tracking error left ±{loc.toString(u, 'f', 2)} nm")
        label.setToolTip("The window is where the Allan variance of the reference beads, each minus their mean, "
                         "is smallest: averaging longer no longer reduces the tracking error.")

    def _plot_trace(self, bead, built):
        envelope, smooth, smooth_envelope, _smoothing = built
        time = self.state_manager.get_state("offset_time")
        colour = bead_colour(bead, QPalette())
        faint = QPalette().color(QPalette.ColorRole.PlaceholderText)
        curve = self.plot.add_long_curve(time, self.traces[:, bead], envelope)
        curve.setPen(pg.mkPen(faint, width=LINE_WIDTH))
        smoothed = self.plot.add_long_curve(time, smooth, smooth_envelope)
        smoothed.setPen(pg.mkPen(colour, width=EMPHASIS_WIDTH))
        smoothed.setZValue(5)
        text = QPalette().color(QPalette.ColorRole.Text)
        accent = QPalette().color(QPalette.ColorRole.Accent)
        self._lines = {
            "Minimum": pg.InfiniteLine(angle=0, pen=pg.mkPen(text, width=EMPHASIS_WIDTH, style=Qt.PenStyle.DashLine),
                                       label="Minimum", labelOpts={"position": 0.05}),
            "GMM": pg.InfiniteLine(angle=0, pen=pg.mkPen(text, width=EMPHASIS_WIDTH, style=Qt.PenStyle.DotLine),
                                   label="GMM", labelOpts={"position": 0.15}),
            "used": pg.InfiniteLine(angle=0, movable=True, pen=pg.mkPen(accent, width=EMPHASIS_WIDTH),
                                    label="In use (drag to set by hand)", labelOpts={"position": 0.6}),
        }
        for line in self._lines.values():
            line.setZValue(20)
            self.plot.addItem(line, ignoreBounds=True)
        self._lines["used"].sigPositionChangeFinished.connect(lambda line: self.set_method("Manual", line.value()))
        self._update_lines()
        self.plot.fit_all()

    def _update_lines(self):
        lines, bead = getattr(self, "_lines", {}), self.selected
        if not lines or bead is None:
            return
        result = self.results.get(bead)
        for k, name in enumerate(("Minimum", "GMM")):
            value = result[k] if result is not None else np.nan
            lines[name].setVisible(bool(np.isfinite(value)))
            if np.isfinite(value):
                lines[name].setValue(value)
        used = self._specs()["Offset"].iloc[bead]
        lines["used"].setVisible(bool(np.isfinite(used)))
        if np.isfinite(used):
            lines["used"].setValue(float(used))

    def _next_flagged(self):
        notes, beads = self._notes(), [int(b) for b in self._magnetic()]
        if not notes:
            return
        start = beads.index(self.selected) + 1 if self.selected in beads else 0
        order = beads[start:] + beads[:start]
        bead = next(b for b in order if b in notes)
        self.canvas.beadTable.selectRow(beads.index(bead))

    def eventFilter(self, obj, event):
        table = self.canvas.beadTable
        if obj is table.viewport() and click_clears_selection(table, event):
            return True
        return super().eventFilter(obj, event)

    # use / exclude -------------------------------------------------------------
    def _use_changed(self, item):
        if self._applying or item.column() != USE:
            return
        bead = int(item.data(Qt.ItemDataRole.UserRole))
        self.set_use(bead, item.checkState() == Qt.CheckState.Checked)

    def _toggle_use(self):
        if self.selected is not None:
            self.set_use(self.selected, not bool(self._specs()["Include"].iloc[self.selected]))

    def set_use(self, bead, use):
        specs = self._specs()
        if bool(specs["Include"].iloc[bead]) == use:
            return

        def change():
            new = self._specs().copy()
            new.at[new.index[bead], "Include"] = use
            new.at[new.index[bead], "Test Result"] = (TestResult.INCLUDED_BY_USER_OFFSETS if use
                                                       else TestResult.EXCLUDED_BY_USER_OFFSETS)
            saved = dict(self.state_manager.get_state("offset_filter_saved") or {})
            saved.pop(new.index[bead], None)  # the user's choice replaces the range's
            self.state_manager.set_state("offset_filter_saved", saved)
            self.state_manager.set_state("bead_specs", new)
        self._commit(f"{'Use' if use else 'Exclude'} Bead {bead + 1}", change)
