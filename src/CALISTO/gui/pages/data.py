# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Data page: canvas with a preview of the loaded data, inspector with setup, files and parameters."""
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPalette, QUndoStack
from PySide6.QtWidgets import (QApplication, QFileDialog, QHeaderView, QMessageBox,
                               QTableWidgetItem, QWidget)

from ...engines import landing_engine as engine
from ...engines.bead_survey import NOTE_STUCK, NOTE_TRASH, WINDOW_S, BeadSurvey, survey
from ..richheader import RichHeaderView
from ..uiloader import load_ui, secondary, style_header
from ..worker import WorkerManager
from ..plotstyle import LINE_WIDTH
from .common import PlotPanel, ValueEdit, build_panes, record_changes


REQUIRED = {  # state key: what the user is told when it is missing
    "config_setup": "a setup",
    "bead_pos": "the bead traces",
    "mag_pos": "the magnet positions",
    "fsample": "the sampling rate",
    "bead_radius": "the bead radius",
    "bead_radius_cv": "the radius CV",
    "temperature": "the temperature",
    "axis": "the magnetic field axis",
}


SURVEY_COLUMNS = [
    ("Bead", "Bead number"),
    ("Type", "Bead type and where it comes from: the data file, or inferred from the data "
             "(largest gap in the z range; reference beads only drift, tethered beads extend)"),
] + [(f"σ<sub>{a}</sub> (nm)", f"Robust SD of {a} (1.4826 · MAD) in 10 s windows with the magnet still: "
                               "5th-95th percentile") for a in "xyz"] + [
    ("z range (nm)", "95th minus 5th percentile of the z trace"),
] + [(f"ρ<sub>{a}</sub>", f"Spearman correlation of the rolling SD of {a} with the magnet position") for a in "xyz"] + [
    ("ρ<sub>z̃</sub>", "Spearman correlation of the rolling median z with the magnet position; "
                      "tethered beads: ρ ≤ -0.5 (z falls as the magnet moves away)"),
    ("Note", ""),
]


class DataPage(QWidget):
    edit_setups = Signal(object)  # setup to show in Settings ▸ Setups (None = current, "new" = add one)
    ready = Signal()  # data verified and bead table prepared

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self._survey_partial = None
        app = QApplication.instance()
        if app is not None:  # before the worker manager's wait on quit: stop the survey first
            app.aboutToQuit.connect(self._stop_survey)
        self.worker_manager = WorkerManager(self)
        self.setAcceptDrops(True)
        self._paths = {}  # role: path of the loaded file, reloaded when the setup (units) changes

        self.canvas, self.ui, self.inspector = build_panes(self, "data_canvas", "data_inspector")

        c, ui = self.canvas, self.ui
        form = ui.measurementForm
        form.setFieldGrowthPolicy(form.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for note in (ui.rateNote, ui.axisNote):
            note.hide()
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyText, ui.tracePath, ui.motorPath, ui.hdfPath, ui.rateNote, ui.axisNote, ui.statusLabel):
            secondary(label)
        for header in (c.magnetHeader, c.beadHeader):
            font = header.font()
            font.setBold(True)
            header.setFont(font)
        font = c.emptyTitle.font()
        font.setPointSizeF(font.pointSizeF() * 1.25)
        c.emptyTitle.setFont(font)
        c.emptyIcon.setPixmap(QIcon.fromTheme(QIcon.ThemeIcon.DocumentOpen).pixmap(QSize(48, 48)))
        panel = PlotPanel()
        self.magnet_plot = panel.plot
        self.magnet_plot.setLabel("left", "Magnet position", units="mm")
        self.magnet_plot.setLabel("bottom", "Time", units="s")
        self.magnet_plot.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        c.magnetPlotLayout.addWidget(panel)
        c.previewLayout.setStretchFactor(c.magnetPlotHolder, 2)
        c.previewLayout.setStretchFactor(c.beadTable, 3)
        table = c.beadTable
        table.setHorizontalHeader(RichHeaderView(table))
        table.setColumnCount(len(SURVEY_COLUMNS))
        table.setHorizontalHeaderLabels([h for h, _ in SURVEY_COLUMNS])
        for col, (_, tip) in enumerate(SURVEY_COLUMNS):
            table.horizontalHeaderItem(col).setToolTip(tip)
        for col in (0, 1, len(SURVEY_COLUMNS) - 1):
            table.horizontalHeaderItem(col).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        c.beadHeader.setText("Beads")
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)

        ui.setupCombo.setPlaceholderText("Choose a setup")
        self._fill_setups()
        QTimer.singleShot(0, ui.setupCombo.setFocus)  # first thing to do on this page
        ui.setupCombo.activated.connect(self._setup_activated)
        ui.txtRadio.toggled.connect(self._format_changed)
        ui.traceButton.clicked.connect(lambda: self._choose("trace"))
        ui.motorButton.clicked.connect(lambda: self._choose("motor"))
        ui.hdfButton.clicked.connect(lambda: self._choose("hdf"))
        for spin, key, scale in ((ui.radiusSpin, "bead_radius", 1), (ui.cvSpin, "bead_radius_cv", 0.01),
                                 (ui.temperatureSpin, "temperature", 1)):
            spin.valueChanged.connect(lambda v, k=key, f=scale: self._set_value(k, v * f))
            spin.installEventFilter(self)  # clear "Not set" on focus
        ui.axisCombo.setCurrentIndex(-1)
        ui.axisCombo.setPlaceholderText("Choose")
        ui.axisCombo.currentIndexChanged.connect(self._axis_changed)
        ui.pendulumCombo.currentIndexChanged.connect(self._axis_changed)
        ui.viscositySpin.valueChanged.connect(lambda v: self._set_value("viscosity", v * 1e-9))  # mPa s -> pN s/nm²
        ui.viscositySpin.installEventFilter(self)
        ui.continueButton.clicked.connect(self._continue)
        from ..settings import preference  # defaults of a new analysis (Settings ▸ New Analyses)
        ui.cvSpin.setValue((preference("radius_cv") or 0) * 100)
        ui.temperatureSpin.setValue(preference("temperature") or 0)
        self._set_value("bead_radius_cv", ui.cvSpin.value() * 0.01)
        self._set_value("temperature", ui.temperatureSpin.value())
        loc = QLocale()
        for spin, name in ((ui.radiusSpin, "Bead Radius"), (ui.cvSpin, "Radius CV"),
                           (ui.temperatureSpin, "Temperature")):
            record_changes(self.undo_stack, spin.valueChanged,
                           lambda v, n=name, s=spin: f"{n} {s.specialValueText() if v == s.minimum() else loc.toString(v)}",
                           spin.value, spin.setValue, merge=name)
        record_changes(self.undo_stack, ui.axisCombo.currentIndexChanged,
                       lambda i: f"Field Axis {ui.axisCombo.itemText(i)}", ui.axisCombo.currentIndex,
                       ui.axisCombo.setCurrentIndex)
        record_changes(self.undo_stack, ui.pendulumCombo.currentIndexChanged,
                       lambda i: f"{ui.pendulumCombo.itemText(i)} Pendulum", ui.pendulumCombo.currentIndex,
                       ui.pendulumCombo.setCurrentIndex)
        record_changes(self.undo_stack, ui.viscositySpin.valueChanged,
                       lambda v: f"Viscosity {ui.viscositySpin.specialValueText() if v == 0 else loc.toString(v)}",
                       ui.viscositySpin.value, ui.viscositySpin.setValue, merge="Viscosity")
        self._format_changed(True)
        state_manager.stateChanged.connect(self._state_changed)
        self._state_changed(state_manager._state)

    # files -------------------------------------------------------------------
    FILES = {  # role: (dialog title, filter, loader, path label attribute)
        "trace": ("Choose Bead Traces", "Text files (*.txt)", engine.load_bead_datafile, "tracePath"),
        "motor": ("Choose Magnet Positions", "Text files (*.txt)", engine.load_motor_datafile, "motorPath"),
        "hdf": ("Choose Data File", "HDF5 files (*.h5)", engine.load_hdf_datafile, "hdfPath"),
    }

    def _choose(self, role):
        title, file_filter, _, _ = self.FILES[role]
        path, _ = QFileDialog.getOpenFileName(self, title, "", file_filter)
        if path:
            self._load(role, Path(path))

    def _load(self, role, path):
        if self.state_manager.get_state("config_setup") is None:
            QMessageBox.information(self, "Choose a Setup First",
                                    "The setup defines the units of the data file. Choose it before loading data.")
            return
        self._paths[role] = path
        _, _, loader, label_name = self.FILES[role]
        label = getattr(self.ui, label_name)
        label.setText(path.name)
        label.setToolTip(str(path))
        label.setForegroundRole(QPalette.ColorRole.WindowText)
        self.ui.statusLabel.setText(f"Reading {path.name}…")
        self.worker_manager.run_async(loader, path, self.state_manager,
                                      on_result=lambda _: self._loaded(),
                                      on_error=lambda msg, _tb: self._load_failed(label, msg))

    def dragEnterEvent(self, event):
        if self.state_manager.get_state("config_setup") is not None and any(u.toLocalFile().endswith((".txt", ".h5")) for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix == ".h5":
                self.ui.hdfRadio.setChecked(True)
                self._load("hdf", path)
            elif path.suffix == ".txt":
                self.ui.txtRadio.setChecked(True)
                self._load("motor" if "motor" in path.stem.lower() else "trace", path)
        event.acceptProposedAction()

    def _format_changed(self, txt):
        ui = self.ui
        ui.traceRow.setVisible(txt)
        ui.motorRow.setVisible(txt)
        ui.hdfRow.setVisible(not txt)
        self._paths.clear()
        for key in ("bead_pos", "mag_pos", "time", "mag_time", "fsample"):
            self.state_manager.delete_state(key)
        for label in (ui.tracePath, ui.motorPath, ui.hdfPath):
            label.setText("No file chosen")
            label.setToolTip("")
            secondary(label)

    def _loaded(self):
        state = self.state_manager._state
        fs = state.get("computed_fsample")
        if fs is not None:
            self.state_manager.set_state("fsample", fs)
            self.ui.rateValue.setText(QLocale().toString(fs, 'f', 2))
            self.ui.rateNote.setText("From the timestamps in the data file")
            self.ui.rateNote.show()
            self.state_manager.delete_state("computed_fsample")
        self._update_preview(state)
        self._state_changed(state)

    def _load_failed(self, label, msg):
        label.setText("No file chosen")
        secondary(label)
        self._state_changed(self.state_manager._state)
        QMessageBox.warning(self, "Cannot Read File", msg)

    # parameters ----------------------------------------------------------------
    NEW_SETUP, EDIT_SETUPS = "New Setup…", "Edit Setups…"

    def _fill_setups(self, select=None):
        combo = self.ui.setupCombo
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(list(self.state_manager.get_state("config")))
        combo.insertSeparator(combo.count())
        combo.addItems([self.NEW_SETUP, self.EDIT_SETUPS])
        combo.setCurrentIndex(combo.findText(select) if select else -1)
        combo.blockSignals(False)

    def _setup_activated(self, index):
        text = self.ui.setupCombo.itemText(index)
        if text in (self.NEW_SETUP, self.EDIT_SETUPS):
            self._fill_setups(self.state_manager.get_state("config_setup"))  # the menu entry is not a setup
            self.edit_setups.emit("new" if text == self.NEW_SETUP else self.state_manager.get_state("config_setup"))
        else:
            before = (self.state_manager.get_state("config_setup"), self.ui.axisCombo.currentIndex())
            self._setup_changed(text)
            after = (text, self.ui.axisCombo.currentIndex())
            if after != before:
                self.undo_stack.push(ValueEdit(f"Setup {text}", self._apply_setup, before, after, done=True))

    def _apply_setup(self, value):
        """Undo/redo of a setup choice: the setup (files reread for its units) and the axis it set."""
        setup, axis = value
        self._fill_setups(setup)
        if setup:
            self._setup_changed(setup)
        else:
            self.state_manager.delete_state("config_setup")
        self.ui.axisCombo.setCurrentIndex(axis)

    def setups_changed(self, config, select=""):
        """Settings changed the setups (saved to config.yaml): offer them; keep the chosen setup if it exists,
        or choose `select` when it was just added there."""
        old = self.state_manager.get_state("config")
        self.state_manager.set_state("config", config)
        previous = self.state_manager.get_state("config_setup")
        if select and select not in old and previous is None:
            previous = select
        elif previous not in config:
            previous = None
        self._fill_setups(previous)
        if previous:
            # the setup in use was edited (e.g. its unit factors): the loaded files must be read again
            self._setup_changed(previous, reload=(old or {}).get(previous) != config.get(previous))
        else:
            self.state_manager.delete_state("config_setup")

    def _setup_changed(self, setup, reload=False):
        if not setup:
            return
        before, ValueEdit.applying = ValueEdit.applying, True  # its default axis belongs to the setup's step
        try:
            self._change_setup(setup, reload)
        finally:
            ValueEdit.applying = before

    def _change_setup(self, setup, reload=False):
        changed = reload or setup != self.state_manager.get_state("config_setup")
        self.state_manager.set_state("config_setup", setup)
        if changed:
            for role, path in list(self._paths.items()):  # unit factors changed: read the files again
                self._load(role, path)
        entry = self.state_manager.get_state("config")[setup]
        axis = entry.get("field_axis", entry.get("variance_axis"))  # older config files: variance_axis
        if axis in ("x", "y"):
            self.ui.axisCombo.setCurrentIndex("xy".index(axis))
            self.ui.axisNote.setText(f"Default of setup {setup}")
            self.ui.axisNote.show()

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and getattr(self, "_magnet_curve", None) is not None:
            self._magnet_curve.setPen(pg.mkPen(QPalette().color(QPalette.ColorRole.Accent), width=LINE_WIDTH))
        super().changeEvent(event)

    def eventFilter(self, obj, event):
        """A spin box still at 'Not set' clears when it gets focus, so typing starts empty."""
        if event.type() == QEvent.Type.FocusIn:
            spin = obj
            if spin.value() == spin.minimum() and spin.specialValueText():
                QTimer.singleShot(0, spin.lineEdit().clear)  # after Qt's own select-all on focus
        return False

    def _set_value(self, key, value):
        if value > 0:
            self.state_manager.set_state(key, value)
        else:
            self.state_manager.delete_state(key)
        self.state_manager.set_state("measurements_outdated", True)

    def _axis_changed(self, _index=None):
        """Field axis and calibration axis give the fitted camera axis: the field axis on the short
        pendulum, the other lateral axis on the long pendulum."""
        field, long = self.ui.axisCombo.currentIndex(), self.ui.pendulumCombo.currentIndex() == 1
        self.state_manager.set_state("pendulum", "long" if long else "short")
        if field >= 0:
            self.state_manager.set_state("field_axis", field)
            self.state_manager.set_state("axis", 1 - field if long else field)
        self.state_manager.set_state("measurements_outdated", True)

    # canvas ------------------------------------------------------------------
    def _update_preview(self, state):
        c = self.canvas
        mag, beads = state.get("mag_pos"), state.get("bead_pos")
        if mag is None and beads is None:
            c.canvasStack.setCurrentWidget(c.emptyPage)
            return
        c.canvasStack.setCurrentWidget(c.previewPage)
        self.magnet_plot.clear()
        if mag is not None:
            t = state.get("mag_time")
            t = np.arange(len(mag)) / state["fsample"] if t is None and state.get("fsample") else t
            curve = self._magnet_curve = self.magnet_plot.plot(
                t if t is not None else np.arange(len(mag)), mag,
                pen=pg.mkPen(QPalette().color(QPalette.ColorRole.Accent), width=LINE_WIDTH))
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        c.beadTable.setRowCount(0)
        self.state_manager.delete_state("bead_survey")
        self._survey_run = getattr(self, "_survey_run", 0) + 1  # results of older runs are dropped
        self._survey_error = None
        if getattr(self, "_survey_partial", None) is not None:
            self._survey_partial.cancelled = True  # stop the older run early
        ready = all(state.get(k) is not None for k in ("bead_pos", "time", "mag_pos", "mag_time", "fsample"))
        c.beadHeader.setText("Beads" if ready else "Beads: load the magnet positions to survey the beads")
        if beads is not None and ready:
            partial = self._survey_partial = BeadSurvey.empty(beads.shape[1])
            run = self._survey_run
            self._fill_survey(partial)
            self.worker_manager.run_async(
                survey, beads, state["time"], state["mag_time"], state["mag_pos"], state["fsample"],
                state.get("bead_type"), out=partial, use_progress=True,
                on_progress=lambda *_: run == self._survey_run and self._fill_survey(partial),
                on_result=lambda r: run == self._survey_run and self._survey_done(r),
                on_error=lambda msg, _tb: run == self._survey_run and self._survey_failed(msg))

    def _stop_survey(self):
        if self._survey_partial is not None:
            self._survey_partial.cancelled = True

    def _survey_done(self, result):
        if result.cancelled:
            return
        self.state_manager.set_state("bead_survey", result)
        self._fill_survey(result)

    def _survey_failed(self, msg):
        """The bead check could not run: say so and let the user continue; bead types are then set by hand."""
        self._survey_error = msg
        self.canvas.beadHeader.setText(f"Beads · bead check failed: {msg}. Set the bead types on the next pages.")
        self._state_changed(self.state_manager._state)

    def _fill_survey(self, result):
        """Show what is ready: numbers bead by bead, then types and notes; '…' for the rest."""
        table, loc, nb = self.canvas.beadTable, QLocale(), len(result.types)
        complete = result.type_source != ""
        if complete:
            self.canvas.beadHeader.setText(f"Beads · {result.windows} windows of {WINDOW_S:g} s with the magnet still")
            source = "from file" if result.type_source == "file" else "from data"
            table.horizontalHeaderItem(1).setText(f"Type ({source})")
        else:
            self.canvas.beadHeader.setText(f"Beads · surveyed {result.done} of {nb}…")
            table.horizontalHeaderItem(1).setText("Type")
        num = lambda v, d=None: loc.toString(float(v), "f", d if d is not None else (0 if abs(v) >= 100 else 1))
        table.setRowCount(nb)
        for k in range(nb):
            pending = "…"
            cells = [str(k + 1), str(result.types[k]) if complete else pending]
            if result.ready[k]:
                rho = (lambda v: num(v, 2)) if result.magnet_moves else (lambda v: "N/A")
                cells += [f"{num(result.sigma_p5[k, a])}-{num(result.sigma_p95[k, a])}" for a in range(3)]
                cells.append(num(result.z_range[k], 0))
                cells += [rho(result.rho_sigma[k, a]) for a in range(3)]
                cells.append(rho(result.rho_z[k]))
            else:
                cells += [pending] * 8
            note = result.notes[k] if complete else ""
            short = {NOTE_STUCK: "Possible stuck magnetic", NOTE_TRASH: "Excluded: z not following magnet"}.get(note, "")
            cells.append(short if complete else pending)
            for j, text in enumerate(cells):
                old = table.item(k, j)
                tip = note + ("" if result.include[k] else ". Excluded by default; include it in the bead table to use it.") if note else ""
                if text == "N/A":
                    tip = "The magnet does not move in this recording, so there is no correlation with it."
                if old is not None and old.text() == text and old.toolTip() == tip:
                    continue  # unchanged: every new item makes the header re-measure all columns
                item = QTableWidgetItem(text)
                left = j in (0, 1, len(cells) - 1)
                item.setTextAlignment((Qt.AlignmentFlag.AlignLeft if left else Qt.AlignmentFlag.AlignRight)
                                      | Qt.AlignmentFlag.AlignVCenter)
                if text == pending:
                    item.setForeground(self.palette().color(QPalette.ColorRole.PlaceholderText))
                if tip:
                    item.setToolTip(tip)
                table.setItem(k, j, item)

    def _state_changed(self, state):
        c, ui = self.canvas, self.ui
        # the setup holds the unit factors of the files: nothing else is possible before it is chosen
        has_setup = state.get("config_setup") is not None
        ui.filesGroup.setEnabled(has_setup)
        ui.measurementGroup.setEnabled(has_setup)
        c.emptyTitle.setText("Drop the bead traces and magnet positions here" if has_setup
                             else "Choose a setup first")
        c.emptyText.setText("Text files: the trace file and its _motors file. HDF5: one file.\n"
                            "Or choose them in the inspector on the right." if has_setup else
                            "The setup tells CALISTO the units of your files (time, position).\n"
                            "Choose it at the top of the inspector on the right, or add one with “New Setup…”.")
        c.emptyIcon.setPixmap(QIcon.fromTheme(QIcon.ThemeIcon.DocumentOpen if has_setup
                                              else QIcon.ThemeIcon.DocumentProperties).pixmap(QSize(48, 48)))
        parts = []
        if state.get("bead_pos") is not None:
            loc = QLocale()
            n, nbeads = state["bead_pos"].shape[:2]
            parts.append(f"{nbeads} beads · {loc.toString(n)} frames")
            if state.get("fsample"):
                parts.append(f"{loc.toString(n / state['fsample'] / 60, 'f', 1)} min")
        if state.get("mag_pos") is not None:
            mp = state["mag_pos"]
            loc = QLocale()
            parts.append(f"magnet {loc.toString(float(mp.min()), 'f', 2)}-{loc.toString(float(mp.max()), 'f', 2)} mm")
        c.subtitleLabel.setText(" · ".join(parts) if parts else "No data loaded")
        if state.get("mag_pos") is None and state.get("bead_pos") is None:
            c.canvasStack.setCurrentWidget(c.emptyPage)
        missing = [text for key, text in REQUIRED.items() if state.get(key) is None]
        if not missing and state.get("bead_survey") is None and not getattr(self, "_survey_error", None):
            missing.append("the bead check (running)")
        ui.continueButton.setEnabled(not missing)
        if missing:
            ui.statusLabel.setText("Still needed: " + ", ".join(missing) + ".")
        elif not ui.statusLabel.text().startswith("Checking"):
            ui.statusLabel.setText("Ready to continue.")

    # continue ------------------------------------------------------------------
    def _continue(self):
        self.ui.continueButton.setEnabled(False)
        self.ui.statusLabel.setText("Checking that traces and magnet positions match…")
        self.worker_manager.run_async(self._prepare, on_result=lambda _: self._prepared(),
                                      on_error=lambda msg, _tb: self._prepare_failed(msg))

    def _prepare(self):
        engine.verify_data_consistency(self.state_manager)
        engine.prepare_dataframe(self.state_manager)
        return True

    def _prepared(self):
        self.ui.statusLabel.setText("Ready to continue.")
        self.ui.continueButton.setEnabled(True)
        self.ready.emit()

    def _prepare_failed(self, msg):
        self._state_changed(self.state_manager._state)
        QMessageBox.warning(self, "Data Do Not Match", msg)

    def closeEvent(self, event):
        self._stop_survey()
        self.worker_manager.cleanup()
        event.accept()
