# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Reference beads step: each reference bead's drift relative to the others, and which beads to use."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoStack
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QHeaderView, QLabel, QTableWidgetItem, QToolButton,
                               QWidget)

from ...engines import reference_engine as ref
from ...engines.engine import BeadType, TestResult
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import Envelope, PlotPanel, ValueEdit, build_panes, click_clears_selection, record_changes
from .plateaus import blend, plateau_shading
from .traces import BeadEdit

COLUMNS = ["Bead", "Use", "Drift (nm)", "× median", "Noise x · y · z (nm)"]
BEAD, USE, SIGMA, RATIO, NOISE = range(len(COLUMNS))
AXES = "XYZ"
USER_RESULTS = (TestResult.INCLUDED_BY_USER_REFPLOTTER, TestResult.EXCLUDED_BY_USER_REFPLOTTER)


def tau_max(state):
    """Longest plateau, as reference drift at tau enters every plateau at least tau long; capped at T/10."""
    fs, pos, plateaus = state.get("fsample"), state.get("bead_pos"), state.get("plateaus")
    longest = max((len(np.arange(pos.shape[0])[p]) for p in plateaus), default=pos.shape[0]) if plateaus else pos.shape[0]
    return min(longest, pos.shape[0] / 10) / fs


def assess(state, beads, mask, masked=None):
    """Background job: drift of every reference bead against the median of all reference beads."""
    return ref.assess(state["bead_pos"], state["fsample"], beads, tau_max(state), mask, masked)


def trace_envelope(t, x, own, common):
    """Background job: one bead's position relative to its own median (and to the others), and its
    min/max pyramid for drawing."""
    y = x - own if common is None else x - own - common
    return y, Envelope(t, y)


def curves_for(clean, used, taus, fs, masks=None, plateaus=None):
    """Background job: drift against the median of the used beads (the plot follows the selection),
    the parts the trace plot needs, so the GUI thread does no reduction over millions of frames, and the
    tracking noise per frame of each used bead (axes x beads, nm; median over the plateaus; NaN if unused)."""
    parts = ref.relative_parts(clean, used)
    noise = np.full((clean.shape[2], clean.shape[1]), np.nan)
    if masks is not None and used.sum() >= 2:
        variances = ref.tracking_noise(clean[:, used], masks[:, used], plateaus or [slice(None)])
        with np.errstate(invalid="ignore"):
            noise[:, used] = np.sqrt(np.nanmedian(variances, axis=0))
    return ref.drift_curves(clean, used, np.round(taus * fs).astype(int), parts), parts, noise


class ReferencePage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.drift = None        # ReferenceDrift of the current reference beads
        self.sigma = None        # (axes, tau, beads) against the median of the used beads
        self.noise = None        # (axes, beads) tracking noise per frame of the used beads, nm
        self.parts = None        # own median per bead, median of the used beads per frame (see relative_parts)
        self.drift_curves, self.trace_curves, self.glitch_marks = {}, {}, {}
        self._trace_queue = []   # beads still to draw: one per event-loop turn keeps the inputs responsive
        self._draw_timer = QTimer(self, interval=0, singleShot=True)
        self._draw_timer.timeout.connect(self._draw_next_trace)
        self._building = False   # a bead's trace pyramid is being built in the background
        self._trace_run = 0      # results for an older axis, mode or selection are dropped
        self.axis = None
        self.selected = None
        self._applying = False
        self._generation = 0     # results of superseded curve jobs are dropped
        self._data_generation = 0  # same for the drift jobs
        self._drifts = {}        # mask glitches on/off -> ReferenceDrift; both are computed so the toggle is instant
        self._masked = {}        # (traces, beads, mask) -> masked positions, reused when only the plateaus change
        self._plateau_timer = QTimer(self, singleShot=True, interval=300)  # plateaus and tolerance come together
        self._plateau_timer.timeout.connect(self._plateaus_changed)
        self.canvas, self.ui, self.inspector = build_panes(self, "reference_canvas", "reference_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.centreNote, ui.reasonLabel, ui.averageLabel, ui.statusLabel):
            secondary(label)
        ui.inspectorLayout.setStretchFactor(ui.beadGroup, 1)

        self.drift_panel = PlotPanel(time_axis=False)
        self.drift_plot = self.drift_panel.plot
        self.drift_plot.setLogMode(x=True, y=True)
        self.drift_plot.setLabel("left", "Allan deviation (nm)")
        self.drift_plot.setLabel("bottom", "Averaging time τ (s)")
        c.driftLayout.addWidget(self.drift_panel)
        self.axis_group = QButtonGroup(self)
        self.drift_panel.bar.insertWidget(0, QLabel("Axis:"))
        for k, name in enumerate(AXES):
            button = QToolButton(text=name, checkable=True, autoRaise=False)
            button.setToolTip(f"Show drift and traces along {name}")
            button.setAccessibleName(f"Axis {name}")
            button.clicked.connect(lambda _=False, a=k: self.set_axis(a))
            self.axis_group.addButton(button, k)
            self.drift_panel.bar.insertWidget(k + 1, button)

        self.trace_panel = PlotPanel()
        self.trace_plot = self.trace_panel.plot
        self.trace_plot.setLabel("bottom", "Time (s)")
        for axis in ("left", "bottom"):
            self.trace_plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
        self.trace_plot.getViewBox().disableAutoRange()
        self.median_check = QCheckBox("Subtract median of references")
        self.median_check.setToolTip("Show each bead minus the median of the used reference beads: "
                                     "the bead's own drift. Off: each bead centred on its own median.")
        self.median_check.toggled.connect(lambda _: self._draw_traces())  # parts are precomputed: no reduction here
        self.trace_panel.bar.insertWidget(0, self.median_check)
        c.traceLayout.addWidget(self.trace_panel)

        table = ui.beadTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        for col in range(len(COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch if col == SIGMA
                                        else QHeaderView.ResizeMode.ResizeToContents)
        table.itemChanged.connect(self._item_changed)
        table.itemSelectionChanged.connect(self._row_selected)
        table.viewport().installEventFilter(self)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        toggle = QShortcut(QKeySequence(Qt.Key.Key_Space), table, self._toggle_selected)
        toggle.setContext(Qt.ShortcutContext.WidgetShortcut)
        ui.suggestButton.clicked.connect(self.use_suggested)
        from ..settings import preference  # default of a new analysis: Settings ▸ New Analyses
        mask = state_manager.get_state("mask_reference_glitches")
        ui.maskCheck.setChecked(bool(preference("mask_reference_glitches") if mask is None else mask))
        ui.maskCheck.toggled.connect(self._mask_toggled)
        record_changes(self.undo_stack, ui.maskCheck.toggled,
                       lambda on: f"{'Mask' if on else 'Keep'} Reference Glitches", ui.maskCheck.isChecked,
                       ui.maskCheck.setChecked)
        ui.continueButton.clicked.connect(self.finished)
        state_manager.stateChanged.connect(self._state_changed)
        # start measuring as soon as the data are there, not when the page is first opened
        QTimer.singleShot(0, self.refresh)

    def closeEvent(self, event):
        self.worker_manager.cleanup()
        event.accept()

    # data ------------------------------------------------------------------
    def _specs(self):
        return self.state_manager.get_state("bead_specs")

    def _references(self):
        specs = self._specs()
        return np.flatnonzero((specs["Type"] == BeadType.REFERENCE).to_numpy())

    def _used(self):
        """Used flag per reference bead (the bead table's Include)."""
        return self._specs()["Include"].to_numpy(dtype=bool)[self.drift.beads]

    def refresh(self):
        """Measure every reference bead's drift in the background."""
        sm = self.state_manager
        if sm.get_state("bead_pos") is None or self._specs() is None:
            return
        beads = self._references()
        self._data_generation += 1
        self._generation += 1  # pending updates and traces of the old drift must not land on the new one
        self._trace_run += 1
        self._trace_queue, self._building = [], False
        self._drifts = {}
        self.drift, self.sigma = None, None
        self._fill_table(beads)
        self.drift_plot.clear()
        self.trace_plot.clear()
        self.ui.suggestButton.setEnabled(False)
        if len(beads) == 0:
            self.ui.statusLabel.setText("No reference beads. Set bead types on the Traces page; "
                                        "without a reference bead, drift cannot be subtracted.")
            return
        self.ui.statusLabel.setText(f"Measuring the drift of {len(beads)} reference beads…")
        self._measure(beads, self.ui.maskCheck.isChecked())

    def _measure(self, beads, mask):
        generation = self._data_generation
        state = {k: self.state_manager.get_state(k) for k in ("bead_pos", "fsample", "plateaus")}
        # glitch masking depends on the traces only: new plateaus reuse it (it is the slow part)
        masked = self._masked.get((id(state["bead_pos"]), tuple(int(b) for b in beads), mask))
        self._tau_max = tau_max(state)
        self.worker_manager.run_async(
            assess, state, beads, mask, masked,
            on_result=lambda drift: self._assessed(drift, mask, generation),
            on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"Drift could not be measured: {msg}"))

    def _assessed(self, drift, mask, generation):
        if generation != self._data_generation:
            return
        self._drifts[mask] = drift
        self._masked = {k: v for k, v in self._masked.items() if k[0] == id(self.state_manager.get_state("bead_pos"))}
        self._masked[(id(self.state_manager.get_state("bead_pos")), tuple(int(b) for b in drift.beads), mask)] = \
            (drift.clean, drift.masks)
        if (not mask) not in self._drifts:
            self._measure(drift.beads, not mask)  # the other setting, so the toggle switches without waiting
        if mask == self.ui.maskCheck.isChecked():
            self._show_drift(drift)

    def _show_drift(self, drift):
        self.drift = drift
        self.state_manager.set_state("reference_clean",
                                     (drift.beads, drift.clean) if self.ui.maskCheck.isChecked() else None)
        if self.axis is None:  # open on the axis that flags the most beads
            self.axis = int(np.argmax(self._flags_per_axis())) if len(drift.beads) >= 3 else 2
            self.axis_group.button(self.axis).setChecked(True)
        if self._user_chose():
            self._recompute()
        else:  # recomputes through apply
            self.use_suggested(text="Use Suggested Reference Beads")
        self.ui.suggestButton.setEnabled(bool(len(drift.beads) >= 3))

    def _flags_per_axis(self):
        d = self.drift
        if d.sigma.shape[2] < 3:
            return np.zeros(3)
        if np.isnan(d.limit).all():  # three beads: factor-3 rule
            return np.array([(d.sigma[a] > ref.THREE_BEAD_FACTOR *
                              np.sort(d.sigma[a], axis=1)[:, -2:-1]).any(axis=0).sum() for a in range(3)])
        return (d.sigma > d.limit[..., None]).any(axis=1).sum(axis=1)

    def _user_chose(self):
        results = self._specs()["Test Result"].to_numpy()[self.drift.beads]
        return any(r in USER_RESULTS for r in results)

    def _recompute(self):
        """Curves against the median of the used beads, in the background."""
        d = self.drift
        used = self._used()
        self._generation += 1
        generation = self._generation
        if not used.any():
            used = np.ones(len(d.beads), dtype=bool)
        self.ui.statusLabel.setText("Updating the drift of each bead for this selection…")
        self.worker_manager.run_async(
            curves_for, d.clean, used, d.taus, self.state_manager.get_state("fsample"), d.masks,
            self.state_manager.get_state("plateaus"),
            on_result=lambda result: self._recomputed(result, generation))

    def _recomputed(self, result, generation):
        if generation == self._generation:
            sigma, self.parts, self.noise = result
            self.sigma = sigma if len(self.drift.beads) >= 2 else self.drift.sigma
            self._show_results()

    # selection -------------------------------------------------------------
    def use_suggested(self, _=False, text="Use Suggested"):
        d = self.drift
        if d is None:
            return
        after = self._specs().copy()
        for bead, flagged in zip(d.beads, d.flagged):
            after.loc[after.index[bead], "Include"] = not flagged
            after.loc[after.index[bead], "Test Result"] = (TestResult.EXCLUDED_BY_ALGO_REFPLOTTER if flagged
                                                           else TestResult.INCLUDED_BY_ALGO_REFPLOTTER)
        if ValueEdit.applying:  # undo/redo of the mask choice: the suggestion follows it, no step of its own
            self.apply(after)    # (a push inside an undo would delete the command being undone)
            return
        self.undo_stack.push(BeadEdit(self, text, self._specs().copy(), after))

    def _item_changed(self, item):
        if item.column() != USE or self.drift is None:
            return
        bead = int(self.drift.beads[item.row()])
        use = item.checkState() == Qt.CheckState.Checked
        after = self._specs().copy()
        after.loc[after.index[bead], "Include"] = use
        after.loc[after.index[bead], "Test Result"] = USER_RESULTS[0 if use else 1]
        self.undo_stack.push(BeadEdit(self, f"{'Use' if use else 'Exclude'} Reference Bead {bead + 1}",
                                      self._specs().copy(), after))

    def _toggle_selected(self):
        item = self.ui.beadTable.item(self.selected, USE) if self.selected is not None else None
        if item is not None and item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked
                               else Qt.CheckState.Checked)

    def apply(self, specs):
        """Make `specs` the bead table (undo and redo come through here)."""
        self._applying = True
        try:
            self.state_manager.set_state("bead_specs", specs.copy())
        finally:
            self._applying = False
        if self.drift is not None and np.array_equal(self._references(), self.drift.beads):
            self._recompute()
        else:
            self.refresh()

    def _mask_toggled(self, on):
        self.state_manager.set_state("mask_reference_glitches", bool(on))
        if on in self._drifts:
            self._show_drift(self._drifts[on])
        elif self._drifts or self.drift is None:  # still being measured: shown when it arrives
            self.ui.statusLabel.setText("Measuring the drift" + (" with glitches masked…" if on else " of the raw traces…"))
        else:
            self.refresh()

    def _state_changed(self, state):
        changed = state.get("last_modified")
        if self._applying:
            return
        if changed == "bead_specs":  # types or inclusion changed on another page
            if self.drift is None or not np.array_equal(self._references(), self.drift.beads):
                self.refresh()
            else:
                self._recompute()
        elif changed == "bead_pos":
            self.refresh()
        elif changed in ("plateaus", "tolerance"):
            self._plateau_timer.start()

    def _plateaus_changed(self):
        """New plateaus change only the longest averaging time; nothing to redo when that stays."""
        state = {k: self.state_manager.get_state(k) for k in ("bead_pos", "fsample", "plateaus")}
        if self.drift is not None and state["bead_pos"] is not None and np.isclose(
                tau_max(state), getattr(self, "_tau_max", np.nan)):
            return
        self.refresh()

    # table -----------------------------------------------------------------
    def _swatch(self, bead):
        pixmap = QPixmap(12, 12)
        pixmap.fill(bead_colour(bead, QPalette()))
        return QIcon(pixmap)

    def _fill_table(self, beads):
        table = self.ui.beadTable
        table.blockSignals(True)
        table.setRowCount(len(beads))
        include = self._specs()["Include"].to_numpy(dtype=bool)
        for row, bead in enumerate(beads):
            name = QTableWidgetItem(self._swatch(bead), f"{bead + 1}")
            name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, BEAD, name)
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            use.setCheckState(Qt.CheckState.Checked if include[bead] else Qt.CheckState.Unchecked)
            use.setToolTip("Use this bead in the averaged reference")
            table.setItem(row, USE, use)
            for col in (SIGMA, RATIO, NOISE):
                cell = QTableWidgetItem("…")
                cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row, col, cell)
        table.blockSignals(False)

    def _show_results(self):
        d, sigma = self.drift, self.sigma
        table = self.ui.beadTable
        used = self._used()
        locale = QLocale()
        table.blockSignals(True)
        for row, bead in enumerate(d.beads):
            table.item(row, USE).setCheckState(Qt.CheckState.Checked if used[row] else Qt.CheckState.Unchecked)
            name = table.item(row, BEAD)
            name.setText(f"{bead + 1}" + ("  ⚠" if d.flagged[row] else ""))
            name.setToolTip(d.reasons[row] or f"Bead {bead + 1}: no drift beyond the other reference beads")
            if sigma.shape[2] >= 2 and np.isfinite(sigma[:, -1, row]).any():
                # worst axis at the longest averaging time
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = sigma[:, -1, row] / np.median(sigma[:, -1, :], axis=1)
                ratio = np.where(sigma[:, -1, row] == 0, 0.0, ratio)  # still bead: no drift
                a = int(np.nanargmax(np.nan_to_num(ratio, nan=-1.0)))
                table.item(row, SIGMA).setText(locale.toString(float(sigma[a, -1, row]), "f", 2))
                table.item(row, SIGMA).setToolTip(f"Allan deviation along {AXES[a]} at τ = {ref._tau(d.taus[-1])}")
                table.item(row, RATIO).setText(locale.toString(float(ratio[a]), "f", 1))
            else:
                table.item(row, SIGMA).setText("–")
                table.item(row, RATIO).setText("–")
            noise = self.noise[:, row]
            if np.isfinite(noise).all():
                table.item(row, NOISE).setText(" · ".join(locale.toString(float(v), "f", 1) for v in noise))
                table.item(row, NOISE).setToolTip(
                    f"Bead {bead + 1}: white tracking noise per frame along x, y and z (nm), from its deviation "
                    "from the mean of the used reference beads; median over the plateaus. The force fits use it "
                    "as the expected noise of the magnetic beads.")
            else:
                table.item(row, NOISE).setText("–")
                table.item(row, NOISE).setToolTip("Measured for used beads only, and needs at least two of them")
        table.blockSignals(False)
        self._update_summary()
        self._draw_drift()
        self._draw_traces()
        self._row_selected()

    def _update_summary(self):
        d, used = self.drift, self._used()
        n, flagged = len(d.beads), int(d.flagged.sum())
        if n >= 2:
            every = np.ones(n, dtype=bool)
            mine = ref.averaged_reference(self.sigma, used)[:, -1]
            all_ = ref.averaged_reference(d.sigma, every)[:, -1]
            locale = QLocale()
            fmt = lambda v: " · ".join(f"{AXES[a]} {locale.toString(float(v[a]), 'f', 2)}" for a in range(3))
            noise = np.nanmedian(self.noise[:, used], axis=1) if np.isfinite(self.noise[:, used]).any() else None
            self.ui.averageLabel.setText(
                f"Allan deviation (nm) at τ = {ref._tau(d.taus[-1])}\n"
                f"{int(used.sum())} used beads: {fmt(mine)}\nAll {n} beads: {fmt(all_)}"
                + (f"\nTracking noise per frame (nm), median of the used beads: {fmt(noise)}"
                   if noise is not None else ""))
        else:
            self.ui.averageLabel.setText("")
        glitches = int(d.glitches.sum())
        parts = [d.note] if d.note else []
        if n >= 3:
            parts.append(f"{flagged} of {n} reference beads suggested for exclusion." if flagged
                         else f"None of the {n} reference beads drifts beyond the others.")
        if self.ui.maskCheck.isChecked():
            parts.append(f"{glitches} glitch frames masked." if glitches else "No glitches found.")
        self.ui.statusLabel.setText(" ".join(parts))
        self.canvas.subtitleLabel.setText(f"{n} reference beads, {int(used.sum())} used")

    # plots -----------------------------------------------------------------
    def set_axis(self, axis):
        self.axis = axis
        self.axis_group.button(axis).setChecked(True)
        if self.sigma is not None:
            self._draw_drift()
            self._draw_traces()

    def _pen(self, bead, used, width=LINE_WIDTH):
        pal = QPalette()
        colour = bead_colour(bead, pal)
        faded = not used or (self.selected is not None and bead != self.drift.beads[self.selected])
        if faded:  # opaque mix: translucent pens on long traces paint slowly
            colour = blend(colour, pal.color(QPalette.ColorRole.Base), 0.75)
        return pg.mkPen(colour, width=width)

    def _draw_drift(self):
        d, sigma, a = self.drift, self.sigma, self.axis
        plot = self.drift_plot
        plot.clear()
        self.drift_curves = {}
        if sigma.shape[2] == 0 or not np.isfinite(sigma[a]).any():
            return
        pal = QPalette()
        taus = d.taus
        positive = lambda y: np.where(y > 0, y, np.nan)  # log axes: Allan deviations of 0 are not drawn
        used = self._used()
        for row, bead in enumerate(d.beads):
            curve = plot.plot(taus, positive(sigma[a, :, row]), pen=self._pen(bead, used[row]), connect="finite")
            curve.setZValue(self._z(row, used))
            self.drift_curves[row] = curve
            curve.setCurveClickable(True, width=8)
            curve.sigClicked.connect(lambda *_, r=row: self.ui.beadTable.selectRow(r))
        text = pal.color(QPalette.ColorRole.Text)
        if used.sum() >= 4:
            limit = ref.threshold(sigma[:, :, used])[a]
            plot.plot(taus, limit, pen=pg.mkPen(text, width=EMPHASIS_WIDTH, style=Qt.PenStyle.DashLine))
        mean = ref.averaged_reference(sigma, used)[a]
        plot.plot(taus, positive(mean), pen=pg.mkPen(text, width=2 * EMPHASIS_WIDTH), connect="finite").setZValue(20)
        plot.getViewBox().autoRange()

    def _z(self, row, used):
        return 10 if row == self.selected else (1 if used[row] else 0)

    def _draw_traces(self):
        """Start drawing the position traces, one bead per event-loop turn."""
        d, a = self.drift, self.axis
        plot = self.trace_plot
        plot.clear()
        self.trace_curves, self.glitch_marks = {}, {}
        self._draw_timer.stop()
        if d is None or len(d.beads) == 0 or a is None or self.parts is None:
            return
        sm = self.state_manager
        mag, plateaus = sm.get_state("mag_pos"), sm.get_state("plateaus")
        if mag is not None and plateaus is not None:
            for item in plateau_shading(sm.get_state("time"), mag, plateaus, sm.get_state("tolerance"),
                                        QPalette(), -1e9, 1e9):
                plot.addItem(item, ignoreBounds=True)
        # masked traces have no glitches to leave out; raw ones would otherwise flatten the plot
        plot.clip_fraction = 0.0 if self.ui.maskCheck.isChecked() else 0.001
        plot.setLabel("left", f"{AXES[a]}" + (" − median (nm)" if self.median_check.isChecked() else " (nm)"))
        self._trace_queue = list(range(len(d.beads)))
        self._trace_run += 1
        self._building = False
        self._draw_timer.start()

    def _draw_next_trace(self):
        if self._building or not self._trace_queue or self.drift is None:
            return
        row = self._trace_queue.pop(0)
        d, a, run = self.drift, self.axis, self._trace_run
        own, common = self.parts
        self._building = True
        self.worker_manager.run_async(
            trace_envelope, self.state_manager.get_state("time"), d.clean[:, row, a], own[row, a],
            common[:, a] if self.median_check.isChecked() else None,
            on_result=lambda built: run == self._trace_run and self._trace_built(row, *built),
            on_error=lambda *_: setattr(self, "_building", False))

    def _trace_built(self, row, y, envelope):
        self._building = False
        d, a = self.drift, self.axis
        t = self.state_manager.get_state("time")
        used = self._used()
        bead = d.beads[row]
        curve = self.trace_plot.add_long_curve(t, y, envelope)
        curve.setPen(self._pen(bead, used[row]))
        curve.setZValue(self._z(row, used))
        self.trace_curves[row] = curve
        frames = np.flatnonzero(d.masks[:, row, a])
        if frames.size:  # glitch marks: always shown, they explain the masked count
            marks = pg.ScatterPlotItem(t[frames], y[frames], size=6, symbol="x",
                                       pen=pg.mkPen(bead_colour(bead, QPalette()), width=1.5), brush=None)
            marks.setZValue(30)
            self.trace_plot.addItem(marks)
            self.glitch_marks[row] = marks
        if self._trace_queue:
            self._draw_timer.start()
        else:
            self.trace_plot.fit_all()

    def _restyle(self):
        """Selection or use changed: new pens and stacking on the existing curves, nothing rebuilt."""
        if self.drift is None:
            return
        used = self._used()
        for curves in (self.drift_curves, self.trace_curves):
            for row, curve in curves.items():
                curve.setPen(self._pen(self.drift.beads[row], used[row]))
                curve.setZValue(self._z(row, used))

    def _row_selected(self):
        rows = self.ui.beadTable.selectionModel().selectedRows()
        self.selected = rows[0].row() if rows else None
        if self.drift is None:
            return
        if self.selected is not None:
            reason = self.drift.reasons[self.selected]
            glitches = int(self.drift.glitches[self.selected])
            bead = self.drift.beads[self.selected] + 1
            self.ui.reasonLabel.setText(
                f"Bead {bead}: " + (reason or "no drift beyond the other reference beads")
                + (f"; {glitches} glitch frames masked." if glitches else "."))
        else:
            self.ui.reasonLabel.setText("")
        self._restyle()

    def eventFilter(self, obj, event):
        table = self.ui.beadTable
        if obj is table.viewport() and click_clears_selection(table, event):
            return True
        return super().eventFilter(obj, event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and self.sigma is not None:
            self._show_results()
        super().changeEvent(event)
