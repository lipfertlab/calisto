# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Noise test step: which plateaus of each magnetic bead enter the force fits.

The noise test (noisestability_engine, harmonic-trap test) suggests; the user's ticks decide. Computed in
the background when the inputs change. The selected plateau is shown in full: x and z trace (z with its
histogram and fitted skew-normal), Allan and Hadamard variance, PSD with their force fits, the noise
exponent per averaging time, and the fit results. The test's verdict sets the
ticks only the first time; later the ticks are kept until the user asks for the test's result again.
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QGuiApplication, QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand,
                           QUndoStack)
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QHeaderView, QLabel, QTableWidgetItem, QVBoxLayout, QWidget

from ...engines import calibration_engine as ce
from ...engines import noisestability_engine as ne
from ...engines.engine import BeadType
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from ..plotitems import LogErrorBarItem
from .common import Envelope, PalettePlot, PlotPanel, build_panes, fit_table_height, measurements_or_build

FIT_METHODS = ("PSD", "AV", "HV")
INPUT_KEYS = ("bead_pos", "plateaus", "axis", "bead_specs", "inclusion", "reference_clean", "fsample", "time",
              "pendulum", "viscosity", "bead_radius", "bead_radius_cv", "temperature")
# what the fits of the selected plateau depend on (besides its bead's ticks)
FIT_KEYS = ("bead_pos", "plateaus", "mag_pos", "bead_specs", "fsample", "axis", "bead_radius", "temperature",
            "bead_radius_cv", "offsets", "reference_clean", "stability")
# (row label, record key, factor to the shown unit): units chosen so the values read without exponents
ROWS = (("κ (pN/µm)", "k", 1e3), ("  ± SE", "k_error", 1e3), ("γ (nN·s/m)", "g", 1e6), ("  ± SE", "g_error", 1e6),
        ("F (pN)", "force", 1.0), ("  ± SE", "force_error", 1.0), ("χ²/(N−1)", "redchi2", 1.0),
        ("p-value", "p-value", 1.0), ("Points fitted", "n_points", 1.0),
        ("Tracking noise (nm)", "e", 1.0), ("  ± SE", "e_error", 1.0), ("Noise pull", "noise_pull", 1.0))


def cell_data(bead_pos, axis, plateau, pid, types, use, inclusion, reference_clean, bead, fs):
    """Traces and noise diagnostics of one plateau of one bead (runs in a worker): the tested axis and z,
    both minus the reference as in the fits, the AV/HV/exponent detail and the z histogram with its fit."""
    traces, referenced = ne.plateau_traces(bead_pos, axis, plateau, pid, types, use, inclusion, reference_clean)
    z, _ = ne.plateau_traces(bead_pos, 2, plateau, pid, types, use, inclusion, reference_clean)
    trace, z = traces[:, bead], z[:, bead]
    return trace, z, referenced, ne.scale_detail(trace, fs), ne.z_distribution(z)


def minus(value):
    """Integer exponent with a real minus sign."""
    return str(int(value)).replace("-", "−")


class InclusionEdit(QUndoCommand):
    """Undoable change of the plateau inclusion matrix."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after = page, before, after

    def redo(self):
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class NoisePage(QWidget):
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.result = None      # noise-test result for the current inputs
        self.records = None     # fits of the selected plateau per method (calibration_engine.plateau_inspection)
        self._cell_out = None   # cell_data of the selected plateau
        self._cell_key = self._fits_key = None
        self._fit_run = 0
        self.selected = None    # (row of magnetic bead, plateau)
        self._inputs = None     # what the results were computed from
        self._run = 0
        self._cell_run = 0
        self._applying = False

        self.canvas, self.ui, self.inspector = build_panes(self, "noise_canvas", "noise_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyLabel, ui.methodNote, ui.cellLabel, ui.statusLabel):
            secondary(label)

        # left: x and z of the selected plateau, z with its histogram (shares z's axis);
        # right: Allan and Hadamard variance, PSD (each with fit residuals) and the noise exponent
        self.trace_panel = PlotPanel(count=2)
        self.x_plot, self.z_plot = self.trace_panel.plots
        self.cell_title = QLabel()
        secondary(self.cell_title)
        self.trace_panel.bar.insertWidget(0, self.cell_title)
        self.hist_plot = PalettePlot(False)
        self.hist_plot.setYLink(self.z_plot.getViewBox())
        self.hist_plot.getPlotItem().getAxis("left").setStyle(showValues=False)
        self.hist_plot.setLabel("bottom", "Density (1/nm)")
        self.hist_plot.setToolTip("Histogram of z on this plateau with the fitted skew-normal (the extension's fit)")
        layout = self.trace_panel.layout()
        grid = QGridLayout()
        for i, plot in enumerate((self.x_plot, self.z_plot)):
            layout.removeWidget(plot)
            grid.addWidget(plot, i, 0)
        grid.addWidget(self.hist_plot, 1, 1)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid, 1)
        self.z_plot.setLabel("bottom", "Time (s)")
        self.trace_panel.export_grid = [[self.x_plot, None], [self.z_plot, self.hist_plot]]
        self.trace_panel.export_widths = [5, 1]
        self.hist_plot.getPlotItem().setMenuEnabled(False)

        self.var_panel = PlotPanel(time_axis=False, count=2, stretch=[3, 1])
        self.var_plot, self.var_resid = self.var_panel.plots
        self.psd_panel = PlotPanel(time_axis=False, count=2, stretch=[3, 1])
        self.psd_plot, self.psd_resid = self.psd_panel.plots
        self.alpha_panel = PlotPanel(time_axis=False)
        self.alpha_plot = self.alpha_panel.plot
        for plot in (self.var_plot, self.psd_plot):
            plot.setLogMode(x=True, y=True)
        for plot in (self.var_resid, self.psd_resid, self.alpha_plot):
            plot.setLogMode(x=True, y=False)
        self.var_plot.setLabel("left", "Variance (nm²)")
        self.var_resid.setLabel("left", "(data − fit)/σ")
        self.var_resid.setLabel("bottom", "τ (s)")
        self.psd_plot.setLabel("left", "PSD (nm²/Hz)")
        self.psd_resid.setLabel("left", "(data − fit)/σ")
        self.psd_resid.setLabel("bottom", "Frequency (Hz)")
        self.alpha_plot.setLabel("left", "Noise exponent α")
        self.alpha_plot.setXLink(self.var_plot.getViewBox())  # same averaging times as the variances
        self.alpha_plot.setLabel("bottom", "τ (s)")
        self.var_legend = self.var_plot.addLegend(offset=(-10, 5))
        tip = (f"Error bars: 1σ (as in the force fits). Lines: the force fits. Faded points: "
               f"{ne.MIN_AVERAGED_VALUES} or fewer averaged values, not used by the noise test.")
        self.var_panel.setToolTip(tip)
        self.alpha_panel.setToolTip(
            "A trapped bead gives α from −2 (above the corner frequency) to 0 (below it): dark band. "
            "+1 is accepted too (light band): the estimate reaches it by chance at long τ. "
            "✕: the averaging time that failed the test.")
        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        for panel, factor in ((self.var_panel, 4), (self.psd_panel, 4), (self.alpha_panel, 2)):
            column.addWidget(panel, factor)
        row = QWidget()
        top = QHBoxLayout(row)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.trace_panel, 3)
        top.addWidget(right, 2)
        c.traceLayout.addWidget(row)
        c.layout().setStretchFactor(c.traceHolder, 4)
        c.layout().setStretchFactor(c.beadTable, 1)

        results = ui.resultTable  # parameters down, methods across
        results.setColumnCount(len(FIT_METHODS))
        results.setRowCount(len(ROWS))
        results.setHorizontalHeaderLabels(list(FIT_METHODS))
        results.setVerticalHeaderLabels([r[0] for r in ROWS])
        results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        results.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        fit_table_height(results)
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), results, self._copy_results)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._fits_timer = QTimer(self, singleShot=True, interval=400)  # ticks come in bursts
        self._fits_timer.timeout.connect(self._start_fits)

        table = c.beadTable
        table.itemChanged.connect(self._item_changed)
        table.currentCellChanged.connect(lambda r, col, *_: self._cell_selected(r, col))
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        table.itemSelectionChanged.connect(lambda: table.selectedItems() or self._cell_selected(-1, -1))

        ui.includeCheck.toggled.connect(self._include_toggled)
        ui.useTestButton.clicked.connect(self.use_test_result)
        ui.includeAllButton.clicked.connect(self.include_all)
        ui.continueButton.clicked.connect(self.finished)

        self._refresh_timer = QTimer(self, singleShot=True, interval=300)
        self._refresh_timer.timeout.connect(self.refresh)
        state_manager.stateChanged.connect(self._state_changed)
        QTimer.singleShot(0, self.refresh)

    def closeEvent(self, event):
        self._fit_run += 1  # running fits stop early
        self.worker_manager.cleanup()
        event.accept()

    # state -------------------------------------------------------------------
    def _magnetic(self):
        specs = self.state_manager.get_state("bead_specs")
        if specs is None:
            return np.array([], dtype=int)
        return np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())

    def _used(self):
        """Per magnetic bead: in use (not excluded on an earlier page)."""
        specs = self.state_manager.get_state("bead_specs")
        return specs["Include"].to_numpy(bool)[self._magnetic()]

    def _fs(self):
        return self.state_manager.get_state("fsample") or self.state_manager.get_state("computed_fsample")

    def _arguments(self):
        """Inputs of the noise test, or None when they are not there yet."""
        sm = self.state_manager
        specs, pos, plateaus, inclusion = (sm.get_state(k) for k in ("bead_specs", "bead_pos", "plateaus", "inclusion"))
        if specs is None or pos is None or not plateaus or inclusion is None or not len(self._magnetic()):
            return None
        if inclusion.shape != (pos.shape[1], len(plateaus)):
            return None
        return dict(bead_pos=pos, axis=sm.get_state("axis") or 0, plateaus=plateaus,
                    types=specs["Type"].to_numpy(), use=specs["Include"].to_numpy(bool),
                    inclusion=inclusion.copy(), reference_clean=sm.get_state("reference_clean"), fs=self._fs())

    @staticmethod
    def _key(args):
        """What the test depends on: data identity, reference beads in use and their plateaus."""
        refs = args["types"] == BeadType.REFERENCE
        return (id(args["bead_pos"]), id(args["plateaus"]), len(args["plateaus"]), args["axis"],
                tuple(args["types"]), tuple(args["use"] & refs), args["inclusion"][refs].tobytes(),
                id(args["reference_clean"]), args["fs"])

    def stability(self):
        """Noise-test result shown: the one for the current inputs, else the stored one if it fits."""
        return self.result if self.result is not None else ne.current_stability(self.state_manager)

    # computing ---------------------------------------------------------------
    def refresh(self):
        args = self._arguments()
        key = None if args is None else self._key(args)
        if key is not None and key != self._inputs:
            self._inputs, self.result = key, None
            self._run += 1
            run = self._run
            self.worker_manager.run_async(
                ne.run_noise_test, args["bead_pos"], args["axis"], args["plateaus"], args["types"],
                args["use"], args["inclusion"], args["reference_clean"], args["fs"],
                on_result=lambda out, run=run: self._tested(run, out),
                on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"The noise test failed: {msg}"))
        elif key is None:
            self._inputs, self.result = None, None
        self._show()

    def _tested(self, run, out):
        if run != self._run:
            return
        self.result = out
        self._use_result()

    def _use_result(self):
        """Store the result; on the first result for these plateaus, apply its verdicts."""
        s = self.result
        first = ne.current_stability(self.state_manager) is None  # none yet, or of other plateaus
        self._applying = True
        try:
            self.state_manager.set_state("stability", s)
            if first:
                inclusion = self.state_manager.get_state("inclusion").copy()
                inclusion[self._magnetic()] = s["stable"]
                self.state_manager.set_state("inclusion", inclusion)
        finally:
            self._applying = False
        self._show()

    def _state_changed(self, state):
        if not self._applying and state.get("last_modified") in INPUT_KEYS:
            self._refresh_timer.start()

    # editing -----------------------------------------------------------------
    def apply(self, inclusion):
        self._applying = True
        try:
            self.state_manager.set_state("inclusion", inclusion.copy())
        finally:
            self._applying = False
        self._show()

    def _edit(self, text, change):
        before = self.state_manager.get_state("inclusion")
        if before is None:
            return
        after = before.copy()
        change(after)
        if not np.array_equal(before, after):
            self.undo_stack.push(InclusionEdit(self, text, before.copy(), after))

    def set_include(self, row, pid, include):
        bead = int(self._magnetic()[row])
        self._edit(f"{'Include' if include else 'Exclude'} Bead {bead + 1}, Plateau {pid + 1}",
                   lambda inc: inc.__setitem__((bead, pid), include))

    def use_test_result(self):
        s = self.stability()
        if s is not None:
            self._edit("Use Noise-Test Result", lambda inc: inc.__setitem__(self._magnetic(), s["stable"]))

    def include_all(self):
        self._edit("Include All Plateaus", lambda inc: inc.__setitem__(self._magnetic(), True))

    def show_plateau(self, bead, pid):
        """Select bead `bead` (index of all beads) at plateau `pid`, e.g. from a point on Forces per bead."""
        magnetic = list(self._magnetic())
        if bead in magnetic and 0 <= pid < self._n_plateaus():
            table = self.canvas.beadTable
            table.setCurrentCell(magnetic.index(bead), pid)
            table.scrollToItem(table.currentItem())

    def _item_changed(self, item):
        if self._applying or item.column() >= self._n_plateaus():
            return
        self.set_include(item.row(), item.column(), item.checkState() == Qt.CheckState.Checked)

    def _include_toggled(self, on):
        if not self._applying and self.selected is not None:
            self.set_include(*self.selected, on)

    # display -----------------------------------------------------------------
    def _n_plateaus(self):
        return len(self.state_manager.get_state("plateaus") or [])

    def _plateau_positions(self):
        """Mean magnet position of every plateau, computed once per plateau set (the table asks per cell)."""
        sm = self.state_manager
        plateaus, mag = sm.get_state("plateaus"), sm.get_state("mag_pos")
        key = (id(plateaus), id(mag))
        if getattr(self, "_positions_key", None) != key:
            self._positions_key = key
            self._positions = (None if plateaus is None or mag is None
                               else np.array([float(np.mean(mag[pl])) for pl in plateaus]))
        return self._positions

    def summary(self, row, pid, s=None):
        """One line on a cell: bead, plateau, magnet position and the noise test's verdict."""
        loc = QLocale()
        bead = int(self._magnetic()[row])
        head = f"Bead {bead + 1}, plateau {pid + 1}"
        positions = self._plateau_positions()
        if positions is not None and pid < len(positions):
            head += f" ({loc.toString(float(positions[pid]), 'f', 2)} mm)"
        s = self.stability() if s is None else s
        if s is None:
            return head + (": noise test running…" if self._inputs is not None else "")
        a, tau, n = s["alpha"][row, pid], s["tau"][row, pid], s["n_averaged"][row, pid]
        if not np.isfinite(a):
            return head + ": not testable (trace too short or flat)"
        why = s["reason"][row, pid] if "reason" in s else ""
        verdict = "stable" if s["stable"][row, pid] else f"rejected, {ne.REASONS.get(why or 'range')}"
        at = "" if not np.isfinite(tau) else f" at τ = {loc.toString(float(tau), 'g', 3)} s"
        return f"{head}: {verdict}; α = {minus(a)}{at} ({n} averaged values)"

    def _show(self):
        c, ui = self.canvas, self.ui
        magnetic, plateaus = self._magnetic(), self.state_manager.get_state("plateaus") or []
        inclusion, s = self.state_manager.get_state("inclusion"), self.stability()
        ready = self._inputs is not None
        c.emptyLabel.setVisible(not ready)
        c.traceHolder.setVisible(ready)
        lo, hi = ne.ALPHA_RANGE
        ui.methodNote.setText(f"Harmonic trap: noise exponents α from {minus(lo)} to +{hi} at every averaging "
                              f"time with more than {ne.MIN_AVERAGED_VALUES} averaged values, rising from "
                              f"{minus(-2)} or {minus(-1)} (bead motion) to 0 or +1 (trap level); one step down "
                              f"by 1 is allowed as scatter. Leading zeros (tracking noise) are skipped.")
        ui.useTestButton.setEnabled(s is not None)
        ui.includeAllButton.setEnabled(ready)
        self._applying = True
        try:
            self._fill_table(magnetic, plateaus, inclusion if ready else None, s)
        finally:
            self._applying = False
        if not ready:
            ui.statusLabel.setText("Find the plateaus and choose the magnetic beads first.")
        else:
            used = self._used()
            inc = inclusion[magnetic[used]]
            text = f"{int(inc.sum())} of {inc.size} plateaus included"
            if s is None:
                text += " · noise test running…"
            else:
                stable = s["stable"][used]
                text += (f" · {int((~stable).sum())} rejected by the noise test"
                         f" · {int((inc != stable).sum())} changed by you")
            if not used.all():
                text += f" · {int((~used).sum())} excluded beads not counted"
            refs = self._arguments()
            if refs is not None and not ((refs["types"] == BeadType.REFERENCE) & refs["use"]).any():
                text += ". No reference bead in use: the raw traces are tested."
            ui.statusLabel.setText(text)
        self._show_cell()

    def _fill_table(self, magnetic, plateaus, inclusion, s):
        table, loc = self.canvas.beadTable, QLocale()
        n = len(plateaus) if inclusion is not None else 0
        table.setRowCount(len(magnetic) if inclusion is not None else 0)
        table.setColumnCount(n + 1 if n else 0)
        mag = self.state_manager.get_state("mag_pos")
        used = self._used() if n else None
        faded = QPalette().color(QPalette.ColorRole.PlaceholderText)
        for pid in range(n):
            label = f"Plateau {pid + 1}"
            positions = self._plateau_positions()
            if positions is not None:
                label += f"\n{loc.toString(float(positions[pid]), 'f', 2)} mm"
            table.setHorizontalHeaderItem(pid, QTableWidgetItem(label))
        if n:
            table.setHorizontalHeaderItem(n, QTableWidgetItem("Included"))
        for row in range(table.rowCount()):
            bead = int(magnetic[row])
            pixmap = QPixmap(10, 10)
            pixmap.fill(bead_colour(bead, QPalette()))
            table.setVerticalHeaderItem(row, QTableWidgetItem(QIcon(pixmap), f"Bead {bead + 1}"))
            in_use = bool(used[row])
            for pid in range(n):
                item = table.item(row, pid)
                if item is None:
                    item = QTableWidgetItem()
                    table.setItem(row, pid, item)
                # an excluded bead shows every plateau unticked and locked; its stored ticks come back with it
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                item.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable if in_use else flags)
                item.setData(Qt.ItemDataRole.ForegroundRole, None if in_use else faded)
                include = in_use and bool(inclusion[bead, pid])
                if s is None:
                    text = "…"
                else:
                    a, stable = s["alpha"][row, pid], bool(s["stable"][row, pid])
                    text = "—" if not np.isfinite(a) else f"{'✓' if stable else '✕'} α {minus(a)}"
                    if in_use and include != stable:
                        text += " ✎"  # the user's choice differs from the test
                item.setText(text)
                item.setCheckState(Qt.CheckState.Checked if include else Qt.CheckState.Unchecked)
                item.setToolTip(self.summary(row, pid, s) + (" · changed by you" if text.endswith("✎") else "")
                                + ("" if in_use else " · bead excluded, so no plateau is used"))
            if n:
                total = table.item(row, n)
                if total is None:
                    total = QTableWidgetItem()
                    total.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    total.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    table.setItem(row, n, total)
                total.setText(f"{int(inclusion[bead].sum())} / {n}" if in_use else "Bead excluded")
                total.setData(Qt.ItemDataRole.ForegroundRole, None if in_use else faded)
        table.resizeColumnsToContents()

    def _cell_selected(self, row, col):
        valid = 0 <= row < len(self._magnetic()) and 0 <= col < self._n_plateaus()
        cell = (row, col) if valid else None
        if cell != self.selected:
            self.selected = cell
            self._show_cell()

    def _show_cell(self):
        ui = self.ui
        has = self.selected is not None and self._inputs is not None
        ui.cellGroup.setEnabled(has)
        self._applying = True
        try:
            if has:
                row, pid = self.selected
                bead = int(self._magnetic()[row])
                in_use = bool(self._used()[row])
                ui.cellLabel.setText(self.summary(row, pid) + ("" if in_use else
                                     ". The bead is excluded, so none of its plateaus is used."))
                ui.includeCheck.setEnabled(in_use)
                ui.includeCheck.setChecked(in_use and bool(self.state_manager.get_state("inclusion")[bead, pid]))
            else:
                ui.cellLabel.setText("Select a plateau in the table to see its trace and noise.")
                ui.includeCheck.setChecked(False)
        finally:
            self._applying = False
        self._plot_cell()

    def _plot_cell(self):
        """Traces and noise of the selected plateau (worker), then its fits (worker, slower)."""
        args = self._arguments() if self.selected is not None and self._inputs is not None else None
        self.cell_title.setText(self.summary(*self.selected) if args is not None else "")
        key = None if args is None else (self.selected, self._inputs)
        if key != self._cell_key:
            self._cell_key, self._cell_out = key, None
            self._cell_run += 1
            if args is not None:
                row, pid = self.selected
                run = self._cell_run
                self.worker_manager.run_async(
                    cell_data, args["bead_pos"], args["axis"], args["plateaus"][pid], pid, args["types"],
                    args["use"], args["inclusion"], args["reference_clean"], int(self._magnetic()[row]), args["fs"],
                    on_result=lambda out: run == self._cell_run and self._cell_ready(out),
                    on_error=lambda msg, _tb: self.cell_title.setText(f"Could not compute this plateau: {msg}"))
            self._draw()
        self._fits_timer.start()

    def _cell_ready(self, out):
        self._cell_out = out
        self._draw()

    def _fit_inputs(self):
        if self.selected is None or self._inputs is None:
            return None
        sm, (row, pid) = self.state_manager, self.selected
        bead = int(self._magnetic()[row])
        return (bead, pid, sm.get_state("inclusion")[bead].tobytes(),
                *(id(sm.get_state(k)) for k in FIT_KEYS))

    def _start_fits(self):
        key = self._fit_inputs()
        if key == self._fits_key:
            return
        self._fit_run += 1
        run = self._fit_run
        self._fits_key, self.records = None, None
        self._draw()
        if key is None:
            return
        try:
            measurements = measurements_or_build(self.state_manager, self.worker_manager, self._fits_timer.start)
        except Exception as error:
            self.psd_plot.setTitle(f"The plateaus could not be prepared: {error}")
            return
        if measurements is None:
            self.psd_plot.setTitle("Preparing the plateaus…")
            return
        self._fits_key = key
        self.psd_plot.setTitle("Fitting this plateau…")
        self.worker_manager.run_async(
            ce.plateau_inspection, ce.StateSnapshot(self.state_manager), key[0], key[1],
            lambda: run != self._fit_run,
            on_result=lambda out: run == self._fit_run and out is not None and self._fits_ready(out),
            on_error=lambda msg, _tb: run == self._fit_run and self.psd_plot.setTitle(
                f"This plateau could not be fitted: {msg}"))

    def _fits_ready(self, out):
        self.records = out
        self._draw()

    def _draw(self):
        """Everything of the selected plateau from what has arrived so far (cell data, fits)."""
        for plot in (self.x_plot, self.z_plot):
            plot.clear()
            plot.envelopes.clear()
        for plot in (self.hist_plot, self.var_plot, self.var_resid, self.psd_plot, self.psd_resid, self.alpha_plot):
            plot.clear()
        self.var_legend.clear()
        records = (self.records or {}).get("records", {})
        self._fill_results(records)
        if self.selected is None or self._cell_out is None:
            self.psd_plot.setTitle("")
            return
        if self.records is not None:
            self.psd_plot.setTitle("")
        row, pid = self.selected
        trace, z, referenced, detail, zdist = self._cell_out
        pal = QPalette()
        text, faded = pal.color(QPalette.ColorRole.Text), pal.color(QPalette.ColorRole.PlaceholderText)
        accent = pal.color(QPalette.ColorRole.Accent)
        colour = bead_colour(int(self._magnetic()[row]), pal)
        fs = self._fs()

        time = np.asarray(self.state_manager.get_state("time"))[self.state_manager.get_state("plateaus")[pid]]
        axis = "xyz"[self.state_manager.get_state("axis") or 0]
        for plot, values, name in ((self.x_plot, trace, axis), (self.z_plot, z, "z")):
            curve = plot.add_long_curve(time, values, Envelope(time, values))
            curve.setPen(pg.mkPen(colour, width=LINE_WIDTH))
            plot.setLabel("left", f"{name} − reference (nm)" if referenced else f"{name} (nm)")
            plot.fit_all()
        centres, density, grid, pdf = zdist
        if len(centres):
            fill = QColor(colour)
            fill.setAlphaF(0.45)
            width = float(centres[1] - centres[0]) if len(centres) > 1 else 1.0
            self.hist_plot.addItem(pg.BarGraphItem(x0=0, y=centres, height=width, width=density,
                                                   brush=fill, pen=pg.mkPen(None)))
            self.hist_plot.plot(pdf, grid, pen=pg.mkPen(text, width=EMPHASIS_WIDTH))
            self.hist_plot.getViewBox().setXRange(0, float(max(density.max(), pdf.max())) * 1.05)

        # Allan and Hadamard variance: data (faded where the test does not look) and the force fits
        n = len(trace)
        for method, ink, symbol in (("AV", text, "o"), ("HV", accent, "s")):
            taus, var, err = detail[method]
            if not len(taus):
                continue
            tested = n / (taus * fs) > ne.MIN_AVERAGED_VALUES if fs else np.ones(len(taus), bool)
            bars = LogErrorBarItem(x=taus, y=var, top=err, bottom=np.minimum(err, 0.99 * var), beam=0,
                                   pen=pg.mkPen(ink, width=1))
            self.var_plot.addItem(bars)
            bars.setLogMode(True, True)
            dim = QColor(ink)
            dim.setAlphaF(0.35)
            self.var_plot.plot(taus[tested], var[tested], pen=None, symbol=symbol, symbolSize=7, symbolBrush=ink,
                               symbolPen=None, name="Allan variance" if method == "AV" else "Hadamard variance")
            self.var_plot.plot(taus[~tested], var[~tested], pen=None, symbol=symbol, symbolSize=7, symbolBrush=dim,
                               symbolPen=None)
            r = records.get(method, {})
            if r.get("status") == "fitted":
                self.var_plot.plot(r["x_smooth"], r["y_smooth"], pen=pg.mkPen(ink, width=LINE_WIDTH))
                self.var_resid.plot(np.asarray(r["x"], float), np.asarray(r["residuals"], float), pen=None,
                                    symbol=symbol, symbolSize=6, symbolBrush=ink, symbolPen=None)
        self.var_resid.addLine(y=0, pen=pg.mkPen(faded, width=LINE_WIDTH))

        r = records.get("PSD", {})
        if r.get("status") == "fitted":
            x, y, yerr = (np.asarray(r[k], float) for k in ("x", "y", "yerr"))
            bars = LogErrorBarItem(x=x, y=y, top=yerr, bottom=np.minimum(yerr, 0.99 * y), beam=0,
                                   pen=pg.mkPen(faded, width=1))
            self.psd_plot.addItem(bars)
            bars.setLogMode(True, True)
            self.psd_plot.plot(x, y, pen=None, symbol="o", symbolSize=3, symbolBrush=text, symbolPen=None)
            self.psd_plot.plot(r["x_smooth"], r["y_smooth"], pen=pg.mkPen(accent, width=EMPHASIS_WIDTH))
            self.psd_resid.plot(x, np.asarray(r["residuals"], float), pen=None, symbol="o", symbolSize=3,
                                symbolBrush=text, symbolPen=None)
            self.psd_resid.addLine(y=0, pen=pg.mkPen(accent, width=LINE_WIDTH))
        elif r.get("status"):
            self.psd_plot.setTitle(f"PSD fit failed: {r.get('reason', '')}")

        # noise exponent: physical range of a trap dark, the tolerated +1 light
        taus, alpha, tested = detail["alpha"]
        lo, hi = ne.ALPHA_RANGE
        for (a, b), strength in (((lo, 0), 0.22), ((0, hi), 0.08)):
            band = QColor(accent)
            band.setAlphaF(strength)
            self.alpha_plot.addItem(pg.LinearRegionItem((a, b), orientation="horizontal", movable=False,
                                                        brush=band, pen=pg.mkPen(None)))
        ok = np.isfinite(alpha)
        dim = QColor(colour)
        dim.setAlphaF(0.35)
        for mask, brush in ((tested & ok, colour), (~tested & ok, dim)):
            self.alpha_plot.plot(taus[mask], alpha[mask], pen=None, symbol="o", symbolSize=8,
                                 symbolBrush=brush, symbolPen=None)
        s = self.stability()
        if len(taus) and s is not None and not s["stable"][row, pid] and np.isfinite(s["tau"][row, pid]):
            fail = int(np.argmin(np.abs(taus - s["tau"][row, pid])))  # the failing averaging time: a cross
            if ok[fail]:
                self.alpha_plot.plot([taus[fail]], [alpha[fail]], pen=None, symbol="x", symbolSize=16,
                                     symbolBrush=text, symbolPen=pg.mkPen(text, width=EMPHASIS_WIDTH))
        for plot in (self.var_plot, self.var_resid, self.psd_plot, self.psd_resid):
            plot.getViewBox().autoRange()  # fit_all works on linear data; these axes are log
        self.alpha_plot.getViewBox().setYRange(-5, 3)

    def _fill_results(self, records):
        ui, loc = self.ui, QLocale()
        for col, method in enumerate(FIT_METHODS):
            r = records.get(method, {})
            for row, (_, key, factor) in enumerate(ROWS):
                tip = ""
                if r.get("status") != "fitted":
                    text = ("failed" if row == 0 else "") if r.get("status") else ""
                    tip = r.get("reason", "")
                elif key == "n_points":
                    text = loc.toString(int(r[key]))
                elif not np.isfinite(r.get(key, np.nan)):
                    text, tip = "–", "No reference beads: fitted without tracking noise"
                elif key == "p-value" and r[key] < 1e-3:
                    text = "< 0.001"
                else:
                    text = loc.toString(float(r[key]) * factor, "g", 3)
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                ui.resultTable.setItem(row, col, item)
        record = next((r for r in records.values() if "extension" in r), None)
        if record is None:
            ui.extensionLabel.setText("Fitting…" if self.selected is not None and self._inputs is not None else "")
            ui.gammaLabel.setText("")
            return
        offset = self.records["offset"]
        ui.extensionLabel.setText(
            f"Extension ξ = {loc.toString(float(record['extension']), 'f', 1)} ± "
            f"{loc.toString(float(record['extension_error']), 'f', 1)} nm"
            + (f" (offset {loc.toString(offset, 'f', 1)} nm)" if np.isfinite(offset) else ""))
        lines = []
        for method in FIT_METHODS:
            r = records.get(method, {})
            if "gamma_ratio" not in r:
                lines.append(f"γ check {method}: no value")
            elif np.isfinite(r["gamma_ratio"]):
                where = "inside" if r["gamma_inside"] else "outside"
                counts = "" if r["gamma_counted"] else ", not counted"
                lines.append(f"γ/(γ*·C∥) {method}: {loc.toString(float(r['gamma_ratio']), 'f', 2)} "
                             f"({where} ±2σ{counts})")
            elif not np.isfinite(r["gamma_band"]):  # gamma_check: wall correction C∥ above its limit
                lines.append(f"γ check {method}: not checked, the bead is too close to the surface")
            else:
                lines.append(f"γ check {method}: no value (no γ* for this bead)")
        ui.gammaLabel.setText("\n".join(lines))

    def _copy_results(self):
        table = self.ui.resultTable
        lines = ["\t".join([""] + list(FIT_METHODS))]
        for row in range(table.rowCount()):
            cells = [table.item(row, col).text() if table.item(row, col) else "" for col in range(table.columnCount())]
            lines.append("\t".join([table.verticalHeaderItem(row).text().strip(), *cells]))
        QGuiApplication.clipboard().setText("\n".join(lines))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "trace_panel"):
            self._draw()
        super().changeEvent(event)
