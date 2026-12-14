# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Noise test step: which plateaus of each magnetic bead enter the force fits.

The noise test (noisestability_engine) suggests; the user's ticks decide. Computed in
the background when the inputs change, so switching the method is instant. The test's verdict sets the
ticks only the first time; later the ticks are kept until the user asks for the test's result again.
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QTableWidgetItem, QWidget

from ...engines import noisestability_engine as ne
from ...engines.engine import BeadType
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from ..plotitems import LogErrorBarItem
from .common import Envelope, PlotPanel, build_panes

METHODS = ("HV", "AV")
METHOD_NAMES = {"HV": "Hadamard", "AV": "Allan"}
INPUT_KEYS = ("bead_pos", "plateaus", "axis", "bead_specs", "inclusion", "reference_clean", "fsample", "time")


def cell_data(bead_pos, axis, plateau, pid, types, use, inclusion, reference_clean, bead, method, fs):
    """Trace and scale diagnostics of one plateau of one bead (runs in a worker)."""
    traces, referenced = ne.plateau_traces(bead_pos, axis, plateau, pid, types, use, inclusion, reference_clean)
    trace = traces[:, bead]
    return trace, referenced, ne.scale_detail(trace, method, fs)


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
        self.results = {}       # method -> noise-test result for the current inputs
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

        stored = state_manager.get_state("stability")
        self.method_group = QButtonGroup(self)
        for button, method in ((ui.hadamardButton, "HV"), (ui.allanButton, "AV")):
            self.method_group.addButton(button)
            button.setProperty("method", method)
        (ui.allanButton if stored is not None and stored.get("method") == "AV" else ui.hadamardButton).setChecked(True)
        self.method_group.buttonToggled.connect(lambda _b, on: on and self._method_changed())

        # trace of the selected plateau beside its deviation and noise exponent per scale
        self.trace_panel = PlotPanel()
        self.cell_title = QLabel()
        secondary(self.cell_title)
        self.trace_panel.bar.insertWidget(0, self.cell_title)
        self.diag_panel = PlotPanel(time_axis=False, count=2)
        self.dev_plot, self.alpha_plot = self.diag_panel.plots
        self.dev_plot.setLogMode(x=True, y=True)
        self.diag_panel.setToolTip(f"Error bars: 1σ of the variance (as in the force fits). Grey points: "
                                   f"{ne.MIN_AVERAGED_VALUES} or fewer averaged values, not used by the noise test.")
        self.alpha_plot.setLogMode(x=True, y=False)
        self.alpha_plot.setLabel("left", "Noise exponent α")
        self.alpha_plot.setLabel("bottom", "τ (s)")
        self.alpha_plot.getViewBox().setYRange(-6, 3)
        row = QWidget()
        top = QHBoxLayout(row)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.trace_panel, 3)
        top.addWidget(self.diag_panel, 2)
        c.traceLayout.addWidget(row)
        c.layout().setStretchFactor(c.traceHolder, 3)
        c.layout().setStretchFactor(c.beadTable, 1)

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
        self.worker_manager.cleanup()
        event.accept()

    # state -------------------------------------------------------------------
    def method(self):
        return self.method_group.checkedButton().property("method")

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
        """Noise-test result shown: this method's for the current inputs, else the stored one if it fits."""
        s = self.results.get(self.method())
        if s is not None:
            return s
        s = ne.current_stability(self.state_manager)
        if s is not None and s.get("method") == self.method():
            return s
        return None

    # computing ---------------------------------------------------------------
    def refresh(self):
        args = self._arguments()
        key = None if args is None else self._key(args)
        if key is not None and key != self._inputs:
            self._inputs, self.results = key, {}
            self._run += 1
            run = self._run
            current = self.method()
            for method in sorted(METHODS, key=lambda m: m != current):  # the shown method first
                self.worker_manager.run_async(
                    ne.run_noise_test, method, args["bead_pos"], args["axis"], args["plateaus"], args["types"],
                    args["use"], args["inclusion"], args["reference_clean"], args["fs"],
                    on_result=lambda out, run=run: self._tested(run, out),
                    on_error=lambda msg, _tb: self.ui.statusLabel.setText(f"The noise test failed: {msg}"))
        elif key is None:
            self._inputs, self.results = None, {}
        self._show()

    def _tested(self, run, out):
        if run != self._run:
            return
        self.results[out["method"]] = out
        if out["method"] == self.method():
            self._use_result()

    def _use_result(self):
        """Store the shown method's result; on the first result for these plateaus, apply its verdicts."""
        s = self.results[self.method()]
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

    def _method_changed(self):
        if self.method() in self.results:
            self._use_result()  # verdicts and icons change; the ticks do not
        else:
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
        verdict = "stable" if s["stable"][row, pid] else "rejected"
        at = "" if not np.isfinite(tau) else f" at τ = {loc.toString(float(tau), 'g', 3)} s"
        return f"{head}: {verdict}, α = {minus(a)}{at} ({n} averaged values)"

    def _show(self):
        c, ui = self.canvas, self.ui
        magnetic, plateaus = self._magnetic(), self.state_manager.get_state("plateaus") or []
        inclusion, s = self.state_manager.get_state("inclusion"), self.stability()
        ready = self._inputs is not None
        c.emptyLabel.setVisible(not ready)
        c.traceHolder.setVisible(ready)
        lo, hi = ne.ALPHA_RANGE[self.method()]
        ui.methodNote.setText(f"Accepts α from {minus(lo)} to {minus(hi)} at every scale with more than "
                              f"{ne.MIN_AVERAGED_VALUES} averaged values.")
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
        args = self._arguments() if self.selected is not None and self._inputs is not None else None
        self.cell_title.setText(self.summary(*self.selected) if args is not None else "")
        if args is None:
            for plot in (self.trace_panel.plot, self.dev_plot, self.alpha_plot):
                plot.clear()
                plot.envelopes.clear()
            return
        row, pid = self.selected
        self._cell_run += 1
        run, method = self._cell_run, self.method()
        self.worker_manager.run_async(
            cell_data, args["bead_pos"], args["axis"], args["plateaus"][pid], pid, args["types"], args["use"],
            args["inclusion"], args["reference_clean"], int(self._magnetic()[row]), method, args["fs"],
            on_result=lambda out: run == self._cell_run and self._draw_cell(row, pid, method, *out),
            on_error=lambda msg, _tb: self.cell_title.setText(f"Could not compute this plateau: {msg}"))

    def _draw_cell(self, row, pid, method, trace, referenced, detail):
        pal = QPalette()
        bead = int(self._magnetic()[row])
        axis = "xyz"[self.state_manager.get_state("axis") or 0]
        time = np.asarray(self.state_manager.get_state("time"))[self.state_manager.get_state("plateaus")[pid]]
        plot = self.trace_panel.plot
        plot.clear()
        plot.envelopes.clear()
        curve = plot.add_long_curve(time, trace, Envelope(time, trace))
        curve.setPen(pg.mkPen(bead_colour(bead, pal), width=LINE_WIDTH))
        plot.setLabel("left", f"{axis} − reference (nm)" if referenced else f"{axis} (nm)")
        plot.setLabel("bottom", "Time (s)")
        plot.fit_all()

        taus, dev, low, high, alpha, tested = detail
        text = pal.color(QPalette.ColorRole.Text)
        faded = QPalette().color(QPalette.ColorRole.PlaceholderText)
        colour = bead_colour(bead, pal)
        self.dev_plot.clear()
        self.alpha_plot.clear()
        self.dev_plot.setLabel("left", f"{METHOD_NAMES[method]} deviation (nm)")
        if len(taus):
            self.dev_plot.plot(taus, dev, pen=pg.mkPen(colour, width=LINE_WIDTH))
            bars = LogErrorBarItem(x=taus, y=dev, top=high - dev, bottom=dev - low, beam=0,
                                   pen=pg.mkPen(text, width=1))
            self.dev_plot.addItem(bars)
            bars.setLogMode(True, True)
            for mask, brush in ((tested, colour), (~tested, faded)):  # scales the test skips: faded
                self.dev_plot.plot(taus[mask], dev[mask], pen=None, symbol="o", symbolSize=8,
                                   symbolBrush=brush, symbolPen=None)
            lo, hi = ne.ALPHA_RANGE[method]
            accent = pal.color(QPalette.ColorRole.Accent)
            accent.setAlphaF(0.18)
            band = pg.LinearRegionItem((lo, hi), orientation="horizontal", movable=False, brush=accent,
                                       pen=pg.mkPen(None))
            self.alpha_plot.addItem(band)
            ok = np.isfinite(alpha)
            for mask, brush in ((tested & ok, colour), (~tested & ok, faded)):
                self.alpha_plot.plot(taus[mask], alpha[mask], pen=None, symbol="o", symbolSize=8,
                                     symbolBrush=brush, symbolPen=None)
            s = self.stability()
            if s is not None and not s["stable"][row, pid] and np.isfinite(s["tau"][row, pid]):
                fail = int(np.argmin(np.abs(taus - s["tau"][row, pid])))  # the failing scale: a cross
                if ok[fail]:
                    self.alpha_plot.plot([taus[fail]], [alpha[fail]], pen=None, symbol="x", symbolSize=16,
                                         symbolBrush=text, symbolPen=pg.mkPen(text, width=EMPHASIS_WIDTH))
            self.dev_plot.getViewBox().autoRange()  # fit_all works on linear data; these axes are log
            self.alpha_plot.getViewBox().setYRange(-6, 3)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "trace_panel"):
            self._plot_cell()
        super().changeEvent(event)
