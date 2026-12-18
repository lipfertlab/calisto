# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Forces per bead step: each magnetic bead's force curve and gamma check; which beads enter the master curve.

Every bead is fitted in the background when the page's inputs change (calibration_engine.bead_curve;
the per-plateau fits are cached on the measurements, so a changed tick only redoes the curve fits and
the gamma check). The gamma check only flags a bead: its Use tick is the user's.
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, Signal
from PySide6.QtGui import (QGuiApplication, QIcon, QKeySequence, QPalette, QPixmap, QShortcut, QUndoCommand,
                           QUndoStack)
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QHeaderView, QLabel, QListWidgetItem, QTableWidgetItem, QWidget

from ...engines import calibration_engine as ce
from ...engines import noisestability_engine as ne
from ...engines import gamma_check
from ...engines.engine import BeadType, TestResult
from ..plotitems import LogErrorBarItem
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import fit_table_height, measurements_or_build, on_screen, shrinkable_list, PlotPanel, build_panes

METHODS = ("HV", "AV", "PSD")
SYMBOLS = {"PSD": "o", "AV": "s", "HV": "t"}  # methods differ by shape, not only by colour
COLUMNS = ("Use", "Plateaus", "γ check", "F_max (pN)", "L_p (nm)", "L_c (nm)", "Failed fits", "Note")
USE, PLATEAUS, GAMMA, FMAX, LP, LC, FAILED, NOTE = range(len(COLUMNS))
PARAMS = ("F_max (pN)", "l₁ (mm)", "l₂ (mm)", "L_p (nm)", "L_c (nm)")
INPUT_KEYS = ("bead_pos", "plateaus", "mag_pos", "axis", "bead_specs", "inclusion", "reference_clean", "fsample",
              "bead_radius", "temperature", "bead_radius_cv", "pendulum", "viscosity")
EXCLUDED_NOTES = {
    TestResult.EXCLUDED_BY_USER_REFPLOTTER: "excluded on the Reference beads page",
    TestResult.EXCLUDED_BY_USER_TRACEPLOTTER: "excluded on the Data page",
    TestResult.EXCLUDED_BY_USER_ROTATION: "excluded on the Rotation test page",
    TestResult.EXCLUDED_BY_OFFSET_FILTER: "excluded by the offset filter",
    TestResult.EXCLUDED_BY_USER_CALIBRATION: "excluded by you here",
}


def bead_job(plateaus, use, cv, temp, cancelled=lambda: False):
    """Worker job: one bead's curve (calibration_engine.bead_curve), never raising for a bad plateau.
    Returns None when cancelled (the page has moved on to other inputs)."""
    return ce.bead_curve(plateaus, use, cv, temp, cancelled)


class BeadUseEdit(QUndoCommand):
    """Undoable change of a magnetic bead's Use (bead_specs Include)."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after = page, before, after

    def redo(self):
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class ForcesPage(QWidget):
    inspect = Signal(int, int)  # bead, plateau: show it on the Noise test page
    finished = Signal()  # user is done here: go to the next step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.curves = {}        # bead -> bead_curve result for the current inputs
        self.selected = None    # bead id
        self.point = None       # selected plateau of the selected bead
        self._inputs = None
        self._queue = []
        self._run = 0
        self._applying = False

        self.canvas, self.ui, self.inspector = build_panes(self, "forces_canvas", "forces_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyLabel, ui.verdictLabel, ui.statusLabel):
            secondary(label)

        self.method_group = QButtonGroup(self)
        for button, method in ((ui.hvButton, "HV"), (ui.avButton, "AV"), (ui.psdButton, "PSD")):
            self.method_group.addButton(button)
            button.setProperty("method", method)
        ui.hvButton.setChecked(True)
        self.method_group.buttonToggled.connect(lambda _b, on: on and self._show())
        ui.othersCheck.toggled.connect(self._plot)

        # force against magnet position and against extension side by side; γ check below
        self.mag_panel, self.ext_panel = PlotPanel(time_axis=False), PlotPanel(time_axis=False)
        self.mag_plot, self.ext_plot = self.mag_panel.plot, self.ext_panel.plot
        self.bead_title = QLabel()
        secondary(self.bead_title)
        self.mag_panel.bar.insertWidget(0, self.bead_title)
        for plot in (self.mag_plot, self.ext_plot):
            plot.setLogMode(x=False, y=True)
            plot.setLabel("left", "Force (pN)")
        self.mag_plot.setLabel("bottom", "Magnet position (mm)")
        self.ext_plot.setLabel("bottom", "Extension (nm)")
        self.gamma_panel = PlotPanel(time_axis=False)
        self.gamma_plot = self.gamma_panel.plot
        self.gamma_title = QLabel()
        secondary(self.gamma_title)
        self.gamma_panel.bar.insertWidget(0, self.gamma_title)
        self.gamma_plot.setLabel("left", "γ / (γ*·C∥)")
        self.gamma_plot.setLabel("bottom", "Extension (nm)")
        self.gamma_panel.setToolTip(f"Friction coefficient of each plateau against Faxén's law for this bead; the band is "
                                    f"±{gamma_check.N_SIGMA}σ from the bead-radius spread. A method passes with more "
                                    f"than {gamma_check.MIN_INSIDE:.0%} of its plateaus inside, a bead with "
                                    f"{gamma_check.MIN_METHODS} of 3 methods. Faded: plateaus not in use.")
        # legends where these curves leave room: force falls with magnet position, rises with extension
        self.mag_plot.addLegend(offset=(-10, 5))
        self.ext_plot.addLegend(offset=(10, 5))
        self.gamma_plot.addLegend(offset=(10, -5))
        row = QWidget()
        top = QHBoxLayout(row)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.mag_panel)
        top.addWidget(self.ext_panel)
        c.traceLayout.addWidget(row, 3)
        c.traceLayout.addWidget(self.gamma_panel, 2)
        c.layout().setStretchFactor(c.traceHolder, 3)
        c.layout().setStretchFactor(c.beadTable, 1)

        table = c.beadTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        for col in range(len(COLUMNS)):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch if col == NOTE
                                                          else QHeaderView.ResizeMode.ResizeToContents)
        table.itemChanged.connect(self._item_changed)
        table.itemSelectionChanged.connect(self._row_selected)
        space = QShortcut(QKeySequence(Qt.Key.Key_Space), table, self._toggle_selected)
        space.setContext(Qt.ShortcutContext.WidgetShortcut)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

        params = ui.paramTable
        params.setRowCount(len(PARAMS))  # parameters down, methods across: fits the inspector's width
        params.setColumnCount(len(METHODS))
        params.setVerticalHeaderLabels(list(PARAMS))
        params.setHorizontalHeaderLabels(list(METHODS))
        params.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        fit_table_height(params)  # the inspector fits the window: fixed-size table, the failed-fits list shrinks
        shrinkable_list(ui.failList)
        ui.inspectorLayout.setStretchFactor(ui.failGroup, 1)  # spare height goes to the list
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), params, self._copy_params)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)

        ui.useCheck.toggled.connect(lambda on: not self._applying and self.selected is not None
                                    and self.set_use(self.selected, on))
        ui.failList.currentRowChanged.connect(self._failure_selected)
        ui.failList.itemActivated.connect(lambda _item: self._inspect_point())  # double-click or Return
        ui.inspectButton.clicked.connect(self._inspect_point)
        ui.inspectButton.setEnabled(False)
        ui.continueButton.clicked.connect(self.finished)

        self._refresh_timer = QTimer(self, singleShot=True, interval=300)
        self._refresh_timer.timeout.connect(self.refresh)
        state_manager.stateChanged.connect(self._state_changed)
        QTimer.singleShot(0, self.refresh)

    def closeEvent(self, event):
        self._run += 1  # running fits stop early
        self.worker_manager.cleanup()
        event.accept()

    # state -------------------------------------------------------------------
    def method(self):
        return self.method_group.checkedButton().property("method")

    def _specs(self):
        return self.state_manager.get_state("bead_specs")

    def _magnetic(self):
        specs = self._specs()
        if specs is None:
            return np.array([], dtype=int)
        return np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())

    def _used(self, bead):
        return bool(self._specs()["Include"].iloc[bead])

    def _ready(self):
        sm = self.state_manager
        specs = self._specs()
        need = ("bead_pos", "plateaus", "mag_pos", "inclusion", "fsample", "bead_radius", "temperature")
        return (specs is not None and all(sm.get_state(k) is not None for k in need) and len(self._magnetic())
                and ((specs["Type"] == BeadType.REFERENCE) & specs["Include"]).any()
                and len(sm.get_state("plateaus")))

    def _key(self, measurements):
        """What the curves depend on; a magnetic bead's Use does not change its own curve."""
        sm, specs = self.state_manager, self._specs()
        refs = (specs["Type"] == BeadType.REFERENCE).to_numpy()
        # not the measurements' revisions: they also change when a bead's Use changes
        return (id(measurements), tuple(id(m) for m in measurements), sm.get_state("fsample"), sm.get_state("axis"),
                sm.get_state("bead_radius"),
                sm.get_state("inclusion")[self._magnetic()].tobytes(), tuple(specs["Type"]),
                tuple(specs["Include"].to_numpy(bool) & refs), tuple(np.nan_to_num(specs["Offset"].to_numpy(float))),
                sm.get_state("bead_radius_cv"), sm.get_state("temperature"))

    # computing ---------------------------------------------------------------
    def refresh(self):
        if not on_screen(self):  # refit when shown (showEvent), not for every change made elsewhere
            self._stale = True
            self._run += 1  # and stop what is still running for older inputs
            return
        self._stale = False
        if not self._ready():
            self._inputs, self.curves, self._queue = None, {}, []
            self._show()
            return
        try:
            measurements = measurements_or_build(self.state_manager, self.worker_manager, self._refresh_timer.start)
        except Exception as error:
            self.ui.statusLabel.setText(f"Could not prepare the fits: {error}")
            return
        if measurements is None:  # new plateaus are being built: the old run must not go on with new ticks
            self._run += 1
            self._inputs, self.curves, self._queue = None, {}, []
            self._show()
            self.ui.statusLabel.setText("Preparing the plateaus…")
            return
        key = self._key(measurements)
        if key != self._inputs:
            self._inputs, self.curves = key, {}
            self._measurements = measurements
            self._run += 1
            beads = list(self._magnetic())
            if self.selected in beads:  # the bead on screen first
                beads.remove(self.selected)
                beads.insert(0, self.selected)
            self._queue = beads
            self._next(self._run)
        self._show()

    def _next(self, run):
        if run != self._run or not self._queue:
            return
        sm = self.state_manager
        if sm.get_state("inclusion").shape[1] != len(self._measurements):
            return  # the plateaus changed; refresh starts a new run on them
        bead = int(self._queue.pop(0))
        plateaus = [(m.mag_pos, m[bead]) for m in self._measurements]
        self.worker_manager.run_async(
            bead_job, plateaus, sm.get_state("inclusion")[bead].copy(),
            sm.get_state("bead_radius_cv") or gamma_check.DEFAULT_CV, sm.get_state("temperature"),
            lambda: run != self._run,  # stops the fits as soon as a newer run starts
            on_result=lambda out: out is not None and self._fitted(run, bead, out),
            on_error=lambda msg, _tb: self._failed(run, bead, msg))

    def _fitted(self, run, bead, out):
        if run != self._run:
            return
        self.curves[bead] = out
        self._show()
        self._next(run)

    def _failed(self, run, bead, msg):
        if run != self._run:
            return
        self.curves[bead] = {"error": msg}
        self._show()
        self._next(run)

    def _state_changed(self, state):
        if not self._applying and state.get("last_modified") in INPUT_KEYS + ("stability",):
            self._refresh_timer.start()

    # editing -----------------------------------------------------------------
    def apply(self, specs):
        self._applying = True
        try:
            self.state_manager.set_state("bead_specs", specs.copy())
        finally:
            self._applying = False
        self._show()

    def set_use(self, bead, use):
        before = self._specs()
        if bool(before["Include"].iloc[bead]) == use:
            return
        after = before.copy()
        after.loc[after.index[bead], "Include"] = use
        after.loc[after.index[bead], "Test Result"] = (TestResult.INCLUDED_BY_USER_CALIBRATION if use
                                                       else TestResult.EXCLUDED_BY_USER_CALIBRATION)
        self.undo_stack.push(BeadUseEdit(self, f"{'Use' if use else 'Exclude'} Bead {bead + 1}", before.copy(), after))

    def _item_changed(self, item):
        if not self._applying and item.column() == USE:
            self.set_use(int(item.data(Qt.ItemDataRole.UserRole)), item.checkState() == Qt.CheckState.Checked)

    def _toggle_selected(self):
        if self.selected is not None:
            self.set_use(self.selected, not self._used(self.selected))

    # display -----------------------------------------------------------------
    def _gamma_text(self, check):
        if check is None:
            return "—"
        n = sum(r["passed"] for r in check["methods"].values())
        return f"{'✓' if check['passed'] else '✕'} {n} of {len(check['methods'])}"

    def _excluded_note(self, bead):
        if self._used(bead):
            return ""
        return EXCLUDED_NOTES.get(self._specs()["Test Result"].iloc[bead], "excluded")

    def _show(self):
        c, ui, loc = self.canvas, self.ui, QLocale()
        ready = bool(self._ready())
        c.emptyLabel.setVisible(not ready)
        c.traceHolder.setVisible(ready)
        magnetic = self._magnetic() if ready else []
        method = self.method()
        inclusion = self.state_manager.get_state("inclusion")
        table = c.beadTable
        self._applying = True
        try:
            table.setRowCount(len(magnetic))
            for row, bead in enumerate(magnetic):
                bead = int(bead)
                pixmap = QPixmap(10, 10)
                pixmap.fill(bead_colour(bead, QPalette()))
                table.setVerticalHeaderItem(row, QTableWidgetItem(QIcon(pixmap), f"Bead {bead + 1}"))
                out = self.curves.get(bead)
                fits = out["fits"][method] if out and "fits" in out else None
                n_fail = len(out.get("failures", [])) if out else 0
                values = {
                    PLATEAUS: f"{int(inclusion[bead].sum())} / {inclusion.shape[1]}",
                    GAMMA: "…" if out is None else ("—" if "error" in out else self._gamma_text(out["gamma"])),
                    FMAX: self._num(fits and fits["dexp"] and fits["dexp"]["Fmax"], 2, out),
                    LP: self._num(fits and fits["wlc"] and fits["wlc"]["Lp"], 1, out),
                    LC: self._num(fits and fits["wlc"] and fits["wlc"]["Lc"], 0, out),
                    FAILED: "…" if out is None else str(n_fail),
                    NOTE: (f"Fitting failed: {out['error']}" if out and "error" in out else self._excluded_note(bead)),
                }
                for col in range(len(COLUMNS)):
                    item = table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem()
                        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                        item.setFlags(flags | Qt.ItemFlag.ItemIsUserCheckable if col == USE else flags)
                        if col not in (USE, NOTE):
                            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                        table.setItem(row, col, item)
                    item.setData(Qt.ItemDataRole.UserRole, bead)
                    if col == USE:
                        item.setCheckState(Qt.CheckState.Checked if self._used(bead) else Qt.CheckState.Unchecked)
                    else:
                        item.setText(values[col])
                if out and out.get("gamma") is not None:
                    table.item(row, GAMMA).setToolTip(self._gamma_detail(out["gamma"]))
        finally:
            self._applying = False
        if ready and self.selected is None and len(magnetic):
            table.selectRow(0)
        self._status(ready, magnetic)
        self._show_bead()

    @staticmethod
    def _num(value, decimals, out):
        if out is None:
            return "…"
        return "—" if value is None or not np.isfinite(value) else QLocale().toString(float(value), "f", decimals)

    def _gamma_detail(self, check):
        shares = ", ".join(f"{m} {r['share']:.0%}" for m, r in check["methods"].items())
        return (f"γ check {'passed' if check['passed'] else 'failed'}: {shares} of the plateaus inside the band "
                f"(a method passes above {gamma_check.MIN_INSIDE:.0%}, a bead with {gamma_check.MIN_METHODS} of 3 methods)")

    def _status(self, ready, magnetic):
        if not ready:
            self.ui.statusLabel.setText("Choose reference and magnetic beads and find the plateaus first.")
            return
        done = [b for b in magnetic if b in self.curves and "gamma" in self.curves[b]]
        used = sum(self._used(int(b)) for b in magnetic)
        text = f"{len(magnetic)} magnetic beads · {used} used"
        if len(done) < len(magnetic):
            text += f" · fitting bead {len(done) + 1} of {len(magnetic)}…"
        else:
            passed = sum(bool(self.curves[b]["gamma"] and self.curves[b]["gamma"]["passed"]) for b in done)
            failed = sum(len(self.curves[b]["failures"]) for b in done)
            text += f" · {passed} pass the γ check · {failed} failed fits"
        self.ui.statusLabel.setText(text)

    def _row_selected(self):
        rows = self.canvas.beadTable.selectionModel().selectedRows()
        bead = int(self._magnetic()[rows[0].row()]) if rows else None
        if bead != self.selected:
            self.selected, self.point = bead, None
            self.ui.inspectButton.setEnabled(False)
            self._show_bead()

    def _show_bead(self):
        ui, bead = self.ui, self.selected
        out = self.curves.get(bead) if bead is not None else None
        ui.beadGroup.setEnabled(bead is not None)
        ui.beadGroup.setTitle(f"Bead {bead + 1}" if bead is not None else "Bead")
        self._applying = True
        try:
            ui.useCheck.setChecked(bead is not None and self._used(bead))
        finally:
            self._applying = False
        ui.verdictLabel.setText(self._verdict(bead, out))
        self._fill_params(out)
        ui.failList.clear()
        failures = out.get("failures", []) if out else []
        ui.failGroup.setTitle(f"Failed fits ({len(failures)})" if out and "failures" in out else "Failed fits")
        loc = QLocale()
        for k, method, msg in failures:
            item = QListWidgetItem(f"Plateau {k + 1} · {loc.toString(float(out['magpos'][k]), 'f', 2)} mm · "
                                   f"{method}: {msg}")
            item.setData(Qt.ItemDataRole.UserRole, k)
            item.setToolTip(item.text())
            ui.failList.addItem(item)
        if out and "failures" in out and not failures:
            ui.failList.addItem(QListWidgetItem("No failed fits."))
        self._plot()

    def _verdict(self, bead, out):
        if bead is None:
            return "Select a bead in the table."
        if out is None:
            return "Fitting…"
        if "error" in out:
            return f"Fitting failed: {out['error']}"
        inclusion = self.state_manager.get_state("inclusion")[bead]
        s = ne.current_stability(self.state_manager)
        rejected = 0
        if s is not None:
            row = int(np.searchsorted(self._magnetic(), bead))
            rejected = int((~inclusion & ~s["stable"][row]).sum())
        check = out["gamma"]
        text = ("Passes the γ check. " if check and check["passed"] else "Fails the γ check. ")
        text += f"{int(inclusion.sum())} of {len(inclusion)} plateaus used"
        if rejected:
            text += f"; {rejected} rejected by the noise test"
        if (~inclusion).sum() - rejected:
            text += f"; {int((~inclusion).sum() - rejected)} excluded by you"
        text += "."
        notes = [f"{m}: {n}" for m in METHODS for n in out["fits"][m]["notes"]]
        if notes:
            text += " " + "; ".join(notes) + "."
        if not self._used(bead):
            text += f" Not in the master curve ({self._excluded_note(bead)})."
        return text

    def _fill_params(self, out):
        loc, table = QLocale(), self.ui.paramTable
        for r, method in enumerate(METHODS):
            fits = out["fits"][method] if out and "fits" in out else None
            dexp = fits and fits["dexp"]
            wlc = fits and fits["wlc"]
            values = (dexp and (dexp["Fmax"], 2), dexp and (dexp["l1"], 3), dexp and (dexp["l2"], 3),
                      wlc and (wlc["Lp"], 1), wlc and (wlc["Lc"], 0))
            for p, value in enumerate(values):
                item = table.item(p, r)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    table.setItem(p, r, item)
                item.setText(loc.toString(float(value[0]), "f", value[1]) if value and np.isfinite(value[0]) else "—")

    def _copy_params(self):
        table = self.ui.paramTable
        lines = ["\t".join(["Parameter", *METHODS])]
        for r in range(table.rowCount()):
            lines.append("\t".join([PARAMS[r]] + [table.item(r, c).text() if table.item(r, c) else ""
                                                   for c in range(table.columnCount())]))
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _failure_selected(self, row):
        item = self.ui.failList.item(row) if row >= 0 else None
        k = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        self._select_point(k)

    def _inspect_point(self):
        if self.selected is not None and self.point is not None:
            self.inspect.emit(self.selected, self.point)

    def _select_point(self, k):
        self.point = k
        self.ui.inspectButton.setEnabled(k is not None)
        out = self.curves.get(self.selected)
        if k is not None and out and "forces" in out:
            loc, m = QLocale(), self.method()
            f, err = out["forces"][m][k]
            value = f"F = {loc.toString(float(f), 'f', 3)} ± {loc.toString(float(err), 'f', 3)} pN" if np.isfinite(f) \
                else "no force (fit failed)"
            self.bead_title.setText(f"Bead {self.selected + 1}, plateau {k + 1} "
                                    f"({loc.toString(float(out['magpos'][k]), 'f', 2)} mm): {m} {value}, "
                                    f"extension {loc.toString(float(out['extension'][k]), 'f', 0)} nm")
        self._plot()

    # plots -------------------------------------------------------------------
    def _plot(self):
        for plot in (self.mag_plot, self.ext_plot, self.gamma_plot):
            plot.clear()
            legend = plot.getPlotItem().legend
            if legend is not None:
                legend.clear()
        bead = self.selected
        out = self.curves.get(bead) if bead is not None else None
        if self.point is None:
            self.bead_title.setText(f"Bead {bead + 1}" if bead is not None else "")
        self.gamma_title.setText("")
        if not out or "forces" not in out:
            return
        if not len(out["magpos"]):
            self.bead_title.setText(f"Bead {bead + 1} has no plateaus")
            return
        pal = QPalette()
        text, faded = pal.color(QPalette.ColorRole.Text), pal.color(QPalette.ColorRole.PlaceholderText)
        colour = bead_colour(bead, pal)
        chosen = self.method()
        shown = [m for m in METHODS if m == chosen or self.ui.othersCheck.isChecked()]
        use = out["use"]
        s = ne.current_stability(self.state_manager)
        rejected = np.zeros(len(use), bool)
        if s is not None and s["stable"].shape[1] == len(use):  # the curve may still be of the old plateaus
            rejected = ~use & ~s["stable"][int(np.searchsorted(self._magnetic(), bead))]
        for method in sorted(shown, key=lambda m: m == chosen):  # the chosen method on top
            main = method == chosen
            ink = pg.mkColor(colour if main else faded)
            force = out["forces"][method]
            f, err = force[:, 0], force[:, 1]
            positive = np.isfinite(f) & (f > 0)
            for x, plot in ((out["magpos"], self.mag_plot), (out["extension_mean"], self.ext_plot)):
                ok = positive & np.isfinite(x)
                bars = LogErrorBarItem(x=x[ok], y=f[ok], top=np.nan_to_num(err[ok]),
                                       bottom=np.minimum(np.nan_to_num(err[ok]), 0.99 * f[ok]), beam=0,
                                       pen=pg.mkPen(ink, width=1))
                plot.addItem(bars)
                bars.setLogMode(False, True)
                for mask, label, brush, symbol in (
                        (ok & use, method, ink, SYMBOLS[method]),
                        (ok & ~use & ~rejected, f"{method} excluded by you" if main else None, None, SYMBOLS[method]),
                        (ok & rejected, f"{method} rejected by the noise test" if main else None, ink, "x")):
                    if mask.any() or label == method:
                        item = plot.plot(x[mask], f[mask], pen=None, symbol=symbol, symbolSize=9,
                                         symbolBrush=brush, symbolPen=pg.mkPen(ink, width=1.5), name=label)
                        if main:
                            item.sigPointsClicked.connect(lambda _i, pts, _e, xs=x: self._clicked(xs, pts))
                low = np.isfinite(f) & (f <= 0) & np.isfinite(x)
                if main and low.any() and positive.any():  # F ≤ 0 cannot go on a log axis: ▼ at the bottom edge
                    plot.plot(x[low], np.full(low.sum(), f[positive].min() / 2), pen=None, symbol="t1",
                              symbolSize=11, symbolBrush=ink, symbolPen=None, name=f"{method} F ≤ 0")
                fit = out["fits"][method]["dexp" if plot is self.mag_plot else "wlc"]
                if fit is not None and len(fit["x"]):
                    plot.plot(fit["x"], fit["y"], pen=pg.mkPen(ink, width=EMPHASIS_WIDTH if main else LINE_WIDTH),
                              name=f"{method} fit" if main else None)
            if self.point is not None and main and positive[self.point]:
                for x, plot in ((out["magpos"], self.mag_plot), (out["extension_mean"], self.ext_plot)):
                    plot.plot([x[self.point]], [f[self.point]], pen=None, symbol="o", symbolSize=20,
                              symbolBrush=None, symbolPen=pg.mkPen(text, width=2))
        self._plot_gamma(out, shown, chosen, colour, faded)
        for plot in (self.mag_plot, self.ext_plot, self.gamma_plot):
            plot.getViewBox().autoRange()

    def _plot_gamma(self, out, shown, chosen, colour, faded):
        check = out["gamma"]
        if check is None:
            return
        self.gamma_title.setText(self._gamma_detail(check))
        xi = out["extension"]
        order = np.argsort(xi)
        band = check["methods"][chosen]["band"]
        accent = QPalette().color(QPalette.ColorRole.Accent)
        accent.setAlphaF(0.18)
        ok = np.isfinite(band[order]) & np.isfinite(xi[order])
        if ok.any():
            upper = pg.PlotDataItem(xi[order][ok], 1 + band[order][ok])
            lower = pg.PlotDataItem(xi[order][ok], 1 - band[order][ok])
            self.gamma_plot.addItem(pg.FillBetweenItem(upper, lower, brush=accent))
        self.gamma_plot.addItem(pg.InfiniteLine(1, angle=0, pen=pg.mkPen(QPalette().color(QPalette.ColorRole.Text),
                                                                           width=1, style=Qt.PenStyle.DashLine)))
        for method in sorted(shown, key=lambda m: m == chosen):
            r = check["methods"][method]
            main = method == chosen
            ink = pg.mkColor(colour if main else faded)
            ratio = np.asarray(r["ratio"], float)
            valid = np.isfinite(ratio) & np.isfinite(xi)
            counted, inside = np.asarray(r["counted"], bool), np.asarray(r["inside"], bool)
            for mask, symbol, brush, pen, label in (
                    (valid & counted & inside, SYMBOLS[method], ink, ink, f"{method} inside" if main else None),
                    (valid & counted & ~inside, "x", ink, ink, f"{method} outside" if main else None),
                    (valid & ~counted, SYMBOLS[method], None, faded, f"{method} not counted" if main else None)):
                if mask.any():
                    self.gamma_plot.plot(xi[mask], ratio[mask], pen=None, symbol=symbol, symbolSize=9,
                                         symbolBrush=brush, symbolPen=pg.mkPen(pen, width=1.5), name=label)

    def _clicked(self, xs, points):
        if len(points):
            x = points[0].pos().x()
            k = int(np.nanargmin(np.abs(np.asarray(xs) - x)))
            # after the click event: the replot deletes the clicked item, which pyqtgraph still uses
            QTimer.singleShot(0, lambda: self._select_point(k))

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_stale", False):
            self._refresh_timer.start()

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "mag_panel"):
            self._show()
        super().changeEvent(event)
