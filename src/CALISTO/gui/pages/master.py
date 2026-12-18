# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Master curve step: one force curve for all used beads and imported samples, its uncertainty, and the export.

The per-plateau fits run in the background (cached on the measurements); the per-plateau table is then
built, and the master-curve analysis (both models, all methods: fit, jackknife, cross-validated new-bead
error, scale factors, unfiltered fit; calibration_engine.master_analysis) runs in a second background job.
A model or method switch only redraws; a new fit limit or sample reruns the analysis.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QLocale, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QGuiApplication, QIcon, QKeySequence, QPalette, QPixmap,
                           QShortcut, QUndoCommand, QUndoStack)
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QListWidgetItem,
                               QTableWidgetItem, QWidget)

from ...engines import calibration_engine as ce
from ...engines import parallel_fits
from ...engines.engine import BeadType
from ..plotitems import LogErrorBarItem
from ..plotstyle import EMPHASIS_WIDTH, LINE_WIDTH, bead_colour
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from .common import fit_table_height, measurements_or_build, on_screen, shrinkable_list, PlotPanel, build_panes

METHODS = ("HV", "AV", "PSD")
MODELS = {"Double Exponential": ("F_max (pN)", "Λ (mm)", "λ (mm)", "c"),
          "Single Exponential": ("F_max (pN)", "Λ (mm)")}
PARAM_KEYS = ("Fmax", "l1", "l2", "c")
SAMPLE_SYMBOLS = ("o", "s", "t", "d", "star", "p", "h", "t1")  # this session first, then each imported sample
COLUMNS = ("Sample", "ŝ", "u(ŝ)", "χ²/(N-1)", "N", "γ*/median", "Left-out RMS", "γ check")
SAMPLE, SCALE, SCALE_ERR, CHI2, NPTS, GSTAR, LOO, GAMMA = range(len(COLUMNS))
INPUT_KEYS = ("bead_pos", "plateaus", "mag_pos", "axis", "bead_specs", "inclusion", "reference_clean", "fsample",
              "bead_radius", "temperature", "bead_radius_cv", "stability", "pendulum", "viscosity")
IMPORT_KEYS = ("ext_plateaus", "ext_mag_pos", "ext_forces", "data_files")


def fits_job(beads, snapshot, cancelled=lambda: False):
    """Worker job: fit every plateau of every magnetic bead (cached on the measurements), then collect
    the per-plateau table and the gamma checks from a snapshot of the state. None when cancelled."""
    parallel_fits.fill_caches(beads, cancelled=cancelled)
    if cancelled():
        return None
    return ce.export_all_bead_data(None, snapshot)


class SettingsEdit(QUndoCommand):
    """Undoable change of master-curve state (model, fit limit, imported samples)."""

    def __init__(self, page, text, before, after):
        super().__init__(text)
        self.page, self.before, self.after = page, before, after

    def redo(self):
        self.page.apply(self.after)

    def undo(self):
        self.page.apply(self.before)


class MasterPage(QWidget):
    inspect = Signal(int, int)  # bead, plateau: show it on the Noise test page (click a point)
    finished = Signal()  # kept for the window's page interface; this is the last step

    def __init__(self, state_manager, undo_stack=None, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.undo_stack = undo_stack if undo_stack is not None else QUndoStack(self)
        self.worker_manager = WorkerManager(self)
        self.own = self.checks = None   # per-plateau table and γ checks of this session
        self.result = None              # master_analysis output for the current inputs
        self.selected = None            # (sample, bead id)
        self._inputs = None
        self._run = 0
        self._applying = False

        self.canvas, self.ui, self.inspector = build_panes(self, "master_canvas", "master_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        for label in (c.emptyLabel, ui.resultLabel, ui.statusLabel):
            secondary(label)

        sm = state_manager
        self.model_group, self.method_group = QButtonGroup(self), QButtonGroup(self)
        for button, model in ((ui.doubleButton, "Double Exponential"), (ui.singleButton, "Single Exponential")):
            self.model_group.addButton(button)
            button.setProperty("model", model)
        for button, method in ((ui.hvButton, "HV"), (ui.avButton, "AV"), (ui.psdButton, "PSD")):
            self.method_group.addButton(button)
            button.setProperty("method", method)
        self._set_controls()
        self.model_group.buttonToggled.connect(lambda b, on: on and self._model_chosen(b.property("model")))
        self.method_group.buttonToggled.connect(lambda b, on: on and self._method_chosen(b.property("method")))
        ui.limitSpin.valueChanged.connect(lambda v: self._limit_timer.start())
        self._limit_timer = QTimer(self, singleShot=True, interval=600)  # typing a number: fit once, at the end
        self._limit_timer.timeout.connect(self._limit_chosen)
        ui.unfilteredCheck.toggled.connect(self._show)

        # master curve on top; scale factor against bead size and residuals side by side below
        self.master_panel = PlotPanel(time_axis=False)
        self.master_plot = self.master_panel.plot
        self.master_title = QLabel()
        secondary(self.master_title)
        self.master_panel.bar.insertWidget(0, self.master_title)
        self.master_plot.setLogMode(x=False, y=True)
        self.master_plot.setLabel("left", "Force (pN)")
        self.master_plot.setLabel("bottom", "Magnet position (mm)")
        self.master_panel.setToolTip("Points: used plateaus, coloured by bead (shape: sample). Faded: above the fit "
                                     "limit. Band: ±1 jackknife standard error of the curve (leave one bead out).")
        self.scale_panel, self.resid_panel = PlotPanel(time_axis=False), PlotPanel(time_axis=False)
        self.scale_plot, self.resid_plot = self.scale_panel.plot, self.resid_panel.plot
        self.scale_title = QLabel()
        secondary(self.scale_title)
        self.scale_panel.bar.insertWidget(0, self.scale_title)
        self.scale_plot.setLabel("left", "Scale factor ŝ")
        self.scale_plot.setLabel("bottom", "(γ*/median)³")
        self.scale_panel.setToolTip("ŝ: the bead's forces divided by the master curve (weighted least squares). "
                                    "(γ*/median)³ is proportional to the bead volume. Line: ŝ = (γ*/median)³.")
        self.resid_plot.setLabel("left", "ln(F / F_master)")
        self.resid_plot.setLabel("bottom", "Magnet position (mm)")
        self.resid_panel.setToolTip("Each point against the master curve. Band: ± the cross-validated new-bead "
                                    "error (RMS of ln(F / F_master) with the curve fitted without that bead).")
        self.master_plot.addLegend(offset=(-10, 5))
        row = QWidget()
        bottom = QHBoxLayout(row)
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.addWidget(self.scale_panel)
        bottom.addWidget(self.resid_panel)
        c.traceLayout.addWidget(self.master_panel, 3)
        c.traceLayout.addWidget(row, 2)
        c.layout().setStretchFactor(c.traceHolder, 3)
        c.layout().setStretchFactor(c.beadTable, 1)

        table = c.beadTable
        table.setColumnCount(len(COLUMNS))
        table.setHorizontalHeaderLabels(COLUMNS)
        table.setSortingEnabled(True)
        for col in range(len(COLUMNS)):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.itemSelectionChanged.connect(self._row_selected)
        clear = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, table.clearSelection)
        clear.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

        params = ui.paramTable
        params.setColumnCount(2)
        params.setHorizontalHeaderLabels(["Value", "± SE"])
        params.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        fit_table_height(params)  # refitted when its rows change (_fill_params)
        shrinkable_list(ui.sampleList)  # the inspector fits the window: the samples list shrinks first
        ui.inspectorLayout.setStretchFactor(ui.sampleGroup, 1)  # spare height goes to the list
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), params, self._copy_params)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)

        ui.addButton.clicked.connect(self.add_sample)
        ui.removeButton.clicked.connect(self.remove_sample)
        delete = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), ui.sampleList, self.remove_sample)
        delete.setContext(Qt.ShortcutContext.WidgetShortcut)
        ui.sampleList.currentRowChanged.connect(lambda _r: self._update_remove())
        ui.exportButton.clicked.connect(self.export)
        ui.statusLabel.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))

        self._refresh_timer = QTimer(self, singleShot=True, interval=300)
        self._refresh_timer.timeout.connect(self.refresh)
        sm.stateChanged.connect(self._state_changed)
        self.refresh()

    def closeEvent(self, event):
        self._run += 1  # running fits stop early
        self.worker_manager.cleanup()
        event.accept()

    # state -------------------------------------------------------------------
    def model(self):
        return self.state_manager.get_state("master_curve_model") or "Double Exponential"

    def method(self):
        return self.state_manager.get_state("master_curve_method") or "HV"

    def force_ub(self):
        return self.state_manager.get_state("master_curve_force_ub")

    def _set_controls(self):
        ui = self.ui
        self._applying = True
        try:
            {"Double Exponential": ui.doubleButton, "Single Exponential": ui.singleButton}[self.model()].setChecked(True)
            {"HV": ui.hvButton, "AV": ui.avButton, "PSD": ui.psdButton}[self.method()].setChecked(True)
            ui.limitSpin.blockSignals(True)
            ui.limitSpin.setValue(self.force_ub() or 0.0)
            ui.limitSpin.blockSignals(False)
        finally:
            self._applying = False

    def _magnetic(self):
        specs = self.state_manager.get_state("bead_specs")
        if specs is None:
            return np.array([], int)
        return np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())

    def _ready(self):
        sm = self.state_manager
        return len(self._magnetic()) and sm.get_state("plateaus") and sm.get_state("bead_pos") is not None

    def _snapshot(self, keys):
        return {k: self.state_manager.get_state(k) for k in keys}

    def apply(self, values):
        """Set master-curve state (undo/redo) and update the page."""
        self._applying = True
        try:
            for key, value in values.items():
                if value is None and key in IMPORT_KEYS[:3]:
                    self.state_manager.delete_state(key)
                else:
                    self.state_manager.set_state(key, value)
        finally:
            self._applying = False
        self._set_controls()
        self._fill_samples()  # at once; the table and plots follow when the refit is done
        if set(values) & set(IMPORT_KEYS) or "master_curve_force_ub" in values:
            self._analyse()
        else:
            self._store_params()
            self._show()

    def _push(self, text, before):
        after = self._snapshot(before)
        self.undo_stack.push(SettingsEdit(self, text, before, after))

    def _model_chosen(self, model):
        if self._applying or model == self.model():
            return
        before = self._snapshot(["master_curve_model"])
        self.state_manager.set_state("master_curve_model", model)
        self._push(f"Master Curve: {model}", before)

    def _method_chosen(self, method):
        if self._applying:
            return
        self.state_manager.set_state("master_curve_method", method)
        self._store_params()
        self._show()

    def _limit_chosen(self):
        if self._applying:
            return
        value = self.ui.limitSpin.value()
        ub = None if value == self.ui.limitSpin.minimum() else value
        if ub == self.force_ub():
            return
        before = self._snapshot(["master_curve_force_ub"])
        self.state_manager.set_state("master_curve_force_ub", ub)
        self._push("Change Fit Limit", before)

    def _state_changed(self, state):
        if not self._applying and state.get("last_modified") in INPUT_KEYS:
            self._refresh_timer.start()

    # background work ---------------------------------------------------------
    def refresh(self):
        """Fit every plateau (background), then build the plateau table and analyse."""
        if not on_screen(self):  # refit when shown (showEvent), not for every change made elsewhere
            self._stale = True
            self._run += 1  # and stop what is still running for older inputs
            return
        self._stale = False
        if not self._ready():
            self._inputs, self.own, self.result = None, None, None
            self._show()
            return
        try:
            measurements = measurements_or_build(self.state_manager, self.worker_manager, self._refresh_timer.start)
        except Exception as error:
            self.ui.statusLabel.setText(f"Could not prepare the fits: {error}")
            return
        if measurements is None:
            self.ui.statusLabel.setText("Preparing the plateaus…")
            return
        key = (id(measurements), tuple(id(m) for m in measurements),
               self.state_manager.get_state("bead_specs")["Include"].to_numpy(bool).tobytes(),
               self.state_manager.get_state("inclusion").tobytes(), id(self.state_manager.get_state("stability")))
        if key == self._inputs:
            return
        self._inputs = key
        self._run += 1
        run = self._run
        self.ui.statusLabel.setText("Fitting the plateaus…")
        self.worker_manager.run_async(
            fits_job, ce.magnetic_beads(measurements), ce.StateSnapshot(self.state_manager),
            lambda: run != self._run,
            on_result=lambda out: run == self._run and out is not None and self._fits_ready(out),
            on_error=lambda msg, _tb: run == self._run and self.ui.statusLabel.setText(f"The fits failed: {msg}"))

    def _fits_ready(self, out):
        self.own, self.checks = out
        self._analyse()

    def _analyse(self):
        if self.own is None:
            self._show()
            return
        self._run += 1
        run = self._run
        self.ui.statusLabel.setText("Fitting the master curve and the leave-one-bead-out refits…")
        ext = self.state_manager.get_state("ext_plateaus")
        self.worker_manager.run_async(
            ce.master_analysis, self.own, None if ext is None else ext.copy(), self.checks, self.force_ub(),
            lambda: run != self._run,
            on_result=lambda out: run == self._run and out is not None and self._analysed(out),
            on_error=lambda msg, _tb: run == self._run and self.ui.statusLabel.setText(
                f"The master-curve fit failed: {msg}"))

    def _analysed(self, out):
        self.result = out
        self._store_params()
        self._show()

    def _store_params(self):
        """The chosen model's parameters, as the export and the sidebar badge expect them."""
        if self.result is not None:
            self.state_manager.set_state("master_curve_model", self.model())
            self.state_manager.set_state("master_curve_params", dict(self.result[self.model()]["fitparams"]))

    # samples -----------------------------------------------------------------
    def add_sample(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Sample", "", "CALISTO Calibration (*.h5)")
        if not paths:
            return
        before = self._snapshot(IMPORT_KEYS)
        failed = []
        for path in paths:
            try:
                ce.load_force_calibration_data(Path(path), self.state_manager)
            except Exception as error:
                failed.append(f"{Path(path).name}: {error}")
        self._push(f"Add {len(paths) - len(failed)} Sample(s)", before)
        if failed:
            self.ui.statusLabel.setText("Could not add " + "; ".join(failed))

    def remove_sample(self):
        item = self.ui.sampleList.currentItem()
        sample = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not sample:
            return
        before = self._snapshot(IMPORT_KEYS)
        ce.remove_force_calibration_sample(self.state_manager, sample)
        self._push(f"Remove Sample {sample}", before)

    def _update_remove(self):
        item = self.ui.sampleList.currentItem()
        self.ui.removeButton.setEnabled(bool(item is not None and item.data(Qt.ItemDataRole.UserRole)))

    def _fill_samples(self):
        lst = self.ui.sampleList
        current = lst.currentItem().data(Qt.ItemDataRole.UserRole) if lst.currentItem() else None
        lst.clear()
        n_own = len(self.own["#Bead_ID"].unique()) if self.own is not None else 0
        lst.addItem(QListWidgetItem(f"{ce.THIS_SESSION} · {n_own} magnetic beads"))
        ext = self.state_manager.get_state("ext_plateaus")
        for sample in ([] if ext is None else list(dict.fromkeys(ext["Sample"]))):
            n = ext.loc[ext["Sample"] == sample, "#Bead_ID"].nunique()
            item = QListWidgetItem(f"{sample} · {n} beads")
            item.setData(Qt.ItemDataRole.UserRole, sample)
            lst.addItem(item)
            if sample == current:
                lst.setCurrentItem(item)
        self._update_remove()

    # export ------------------------------------------------------------------
    def export(self):
        method = self.method()
        if not (self.state_manager.get_state("master_curve_params") or {}).get(method):
            self.ui.statusLabel.setText(f"No {method} master curve to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Calibration", "", "CALISTO Calibration (*.h5)")
        if not path:
            return
        self.ui.exportButton.setEnabled(False)
        self.ui.statusLabel.setText("Exporting…")
        # the state does not change while exporting: the page's inputs are fixed until the job is done
        self.worker_manager.run_async(
            ce.export_calibration, method, path, self.state_manager, self.ui.csvCheck.isChecked(),
            on_result=lambda _out: self._exported(path),
            on_error=lambda msg, _tb: self._exported(None, msg))

    def _exported(self, path, error=None):
        self.ui.exportButton.setEnabled(True)
        if error:
            self.ui.statusLabel.setText(f"Export failed: {error}")
            return
        folder = QUrl.fromLocalFile(str(Path(path).parent)).toString()
        self.ui.statusLabel.setText(f"Exported {Path(path).with_suffix('.h5').name} and .yaml. "
                                    f"<a href=\"{folder}\">Show folder</a>")

    # display -----------------------------------------------------------------
    def _bead_key(self, sample, bead):
        return f"{sample}/{bead}"

    def _symbol(self, sample):
        samples = [ce.THIS_SESSION] + list(dict.fromkeys(self.state_manager.get_state("ext_plateaus")["Sample"])
                                           if self.state_manager.get_state("ext_plateaus") is not None else [])
        return SAMPLE_SYMBOLS[samples.index(sample) % len(SAMPLE_SYMBOLS)] if sample in samples else "o"

    def _show(self):
        c, ui = self.canvas, self.ui
        ready = bool(self._ready())
        c.emptyLabel.setVisible(not ready)
        c.traceHolder.setVisible(ready)
        c.beadTable.setVisible(ready)
        c.tableHeader.setVisible(ready)
        self._fill_samples()
        r = self.result
        res = r[self.model()] if r is not None else None
        method = self.method()
        ui.exportButton.setEnabled(bool(res and method in res["fitparams"]))
        if res is None:
            for plot in (self.master_plot, self.scale_plot, self.resid_plot):
                plot.clear()
            ui.paramTable.setRowCount(0)
            fit_table_height(ui.paramTable)
            ui.resultLabel.setText("")
            if not ready:
                ui.statusLabel.setText("No used magnetic bead yet.")
            return
        self._fill_params(res, method)
        self._fill_table(res, method)
        self._plot()
        used = r["plateaus"][r["plateaus"]["Exclusion"] == ""]
        n_ext = used.loc[used["Sample"] != ce.THIS_SESSION, "Sample"].nunique()
        n_beads = used.groupby("Sample")["#Bead_ID"].nunique()
        own_beads = int(n_beads.get(ce.THIS_SESSION, 0))
        text = f"{own_beads} beads of this session"
        if n_ext:
            text += f" + {n_ext} imported sample{'s' if n_ext > 1 else ''} ({int(n_beads.sum()) - own_beads} beads)"
        if not str(ui.statusLabel.text()).startswith("Exported"):
            ui.statusLabel.setText(text + f" · {self.model().lower()}, {method}")

    def _row(self, res, method):
        rows = res["params"]
        if not len(rows) or method not in set(rows["Method"]):
            return None
        return rows[rows["Method"] == method].iloc[0]

    def _fill_params(self, res, method):
        ui, loc = self.ui, QLocale()
        names = MODELS[self.model()]
        row = self._row(res, method)
        values = res["fitparams"].get(method)
        ui.paramTable.setRowCount(len(names) + 1)
        fit_table_height(ui.paramTable)
        ui.paramTable.setVerticalHeaderLabels(list(names) + ["AICc"])
        digits = (2, 3, 3, 3)
        for k, name in enumerate(names):
            v = values[k] if values else np.nan
            se = row[f"{PARAM_KEYS[k]}_Jackknife_SE"] if row is not None else np.nan
            self._cell(k, 0, loc.toString(float(v), "f", digits[k]) if np.isfinite(v) else "—")
            self._cell(k, 1, loc.toString(float(se), "f", digits[k]) if np.isfinite(se) else "needs 3 beads")
        aicc = values[-1] if values else np.nan
        self._cell(len(names), 0, loc.toString(float(aicc), "g", 4) if np.isfinite(aicc) else "—")
        self._cell(len(names), 1, "")
        lines = []
        if row is not None:
            cv = float(row["CV_RMS_Log_Ratio"])
            lines.append(f"New bead error: ±{loc.toString(100 * (np.exp(cv) - 1), 'f', 0)} % "
                         f"(cross-validated RMS of ln F over {int(row['N_Beads'])} beads, {int(row['N_Points'])} points)")
            diff = res["curves"].get(f"F_{method}_Unfiltered_Rel_Diff")
            if diff is not None:
                n_unf = int(row["N_Points_Unfiltered"]) - int(row["N_Points"])
                lines.append("No plateau rejected by the noise test." if n_unf <= 0 else
                             f"With the {n_unf} noise-rejected plateaus added, the curve changes by up to "
                             f"{loc.toString(100 * float(np.nanmax(np.abs(diff))), 'f', 1)} %.")
        elif values:
            lines.append("Fewer than 3 beads: no jackknife or new-bead error.")
        else:
            lines.append(f"No {method} fit: too few usable points.")
        ui.resultLabel.setText("\n".join(lines))

    def _cell(self, r, c, text):
        item = self.ui.paramTable.item(r, c)
        if item is None:
            item = QTableWidgetItem()
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.ui.paramTable.setItem(r, c, item)
        item.setText(text)

    def _copy_params(self):
        t = self.ui.paramTable
        lines = ["\t".join(["Parameter", "Value", "SE"])]
        for r in range(t.rowCount()):
            lines.append("\t".join([t.verticalHeaderItem(r).text()] +
                                   [t.item(r, c).text() if t.item(r, c) else "" for c in range(2)]))
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _fill_table(self, res, method):
        table, loc, pal = self.canvas.beadTable, QLocale(), QPalette()
        scales = res["scales"].set_index("#Bead_ID") if len(res["scales"]) else pd.DataFrame()
        loo = res["beads"]
        loo = loo[loo["Method"] == method].set_index("#Bead_ID") if len(loo) else pd.DataFrame()
        used = self.result["plateaus"]
        used = used[used["Exclusion"] == ""]
        beads = list(dict.fromkeys(zip(used["Sample"], used["#Bead_ID"])))
        table.setSortingEnabled(False)
        table.blockSignals(True)
        table.setRowCount(len(beads))
        num = lambda v, d: loc.toString(float(v), "f", d) if v is not None and np.isfinite(v) else "—"
        for row, (sample, bead) in enumerate(beads):
            own = sample == ce.THIS_SESSION
            s = scales.loc[bead] if own and bead in scales.index else None
            key = self._bead_key(sample, bead)
            l = loo.loc[key] if key in loo.index else None
            vol = s[f"Rel_Volume_{method}"] if s is not None and f"Rel_Volume_{method}" in s else np.nan
            check = self.checks.get(bead) if own and self.checks else None
            n = s[f"N_{method}"] if s is not None and f"N_{method}" in s else (l["N"] if l is not None else np.nan)
            values = [sample, num(s[f"Scale_{method}"] if s is not None else None, 3),
                      num(s[f"Scale_Error_{method}"] if s is not None else None, 3),
                      num(s[f"Reduced_Chi2_{method}"] if s is not None else None, 2),
                      num(n, 0), num(np.cbrt(vol) if np.isfinite(vol) else np.nan, 3),
                      num(l["RMS_Log_Ratio"] if l is not None else None, 3),
                      ("✓" if check["passed"] else "✕") if check else "—"]
            pixmap = QPixmap(10, 10)
            pixmap.fill(bead_colour(int(bead), pal))
            table.setVerticalHeaderItem(row, QTableWidgetItem(QIcon(pixmap), f"Bead {int(bead) + 1}"))
            for col, text in enumerate(values):
                item = QTableWidgetItem()
                try:  # numbers sort as numbers
                    item.setData(Qt.ItemDataRole.EditRole, float(text.replace(",", ".")) if col not in (SAMPLE, GAMMA)
                                 and text != "—" else text)
                except ValueError:
                    item.setData(Qt.ItemDataRole.EditRole, text)
                item.setText(text)
                item.setData(Qt.ItemDataRole.UserRole, (sample, int(bead)))
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if col not in (SAMPLE, GAMMA):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if col == GAMMA and check:
                    item.setToolTip(", ".join(f"{m} {r['share']:.0%}" if "share" in r else m
                                              for m, r in check["methods"].items()))
                table.setItem(row, col, item)
            if (sample, int(bead)) == self.selected:
                table.selectRow(row)
        table.blockSignals(False)
        table.setSortingEnabled(True)

    def _row_selected(self):
        items = self.canvas.beadTable.selectedItems()
        self.selected = items[0].data(Qt.ItemDataRole.UserRole) if items else None
        self._plot()

    def _plot(self):
        r = self.result
        for plot in (self.master_plot, self.scale_plot, self.resid_plot):
            plot.clear()
            legend = plot.getPlotItem().legend
            if legend is not None:
                legend.clear()
        if r is None:
            return
        model, method = self.model(), self.method()
        res, pal, ub = r[model], QPalette(), self.force_ub()
        text = pal.color(QPalette.ColorRole.Text)
        faded = pal.color(QPalette.ColorRole.PlaceholderText)
        df = r["plateaus"]
        used = df[(df["Exclusion"] == "") & (df[f"Force_{method}"] > 0)]
        params = res["fitparams"].get(method)
        curve = ce.master_curve(model, params) if params else None
        sel = self.selected

        # master curve: points by bead (shape = sample), the fit, the jackknife band, the unfiltered fit
        for (sample, bead), pts in used.groupby(["Sample", "#Bead_ID"], sort=False):
            colour = QColor(bead_colour(int(bead), pal))
            x, f, err = (pts["Magnet_Position"].to_numpy(float), pts[f"Force_{method}"].to_numpy(float),
                         pts[f"Force_Error_{method}"].to_numpy(float))
            fitted = np.ones(len(f), bool) if ub is None else f < ub
            mine = sel == (sample, int(bead))
            size = 10 if mine else 7
            if sel is not None and not mine:
                colour.setAlphaF(0.35)
            for mask, alpha in ((fitted, 1.0), (~fitted, 0.3)):
                if not mask.any():
                    continue
                c = QColor(colour)
                c.setAlphaF(c.alphaF() * alpha)
                bars = LogErrorBarItem(x=x[mask], y=f[mask], top=np.nan_to_num(err[mask]),
                                       bottom=np.nan_to_num(err[mask]), beam=0, pen=pg.mkPen(c, width=1))
                self.master_plot.addItem(bars)
                bars.setLogMode(False, True)
                item = self.master_plot.plot(x[mask], f[mask], pen=None, symbol=self._symbol(sample),
                                             symbolSize=size, symbolPen=pg.mkPen(text if mine else c, width=1),
                                             symbolBrush=c)
                if sample == ce.THIS_SESSION and "Plateau" in pts:  # imported samples have no traces here
                    plateau = pts["Plateau"].to_numpy(int)[mask] - 1
                    item.sigPointsClicked.connect(
                        lambda _i, points, _e, b=int(bead), p=plateau, xs=x[mask]: len(points) and self.inspect.emit(
                            b, int(p[int(np.nanargmin(np.abs(xs - points[0].pos().x())))])))
        if self.ui.unfilteredCheck.isChecked():  # the points the unfiltered curve adds: ✕ in bead colour
            rejected = df[(df["Exclusion"] == "noise") & (df[f"Force_{method}"] > 0)]
            for (sample, bead), pts in rejected.groupby(["Sample", "#Bead_ID"], sort=False):
                c = QColor(bead_colour(int(bead), pal))
                self.master_plot.plot(pts["Magnet_Position"].to_numpy(float), pts[f"Force_{method}"].to_numpy(float),
                                      pen=None, symbol="x", symbolSize=9, symbolPen=pg.mkPen(c, width=2),
                                      symbolBrush=c)
            if len(rejected):
                self.master_plot.plot([], [], pen=None, symbol="x", symbolSize=9, symbolPen=pg.mkPen(text, width=2),
                                      name="Rejected by the noise test")
        curves = res["curves"]
        if curve is not None:
            grid = (curves["Magnet_Position"].to_numpy(float) if len(curves)
                    else np.linspace(used["Magnet_Position"].min(), used["Magnet_Position"].max(), 50))
            fit_x = used["Magnet_Position"].to_numpy(float)
            if ub is not None:
                fit_x = fit_x[used[f"Force_{method}"].to_numpy(float) < ub]
            # only where there are fitted points: the engine's grid also spans plateaus with F <= 0
            inside = (grid >= fit_x.min()) & (grid <= fit_x.max()) if len(fit_x) else np.ones(len(grid), bool)
            se = curves.get(f"F_{method}_Jackknife_SE")
            fine = np.linspace(grid[inside].min(), grid[inside].max(), 400) if inside.any() else grid
            if se is not None:  # the engine's grid is coarse: SE interpolated, the curve itself exact
                se = np.interp(fine, grid, se.to_numpy(float))
            diff = curves.get(f"F_{method}_Unfiltered_Rel_Diff")
            if diff is not None:
                diff = np.interp(fine, grid, np.broadcast_to(np.asarray(diff, float), grid.shape))
            grid = fine
            y = curve(grid)
            if se is not None:
                band = QColor(text)
                band.setAlphaF(0.18)
                lo = pg.PlotDataItem(grid, np.log10(np.clip(y - se, 1e-6, None)))
                hi = pg.PlotDataItem(grid, np.log10(y + se))
                fill = pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(band))
                self.master_plot.addItem(fill)  # added in log10 units: FillBetweenItem does not follow log mode
            self.master_plot.plot(grid, y, pen=pg.mkPen(text, width=EMPHASIS_WIDTH), name=f"{method} master curve")
            if self.ui.unfilteredCheck.isChecked() and diff is not None:
                # accent colour, on top: the two curves often differ by < 1 %, which a same-coloured
                # dashed line under the master curve hid completely
                worst = float(np.nanmax(np.abs(diff))) if np.size(diff) else 0.0
                label = ("Unfiltered: no noise-rejected plateau" if worst == 0 else
                         f"Unfiltered (differs by up to {QLocale().toString(100 * worst, 'f', 1)} %)")
                unf = self.master_plot.plot(grid, y * (1 + diff), name=label, pen=pg.mkPen(
                    QPalette().color(QPalette.ColorRole.Accent), width=LINE_WIDTH, style=Qt.PenStyle.DashLine))
                unf.setZValue(10)
        samples = list(dict.fromkeys(used["Sample"]))
        if len(samples) > 1:
            for sample in samples:  # legend for the shapes only; bead colours are in the table
                self.master_plot.plot([], [], pen=None, symbol=self._symbol(sample), symbolSize=8,
                                      symbolPen=pg.mkPen(text), symbolBrush=pg.mkBrush(faded), name=sample)
        row = self._row(res, method)
        self.master_title.setText(f"{model}, {method}" + ("" if row is None else
                                  f" · {int(row['N_Points'])} points, {int(row['N_Beads'])} beads · "
                                  f"band ±1 SE (jackknife)"))

        # scale factor against relative bead volume (this session's beads)
        sc = res["scales"]
        r_text = ""
        if len(sc) and f"Scale_{method}" in sc:
            vol, s, u = (sc[f"Rel_Volume_{method}"].to_numpy(float), sc[f"Scale_{method}"].to_numpy(float),
                         sc[f"Scale_Error_{method}"].to_numpy(float))
            ok = np.isfinite(vol) & np.isfinite(s)
            if ok.any():
                lim = np.array([min(vol[ok].min(), s[ok].min()), max(vol[ok].max(), s[ok].max())])
                self.scale_plot.plot(lim, lim, pen=pg.mkPen(faded, width=LINE_WIDTH, style=Qt.PenStyle.DashLine))
                self.scale_plot.addItem(pg.ErrorBarItem(x=vol[ok], y=s[ok], top=u[ok], bottom=u[ok], beam=0,
                                                        pen=pg.mkPen(text, width=1)))
                brushes = [bead_colour(int(b), pal) for b in sc["#Bead_ID"].to_numpy()[ok]]
                pens = [pg.mkPen(text, width=2) if sel == (ce.THIS_SESSION, int(b)) else pg.mkPen(None)
                        for b in sc["#Bead_ID"].to_numpy()[ok]]
                self.scale_plot.plot(vol[ok], s[ok], pen=None, symbol="o", symbolSize=9,
                                     symbolBrush=brushes, symbolPen=pens)
            rp = res["pearson"].get(method, np.nan)
            r_text = f"Pearson r = {QLocale().toString(rp, 'f', 2)}" if np.isfinite(rp) else "Pearson r: needs 3 beads"
        self.scale_title.setText(r_text)

        # residuals with the cross-validated new-bead error
        if curve is not None:
            if row is not None:
                cv = float(row["CV_RMS_Log_Ratio"])
                band = QColor(text)
                band.setAlphaF(0.12)
                region = pg.LinearRegionItem(values=(-cv, cv), orientation="horizontal", movable=False,
                                             brush=pg.mkBrush(band), pen=pg.mkPen(None))
                self.resid_plot.addItem(region)
            self.resid_plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(faded, width=1)))
            for (sample, bead), pts in used.groupby(["Sample", "#Bead_ID"], sort=False):
                x = pts["Magnet_Position"].to_numpy(float)
                lr = np.log(pts[f"Force_{method}"].to_numpy(float) / curve(x))
                colour = QColor(bead_colour(int(bead), pal))
                mine = sel == (sample, int(bead))
                if sel is not None and not mine:
                    colour.setAlphaF(0.35)
                self.resid_plot.plot(x, lr, pen=None, symbol=self._symbol(sample), symbolSize=9 if mine else 6,
                                     symbolPen=pg.mkPen(text if mine else colour, width=1),
                                     symbolBrush=colour)

    def showEvent(self, event):
        super().showEvent(event)
        if getattr(self, "_stale", False):
            self._refresh_timer.start()

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "result"):
            self._plot()  # point and curve colours are taken from the palette when drawn
        super().changeEvent(event)
