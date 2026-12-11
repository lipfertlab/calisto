# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
from PySide6.QtWidgets import (
    QLabel,
    QComboBox,
    QPushButton,
    QWidget,
    QGridLayout,
    QGroupBox,
    QRadioButton,
    QApplication,
)
from PySide6.QtCore import Qt, Slot

import pyqtgraph as pyg
import numpy as np

from pathlib import Path
from itertools import cycle
import sys


from .pages.common import PalettePlot
from .plotstyle import EMPHASIS_WIDTH, LINE_WIDTH
from ..engines.engine import BeadType, TestResult

from ..engines import calibration_engine as engine
from ..engines.fit_engine import fit_wlc_multiplicative, fit_double_exp_multiplicative
from .worker import WorkerManager
from .plotitems import LogErrorBarItem

checkmark = "\u2713"
crossmark = "\u2717"

pyg.setConfigOption("background", "w")
pyg.setConfigOption("foreground", "k")


class CalibrationPlotterWindow(QWidget):
    def __init__(self, parent, state_manager):
        super().__init__()
        self.parent = parent
        self.state_manager = state_manager
        if parent is not None:
            self.state_manager.stateChanged.connect(parent.on_state_changed)

        # Initialize worker manager for async operations
        self.worker_manager = WorkerManager(self)

        # Cache for measurements (prepared once, used for all beads)
        self.measurements = None
        self.measurements_ready = False

        self.layout = QGridLayout()
        self.setLayout(self.layout)

        self.fcplotter = self.create_fcplotter()
        self.layout.addWidget(self.fcplotter, 0, 0, 21, 21)

        self.wlcplotter = self.create_wlcplotter()
        self.layout.addWidget(self.wlcplotter, 0, 21, 13, 13)

        self.control_group = self.create_controls()
        self.layout.addWidget(self.control_group, 13, 21, 8, 13)

        # Prepare measurements asynchronously when window is created
        self._prepare_measurements()

    def create_fcplotter(self):
        plotter = PalettePlot(time_axis=False)
        plotter.setLabel("bottom", "Magnet Position (mm)")
        plotter.setLabel("left", "Force (pN)")
        plotter.showGrid(x=True, y=True)
        plotter.setMouseEnabled(x=True, y=True)

        return plotter

    def create_wlcplotter(self):
        plotter = PalettePlot(time_axis=False)
        plotter.setLabel("bottom", "Extension (nm)")
        plotter.setLabel("left", "Force (pN)")
        plotter.showGrid(x=True, y=True)
        plotter.setMouseEnabled(x=True, y=True)

        return plotter

    def create_controls(self):
        control_group = QGroupBox("Controls")
        control_layout = QGridLayout()
        control_group.setLayout(control_layout)

        bead_label = QLabel("Viewing Magnetic Bead ")
        control_layout.addWidget(bead_label, 0, 0, 1, 2)

        self.bead_combo = QComboBox()
        magbeads = self.get_magnetic_beads()
        self.bead_combo.addItems(magbeads)
        control_layout.addWidget(self.bead_combo, 0, 1)
        self.bead_combo.currentIndexChanged.connect(self.bead_id_changed)

        self.include_radiobutton = QRadioButton("Include in the calibration")
        self.include_radiobutton.clicked.connect(self.include_bead)
        control_layout.addWidget(self.include_radiobutton, 1, 0)

        self.exclude_radiobutton = QRadioButton("Exclude from the calibration")
        self.exclude_radiobutton.clicked.connect(self.exclude_bead)
        control_layout.addWidget(self.exclude_radiobutton, 1, 1)

        self.previous_button = QPushButton("Previous")
        control_layout.addWidget(self.previous_button, 2, 0)
        self.previous_button.clicked.connect(self.previous_bead)
        self.previous_button.setEnabled(False)

        self.next_button = QPushButton("Next")
        control_layout.addWidget(self.next_button, 2, 1)
        self.next_button.clicked.connect(self.next_bead)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        control_layout.addWidget(self.status_label, 3, 0, 1, 2)

        # Don't plot immediately - wait for measurements to be ready

        return control_group

    def include_bead(self):
        bead_id = int(self.bead_combo.currentText())
        bead_specs = self.state_manager.get_state("bead_specs")
        bead_specs.loc[bead_id, "Include"] = True
        bead_specs.loc[bead_id, "Test Result"] = TestResult.INCLUDED_BY_USER_CALIBRATION
        self.state_manager.set_state("bead_specs", bead_specs)

    def exclude_bead(self):
        bead_id = int(self.bead_combo.currentText())
        bead_specs = self.state_manager.get_state("bead_specs")
        bead_specs.loc[bead_id, "Include"] = False
        bead_specs.loc[bead_id, "Test Result"] = TestResult.EXCLUDED_BY_USER_CALIBRATION
        self.state_manager.set_state("bead_specs", bead_specs)

    def get_magnetic_beads(self):
        bead_specs = self.state_manager.get_state("bead_specs")
        magbeads = []
        for i in range(len(bead_specs)):
            if bead_specs.iloc[i, 0] == BeadType.MAGNETIC:
                magbeads.append(str(i))
        return np.array(magbeads)

    def bead_id_changed(self):
        # Guard: Check if there are any beads to plot
        if self.bead_combo.count() == 0:
            return

        # Guard: Check if measurements are ready
        if not self.measurements_ready:
            return

        bead_id = int(self.bead_combo.currentText())
        bead_specs = self.state_manager.get_state("bead_specs")
        include = bead_specs.loc[bead_id, "Include"]
        if include:
            self.include_radiobutton.setChecked(True)
            self.exclude_radiobutton.setChecked(False)
        else:
            self.include_radiobutton.setChecked(False)
            self.exclude_radiobutton.setChecked(True)

        if self.bead_combo.currentIndex() == 0:
            self.previous_button.setEnabled(False)
        else:
            self.previous_button.setEnabled(True)
        if self.bead_combo.currentIndex() == self.bead_combo.count() - 1:
            self.next_button.setEnabled(False)
        else:
            self.next_button.setEnabled(True)

        # Plot the current bead
        self.plot_bead(bead_id)

    def _prepare_measurements(self):
        """Prepare measurements when window is created.

        Note: This is done synchronously in the main thread because
        prepare_multibeadmeasurement needs access to state_manager (a Qt object).
        This only happens once at window creation, so the brief delay is acceptable.
        The per-bead plotting operations run asynchronously.
        """
        try:
            self.measurements = engine.prepare_multibeadmeasurement(self.state_manager)
            self.measurements_ready = True

            # Now plot the first bead if we have any
            if self.bead_combo.count() > 0:
                self.bead_id_changed()
        except Exception as e:
            self.status_label.setText(f"Could not prepare the measurements: {e}")

    def plot_bead(self, bead_id):
        """Plot bead data asynchronously to avoid blocking the GUI."""
        # Guard: Check if measurements are ready
        if not self.measurements_ready or self.measurements is None:
            return

        # Extract ALL data from state_manager and measurements in main thread
        # (Qt objects and complex objects are not thread-safe!)
        try:
            # Refresh dependencies before reusing results from an earlier plot.
            if hasattr(self.state_manager, "_measurement_inputs"):
                self.measurements = engine.prepare_multibeadmeasurement(self.state_manager)
            self._pending_beads = []
            include = self.state_manager.get_state("inclusion").copy()
            temp = self.state_manager.get_state("temperature")

            # Extract all needed data from measurements in main thread
            measurement_data = []
            for pid, m in enumerate(self.measurements):
                if not include[bead_id, pid]:
                    continue

                # Independent result caches; force computation only reads traces.
                measurement_data.append((m.mag_pos, m[bead_id].copy()))
                self._pending_beads.append((m, getattr(m, "revision", 0), bead_id))
        except Exception as e:
            self.status_label.setText(f"Could not prepare this bead: {e}")
            return

        # Disable controls while computing
        self.set_controls_enabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        # Run computation in background thread with pure Python/NumPy data only
        self.worker_manager.run_async(
            self._compute_plot_data,
            measurement_data,
            temp,
            on_result=self._update_plots,
            on_error=self._handle_plot_error,
            on_finished=self._finish_plot_computation,
        )

    @Slot()
    def _finish_plot_computation(self):
        QApplication.restoreOverrideCursor()
        self.set_controls_enabled(True)

    def _compute_plot_data(self, measurement_data, temp):
        """Compute all data needed for plotting (runs in worker thread)."""
        colors = {"PSD": "b", "AV": "g", "HV": "r"}
        fullmagpos, extensions, fullforces, failures = engine.bead_force_curve(measurement_data)

        plot_data, notes = {}, []
        for method in engine.FORCE_METHODS:
            forces = fullforces[method]
            usable = engine.usable_force_points(forces)
            nonpositive = int((np.isfinite(forces[:, 0]) & (forces[:, 0] <= 0)).sum())
            if nonpositive:
                notes.append(f"{method}: {nonpositive} point(s) with F ≤ 0 left out of the fits")
            dexp = wlc = None
            if usable.sum() >= 4:
                try:
                    fit = fit_double_exp_multiplicative(fullmagpos[usable], forces[usable, 0])
                    x = np.linspace(fullmagpos[usable].min(), fullmagpos[usable].max(), 300)
                    dexp = {"x": x, "y": engine.two_term_exp(x, fit["Fmax"], fit["tau_fast"], fit["tau_slow"], fit["c"]),
                            "fmax": round(fit["Fmax"], 3), "l1": round(fit["tau_fast"], 3), "l2": round(fit["tau_slow"], 3)}
                except Exception as e:
                    notes.append(f"{method}: double-exponential fit failed ({e})")
                try:
                    Lp, Lc = fit_wlc_multiplicative(extensions[usable], forces[usable, 0], temp)
                    x = np.linspace(extensions[usable].min(), extensions[usable].max(), 300)
                    y = engine.wlcfunc(x, Lp, Lc, temp)
                    keep = (y < forces[usable, 0].max()) & (x < Lc)
                    wlc = {"x": x[keep], "y": y[keep], "Lp": round(Lp, 2), "Lc": round(Lc, 2)}
                except Exception as e:
                    notes.append(f"{method}: WLC fit failed ({e})")
            elif len(forces):
                notes.append(f"{method}: only {int(usable.sum())} usable point(s), no fit")
            plot_data[method] = {"forces": forces, "dexp_fit": dexp, "wlc_fit": wlc}

        notes += [f"{method} fit failed at {mp:g} mm: {msg}" for mp, method, msg in failures]
        return {
            "fullmagpos": fullmagpos,
            "extensions": extensions,
            "plot_data": plot_data,
            "colors": colors,
            "has_data": len(measurement_data) > 0,
            "notes": notes,
            "computed_beads": [bead for _, bead in measurement_data],
        }

    @Slot(object)
    def _update_plots(self, result):
        """Update plots with computed data (runs in GUI thread)."""
        # Publish independent completed caches on the GUI thread only.
        for (measurement, revision, bid), bead in zip(self._pending_beads, result.get("computed_beads", [])):
            if getattr(measurement, "revision", 0) == revision:
                measurement.bead[bid] = bead.copy()
        # Clear plots first
        self.fcplotter.clear()
        self.wlcplotter.clear()

        notes = result.get("notes", [])
        if not result.get("has_data", True):
            notes = ["No included plateau for this bead."] + notes
        self.status_label.setText("\n".join(notes))
        if not result.get("has_data", True):
            return

        fullmagpos = result["fullmagpos"]
        extensions = result["extensions"]
        plot_data = result["plot_data"]
        colors = result["colors"]

        for method in ["PSD", "AV", "HV"]:
            data = plot_data[method]
            forces = data["forces"]

            # Plot force-magpos
            errorbar = LogErrorBarItem(
                x=fullmagpos,
                y=forces[:, 0],
                top=forces[:, 1],
                bottom=forces[:, 1],
                beam=0.1,
                pen=pyg.mkPen(color=colors[method], width=EMPHASIS_WIDTH),
            )
            self.fcplotter.plot(
                fullmagpos,
                forces[:, 0],
                symbol="o",
                pen=None,
                symbolPen=pyg.mkPen(color=colors[method], width=LINE_WIDTH),
                symbolBrush=pyg.mkBrush(color=colors[method]),
                name=method,
            )
            self.fcplotter.addItem(errorbar)

            # Plot double exp fit
            dexp = data["dexp_fit"]
            if dexp is not None:
                self.fcplotter.plot(
                    dexp["x"],
                    dexp["y"],
                    pen=pyg.mkPen(color=colors[method], width=LINE_WIDTH),
                    name=f"{method} fit: F<sub>max</sub>={dexp['fmax']} pN,\n     l<sub>1</sub>={dexp['l1']} mm\n     l<sub>2</sub>={dexp['l2']} mm",
                )

            # Plot force-extension
            self.wlcplotter.plot(
                extensions,
                forces[:, 0],
                symbol="o",
                pen=None,
                symbolPen=pyg.mkPen(color=colors[method], width=LINE_WIDTH),
                symbolBrush=pyg.mkBrush(color=colors[method]),
                name=method,
            )
            errorbar2 = LogErrorBarItem(
                x=extensions,
                y=forces[:, 0],
                top=forces[:, 1],
                bottom=forces[:, 1],
                beam=0.1,
                pen=pyg.mkPen(color=colors[method], width=EMPHASIS_WIDTH),
            )
            self.wlcplotter.addItem(errorbar2)

            # Plot WLC fit if available
            wlc = data["wlc_fit"]
            if wlc is not None:
                self.wlcplotter.plot(
                    wlc["x"],
                    wlc["y"],
                    pen=pyg.mkPen(color=colors[method], width=LINE_WIDTH),
                    name=f"{method} fit: L<sub>p</sub>={wlc['Lp']} nm, L<sub>c</sub>={wlc['Lc']} nm",
                )

        self.fcplotter.addLegend()
        self.wlcplotter.addLegend()

    @Slot(str, str)
    def _handle_plot_error(self, error_msg, traceback):
        """Handle errors from plotting computation."""
        self.status_label.setText(f"Could not compute forces for this bead: {error_msg}")

    def set_controls_enabled(self, enabled):
        """Enable or disable controls during computation."""
        self.bead_combo.setEnabled(enabled)
        self.include_radiobutton.setEnabled(enabled)
        self.exclude_radiobutton.setEnabled(enabled)
        self.previous_button.setEnabled(enabled and self.bead_combo.currentIndex() > 0)
        self.next_button.setEnabled(
            enabled and self.bead_combo.currentIndex() < self.bead_combo.count() - 1
        )

    def previous_bead(self):
        self.bead_combo.setCurrentIndex(self.bead_combo.currentIndex() - 1)

    def next_bead(self):
        self.bead_combo.setCurrentIndex(self.bead_combo.currentIndex() + 1)
