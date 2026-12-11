# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
from PySide6.QtWidgets import (
    QLabel,
    QComboBox,
    QPushButton,
    QWidget,
    QGridLayout,
    QGroupBox,
    QTableWidget,
    QTableWidgetItem,
    QApplication,
    QMessageBox,
)
from PySide6.QtCore import Qt
import pyqtgraph as pyg
import numpy as np

from .pages.common import PalettePlot
from .plotstyle import EMPHASIS_WIDTH, LINE_WIDTH
from PySide6.QtGui import QPalette
from ..engines.engine import BeadType
from ..engines import noisestability_engine as engine
from .worker import WorkerManager

pyg.setConfigOption("background", "w")
pyg.setConfigOption("foreground", "k")


class NoiseStabilityWindow(QWidget):
    """Stable-regions table: rows = magnetic beads, columns = magnet steps.

    Table rows are indexed by `rid`; state "inclusion" (all beads) by bead id
    `bid = magnetic_idx[rid]`; state "stability" by `rid`.
    Clicking a cell only selects it for viewing; the check box decides inclusion.
    """

    def __init__(self, parent, state_manager):
        super().__init__()
        self.parent = parent
        self.state_manager = state_manager
        if parent is not None:
            self.state_manager.stateChanged.connect(parent.on_state_changed)
        axis = self.state_manager.get_state("axis")

        self.worker_manager = WorkerManager(self)

        self.layout = QGridLayout()
        self.setLayout(self.layout)

        self.bead_table = self.create_plateau_table()
        self.bead_table.resizeColumnsToContents()
        self.layout.addWidget(self.bead_table, 0, 0, 21, 21)

        self.plotter = self.create_plotter(axis)
        self.layout.addWidget(self.plotter, 0, 21, 13, 13)

        self.plot_control_group = self.create_plot_controls()
        self.layout.addWidget(self.plot_control_group, 13, 21, 3, 13)

        self.identify_control_group = self.create_identify_controls()
        self.layout.addWidget(self.identify_control_group, 16, 21, 5, 13)

        self.show_stability(self.state_manager.get_state("stability"))
        if len(self.magnetic_idx) and self.bead_table.columnCount():
            self.bead_table.setCurrentCell(0, 0)  # plot right away

    def create_plotter(self, axis):
        axlabel = ["X", "Y", "Z"]
        plotter = PalettePlot(time_axis=True)
        plotter.setLabel("bottom", "Time (s)")
        plotter.setLabel("left", axlabel[axis] + " Position (nm)")
        plotter.showGrid(x=True, y=True)
        plotter.setMouseEnabled(x=True, y=True)
        return plotter

    def create_plateau_table(self):
        include = self.state_manager.get_state("inclusion")
        bead_specs = self.state_manager.get_state("bead_specs")
        plateaus = self.state_manager.get_state("plateaus")
        mag_pos = self.state_manager.get_state("mag_pos")

        self.magnetic_idx = np.flatnonzero((bead_specs["Type"] == BeadType.MAGNETIC).to_numpy())

        table = QTableWidget(len(self.magnetic_idx), include.shape[1])
        table.setVerticalHeaderLabels([f"Bead {bid}" for bid in self.magnetic_idx])
        table.setHorizontalHeaderLabels(
            [f"Step {pid}\n{np.mean(mag_pos[pl]):.2f} mm" for pid, pl in enumerate(plateaus)]
        )
        table.setToolTip("Rows: magnetic beads. Columns: magnet steps (magnet position).\n"
                         "Click a cell to view the trace; tick the box to include the plateau.")
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setEditTriggers(QTableWidget.NoEditTriggers)

        for rid, bid in enumerate(self.magnetic_idx):
            for pid in range(table.columnCount()):
                item = QTableWidgetItem()
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if include[bid, pid] else Qt.Unchecked)
                table.setItem(rid, pid, item)

        table.itemChanged.connect(self.item_changed)
        table.currentCellChanged.connect(self.current_cell_changed)
        return table

    def item_changed(self, item):
        bid = self.magnetic_idx[item.row()]
        engine.table_cell_changed(bid, item.column(), item.checkState() == Qt.Checked, self.state_manager)
        self.update_count()

    def current_cell_changed(self, row, column, *_):
        if row < 0 or column < 0:
            return
        for combo, index in ((self.bead_combo, row), (self.plateau_combo, column)):
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self.refresh_plot()

    def create_plot_controls(self):
        control_group = QGroupBox("Plot")
        control_layout = QGridLayout()
        control_group.setLayout(control_layout)

        control_layout.addWidget(QLabel("Bead:"), 0, 0)
        self.bead_combo = QComboBox()
        self.bead_combo.addItems([str(i) for i in self.magnetic_idx])
        control_layout.addWidget(self.bead_combo, 0, 1)
        self.bead_combo.currentIndexChanged.connect(self.combo_changed)

        control_layout.addWidget(QLabel("Magnet step:"), 0, 2)
        self.plateau_combo = QComboBox()
        self.plateau_combo.addItems([str(i) for i in range(self.bead_table.columnCount())])
        control_layout.addWidget(self.plateau_combo, 0, 3)
        self.plateau_combo.currentIndexChanged.connect(self.combo_changed)

        return control_group

    def combo_changed(self):
        rid, pid = self.bead_combo.currentIndex(), self.plateau_combo.currentIndex()
        if rid >= 0 and pid >= 0:
            self.bead_table.setCurrentCell(rid, pid)  # -> current_cell_changed -> refresh_plot

    def create_identify_controls(self):
        control_group = QGroupBox("Identify Stable Regions")
        control_layout = QGridLayout()
        control_group.setLayout(control_layout)

        control_layout.addWidget(QLabel("Method:"), 0, 0)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Hadamard Variance (HV)", "Allan Variance (AV)"])
        control_layout.addWidget(self.method_combo, 0, 1, 1, 2)

        self.identify_button = QPushButton("Identify")
        control_layout.addWidget(self.identify_button, 1, 0, 1, 2)
        self.identify_button.clicked.connect(self.identify_clicked)

        self.select_all_button = QPushButton("Select All")
        control_layout.addWidget(self.select_all_button, 1, 2, 1, 1)
        self.select_all_button.clicked.connect(self.select_all_clicked)

        control_layout.addWidget(QLabel("Included plateaus:"), 2, 0, 1, 2)
        self.stable_regions = QLabel("")
        control_layout.addWidget(self.stable_regions, 2, 2, 1, 1)
        self.update_count()

        return control_group

    def update_count(self):
        include = self.state_manager.get_state("inclusion")[self.magnetic_idx]
        self.stable_regions.setText(f"{int(include.sum())} / {include.size}")

    def refresh_plot(self):
        rid, pid = self.bead_combo.currentIndex(), self.plateau_combo.currentIndex()
        if rid < 0 or pid < 0:
            return
        bid = self.magnetic_idx[rid]

        axis = self.state_manager.get_state("axis")
        pl = self.state_manager.get_state("plateaus")[pid]
        bead_pos = self.state_manager.get_state("bead_pos")[pl, :, axis]
        time = self.state_manager.get_state("time")[pl]

        bead_specs = self.state_manager.get_state("bead_specs")
        refmask = ((bead_specs["Type"] == BeadType.REFERENCE) & bead_specs["Include"]).to_numpy()
        reftrace = bead_pos[:, refmask].mean(axis=1) if refmask.any() else 0.0
        trace = bead_pos[:, bid] - reftrace

        self.plotter.clear()
        self.plotter.addLegend(labelTextSize="12pt").clear()
        self.plotter.plot(time, trace, pen=pyg.mkPen(QPalette().color(QPalette.ColorRole.Text), width=LINE_WIDTH), name=self.cell_summary(rid, pid))
        self.plotter.setRange(xRange=[time[0], time[-1]], yRange=[trace.min(), trace.max()])

    def _stability(self):
        """Stored classification, if it belongs to this table."""
        s = self.state_manager.get_state("stability")
        if s is None or s["alpha"].shape != (self.bead_table.rowCount(), self.bead_table.columnCount()):
            return None
        return s

    def cell_summary(self, rid, pid):
        s = self._stability()
        head = f"Bead {self.magnetic_idx[rid]}, step {pid}"
        if s is None:
            return head
        a, tau, n = s["alpha"][rid, pid], s["tau"][rid, pid], s["n_averaged"][rid, pid]
        if not np.isfinite(a):
            return f"{head}: not classified (trace too short or flat)"
        verdict = "stable" if s["stable"][rid, pid] else "rejected"
        return f"{head}: {verdict} ({s['method']}), α = {a:g} at τ = {tau:.3g} s ({n:d} averaged values)"

    def show_stability(self, _=None):
        """Write α into the cells and the full diagnosis into their tooltips."""
        s = self._stability()
        if s is None:
            return
        self.bead_table.blockSignals(True)
        for rid in range(self.bead_table.rowCount()):
            for pid in range(self.bead_table.columnCount()):
                item = self.bead_table.item(rid, pid)
                a = s["alpha"][rid, pid]
                item.setText(f"α {a:g}" if np.isfinite(a) else "")
                item.setToolTip(self.cell_summary(rid, pid))
        self.bead_table.blockSignals(False)
        self.bead_table.resizeColumnsToContents()

    def identify_clicked(self):
        """Start stability identification in background thread."""
        method = {"Hadamard Variance (HV)": "HV", "Allan Variance (AV)": "AV"}.get(self.method_combo.currentText())
        if method is None:
            return

        self.identify_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        fs = self.state_manager.get_state("fsample") or self.state_manager.get_state("computed_fsample")
        self.worker_manager.run_async(
            self._compute_stability,
            method,
            self.state_manager.get_state("bead_pos"),
            self.state_manager.get_state("axis"),
            self.state_manager.get_state("plateaus"),
            self.state_manager.get_state("inclusion").copy(),
            self.state_manager.get_state("bead_specs").copy(),
            fs,
            on_result=self._update_stability_results,
            on_error=self._handle_stability_error,
            on_finished=self._finish_identify,
        )

    def _compute_stability(self, method, bead_pos, axis, plateaus, include, bead_specs, fs):
        """Compute trace stability (runs in worker thread, plain data only)."""
        bead_pos = bead_pos[:, :, axis]
        refmask = ((bead_specs["Type"] == BeadType.REFERENCE) & bead_specs["Include"]).to_numpy()
        shape = (len(self.magnetic_idx), len(plateaus))
        out = {"method": method, "stable": np.zeros(shape, bool), "alpha": np.full(shape, np.nan),
               "tau": np.full(shape, np.nan), "n_averaged": np.zeros(shape, int)}

        for pid, pl in enumerate(plateaus):
            trace_g = bead_pos[pl]
            reftrace = trace_g[:, refmask].mean(axis=1) if refmask.any() else 0.0
            for rid, bid in enumerate(self.magnetic_idx):
                r = engine.is_trace_stable(trace_g[:, bid] - reftrace, method)
                include[bid, pid] = r.stable
                out["stable"][rid, pid] = r.stable
                out["alpha"][rid, pid] = r.alpha
                out["tau"][rid, pid] = r.m / fs if fs else np.nan
                out["n_averaged"][rid, pid] = r.n_averaged

        return {"include": include, "stability": out}

    def _update_stability_results(self, result):
        """Update UI with stability results (runs in GUI thread)."""
        include = result["include"]
        self.bead_table.blockSignals(True)
        for rid, bid in enumerate(self.magnetic_idx):
            for pid in range(include.shape[1]):
                self.bead_table.item(rid, pid).setCheckState(Qt.Checked if include[bid, pid] else Qt.Unchecked)
        self.bead_table.blockSignals(False)

        self.state_manager.set_state("inclusion", include)
        self.state_manager.set_state("stability", result["stability"])
        self.show_stability()
        self.update_count()
        self.refresh_plot()

    def _finish_identify(self):
        self.identify_button.setEnabled(True)
        QApplication.restoreOverrideCursor()

    def _handle_stability_error(self, error_msg, traceback):
        QMessageBox.critical(self, "Identify stable regions", f"Could not classify the plateaus:\n{error_msg}")

    def select_all_clicked(self):
        """Include every plateau of every magnetic bead again."""
        include = self.state_manager.get_state("inclusion").copy()
        include[self.magnetic_idx] = True
        self.bead_table.blockSignals(True)
        for rid in range(self.bead_table.rowCount()):
            for pid in range(self.bead_table.columnCount()):
                self.bead_table.item(rid, pid).setCheckState(Qt.Checked)
        self.bead_table.blockSignals(False)
        self.state_manager.set_state("inclusion", include)
        self.update_count()

    def closeEvent(self, event):
        """Clean up threads when window is closed."""
        self.worker_manager.cleanup()
        event.accept()
