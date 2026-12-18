# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Review step: everything not in the calibration and why (calibration_engine.review_summary), one list."""
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QGuiApplication, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import QTreeWidgetItem, QWidget

from ...engines import calibration_engine as ce
from ..uiloader import secondary, style_header
from ..worker import WorkerManager
from ..plotstyle import bead_colour
from .common import PlotPanel, build_panes, measurements_or_build, on_screen

# (key, title, text of an empty group)
GROUPS = (("beads", "Beads not used", "None: all beads are used."),
          ("plateaus", "Plateaus not used", "None: all plateaus of the used beads are used."),
          ("fits", "Forces that could not be fitted", "None: every fit succeeded."),
          ("warnings", "Used, with a warning", "None."))
INPUT_KEYS = ("bead_pos", "plateaus", "mag_pos", "axis", "bead_specs", "inclusion", "reference_clean", "fsample",
              "bead_radius", "bead_radius_cv", "temperature", "offsets", "stability", "pendulum", "viscosity")


class ReviewPage(QWidget):
    open_item = Signal(dict)  # an entry of review_summary: open the page (and plateau) it names
    export = Signal()

    def __init__(self, state_manager, parent=None):
        super().__init__(parent)
        self.state_manager = state_manager
        self.worker_manager = WorkerManager(self)
        self.summary = None
        self._run, self._stale = 0, True
        self.canvas, self.ui, self.inspector = build_panes(self, "review_canvas", "review_inspector")
        c, ui = self.canvas, self.ui
        style_header(c.titleLabel, c.subtitleLabel)
        secondary(ui.statusLabel)
        # plateaus not used (or flagged) per magnet position, by reason (reviewers: rejection vs force)
        self.panel = PlotPanel(time_axis=False)
        self.plot = self.panel.plot
        self.plot.setLabel("left", "Fraction of plateaus")
        self.plot.setLabel("bottom", "Magnet position (mm)")
        self.plot.setYRange(0, 1, padding=0.02)
        self.panel.setAccessibleName("Fraction of plateaus not used, per magnet position and reason")
        c.canvasLayout.addWidget(self.panel)
        c.canvasLayout.setStretch(c.canvasLayout.indexOf(c.tree), 3)
        c.canvasLayout.setStretch(c.canvasLayout.indexOf(self.panel), 2)
        c.tree.itemActivated.connect(lambda item, _col: item.data(0, Qt.ItemDataRole.UserRole)
                                     and self.open_item.emit(item.data(0, Qt.ItemDataRole.UserRole)))
        ui.copyButton.clicked.connect(self.copy)
        copy = QShortcut(QKeySequence(QKeySequence.StandardKey.Copy), c.tree, self.copy)
        copy.setContext(Qt.ShortcutContext.WidgetShortcut)
        ui.exportButton.clicked.connect(self.export)
        self._refresh_timer = QTimer(self, singleShot=True, interval=300)
        self._refresh_timer.timeout.connect(self.refresh)
        state_manager.stateChanged.connect(self._state_changed)

    def _state_changed(self, state):
        if state.get("last_modified") in INPUT_KEYS:
            self._refresh_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            self._refresh_timer.start()

    def refresh(self):
        self._run += 1
        if not on_screen(self):  # computed when shown, not for every change made elsewhere
            self._stale = True
            return
        self._stale = False
        sm = self.state_manager
        if sm.get_state("bead_specs") is None or not sm.get_state("plateaus"):
            self.summary = None
            self.ui.statusLabel.setText("Find the plateaus and choose the beads first.")
            self._fill()
            return
        try:
            measurements = measurements_or_build(sm, self.worker_manager, self._refresh_timer.start)
        except Exception as error:
            self.ui.statusLabel.setText(f"The plateaus could not be prepared: {error}")
            return
        if measurements is None:
            self.ui.statusLabel.setText("Preparing the plateaus…")
            return
        run = self._run
        self.ui.statusLabel.setText("Collecting…")
        self.worker_manager.run_async(
            ce.review_summary, ce.StateSnapshot(sm),
            on_result=lambda out: run == self._run and self._ready(out),
            on_error=lambda msg, _tb: run == self._run and self.ui.statusLabel.setText(
                f"The review could not be collected: {msg}"))

    def _ready(self, out):
        self.summary = out
        self.ui.statusLabel.setText("")
        self._fill()

    def _fill(self):
        tree, ui, s = self.canvas.tree, self.ui, self.summary
        tree.clear()
        self._plot_rejection()
        if s is None:
            ui.totalsLabel.setText("")
            return
        for key, title, empty in GROUPS:
            entries = s[key]
            group = QTreeWidgetItem(tree, [f"{title} ({len(entries)})"])
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            for entry in entries:
                item = QTreeWidgetItem(group, [entry["text"]])
                item.setData(0, Qt.ItemDataRole.UserRole, entry)
                item.setToolTip(0, entry.get("tip", entry["text"]))
            if not entries:
                QTreeWidgetItem(group, [empty])
            group.setExpanded(True)
        t = s["totals"]
        ui.totalsLabel.setText(f"{t['beads_used']} of {t['magnetic']} magnetic beads used\n"
                               f"{t['plateaus_used']} of {t['plateaus']} plateaus used\n"
                               f"{t['failed_fits']} failed fits")

    def _plot_rejection(self):
        plot = self.plot
        plot.clear()
        if plot.getPlotItem().legend is not None:
            plot.getPlotItem().legend.clear()
        table = None if self.summary is None else self.summary.get("rejection")
        if table is None or not len(table):
            return
        legend = plot.getPlotItem().legend or plot.addLegend(offset=(-10, 10))
        x = table["Magnet_Position"].to_numpy(float)
        width = 0.8 * (np.diff(x).min() if len(x) > 1 else 1.0)
        bottom, pal = np.zeros(len(x)), QPalette()
        base = pal.color(QPalette.ColorRole.Base)
        for i, (key, label) in enumerate(ce.REJECTION_REASONS):
            height = table[key].to_numpy(float)
            if not height.any():
                continue
            bars = pg.BarGraphItem(x=x, y0=bottom, height=height, width=width,
                                   brush=bead_colour(i, pal), pen=pg.mkPen(base, width=1))
            plot.addItem(bars)
            legend.addItem(bars, label)
            bottom = bottom + height
        plot.setXRange(x.min() - width, x.max() + width, padding=0)
        plot.setYRange(0, max(0.05, bottom.max()) * 1.05, padding=0)

    def copy(self):
        tree, lines = self.canvas.tree, []
        for i in range(tree.topLevelItemCount()):
            group = tree.topLevelItem(i)
            lines.append(group.text(0))
            lines += ["\t" + group.child(j).text(0) for j in range(group.childCount())]
        QGuiApplication.clipboard().setText("\n".join(lines))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "canvas"):
            self._fill()
        super().changeEvent(event)
