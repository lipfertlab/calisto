# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Main window: workflow sidebar, one page per step, status bar with the analysis inputs."""
from importlib.metadata import PackageNotFoundError, version

from PySide6.QtCore import QEvent, QLocale, QObject, QSettings, QSize, Qt, QUrl
from PySide6.QtGui import (QAction, QActionGroup, QDesktopServices, QFont, QGuiApplication, QIcon, QKeySequence,
                           QPalette, QUndoStack)
from PySide6.QtWidgets import (QLabel, QListWidgetItem, QMessageBox, QSizePolicy, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)

from .pages.data import DataPage
from .worker import WorkerManager
from .pages.plateaus import PlateausPage
from .pages.forces import ForcesPage
from .pages.master import MasterPage
from .pages.noise import NoisePage
from .pages.review import ReviewPage
from .pages.offsets import OffsetsPage
from .pages.rotation import RotationPage
from .pages.reference import ReferencePage
from .pages.traces import TracesPage
from .uiloader import load_ui
from .session import add_session_actions

USER_GUIDE_URL = "https://github.com/lipfertlab/calisto/blob/main/CALISTO_USER_GUIDE.md"

# (key, sidebar title, theme icon, method of the force-calibration hub that opens the step's view)
SECTIONS = [
    ("Prepare", [
        ("data", "Data", "DocumentOpen", None),
        ("plateaus", "Plateaus", "FormatJustifyLeft", None),
        ("traces", "Traces", "MultimediaPlayer", None),
        ("reference", "Reference beads", "SystemSearch", None),
        ("offsets", "Offsets", "ZoomFitBest", None),
        ("rotation", "Rotation test", "ViewRefresh", None),
    ]),
    ("Calibrate", [
        ("noise", "Noise test", "AudioVolumeHigh", None),
        ("forces", "Forces per bead", "InputGaming", None),
        ("master", "Master curve", "DocumentProperties", None),
        ("review", "Review", "DialogInformation", None),
    ]),
    ("Legacy", [
        ("hub", "Old controls", "Computer", None),
    ]),
]
STEPS = [step for _, steps in SECTIONS for step in steps]
# steps whose inputs live in a group box of the hub: shown above the step's view
STEP_CONTROLS = {}


def step_badge(key, state):
    """Short state text shown at the right of a sidebar row ('' = nothing to show)."""
    specs = state.get("bead_specs")
    if key == "data" and state.get("bead_pos") is not None:
        return f"{state['bead_pos'].shape[1]} beads"
    if key == "plateaus" and state.get("plateaus") is not None:
        return str(len(state["plateaus"]))
    if key in ("traces", "reference") and specs is not None and len(specs):
        from ..engines.engine import BeadType
        n = int((specs["Type"] == BeadType.REFERENCE).sum())
        return f"{n} ref" if n else ""
    if key == "offsets" and state.get("offset_type") is not None:
        names = {1: "table", 2: "recording", 3: "one value"}
        return names.get(state["offset_type"].value, "\u2713")
    done = {"rotation": "rotation_classification",
            "noise": "stability", "master": "master_curve_params"}
    return "\u2713" if key in done and state.get(done[key]) is not None else ""



def _plot_data_job(state, path, cancelled, psd, progress_callback=None):
    """Worker job: compute and write the plot data file; None when stopped."""
    from pathlib import Path
    from ..engines import plot_data_engine as pde
    tables = pde.plot_tables(state, Path(path).stem, lambda pct: progress_callback(pct, ""), cancelled, psd)
    return None if tables is None else pde.write_plot_data(path, tables, state)

class SidebarDelegate(QStyledItemDelegate):
    """Source-list rows: section headers in small caps, step badges right-aligned in secondary text."""

    def paint(self, painter, option, index):
        if index.data(HEADER_ROLE):
            painter.save()
            font = QFont(option.font)
            font.setPointSizeF(font.pointSizeF() * 0.85)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(option.palette.color(QPalette.ColorRole.PlaceholderText))
            painter.drawText(option.rect.adjusted(12, 0, -8, -2), int(Qt.AlignLeft | Qt.AlignBottom), index.data())
            painter.restore()
            return
        super().paint(painter, option, index)
        badge = index.data(BADGE_ROLE)
        if badge:
            painter.save()
            selected = option.state & QStyle.StateFlag.State_Selected
            painter.setPen(option.palette.color(QPalette.ColorRole.HighlightedText if selected
                                                else QPalette.ColorRole.PlaceholderText))
            painter.drawText(option.rect.adjusted(0, 0, -12, 0), int(Qt.AlignRight | Qt.AlignVCenter), badge)
            painter.restore()


HEADER_ROLE = Qt.ItemDataRole.UserRole + 1
BADGE_ROLE = Qt.ItemDataRole.UserRole + 2


def calisto_version():
    try:
        return version("CALISTO")
    except PackageNotFoundError:
        return "unknown"



def _delete_when_idle(widget):
    """Delete a replaced page once its background threads have ended: deleting a running QThread aborts."""
    running = {t for manager in widget.findChildren(WorkerManager) for t in manager.retire()}
    if not running:
        widget.deleteLater()
        return
    for thread in running:
        thread.finished.connect(lambda t=thread: (running.discard(t), running or _delete_when_idle(widget)))  # recheck: the page may have started more work

class MainWindow(QObject):
    """Owns the window loaded from mainwindow.ui (QUiLoader cannot fill a subclass)."""

    def __init__(self, state_manager):
        super().__init__()
        self.state_manager = state_manager
        self.window = load_ui("mainwindow")
        self.window.installEventFilter(self)
        self.window.show_step_widget = self.show_step_widget  # used by the old hub window
        self.window.go_to = self.go_to
        w = self.window
        self.steps, self.pages, self.rows = {}, {}, {}
        h = w.stepList.fontMetrics().height()
        n = 0
        for section, steps in SECTIONS:
            header = QListWidgetItem(section.upper())
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            header.setData(HEADER_ROLE, True)
            header.setSizeHint(QSize(0, int(h * 2.2)))
            w.stepList.addItem(header)
            for key, title, icon, _ in steps:
                item = QListWidgetItem(QIcon.fromTheme(getattr(QIcon.ThemeIcon, icon)), title)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setSizeHint(QSize(0, int(h * 1.9)))
                w.stepList.addItem(item)
                self.rows[key] = w.stepList.count() - 1
                page = self._placeholder(key)
                w.pages.addWidget(page)
                self.steps[key], self.pages[key] = n, page
                if n < 9:
                    action = QAction(f"Go to {title}", w)
                    action.setShortcut(QKeySequence(f"Ctrl+{n + 1}"))
                    action.triggered.connect(lambda _=False, k=key: self.go_to(k))
                    w.menuView.addAction(action)
                n += 1
        self._style_sidebar()
        w.stepList.currentRowChanged.connect(self._row_changed)
        w.actionToggleSidebar.toggled.connect(w.stepList.setVisible)
        w.actionToggleSidebar.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.FormatJustifyLeft))
        w.actionToggleInspector.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.DocumentProperties))
        w.toolbar.addWidget(self._spacer())
        w.toolbar.addAction(w.actionToggleInspector)
        w.actionToggleInspector.toggled.connect(self._show_inspector)
        w.setUnifiedTitleAndToolBarOnMac(True)
        w.actionQuit.setShortcut(QKeySequence.StandardKey.Quit)
        w.actionQuit.triggered.connect(w.close)
        w.actionUserGuide.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(USER_GUIDE_URL)))
        w.actionAbout.triggered.connect(self._about)
        self._setup_appearance()
        self.undo_stack = QUndoStack(self)
        for action, key in ((self.undo_stack.createUndoAction(w, "Undo"), QKeySequence.StandardKey.Undo),
                            (self.undo_stack.createRedoAction(w, "Redo"), QKeySequence.StandardKey.Redo)):
            action.setShortcut(key)
            w.menuEdit.insertAction(w.actionSettings, action)
        w.menuEdit.insertSeparator(w.actionSettings)
        w.actionSettings.setShortcut(QKeySequence.StandardKey.Preferences)
        w.actionSettings.triggered.connect(lambda: self.show_settings())
        self.settings_window = None
        from .settings import apply_fit_processes
        apply_fit_processes()

        self.data_page = DataPage(state_manager, self.undo_stack)
        self.data_page.ready.connect(self._data_ready)
        self.data_page.edit_setups.connect(lambda select: self.show_settings(setups=True, select=select))
        self._set_page("data", self.data_page)
        add_session_actions(w, w.menuFile, state_manager, self.data_page.worker_manager,
                            on_opened=self._data_ready)
        w.menuFile.addSeparator()
        w.menuFile.addAction(w.actionExportFigure)
        w.actionExportFigure.triggered.connect(self._export_figure)
        w.menuFile.addAction(w.actionExportPlotData)
        w.actionExportPlotData.triggered.connect(self._export_plot_data)
        self._plot_export = None  # [cancelled] of the running plot data export
        w.menuFile.addAction(w.actionQuit)  # keep Quit last
        self.hub = None

        self.inputs = QLabel()
        w.statusbar.addPermanentWidget(self.inputs)
        state_manager.stateChanged.connect(self._update_inputs)
        state_manager.stateChanged.connect(self._update_badges)
        self._update_inputs(state_manager._state)
        w.stepList.setCurrentRow(self.rows["data"])

    def _style_sidebar(self):
        w = self.window
        lst = w.stepList
        lst.setItemDelegate(SidebarDelegate(lst))
        lst.setFrameShape(lst.Shape.NoFrame)
        lst.setIconSize(QSize(16, 16))
        lst.viewport().setBackgroundRole(QPalette.ColorRole.Window)  # sidebar and inspector: window colour
        w.pages.setBackgroundRole(QPalette.ColorRole.Base)            # canvas: document colour
        w.pages.setAutoFillBackground(True)
        lst.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        w.splitter.setHandleWidth(1)
        w.splitter.setStretchFactor(0, 0)
        w.splitter.setStretchFactor(1, 1)
        w.splitter.setSizes([220, 1060])

    @staticmethod
    def _spacer():
        s = QWidget()
        s.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        return s

    def _show_inspector(self, visible):
        for page in self.pages.values():
            if hasattr(page, "inspector"):
                page.inspector.setVisible(visible)

    def _update_badges(self, state):
        lst = self.window.stepList
        for key, row in self.rows.items():
            lst.item(row).setData(BADGE_ROLE, step_badge(key, state))

    def _setup_appearance(self):
        """View ▸ Appearance: follow the system, or force light or dark; remembered between sessions."""
        w = self.window
        schemes = {w.actionAppearanceSystem: Qt.ColorScheme.Unknown, w.actionAppearanceLight: Qt.ColorScheme.Light,
                   w.actionAppearanceDark: Qt.ColorScheme.Dark}
        group = QActionGroup(w)
        for action in schemes:
            group.addAction(action)
        settings = QSettings("CALISTO", "CALISTO")
        saved = settings.value("appearance", "Unknown")
        for action, scheme in schemes.items():
            action.setChecked(scheme.name == saved)
            action.triggered.connect(lambda _=False, s=scheme: self._set_appearance(s))
        self._set_appearance(getattr(Qt.ColorScheme, saved, Qt.ColorScheme.Unknown), save=False)

    @staticmethod
    def _set_appearance(scheme, save=True):
        QGuiApplication.styleHints().setColorScheme(scheme)
        if save:
            QSettings("CALISTO", "CALISTO").setValue("appearance", scheme.name)

    # pages -----------------------------------------------------------------
    def _placeholder(self, key):
        page = QWidget()
        layout = QVBoxLayout(page)
        text = "Load data on the Data page first." if key != "data" else ""
        label = QLabel(text, alignment=Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        layout.addWidget(label)
        page.message = label
        return page

    def _set_page(self, key, widget):
        old = self.pages[key]
        index = self.steps[key]
        widget.setWindowFlags(Qt.WindowType.Widget)
        self.window.pages.insertWidget(index, widget)
        self.window.pages.removeWidget(old)
        self.pages[key] = widget
        if old is not widget:
            old.close()
            _delete_when_idle(old)

    def _controls_page(self, key):
        """Step page = the hub's input box on top, the view (or a hint) below."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(getattr(self.hub, STEP_CONTROLS[key]))
        hint = QLabel("Choose the inputs above; the result appears here.", alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint, 1)
        page.view = hint
        return page

    def show_step_widget(self, key, widget):
        """Put a view of the old hub into its step's page and show it."""
        page = self.pages[key]
        if key in STEP_CONTROLS and hasattr(page, "view"):
            widget.setWindowFlags(Qt.WindowType.Widget)
            page.layout().replaceWidget(page.view, widget)
            if page.view is not widget:
                page.view.close()
                _delete_when_idle(page.view)
            page.view = widget
        else:
            self._set_page(key, widget)
        self.window.stepList.blockSignals(True)  # may be called from inside _row_changed
        self.window.stepList.setCurrentRow(self.rows[key])
        self.window.stepList.blockSignals(False)
        self.window.pages.setCurrentIndex(self.steps[key])

    def _open_review_item(self, entry):
        if "plateau" in entry:
            self._inspect(entry["bead"], entry["plateau"])
        else:
            self.go_to(entry["page"])

    def _export_figure(self):
        """The plot last clicked if it is on the current page, else the page's first plot."""
        from shiboken6 import isValid
        from .figure_export import export_figure
        from .pages.common import PlotPanel
        page = self.window.pages.currentWidget()
        panel = PlotPanel.last
        if panel is None or not isValid(panel) or not panel.isVisible() or not page.isAncestorOf(panel):
            panel = next((p for p in page.findChildren(PlotPanel) if p.isVisible()), None)
        if panel is None:
            self.window.statusbar.showMessage("This page has no plot to export.", 5000)
            return
        export_figure(panel)

    def _export_plot_data(self):
        """File > Export Plot Data: every non-trace plot's data in one HDF5 file (runs in a worker);
        while it runs, the same action stops it."""
        from PySide6.QtWidgets import QFileDialog
        from ..engines import calibration_engine as ce
        from .pages.common import measurements_or_build
        bar, sm = self.window.statusbar, self.state_manager
        if self._plot_export is not None:
            self._plot_export[0] = True
            return
        need = ("bead_pos", "plateaus", "inclusion", "fsample", "bead_specs", "bead_radius", "temperature")
        if any(sm.get_state(k) is None for k in need) or not len(sm.get_state("plateaus")):
            bar.showMessage("Export Plot Data needs data, plateaus, bead radius and temperature first.", 8000)
            return
        ask = QMessageBox(QMessageBox.Icon.Question, "Export Plot Data",
                          "Include the power spectra (PSD)?", parent=self.window)
        ask.setInformativeText("The PSD is stored at every frequency of every bead and plateau and makes up most "
                               "of the file (5.4 of 6 million rows, 140 MB in all, for 10 beads with 48 plateaus).")
        include = ask.addButton("Include PSD", QMessageBox.ButtonRole.YesRole)
        ask.addButton("Leave Out PSD", QMessageBox.ButtonRole.NoRole)
        ask.addButton(QMessageBox.StandardButton.Cancel)
        ask.setDefaultButton(include)
        ask.exec()
        if ask.buttonRole(ask.clickedButton()) not in (QMessageBox.ButtonRole.YesRole,
                                                        QMessageBox.ButtonRole.NoRole):
            return
        psd = ask.clickedButton() is include
        path, _ = QFileDialog.getSaveFileName(self.window, "Export Plot Data", "", "CALISTO Plot Data (*.h5)")
        if not path:
            return
        self._plot_export = cancel = [False]
        self.window.actionExportPlotData.setText("Stop Exporting Plot Data")

        def start():
            if self._plot_export is not cancel:
                return
            try:
                measurements = measurements_or_build(sm, self.data_page.worker_manager, start)
            except Exception as error:
                return finish(None, str(error))
            if measurements is None:
                bar.showMessage("Export Plot Data: preparing the plateaus…")
                return
            bar.showMessage("Export Plot Data: fitting every bead and plateau…")
            self.data_page.worker_manager.run_async(
                _plot_data_job, ce.StateSnapshot(sm), path, lambda: cancel[0], psd, use_progress=True,
                on_progress=lambda pct, _msg: self._plot_export is cancel and bar.showMessage(
                    f"Export Plot Data: {pct} % of the beads done"),
                on_result=lambda out: finish(out, None),
                on_error=lambda msg, _tb: finish(None, msg))

        def finish(out, error):
            self._plot_export = None
            self.window.actionExportPlotData.setText("Export Plot Data…")
            if error:
                bar.showMessage(f"Plot data export failed: {error}", 10000)
            elif out is None:
                bar.showMessage("Plot data export stopped.", 5000)
            else:
                bar.showMessage(f"Exported {out.name}.", 10000)

        start()

    def show_settings(self, setups=False, select=None):
        """Settings window (one, kept while the app runs); setups=True opens it on its Setups tab."""
        from ..main import user_config_path
        from .settings import SettingsWindow
        if self.settings_window is None:
            self.settings_window = SettingsWindow(self.state_manager.get_state("config"), user_config_path(),
                                                  self.window)
            self.settings_window.setupsChanged.connect(self.data_page.setups_changed)
        if setups:
            self.settings_window.show_setups(select)
        else:
            self.settings_window.show()
            self.settings_window.raise_()
            self.settings_window.activateWindow()

    def _inspect(self, bead, plateau):
        """Show one plateau (traces, noise, fits) on the Noise test page."""
        self.go_to("noise")
        self.noise_page.show_plateau(bead, plateau)

    def go_to(self, key):
        self.window.stepList.setCurrentRow(self.rows[key])

    def _row_changed(self, row):
        key = self.window.stepList.item(row).data(Qt.ItemDataRole.UserRole)
        if key is None:
            return
        method = next(step[3] for step in STEPS if step[0] == key)
        row = self.steps[key]
        page = self.pages[key]
        if self.hub is not None and method and getattr(page, "message", None) is not None:
            page.message.setText("This step is not available yet. The message shown explains what is missing; "
                                 "the controls are on the Overview page.")
            getattr(self.hub, method)()  # first visit: the hub builds the view and puts it here
            if self.pages[key] is not page:
                return  # show_step_widget switched to the new page
        self.window.pages.setCurrentIndex(row)

    def _data_ready(self):
        """Data verified (or session opened): build the old hub that still owns the later steps."""
        from .fcalibration import FCWindow
        if self.hub is not None:
            self.hub.close()
        self.hub = FCWindow(self.state_manager)
        self._set_page("hub", self.hub)
        self.undo_stack.clear()  # edits of earlier data cannot be undone onto new data
        self.plateaus_page = PlateausPage(self.state_manager, self.undo_stack)
        self.plateaus_page.finished.connect(lambda: self.go_to("traces"))
        self._set_page("plateaus", self.plateaus_page)
        self.traces_page = TracesPage(self.state_manager, self.undo_stack)
        self.traces_page.finished.connect(lambda: self.go_to("reference"))
        self._set_page("traces", self.traces_page)
        self.reference_page = ReferencePage(self.state_manager, self.undo_stack)
        self.reference_page.finished.connect(lambda: self.go_to("offsets"))
        self._set_page("reference", self.reference_page)
        self.offsets_page = OffsetsPage(self.state_manager, self.undo_stack)
        self.offsets_page.finished.connect(lambda: self.go_to("rotation"))
        self._set_page("offsets", self.offsets_page)
        self.rotation_page = RotationPage(self.state_manager, self.undo_stack)
        self.rotation_page.finished.connect(lambda: self.go_to("noise"))
        self._set_page("rotation", self.rotation_page)
        self.noise_page = NoisePage(self.state_manager, self.undo_stack)
        self.noise_page.finished.connect(lambda: self.go_to("forces"))
        self._set_page("noise", self.noise_page)
        self.forces_page = ForcesPage(self.state_manager, self.undo_stack)
        self.forces_page.finished.connect(lambda: self.go_to("master"))
        self._set_page("forces", self.forces_page)
        self.master_page = MasterPage(self.state_manager, self.undo_stack)
        self._set_page("master", self.master_page)
        for page in (self.forces_page, self.master_page):
            page.inspect.connect(self._inspect)
        self.review_page = ReviewPage(self.state_manager)
        self._set_page("review", self.review_page)
        self.review_page.open_item.connect(self._open_review_item)
        self.review_page.export.connect(self.master_page.export)
        for key in STEP_CONTROLS:
            self._set_page(key, self._controls_page(key))
        self.go_to("plateaus")

    # status bar ------------------------------------------------------------
    def _update_inputs(self, state):
        parts = []
        if state.get("config_setup"):
            parts.append(f"Setup {state['config_setup']}")
        if state.get("axis") is not None:
            long = state.get("pendulum") == "long"
            parts.append(f"{'long' if long else 'short'} pendulum, axis {'xyz'[state['axis']]}")
        if state.get("bead_radius") is not None:
            cv = state.get("bead_radius_cv")
            parts.append(f"R {state['bead_radius']:g} nm" + (f" ± {100 * cv:g} %" if cv is not None else ""))
        if state.get("temperature") is not None:
            parts.append(f"T {state['temperature']:g} K")
        if state.get("fsample") is not None:
            parts.append(f"{QLocale().toString(float(state['fsample']), 'f', 2)} Hz")
        self.inputs.setText(" · ".join(parts))

    def _about(self):
        QMessageBox.about(self.window, "About CALISTO",
                          f"CALISTO {calisto_version()}\nMagnetic tweezers force calibration.\n"
                          "Licensed under the GNU General Public License v3.0.")

    # lifetime --------------------------------------------------------------
    def eventFilter(self, obj, event):
        if obj is self.window and event.type() == QEvent.Type.Close:
            for page in self.pages.values():
                page.close()  # stops background jobs of the embedded windows
        return False

    def show(self):
        self.window.show()
