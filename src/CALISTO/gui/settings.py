# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Settings window: setups (the user's config.yaml), defaults for new analyses and fit processes.

Changes apply at once (no OK/Cancel); preferences are kept in QSettings, setups in config.yaml. Setup edits are
undoable inside the window (Edit ▸ Undo while it is active)."""
import copy
import os

import yaml
from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import QDialogButtonBox, QWidget

from ..engines import parallel_fits
from ..engines.gamma_check import DEFAULT_CV
from .uiloader import load_ui, secondary

FIELDS = {  # config key: spin box name
    "bead_time_to_seconds": "beadTimeSpin",
    "bead_xy_position_to_nanometers": "beadXYSpin",
    "bead_z_position_to_nanometers": "beadZSpin",
    "magnet_position_to_millimeters": "magnetPosSpin",
    "magnet_time_to_seconds": "magnetTimeSpin",
}
# preference: default (None = not set)
DEFAULTS = {"radius_cv": DEFAULT_CV, "temperature": 293.0, "mask_reference_glitches": True,
            "mask_rotation_glitches": True, "fit_processes": None}


def preference(key):
    """Stored preference, else its default."""
    value = QSettings("CALISTO", "CALISTO").value(f"defaults/{key}", None)
    if value is None or value == "":
        return DEFAULTS[key]
    if isinstance(DEFAULTS[key], bool):
        return value in (True, "true", "1", 1)
    return int(value) if key == "fit_processes" else float(value)


def set_preference(key, value):
    settings = QSettings("CALISTO", "CALISTO")
    if value is None:
        settings.remove(f"defaults/{key}")
    else:
        settings.setValue(f"defaults/{key}", value)


def apply_fit_processes():
    parallel_fits.set_workers(preference("fit_processes"))


class SetupsEdit(QUndoCommand):
    """Undoable change of the setups (snapshots of the whole table; it is small)."""

    def __init__(self, window, text, before, after, select):
        super().__init__(text)
        self.window, self.before, self.after, self.select = window, before, after, select

    def redo(self):
        self.window._set_setups(self.after, self.select)

    def undo(self):
        self.window._set_setups(self.before, self.select)


class SettingsWindow(QWidget):
    setupsChanged = Signal(dict, str)  # new config, setup to select ("" = keep)

    def __init__(self, config, path, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.ui = load_ui("settings_window", self)
        self.setLayout(self.ui.layout())
        self.setWindowTitle(self.ui.windowTitle())
        self.setMinimumSize(self.ui.minimumSize())
        self.path, self.setups, self._current, self._filling = path, copy.deepcopy(config), None, False
        self.undo_stack = QUndoStack(self)
        ui = self.ui
        ui.addButton.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.ListAdd))
        ui.removeButton.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.ListRemove))
        ui.duplicateButton.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.EditCopy))
        for button, text in ((ui.addButton, "+"), (ui.removeButton, "−"), (ui.duplicateButton, "Duplicate")):
            if button.icon().isNull():  # no theme icon on this platform: show text
                button.setText(text)
        ui.pathLabel.setText(f"Saved in {path}")
        for label in (ui.pathLabel, ui.defaultsNote, ui.processesNote):
            secondary(label)
        ui.defaultsNote.setText("Used when an analysis starts; an analysis that is open keeps its values.")
        ui.processesNote.setText(f"This computer has {os.cpu_count() or 1} cores; Automatic uses "
                                 f"{parallel_fits.automatic_workers()}. Applies from the next fits.")
        ui.processesSpin.setRange(0, os.cpu_count() or 1)

        # setups: written to config.yaml shortly after each change
        self._save_timer = QTimer(self, singleShot=True, interval=400)
        self._save_timer.timeout.connect(self._save)
        ui.setupList.currentRowChanged.connect(self._row_changed)
        ui.addButton.clicked.connect(lambda: self._add(None))
        ui.duplicateButton.clicked.connect(lambda: self._add(self._current))
        ui.removeButton.clicked.connect(self._remove)
        ui.nameEdit.editingFinished.connect(self._edited)
        for spin in FIELDS.values():
            getattr(ui, spin).editingFinished.connect(self._edited)
        ui.axisCombo.activated.connect(self._edited)
        for key in (QKeySequence.StandardKey.Undo, QKeySequence.StandardKey.Redo):
            QShortcut(QKeySequence(key), self,
                      self.undo_stack.undo if key == QKeySequence.StandardKey.Undo else self.undo_stack.redo)
        QShortcut(QKeySequence(QKeySequence.StandardKey.Close), self, self.close)
        self._fill_list(None)

        # defaults and performance: stored at once
        self._show_preferences()
        ui.cvSpin.valueChanged.connect(lambda v: set_preference("radius_cv", v / 100 if v > 0 else None))
        ui.temperatureSpin.valueChanged.connect(lambda v: set_preference("temperature", v))  # 0 is kept: "Not set"
        ui.maskReferenceCheck.toggled.connect(lambda on: set_preference("mask_reference_glitches", on))
        ui.maskRotationCheck.toggled.connect(lambda on: set_preference("mask_rotation_glitches", on))
        ui.processesSpin.valueChanged.connect(self._processes_changed)
        buttons = ui.buttonBox
        buttons.rejected.connect(self.close)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self._restore_defaults)
        ui.tabs.currentChanged.connect(lambda i: buttons.button(
            QDialogButtonBox.StandardButton.RestoreDefaults).setEnabled(i != 0))  # setups have no defaults
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setEnabled(False)

    # tabs ----------------------------------------------------------------------
    def show_setups(self, select=None):
        """Bring the window up on the Setups tab; select="new" adds a setup."""
        self.ui.tabs.setCurrentWidget(self.ui.setupsTab)
        if select == "new":
            self._add(None)
        elif select in self.setups:
            self.ui.setupList.setCurrentRow(list(self.setups).index(select))
        self.show()
        self.raise_()
        self.activateWindow()

    # setups --------------------------------------------------------------------
    def _fill_list(self, select):
        ui = self.ui
        self._filling = True
        ui.setupList.clear()
        ui.setupList.addItems(list(self.setups))
        self._filling = False
        names = list(self.setups)
        ui.setupList.setCurrentRow(names.index(select) if select in names else (0 if names else -1))
        self._row_changed(ui.setupList.currentRow())

    def _row_changed(self, row):
        if self._filling:
            return
        ui = self.ui
        item = ui.setupList.item(row)
        name = item.text() if item else None
        self._current = name
        entry = self.setups.get(name, {})
        self._filling = True
        ui.nameEdit.setText(name or "")
        for key, spin in FIELDS.items():
            getattr(ui, spin).setValue(float(entry.get(key, 1.0)))
        ui.axisCombo.setCurrentText(entry.get("field_axis", entry.get("variance_axis", "x")))
        self._filling = False
        ui.detailGroup.setEnabled(name is not None)
        ui.removeButton.setEnabled(name is not None and len(self.setups) > 1)
        ui.duplicateButton.setEnabled(name is not None)

    def _change(self, text, after, select):
        if after != self.setups:
            self.undo_stack.push(SetupsEdit(self, text, copy.deepcopy(self.setups), after, select))

    def _set_setups(self, setups, select):
        self.setups = copy.deepcopy(setups)
        self._fill_list(select if select in setups else self._current)
        self._save_timer.start()

    def _edited(self, *_):
        name = self._current
        if self._filling or name is None:
            return
        ui = self.ui
        entry = {key: getattr(ui, spin).value() for key, spin in FIELDS.items()}
        entry["field_axis"] = ui.axisCombo.currentText()
        entry.pop("variance_axis", None)  # older name
        new = ui.nameEdit.text().strip() or name
        if new != name and new in self.setups:
            ui.nameEdit.setText(name)  # names are unique
            new = name
        after = {(new if k == name else k): (entry if k == name else v) for k, v in self.setups.items()}
        self._change(f"Rename Setup {name}" if new != name else f"Edit Setup {name}", after, new)

    def _add(self, source):
        name = f"{source} copy" if source else "New Setup"
        base, n = name, 2
        while name in self.setups:
            name, n = f"{base} {n}", n + 1
        entry = (copy.deepcopy(self.setups[source]) if source else
                 {key: 1.0 for key in FIELDS} | {"field_axis": "x"})
        self._change(f"{'Duplicate' if source else 'Add'} Setup", {**self.setups, name: entry}, name)
        self.ui.nameEdit.setFocus()
        self.ui.nameEdit.selectAll()

    def _remove(self):
        name = self._current
        if name is None or len(self.setups) <= 1:
            return
        names = list(self.setups)
        keep = names[min(names.index(name), len(names) - 2)] if names[-1] == name else names[names.index(name) + 1]
        self._change(f"Remove Setup {name}", {k: v for k, v in self.setups.items() if k != name}, keep)

    def _save(self):
        try:
            with open(self.path, "w") as f:
                yaml.safe_dump(self.setups, f, sort_keys=False)
        except OSError as error:
            self.ui.pathLabel.setText(f"Could not save to {self.path}: {error}")
            return
        self.ui.pathLabel.setText(f"Saved in {self.path}")
        self.setupsChanged.emit(copy.deepcopy(self.setups), self._current or "")

    # defaults and performance ----------------------------------------------------
    def _show_preferences(self):
        ui = self.ui
        for widget in (ui.cvSpin, ui.temperatureSpin, ui.maskReferenceCheck, ui.maskRotationCheck, ui.processesSpin):
            widget.blockSignals(True)
        ui.cvSpin.setValue((preference("radius_cv") or 0) * 100)
        ui.temperatureSpin.setValue(preference("temperature") or 0)
        ui.maskReferenceCheck.setChecked(preference("mask_reference_glitches"))
        ui.maskRotationCheck.setChecked(preference("mask_rotation_glitches"))
        ui.processesSpin.setValue(preference("fit_processes") or 0)
        for widget in (ui.cvSpin, ui.temperatureSpin, ui.maskReferenceCheck, ui.maskRotationCheck, ui.processesSpin):
            widget.blockSignals(False)

    def _processes_changed(self, n):
        set_preference("fit_processes", n or None)
        apply_fit_processes()

    def _restore_defaults(self):
        keys = (("fit_processes",) if self.ui.tabs.currentWidget() is self.ui.performanceTab else
                ("radius_cv", "temperature", "mask_reference_glitches", "mask_rotation_glitches"))
        for key in keys:
            set_preference(key, None)
        self._show_preferences()
        if "fit_processes" in keys:
            apply_fit_processes()

    def closeEvent(self, event):
        if self._save_timer.isActive():  # unsaved setup change: write it now
            self._save_timer.stop()
            self._save()
        super().closeEvent(event)
