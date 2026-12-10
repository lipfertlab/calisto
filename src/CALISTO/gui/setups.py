# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Dialog to add, edit and remove setups in the user's config.yaml."""
import copy

import yaml
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QDialogButtonBox, QMessageBox

from .uiloader import load_ui, secondary

FIELDS = {  # config key: spin box name
    "bead_time_to_seconds": "beadTimeSpin",
    "bead_xy_position_to_nanometers": "beadXYSpin",
    "bead_z_position_to_nanometers": "beadZSpin",
    "magnet_position_to_millimeters": "magnetPosSpin",
    "magnet_time_to_seconds": "magnetTimeSpin",
}


def edit_setups(parent, config, path, select=None):
    """Show the dialog; on Save write `path` and return the new config, else None."""
    d = load_ui("setups_dialog", parent)
    setups = copy.deepcopy(config)
    current = [None]
    d.addButton.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.ListAdd))
    d.removeButton.setIcon(QIcon.fromTheme(QIcon.ThemeIcon.ListRemove))
    d.pathLabel.setText(f"Saved in {path}")
    secondary(d.pathLabel)

    def store():
        name = current[0]
        if name is None:
            return
        entry = {key: getattr(d, spin).value() for key, spin in FIELDS.items()}
        entry["variance_axis"] = d.axisCombo.currentText()
        new = d.nameEdit.text().strip() or name
        if new != name:
            setups.pop(name)
            d.setupList.currentItem().setText(new) if d.setupList.currentItem() else None
        setups[new] = entry
        current[0] = new

    def show(name):
        current[0] = None  # do not store while filling the form
        entry = setups.get(name, {})
        d.nameEdit.setText(name or "")
        for key, spin in FIELDS.items():
            getattr(d, spin).setValue(float(entry.get(key, 1.0)))
        d.axisCombo.setCurrentText(entry.get("variance_axis", "x"))
        d.detailGroup.setEnabled(name is not None)
        d.removeButton.setEnabled(name is not None and len(setups) > 1)
        current[0] = name

    def selected(row):
        store()
        item = d.setupList.item(row)
        show(item.text() if item else None)

    def add():
        store()
        name, n = "New Setup", 2
        while name in setups:
            name, n = f"New Setup {n}", n + 1
        setups[name] = {key: 1.0 for key in FIELDS} | {"variance_axis": "x"}
        d.setupList.addItem(name)
        d.setupList.setCurrentRow(d.setupList.count() - 1)
        d.nameEdit.setFocus()
        d.nameEdit.selectAll()

    def remove():
        row = d.setupList.currentRow()
        name = current[0]
        current[0] = None
        setups.pop(name, None)
        d.setupList.takeItem(row)

    d.setupList.addItems(list(setups))
    d.setupList.currentRowChanged.connect(selected)
    d.addButton.clicked.connect(add)
    d.removeButton.clicked.connect(remove)
    d.buttonBox.accepted.connect(d.accept)
    d.buttonBox.rejected.connect(d.reject)
    d.buttonBox.button(QDialogButtonBox.StandardButton.Save).setDefault(True)
    if select == "new":
        add()
    else:
        d.setupList.setCurrentRow(max(0, list(setups).index(select)) if select in setups else 0)

    if not d.exec():
        return None
    store()
    try:
        with open(path, "w") as f:
            yaml.safe_dump(setups, f, sort_keys=False)
    except OSError as e:
        QMessageBox.warning(parent, "Cannot Save Setups", str(e))
        return None
    return setups
