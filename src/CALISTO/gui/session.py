# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""File menu entries for session files."""
from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ..engines import session_engine

SESSION_FILTER = "CALISTO Session (*.json)"
BUNDLE_FILTER = "CALISTO Session with Data (*.zip)"


def add_session_actions(window, menu, state_manager, worker_manager, on_opened=None):
    """Add Open (if `on_opened` is given), Save and Save with Data to `menu`."""
    if on_opened is not None:
        open_action = QAction("Open Session…", window)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(lambda: open_session(window, state_manager, worker_manager, on_opened))
        menu.addAction(open_action)
        menu.addSeparator()
    save_action = QAction("Save Session…", window)
    save_action.setShortcut(QKeySequence.StandardKey.Save)
    save_action.triggered.connect(lambda: save_session(window, state_manager, worker_manager, with_data=False))
    bundle_action = QAction("Save Session with Data…", window)
    bundle_action.triggered.connect(lambda: save_session(window, state_manager, worker_manager, with_data=True))
    menu.addAction(save_action)
    menu.addAction(bundle_action)

    def update_enabled(*_):
        has_data = bool(state_manager.get_state("data_files"))
        save_action.setEnabled(has_data)
        bundle_action.setEnabled(has_data)

    menu.aboutToShow.connect(update_enabled)
    update_enabled()
    return menu


def save_session(window, state_manager, worker_manager, with_data):
    title, file_filter = (("Save Session with Data", BUNDLE_FILTER) if with_data
                          else ("Save Session", SESSION_FILTER))
    path, _ = QFileDialog.getSaveFileName(window, title, "", file_filter)
    if not path:
        return
    path = Path(path).with_suffix(".zip" if with_data else ".json")
    save = session_engine.save_session_zip if with_data else session_engine.save_session
    worker_manager.run_async(
        lambda: save(path, state_manager),
        on_result=lambda _: _status(window, f"Session saved to {path.name}"),
        on_error=lambda msg, _tb: QMessageBox.critical(window, "Save Session", f"Could not save the session: {msg}"),
    )


def open_session(window, state_manager, worker_manager, on_opened):
    path, _ = QFileDialog.getOpenFileName(window, "Open Session", "", f"{SESSION_FILTER};;{BUNDLE_FILTER}")
    if not path:
        return

    def read():
        session_path = session_engine.unpack_session_zip(path) if path.endswith(".zip") else path
        return session_engine.read_session(session_path)

    def checked(result):
        session, problems = result
        if problems:
            box = QMessageBox(QMessageBox.Icon.Warning, "Open Session",
                              "The data files of this session have changed or are missing.",
                              QMessageBox.StandardButton.Abort, window)
            box.setInformativeText("Continue anyway? Results may differ from the saved session.")
            box.setDetailedText("\n".join(problems))
            continue_button = box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(QMessageBox.StandardButton.Abort)
            box.exec()
            if box.clickedButton() is not continue_button:
                return
        worker_manager.run_async(
            lambda: session_engine.apply_session(session, state_manager),
            on_result=lambda _: on_opened(),
            on_error=lambda msg, _tb: QMessageBox.critical(window, "Open Session", f"Could not open the session: {msg}"),
        )

    worker_manager.run_async(
        read, on_result=checked,
        on_error=lambda msg, _tb: QMessageBox.critical(window, "Open Session", f"Could not read the session: {msg}"),
    )


def _status(window, text):
    if callable(getattr(window, "statusBar", None)):
        window.statusBar().showMessage(text, 5000)
    elif hasattr(window, "force_calibration_status_label"):
        window.force_calibration_status_label.setText(text)
