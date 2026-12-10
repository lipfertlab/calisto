# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Load Qt Designer files and give pages a consistent header."""
from pathlib import Path

from PySide6.QtCore import QFile
from PySide6.QtGui import QPalette
from PySide6.QtUiTools import QUiLoader


UI_DIR = Path(__file__).parent / "ui"


def load_ui(name, parent=None):
    """Load `ui/<name>.ui`; the file is the single source of the layout."""
    f = QFile(str(UI_DIR / f"{name}.ui"))
    if not f.open(QFile.OpenModeFlag.ReadOnly):
        raise OSError(f"Cannot open {f.fileName()}")
    try:
        widget = QUiLoader().load(f, parent)
    finally:
        f.close()
    if widget is None:
        raise RuntimeError(f"Cannot load {name}.ui")
    return widget


def style_header(title_label, subtitle_label=None):
    """Title one and a half times the body size; subtitle in the secondary text colour."""
    font = title_label.font()
    font.setPointSizeF(font.pointSizeF() * 1.5)
    font.setBold(True)
    title_label.setFont(font)
    title_label.setAccessibleName(f"{title_label.text()} page")
    if subtitle_label is not None:
        subtitle_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)


def secondary(label):
    """Notes and summaries: secondary text colour from the palette."""
    label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
