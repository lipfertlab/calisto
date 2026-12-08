# -*- coding: utf-8 -*-
# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import sys
from pathlib import Path



import shutil
from platformdirs import user_config_dir
from PySide6.QtWidgets import QApplication
from pyqtgraph.util.garbage_collector import GarbageCollector


from .gui import landing
from .engines.engine import StateManager, load_config
from .engines.parallel_fits import limit_blas_threads

APP_NAME = "CALISTO"


def user_config_path():
    cfg_dir = Path(user_config_dir(APP_NAME))
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / "config.yaml"


def ensure_user_config_exists():
    dst = user_config_path()
    if dst.exists():
        return dst

    default = Path(__file__).resolve().parent / "config.yaml"
    with default.open("rb") as src, dst.open("wb") as out:
        shutil.copyfileobj(src, out)
    return dst


def main():
    limit_blas_threads()
    config_path = ensure_user_config_exists()
    config = load_config(config_path)
    print(f"Using config file: {config_path}")
    state = None
    state_manager = StateManager(state)
    state_manager.set_state("config", config)
    state_manager.set_state("config_setup", "Default")
    MTGui = QApplication(sys.argv)
    # Keep cyclic Qt object cleanup on the GUI thread, including between workers.
    MTGui.garbage_collector = GarbageCollector()
    window = landing.MainWindow(state_manager)
    window.show()
    MTGui.exec()


if __name__ == "__main__":
    main()
