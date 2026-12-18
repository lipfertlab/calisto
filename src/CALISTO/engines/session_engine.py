# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Session files: save and restore every analysis choice.

A session is a JSON file holding the settings, the bead table, plateaus, inclusion,
noise-test and rotation results, and the data files with their SHA-256 checksums.
The data themselves are not in the session; loading reads the data files again and
then applies the stored choices. Fits are recomputed.
"""
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from . import fcalibration_engine as fce
from . import landing_engine as le
from .engine import BeadType, FileType, TestResult, TetherType, record_data_file
from .fcalibration_engine import OffsetType
from .offset_engine import process_raw_data

FORMAT_VERSION = 1
ENUMS = {cls.__name__: cls for cls in (BeadType, TetherType, TestResult, OffsetType, FileType)}

# Settings and choices, in the order they are restored.
SETTINGS = ["config_setup", "axis", "field_axis", "pendulum", "temperature", "bead_radius", "bead_radius_cv", "viscosity", "fsample"]
CHOICES = ["bead_specs", "offset_type", "offset_constant", "offset_filter", "offset_filter_saved",
           "tolerance", "minplateau", "plateau_trim", "plateaus", "inclusion", "stability", "mask_reference_glitches", "mask_rotation_glitches", "offset_methods",
           "master_curve_model", "master_curve_force_ub", "master_curve_method"]
ROTATION_CHOICES = ["rotation_classification", "rotation_review"]

# role -> loader(path, state_manager [, file type])
LOADERS = {
    "hdf": le.load_hdf_datafile,
    "trace": le.load_bead_datafile,
    "motor": le.load_motor_datafile,
    "rotation_hdf": fce.load_rot_hdfdatafile,
    "rotation_trace": fce.load_rot_datafile,
    "rotation_motor": fce.load_rot_motor_datafile,
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _calisto_version():
    try:
        return version("CALISTO")
    except PackageNotFoundError:
        return "unknown"


def _encode(value):
    if isinstance(value, Enum):
        return {"__enum__": f"{type(value).__name__}.{value.name}"}
    if isinstance(value, np.ndarray):
        data = value.tolist() if value.dtype.kind != "f" else \
            np.where(np.isfinite(value), value, None).tolist()
        return {"__ndarray__": data, "dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"__float__": repr(value)}
    if isinstance(value, pd.DataFrame):
        return {"__dataframe__": {"columns": list(value.columns), "index": [_encode(i) for i in value.index],
                                  "data": [[_encode(v) for v in row] for row in value.itertuples(index=False)]}}
    if isinstance(value, dict):
        return {"__dict__": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if "__enum__" in value:
        cls, member = value["__enum__"].split(".")
        return ENUMS[cls][member]
    if "__ndarray__" in value:
        dtype = np.dtype(value["dtype"])
        data = value["__ndarray__"]
        return np.array(data, dtype=float).astype(dtype) if dtype.kind == "f" else np.array(data, dtype=dtype)
    if "__float__" in value:
        return float(value["__float__"])
    if "__dataframe__" in value:
        d = value["__dataframe__"]
        return pd.DataFrame([_decode(r) for r in d["data"]], columns=d["columns"], index=_decode(d["index"]))
    if "__dict__" in value:
        return {_decode(k): _decode(v) for k, v in value["__dict__"]}
    return {k: _decode(v) for k, v in value.items()}


def _plateaus_to_ranges(plateaus):
    ranges = []
    for p in plateaus:
        p = np.arange(p.start, p.stop) if isinstance(p, slice) else np.asarray(p)
        if p.size and not np.array_equal(p, np.arange(p[0], p[-1] + 1)):
            raise ValueError("Plateaus must be contiguous index ranges.")
        ranges.append([int(p[0]), int(p[-1])] if p.size else [])
    return ranges


def session_dict(state_manager):
    """Everything a session file holds, as plain JSON-ready data."""
    files = {}
    for role, info in (state_manager.get_state("data_files") or {}).items():
        path = Path(info["path"])
        files[role] = {**info, "sha256": sha256(path) if path.exists() else None,
                       "size": path.stat().st_size if path.exists() else None}
    values = {}
    for key in SETTINGS + CHOICES + ROTATION_CHOICES:
        v = state_manager.get_state(key)
        if v is None:
            continue
        values[key] = _plateaus_to_ranges(v) if key == "plateaus" else _encode(v)
    setup = state_manager.get_state("config_setup")
    config = (state_manager.get_state("config") or {}).get(setup)
    return {"format": "CALISTO session", "format_version": FORMAT_VERSION,
            "calisto_version": _calisto_version(),
            "saved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_files": files, "setup_config": _encode(config), "state": values}


def save_session(path, state_manager):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(session_dict(state_manager), f, indent=1, allow_nan=False)


def read_session(path):
    """Session contents and the problems with its data files (list of messages).

    Problems: a missing file, a changed checksum, or a setup whose configuration
    differs from the local config. The caller decides whether to continue.
    """
    with open(path, encoding="utf-8") as f:
        session = json.load(f)
    if session.get("format") != "CALISTO session":
        raise ValueError("Not a CALISTO session file.")
    if session.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError("Session file is from a newer CALISTO version.")
    problems = []
    for role, info in session["data_files"].items():
        p = Path(info["path"])
        if not p.exists():
            problems.append(f"{role}: file not found: {p}")
        elif info.get("sha256") and sha256(p) != info["sha256"]:
            problems.append(f"{role}: file changed since the session was saved (checksum differs): {p}")
    return session, problems


def apply_session(session, state_manager):
    """Load the data files of `session` and restore its choices into `state_manager`."""
    state = {k: (v if k == "plateaus" else _decode(v)) for k, v in session["state"].items()}
    files = session["data_files"]
    setup = state.get("config_setup")
    config = state_manager.get_state("config") or {}
    if setup is not None and setup not in config:
        raise ValueError(f"Setup '{setup}' is not in the local configuration.")
    for key in SETTINGS:
        if key in state:
            state_manager.set_state(key, state[key])

    for role in ("hdf", "trace", "motor"):
        if role in files:
            LOADERS[role](Path(files[role]["path"]), state_manager)
    le.verify_data_consistency(state_manager)
    le.prepare_dataframe(state_manager)
    if "fsample" in state:  # loaders only propose a sampling rate
        state_manager.set_state("fsample", state["fsample"])
    state_manager.delete_state("computed_fsample")

    saved_specs = state.get("bead_specs")
    if saved_specs is not None:
        if len(saved_specs) != len(state_manager.get_state("bead_specs")):
            raise ValueError("The bead table of the session does not match the number of beads in the data.")
        state_manager.set_state("bead_specs", saved_specs)
    if "offset_table" in files:
        record_data_file(state_manager, "offset_table", files["offset_table"]["path"])
    if "offset_data" in files:
        info = files["offset_data"]
        file_type = FileType[info["type"]] if info.get("type") else FileType.PLAINTEXT
        fce.offset_data_load(Path(info["path"]), file_type, state_manager)
        process_raw_data(state_manager)

    for key in CHOICES:
        if key == "bead_specs" or key not in state:
            continue
        value = state[key]
        if key == "plateaus":
            value = [np.arange(a, b + 1) for a, b in value]
        state_manager.set_state(key, value)

    rot_roles = [r for r in ("rotation_hdf", "rotation_trace", "rotation_motor") if r in files]
    for role in rot_roles:
        LOADERS[role](Path(files[role]["path"]), state_manager)
    if rot_roles:
        fce.verify_rot_data_consistency(state_manager)
        for key in ROTATION_CHOICES:  # after loading: loading resets the classification
            if key in state:
                state_manager.set_state(key, state[key])
    from .calibration_engine import load_force_calibration_data
    for role in sorted((r for r in files if r.startswith("import_")), key=lambda r: int(r.split("_")[1])):
        load_force_calibration_data(Path(files[role]["path"]), state_manager)
    state_manager.set_state("measurements_outdated", True)



def save_session_zip(zip_path, state_manager):
    """Session plus the original data files in one ZIP (deflate: exact bytes, checksums stay valid)."""
    session = session_dict(state_manager)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        z.writestr("session.json", json.dumps(session, indent=1, allow_nan=False))
        for role, info in session["data_files"].items():
            p = Path(info["path"])
            z.write(p, f"data/{role}/{p.name}")


def unpack_session_zip(zip_path):
    """Extract a session ZIP into a folder next to it; return the path of its session.json
    with the data paths pointing into that folder."""
    zip_path = Path(zip_path)
    folder = zip_path.with_suffix("")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
    session_path = folder / "session.json"
    with open(session_path, encoding="utf-8") as f:
        session = json.load(f)
    for role, info in session["data_files"].items():
        info["path"] = str((folder / "data" / role / Path(info["path"]).name).resolve())
    with open(session_path, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=1)
    return session_path
