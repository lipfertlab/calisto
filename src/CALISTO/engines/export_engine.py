# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""One-file HDF5 calibration export and its reader.

Layout of `<name>.h5`:
  /                 attrs: format, format_version, calisto_version, created, sample,
                    calibration_method, model
  /session          JSON text of the analysis session (choices, data files, checksums)
  /tables/<table>   one compound dataset per table, one field per column;
                    attrs: description, columns (JSON list), units (JSON: column -> unit)
Read in Python with h5py: pandas.DataFrame(f["tables/plateaus"][()]); strings are bytes.
"""
import json
import re
from datetime import datetime, timezone
from enum import Enum

import h5py
import numpy as np
import pandas as pd

FORMAT = "CALISTO calibration"
FORMAT_VERSION = 1

DESCRIPTIONS = {
    "plateaus": "One row per magnetic bead and magnet-position plateau: inclusion, extension, kappa, gamma, force and the gamma self-consistency check, per method (PSD, AV, HV). Rows of imported samples are included; 'Sample' names the export they come from.",
    "master_curve_parameters": "Master-curve parameters per method, with jackknife standard errors over beads and the cross-validated (leave-one-bead-out) RMS log-ratio of a left-out bead's forces to the curve.",
    "master_curve_curve": "Master curve F(magnet position) per method on a grid, with its jackknife standard error and the relative change when plateaus rejected by the noise test are added back.",
    "master_curve_beads": "Per bead: mean and RMS log-ratio of its forces to the master curve fitted without it.",
    "scale_factors": "Per included bead and method: weighted least-squares scale factor of its forces to the master curve, its (unscaled) error, reduced chi-square and relative volume from gamma*.",
    "rejections_by_plateau": "Exclusion counts and fractions per magnet position.",
    "rejections_by_bead": "Exclusion counts and fractions per bead.",
    "offsets": "Minimum and GMM offsets of every magnetic bead, flags for suspicious offsets and the offset uncertainty.",
    "beads": "Bead table: type, tether type, offset, test result, inclusion.",
    "rotation_classification": "Automatic rotation-test classification: Spearman rho, p and z change per force plateau, reference z change, class.",
}

UNITS = [  # (regex on column name, unit); first match wins
    (r"^Magnet_Position$", "mm"),
    (r"^(Force|Force_Error)_", "pN"),
    (r"^(Kappa|Kappa_Error)_", "pN/nm"),
    (r"^(Gamma|Gamma_Error)_(PSD|AV|HV)$", "pN s/nm"),
    (r"^Gamma_Star_", "pN s/nm"),
    (r"^(Extension|Extension_Error|Extension_Mean|Extension_Mean_Error)$", "nm"),
    (r"^Offset", "nm"),
    (r"^(Method_Difference|Distance_From_Median)$", "nm"),
    (r"^(Z_Change|Reference_Z_Change)_", "nm"),
    (r"^Duration_s$", "s"),
    (r"^Sampling_Rate_Hz$", "Hz"),
    (r"^Fmax", "pN"),
    (r"^(l1|l2)", "mm"),
    (r"^F_(PSD|AV|HV)$", "pN"),
    (r"^F_(PSD|AV|HV)_Jackknife_SE$", "pN"),
    # plot data export
    (r"^(Force|Force_Error)$", "pN"),
    (r"^Tau$", "s"),
    (r"^Sigma$", "nm"),
    (r"^(Variance|Variance_Error)$", "nm²"),
    (r"^Frequency$", "Hz"),
    (r"^(PSD|PSD_Error)$", "nm²/Hz"),
    (r"^Z$", "nm"),
    (r"^Density$", "1/nm"),
    (r"^(Lp|Lc)$", "nm"),
    (r"^Bead_Radius_(Error_)?(PSD|AV|HV)$", "nm"),
]


def column_unit(name):
    for pattern, unit in UNITS:
        if re.search(pattern, name):
            return unit
    return ""


def _column(values):
    """A DataFrame column as an array h5py can store."""
    v = values.to_numpy()
    if v.dtype.kind in "biuf": # boolean, integer, unsigned integer, float
        return v
    v = np.array([x.name if isinstance(x, Enum) else ("" if x is None or (isinstance(x, float) and np.isnan(x)) else x)
                  for x in v], dtype=object)
    if all(isinstance(x, (bool, np.bool_)) for x in v):
        return v.astype(bool)
    if all(isinstance(x, (int, float, np.number)) and not isinstance(x, bool) for x in v):
        return v.astype(float)
    # fixed-length UTF-8: compresses (variable-length strings sit uncompressed on the heap)
    encoded = [str(x).encode() for x in v]
    return np.array(encoded, dtype=f"S{max(1, max(map(len, encoded), default=1))}")


def _write_table(group, name, df, descriptions=DESCRIPTIONS):
    columns = [str(c) for c in df.columns]
    arrays = [_column(df[c]) for c in df.columns]
    dtype = np.dtype([(c, a.dtype) for c, a in zip(columns, arrays)])
    data = np.empty(len(df), dtype=dtype)
    for c, a in zip(columns, arrays):
        data[c] = a
    ds = group.create_dataset(name, data=data, compression="gzip", shuffle=True)
    ds.attrs["description"] = descriptions.get(name, "")
    ds.attrs["columns"] = json.dumps(columns)
    ds.attrs["units"] = json.dumps({c: u for c in columns if (u := column_unit(c))})


def write_calibration_file(path, tables, attrs, session_json, fmt=FORMAT, version=FORMAT_VERSION,
                           descriptions=DESCRIPTIONS):
    """Write `tables` (name -> DataFrame) with root `attrs` and the session JSON."""
    with h5py.File(path, "w") as f:
        f.attrs.update({"format": fmt, "format_version": version,
                        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **attrs})
        f.create_dataset("session", data=session_json, dtype=h5py.string_dtype())
        group = f.create_group("tables")
        for name, df in tables.items():
            if df is not None and len(df.columns):
                _write_table(group, name, df, descriptions)


def read_table(path, name, fmt=FORMAT, version=FORMAT_VERSION):
    """One table of a calibration (or plot data) file as a DataFrame (strings decoded)."""
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != fmt:
            raise ValueError(f"{path}: not a {fmt} file")
        if int(f.attrs.get("format_version", 0)) > version:
            raise ValueError(f"{path}: written by a newer CALISTO version")
        if f"tables/{name}" not in f:
            raise ValueError(f"{path}: no table '{name}'")
        data = f[f"tables/{name}"][()]
    df = pd.DataFrame(data)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda x: x.decode() if isinstance(x, bytes) else x)
    return df


def write_csv_tables(path, tables):
    """The same tables as CSV files `<name>_<table>.csv` (secondary option)."""
    for name, df in tables.items():
        if df is not None and len(df.columns):
            df.to_csv(path.parent / f"{path.stem}_{name}.csv", index=False)
