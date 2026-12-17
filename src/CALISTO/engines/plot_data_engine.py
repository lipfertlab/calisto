# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Plot data export: the numbers behind every plot except the traces, for every bead and plateau, in one
HDF5 file (same writer as the calibration export). Long tables: one row per plotted point; fitted curves
are rows too, told apart by the "Series" column. Nothing here is new analysis: every value comes from
the engine function the page that draws it uses."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration_engine as ce
from . import export_engine, noisestability_engine as ne, parallel_fits, reference_engine as ref
from .engine import BeadType

FORMAT = "CALISTO plot data"
FORMAT_VERSION = 1

DESCRIPTIONS = {
    "reference_drift": "Reference beads page: Allan deviation of each reference bead minus the median of the used reference beads, per axis.",
    "noise_variance": "Noise test page: Allan (AV) and Hadamard (HV) variance of the calibration-axis trace (Series 'data'; 'Tested' marks the averaging times the noise test uses), the force fit (Series 'fit') and its normalised residuals (Series 'residual', in 'Residual').",
    "noise_psd": "Noise test page: power spectral density of the calibration-axis trace (Series 'data', with the normalised fit residual) and the force fit (Series 'fit').",
    "noise_alpha": "Noise test page: noise exponent alpha per octave averaging time; 'Tested' marks the times the noise test uses.",
    "z_distribution": "Noise test page: histogram (density) of the z trace (Series 'histogram') and the fitted skew-normal (Series 'fit').",
    "force_curve": "Forces per bead page: force per plateau and method against magnet position and extension. 'Extension' is the skew-normal location (force calibration, gamma check); the WLC is fitted against 'Extension_Mean'. 'Used' marks the plateaus in the curve.",
    "force_fits": "Forces per bead page: double-exponential fit against magnet position ('Curve' dexp, X in mm) and worm-like-chain fit against mean extension ('Curve' wlc, X in nm), per method, with their parameters on every row.",
    "gamma_check": "Forces per bead page: gamma self-consistency check per plateau and method: gamma/(gamma* C(extension)), the band it must fall in, and whether it counts and is inside.",
    "skipped": "Parts of the export that could not be computed, and why.",
}
DESCRIPTIONS.update({k: v for k, v in export_engine.DESCRIPTIONS.items() if k not in DESCRIPTIONS})


def _rows(**columns):
    """Long table from equal-length columns (scalars are repeated)."""
    n = max((len(v) for v in columns.values() if np.ndim(v)), default=1)
    return pd.DataFrame({k: (np.asarray(v) if np.ndim(v) else np.repeat(v, n)) for k, v in columns.items()})


def _plateau_tables(bead, bid, pid, used, psd_wanted=True):
    """Noise test tables of one bead at one plateau (runs in a worker process)."""
    key = {"#Bead_ID": bid, "Plateau": pid, "Used": used}
    trace, fs = bead.trace[bead.ax], bead.fs
    detail = ne.scale_detail(trace, fs)
    records = {}
    for method in ce.FORCE_METHODS:
        try:
            r = bead.plateau_record(method)
            if r.get("status") == "fitted":
                r["x_smooth"], r["y_smooth"] = ce.smooth_fit(method, r["x"], fs, r["g"], r["k"], bead.kT)
            records[method] = r
        except Exception:  # a failed fit leaves only the data rows, as on the page
            records[method] = {}
    variance, psd = [], []
    for method in ("AV", "HV"):
        taus, var, err = detail[method]
        tested = len(trace) / (taus * fs) > ne.MIN_AVERAGED_VALUES
        variance.append(_rows(**key, Method=method, Series="data", Tau=taus, Variance=var, Variance_Error=err,
                              Tested=tested))
        r = records[method]
        if r.get("status") == "fitted":
            variance.append(_rows(**key, Method=method, Series="fit", Tau=r["x_smooth"], Variance=r["y_smooth"]))
            variance.append(_rows(**key, Method=method, Series="residual", Tau=np.asarray(r["x"], float),
                                  Residual=np.asarray(r["residuals"], float)))
    r = records["PSD"]
    if psd_wanted and r.get("status") == "fitted":
        psd.append(_rows(**key, Series="data", Frequency=np.asarray(r["x"], float), PSD=np.asarray(r["y"], float),
                         PSD_Error=np.asarray(r["yerr"], float), Residual=np.asarray(r["residuals"], float)))
        psd.append(_rows(**key, Series="fit", Frequency=r["x_smooth"], PSD=r["y_smooth"]))
    taus, alpha, tested = detail["alpha"]
    centres, density, grid, pdf = ne.z_distribution(bead.trace[2])
    return {"noise_variance": variance, "noise_psd": psd,
            "noise_alpha": [_rows(**key, Tau=taus, Alpha=alpha, Tested=tested)],
            "z_distribution": [_rows(**key, Series="histogram", Z=centres, Density=density),
                               _rows(**key, Series="fit", Z=grid, Density=pdf)]}


def _bead_noise(beads, bid, use, psd_wanted=True):
    """Noise test tables of one bead over its plateaus (one worker task per bead)."""
    out = {}
    for pid, bead in enumerate(beads):
        for name, parts in _plateau_tables(bead, bid, pid, bool(use[pid]), psd_wanted).items():
            out.setdefault(name, []).extend(parts)
    return out


def _force_tables(bid, curve):
    """Forces per bead tables of one bead from calibration_engine.bead_curve."""
    use = curve["use"]
    force, fits, gamma = [], [], []
    for method in ce.FORCE_METHODS:
        f = curve["forces"][method]
        force.append(_rows(**{"#Bead_ID": bid}, Plateau=np.arange(len(use)), Used=use, Method=method,
                           Magnet_Position=curve["magpos"], Extension=curve["extension"],
                           Extension_Mean=curve["extension_mean"], Force=f[:, 0], Force_Error=f[:, 1]))
        for name, fit in curve["fits"][method].items():
            if name in ("dexp", "wlc") and fit is not None:
                params = {k: v for k, v in fit.items() if k not in ("x", "y")}
                fits.append(_rows(**{"#Bead_ID": bid}, Method=method, Curve=name, X=fit["x"], Force=fit["y"],
                                  **params))
        if curve["gamma"] is not None:
            g = curve["gamma"]["methods"][method]
            gamma.append(_rows(**{"#Bead_ID": bid}, Plateau=np.arange(len(use)), Used=use, Method=method,
                               Extension=curve["extension"], Gamma_Ratio=g["ratio"], Band=g["band"],
                               Counted=g["counted"], Inside=g["inside"], Gamma_Star=g["gamma_star"],
                               Passed=g["passed"]))
    return {"force_curve": force, "force_fits": fits, "gamma_check": gamma}


def _reference_drift(state_manager):
    """Allan deviation of each reference bead against the median of the used ones (Reference beads page)."""
    specs = state_manager.get_state("bead_specs")
    refs = np.flatnonzero((specs["Type"] == BeadType.REFERENCE).to_numpy())
    if len(refs) < 2:
        raise ValueError("fewer than two reference beads")
    pos, fs, plateaus = (state_manager.get_state(k) for k in ("bead_pos", "fsample", "plateaus"))
    mask = state_manager.get_state("mask_reference_glitches") is not False
    clean, _ = ref.masked_positions(pos, fs, refs, mask)
    longest = max((len(np.arange(pos.shape[0])[p]) for p in plateaus), default=pos.shape[0])
    ms = ref.tau_windows(clean.shape[0], fs, min(longest, pos.shape[0] / 10) / fs)  # as the page
    used = specs["Include"].to_numpy(bool)[refs]
    sigma = ref.drift_curves(clean, used if used.sum() >= 2 else np.ones(len(refs), bool), ms)
    return pd.concat([_rows(**{"#Bead_ID": int(b)}, Used=bool(used[j]), Axis="xyz"[ax], Tau=ms / fs,
                            Sigma=sigma[ax, :, j])
                      for j, b in enumerate(refs) for ax in range(sigma.shape[0])], ignore_index=True)


def plot_tables(state_manager, sample="", progress_callback=None, cancelled=lambda: False, psd=True):
    """Every plot table (name -> DataFrame) and the skipped parts (runs in a worker on a StateSnapshot).
    None when cancelled."""
    report = progress_callback or (lambda *_: None)
    tables, skipped = {}, []
    try:
        tables["reference_drift"] = _reference_drift(state_manager)
    except Exception as error:
        skipped.append(("reference_drift", str(error)))
    measurements = ce.prepare_multibeadmeasurement(state_manager)
    specs = state_manager.get_state("bead_specs")
    inclusion = state_manager.get_state("inclusion")
    magnetic = np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())
    parallel_fits.fill_caches(ce.magnetic_beads(measurements), cancelled=cancelled)
    if cancelled():
        return None
    cv = state_manager.get_state("bead_radius_cv") or ce.gamma_check.DEFAULT_CV
    temp = state_manager.get_state("temperature")
    parts = {}
    pool = parallel_fits._pool_executor()
    futures = [pool.submit(_bead_noise, [m[bid] for m in measurements], int(bid), inclusion[bid].copy(), psd)
               for bid in magnetic]
    try:
        for k, (bid, future) in enumerate(zip(magnetic, futures)):
            if cancelled():
                return None
            curve = ce.bead_curve([(m.mag_pos, m[bid]) for m in measurements], inclusion[bid], cv, temp, cancelled)
            if curve is None:
                return None
            skipped += [(f"bead {bid} {method} fits", note) for method in ce.FORCE_METHODS
                        for note in curve["fits"][method]["notes"]]
            for name, rows in {**future.result(), **_force_tables(int(bid), curve)}.items():
                parts.setdefault(name, []).extend(rows)
            report(int(100 * (k + 1) / len(magnetic)))
    finally:
        for future in futures:
            future.cancel()
    for name in ("noise_variance", "noise_psd", "noise_alpha", "z_distribution", "force_curve", "force_fits",
                 "gamma_check"):
        if parts.get(name):
            df = tables[name] = pd.concat(parts[name], ignore_index=True)
            for c in df.columns:  # a flag missing on some series (fit rows have no "Tested"): 1/0/NaN
                if df[c].dtype == object and df[c].dropna().map(lambda x: isinstance(x, (bool, np.bool_))).all():
                    df[c] = df[c].astype(float)
    params, model = state_manager.get_state("master_curve_params"), state_manager.get_state("master_curve_model")
    if params:
        try:
            master, _, _ = ce.calibration_tables(state_manager, sample, model, params)
            tables.update({k: v for k, v in master.items() if v is not None})
        except Exception as error:
            skipped.append(("master curve and review tables", str(error)))
    else:
        skipped.append(("master curve and review tables", "no master curve fitted yet"))
    if skipped:
        tables["skipped"] = pd.DataFrame(skipped, columns=["Part", "Reason"])
    return tables


def write_plot_data(path, tables, state_manager):
    """Write the tables to `path` (.h5) with the session, like the calibration export."""
    from . import session_engine
    path = Path(path).with_suffix(".h5")
    session = session_engine.session_dict(state_manager)
    export_engine.write_calibration_file(path, tables, {"calisto_version": session["calisto_version"],
                                                        "sample": path.stem},
                                         json.dumps(session, allow_nan=False), FORMAT, FORMAT_VERSION, DESCRIPTIONS)
    return path


def read_plot_table(path, name):
    return export_engine.read_table(path, name, FORMAT, FORMAT_VERSION)
