# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
from .engine import BeadType, MultiBeadMeasurement, water_viscosity
from . import parallel_fits
from .fit_engine import fit_double_exp_multiplicative, fit_wlc_multiplicative, wlcfunc
from .mtstats import mean_with_error
from . import gamma_check
import json
import yaml
from pathlib import Path
import pandas as pd

def _plateau_key(bead_pos, pl):
    samples = np.arange(bead_pos.shape[0])[pl]  # plateaus are index arrays or slices
    return int(samples[0]), int(samples[-1]), len(samples)


def _build_key(bead_pos, zmag_pos, reference_clean, offsets, refmask, include, options):
    """What a newly built plateau measurement depends on (besides its samples)."""
    return (id(bead_pos), id(zmag_pos), id(reference_clean), offsets.tobytes(), refmask.tobytes(),
            include[refmask].tobytes(), options)


def measurement_options(sm):
    """(fs, axis, R, kT, pendulum, radius_fit) of every plateau measurement. radius_fit = (CV, eta) on the
    long pendulum with a radius CV: R is fitted there with a log-normal prior; eta is the user's viscosity
    or water at the temperature. None elsewhere (nominal R)."""
    temperature, pendulum = sm.get_state("temperature"), sm.get_state("pendulum") or "short"
    cv, eta = sm.get_state("bead_radius_cv"), sm.get_state("viscosity")
    radius_fit = None
    if pendulum == "long" and cv and temperature is not None:
        radius_fit = (float(cv), float(eta) if eta else water_viscosity(temperature))
    kT = None if temperature is None else 1.3806503e-2 * temperature
    return (sm.get_state("fsample"), sm.get_state("axis"), sm.get_state("bead_radius"), kT, pendulum, radius_fit)


def _build_one(bead_pos, pl, zmag_pos, reference_clean, offsets, refmask, include_pid, options):
    """One plateau's MultiBeadMeasurement with the reference subtracted (pure; also runs in a worker)."""
    allBeads = np.arange(bead_pos.shape[1])
    # Advanced indexing owns only this plateau, leaving raw data untouched.
    traces = bead_pos[pl].transpose(1, 2, 0)
    if np.shares_memory(traces, bead_pos):
        traces = traces.copy()
    if reference_clean is not None:
        clean_beads, clean = reference_clean
        traces[clean_beads] = clean[pl].transpose(1, 2, 0)
    traces[:, 2, :] -= offsets[:, None]
    m = MultiBeadMeasurement(
        options[0], zmag_pos[pl].mean(), 0.0, options[1], traces,
        allBeads, allBeads[refmask], bead_radius=options[2], kT=options[3], pendulum=options[4], radius_fit=options[5],
    )
    for bid in allBeads:
        m[bid].good = bool(include_pid[bid])
    m.subtract_reference()
    m.revision = 0
    return m


def measurement_job(state_manager):
    """Arguments for build_measurements when prepare_multibeadmeasurement would build plateaus from the
    traces (new data, new plateaus), else None. Lets the pages do that slow part in a worker."""
    sm = state_manager
    plateaus, bead_pos, specs = sm.get_state("plateaus"), sm.get_state("bead_pos"), sm.get_state("bead_specs")
    if plateaus is None or bead_pos is None or specs is None or sm.get_state("mag_pos") is None:
        return None
    previous = getattr(sm, "_measurement_inputs", None)
    if (sm.get_state("measurements") is not None and previous is not None
            and previous[0][1] is plateaus and previous[0][0] is bead_pos and previous[0][2] is sm.get_state("mag_pos")
            and previous[0][3] is sm.get_state("reference_clean")
            and previous[5] == getattr(sm, "_measurement_source_revision", 0)):
        return None  # same sources: prepare only updates in place, which is fast
    types = specs["Type"].to_numpy()
    refmask = types == BeadType.REFERENCE
    if not refmask.any():
        return None
    offsets = np.nan_to_num(specs["Offset"].to_numpy(dtype=float))
    include = sm.get_state("inclusion") & specs["Include"].to_numpy()[:, None]
    options = measurement_options(sm)
    if None in options[:3] or include.shape[1] != len(plateaus):
        return None
    return (bead_pos, plateaus, sm.get_state("mag_pos"), sm.get_state("reference_clean"), offsets,
            refmask, include, options)


def build_measurements(bead_pos, plateaus, zmag_pos, reference_clean, offsets, refmask, include, options):
    """Build every plateau's measurement (worker job; the arguments come from measurement_job)."""
    key = _build_key(bead_pos, zmag_pos, reference_clean, offsets, refmask, include, options)
    return {(key, _plateau_key(bead_pos, pl)): _build_one(bead_pos, pl, zmag_pos, reference_clean, offsets,
                                                          refmask, include[:, pid], options)
            for pid, pl in enumerate(plateaus)}


def store_built_measurements(state_manager, built):
    """Hand measurements built in a worker to the next prepare_multibeadmeasurement (GUI thread)."""
    state_manager._built_measurements = {**getattr(state_manager, "_built_measurements", {}), **built}


def prepare_multibeadmeasurement(state_manager):

    measurements = state_manager.get_state("measurements")
    plateaus = state_manager.get_state("plateaus")
    zmag_pos = state_manager.get_state("mag_pos")
    bead_pos = state_manager.get_state("bead_pos")
    bead_spec = state_manager.get_state("bead_specs")
    # Offsets not set yet count as 0: the fits can start early, and a later offset is applied as a difference
    offsets = np.nan_to_num(bead_spec["Offset"].to_numpy(dtype=float))
    types = bead_spec["Type"].to_numpy().copy()
    refmask = types == BeadType.REFERENCE
    assert refmask.any(), "No reference beads found in bead_specs."
    include = state_manager.get_state("inclusion") & bead_spec["Include"].to_numpy()[:, None]
    options = measurement_options(state_manager)
    # reference beads with tracking glitches interpolated (Reference beads page), or None for the raw traces
    reference_clean = state_manager.get_state("reference_clean")
    sources = (bead_pos, plateaus, zmag_pos, reference_clean)
    source_revision = getattr(state_manager, "_measurement_source_revision", 0)
    previous = getattr(state_manager, "_measurement_inputs", None)
    reusable = (measurements is not None and previous is not None
                and previous[5] == source_revision
                and all(old is new for old, new in zip(previous[0], sources))
                and np.array_equal(previous[1], types)
                and np.array_equal(previous[2][refmask], offsets[refmask])
                and np.array_equal(previous[3][refmask], include[refmask]))
    if reusable:
        changed_offsets = offsets != previous[2]
        changed_selection = not np.array_equal(previous[3], include)
        changed_options = options != previous[4]
        for pid, m in enumerate(measurements):
            if changed_offsets.any():
                # Workers may still read old traces; publish a new owned array.
                m.traces = m.traces.copy()
                m.traces[:, 2, :] -= (offsets - previous[2])[:, None]
                for bid, bead in m.bead.items():
                    bead.trace = m.traces[bid]
                    if changed_offsets[bid]:
                        bead._extension = None
                        bead._force.clear()
                        if bead.ax == 2 or bead.lever():  # the fits use z (axis z, or L on the long pendulum)
                            bead._EoMparams.clear()
            m.fs, m.ax, m.radius, m.kT, m.pendulum, m.radius_fit = options
            for bid, bead in m.bead.items():
                bead.good = bool(include[bid, pid])
                if changed_options:
                    bead.fs, bead.ax, bead.radius, bead.kT, bead.pendulum, bead.radius_fit = options
                    bead._EoMparams.clear()
                    bead._force.clear()
            if changed_options or changed_selection or changed_offsets.any():
                if changed_options or (changed_offsets.any() and (options[1] == 2 or options[4] == "long")):
                    m.fit_failures.clear()
                m.extension.clear()
                m.force.clear()
                m.kappa.clear()
                m.gamma.clear()
                m.revision = getattr(m, "revision", 0) + 1
    else:
        allBeads = np.arange(bead_pos.shape[1])
        refbeads = allBeads[refmask]
        # plateaus edited by hand: keep the fits of every plateau whose samples did not change
        same_inputs = (measurements is not None and previous is not None and len(previous) > 6
                       and previous[6] == getattr(state_manager, "_measurement_data_revision", 0)
                       and previous[0][0] is bead_pos and previous[0][2] is zmag_pos
                       and previous[0][3] is reference_clean
                       and np.array_equal(previous[1], types) and np.array_equal(previous[2], offsets)
                       and previous[4] == options and len(previous[0][1]) == len(measurements)
                       and np.array_equal(previous[3][refmask], include[refmask]))
        key = lambda pl: _plateau_key(bead_pos, pl)
        kept = {key(pl): m for pl, m in zip(previous[0][1], measurements)} if same_inputs else {}
        built = getattr(state_manager, "_built_measurements", {})  # from build_measurements in a worker
        build_key = _build_key(bead_pos, zmag_pos, reference_clean, offsets, refmask, include, options)
        measurements = []
        for pid, pl in enumerate(plateaus):
            m = kept.get(key(pl))
            if m is not None:
                for bid in allBeads:
                    m[bid].good = bool(include[bid, pid])
                m.extension.clear()
                m.force.clear()
                m.kappa.clear()
                m.gamma.clear()
                m.revision = getattr(m, "revision", 0) + 1
                measurements.append(m)
                continue
            m = built.get((build_key, key(pl)))
            if m is None:
                m = _build_one(bead_pos, pl, zmag_pos, reference_clean, offsets, refmask, include[:, pid], options)
            for bid in allBeads:
                m[bid].good = bool(include[bid, pid])
            measurements.append(m)
        state_manager._built_measurements = {}
        state_manager.set_state("measurements", measurements)
    state_manager._measurement_inputs = (sources, types, offsets, include.copy(), options, source_revision,
                                         getattr(state_manager, "_measurement_data_revision", 0))
    if state_manager.get_state("measurements_outdated", True):
        state_manager.set_state("measurements_outdated", False)
    return measurements


def two_term_exp(x, fmax, l1, l2, c):
    return fmax * (c * np.exp(-x / l1) + (1 - c) * np.exp(-x / l2))


def single_exp(x, fmax, l1):
    return fmax * np.exp(-x / l1)


FORCE_METHODS = ("PSD", "AV", "HV")


def usable_force_points(forces):
    """Mask of force points a calibration fit can use: finite and F > 0.

    F <= 0 comes from an extension <= 0 (wrong offset or reference) and has no
    physical meaning; the multiplicative fits must leave it out.
    """
    forces = np.asarray(forces, dtype=float).reshape(-1, 2)
    return np.isfinite(forces).all(axis=1) & (forces[:, 0] > 0)


def bead_force_curve(plateaus, methods=FORCE_METHODS):
    """Extension and force of one bead at each plateau.

    plateaus: list of (mag_pos, SingleBeadMeasurement).
    A failed fit at one plateau gives NaN for that point and an entry in
    `failures` (plateau index in `plateaus`, method, message); it never aborts the bead.
    """
    parallel_fits.fill_caches([bead for _, bead in plateaus])
    magpos = np.array([mp for mp, _ in plateaus], dtype=float)
    extension = np.array([bead.get_extension()["mean"] for _, bead in plateaus], dtype=float)
    forces = {method: np.full((len(plateaus), 2), np.nan) for method in methods}
    failures = []
    for k, (mp, bead) in enumerate(plateaus):
        for method in methods:
            try:
                forces[method][k] = bead.get_force(method)
            except np.linalg.LinAlgError as error:
                failures.append((k, method, str(error)))
    return magpos, extension, forces, failures


def _noise_test(state_manager, bid, pid):
    """Noise-test result of magnetic bead `bid` at plateau `pid` (state "stability" is indexed by magnetic rank)."""
    from .noisestability_engine import current_stability
    stability = current_stability(state_manager)
    magnetic = np.flatnonzero((state_manager.get_state("bead_specs")["Type"] == BeadType.MAGNETIC).to_numpy())
    rid = int(np.searchsorted(magnetic, bid))
    if stability is None:
        return {"noise_test": None, "noise_alpha": np.nan}
    return {"noise_test": stability["method"], "noise_stable": bool(stability["stable"][rid, pid]),
            "noise_alpha": stability["alpha"][rid, pid]}


def exclusion_category(state_manager, bid, pid):
    """Why a plateau is out of the force curve: "" (in), "bead", "noise" or "user"."""
    if not state_manager.get_state("bead_specs")["Include"].iloc[bid]:
        return "bead"
    if state_manager.get_state("inclusion")[bid, pid]:
        return ""
    noise = _noise_test(state_manager, bid, pid)
    return "noise" if noise["noise_test"] and not noise["noise_stable"] else "user"


def plateau_record(state_manager, bid, pid, method):
    """Fit record of magnetic bead `bid` (0-based) at plateau `pid`, with why it is in or out.

    Adds to SingleBeadMeasurement.plateau_record: bead and plateau index, magnet
    position, whether the point enters the force curve, and the exclusion reason.
    Excluded plateaus are fitted too, so they can be inspected.
    """
    bead_spec = state_manager.get_state("bead_specs")
    if bead_spec["Type"].iloc[bid] != BeadType.MAGNETIC:
        raise ValueError(f"Bead index {bid} is not a magnetic bead")
    measurement = prepare_multibeadmeasurement(state_manager)[pid]
    record = measurement[bid].plateau_record(method)
    record.update(bead=bid, plateau=pid, mag_pos=measurement.mag_pos,
                  noise_test=None, noise_alpha=np.nan)

    record.update(_noise_test(state_manager, bid, pid))
    category = exclusion_category(state_manager, bid, pid)
    exclusion = {"": "", "bead": "bead excluded", "user": "plateau excluded by the user"}.get(category)
    if category == "noise":
        from .noisestability_engine import TEST_NAME
        alpha = record["noise_alpha"]
        detail = f"α = {alpha:g}" if np.isfinite(alpha) else "trace too short or flat to classify"
        exclusion = (f"rejected by the noise test ({detail})" if record['noise_test'] == TEST_NAME else
                     f"rejected by the earlier {record['noise_test']} noise test ({detail})")
    record.update(included=not exclusion and record["status"] == "fitted", exclusion=exclusion)

    check = bead_gamma_check(prepare_multibeadmeasurement(state_manager), bid, state_manager)
    this = check["methods"][method]
    record.update(gamma_star=this["gamma_star"], gamma_ratio=this["ratio"][pid], gamma_band=this["band"][pid],
                  gamma_counted=bool(this["counted"][pid]), gamma_inside=bool(this["inside"][pid]),
                  gamma_share=this["share"], gamma_method_passed=this["passed"],
                  gamma_bead_passed=check["passed"])
    return record


def _fit_curves(magpos, extension, force, usable, temp):
    """Double-exponential fit against magnet position and WLC fit against extension of one method's points.

    extension: the mean extension of each plateau (the WLC describes the mean; the skew-normal location
    sits above the mean at high force and would bias L_p up and L_c down).

    Returns {"dexp": {...} or None, "wlc": {...} or None, "notes": [str]}; a failed fit is a note, not an error.
    """
    out = {"dexp": None, "wlc": None, "notes": []}
    n = int(usable.sum())
    if n < 4:
        if n or len(force):
            out["notes"].append(f"only {n} usable point(s), no fit")
        return out
    x, f, xi = magpos[usable], force[usable], extension[usable]
    try:
        fit = fit_double_exp_multiplicative(x, f)
        grid = np.linspace(x.min(), x.max(), 300)
        out["dexp"] = {"x": grid, "y": two_term_exp(grid, fit["Fmax"], fit["tau_fast"], fit["tau_slow"], fit["c"]),
                       "Fmax": fit["Fmax"], "l1": fit["tau_fast"], "l2": fit["tau_slow"], "c": fit["c"]}
    except Exception as error:
        out["notes"].append(f"double-exponential fit failed ({error})")
    try:
        Lp, Lc = fit_wlc_multiplicative(xi, f, temp)
        grid = np.linspace(xi.min(), xi.max(), 300)
        y = wlcfunc(grid, Lp, Lc, temp)
        keep = (y < f.max()) & (grid > 0) & (grid < Lc)  # the WLC is defined for 0 < extension < L_c
        out["wlc"] = {"x": grid[keep], "y": y[keep], "Lp": Lp, "Lc": Lc}
    except Exception as error:
        out["notes"].append(f"WLC fit failed ({error})")
    return out


def bead_curve(plateaus, use, cv, temp, cancelled=lambda: False):
    """Everything the Forces per bead page shows for one bead (plain inputs; runs in a worker).

    plateaus: list of (mag_pos, SingleBeadMeasurement), every plateau of the bead; use: which of them
    enter the curve (plateau ticks). Excluded plateaus are fitted and returned too, so they can be shown.
    Curve fits use the plateaus in use with finite F > 0; the gamma check counts the plateaus in use.
    """
    parallel_fits.fill_caches([bead for _, bead in plateaus], cancelled=cancelled)  # in parallel processes
    if cancelled():
        return None
    magpos, extension, forces, failures = bead_force_curve(plateaus)
    extension_mean = np.array([mean_with_error(bead.trace[2])[0] for _, bead in plateaus], dtype=float)
    use = np.asarray(use, bool)
    fits = {}
    for method in FORCE_METHODS:
        usable = usable_force_points(forces[method]) & use
        fits[method] = _fit_curves(magpos, extension_mean, forces[method][:, 0], usable, temp)
    beads = [bead for _, bead in plateaus]
    check = gamma_check.bead_check(extension, _gammas(beads), beads[0].radius, cv, use) if beads else None
    return {"magpos": magpos, "extension": extension, "extension_mean": extension_mean, "forces": forces,
            "failures": failures, "fits": fits, "gamma": check, "use": use}


def _gammas(beads):
    """Friction coefficient gamma of each plateau per method (NaN where the fit failed: counts as outside)."""
    gammas = {}
    for method in parallel_fits.FORCE_METHODS:
        gammas[method] = []
        for bead in beads:
            try:
                gammas[method].append(bead.get_EoM_parameters(method)[1][0])
            except np.linalg.LinAlgError:
                gammas[method].append(np.nan)
    return gammas


def bead_gamma_check(measurements, bid, state_manager):
    """γ self-consistency of bead `bid` over its included plateaus (see gamma_check).

    Plateaus excluded by the user or the noise test do not count; excluding the
    whole bead does not change its check, so excluded beads can still be judged.
    """
    beads = [m[bid] for m in measurements]
    parallel_fits.fill_caches(beads)
    xi = [bead.get_extension()["mean"] for bead in beads]
    gammas = _gammas(beads)
    cv = state_manager.get_state("bead_radius_cv") or gamma_check.DEFAULT_CV  # stored as None until set
    use = state_manager.get_state("inclusion")[bid]
    return gamma_check.bead_check(xi, gammas, beads[0].radius, cv, use)


def get_all_forces_v_magpos(state_manager):
    measurements = prepare_multibeadmeasurement(state_manager)
    return compute_forces_from_measurements(measurements, state_manager)


def magnetic_beads(measurements, only_included=False):
    """All magnetic-bead measurements (every plateau), optionally only the included ones."""
    return [bead for m in measurements for bead in m.bead.values()
            if not bead.refbead and (bead.good or not only_included)]


def precompute_fits(measurements, need_ext, cancelled, progress_callback=None):
    """Background job: fit every magnetic bead at every plateau (excluded ones too)."""
    report = None
    if progress_callback:
        report = lambda done, total: progress_callback(int(100 * done / max(total, 1)), f"{done} of {total}")
    return parallel_fits.fill_caches(magnetic_beads(measurements), need_ext, report, cancelled)


def compute_forces_from_measurements(measurements, state_manager):
    """Compute forces vs magpos from pre-built measurements.

    This is the pure-computation part of get_all_forces_v_magpos,
    safe to call from a worker thread (no set_state calls).
    """
    parallel_fits.fill_caches(magnetic_beads(measurements, only_included=True))
    fullmagpos = np.array([])
    fullforces = {"PSD": [], "AV": [], "HV": []}
    # import time as _time

    # _t0 = _time.perf_counter()
    for m in measurements:
        for method in ["PSD", "AV", "HV"]:
            force = m.get_forces(method)
            if force.size == 0:
                continue
            fullforces[method].append(force)
        magpos = m.mag_pos * np.ones(force.shape[0])
        fullmagpos = np.hstack((fullmagpos, magpos))
    # print(f"[TIMER] force loop: {_time.perf_counter() - _t0:.3f}s", flush=True)
    extmagpos = state_manager.get_state("ext_mag_pos")
    if extmagpos is not None:
        fullmagpos = np.hstack((extmagpos, fullmagpos))

    for method in ["PSD", "AV", "HV"]:
        fullforces[method] = np.vstack(fullforces[method])
        
    extforces = state_manager.get_state("ext_forces")
    if extforces is not None:
        for method in ["PSD", "AV", "HV"]:
            fullforces[method] = np.vstack((extforces[method], fullforces[method]))

    return fullmagpos, fullforces, measurements


def export_calibration(method, path, state_manager, write_csv=False):
    """Write `<name>.h5` (all tables, session) and `<name>.yaml` (human-readable curve).

    With `write_csv`, the tables are also written as `<name>_<table>.csv`.
    """
    from . import export_engine, session_engine
    path = Path(path)
    fitparams = state_manager.get_state("master_curve_params", None)
    if not fitparams or method not in fitparams:
        raise ValueError(f"No master curve fit available for {method}.")
    fitmodel = state_manager.get_state("master_curve_model", None)
    if fitmodel not in ("Double Exponential", "Single Exponential"):
        raise ValueError(f"Unknown fit model: {fitmodel}")
    sample = path.stem
    tables, params, curves = calibration_tables(state_manager, sample, fitmodel, fitparams)
    session = session_engine.session_dict(state_manager)
    export_engine.write_calibration_file(
        path.with_suffix(".h5"), tables,
        {"calisto_version": session["calisto_version"], "sample": sample,
         "calibration_method": method, "model": fitmodel},
        json.dumps(session, allow_nan=False))
    _write_calibration_yaml(path.with_suffix(".yaml"), method, fitmodel, fitparams[method],
                            params, curves, session["calisto_version"])
    if write_csv:
        export_engine.write_csv_tables(path, tables)


def calibration_tables(state_manager, sample, fitmodel, fitparams):
    """The tables of the calibration export (plateaus, master curve, rejections, beads, ...), with the
    master-curve parameters and curves the YAML summary repeats."""
    own, checks = export_all_bead_data(None, state_manager)
    own.insert(0, "Sample", sample)
    ext = state_manager.get_state("ext_plateaus")
    plateaus = own if ext is None else pd.concat([own, ext], ignore_index=True)
    master = {m: master_curve(fitmodel, p) for m, p in fitparams.items()}
    params, curves, per_bead = master_curve_uncertainty(plateaus, fitmodel, state_manager.get_state("master_curve_force_ub"))
    by_plateau, by_bead = rejection_summary(own)
    tables = {
        "plateaus": plateaus,
        "master_curve_parameters": params,
        "master_curve_curve": curves,
        "master_curve_beads": per_bead,
        "scale_factors": scale_factors(own, master, checks),
        "rejections_by_plateau": by_plateau,
        "rejections_by_bead": by_bead,
        "beads": state_manager.get_state("bead_specs").reset_index(names="#Bead_ID"),
        "rotation_classification": state_manager.get_state("rotation_classification"),
    }
    if state_manager.get_state("offset_traces", None) is not None:
        from .offset_engine import batch_offsets
        tables["offsets"] = batch_offsets(state_manager)
    return tables, params, curves


def _write_calibration_yaml(path, method, fitmodel, fitparams, params, curves, calisto_version):
    """Human-readable master curve: model, parameters with uncertainties, curve table."""
    row = params.set_index("Method").loc[method] if method in set(params.get("Method", [])) else None
    se = lambda k: float(row[f"{k}_Jackknife_SE"]) if row is not None else None
    if fitmodel == "Double Exponential":
        out = {"Model": r"$ F(z) = F_{max} (c e^{-z/a} + (1-c) e^{-z/b}) $",
               "F_{max}": float(fitparams[0]), "a": float(fitparams[1]),
               "b": float(fitparams[2]), "c": float(fitparams[3])}
        errors = {"F_{max}": se("Fmax"), "a": se("l1"), "b": se("l2"), "c": se("c")}
    else:
        out = {"Model": r"$ F(z) = F_{max} e^{-z/l} $", "F_{max}": float(fitparams[0]), "l": float(fitparams[1])}
        errors = {"F_{max}": se("Fmax"), "l": se("l1")}
    out.update({
        "Calibration_method": method,
        "Force_unit": "pN",
        "Length_unit": "mm",
        "Jackknife_standard_errors": errors,
        "Number_of_beads": int(row["N_Beads"]) if row is not None else None,
        "New_bead_RMS_log_ratio": float(row["CV_RMS_Log_Ratio"]) if row is not None else None,
        "CALISTO_version": calisto_version,
    })
    if f"F_{method}" in curves:
        out["Curve"] = {
            "columns": ["Magnet_Position [mm]", "Force [pN]", "Force_Jackknife_SE [pN]"],
            "rows": [[round(float(x), 4), float(f), float(e)] for x, f, e in
                     zip(curves["Magnet_Position"], curves[f"F_{method}"], curves[f"F_{method}_Jackknife_SE"])],
        }
    with open(path, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None, width=120)


class StateSnapshot:
    """Read-only copy of the state for a worker: get_state as on the StateManager; set_state stays local.

    Taken on the GUI thread after prepare_multibeadmeasurement, so a prepare inside the worker reuses the
    same measurements without rebuilding them.
    """

    def __init__(self, state_manager):
        self._state = dict(state_manager._state)
        for name in ("_measurement_inputs", "_measurement_source_revision", "_measurement_data_revision"):
            if hasattr(state_manager, name):
                setattr(self, name, getattr(state_manager, name))

    def get_state(self, key, default=None):
        return self._state.get(key, default)

    def set_state(self, key, value):
        self._state[key] = value


def export_all_bead_data(path, state_manager):
    """Per-plateau table of every magnetic bead (excluded plateaus too) and the gamma checks."""
    measurements = prepare_multibeadmeasurement(state_manager)
    include = state_manager.get_state("inclusion")
    type = state_manager.get_state("bead_specs")["Type"].to_numpy()
    nbeads = len(type)
    all_bead_data = []

    parallel_fits.fill_caches(magnetic_beads(measurements))  # excluded plateaus are exported too
    checks = {bid: bead_gamma_check(measurements, bid, state_manager)
              for bid in range(nbeads) if type[bid] != BeadType.REFERENCE}
    for pid, m in enumerate(measurements):
        for bead_id in range(nbeads):
            if type[bead_id] == BeadType.REFERENCE:
                continue
            bead = m[bead_id]
            extension = bead.get_extension()
            bead_data = {
                "#Bead_ID": bead_id,
                "Plateau": pid + 1,
                "Magnet_Position": m.mag_pos,
                "Included": bool(include[bead_id, pid] and bead.good),
                "Exclusion": exclusion_category(state_manager, bead_id, pid),
                "N_Samples": bead.trace.shape[1],
                "Duration_s": bead.trace.shape[1] / bead.fs,
                "Sampling_Rate_Hz": bead.fs,
                "Extension": extension["mean"],
                "Extension_Error": extension["stderr"],
            }
            # sample mean of the same offset-corrected z trace, for comparison with ξ
            bead_data["Extension_Mean"], bead_data["Extension_Mean_Error"] = mean_with_error(bead.trace[2])
            for method in ("PSD", "AV", "HV"):
                error = ""
                try:
                    (k, k_err), (g, g_err), params = bead.get_EoM_parameters(method)
                    force, force_err = bead.get_force(method)
                except np.linalg.LinAlgError as failure:  # failed fit: NaN, the other methods are still exported
                    k = k_err = g = g_err = force = force_err = np.nan
                    params = {}
                    error = str(failure) or "fit failed"
                bead_data.update({
                    f"Fit_Error_{method}": error,
                    f"Force_{method}": force, f"Force_Error_{method}": force_err,
                    f"Kappa_{method}": k, f"Kappa_Error_{method}": k_err,
                    f"Gamma_{method}": g, f"Gamma_Error_{method}": g_err,
                    # white tracking noise per frame (nm) fitted with its reference-bead prior; NaN without one
                    f"Tracking_Noise_{method}": params.get("e", np.nan),
                    f"Tracking_Noise_Error_{method}": params.get("e_error", np.nan),
                    f"Tracking_Noise_Pull_{method}": params.get("noise_pull", np.nan),
                    f"Bead_Radius_{method}": params.get("R", np.nan),
                    f"Bead_Radius_Error_{method}": params.get("R_error", np.nan),
                    f"Bead_Radius_Pull_{method}": params.get("radius_pull", np.nan),
                })
            for method, check in checks[bead_id]["methods"].items():
                bead_data.update({
                    f"Gamma_Ratio_{method}": check["ratio"][pid],
                    f"Gamma_Band_{method}": check["band"][pid],
                    f"Gamma_Inside_{method}": bool(check["inside"][pid]) if check["counted"][pid] else None,
                    f"Gamma_Check_{method}": check["passed"],
                })
            bead_data["Gamma_Check"] = checks[bead_id]["passed"]
            all_bead_data.append(bead_data)
    return pd.DataFrame(all_bead_data), checks


def master_curve(model, params):
    """Master curve F(magnet position) of one method from its stored fit parameters."""
    if model == "Double Exponential":
        return lambda x: two_term_exp(x, *params[:4])
    if model == "Single Exponential":
        return lambda x: single_exp(x, *params[:2])
    raise ValueError(f"Unknown fit model: {model}")


def scale_factors(df, master, checks):
    """Per-bead scale factor s of the master curve, F_bead = s · F_master, for each method.

    Weighted least squares with one parameter (PDG Review of Particle Physics,
    Statistics, Eqs. 40.22-40.23): s = Σ F_b F_M / σ² / Σ F_M² / σ², u(s) = (Σ F_M² / σ²)^(-1/2),
    σ the force fit error. Only included beads and their included, fitted plateaus.
    χ²/(N-1) is reported. γ*³ relative to the median of the included beads is proportional to 
    the bead volume (γ* = 6πηR, η the same for all beads of a session).
    """
    rows = []
    for bid, rows_b in df[df["Exclusion"] == ""].groupby("#Bead_ID"):
        row = {"#Bead_ID": bid}
        for method, curve in master.items():
            used = rows_b[rows_b[f"Force_{method}"].notna()]
            y, sigma = used[f"Force_{method}"].to_numpy(), used[f"Force_Error_{method}"].to_numpy()
            h, w = curve(used["Magnet_Position"].to_numpy()), 1 / sigma**2
            s = (w * y * h).sum() / (w * h * h).sum() if len(y) else np.nan
            chi2 = (w * (y - s * h) ** 2).sum() / (len(y) - 1) if len(y) > 1 else np.nan
            row.update({f"Scale_{method}": s, f"Scale_Error_{method}": (w * h * h).sum() ** -0.5 if len(y) else np.nan,
                        f"Reduced_Chi2_{method}": chi2, f"N_{method}": len(y),
                        f"Gamma_Star_{method}": checks[bid]["methods"][method]["gamma_star"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    for method in master:
        if len(out):
            out[f"Rel_Volume_{method}"] = (out[f"Gamma_Star_{method}"] / out[f"Gamma_Star_{method}"].median()) ** 3
    return out


def rejection_summary(df):
    """Rejection counts from the per-plateau export table, per plateau and per bead.

    Exclusion reasons (user, noise test, bead excluded) are exclusive. Failed fits
    and γ-check results are counted on the plateaus that are otherwise included,
    so they show what the fits and the γ check add to the exclusions.
    """
    df = df.assign(**{
        "excluded_bead": df["Exclusion"] == "bead",
        "excluded_noise": df["Exclusion"] == "noise",
        "excluded_user": df["Exclusion"] == "user",
        "in_analysis": df["Exclusion"] == "",
    })
    for method in parallel_fits.FORCE_METHODS:
        df[f"fit_failed_{method}"] = df["in_analysis"] & df[f"Force_{method}"].isna()
        df[f"gamma_outside_{method}"] = df["in_analysis"] & (df[f"Gamma_Inside_{method}"] == False)  # noqa: E712
    df["gamma_bead_failed"] = df["in_analysis"] & ~df["Gamma_Check"].astype(bool)
    counts = ["excluded_bead", "excluded_noise", "excluded_user", "in_analysis",
              *[f"fit_failed_{m}" for m in parallel_fits.FORCE_METHODS],
              *[f"gamma_outside_{m}" for m in parallel_fits.FORCE_METHODS], "gamma_bead_failed"]

    def summarize(keys, first):
        g = df.groupby(keys, sort=True)
        out = g[counts].sum().astype(int)
        out.insert(0, "n_plateaus", g.size())
        for col in ("excluded_bead", "excluded_noise", "excluded_user"):
            out[f"fraction_{col}"] = out[col] / out["n_plateaus"]
        out = out.join(g[first].first()) if first else out
        return out.reset_index()

    by_plateau = summarize(["Magnet_Position"], ["Duration_s", "N_Samples", "Sampling_Rate_Hz"])
    by_bead = summarize(["#Bead_ID"], [])
    return by_plateau, by_bead


# (column, label) in the order they are counted: each plateau falls in the first that applies
REJECTION_REASONS = (("bead", "Bead not used"), ("user", "Unticked by the user"), ("noise", "Noise test"),
                     ("fit", "A fit failed (PSD, AV or HV)"), ("gamma", "Used; outside the gamma band"))


def rejection_by_position(df):
    """Fraction of plateaus per magnet position, by reason (one reason per plateau, REJECTION_REASONS order),
    from the per-plateau export table. "gamma" plateaus are used but outside the gamma band in at least one
    method (plateaus the gamma check skips, e.g. too close to the surface, are not counted). Positions within
    0.01 mm (the magnet returning to a position) are one bar."""
    df = df.assign(Magnet_Position=df["Magnet_Position"].round(2))
    included = df["Exclusion"] == ""
    fit = included & df[[f"Force_{m}" for m in FORCE_METHODS]].isna().any(axis=1)
    gamma = included & ~fit & (df[[f"Gamma_Inside_{m}" for m in FORCE_METHODS]] == False).any(axis=1)  # noqa: E712
    reason = pd.Series("", index=df.index)
    for key in ("bead", "user", "noise"):
        reason[df["Exclusion"] == key] = key
    reason[fit], reason[gamma] = "fit", "gamma"
    g = pd.get_dummies(reason).reindex(columns=[k for k, _ in REJECTION_REASONS], fill_value=False)
    out = g.groupby(df["Magnet_Position"]).mean()
    out.insert(0, "n_plateaus", df.groupby("Magnet_Position").size())
    return out.reset_index()


def read_force_calibration_file(path):
    """Plateaus used for the master curve in an exported `.h5` file (Exclusion empty)."""
    from .export_engine import read_table
    df = read_table(path, "plateaus")
    return df[df["Exclusion"] == ""].reset_index(drop=True)


def load_force_calibration_data(path, state_manager):
    """Add the beads of an exported calibration file to the master curve data."""
    from .engine import record_data_file
    new = read_force_calibration_file(path)
    ext = state_manager.get_state("ext_plateaus")
    ext = new if ext is None else pd.concat([ext, new], ignore_index=True).drop_duplicates(ignore_index=True)
    state_manager.set_state("ext_plateaus", ext)
    state_manager.set_state("ext_mag_pos", ext["Magnet_Position"].to_numpy(float))
    state_manager.set_state("ext_forces", {m: ext[[f"Force_{m}", f"Force_Error_{m}"]].to_numpy(float)
                                           for m in ("PSD", "AV", "HV")})
    n = sum(r.startswith("import_") for r in (state_manager.get_state("data_files") or {}))
    record_data_file(state_manager, f"import_{n + 1}", path)


def clear_external_force_calibration_data(state_manager):
    """
    Clear external force calibration data from the state manager
    :param state_manager: StateManager instance
    :return: None
    """
    state_manager.delete_state("ext_mag_pos")
    state_manager.delete_state("ext_forces")
    state_manager.delete_state("ext_plateaus")
    files = state_manager.get_state("data_files") or {}
    state_manager.set_state("data_files", {r: v for r, v in files.items() if not r.startswith("import_")})


def _fit_master(model, x, y):
    """(parameter dict, curve) of the master-curve fit, as in the master-curve window."""
    from . import fit_engine as fit
    if model == "Double Exponential":
        r = fit.fit_double_exp_multiplicative(x, y)
        params = {"Fmax": r["Fmax"], "l1": r["tau_fast"], "l2": r["tau_slow"], "c": r["c"]}
        return params, master_curve(model, [params["Fmax"], params["l1"], params["l2"], params["c"]])
    if model == "Single Exponential":
        r = fit.fit_single_exp_multiplicative(x, y)
        params = {"Fmax": r["A"], "l1": r["tau"]}
        return params, master_curve(model, [params["Fmax"], params["l1"]])
    raise ValueError(f"Unknown fit model: {model}")


def master_curve_uncertainty(df, model, force_ub=None, n_grid=50):
    """Leave-one-bead-out analysis of the master curve, per force method.

    Points: included plateaus of included beads with F > 0 (and F < force_ub, the fit
    range of the master-curve window). For each bead, the curve is refitted without it.
    Jackknife standard error over the n refits (Efron & Tibshirani 1993, Ch. 11):
    sqrt((n-1)/n * sum (theta_i - mean)^2),
    for the parameters and pointwise for F(x). Prediction error of a left-out bead:
    log(F_measured / F_curve without that bead): cross-validatory assessment with one bead
    as the omitted item (Stone 1974, J. R. Stat. Soc. B 36, Sec. 2 III). "Unfiltered" adds the plateaus rejected
    by the noise test only and reports the relative change of the curve.

    Returns (parameters table, curve table on a magnet-position grid, per-bead table).
    """
    params_rows, bead_rows = [], []
    df = df.copy()
    if "Sample" in df:  # beads of different samples are different beads
        df["#Bead_ID"] = df["Sample"].astype(str) + "/" + df["#Bead_ID"].astype(str)
    used = df[df["Exclusion"] == ""]
    unfiltered = df[df["Exclusion"].isin(["", "noise"])]
    lo, hi = used["Magnet_Position"].min(), used["Magnet_Position"].max()
    grid = np.linspace(lo, hi, n_grid)
    curves = pd.DataFrame({"Magnet_Position": grid})
    for method in ("PSD", "AV", "HV"):
        def points(frame):
            f = frame[f"Force_{method}"]
            keep = f.notna() & (f > 0) & (f < force_ub if force_ub is not None else True)
            return frame[keep]
        pts = points(used)
        beads = sorted(pts["#Bead_ID"].unique())
        if len(beads) < 3:
            continue
        full, full_curve = _fit_master(model, pts["Magnet_Position"].to_numpy(), pts[f"Force_{method}"].to_numpy())
        loo, loo_curves = [], []
        for b in beads:
            train, test = pts[pts["#Bead_ID"] != b], pts[pts["#Bead_ID"] == b]
            p, curve = _fit_master(model, train["Magnet_Position"].to_numpy(), train[f"Force_{method}"].to_numpy())
            loo.append(p)
            loo_curves.append(curve(grid))
            r = np.log(test[f"Force_{method}"].to_numpy() / curve(test["Magnet_Position"].to_numpy()))
            bead_rows.append({"Method": method, "#Bead_ID": b, "N": len(r),
                              "Mean_Log_Ratio": r.mean(), "RMS_Log_Ratio": np.sqrt(np.mean(r ** 2))})
        n = len(beads)
        jack = lambda v: np.sqrt((n - 1) / n * np.sum((v - v.mean(axis=0)) ** 2, axis=0))
        row = {"Method": method, "N_Beads": n, "N_Points": len(pts)}
        for k in full:
            row[k] = full[k]
            row[f"{k}_Jackknife_SE"] = jack(np.array([p[k] for p in loo]))
        mine = [r for r in bead_rows if r["Method"] == method]
        row["CV_RMS_Log_Ratio"] = np.sqrt(sum(x["RMS_Log_Ratio"] ** 2 * x["N"] for x in mine) / sum(x["N"] for x in mine))
        unf = points(unfiltered)
        row["N_Points_Unfiltered"] = len(unf)
        curves[f"F_{method}"] = full_curve(grid)
        curves[f"F_{method}_Jackknife_SE"] = jack(np.array(loo_curves))
        if len(unf) > len(pts):
            _, unf_curve = _fit_master(model, unf["Magnet_Position"].to_numpy(), unf[f"Force_{method}"].to_numpy())
            curves[f"F_{method}_Unfiltered_Rel_Diff"] = unf_curve(grid) / full_curve(grid) - 1
        else:
            curves[f"F_{method}_Unfiltered_Rel_Diff"] = 0.0
        params_rows.append(row)
    return pd.DataFrame(params_rows), curves, pd.DataFrame(bead_rows)



MASTER_MODELS = ("Double Exponential", "Single Exponential")
THIS_SESSION = "This session"


def master_analysis(own, ext, checks, force_ub, cancelled=lambda: False):
    """Everything the Master curve page shows, for both models and all methods (plain data; runs in a worker).

    own: per-plateau table of this session (export_all_bead_data); ext: imported plateaus or None;
    checks: gamma checks of this session's beads. Same statistics as the export (master_curve_uncertainty,
    scale_factors). A method with fewer than 3 beads is still fitted, without jackknife or cross-validation.
    Returns {"plateaus": table of all plateaus (column "Sample"), model: {"params", "curves", "beads",
    "scales", "fitparams" (method -> list as stored in "master_curve_params"), "pearson" (method -> r)}}.
    """
    from . import fit_engine as fit
    own = own.copy()
    own.insert(0, "Sample", THIS_SESSION)
    plateaus = own if ext is None or not len(ext) else pd.concat([own, ext], ignore_index=True)
    out = {"plateaus": plateaus}
    used = plateaus[plateaus["Exclusion"] == ""]
    for model in MASTER_MODELS:
        if cancelled():
            return None
        params, curves, per_bead = master_curve_uncertainty(plateaus, model, force_ub)
        fitparams, done = {}, set(params["Method"]) if len(params) else set()
        rows = [] if not len(params) else [r for _, r in params.iterrows()]
        for method in FORCE_METHODS:
            f = used[f"Force_{method}"]
            keep = f.notna() & (f > 0) & ((f < force_ub) if force_ub is not None else True)
            x, y = used.loc[keep, "Magnet_Position"].to_numpy(float), f[keep].to_numpy(float)
            if len(x) < 4:
                continue
            if method in done:
                row = next(r for r in rows if r["Method"] == method)
                p = {k: row[k] for k in ("Fmax", "l1", "l2", "c") if k in row and pd.notna(row[k])}
            else:  # fewer than 3 beads: the fit alone
                try:
                    p, _ = _fit_master(model, x, y)
                except Exception:
                    continue
            values = [p["Fmax"], p["l1"]] + ([p["l2"], p["c"]] if model == "Double Exponential" else [])
            aicc = fit.info_criteria(y, master_curve(model, values)(x), len(values))["AICc"]
            fitparams[method] = values + [aicc]
        master = {m: master_curve(model, p) for m, p in fitparams.items()}
        scales = scale_factors(own, master, checks) if master else pd.DataFrame()
        pearson = {}
        for method in master:
            if f"Scale_{method}" not in scales:
                continue
            s, v = scales[f"Scale_{method}"].to_numpy(float), scales[f"Rel_Volume_{method}"].to_numpy(float)
            ok = np.isfinite(s) & np.isfinite(v)
            pearson[method] = float(np.corrcoef(s[ok], v[ok])[0, 1]) if ok.sum() > 2 else np.nan
        out[model] = {"params": params, "curves": curves, "beads": per_bead, "scales": scales,
                      "fitparams": fitparams, "pearson": pearson}
    return out


def remove_force_calibration_sample(state_manager, sample):
    """Remove an imported sample (by its "Sample" name) from the master-curve data."""
    ext = state_manager.get_state("ext_plateaus")
    if ext is None:
        return
    ext = ext[ext["Sample"] != sample].reset_index(drop=True)
    if len(ext):
        state_manager.set_state("ext_plateaus", ext)
        state_manager.set_state("ext_mag_pos", ext["Magnet_Position"].to_numpy(float))
        state_manager.set_state("ext_forces", {m: ext[[f"Force_{m}", f"Force_Error_{m}"]].to_numpy(float)
                                               for m in ("PSD", "AV", "HV")})
    else:
        for key in ("ext_plateaus", "ext_mag_pos", "ext_forces"):
            state_manager.delete_state(key)
    files = state_manager.get_state("data_files") or {}
    state_manager.set_state("data_files", {r: v for r, v in files.items()
                                           if not (r.startswith("import_") and Path(v["path"]).stem == sample)})


def smooth_fit(method, x, fs, g, k, kT, n=400):
    """The fitted PSD/AV/HV model (no tracking-error term, as fitted) on `n` log-spaced points over the data's
    range, so the curve is smooth where the data are sparse. Returns (x, y)."""
    from ..tweezepy.expressions import SMMAV, SMMHV, lansdorpPSD
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if not x.size:
        return np.array([]), np.array([])
    grid = np.geomspace(x.min(), x.max(), n)
    if method == "PSD":
        return grid, lansdorpPSD(grid, fs, g, k, 0, kT=kT)
    return grid, (SMMAV if method == "AV" else SMMHV)(grid, 1 / fs, g, k, 0, kT=kT)


def plateau_inspection(state_manager, bid, pid, cancelled=lambda: False):
    """Fits of magnetic bead `bid` at plateau `pid` for the Noise test page (runs in a worker on a
    StateSnapshot): plateau_record of every method, keyed by method, each with a smooth fitted curve
    ("x_smooth", "y_smooth"), plus the plateau's offset. None when cancelled. Each record refits that method
    once to keep its curves (the force values themselves come from the cached fits)."""
    measurements = prepare_multibeadmeasurement(state_manager)
    # the γ check needs every plateau of the bead
    parallel_fits.fill_caches([m[bid] for m in measurements], cancelled=cancelled)
    if cancelled():
        return None
    bead = measurements[pid][bid]
    records = {}
    for method in FORCE_METHODS:
        try:
            r = records[method] = plateau_record(state_manager, bid, pid, method)
            if r.get("status") == "fitted":
                r["x_smooth"], r["y_smooth"] = smooth_fit(method, r["x"], bead.fs, r["g"], r["k"], bead.kT)
        except Exception as error:  # an unexpected failure of one method must not hide the others
            records[method] = {"status": "fit failed", "reason": str(error), "method": method}
    offset = state_manager.get_state("bead_specs")["Offset"].iloc[bid]
    return {"bead": bid, "plateau": pid, "records": records, "offset": float(offset) if pd.notna(offset) else np.nan,
            "n_plateaus": len(measurements)}


# where a bead's Include was last decided: TestResult name part -> (page, page title, what the step decides)
_STEP_OF_RESULT = (("ROTATION", "rotation", "Rotation test"), ("OFFSET", "offsets", "Offsets"),
                   ("REFPLOTTER", "reference", "Reference beads"), ("CALIBRATION", "forces", "Forces per bead"),
                   ("TRACEPLOTTER", "traces", "Traces"))


def _bead_reason(state_manager, bid, result):
    """One plain sentence on why bead `bid` is not used (Review page; the TestResult labels stay for export)."""
    from .engine import TestResult
    specs = state_manager.get_state("bead_specs")
    reference = specs["Type"].iloc[bid] == BeadType.REFERENCE
    head = f"Bead {bid + 1} — " + ("not a reference" if reference else "not used")
    name = getattr(result, "name", "")
    page, title = next(((p, t) for key, p, t in _STEP_OF_RESULT if key in name), ("data", "Data"))
    offset = specs["Offset"].iloc[bid]
    offset_text = f"offset {offset:.0f} nm" if pd.notna(offset) else ""
    if result == TestResult.EXCLUDED_BY_OFFSET_FILTER:
        lo, hi = state_manager.get_state("offset_filter") or (np.nan, np.nan)
        reason = f"{offset_text or 'offset'} outside the allowed {lo:.0f}–{hi:.0f} nm"
    elif result == TestResult.EXCLUDED_BY_ALGO_REFPLOTTER:
        reason = "drifts against the other reference beads (suggested on Reference beads)"
    else:
        detail = ""
        if page == "rotation":
            table = state_manager.get_state("rotation_classification")
            if table is not None and bid in set(table["#Bead_ID"]):
                detail = f"classified {table.set_index('#Bead_ID').loc[bid, 'Class']}"
        elif page == "offsets" and offset_text:
            detail = offset_text
        reason = f"excluded by the user on {title}" + (f" ({detail})" if detail else "")
    return {"text": f"{head}: {reason}", "page": page, "bead": bid}


def _gamma_warning(bid, check):
    """None, or the warning for a used bead whose γ check fails or could not be made."""
    if check["passed"]:
        return None
    methods = check["methods"].values()
    if not any(m["counted"].any() for m in methods):
        return {"text": f"Bead {bid + 1} — used; γ not checked: too close to the surface on every plateau "
                        f"(C∥ above {gamma_check.C_MAX})", "page": "forces", "bead": bid}
    passed = sum(m["passed"] for m in methods)
    return {"text": f"Bead {bid + 1} — used, but its friction does not match its size: γ fits in {passed} of "
                    f"{len(check['methods'])} methods ({gamma_check.MIN_METHODS} needed)",
            "page": "forces", "bead": bid}


NOISE_PULL_LIMIT = 3.0  # median pull of a bead's tracking noise against the reference-bead prior


def _noise_warning(bid, rows):
    """None, or the warning for a used bead whose fitted tracking noise does not match the reference beads
    (median pull over its used plateaus and the methods beyond NOISE_PULL_LIMIT)."""
    pulls = rows[[f"Tracking_Noise_Pull_{m}" for m in FORCE_METHODS]].to_numpy(float).ravel()
    pulls = pulls[np.isfinite(pulls)]
    if not pulls.size or abs(np.median(pulls)) <= NOISE_PULL_LIMIT:
        return None
    pull = float(np.median(pulls))
    side = "more" if pull > 0 else "less"
    return {"text": f"Bead {bid + 1} — used, but its tracking noise is {side} than the reference beads predict "
                    f"(median pull {pull:+.1f}, limit ±{NOISE_PULL_LIMIT:g})".replace("-", "−"),
            "tip": "The white noise fitted with the forces is far from its prior from the reference beads: "
                   "the bead may be tracked differently (size, focus, neighbours) or move in a way the trap "
                   "model does not describe.",
            "page": "noise", "bead": bid}


def review_summary(state_manager):
    """Everything not in the calibration and why (runs in a worker on a StateSnapshot).

    Returns {"beads": [...], "plateaus": [...], "fits": [...], "warnings": [...], "totals": {...}}; every entry
    is a dict with "text" (one line), "page" (sidebar key where it is decided), optionally "tip" (full detail)
    and, for a plateau, "bead" and "plateau" (0-based) so the Noise test page can show it.
    """
    from .noisestability_engine import ALPHA_RANGE, REASONS, current_stability
    specs = state_manager.get_state("bead_specs")
    types = specs["Type"].to_numpy()
    out = {"beads": [], "plateaus": [], "fits": [], "warnings": []}
    for bid in range(len(specs)):
        if not specs["Include"].iloc[bid]:
            out["beads"].append(_bead_reason(state_manager, bid, specs["Test Result"].iloc[bid]))
    table, checks = export_all_bead_data(None, state_manager)
    stability = current_stability(state_manager)
    magnetic = np.flatnonzero(types == BeadType.MAGNETIC)
    rows = {int(b): i for i, b in enumerate(magnetic)}
    lo, hi = ALPHA_RANGE
    for r in table.to_dict("records"):
        bid, pid = int(r["#Bead_ID"]), int(r["Plateau"]) - 1
        where = f"Bead {bid + 1}, plateau {pid + 1} ({r['Magnet_Position']:.2f} mm)"
        item = {"page": "noise", "bead": bid, "plateau": pid}
        if stability is not None:
            alpha, tau, stable = (stability[k][rows[bid], pid] for k in ("alpha", "tau", "stable"))
        else:
            alpha, tau, stable = np.nan, np.nan, None
        if r["Exclusion"] == "noise":
            why = stability["reason"][rows[bid], pid] if stability is not None else ""
            if not np.isfinite(alpha):
                why = "untestable"
            reason = REASONS.get(why or "range", REASONS["range"])
            if why in ("", "range"):
                reason += f" (α = {alpha:+g} at τ = {tau:.2g} s; allowed {lo} to +{hi})".replace("-", "−")
            elif why != "untestable":
                reason += f" (α = {alpha:+g} at τ = {tau:.2g} s)".replace("-", "−")
            out["plateaus"].append(dict(item, text=f"{where} — not used: {reason}"))
        elif r["Exclusion"] == "user":
            verdict = ("" if stable is None else
                       " (the noise test accepts it)" if stable else " (the noise test also rejects it)")
            out["plateaus"].append(dict(item, text=f"{where} — not used: unticked by the user on Noise test{verdict}"))
        if r["Exclusion"] != "bead":
            for method in FORCE_METHODS:
                error = r[f"Fit_Error_{method}"]
                if error:
                    short = error.removeprefix("Fit failed: ")
                    out["fits"].append(dict(item, text=f"{where} — no {method} force: the fit failed ({short})",
                                            tip=error))
    for bid, check in checks.items():
        if specs["Include"].iloc[bid]:
            warning = _gamma_warning(bid, check)
            if warning:
                out["warnings"].append(warning)
    used = table[table["Exclusion"] == ""]
    for bid, rows in used.groupby("#Bead_ID"):
        warning = _noise_warning(int(bid), rows)
        if warning:
            out["warnings"].append(warning)
    out["totals"] = {"magnetic": len(magnetic), "beads_used": int(specs["Include"].to_numpy()[magnetic].sum()),
                     "plateaus": len(table), "plateaus_used": len(used),
                     "failed_fits": len(out["fits"])}
    out["rejection"] = rejection_by_position(table) if len(table) else None
    return out
