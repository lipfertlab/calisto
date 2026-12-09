# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
from .engine import BeadType, MultiBeadMeasurement
from . import parallel_fits
from .fit_engine import wlcfunc  # re-exported: gui/calibration.py uses engine.wlcfunc
from .mtstats import mean_with_error
from . import gamma_check
import yaml
import pickle as pkl
from pathlib import Path
import pandas as pd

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
    options = (state_manager.get_state("fsample"), state_manager.get_state("axis"),
               state_manager.get_state("bead_radius"),
               1.3806503e-2 * state_manager.get_state("temperature"))
    sources = (bead_pos, plateaus, zmag_pos)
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
                        if bead.ax == 2:
                            bead._EoMparams.clear()
            m.fs, m.ax, m.radius, m.kT = options
            for bid, bead in m.bead.items():
                bead.good = bool(include[bid, pid])
                if changed_options:
                    bead.fs, bead.ax, bead.radius, bead.kT = options
                    bead._EoMparams.clear()
                    bead._force.clear()
            if changed_options or changed_selection or changed_offsets.any():
                if changed_options or (changed_offsets.any() and options[1] == 2):
                    m.fit_failures.clear()
                m.extension.clear()
                m.force.clear()
                m.kappa.clear()
                m.gamma.clear()
                m.revision = getattr(m, "revision", 0) + 1
    else:
        allBeads = np.arange(bead_pos.shape[1])
        refbeads = allBeads[refmask]
        measurements = []
        for pid, pl in enumerate(plateaus):
            # Advanced indexing owns only this plateau, leaving raw data untouched.
            traces = bead_pos[pl].transpose(1, 2, 0)
            if np.shares_memory(traces, bead_pos):
                traces = traces.copy()
            traces[:, 2, :] -= offsets[:, None]
            m = MultiBeadMeasurement(
                options[0], zmag_pos[pl].mean(), 0.0, options[1], traces,
                allBeads, refbeads, bead_radius=options[2], kT=options[3],
            )
            for bid in allBeads:
                m[bid].good = bool(include[bid, pid])
            m.subtract_reference()
            m.revision = 0
            measurements.append(m)
        state_manager.set_state("measurements", measurements)
    state_manager._measurement_inputs = (sources, types, offsets, include.copy(), options, source_revision)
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
    `failures` (mag_pos, method, message); it never aborts the bead.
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
                failures.append((mp, method, str(error)))
    return magpos, extension, forces, failures


def _noise_test(state_manager, bid, pid):
    """Noise-test result of magnetic bead `bid` at plateau `pid` (state "stability" is indexed by magnetic rank)."""
    stability = state_manager.get_state("stability")
    magnetic = np.flatnonzero((state_manager.get_state("bead_specs")["Type"] == BeadType.MAGNETIC).to_numpy())
    rid = int(np.searchsorted(magnetic, bid))
    if stability is None or stability["stable"].shape[0] != magnetic.size:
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
        alpha = record["noise_alpha"]
        detail = f"α = {alpha:g}" if np.isfinite(alpha) else "trace too short or flat to classify"
        exclusion = f"rejected by the {record['noise_test']} noise test ({detail})"
    record.update(included=not exclusion and record["status"] == "fitted", exclusion=exclusion)

    check = bead_gamma_check(prepare_multibeadmeasurement(state_manager), bid, state_manager)
    this = check["methods"][method]
    record.update(gamma_star=this["gamma_star"], gamma_ratio=this["ratio"][pid], gamma_band=this["band"][pid],
                  gamma_counted=bool(this["counted"][pid]), gamma_inside=bool(this["inside"][pid]),
                  gamma_share=this["share"], gamma_method_passed=this["passed"],
                  gamma_bead_passed=check["passed"])
    return record


def bead_gamma_check(measurements, bid, state_manager):
    """γ self-consistency of bead `bid` over its included plateaus (see gamma_check).

    Plateaus excluded by the user or the noise test do not count; excluding the
    whole bead does not change its check, so excluded beads can still be judged.
    """
    beads = [m[bid] for m in measurements]
    parallel_fits.fill_caches(beads)
    xi = [bead.get_extension()["mean"] for bead in beads]
    gammas = {}
    for method in parallel_fits.FORCE_METHODS:
        gammas[method] = []
        for bead in beads:
            try:
                gammas[method].append(bead.get_EoM_parameters(method)[1][0])
            except np.linalg.LinAlgError:
                gammas[method].append(np.nan)  # failed fit: counts as outside
    cv = state_manager.get_state("bead_radius_cv", gamma_check.DEFAULT_CV)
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


def export_calibration(method, path, state_manager):
    fitparams = state_manager.get_state("master_curve_params", None)
    if not fitparams or method not in fitparams:
        raise ValueError(f"No master curve fit available for {method}.")
    fitparams = fitparams[method]
    fitmodel = state_manager.get_state("master_curve_model", None)

    fullmagpos, fullforces, _ = get_all_forces_v_magpos(state_manager)
    np.savez(path.with_suffix(".npz"), mag_pos=fullmagpos,
             **{f"forces_{m}": f for m, f in fullforces.items()})

    magposrange = np.linspace(0, 15, 100)
    if fitmodel == "Double Exponential":
        modeltext = r"$ F(z) = F_{max} (c e^{-z/a} + (1-c) e^{-z/b}) $"
        yamlout = {
            "Model": modeltext,
            "F_{max}": float(fitparams[0]),
            "a": float(fitparams[1]),
            "b": float(fitparams[2]),
            "c": float(fitparams[3]),
            "Calibration_method": method,
            "Force_unit": "pN",
            "Length_unit": "mm",
        }
        forces = two_term_exp(magposrange, *(fitparams[:-1]))

    elif fitmodel == "Single Exponential":
        modeltext = r"$ F(z) = F_{max} e^{-z/l} $"
        yamlout = {
            "Model": modeltext,
            "F_{max}": float(fitparams[0]),
            "l": float(fitparams[1]),
            "Calibration_method": method,
            "Force_unit": "pN",
            "Length_unit": "mm",
        }
        forces = single_exp(magposrange, *(fitparams[:-1]))

    else:
        raise ValueError(f"Unknown fit model: {fitmodel}")

    with open(path, "w") as f:
        yaml.dump(yamlout, f, sort_keys=False)

    forcetable = np.zeros((len(magposrange), 2))
    forcetable[:, 0] = magposrange
    forcetable[:, 1] = forces
    forcetablepath = path.parent / (path.stem + "_forcetable.csv")
    np.savetxt(
        forcetablepath,
        forcetable,
        delimiter=",",
        header="Magnet_Position[mm],Force[pN]",
        comments="",
    )

    beads, checks = export_all_bead_data(path, state_manager)  # Export bead data to CSV
    master = {m: master_curve(fitmodel, p) for m, p in state_manager.get_state("master_curve_params").items()}
    scale_factors(beads, master, checks).to_csv(path.parent / (path.stem + "_scale_factors.csv"), index=False)
    params, curves, per_bead = master_curve_uncertainty(beads, fitmodel, state_manager.get_state("master_curve_force_ub"))
    for suffix, table in (("parameters", params), ("curve", curves), ("beads", per_bead)):
        table.to_csv(path.parent / f"{path.stem}_master_curve_uncertainty_{suffix}.csv", index=False)
    if state_manager.get_state("offset_traces", None) is not None:
        from .offset_engine import batch_offsets
        batch_offsets(state_manager).to_csv(path.parent / (path.stem + "_offsets.csv"), index=False)
    beadspecs = state_manager.get_state("bead_specs")
    beadtable_path = path.parent / (path.stem + "_bead_property_table.csv")
    beadspecs.to_csv(beadtable_path, index=False)

    return


def export_all_bead_data(path, state_manager):
    """
    Export all bead data to pandas DataFrame and save it to a CSV file
    :param path: Path to save the CSV file
    :param state_manager: StateManager instance containing the bead data
    :return: None
    """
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
                try:
                    (k, k_err), (g, g_err), _ = bead.get_EoM_parameters(method)
                    force, force_err = bead.get_force(method)
                except np.linalg.LinAlgError:  # failed fit: NaN, the other methods are still exported
                    k = k_err = g = g_err = force = force_err = np.nan
                bead_data.update({
                    f"Force_{method}": force, f"Force_Error_{method}": force_err,
                    f"Kappa_{method}": k, f"Kappa_Error_{method}": k_err,
                    f"Gamma_{method}": g, f"Gamma_Error_{method}": g_err,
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
    csvpath = path.with_suffix(".csv")
    df = pd.DataFrame(all_bead_data)
    df.to_csv(csvpath, index=False, header=True)
    by_plateau, by_bead = rejection_summary(df)
    by_plateau.to_csv(path.parent / (path.stem + "_rejections_by_plateau.csv"), index=False)
    by_bead.to_csv(path.parent / (path.stem + "_rejections_by_bead.csv"), index=False)
    return df, checks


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


class _ArrayOnlyUnpickler(pkl.Unpickler):
    """Reads the old .pkl exports: dicts of NumPy arrays and nothing else."""

    _ALLOWED = {
        (mod, name)
        for mod in ("numpy.core.multiarray", "numpy._core.multiarray")
        for name in ("_reconstruct", "scalar")
    } | {("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self._ALLOWED:
            raise pkl.UnpicklingError(f"{module}.{name} is not allowed in a calibration file")
        return super().find_class(module, name)


def read_force_calibration_file(path):
    """Return (mag_pos, forces) from an exported .npz, or an old .pkl export."""
    path = Path(path)
    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            data = _ArrayOnlyUnpickler(f).load()
        mag_pos, forces = data["mag_pos"], data["forces"]
    else:
        with np.load(path, allow_pickle=False) as data:
            mag_pos = data["mag_pos"]
            forces = {m: data[f"forces_{m}"] for m in ("PSD", "AV", "HV")}
    mag_pos = np.asarray(mag_pos, dtype=float)
    forces = {m: np.asarray(forces[m], dtype=float) for m in ("PSD", "AV", "HV")}
    for m, f in forces.items():
        if mag_pos.ndim != 1 or f.ndim != 2 or f.shape[0] != mag_pos.size:
            raise ValueError(f"{path.name}: {m} forces do not match the magnet positions")
    return mag_pos, forces


def load_force_calibration_data(path, state_manager):
    """Add the forces of an exported calibration file to the master curve data."""
    mag_pos, forces = read_force_calibration_file(path)

    ext_magpos = state_manager.get_state("ext_mag_pos")
    if ext_magpos is None:
        ext_magpos = mag_pos
    else:
        ext_magpos = np.hstack([ext_magpos, mag_pos])

    state_manager.set_state("ext_mag_pos", ext_magpos)

    ext_forces = state_manager.get_state("ext_forces")
    if ext_forces is None:
        ext_forces = forces
    else:
        for key in forces.keys():
            ext_forces[key] = np.vstack([ext_forces[key], forces[key]])
    state_manager.set_state("ext_forces", ext_forces)


def clear_external_force_calibration_data(state_manager):
    """
    Clear external force calibration data from the state manager
    :param state_manager: StateManager instance
    :return: None
    """
    state_manager.delete_state("ext_mag_pos")
    state_manager.delete_state("ext_forces")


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

