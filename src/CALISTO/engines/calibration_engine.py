# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
from scipy.optimize import curve_fit
from .engine import BeadType, MultiBeadMeasurement
import yaml
import pickle as pkl
from pathlib import Path
import pandas as pd
import sys
import multiprocessing as mp

# Module-level shared data for fork-based workers (zero-copy via COW)
_fork_measurements = None


def _compute_forces_worker(arg):
    """Compute PSD/AV/HV forces for one measurement.

    arg is an int index (fork) referencing _fork_measurements,
    or a MultiBeadMeasurement directly (spawn).
    """
    m = _fork_measurements[arg] if isinstance(arg, int) else arg
    forces = {}
    for method in ["PSD", "AV", "HV"]:
        forces[method] = m.get_forces(method)
    return m.mag_pos, forces


def prepare_multibeadmeasurement(state_manager):

    measurements = state_manager.get_state("measurements")
    plateaus = state_manager.get_state("plateaus")
    zmag_pos = state_manager.get_state("mag_pos")
    bead_pos = state_manager.get_state("bead_pos")
    bead_spec = state_manager.get_state("bead_specs")
    offsets = bead_spec["Offset"].to_numpy().copy()
    types = bead_spec["Type"].to_numpy().copy()
    refmask = types == BeadType.REFERENCE
    assert refmask.any(), "No reference beads found in bead_specs."
    include = state_manager.get_state("inclusion") & bead_spec["Include"].to_numpy()[:, None]
    options = (state_manager.get_state("fsample"), state_manager.get_state("axis"),
               state_manager.get_state("bead_radius"),
               1.3806503e-2 * state_manager.get_state("temperature"))
    filtered = state_manager.get_state("bead_filtered_z_pos") if state_manager.get_state("median_filter") else None
    sources = (bead_pos, plateaus, zmag_pos, filtered)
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
            if filtered is not None:
                traces[:, 2, :] = filtered[pl].T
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


def wlcfunc(ext, Lp, Lc, T):
    """
    % Given a vector of extensions and the parameter
    % Lp = persistence length  (in nano-m)
    % Lc = contour length      (in nano-m)
    % T  = absolute temperature (in Kelvin)
    % This function returns the forces computed from a
    % 7 parameter model of the WLC,
    % using the model by Bouchiat, et al. Biophys J 76:409 (1999)
    """
    kT = 1.3806503e-2 * T  # k_B T in units pN nano-m
    z_scaled = ext / Lc
    coef = np.array(
        [-0.25, 1, -0.5164228, -2.737418, 16.07497, -38.87607, 39.49944, -14.17718]
    )
    Fwlc = 1.0 / (4.0 * (1.0 - z_scaled) ** 2)
    for p, a in enumerate(coef):
        Fwlc += a * z_scaled**p
    return Fwlc * kT / Lp


def fit_wlc(x, y, temperatue, p0=None, wlcfit_cutoff_force=10, n_trial=100):
    wlcfit = lambda x, Lp, Lc: wlcfunc(x, Lp, Lc, temperatue)
    mask = (y > 0) & (y < wlcfit_cutoff_force) & (x > 0)

    maxext = np.max(x[mask])
    bounds = ([1e-8, maxext + 1e-8], [1e3, 100 * maxext])

    if p0 is not None:
        popt, pcov = curve_fit(wlcfit, x[mask], y[mask], p0=p0, bounds=bounds)
        return popt

    # seed rng for reproducibility
    rng = np.random.default_rng(seed=0x250796)
    try:
        p0 = [45, maxext * 1.2]
        bestpopt, _ = curve_fit(wlcfit, x[mask], y[mask], p0=p0, bounds=bounds)
        residuals = y[mask] - wlcfit(x[mask], *bestpopt)
        bestresidual = np.sum(residuals**2)
    except:
        bestresidual = np.inf
        bestpopt = None
    for _ in range(n_trial):
        # randomly sample p0 from bounds
        Lp0 = rng.uniform(bounds[0][0], bounds[1][0])
        Lc0 = rng.uniform(bounds[0][1], bounds[1][1])
        p0 = [Lp0, Lc0]
        try:
            popt, pcov = curve_fit(wlcfit, x[mask], y[mask], p0=p0, bounds=bounds)
            residuals = y[mask] - wlcfit(x[mask], *popt)
            ss_res = np.sum(residuals**2)
            if ss_res < bestresidual:
                bestresidual = ss_res
                bestpopt = popt
        except RuntimeError:
            continue

    return bestpopt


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


def get_all_forces_v_magpos(state_manager):
    measurements = prepare_multibeadmeasurement(state_manager)
    return compute_forces_from_measurements(measurements, state_manager)


def compute_forces_from_measurements(measurements, state_manager):
    """Compute forces vs magpos from pre-built measurements.

    This is the pure-computation part of get_all_forces_v_magpos,
    safe to call from a worker thread (no set_state calls).
    """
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

    export_all_bead_data(path, state_manager)  # Export bead data to CSV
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
    nbeads = state_manager.get_state("#beads")
    type = state_manager.get_state("bead_specs")["Type"].to_numpy()
    all_bead_data = []

    for pid, m in enumerate(measurements):
        for bead_id in range(nbeads):
            if not include[bead_id, pid]:
                continue
            if not m[bead_id].good:
                continue
            if type[bead_id] == BeadType.REFERENCE:
                continue
            forceav = m[bead_id].get_force("AV")
            forcepsd = m[bead_id].get_force("PSD")
            forcehv = m[bead_id].get_force("HV")

            extension = m[bead_id].get_extension()

            bead_data = {
                "#Bead_ID": bead_id,
                "Magnet_Position": m.mag_pos,
                "Extension": extension["mean"],
                "Extension_Error": extension["stderr"],
                "Force_PSD": forcepsd[0],
                "Force_Error_PSD": forcepsd[1],
                "Force_AV": forceav[0],
                "Force_Error_AV": forceav[1],
                "Force_HV": forcehv[0],
                "Force_Error_HV": forcehv[1],
            }

            all_bead_data.append(bead_data)
    csvpath = path.with_suffix(".csv")
    df = pd.DataFrame(all_bead_data)
    df.to_csv(csvpath, index=False, header=True)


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
