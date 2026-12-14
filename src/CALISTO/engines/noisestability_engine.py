from typing import NamedTuple

import numpy as np

from .. import tweezepy as tp
from ..tweezepy.allanvar import m_generator, noise_id
from .engine import BeadType

# Same rule as the original paper states before it trusts noise_id for the
# degrees of freedom (allanvar.avar / hadamardvar.hvar: N // m > 32). With fewer
# averaged values the lag-1 autocorrelation is too noisy
MIN_AVERAGED_VALUES = 32

# Exponent ranges where Greenhall's exact edf exist: AV needs alpha > -3,
# HV needs alpha > -5; both need alpha < 3 (same bounds as allanvar/hadamardvar).
ALPHA_RANGE = {"AV": (-2, 2), "HV": (-4, 2)}


class Stability(NamedTuple):
    """Result of the plateau noise test.

    alpha: integer noise exponent at the failing scale (or at the largest tested
    scale if the plateau passed); NaN when no scale could be tested.
    m: averaging factor of that scale (tau = m / fs); 0 if none tested.
    n_averaged: number of averaged values at that scale (N // m).
    """

    stable: bool
    alpha: float
    m: int
    n_averaged: int


def table_cell_changed(bid, pid, state, status_manager):
    # the cell in the table has been changed, update the bead_specs
    include = status_manager.get_state("inclusion")
    include[bid, pid] = state
    status_manager.set_state("inclusion", include)


def is_trace_stable(trace, method, min_averaged=MIN_AVERAGED_VALUES):
    """Classify one plateau trace by its power-law noise exponent.

    The exponent is estimated with the lag-1 autocorrelation method at octave
    averaging factors m, using only scales with more than `min_averaged`
    averaged values. The plateau is stable if every tested scale gives an
    exponent inside ALPHA_RANGE[method].
    """
    if method not in ALPHA_RANGE:
        raise ValueError("Invalid method: %s" % method)
    min_alpha, max_alpha = ALPHA_RANGE[method]

    trace = np.asarray(trace, dtype=float)
    N = len(trace)
    if N < 2 or not np.isfinite(trace).all():
        return Stability(False, np.nan, 0, 0)
    m = m_generator(N, taus="octave")
    m = m[N // m > min_averaged]
    if len(m) == 0:
        return Stability(False, np.nan, 0, 0)

    alpha = np.nan
    for mj in (int(v) for v in m):
        try:
            alpha, _ = noise_id(trace, mj)
        except (ValueError, OverflowError):  # flat (r1 NaN) or exactly alternating (r1 = -1) segment
            return Stability(False, np.nan, mj, N // mj)
        if alpha < min_alpha or alpha > max_alpha:
            return Stability(False, alpha, mj, N // mj)

    return Stability(True, alpha, int(m[-1]), N // int(m[-1]))


def plateau_bounds(plateaus):
    """First and last sample of every plateau: identifies the plateaus a noise-test result belongs to."""
    return np.array([[int(p[0]), int(p[-1])] if len(p) else [-1, -1] for p in plateaus], dtype=int).reshape(-1, 2)


def current_stability(state_manager):
    """The stored noise-test result if it belongs to the current magnetic beads and plateaus, else None.

    The plateaus can change (tolerance, minimum length, hand edits) before the noise test has been rerun;
    a result of other plateaus must not be read, even when the number of plateaus happens to match.
    """
    s = state_manager.get_state("stability")
    plateaus = state_manager.get_state("plateaus")
    specs = state_manager.get_state("bead_specs")
    if s is None or plateaus is None or specs is None:
        return None
    n_magnetic = int((specs["Type"] == BeadType.MAGNETIC).sum())
    if s["stable"].shape != (n_magnetic, len(plateaus)):
        return None
    if "bounds" in s and not np.array_equal(s["bounds"], plateau_bounds(plateaus)):  # sessions saved before have none
        return None
    return s


def plateau_traces(bead_pos, axis, plateau, pid, types, use, inclusion, reference_clean=None):
    """Traces of one plateau along `axis` (samples x beads) minus the reference trace the force fits subtract.

    Same reference as calibration_engine.prepare_multibeadmeasurement: the mean of the reference
    beads in use at this plateau, with their tracking glitches interpolated when the Reference beads
    page masks them (`reference_clean` = (bead ids, samples x those beads x 3)). Returns the traces
    and whether a reference was subtracted (False when no reference bead is in use).
    """
    traces = np.array(bead_pos[plateau, :, axis], dtype=float)
    refs = np.flatnonzero((np.asarray(types) == BeadType.REFERENCE) & np.asarray(use) & inclusion[:, pid])
    if not refs.size:
        return traces, False
    ref = traces[:, refs]
    if reference_clean is not None:
        clean_beads, clean = reference_clean
        column = {int(b): k for k, b in enumerate(clean_beads)}
        for j, bid in enumerate(refs):
            if int(bid) in column:
                ref[:, j] = clean[plateau, column[int(bid)], axis]
    return traces - ref.mean(axis=1, keepdims=True), True


def run_noise_test(method, bead_pos, axis, plateaus, types, use, inclusion, reference_clean, fs):
    """Noise test of every magnetic bead at every plateau (plain data in and out, for a worker).

    Returns {"method", "stable", "alpha", "tau", "n_averaged"}, each array magnetic beads x plateaus.
    """
    magnetic = np.flatnonzero(np.asarray(types) == BeadType.MAGNETIC)
    shape = (len(magnetic), len(plateaus))
    out = {"method": method, "stable": np.zeros(shape, bool), "alpha": np.full(shape, np.nan),
           "tau": np.full(shape, np.nan), "n_averaged": np.zeros(shape, int), "bounds": plateau_bounds(plateaus)}
    for pid, pl in enumerate(plateaus):
        traces, _ = plateau_traces(bead_pos, axis, pl, pid, types, use, inclusion, reference_clean)
        for rid, bid in enumerate(magnetic):
            r = is_trace_stable(traces[:, bid], method)
            out["stable"][rid, pid], out["alpha"][rid, pid] = r.stable, r.alpha
            out["tau"][rid, pid] = r.m / fs if fs else np.nan
            out["n_averaged"][rid, pid] = r.n_averaged
    return out


def scale_detail(trace, method, fs):
    """Diagnostics of one plateau for display: the Allan (AV) or Hadamard (HV) deviation and the noise
    exponent at every octave scale. The test itself is is_trace_stable; this only shows its inputs.

    Returns taus (s), deviation (same unit as the trace), its 1 sigma lower and upper bounds, alpha (NaN
    where it cannot be estimated) and tested (True where the scale has more than MIN_AVERAGED_VALUES
    averaged values). The variance and its error come from the same tweezepy estimator the force fits use
    (Greenhall edf, Gamma-distributed variance, yerr = its standard deviation); the deviation bounds are
    sqrt(variance ∓ yerr), the lower one clipped at 1 % of the deviation where yerr exceeds the variance 
    (just for display purposes).
    """
    trace = np.asarray(trace, dtype=float)
    if len(trace) < 8 or not np.isfinite(trace).all():
        empty = np.array([])
        return empty, empty, empty, empty, empty, empty.astype(bool)
    est = (tp.HV if method == "HV" else tp.AV)(trace, fsample=fs)
    taus, var, err = np.asarray(est.x), np.asarray(est.y), np.asarray(est.yerr)
    dev = np.sqrt(var)
    low = np.sqrt(np.maximum(var - err, (0.01 * dev) ** 2))
    m = np.rint(np.asarray(taus) * fs).astype(int)
    alpha = np.full(len(m), np.nan)
    for i, mj in enumerate(m):
        if len(trace) // mj >= 32:  # noise_id needs at least 32 averaged values
            try:
                alpha[i] = noise_id(trace, int(mj))[0]
            except (ValueError, OverflowError):
                pass
    return taus, dev, low, np.sqrt(var + err), alpha, len(trace) // m > MIN_AVERAGED_VALUES
