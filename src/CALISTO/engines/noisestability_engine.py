from typing import NamedTuple

import numpy as np

from .. import tweezepy as tp
from ..tweezepy.allanvar import m_generator, noise_id
from .engine import BeadType

# noise_id is trusted only with more than MIN_AVERAGED averaged values (also the rule for the degrees of
# freedom in allanvar.avar / hadamardvar.hvar and for which AV/HV points enter the fits); 64, not the
# original 32, to cut the estimator noise of the lag-1 autocorrelation
from ..tweezepy.allanvar import MIN_AVERAGED as MIN_AVERAGED_VALUES 

# A trapped bead is an Ornstein-Uhlenbeck process: Lorentzian spectrum, power-law exponent 0 (white) below
# the corner frequency and -2 above it. Below -2: drift or a
# wandering trap. +1 is allowed: on clean traces the lag-1 estimate gives +1 at the longest averaging
# times by chance (5-8 % of plateaus with an upper bound of 0); +2 and above are rejected.
ALPHA_RANGE = (-2, 1)
TEST_NAME = "trap-shape"  # stored as the result's "method": results saved with another name are of an older test


class Stability(NamedTuple):
    """Result of the plateau noise test.

    alpha: integer noise exponent at the failing scale (or at the largest tested
    scale if the plateau passed); NaN when no scale could be tested.
    m: averaging factor of that scale (tau = m / fs); 0 if none tested.
    n_averaged: number of averaged values at that scale (N // m).
    reason: "" when stable, else a key of REASONS.
    """

    stable: bool
    alpha: float
    m: int
    n_averaged: int
    reason: str = ""


REASONS = {
    "range": "noisier than a trapped bead allows",
    "unresolved": "motion not resolved: α is 0 at every averaging time (the trap is faster than the camera)",
    "short": "plateau too short: α never reaches 0 (the trap's level is not reached)",
    "wanders": "α falls at longer averaging times: the bead drifts, creeps or sticks",
    "untestable": f"too short or flat for the noise test (needs more than {MIN_AVERAGED_VALUES} averaged values)",
}


def _shape_failure(alphas):
    """None if the sequence of exponents (shortest to longest averaging time) is that of a trapped bead, else
    (reason, index of the scale that shows it). 1 counts as 0 (white noise and the trap's plateau). Leading
    0s are white tracking noise above the bead's motion and are skipped; then alpha must start at -1 or
    below (motion resolved), reach 0 (trap's level reached) and not fall, except one step down of exactly 1
    (scatter of the integer estimate near the change from -2 to 0)."""
    a = np.where(np.asarray(alphas) == 1, 0, np.asarray(alphas))
    start = int(np.argmax(a < 0)) if np.any(a < 0) else len(a)
    if start == len(a):
        return "unresolved", len(a) - 1
    rest = a[start:]
    if not np.any(rest == 0):
        return "short", len(a) - 1
    steps = np.diff(rest)
    down = np.flatnonzero(steps < 0)
    if np.any(steps < -1) or len(down) > 1:
        bad = down[np.argmin(steps[down])] if np.any(steps < -1) else down[1]
        return "wanders", start + int(bad) + 1
    return None


def table_cell_changed(bid, pid, state, status_manager):
    # the cell in the table has been changed, update the bead_specs
    include = status_manager.get_state("inclusion")
    include[bid, pid] = state
    status_manager.set_state("inclusion", include)


def is_trace_stable(trace, min_averaged=MIN_AVERAGED_VALUES):
    """Classify one plateau trace by its power-law noise exponents.

    The exponent is estimated with the lag-1 autocorrelation method at octave
    averaging factors m, using only scales with more than `min_averaged`
    averaged values. The plateau is stable if every tested scale gives an
    exponent inside ALPHA_RANGE and the sequence of exponents is that of a
    trapped bead (_shape_failure).
    """
    min_alpha, max_alpha = ALPHA_RANGE

    trace = np.asarray(trace, dtype=float)
    N = len(trace)
    if N < 2 or not np.isfinite(trace).all():
        return Stability(False, np.nan, 0, 0, "untestable")
    m = m_generator(N, taus="octave")
    m = [int(v) for v in m[N // m > min_averaged]]
    if not m:
        return Stability(False, np.nan, 0, 0, "untestable")

    alphas = []
    for mj in m:
        try:
            alpha, _ = noise_id(trace, mj)
        except (ValueError, OverflowError):  # flat (r1 NaN) or exactly alternating (r1 = -1) segment
            return Stability(False, np.nan, mj, N // mj, "untestable")
        if alpha < min_alpha or alpha > max_alpha:
            return Stability(False, alpha, mj, N // mj, "range")
        alphas.append(alpha)

    failure = _shape_failure(alphas)
    if failure:
        reason, k = failure
        return Stability(False, alphas[k], m[k], N // m[k], reason)
    return Stability(True, alphas[-1], m[-1], N // m[-1])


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
    if s is None or plateaus is None or specs is None or s.get("method") != TEST_NAME:
        return None
    n_magnetic = int((specs["Type"] == BeadType.MAGNETIC).sum())
    if s["stable"].shape != (n_magnetic, len(plateaus)):
        return None
    if "bounds" in s and not np.array_equal(s["bounds"], plateau_bounds(plateaus)):  # sessions saved before have none
        return None
    magnetic = np.flatnonzero(specs["Type"].to_numpy() == BeadType.MAGNETIC)
    if "beads" in s and not np.array_equal(s["beads"], magnetic):  # same count, other beads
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


def run_noise_test(bead_pos, axis, plateaus, types, use, inclusion, reference_clean, fs):
    """Noise test of every magnetic bead at every plateau (plain data in and out, for a worker).

    Returns {"method", "stable", "alpha", "tau", "n_averaged", "reason"}, each array magnetic beads x plateaus, plus
    "bounds" (plateau_bounds) and "beads" (positions of the magnetic beads in the bead table).
    """
    magnetic = np.flatnonzero(np.asarray(types) == BeadType.MAGNETIC)
    shape = (len(magnetic), len(plateaus))
    out = {"method": TEST_NAME, "stable": np.zeros(shape, bool), "alpha": np.full(shape, np.nan),
           "tau": np.full(shape, np.nan), "n_averaged": np.zeros(shape, int), "bounds": plateau_bounds(plateaus),
           "beads": magnetic, "reason": np.full(shape, "", dtype=object)}
    for pid, pl in enumerate(plateaus):
        traces, _ = plateau_traces(bead_pos, axis, pl, pid, types, use, inclusion, reference_clean)
        for rid, bid in enumerate(magnetic):
            r = is_trace_stable(traces[:, bid])
            out["stable"][rid, pid], out["alpha"][rid, pid] = r.stable, r.alpha
            out["tau"][rid, pid] = r.m / fs if fs else np.nan
            out["n_averaged"][rid, pid] = r.n_averaged
            out["reason"][rid, pid] = r.reason
    return out


def scale_detail(trace, fs):
    """Diagnostics of one plateau for display; the test itself is is_trace_stable.

    Returns {"AV": (taus, variance, yerr), "HV": (...), "alpha": (taus, alpha, tested)}. The variances and
    their errors come from the same tweezepy estimators the force fits use (Greenhall edf, Gamma-distributed
    variance, yerr = its standard deviation). alpha is the noise exponent at every octave averaging time
    with at least MIN_AVERAGED_VALUES averaged values (NaN where it cannot be estimated); tested marks the times with more
    than MIN_AVERAGED_VALUES averaged values, the ones the test uses.
    """
    trace = np.asarray(trace, dtype=float)
    empty = (np.array([]), np.array([]), np.array([]))
    out = {"AV": empty, "HV": empty, "alpha": (np.array([]), np.array([]), np.array([], bool))}
    if len(trace) < 8 or not np.isfinite(trace).all():
        return out
    for method, estimator in (("AV", tp.AV), ("HV", tp.HV)):
        try:
            est = estimator(trace, fsample=fs)
            out[method] = (np.asarray(est.x), np.asarray(est.y), np.asarray(est.yerr))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            pass
    m = m_generator(len(trace), taus="octave")
    m = m[len(trace) // m >= MIN_AVERAGED_VALUES]
    alpha = np.full(len(m), np.nan)
    for i, mj in enumerate(m):
        try:
            alpha[i] = noise_id(trace, int(mj))[0]
        except (ValueError, OverflowError):
            pass
    out["alpha"] = (m / fs, alpha, len(trace) // m > MIN_AVERAGED_VALUES)
    return out


def z_distribution(z, bins=60):
    """Histogram (density) of a plateau's z trace and the fitted skew-normal (mtstats.skewnorm_mle_fit, the
    extension's fit; a normal when the skew is not significant). Returns centres, density, grid, pdf."""
    from scipy.stats import skewnorm
    from .mtstats import skewnorm_mle_fit
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if z.size < 2 or np.ptp(z) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])
    density, edges = np.histogram(z, bins=min(bins, max(10, int(np.sqrt(z.size)))), density=True)
    fit = skewnorm_mle_fit(z)
    grid = np.linspace(edges[0], edges[-1], 300)
    return (edges[:-1] + edges[1:]) / 2, density, grid, skewnorm.pdf(grid, fit["shape"], fit["location"], fit["scale"])