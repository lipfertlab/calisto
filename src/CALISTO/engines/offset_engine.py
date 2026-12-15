# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize
from sklearn import mixture

from ..tweezepy import AV
from .engine import BeadType


def reference_z(rawdata, time, bead_specs, mask_glitches=True):
    """z of the reference beads in use in the offset recording (frames x references), glitch-interpolated
    when masking is on; None without reference beads in use."""
    from .reference_engine import masked_positions

    mask = ((bead_specs["Type"] == BeadType.REFERENCE).to_numpy()
            & bead_specs["Include"].to_numpy().astype(bool))
    if not mask.any():
        return None
    refs = np.flatnonzero(mask)
    fs = (len(time) - 1) / (time[-1] - time[0]) if len(time) > 1 else 1.0
    clean, _ = masked_positions(rawdata[:, refs, 2:3], fs, np.arange(len(refs)), mask_glitches)
    return clean[:, :, 0]


def offset_traces(rawdata, time, bead_specs, mask_glitches=True):
    """z of every bead in the offset recording minus the mean z of the reference beads in use.

    The offset recording inherits the choices made for the measurement: the reference beads
    in use (Include) and, when glitch masking is on, glitch-interpolated reference traces.
    """
    ztraces = rawdata[:, :, 2]
    refs = reference_z(rawdata, time, bead_specs, mask_glitches)
    if refs is None:
        return ztraces.astype(float, copy=True)
    return ztraces - refs.mean(axis=1)[:, None]


def process_raw_data(state_manager):
    state_manager.set_state("offset_traces", offset_traces(
        state_manager.get_state("offset_rawdata"), state_manager.get_state("offset_time"),
        state_manager.get_state("bead_specs"),
        state_manager.get_state("mask_reference_glitches") is not False))


def _windows(n):
    """Averaging windows (frames) for the Allan variance: about 20 per decade up to a quarter of the trace."""
    return np.unique(np.round(np.logspace(0, np.log10(max(n // 4, 1)), 100)).astype(int))


def _allan_variance(x, ms):
    """Overlapping Allan variance of x (rate 1: tau in frames) for windows ms."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    out = np.full(len(ms), np.nan)
    for k, m in enumerate(ms):
        a = (c[m:] - c[:-m]) / m
        d = a[m:] - a[:-m]
        if d.size:
            out[k] = 0.5 * np.mean(d * d)
    return out


def reference_smoothing(ref_z):
    """(window in frames, u_track in nm) of the Minimum offset from the reference beads, or None with fewer
    than two of them.

    Each reference minus the mean of the references is what an offset trace is (a bead minus that mean).
    Their Allan variances are averaged over the references, times N/(N-1) (a reference is part of the mean
    it is compared with), and the window is the tau of the minimum: averaging longer no longer reduces the
    tracking error. u_track = sqrt of that minimum: the tracking error left in a moving average over the
    window (for tau past the correlation time the Allan variance is the variance of one tau-average;
    Lansdorp & Saleh, Rev. Sci. Instrum. 83, 025115 (2012), Eqs. 12-13)."""
    if ref_z is None:
        return None
    z = np.asarray(ref_z, dtype=float)
    n_refs = z.shape[1]
    if n_refs < 2 or not np.isfinite(z).all():
        return None
    residual = z - z.mean(axis=1, keepdims=True)
    ms = _windows(len(z))
    av = np.mean([_allan_variance(r, ms) for r in residual.T], axis=0) * n_refs / (n_refs - 1)
    if not np.isfinite(av).any():
        return None
    k = int(np.nanargmin(av))
    return int(ms[k]), float(np.sqrt(av[k]))


def own_smoothing(trace):
    """(window, u) from the bead's own trace when there are no reference beads: the Allan-variance minimum
    of the whole trace (longer averaging no longer lowers it: the force steps or drift take over) and the
    square root of the Allan variance there. It mixes tracking error and the bead's own motion."""
    trace = np.asarray(trace, dtype=float)
    if np.ptp(trace) == 0:
        return 1, 0.0
    ms = _windows(len(trace))
    av = _allan_variance(trace, ms)
    k = int(np.nanargmin(av))
    return int(ms[k]), float(np.sqrt(av[k]))


def moving_average(trace, window):
    """Centred moving average over `window` frames; the trace is padded with its first value on the left
    and its last value on the right, so the result has the trace's length."""
    x = np.asarray(trace, dtype=float)
    window = int(min(max(window, 1), len(x)))
    padded = np.concatenate([np.full(window // 2, x[0]), x, np.full(window - 1 - window // 2, x[-1])])
    c = np.concatenate([[0.0], np.cumsum(padded)])
    return (c[window:] - c[:-window]) / window


def get_minimum_offset(trace, smoothing=None):
    """Minimum of the moving average of the offset trace. `smoothing` = (window, u) from
    reference_smoothing; None: own_smoothing of the trace (no reference beads)."""
    trace = np.asarray(trace, dtype=float)
    if not np.isfinite(trace).all():
        raise ValueError("Offset trace contains NaN or infinite values; fix tracking gaps or use GMM/Manual.")
    window, _ = smoothing or own_smoothing(trace)
    return float(np.min(moving_average(trace, window)))


def minGMM(trace):
    faketime = np.arange(trace.shape[0])
    X = np.vstack((faketime, trace)).T

    # Fit a Gaussian mixture with EM using 4 components
    gmm = mixture.GaussianMixture(
        n_components=4, covariance_type="diag", random_state=0x250796
    ).fit(trace.reshape(-1, 1))
    minidx = np.argmin(gmm.means_)
    mean = gmm.means_[minidx]
    std = np.sqrt(gmm.covariances_[minidx])

    # Fit a Dirichlet process Gaussian mixture using 4 components
    dpgmm = mixture.BayesianGaussianMixture(
        n_components=4, covariance_type="diag", random_state=0x250796
    ).fit(trace.reshape(-1, 1))

    minidx = np.argmin(dpgmm.means_)

    if dpgmm.means_[minidx] < mean:
        mean = dpgmm.means_[minidx]
        std = np.sqrt(dpgmm.covariances_[minidx])

    # Fit a Gaussian mixture with EM using 6 components
    gmm = mixture.GaussianMixture(
        n_components=6, covariance_type="full", random_state=0x250796
    ).fit(X)
    minidx = np.argmin(gmm.means_[:, 1])
    if gmm.means_[minidx, 1] < mean:
        mean = gmm.means_[minidx, 1]
        std = np.sqrt(gmm.covariances_[minidx, 1, 1])

    # Fit a Dirichlet process Gaussian mixture using 6 components
    dpgmm = mixture.BayesianGaussianMixture(
        n_components=6, covariance_type="full", random_state=0x250796
    ).fit(X)
    minidx = np.argmin(dpgmm.means_[:, 1])

    if dpgmm.means_[minidx, 1] < mean:
        mean = dpgmm.means_[minidx, 1]
        std = np.sqrt(dpgmm.covariances_[minidx, 1, 1])

    return mean, std


def get_gmm_offset(trace):
    mean, std = minGMM(trace)
    # if mean is ndarray, convert it to scalar
    if isinstance(mean, np.ndarray):
        mean = mean[0]
    if isinstance(std, np.ndarray):
        std = std[0]

    return mean - std


# Trap (rect) and Gumbel offsets: not offered in the GUI; kept for the SI S3 offset benchmark.
def step_fitfunc(x, widthl, widthr, mean):
    out = np.zeros_like(x)
    mask = np.logical_and(x > widthl, x < np.max(x) - widthr)
    out[mask] = mean

    return out


def line_passing_points(x, x0, y0, x1, y1):
    m = (y1 - y0) / (x1 - x0)
    return y0 + m * (x - x0)


def detailedstep_fitfunc(x, low, center, widthc, widthl, widthr):

    out = np.zeros_like(x)
    regC = np.abs(x - center) <= 0.5 * widthc
    out[regC] = low
    regL = np.abs(x - center + 0.5 * widthc + 0.5 * widthl) < 0.5 * widthl
    regR = np.abs(x - center - 0.5 * widthc - 0.5 * widthr) < 0.5 * widthr

    xL = x[regL]
    xR = x[regR]

    yL = line_passing_points(
        xL, center - 0.5 * widthc - widthl, 0.0, center - 0.5 * widthc, low
    )
    yR = line_passing_points(
        xR, center + 0.5 * widthc, low, center + 0.5 * widthc + widthr, 0.0
    )

    out[regL] = yL
    out[regR] = yR

    return out


def fit_window(x, y, p0):
    offset_lowerbound = y.min()

    low0, widthl0, widthr0 = p0
    full_width = np.max(x) - np.min(x)
    popt, _ = curve_fit(
        step_fitfunc,
        x,
        y,
        p0=(widthl0, widthr0, low0),
        bounds=(
            [0.0, 0.0, offset_lowerbound],
            [0.5 * full_width, 0.5 * full_width, 0.0],
        ),
    )

    widthl0, widthr0, low0 = popt
    widthc0 = full_width - widthl0 - widthr0
    widthlt0 = 0.5 * (widthl0 + widthc0)
    widthrt0 = 0.5 * (widthr0 + widthc0)
    center0 = widthl0 + 0.5 * widthc0
    dpopt, _ = curve_fit(
        detailedstep_fitfunc,
        x,
        y,
        p0=(low0, center0, widthc0, widthlt0, widthrt0),
        bounds=(
            [offset_lowerbound, 0.0, 0.0, 0.0, 0.0],
            [0.0, np.max(x), full_width, full_width, full_width],
        ),
    )

    return dpopt


def get_rect_offset(trace):
    faketime = np.arange(trace.shape[0])
    full_width = float(faketime[-1])
    p0 = (trace.min(), full_width / 3.0, full_width / 3.0)
    offset = fit_window(faketime, trace, p0)[0]
    return offset


def MLE_Gumbel(data):

    def neg_LL_Gumbel(parameters):

        # extract parameters
        loc, scale = parameters

        # predict the output
        # Calculate the log-likelihood for normal distribution
        LL = np.sum(stats.gumbel_r.logpdf(data, loc, scale))

        # Calculate the negative log-likelihood
        neg_LL = -1.0 * LL

        return neg_LL

    return neg_LL_Gumbel


def get_gumbel_offset(trace):
    faketime = np.arange(trace.shape[0])
    full_width = float(faketime[-1])
    p0 = (trace.min(), full_width / 3.0, full_width / 3.0)
    popt = fit_window(faketime, trace, p0)

    _, center, widthc, _, _ = popt
    regC = np.abs(faketime - center) <= 0.5 * widthc

    mintrace = trace[regC]
    mean0 = np.mean(mintrace)
    var0 = np.var(mintrace)

    scale0 = np.sqrt(6.0 * var0) / np.pi
    loc0 = mean0 - np.euler_gamma * scale0

    neg_LL_func = MLE_Gumbel(mintrace)
    mle_model = minimize(neg_LL_func, np.array([loc0, scale0]), method="L-BFGS-B")

    return mle_model.x[0]


METHOD_TOLERANCE_NM = 200.0  # Minimum and GMM disagree by more than this
MEDIAN_TOLERANCE_NM = 500.0  # beads share one surface, so offsets lie close together


def _both_offsets(trace, smoothing=None):
    """(Minimum, GMM, statistical error of Minimum) of one trace; NaN for a method that fails."""
    trace = np.asarray(trace, dtype=float)
    try:
        smoothing = smoothing or own_smoothing(trace)
        minimum, u_stat = get_minimum_offset(trace, smoothing), smoothing[1]
    except ValueError:
        minimum = u_stat = np.nan
    finite = trace[np.isfinite(trace)]
    gmm = float(get_gmm_offset(finite)) if finite.size else np.nan
    return minimum, gmm, u_stat


def bead_offsets(traces, bead_ids, progress=None, smoothing=None):
    """(Minimum, GMM, statistical error of Minimum) for each bead, computed in worker processes.
    `smoothing`: reference_smoothing of the recording; None: each bead's own (no reference beads).

    `progress(bead, result)` is called as each bead finishes, so a caller can show partial results.
    """
    from concurrent.futures import as_completed

    from .parallel_fits import _pool_executor
    pool = _pool_executor()
    futures = {pool.submit(_both_offsets, np.ascontiguousarray(traces[:, b]), smoothing): b for b in bead_ids}
    results = {}
    for future in as_completed(futures):
        b = futures[future]
        results[b] = future.result()
        if progress is not None:
            progress(b, results[b])
    return [results[b] for b in bead_ids]


def offset_table(traces, specs, results=None, smoothing=None):
    """Minimum and GMM offsets of every magnetic bead, their uncertainty, and flags
    for suspicious offsets.

    Offset_Error = sqrt(u_stat**2 + u_method**2) (GUM, JCGM 100:2008, Eq. 10), with
    u_stat the tracking error left after the moving average (reference_smoothing, or own_smoothing without
    reference beads) and u_method = |Minimum - GMM| / (2 sqrt 3), a
    rectangular distribution between the two methods (GUM 4.3.7). It is NaN when the
    methods disagree: the offset must then be checked by hand. It describes the
    Minimum offset; it does not apply to an offset entered by hand.

    Flags: the two methods differ by more than METHOD_TOLERANCE_NM; the offset in use
    (else Minimum, else GMM) is more than MEDIAN_TOLERANCE_NM from the median of the
    included magnetic beads; the trace has tracking gaps (NaN).
    `results`: per-bead (Minimum, GMM, u_stat) already computed by bead_offsets.
    """
    ids = np.flatnonzero((specs["Type"] == BeadType.MAGNETIC).to_numpy())
    if results is None:
        results = bead_offsets(traces, ids, smoothing=smoothing)
    table = pd.DataFrame({
        "#Bead_ID": ids,
        "Include": specs["Include"].to_numpy()[ids].astype(bool),
        "Offset_Minimum": [r[0] for r in results],
        "Offset_GMM": [r[1] for r in results],
        "Offset_Used": specs["Offset"].to_numpy(dtype=float)[ids],
        "Tracking_Gaps": [not np.isfinite(traces[:, b]).all() for b in ids],
    })
    table["Method_Difference"] = table["Offset_Minimum"] - table["Offset_GMM"]
    reference = table["Offset_Used"].fillna(table["Offset_Minimum"]).fillna(table["Offset_GMM"])
    median = reference[table["Include"]].median()
    table["Distance_From_Median"] = reference - median
    table["Methods_Disagree"] = table["Method_Difference"].abs() > METHOD_TOLERANCE_NM
    table["Far_From_Median"] = table["Distance_From_Median"].abs() > MEDIAN_TOLERANCE_NM
    table["Suspicious"] = table[["Methods_Disagree", "Far_From_Median", "Tracking_Gaps"]].any(axis=1)
    table["Offset_Error_Stat"] = [r[2] for r in results]
    table["Offset_Error_Method"] = table["Method_Difference"].abs() / (2 * np.sqrt(3))
    table["Offset_Error"] = np.where(table["Methods_Disagree"], np.nan,
                                     np.hypot(table["Offset_Error_Stat"], table["Offset_Error_Method"]))
    return table


def batch_offsets(state_manager):
    """offset_table of the state's offset traces and bead table."""
    return offset_table(state_manager.get_state("offset_traces"), state_manager.get_state("bead_specs"),
                        smoothing=state_smoothing(state_manager))


def state_smoothing(state_manager):
    """reference_smoothing of the state's offset recording; None without the raw recording."""
    raw = state_manager.get_state("offset_rawdata")
    if raw is None:
        return None
    return reference_smoothing(reference_z(
        raw, state_manager.get_state("offset_time"),
        state_manager.get_state("bead_specs"), state_manager.get_state("mask_reference_glitches") is not False))
