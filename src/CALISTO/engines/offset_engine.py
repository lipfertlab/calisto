# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize
from scipy.signal import savgol_filter
from sklearn import mixture

from ..tweezepy import AV
from .engine import BeadType


def offset_traces(rawdata, time, bead_specs, mask_glitches=True):
    """z of every bead in the offset recording minus the mean z of the reference beads in use.

    The offset recording inherits the choices made for the measurement: the reference beads
    in use (Include) and, when glitch masking is on, glitch-interpolated reference traces.
    """
    from .reference_engine import masked_positions

    ztraces = rawdata[:, :, 2]
    mask = ((bead_specs["Type"] == BeadType.REFERENCE).to_numpy()
            & bead_specs["Include"].to_numpy().astype(bool))
    if not mask.any():
        return ztraces.astype(float, copy=True)
    refs = np.flatnonzero(mask)
    fs = (len(time) - 1) / (time[-1] - time[0]) if len(time) > 1 else 1.0
    clean, _ = masked_positions(rawdata[:, refs, 2:3], fs, np.arange(len(refs)), mask_glitches)
    reftrace = clean[:, :, 0].mean(axis=1)
    return ztraces - reftrace[:, None]


def process_raw_data(state_manager):
    state_manager.set_state("offset_traces", offset_traces(
        state_manager.get_state("offset_rawdata"), state_manager.get_state("offset_time"),
        state_manager.get_state("bead_specs"),
        state_manager.get_state("mask_reference_glitches") is not False))


def _segment_gain(cs, a, b):
    """S^2/n of segments [a, b); maximising the total gain minimises the squared error."""
    return (cs[b] - cs[a]) ** 2 / (b - a)


def _best_two_changepoints(cs, n, lo, hi, min_size, step):
    """Exhaustive search of change points i < j on a grid (exact for step=1)."""
    best = (-np.inf, None, None)
    for i in range(max(lo[0], min_size), min(hi[0], n - 2 * min_size) + 1, step):
        js = np.arange(max(lo[1], i + min_size), min(hi[1], n - min_size) + 1, step)
        if len(js) == 0:
            continue
        gain = _segment_gain(cs, 0, i) + _segment_gain(cs, i, js) + _segment_gain(cs, js, n)
        k = int(np.argmax(gain))
        if gain[k] > best[0]:
            best = (gain[k], i, int(js[k]))
    return best[1], best[2]


def split_three_plateaus(trace, min_size=32):
    """Change points (i, j) of the least-squares fit of a piecewise-constant
    function with three levels: trace[:i], trace[i:j], trace[j:].

    Coarse grid first, then an exact search within one grid step of the coarse
    optimum. This matches the exhaustive search unless two splits give almost the
    same error, which a real high/low/high offset trace never does.
    """
    x = np.asarray(trace, dtype=float)
    n = len(x)
    if n < 3 * min_size:
        raise ValueError(f"Offset trace too short to split into 3 plateaus ({n} < {3 * min_size} frames).")
    cs = np.concatenate(([0.0], np.cumsum(x - x.mean())))
    step = max(1, n // 1000)
    i, j = _best_two_changepoints(cs, n, (0, 0), (n, n), min_size, step)
    return _best_two_changepoints(cs, n, (i - step, j - step), (i + step, j + step), min_size, 1)


def av_floor_tau(trc):
    """Averaging time (frames) of the Allan-variance minimum after the thermal peak.

    With camera averaging the AV is smallest at the shortest tau, peaks near the
    bead's correlation time and then falls to the drift floor. The global argmin
    would pick tau = 1 frame (no smoothing), so the minimum is searched to the
    right of the peak.
    """
    if np.ptp(trc) == 0:  # flat plateau: AV undefined, nothing to smooth
        return 1
    av = AV(trc, 1)  # fsample = 1, so tau is in frames
    y = av.data["y"]
    peak = int(np.nanargmax(y))
    return int(av.data["x"][peak + np.nanargmin(y[peak:])])


def smoothmin(trc, wdivisor=2, polyo=3, windowmin=10):
    """Minimum of one plateau after Savitzky-Golay smoothing; window = half the
    averaging time of the Allan-variance floor (av_floor_tau)."""
    tau = av_floor_tau(trc)
    owl = min(max(windowmin, tau // wdivisor), len(trc))
    if owl <= polyo:
        return float(np.min(trc))
    smooth_trace = savgol_filter(trc, window_length=owl, polyorder=polyo)
    # Savitzky-Golay can overshoot below the data; never go below the raw minimum.
    return float(max(np.min(trc), np.min(smooth_trace)))


def smooth(trc, wdivisor=2, polyo=3, windowmin=10):
    """The Savitzky-Golay smoothed plateau that smoothmin takes its minimum from."""
    tau = av_floor_tau(trc)
    owl = min(max(windowmin, tau // wdivisor), len(trc))
    if owl <= polyo:
        return np.asarray(trc, dtype=float)
    return savgol_filter(trc, window_length=owl, polyorder=polyo)


def smoothed_trace(trace):
    """The whole offset trace as the Minimum method sees it: each of the three plateaus
    smoothed with its own window. NaN when the trace cannot be split (tracking gaps)."""
    trace = np.asarray(trace, dtype=float)
    try:
        if not np.isfinite(trace).all():
            raise ValueError
        i, j = split_three_plateaus(trace)
    except ValueError:
        return np.full(trace.shape, np.nan)
    return np.concatenate([smooth(s) for s in (trace[:i], trace[i:j], trace[j:])])


def minimum_smoothing(trace, wdivisor=2, windowmin=10):
    """(tau* in frames, filter window in frames) of the plateau the Minimum method takes its minimum from;
    None when the trace cannot be split."""
    trace = np.asarray(trace, dtype=float)
    try:
        if not np.isfinite(trace).all():
            raise ValueError
        i, j = split_three_plateaus(trace)
    except ValueError:
        return None
    segments = (trace[:i], trace[i:j], trace[j:])
    low = segments[int(np.argmin([smoothmin(s) for s in segments]))]
    tau = av_floor_tau(low)
    return tau, min(max(windowmin, tau // wdivisor), len(low))


def get_minimum_offset(trace):
    """Offset trace = high / low / high force plateaus. Split it into the three
    plateaus, smooth each with its own AV-minimum window and take the lowest minimum."""
    trace = np.asarray(trace, dtype=float)
    if not np.isfinite(trace).all():
        raise ValueError("Offset trace contains NaN or infinite values; fix tracking gaps or use GMM/Manual.")
    i, j = split_three_plateaus(trace)
    return min(smoothmin(segment) for segment in (trace[:i], trace[i:j], trace[j:]))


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


def minimum_offset_error(trace):
    """Statistical uncertainty of the Minimum offset: square root of the Allan
    variance at the smoothing time tau* of the plateau that gives the minimum.
    For tau beyond the correlation time, neighbouring tau-averages are uncorrelated
    and the Allan variance equals the variance of one tau-average (Lansdorp & Saleh,
    Rev. Sci. Instrum. 83, 025115 (2012), Eqs. 12-13 and Sec. III.B)."""
    i, j = split_three_plateaus(trace)
    segments = (trace[:i], trace[i:j], trace[j:])
    low = segments[int(np.argmin([smoothmin(s) for s in segments]))]
    if np.ptp(low) == 0:
        return 0.0
    tau = av_floor_tau(low)
    av = AV(low, 1)
    return float(np.sqrt(av.data["y"][np.argmin(np.abs(np.asarray(av.data["x"]) - tau))]))


def _both_offsets(trace):
    """(Minimum, GMM, statistical error of Minimum) of one trace; NaN for a method that fails."""
    trace = np.asarray(trace, dtype=float)
    try:
        minimum = get_minimum_offset(trace)
        u_stat = minimum_offset_error(trace)
    except ValueError:
        minimum = u_stat = np.nan
    finite = trace[np.isfinite(trace)]
    gmm = float(get_gmm_offset(finite)) if finite.size else np.nan
    return minimum, gmm, u_stat


def bead_offsets(traces, bead_ids, progress=None):
    """(Minimum, GMM, statistical error of Minimum) for each bead, computed in worker processes.

    `progress(bead, result)` is called as each bead finishes, so a caller can show partial results.
    """
    from concurrent.futures import as_completed

    from .parallel_fits import _pool_executor
    pool = _pool_executor()
    futures = {pool.submit(_both_offsets, np.ascontiguousarray(traces[:, b])): b for b in bead_ids}
    results = {}
    for future in as_completed(futures):
        b = futures[future]
        results[b] = future.result()
        if progress is not None:
            progress(b, results[b])
    return [results[b] for b in bead_ids]


def offset_table(traces, specs, results=None):
    """Minimum and GMM offsets of every magnetic bead, their uncertainty, and flags
    for suspicious offsets.

    Offset_Error = sqrt(u_stat**2 + u_method**2) (GUM, JCGM 100:2008, Eq. 10), with
    u_stat from minimum_offset_error and u_method = |Minimum - GMM| / (2 sqrt 3), a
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
        results = bead_offsets(traces, ids)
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
    return offset_table(state_manager.get_state("offset_traces"), state_manager.get_state("bead_specs"))
