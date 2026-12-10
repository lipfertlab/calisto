# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""First look at every bead before any analysis: robust noise, its dependence on the magnet
position, the z range, and a suggested bead type.

All estimators are robust to tracking glitches: centre = median, spread = 1.4826 · MAD (the
MAD-to-SD factor for Gaussian data, Huber, Robust Statistics, Wiley 1981). Windows are 10 s
long, evaluated every 1 s; windows in which the magnet moves are left out.
"""
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import spearmanr

from .engine import BeadType

MAD_TO_SD = 1.4826   # Huber (1981)
WINDOW_S = 10.0      # rolling window
STEP_S = 1.0         # spacing of evaluated windows
MOVE_FACTOR = 5.0    # magnet still: half-window medians differ by <= 5 sigma_m (or the resolution)
TETHERED_RHO = -0.5  # tethered: median z falls as the magnet moves away, rho <= -0.5
STUCK_RATIO = 2.0    # reference whose rolling sigma (x and y) grows > 2x: possible stuck magnetic bead

NOTE_STUCK = "Possible stuck magnetic bead"
NOTE_TRASH = "Median z does not follow the magnet (possible ruptured bead)"


@dataclass
class BeadSurvey:
    sigma_p5: np.ndarray        # (beads, 3) nm, 5th percentile of the rolling robust SD
    sigma_p95: np.ndarray       # (beads, 3) nm, 95th percentile
    rho_sigma: np.ndarray       # (beads, 3) Spearman rho of rolling SD vs magnet position
    z_range: np.ndarray         # (beads,) nm, p95 - p5 of the z trace
    rho_z: np.ndarray           # (beads,) Spearman rho of rolling median z vs magnet position
    types: list                 # BeadType per bead
    type_source: str            # "file" or "data"
    include: np.ndarray         # (beads,) bool, suggested inclusion
    notes: list = field(default_factory=list)
    windows: int = 0            # evaluated windows with the magnet still
    done: int = 0               # beads whose numbers are filled in; types and notes come last
    cancelled: bool = False     # set by the caller to stop early (new data, quitting)

    @classmethod
    def empty(cls, nb):
        nan = lambda *shape: np.full(shape, np.nan)
        return cls(nan(nb, 3), nan(nb, 3), nan(nb, 3), nan(nb), nan(nb), [None] * nb, "", np.ones(nb, bool), [""] * nb)


def _windows(x, w, step):
    """(n_windows, w) view of consecutive windows of length w, every `step` samples."""
    return sliding_window_view(x, w, axis=0)[::step]


def _median(a, axis):
    return np.nanmedian(a, axis=axis) if np.isnan(a).any() else np.median(a, axis=axis)


def magnet_still(mag, w, step):
    """True for each window in which the magnet does not move.

    Noise of the recording: sigma_m = 1.4826 · MAD(frame-to-frame change) / sqrt(2); moves are rare,
    so the median ignores them. A window is still when the medians of its two halves differ by at
    most max(5 sigma_m, resolution), resolution = smallest non-zero change in the recording.
    """
    d = np.diff(mag)
    d = d[np.isfinite(d)]
    sigma_m = MAD_TO_SD * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    nonzero = np.abs(d[d != 0])
    resolution = nonzero.min() if nonzero.size else 0.0
    limit = max(MOVE_FACTOR * sigma_m, resolution)
    win = _windows(mag, w, step)
    half = w // 2
    jump = np.abs(_median(win[:, :half], 1) - _median(win[:, half:], 1))
    return jump <= limit, _median(win, 1)


def _largest_gap_split(values):
    """Index boundary of the largest gap in log(values): True for beads below it."""
    v = np.log(np.maximum(values, 1e-12))
    order = np.argsort(v)
    gaps = np.diff(v[order])
    below = np.zeros(len(values), bool)
    if len(values) >= 2:
        below[order[: np.argmax(gaps) + 1]] = True
    return below


def survey(beads, time, mag_time, mag_pos, fsample, file_types=None, out=None, progress_callback=None):
    """Survey every bead. `beads` (frames, beads, 3) in nm, magnet in mm, times in s.

    `file_types`: bead types stored in the data file (HDF5); used as given when present.
    `out`: a BeadSurvey.empty(...) filled in place, bead by bead, so a caller can show partial results;
    `progress_callback(percent, message)` is called after each bead.
    """
    w = max(4, int(round(WINDOW_S * fsample)))
    step = max(1, int(round(STEP_S * fsample)))
    mag = np.interp(time, mag_time, mag_pos)
    still, mag_med = magnet_still(mag, w, step)
    mag_med = mag_med[still]
    nb = beads.shape[1]
    res = out if out is not None else BeadSurvey.empty(nb)
    res.windows = int(still.sum())
    p5, p95, rho_s, rho_z, z_range = res.sigma_p5, res.sigma_p95, res.rho_sigma, res.rho_z, res.z_range
    for k in range(nb):
        for a in range(3):
            if res.cancelled:
                return res
            win = _windows(beads[:, k, a], w, step)[still]
            centre = _median(win, 1)
            sd = MAD_TO_SD * _median(np.abs(win - centre[:, None]), 1)
            p5[k, a], p95[k, a] = np.nanpercentile(sd, [5, 95])
            rho_s[k, a] = spearmanr(mag_med, sd, nan_policy="omit")[0]
            if a == 2:
                rho_z[k] = spearmanr(mag_med, centre, nan_policy="omit")[0]
        zlo, zhi = np.nanpercentile(beads[:, k, 2], [5, 95])
        z_range[k] = zhi - zlo
        res.done = k + 1
        if progress_callback:
            progress_callback(int(100 * (k + 1) / nb), str(k))

    if file_types is not None:
        types, source = list(file_types), "file"
    else:
        # drift is common to all beads; tethered beads extend more: largest gap in the z range
        reference = _largest_gap_split(z_range)
        types = [BeadType.REFERENCE if r else BeadType.MAGNETIC for r in reference]
        source = "data"
    include, notes = res.include, res.notes
    for k in range(nb):
        if types[k] == BeadType.REFERENCE:
            if np.all(p95[k, :2] / p5[k, :2] > STUCK_RATIO):
                notes[k] = NOTE_STUCK
        elif not rho_z[k] <= TETHERED_RHO:
            include[k] = False
            notes[k] = NOTE_TRASH
    res.types, res.type_source = types, source  # set last: types present means the survey is complete
    return res
