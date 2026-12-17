#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Reference-bead selection from each bead's drift relative to the other reference beads.

Model: r_i(t) = c(t) + d_i(t) + n_i(t), common drift + the bead's own drift + tracking noise.
The subtracted reference is the mean of the selected beads, so a good reference has small d_i.

- Glitches are found on each bead alone: samples farther than 10 robust standard deviations
  (1.4826 x MAD, Huber) from the bead's 1 s running median; they are replaced by interpolation.
- Drift of bead i: overlapping Allan deviation of
r_i - median_j r_j, each bead first centred on its own median.
- A bead is flagged when, at some tau and on some axis, both
  (i)  log sigma_i exceeds median_j log sigma_j by more than 3 x 1.4826 x MAD_j log sigma_j, and
  (ii) sigma_i > sqrt(2) x median_j sigma_j: removing it then lowers the Allan variance
       sum(sigma^2)/n^2 of the averaged reference.
- Three references: flagged when sigma_i > 3 x both others. Two: the pair cannot be attributed.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GLITCH_K = 10.0     # robust standard deviations from the running median that make a glitch
GLITCH_WINDOW_S = 1.0
OUTLIER_K = 3.0     # robust standard deviations of log sigma for criterion (i)
HARM_FACTOR = np.sqrt(2)  # criterion (ii)
THREE_BEAD_FACTOR = 3.0
TAU_POINTS = 24
MAD_TO_SD = 1.4826  # Gaussian consistency factor of the MAD (Huber)


def glitch_mask(x, fs, k=GLITCH_K, window_s=GLITCH_WINDOW_S):
    """True where x is a tracking glitch, judged on this trace alone (NaNs count as glitches)."""
    x = np.asarray(x, dtype=float)
    window = max(3, int(round(window_s * fs)) | 1)
    resid = x - pd.Series(x).rolling(window, center=True, min_periods=1).median().to_numpy()
    mid = np.nanmedian(resid)
    mad = np.nanmedian(np.abs(resid - mid))
    bad = ~np.isfinite(x)
    if mad > 0:
        bad |= np.abs(resid - mid) > k * MAD_TO_SD * mad
    return bad


def fill(x, bad):
    """x with the samples marked in `bad` replaced by linear interpolation."""
    x = np.asarray(x, dtype=float)
    if not bad.any():
        return x
    if bad.all():
        return np.zeros_like(x)
    i = np.arange(x.size)
    out = x.copy()
    out[bad] = np.interp(i[bad], i[~bad], x[~bad])
    return out


def allan_deviation(x, ms):
    """Overlapping Allan deviation of x for averaging windows of ms samples."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    out = np.empty(len(ms))
    for k, m in enumerate(ms):
        a = (c[m:] - c[:-m]) / m
        d = a[m:] - a[:-m]
        out[k] = np.sqrt(0.5 * np.mean(d * d)) if d.size else np.nan
    return out


def tau_windows(n_samples, fs, tau_max):
    """Averaging windows (samples) from one frame to tau_max, log spaced."""
    top = max(1, min(int(tau_max * fs), n_samples // 10))
    return np.unique(np.round(np.logspace(0, np.log10(top), TAU_POINTS)).astype(int))


def masked_positions(pos, fs, beads, enabled=True):
    """pos[:, beads, :] with glitches interpolated, and the glitch masks (frames x beads x axes)."""
    sub = np.asarray(pos[:, beads, :], dtype=float)
    masks = np.zeros(sub.shape, dtype=bool)
    out = sub.copy()
    for j in range(sub.shape[1]):
        for ax in range(sub.shape[2]):
            bad = glitch_mask(sub[:, j, ax], fs) if enabled else ~np.isfinite(sub[:, j, ax])
            masks[:, j, ax] = bad
            out[:, j, ax] = fill(sub[:, j, ax], bad)
    return out, masks


def relative_parts(clean, used):
    """Each bead's own median position (beads x axes) and the median of the used, centred beads (frames x axes).

    Bead j relative to the others is clean[:, j] - own[j] - common.
    """
    own = np.median(clean, axis=0)
    common = np.empty((clean.shape[0], clean.shape[2]))
    for ax in range(clean.shape[2]):
        common[:, ax] = np.median(clean[:, used, ax] - own[used, ax], axis=1)
    return own, common


def drift_curves(clean, used, ms, parts=None):
    """Allan deviation of each bead minus the median of the used beads: (axes, tau, beads)."""
    own, common = parts if parts is not None else relative_parts(clean, used)
    out = np.empty((clean.shape[2], len(ms), clean.shape[1]))
    for ax in range(clean.shape[2]):
        for j in range(clean.shape[1]):
            out[ax, :, j] = allan_deviation(clean[:, j, ax] - own[j, ax] - common[:, ax], ms)
    return out


def averaged_reference(sigma, used):
    """Allan deviation of the mean of the used beads, from independent beads: sqrt(sum sigma^2)/n."""
    n = int(np.sum(used))
    if n == 0:
        return np.full(sigma.shape[:2], np.nan)
    return np.sqrt(np.sum(sigma[:, :, used] ** 2, axis=2)) / n


def threshold(sigma):
    """sigma above which a bead is flagged, per axis and tau: median x max(sqrt 2, exp(3 x 1.4826 x MAD log))."""
    logs = np.log(np.maximum(sigma, np.finfo(float).tiny))  # still beads (sigma 0, e.g. simulated) stay finite
    med = np.median(logs, axis=2)
    mad = MAD_TO_SD * np.median(np.abs(logs - med[..., None]), axis=2)
    return np.exp(med) * np.maximum(HARM_FACTOR, np.exp(OUTLIER_K * mad))


@dataclass
class ReferenceDrift:
    beads: np.ndarray              # bead indices of the reference beads
    taus: np.ndarray               # s
    sigma: np.ndarray              # (axes, tau, beads) nm, against the median of all reference beads
    limit: np.ndarray              # (axes, tau) nm; NaN when fewer than 4 reference beads
    flagged: np.ndarray            # bool per reference bead: suggested exclusion
    reasons: list                  # plain-language reason per reference bead ('' = fine)
    glitches: np.ndarray           # masked frames per reference bead (all axes)
    masks: np.ndarray = field(repr=False)   # frames x beads x axes
    clean: np.ndarray = field(repr=False)   # positions with glitches interpolated, frames x beads x axes
    note: str = ""


def assess(pos, fs, reference_beads, tau_max, mask=True, masked=None):
    """Drift of every reference bead and the suggested selection.

    masked: (clean, masks) of masked_positions for these beads and mask setting, when already known
    (it depends on the traces only, not on tau_max), else they are computed here.
    """
    beads = np.asarray(reference_beads, dtype=int)
    clean, masks = masked if masked is not None else masked_positions(pos, fs, beads, mask)
    n = len(beads)
    ms = tau_windows(clean.shape[0], fs, tau_max)
    taus = ms / fs
    every = np.ones(n, dtype=bool)
    flagged = np.zeros(n, dtype=bool)
    reasons = [""] * n
    limit = np.full((clean.shape[2], len(ms)), np.nan)
    note = ""
    if n < 2:
        sigma = np.full((clean.shape[2], len(ms), n), np.nan)
        note = "Reference subtraction needs at least one reference bead; drift needs two to be measured."
    elif n == 2:
        sigma = drift_curves(clean, every, ms)  # each is ± half the pair difference: same for both
        note = ("With two reference beads only their difference can be measured; "
                "a third is needed to tell which bead drifts.")
    else:
        sigma = drift_curves(clean, every, ms)
        if n == 3:
            note = "With three reference beads a bead is flagged when it drifts three times more than both others."
            for j in range(3):
                others = np.delete(sigma, j, axis=2)
                over = sigma[:, :, j] > THREE_BEAD_FACTOR * others.max(axis=2)
                if over.any():
                    flagged[j] = True
                    reasons[j] = _reason(over, sigma[:, :, j] / np.median(sigma, axis=2), taus)
        else:
            limit = threshold(sigma)
            over = sigma > limit[..., None]
            for j in range(n):
                if over[:, :, j].any():
                    flagged[j] = True
                    reasons[j] = _reason(over[:, :, j], sigma[:, :, j] / np.median(sigma, axis=2), taus)
    glitches = masks.any(axis=2).sum(axis=0)
    return ReferenceDrift(beads, taus, sigma, limit, flagged, reasons, glitches, masks, clean, note)


def _reason(over, ratio, taus):
    """'Drifts on z at 40–600 s, 4.5 × median' from the (axes, tau) where a bead is over the limit."""
    axes = [a for a in range(over.shape[0]) if over[a].any()]
    k = np.flatnonzero(over.any(axis=0))
    worst = np.nanmax(np.where(over, ratio, np.nan))
    letters = ["XYZ"[a] for a in axes]
    names = letters[0] if len(letters) == 1 else ", ".join(letters[:-1]) + " and " + letters[-1]
    return f"Drifts on {names} at {_tau(taus[k[0]])}–{_tau(taus[k[-1]])}, {worst:.1f} × median"


def _tau(t):
    if t < 1:
        return f"{t * 1000:.0f} ms"
    return f"{t:.2g} s" if t < 100 else f"{t:.0f} s"


# Tracking noise ---------------------------------------------------------------------------------------------
WHITE_WINDOWS = np.arange(1, 9)  # averaging windows (frames) over which the white term is read


def _white_variance(d, bad):
    """sigma^2 (per frame) of the white part of d: least squares of AV(m) = sigma^2/m + b*m, b >= 0, over
    WHITE_WINDOWS (b absorbs slow noise). Windows touching a masked frame are left out."""
    c = np.concatenate([[0.0], np.cumsum(np.where(bad, 0.0, d))])
    cb = np.concatenate([[0], np.cumsum(bad)])
    ms, av = [], []
    for m in WHITE_WINDOWS:
        if len(d) < 4 * m:
            break
        a = (c[m:] - c[:-m]) / m
        ok = (cb[m:] - cb[:-m]) == 0
        diff, good = a[m:] - a[:-m], ok[m:] & ok[:-m]
        if good.sum() > 10:
            ms.append(m)
            av.append(0.5 * np.mean(diff[good] ** 2))
    if len(ms) < 2:
        return np.nan
    ms, av = np.asarray(ms, float), np.asarray(av)
    if np.all(av == 0):  # perfectly still (e.g. simulated data without tracking noise)
        return 0.0
    if not np.all(np.isfinite(av)) or np.any(av <= 0):
        return np.nan
    # weighted least squares (relative AV errors about equal: weight 1/AV), 2x2 normal equations in closed
    # form: no LAPACK in fit workers (macOS Accelerate deadlocks in threads)
    a, b = 1 / (ms * av), ms / av
    one = np.ones_like(av)
    saa, sab, sbb, sa, sb = a @ a, a @ b, b @ b, a @ one, b @ one
    det = saa * sbb - sab * sab
    white = (sa * sbb - sb * sab) / det if det > 0 else np.nan
    slow = (sb * saa - sa * sab) / det if det > 0 else -1.0
    if not slow > 0:  # no slow part: white only
        white = sa / saa
    return max(white, 0.0)


def bead_variances(residual_variance):
    """sigma_i^2 of N beads from v_i = Var(r_i - mean r), which is sigma_i^2 (1 - 2/N) + sum_j sigma_j^2 / N^2:
    sum_j sigma_j^2 = N/(N-1) sum_i v_i, then sigma_i^2 = (v_i - sum/N^2) N/(N-2). Two beads cannot be told
    apart: each gets half the sum. Negative estimates are set to 0."""
    v = np.asarray(residual_variance, dtype=float)
    n = len(v)
    total = n / (n - 1) * v.sum()
    if n == 2:
        return np.full(2, total / 2)
    return np.clip((v - total / n**2) * n / (n - 2), 0, None)


def tracking_noise(clean, masks, plateaus):
    """Per-frame tracking-noise variance (nm^2) of each reference bead, per plateau and axis:
    array (plateaus, axes, beads). clean/masks from masked_positions. The white part of each bead's residual
    from the reference mean (common drift cancels) is converted to the bead's own variance (bead_variances)."""
    n = clean.shape[1]
    out = np.full((len(plateaus), clean.shape[2], n), np.nan)
    if n < 2:
        return out
    for p, frames in enumerate(plateaus):
        for ax in range(clean.shape[2]):
            x = clean[frames, :, ax]
            bad = masks[frames, :, ax].any(axis=1)  # the mean is affected by a glitch on any bead
            residual = x - x.mean(axis=1, keepdims=True)
            v = [_white_variance(residual[:, i], bad) for i in range(n)]
            out[p, ax] = bead_variances(v)
    return out


PRIOR_MIN_WIDTH = np.log(2.0)  # the prior allows a magnetic bead's noise variance to differ by a factor 2


def noise_prior(reference_traces):
    """Prior (mu, s) on ln(sigma_b^2), the white tracking-noise variance per frame of a magnetic bead after
    the reference mean is subtracted, from the reference beads of one plateau and axis
    (reference_traces: beads x frames, the beads that make up the subtracted mean).
    Centre: a typical bead's own noise (median of the references) plus the noise the mean adds,
    sum sigma_i^2 / N^2. Width: spread of ln sigma_i^2 over the references, at least PRIOR_MIN_WIDTH.
    None with fewer than two reference beads (the noise cannot be measured)."""
    x = np.asarray(reference_traces, dtype=float)
    n = x.shape[0]
    if n < 2:
        return None
    residual = x - x.mean(axis=0)
    no_mask = np.zeros(x.shape[1], dtype=bool)  # shortcut: glitches are already interpolated in the traces fitted
    sigma2 = bead_variances([_white_variance(r, no_mask) for r in residual])
    if not np.isfinite(sigma2).all() or sigma2.sum() <= 0:
        return None
    centre = np.median(sigma2) + sigma2.sum() / n**2
    logs = np.log(sigma2[sigma2 > 0])
    spread = MAD_TO_SD * np.median(np.abs(logs - np.median(logs))) if logs.size > 2 else 0.0
    return float(np.log(centre)), float(max(PRIOR_MIN_WIDTH, spread))

