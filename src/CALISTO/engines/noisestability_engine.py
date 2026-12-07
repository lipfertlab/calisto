from typing import NamedTuple

import numpy as np

from ..tweezepy.allanvar import m_generator, noise_id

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
