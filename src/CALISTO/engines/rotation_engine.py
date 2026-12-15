# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Automatic classification of rotation tests.

The magnet is turned at a high-force plateau and at a low-force plateau. Per plateau the
bead's z is averaged per whole turn and tested for a monotone dependence on the turns:

* Spearman rank correlation of the turn-averaged z with the turns: p < P_MAX, |rho| >= RHO_MIN;
* z change = |Theil-Sen slope| x turn range, larger than the largest z change of the
  reference beads on the same plateau (rotating the magnets shifts every bead a little);
* at high force the change must also be at least HIGH_LOW_MIN of the bead's low-force
  change (illumination changes cause small apparent z changes at high force).

No change at either force: nicked. Change at both: multiple tethered. Change only at low
force: supercoilable. Change only at high force: flagged for review.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

from .engine import BeadType, TetherType

P_MAX = 0.01
RHO_MIN = 0.5
HIGH_LOW_MIN = 0.10
REVIEW = "review"
CLASSES = {(False, False): TetherType.NICKED, (True, True): TetherType.DOUBLETETHERED,
           (False, True): TetherType.SUPERCOILABLE, (True, False): REVIEW}


def rotating_plateaus(mag_pos, mag_rot, decimals=2):
    """Masks (high force, low force): of the magnet positions at which the magnet turns by
    at least one turn, the smallest is high force and the largest is low force."""
    level = np.round(mag_pos, decimals)
    turning = [v for v in np.unique(level) if np.ptp(mag_rot[level == v]) >= 1]
    if len(turning) < 2:
        raise ValueError("Rotation test needs magnet rotation at two magnet positions.")
    return level == min(turning), level == max(turning)


def _turn_averages(z, mag_rot, mask):
    ok = mask & np.isfinite(z)
    means = pd.Series(z[ok]).groupby(np.round(mag_rot[ok])).mean()
    return means.index.to_numpy(float), means.to_numpy()


def _plateau_stats(z, mag_rot, mask):
    """(rho, p, z change) of one bead on one plateau."""
    turns, zmean = _turn_averages(z, mag_rot, mask)
    if turns.size < 3:
        return np.nan, np.nan, np.nan
    rho, p = spearmanr(turns, zmean)
    return rho, p, abs(theilslopes(zmean, turns)[0]) * np.ptp(turns)


def classify_rotation_test(z, mag_pos, mag_rot, magnetic_ids, reference_ids):
    """Classification table for the magnetic beads. z: (frames, beads)."""
    masks = dict(zip(("high", "low"), rotating_plateaus(mag_pos, mag_rot)))
    ref_change = {n: max((_plateau_stats(z[:, r], mag_rot, m)[2] for r in reference_ids), default=0.0)
                  for n, m in masks.items()}
    rows = []
    for b in magnetic_ids:
        stats = {n: _plateau_stats(z[:, b], mag_rot, m) for n, m in masks.items()}
        changes = {n: bool(stats[n][1] < P_MAX and abs(stats[n][0]) >= RHO_MIN and stats[n][2] > ref_change[n])
                   for n in masks}
        changes["high"] = changes["high"] and stats["high"][2] >= HIGH_LOW_MIN * stats["low"][2]
        row = {"#Bead_ID": b, "Class": CLASSES[(changes["high"], changes["low"])]}
        for n in masks:
            row.update({f"Rho_{n}": stats[n][0], f"P_{n}": stats[n][1], f"Z_Change_{n}": stats[n][2],
                        f"Reference_Z_Change_{n}": ref_change[n]})
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else ["#Bead_ID", "Class"])  # no beads: columns still exist


def classify_rotation_beads(state_manager):
    """Classify every magnetic bead and set its tether type. Beads in the review class keep
    their tether type and are listed in state "rotation_review"; inclusion is not changed."""
    specs = state_manager.get_state("bead_specs")
    types = specs["Type"].to_numpy()
    reference_ids = np.flatnonzero((types == BeadType.REFERENCE) & specs["Include"].to_numpy(bool))
    table = classify_rotation_test(state_manager.get_state("rot_bead_pos")[:, :, 2],
                                   state_manager.get_state("rot_mag_pos"), state_manager.get_state("rot_mag_rot"),
                                   np.flatnonzero(types == BeadType.MAGNETIC), reference_ids)
    for b, cls in zip(table["#Bead_ID"], table["Class"]):
        if cls != REVIEW:
            specs.loc[b, "Tether Type"] = cls
    state_manager.set_state("bead_specs", specs)
    state_manager.set_state("rotation_review", [int(b) for b in table.loc[table["Class"] == REVIEW, "#Bead_ID"]])
    state_manager.set_state("rotation_classification", table)
    return table
