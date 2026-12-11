# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import numpy as np
import pyqtgraph as pyg
from .engine import BeadType

from .traceplotter_engine import cmap64
from ..gui.plotstyle import EMPHASIS_WIDTH, LINE_WIDTH  # noqa: E402

pens = [pyg.mkPen(color=c, width=EMPHASIS_WIDTH) for c in cmap64]


def consecutive(data, stepsize=1):
    return np.split(data, np.where(np.diff(data) != stepsize)[0] + 1)


def identify_plateaus(zmag_pos, tolerance, min_plateau_length):
    indices = np.arange(zmag_pos.shape[0])
    zmag_const = np.abs(zmag_pos[:-1] - zmag_pos[1:]) < tolerance
    constindices = (indices[:-1])[zmag_const]

    return [group for group in consecutive(constindices)
            if group.size > min_plateau_length]


def get_bead_inclusion_array(state_manager, plateaus):
    nbeads = state_manager.get_state("#beads")
    nplt = len(plateaus)

    inclusion_array = np.ones((nbeads, nplt), dtype=bool)
    return inclusion_array
