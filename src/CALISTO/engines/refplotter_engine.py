# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
import pyqtgraph as pyg
from .engine import BeadType, TestResult

from .traceplotter_engine import cmap64
from ..gui.plotstyle import EMPHASIS_WIDTH, LINE_WIDTH

pens = [pyg.mkPen(color=c, width=LINE_WIDTH) for c in cmap64]


def table_cell_changed(row, column, status_manager, table, beadids, agent="user"):
    # the cell in the table has been changed, update the bead_specs
    bead_specs = status_manager.get_state("bead_specs")
    beadid = beadids[row]
    if column == 0:  # Plot
        pass  # plot
    elif column == 1:  # include
        checked = table.cellWidget(row, 1).isChecked()
        bead_specs.iloc[beadid, 4] = checked
        if checked:
            bead_specs.loc[beadid, "Test Result"] = (
                TestResult.INCLUDED_BY_USER_REFPLOTTER
                if agent == "user"
                else TestResult.INCLUDED_BY_ALGO_REFPLOTTER
            )
        else:
            bead_specs.loc[beadid, "Test Result"] = (
                TestResult.EXCLUDED_BY_USER_REFPLOTTER
                if agent == "user"
                else TestResult.EXCLUDED_BY_ALGO_REFPLOTTER
            )

    else:
        raise ValueError("Invalid column index")

    status_manager.set_state("bead_specs", bead_specs)
