# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Line widths and bead colours shared by every plot, so all plots in the app look alike."""
AXIS_WIDTH = 4      # axis lines and ticks
LINE_WIDTH = 2      # data traces
EMPHASIS_WIDTH = 5  # fits, plateaus, markers of a chosen value


def bead_colour(bead, palette):
    """The colour of a bead in every plot: a fixed hue per bead, lightness set for light or dark mode.

    Hues step by the golden angle, so beads with neighbouring numbers get very different hues.
    """
    from PySide6.QtGui import QColor, QPalette
    dark = palette.color(QPalette.ColorRole.Base).lightnessF() < 0.5
    hue = (0.58 + 0.381966 * bead) % 1.0
    return QColor.fromHslF(hue, 0.70, 0.64 if dark else 0.42)
