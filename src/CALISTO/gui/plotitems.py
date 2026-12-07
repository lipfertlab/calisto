"""Plot items shared by all windows."""
import numpy as np
import pyqtgraph as pyg

# A lower error bar that reaches zero or below has no end on a log axis; draw it
# this many decades long instead (it then visibly runs off the bottom of the data).
_LOG_OPEN_END_DECADES = 3.0

_DATA_KEYS = ("x", "y", "top", "bottom", "left", "right", "height", "width")


def _log_bars(v, plus, minus):
    """Values and asymmetric bar lengths of v (+plus, -minus) in log10 units."""
    v = np.asarray(v, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lv = np.where(v > 0, np.log10(v), np.nan)
        up = np.log10(v + plus) - lv
        low = v - minus
        down = np.where(low > 0, lv - np.log10(np.where(low > 0, low, 1.0)), _LOG_OPEN_END_DECADES)
    return lv, up, down


class LogErrorBarItem(pyg.ErrorBarItem):
    """ErrorBarItem that follows the plot's log axes (reviewer R1.19).

    pyqtgraph's ErrorBarItem has no setLogMode, so on a log axis its bars are
    drawn in linear units inside a log10 view. This item keeps the linear data and
    redraws the bars in log units when the plot switches an axis to log.
    """

    def __init__(self, **opts):
        self._linear = {}
        self._log = (False, False)
        super().__init__(**opts)

    def setData(self, **opts):  # setOpts and __init__ also land here
        for key in _DATA_KEYS:
            if key in opts:
                self._linear[key] = opts.pop(key)
        pyg.ErrorBarItem.setData(self, **opts, **self._transformed())

    def setLogMode(self, x=None, y=None):
        self._log = (bool(x), bool(y))
        pyg.ErrorBarItem.setData(self, **self._transformed())

    def _transformed(self):
        d = dict(self._linear)
        out = {key: d.get(key) for key in _DATA_KEYS}
        for axis, (v, plus, minus, sym), log in (
            ("y", ("y", "top", "bottom", "height"), self._log[1]),
            ("x", ("x", "right", "left", "width"), self._log[0]),
        ):
            if not log or d.get(v) is None:
                continue
            half = None if d.get(sym) is None else np.asarray(d[sym], dtype=float) / 2.0
            p = d.get(plus) if d.get(plus) is not None else (half if half is not None else 0.0)
            m = d.get(minus) if d.get(minus) is not None else (half if half is not None else 0.0)
            out[v], out[plus], out[minus] = _log_bars(d[v], p, m)
            out[sym] = None
        return out
