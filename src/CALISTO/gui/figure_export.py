# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Export a plot panel as PNG, SVG or a plain matplotlib script.

PNG and SVG are the plots as CALISTO draws them (Qt painting, so colours and styling are kept). The script
is built from a small description of the panel's pyqtgraph items (figure_spec, on the GUI thread, cheap):
per axes a list of matplotlib calls with their data, in matplotlib's default look so the user can style
it; only what carries meaning is kept (markers vs lines, dashed lines, legends, labels, log axes, the
visible range, error bars, bands).
"""
import html
import re

import numpy as np
import pyqtgraph as pg

SYMBOLS = {"o": "o", "s": "s", "x": "x", "t": "v", "t1": "^", "t2": ">", "t3": "<", "d": "D", "+": "+",
           "star": "*", "p": "p", "h": "h"}


def _plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def _label(axis):
    text = _plain(axis.labelText)
    units = _plain(axis.labelUnits)
    return f"{text} ({units})" if text and units else text


def _arr(values):
    return np.array(values, dtype=float, copy=True).ravel()


def _data_item(plot, item, calls):
    """PlotDataItem: line, markers or both, from its full (linear) data."""
    env = plot.envelopes.get(item) if hasattr(plot, "envelopes") else None
    x, y = (env.x, env.y) if env is not None else (item.xData, item.yData)
    if x is None or y is None or not len(x):
        return
    x, y = _arr(x), _arr(y) + item.pos().y()
    opts = item.opts
    if isinstance(opts.get("connect"), str) and opts["connect"] == "pairs":  # separate segments: break with NaN
        n = len(x) // 2 * 2
        x, y = (np.column_stack([v[:n].reshape(-1, 2), np.full(n // 2, np.nan)]).ravel() for v in (x, y))
    pen = opts.get("pen")
    line = pen is not None and pg.mkPen(pen).style() != 0  # Qt.NoPen == 0
    symbol = SYMBOLS.get(opts.get("symbol"), "o") if opts.get("symbol") is not None else ""
    fmt = symbol + ("" if not line else "--" if pg.mkPen(pen).style() == 2 else "-")  # 2: Qt.DashLine
    if line and not symbol:  # drop the inside of flat runs (e.g. a magnet at rest): same line, far less data
        inner = np.zeros(len(y), bool)
        inner[1:-1] = (y[1:-1] == y[:-2]) & (y[1:-1] == y[2:])
        x, y = x[~inner], y[~inner]
    kwargs = {"label": item.name()} if item.name() else {}
    calls.append(("plot", [x, y] + ([fmt] if fmt != "-" else []), kwargs))


def _scatter_item(item, calls):
    x, y = item.getData()
    if x is None or not len(x):
        return
    symbol = SYMBOLS.get(item.opts.get("symbol"), "o")
    values = getattr(item, "export_values", None)  # (values, label): colour by value, with a colour bar
    if values is not None and len(values[0]) == len(x):
        calls.append(("scatter", [_arr(x), _arr(y)], {"c": _arr(values[0]), "marker": symbol,
                                                      "colorbar": values[1]}))
    else:
        calls.append(("plot", [_arr(x), _arr(y), symbol], {}))


def _error_item(item, calls):
    d = dict(getattr(item, "_linear", None) or item.opts)
    if d.get("x") is None or d.get("y") is None:
        return
    x, y = _arr(d["x"]), _arr(d["y"])

    def err(plus, minus, both):
        if d.get(plus) is None and d.get(minus) is None and d.get(both) is None:
            return None
        half = None if d.get(both) is None else _arr(np.broadcast_to(d[both], x.shape)) / 2
        lo = _arr(np.broadcast_to(d[minus], x.shape)) if d.get(minus) is not None else half
        hi = _arr(np.broadcast_to(d[plus], x.shape)) if d.get(plus) is not None else half
        lo = np.zeros_like(x) if lo is None else lo
        hi = np.zeros_like(x) if hi is None else hi
        return np.vstack([lo, hi])

    kwargs = {"fmt": "none"}
    yerr, xerr = err("top", "bottom", "height"), err("right", "left", "width")
    if yerr is not None:
        kwargs["yerr"] = yerr
    if xerr is not None:
        kwargs["xerr"] = xerr
    calls.append(("errorbar", [x, y], kwargs))


def _bar_item(item, calls):
    o = item.opts
    n = max(np.size(o.get(k)) for k in ("x", "x0", "x1", "y", "y0", "y1", "width", "height") if o.get(k) is not None)

    def edge(start, centre, end, size):
        size = None if o.get(size) is None else np.broadcast_to(np.asarray(o[size], float), (n,))
        if o.get(start) is not None:
            lo = np.broadcast_to(np.asarray(o[start], float), (n,))
            if size is None and o.get(end) is not None:
                size = np.broadcast_to(np.asarray(o[end], float), (n,)) - lo
            return _arr(lo), _arr(size)
        if o.get(centre) is not None and size is not None:
            return _arr(np.broadcast_to(np.asarray(o[centre], float), (n,)) - size / 2), _arr(size)
        return np.zeros(n), _arr(size if size is not None else np.zeros(n))

    left, width = edge("x0", "x", "x1", "width")
    bottom, height = edge("y0", "y", "y1", "height")
    kwargs = {"width": width, "bottom": bottom, "align": "edge"}
    if item.zValue() < 0:  # a background band (e.g. plateau shading): keep the data visible
        kwargs["alpha"] = 0.2
    calls.append(("bar", [left, height], kwargs))


def _fill_item(item, calls):
    c1, c2 = item.curves
    x1, y1 = c1.xData, c1.yData
    x2, y2 = c2.xData, c2.yData
    if x1 is None or x2 is None or not len(x1):
        return
    x1, y1, x2, y2 = _arr(x1), _arr(y1), _arr(x2), _arr(y2)
    if len(x2) != len(x1) or not np.allclose(x1, x2):
        order = np.argsort(x2)
        y2 = np.interp(x1, x2[order], y2[order])
    calls.append(("fill_between", [x1, y1, y2], {"alpha": 0.3}))


def _region_item(item, xlog, ylog, calls):
    lo, hi = item.getRegion()
    if item.orientation == "horizontal":
        if ylog:
            lo, hi = 10 ** lo, 10 ** hi
        calls.append(("axhspan", [float(lo), float(hi)], {"alpha": 0.2}))
    else:
        if xlog:
            lo, hi = 10 ** lo, 10 ** hi
        calls.append(("axvspan", [float(lo), float(hi)], {"alpha": 0.2}))


def _line_item(item, xlog, ylog, calls):
    value = float(item.value()) if np.isscalar(item.value()) else None
    if value is None:
        return
    if round(item.angle) % 180 == 0:
        calls.append(("axhline", [10 ** value if ylog else value], {}))
    elif round(item.angle) % 180 == 90:
        calls.append(("axvline", [10 ** value if xlog else value], {}))


def _items(plot, items, xlog, ylog):
    calls = []
    for item in items:
        if not item.isVisible():
            continue
        if isinstance(item, pg.PlotDataItem):
            _data_item(plot, item, calls)
        elif isinstance(item, pg.ScatterPlotItem):
            _scatter_item(item, calls)
        elif isinstance(item, pg.ErrorBarItem):
            _error_item(item, calls)
        elif isinstance(item, pg.BarGraphItem):
            _bar_item(item, calls)
        elif isinstance(item, pg.FillBetweenItem):
            _fill_item(item, calls)
        elif isinstance(item, pg.LinearRegionItem):
            _region_item(item, xlog, ylog, calls)
        elif isinstance(item, pg.InfiniteLine):
            _line_item(item, xlog, ylog, calls)
    return calls


def _view_items(vb):
    """Items in a ViewBox, back to front (addedItems leaves out those added with ignoreBounds)."""
    items = vb.childGroup.childItems()
    return sorted(items, key=lambda item: item.zValue())  # stable: equal z keep their order


def axes_spec(plot):
    """One pyqtgraph plot as {"calls", labels, title, log flags, limits, legend, twin}."""
    pi = plot.getPlotItem()
    vb = pi.getViewBox()
    xlog, ylog = bool(pi.getAxis("bottom").logMode), bool(pi.getAxis("left").logMode)
    (x0, x1), (y0, y1) = vb.viewRange()
    calls = _items(plot, _view_items(vb), xlog, ylog)
    spec = {"calls": calls, "xlabel": _label(pi.getAxis("bottom")), "ylabel": _label(pi.getAxis("left")),
            "title": _plain(pi.titleLabel.text) if pi.titleLabel.isVisible() else "",
            "xlog": xlog, "ylog": ylog,
            "xlim": (10 ** x0, 10 ** x1) if xlog else (x0, x1), "ylim": (10 ** y0, 10 ** y1) if ylog else (y0, y1),
            "legend": pi.legend is not None and any(kw.get("label") for _, _, kw in calls), "twin": None}
    right = pi.getAxis("right")
    other = right.linkedView() if right.isVisible() else None
    if other is not None and other is not vb:  # second y axis (e.g. magnet position beside the turns)
        (_, _), (t0, t1) = other.viewRange()
        spec["twin"] = {"calls": _items(plot, _view_items(other), xlog, False), "ylabel": _label(right),
                        "ylim": (t0, t1)}
    return spec


def figure_spec(panel):
    """The panel's plots as a grid of axes: panel.export_grid (rows of plots or None), else stacked."""
    grid = getattr(panel, "export_grid", None) or [[p] for p in panel.plots]
    heights = getattr(panel, "export_heights", None) or (panel.stretch if len(grid) == len(panel.plots) else None)
    widths = getattr(panel, "export_widths", None)
    axes = []
    for r, row in enumerate(grid):
        for c, plot in enumerate(row):
            if plot is not None:
                axes.append({"row": r, "col": c, **axes_spec(plot)})
    return {"rows": len(grid), "cols": max(len(row) for row in grid), "heights": heights, "widths": widths,
            "axes": axes}


def default_name(spec):
    first = next((a for a in spec["axes"] if a["ylabel"] or a["title"]), None)
    if first is None:
        return "figure"
    title = first["title"] if len(first["title"]) <= 40 else ""  # long titles are messages, not names
    name = title or (f"{first['ylabel']} vs {first['xlabel']}" if first["xlabel"] else first["ylabel"])
    name = re.sub(r"\s*\([^)]*\)", "", name)  # units out of the file name
    return re.sub(r"[^\w\- ]+", "", name.replace("−", "-").replace("/", "-")).strip() or "figure"


# PNG / SVG: the plots as they are drawn in CALISTO ------------------------------------------------------
def _plot_widgets(panel):
    grid = getattr(panel, "export_grid", None)
    return [p for row in grid for p in row if p is not None] if grid else list(panel.plots)


def paint(panel, device, scale=1):
    """Paint the panel's plots (not its tool bar) onto a QImage or QSvgGenerator, background included."""
    from PySide6.QtCore import QPoint, QRect, QRectF
    from PySide6.QtGui import QPainter, QPalette
    rect = _plot_rect(panel)
    painter = QPainter(device)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(scale, scale)
    painter.fillRect(QRect(QPoint(0, 0), rect.size()), QPalette().color(QPalette.ColorRole.Base))
    for plot in _plot_widgets(panel):
        at = plot.mapTo(panel, QPoint(0, 0)) - rect.topLeft()  # QGraphicsView.render: target, source rects
        plot.render(painter, QRectF(at.x(), at.y(), plot.width(), plot.height()), plot.viewport().rect())
    painter.end()


def _plot_rect(panel):
    from PySide6.QtCore import QPoint, QRect
    rect = QRect()
    for plot in _plot_widgets(panel):
        rect = rect.united(QRect(plot.mapTo(panel, QPoint(0, 0)), plot.size()))
    return rect


def image(panel, scale=3):
    from PySide6.QtGui import QImage
    size = _plot_rect(panel).size()
    img = QImage(size.width() * scale, size.height() * scale, QImage.Format.Format_ARGB32)
    paint(panel, img, scale)
    return img


def save_svg(panel, path):
    """pyqtgraph's SVG exporter per plot (it keeps each plot's clipping; Qt's QSvgGenerator drops it, so
    shading drawn beyond the view spilled over the axes), placed side by side in one SVG."""
    import re
    from pyqtgraph.exporters import SVGExporter
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QPalette
    rect = _plot_rect(panel)
    parts = []
    for plot in _plot_widgets(panel):
        exporter = SVGExporter(plot.scene())
        exporter.parameters()["background"] = QPalette().color(QPalette.ColorRole.Base)
        svg = exporter.export(toBytes=True).decode("utf-8")
        svg = svg[svg.index("<svg"):]  # nested <svg> placed at the plot's position
        at = plot.mapTo(panel, QPoint(0, 0)) - rect.topLeft()
        parts.append(re.sub(r"^<svg", f'<svg x="{at.x()}" y="{at.y()}" width="{plot.width()}" height="{plot.height()}"', svg, count=1))
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n'
                f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.2" '
                f'width="{rect.width()}" height="{rect.height()}" viewBox="0 0 {rect.width()} {rect.height()}">\n'
                + "\n".join(parts) + "\n</svg>\n")


# script ----------------------------------------------------------------------------------------------------
def _literal(values):
    text = ", ".join("nan" if np.isnan(v) else ("inf" if v > 0 else "-inf") if np.isinf(v) else f"{v:.9g}"
                     for v in values)
    lines, line = [], ""
    for part in text.split(", "):  # wrap at ~100 characters
        if len(line) + len(part) > 96:
            lines.append(line)
            line = ""
        line += part + ", "
    lines.append(line)
    return "np.array([\n    " + "\n    ".join(l.rstrip() for l in lines).rstrip(", ") + "\n])"


def _value(v, arrays):
    if isinstance(v, np.ndarray):
        if v.ndim == 2:
            return f"[{_value(v[0], arrays)}, {_value(v[1], arrays)}]"
        name = f"d{len(arrays)}"
        arrays.append((name, v))
        return name
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.9g}"
    return repr(v)


def _call(target, method, args, kwargs, arrays, fig_lines):
    kwargs = dict(kwargs)
    label = kwargs.pop("colorbar", None)
    text = ", ".join([_value(a, arrays) for a in args] + [f"{k}={_value(v, arrays)}" for k, v in kwargs.items()])
    if label is None:
        return [f"{target}.{method}({text})"]
    return [f"artist = {target}.{method}({text})", f"fig.colorbar(artist, ax={target}, label={label!r})"]


def script(spec):
    """Minimal matplotlib script that draws the figure; data embedded; matplotlib defaults."""
    arrays, body = [], []
    grid = f"fig.add_gridspec({spec['rows']}, {spec['cols']}"
    if spec["heights"]:
        grid += f", height_ratios={list(spec['heights'])}"
    if spec["widths"]:
        grid += f", width_ratios={list(spec['widths'])}"
    body += ["fig = plt.figure()", f"gs = {grid})", ""]
    for a in spec["axes"]:
        body.append(f"ax = fig.add_subplot(gs[{a['row']}, {a['col']}])")
        for method, args, kwargs in a["calls"]:
            body += _call("ax", method, args, kwargs, arrays, body)
        if a["xlog"]:
            body.append('ax.set_xscale("log")')
        if a["ylog"]:
            body.append('ax.set_yscale("log")')
        body.append(f"ax.set_xlim({a['xlim'][0]:.9g}, {a['xlim'][1]:.9g})")
        body.append(f"ax.set_ylim({a['ylim'][0]:.9g}, {a['ylim'][1]:.9g})")
        for key, setter in (("xlabel", "set_xlabel"), ("ylabel", "set_ylabel"), ("title", "set_title")):
            if a[key]:
                body.append(f"ax.{setter}({a[key]!r})")
        if a["legend"]:
            body.append("ax.legend()")
        if a["twin"]:
            body.append("twin = ax.twinx()")
            for method, args, kwargs in a["twin"]["calls"]:
                body += _call("twin", method, args, kwargs, arrays, body)
            body.append(f"twin.set_ylabel({a['twin']['ylabel']!r})")
            body.append(f"twin.set_ylim({a['twin']['ylim'][0]:.9g}, {a['twin']['ylim'][1]:.9g})")
        body.append("")
    body += ["fig.tight_layout()", "plt.show()"]
    data = [f"{name} = {_literal(values)}" for name, values in arrays]
    return "\n".join(["# Figure exported from CALISTO. Data embedded below; style it as you like.",
                      "import numpy as np", "import matplotlib.pyplot as plt", "",
                      "nan, inf = np.nan, np.inf", "", *data, "", *body, ""])


# GUI ------------------------------------------------------------------------------------------------------
FILTERS = {"png": "PNG Image (*.png)", "svg": "SVG Image (*.svg)", "py": "Python Script (*.py)"}


def _status(panel, text):
    window = panel.window()
    if callable(getattr(window, "statusBar", None)):
        window.statusBar().showMessage(text, 5000)


def write_script(spec, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(script(spec))
    return path


def export_figure(panel):
    """Save dialog (format from the file type), then draw and write in the background."""
    import os
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from .worker import run_in_thread
    spec = figure_spec(panel)  # read now: the plots may change while the dialog is open
    settings = QSettings("CALISTO", "CALISTO")
    fmt = settings.value("export/figure_format", "png")
    fmt = fmt if fmt in FILTERS else "png"
    folder = settings.value("export/figure_folder", os.path.expanduser("~"))
    path, chosen = QFileDialog.getSaveFileName(panel.window(), "Export Figure",
                                               os.path.join(folder, f"{default_name(spec)}.{fmt}"),
                                               ";;".join(FILTERS.values()), FILTERS[fmt])
    if not path:
        return
    fmt = next((k for k, v in FILTERS.items() if v == chosen), os.path.splitext(path)[1].lstrip(".").lower())
    fmt = fmt if fmt in FILTERS else "png"
    if not path.lower().endswith("." + fmt):
        path += "." + fmt
    settings.setValue("export/figure_format", fmt)
    settings.setValue("export/figure_folder", os.path.dirname(path))
    failed = lambda msg, _tb=None: QMessageBox.warning(panel.window(), "Export Figure",
                                                        f"Could not export the figure: {msg}")
    if fmt == "py":  # the data can be long: format and write it in the background
        _status(panel, f"Exporting {os.path.basename(path)}…")
        run_in_thread(panel, write_script, spec, path,
                      on_result=lambda p: _status(panel, f"Exported {os.path.basename(p)}"), on_error=failed)
        return
    try:  # PNG and SVG are the plots as drawn here: painted on the GUI thread (fast)
        if fmt == "svg":
            save_svg(panel, path)
        elif not image(panel).save(path, "PNG"):
            raise OSError("the file could not be written")
    except Exception as error:
        failed(error)
        return
    _status(panel, f"Exported {os.path.basename(path)}")


def copy_figure(panel):
    """The plots as drawn here, as an image on the clipboard."""
    from PySide6.QtGui import QGuiApplication
    QGuiApplication.clipboard().setImage(image(panel))
    _status(panel, "Figure copied")
