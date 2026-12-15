# CALISTO — Copyright (C) 2026 Alptuğ Ulugöl and Stefanie Pritzl
# Licensed under the GNU General Public License v3.0 — see LICENSE
"""Table header that renders its labels as rich text (sub- and superscripts in units and symbols)."""
from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QAbstractTextDocumentLayout, QPalette, QTextDocument
from PySide6.QtWidgets import QHeaderView, QStyle, QStyleOptionHeader


class RichHeaderView(QHeaderView):
    """Horizontal header: the style draws the section, the label is drawn as HTML on top."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._docs = {}  # (html, font) -> laid-out document; resize-to-contents asks for sizes on every cell change

    def _document(self, index):
        html = str(self.model().headerData(index, self.orientation(), Qt.ItemDataRole.DisplayRole) or "")
        key = (html, self.font().key())
        doc = self._docs.get(key)
        if doc is None:
            doc = QTextDocument()
            doc.setDefaultFont(self.font())
            doc.setHtml(html)
            doc.setDocumentMargin(0)
            self._docs[key] = doc
        return doc

    def paintSection(self, painter, rect, index):
        opt = QStyleOptionHeader()
        self.initStyleOption(opt)
        opt.rect, opt.section, opt.text = rect, index, ""
        painter.save()  # the style leaves the painter in its own state
        self.style().drawControl(QStyle.ControlElement.CE_Header, opt, painter, self)
        painter.restore()
        doc = self._document(index)
        size = doc.size()
        align = self.model().headerData(index, self.orientation(), Qt.ItemDataRole.TextAlignmentRole)
        left = Qt.AlignmentFlag(int(align or 0)) & Qt.AlignmentFlag.AlignLeft if align is not None else False
        x = rect.left() + 6 if left else rect.right() - 6 - size.width()
        y = rect.top() + (rect.height() - size.height()) / 2
        painter.save()
        painter.translate(x, y)
        ctx = QAbstractTextDocumentLayout.PaintContext()
        ctx.palette.setColor(QPalette.ColorRole.Text, self.palette().color(QPalette.ColorRole.ButtonText))
        doc.documentLayout().draw(painter, ctx)
        painter.restore()

    def sectionSizeFromContents(self, index):
        base = super().sectionSizeFromContents(index)  # its width counts the HTML tags; keep only the height
        size = self._document(index).size()
        return QSize(int(size.width()) + 20, max(base.height(), int(size.height()) + 6))
