"""Qt panel: plan / elevation / end view of the Call replay."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QSizePolicy, QWidget

_BG = QColor("#0e0e12")
_LINE = QColor("#2a2c34")
_GROUND = QColor("#3f7a55")
_NET = QColor("#3a3e49")
_POST = QColor("#e8eaef")
_MUTED = QColor("#8a91a0")
_TEXT = QColor("#e8eaef")
_BALL = QColor("#f2c14e")
_CROSS = QColor("#5fd68a")
_CAM = QColor("#ff5a5f")

_PAD = 12.0      # sheet margin, px
_GAP = 22.0      # space between views, px (holds the view titles)


def _pen(color: QColor, width: float = 1.0, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


class OrthoView(QWidget):
    """
    Three views at one scale. Stacked (first-angle) or, on a wide panel, in a
    row — whichever draws larger:

        elevation | end view        elevation | end view | plan
        plan      | summary                              | summary

    Goal, net and labels are painted once into a pixmap; each replay frame only
    draws the trail and ball on top.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("orthoView")
        self.setMinimumSize(300, 280)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip("Plan, elevation and end view — ball and posts drawn to scale")
        self._scene: dict[str, Any] | None = None
        self._frame = 0
        self._base: QPixmap | None = None
        self._scale = 1.0
        self._views: dict[str, QRectF] = {}
        self._summary = QRectF()

    def set_scene(self, scene: dict[str, Any] | None) -> None:
        if scene is self._scene:
            return
        self._scene = scene
        self._frame = 0
        self._base = None
        self.update()

    def has_scene(self) -> bool:
        return self._scene is not None

    def set_frame(self, i: int) -> None:
        if int(i) != self._frame:
            self._frame = int(i)
            self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._base = None
        super().resizeEvent(event)

    # —— projection ——
    def _layout(self) -> None:
        b = self._scene["bounds"]
        w, h, d = b["x1"] - b["x0"], b["y1"] - b["y0"], b["z1"] - b["z0"]
        W, H = self.width() - 2 * _PAD, self.height() - 2 * _PAD
        stacked = min((W - _GAP) / (w + d), (H - 2 * _GAP) / (h + d))
        row = min((W - 2 * _GAP) / (2 * w + d), (H - _GAP) / h)
        s = max(1.0, stacked, row)
        if row > stacked:
            width, height = (2 * w + d) * s + 2 * _GAP, h * s
            plan_at = ((w + d) * s + 2 * _GAP, 0.0)
        else:
            width, height = (w + d) * s + _GAP, (h + d) * s + _GAP
            plan_at = (0.0, h * s + _GAP)
        left = (self.width() - width) / 2
        top = (self.height() - height + _GAP) / 2
        self._scale = s
        self._views = {
            "front": QRectF(left, top, w * s, h * s),
            "end": QRectF(left + w * s + _GAP, top, d * s, h * s),
            "plan": QRectF(left + plan_at[0], top + plan_at[1], w * s, d * s),
        }
        # Summary goes under the plan in a row, beside it when stacked
        plan = self._views["plan"]
        self._summary = (
            QRectF(plan.x(), plan.bottom() + 14, plan.width(), 200)
            if row > stacked
            else QRectF(
                self._views["end"].x(), plan.y(),
                self.width() - _PAD - self._views["end"].x(), plan.height(),
            )
        )

    def _pt(self, view: str, x: float, y: float, z: float) -> QPointF:
        b, r, s = self._scene["bounds"], self._views[view], self._scale
        if view == "front":
            return QPointF(r.x() + (x - b["x0"]) * s, r.y() + (b["y1"] - y) * s)
        if view == "end":
            return QPointF(r.x() + (z - b["z0"]) * s, r.y() + (b["y1"] - y) * s)
        # Seen from above with the right post on the right, the field is at the top
        return QPointF(r.x() + (x - b["x0"]) * s, r.y() + (b["z1"] - z) * s)

    # —— painting ——
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        if self._scene is None:
            p.fillRect(self.rect(), _BG)
            return
        if self._base is None:
            self._layout()
            self._base = self._paint_base()
        p.drawPixmap(0, 0, self._base)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        track = self._scene["ball"]
        i = min(self._frame, len(track) - 1)
        trail = [q[1:] for q in self._scene["trail"] if q[0] <= i]
        now = track[i] if i >= 0 else None
        r = self._scene["ball_r"] * self._scale
        for view, rect in self._views.items():
            p.setClipRect(rect)
            pts = [self._pt(view, *q) for q in trail]
            if len(pts) > 1:
                p.setPen(_pen(_BALL, 1.5))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF(pts))
            if now is not None:
                fill = QColor(_BALL)
                fill.setAlpha(215 if now[3] else 90)
                p.setPen(_pen(_BALL, 1.2))
                p.setBrush(fill)
                p.drawEllipse(self._pt(view, *now[:3]), r, r)

    def _paint_base(self) -> QPixmap:
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * dpr), int(self.height() * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(_BG)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        sc, b, s = self._scene, self._scene["bounds"], self._scale
        half, pr, net = sc["half"], sc["post_r"], sc["net"]
        ground, top = sc["ground_y"], sc["post_top"]
        post_x = half + pr  # posts' inner faces sit at ±half

        def box(view: str, a: tuple, c: tuple) -> QRectF:
            return QRectF(self._pt(view, *a), self._pt(view, *c)).normalized()

        small = QFont(self.font())
        small.setPixelSize(12)
        p.setFont(small)
        for view, title in (
            ("front", "ELEVATION"), ("end", "END VIEW"), ("plan", "PLAN"),
        ):
            rect = self._views[view]
            p.setPen(_MUTED)
            p.drawText(QPointF(rect.x(), rect.y() - 6), title)
            p.setPen(_pen(_LINE))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rect)

        # Goal plane / posts extended upward (calls ignore post height)
        p.setPen(_pen(_MUTED, 1, Qt.PenStyle.DashLine))
        for x in (-post_x, post_x):
            p.drawLine(self._pt("front", x, top, 0), self._pt("front", x, b["y1"], 0))
        p.drawLine(self._pt("end", 0, top, 0), self._pt("end", 0, b["y1"], 0))
        p.drawLine(self._pt("plan", b["x0"], 0, 0), self._pt("plan", b["x1"], 0, 0))

        # Net
        p.setPen(_pen(_NET))
        p.setBrush(Qt.BrushStyle.NoBrush)
        cells = 10
        for n in range(1, cells):
            x = -half + 2 * half * n / cells
            p.drawLine(self._pt("front", x, 0, 0), self._pt("front", x, ground, 0))
            p.drawLine(self._pt("plan", x, 0, 0), self._pt("plan", x, 0, -net))
        for n in range(1, 4):
            y = ground * n / 4
            p.drawLine(self._pt("front", -half, y, 0), self._pt("front", half, y, 0))
        p.drawRect(box("plan", (-post_x, 0, 0), (post_x, 0, -net)))
        p.drawPolyline(QPolygonF([
            self._pt("end", 0, 0, 0),
            self._pt("end", 0, 0, -0.4 * net),
            self._pt("end", 0, ground, -net),
        ]))

        # Ground
        p.setPen(_pen(_GROUND, 1.5))
        p.drawLine(self._pt("front", b["x0"], ground, 0), self._pt("front", b["x1"], ground, 0))
        p.drawLine(self._pt("end", 0, ground, b["z0"]), self._pt("end", 0, ground, b["z1"]))

        # Cameras: what each one sees (shaded), where it aims (dotted)
        # A soft wash that fades with distance: there if you look for it
        near, far, line = QColor(_CAM), QColor(_CAM), QColor(_CAM)
        near.setAlpha(18)
        far.setAlpha(0)
        line.setAlpha(56)
        for view, rect in self._views.items():
            p.setClipRect(rect)
            for cam in sc["cams"]:
                wash = QRadialGradient(
                    self._pt(view, *cam["pos"]), 0.75 * max(rect.width(), rect.height()),
                )
                wash.setColorAt(0.0, near)
                wash.setColorAt(1.0, far)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(wash)
                p.drawPolygon(QPolygonF([self._pt(view, *q) for q in cam["fov"][view]]))
                p.setPen(_pen(line, 1, Qt.PenStyle.DotLine))
                p.drawLine(self._pt(view, *cam["pos"]), self._pt(view, *cam["aim"]))
        p.setClipping(False)

        # Posts + crossbar, true thickness
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_POST)
        p.drawRect(box("front", (-post_x, pr, 0), (post_x, -pr, 0)))
        p.drawRect(box("plan", (-post_x, 0, -pr), (post_x, 0, pr)))
        p.drawRect(box("end", (0, top, -pr), (0, ground, pr)))
        for x in (-post_x, post_x):
            p.drawRect(box("front", (x - pr, top, 0), (x + pr, ground, 0)))
            p.drawEllipse(self._pt("plan", x, 0, 0), pr * s, pr * s)

        # Camera markers sit on top of the posts they are strapped to
        p.setBrush(_CAM)
        for view in self._views:
            for cam in sc["cams"]:
                at = self._pt(view, *cam["pos"])
                p.setPen(_pen(_BG, 1.5))
                p.drawEllipse(at, 3.5, 3.5)
                p.setPen(_CAM)
                p.drawText(at + QPointF(-17 if cam["side"] == "L" else 9, 14), cam["side"])

        # Ball where the call says it met the line
        cross = sc["cross"]
        if cross is not None:
            r = sc["ball_r"] * s
            style = Qt.PenStyle.DotLine if cross["from_image"] else Qt.PenStyle.SolidLine
            p.setPen(_pen(_CROSS, 2, style))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for view, rect in self._views.items():
                if cross["y"] is None and view != "plan":
                    continue
                p.setClipRect(rect)
                p.drawEllipse(self._pt(view, cross["x"], cross["y"] or 0.0, 0), r, r)
            p.setClipping(False)

        self._paint_summary(p, small)
        p.end()
        return pm

    def _paint_summary(self, p: QPainter, small: QFont) -> None:
        sc, cell = self._scene, self._summary
        big = QFont(self.font())
        big.setPixelSize(18)
        big.setWeight(QFont.Weight.DemiBold)
        flags = int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        cross = sc["cross"]
        y = cell.y()
        lines = [
            (sc["summary"], big, _CROSS if cross else _TEXT),
        ]
        if cross is not None:
            how = "Ring: crossing seen in video" if cross["from_image"] else "Ring: where it crossed"
            lines.append((how, small, _CROSS))
        lines.append((
            f"Ball r {sc['ball_r'] * 100:g} cm · Post r {sc['post_r'] * 100:g} cm",
            small, _MUTED,
        ))
        if sc["cams"]:
            lines.append(("\n".join([
                sc["cams_at"],
                *(f"{c['side']}  tilt {c['tilt']}° · roll {c['roll']}°" for c in sc["cams"]),
            ]), small, _MUTED))
        wide = QRectF(cell.x(), y, cell.width(), 2000)
        for shrink in range(5):  # smaller text rather than cut-off text
            big.setPixelSize(18 - 2 * shrink)
            small.setPixelSize(12 - shrink)
            need = 0.0
            for text, font, _color in lines:
                p.setFont(font)
                need += p.boundingRect(wide, flags, text).height() + 5
            if y + need <= self.height():
                break
        for text, font, color in lines:
            p.setFont(font)
            p.setPen(color)
            room = QRectF(cell.x(), y, cell.width(), max(0.0, self.height() - y))
            used = p.boundingRect(room, flags, text)
            p.drawText(room, flags, text)
            y = used.bottom() + 5
