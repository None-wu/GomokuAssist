"""屏幕最上层落点提示：脉冲高亮浮窗 + 角落常驻 HUD。

设计约束（与识别链路的耦合点必须守住）：
* 完全点击穿透、永不抢焦点：Qt 侧 ``WindowTransparentForInput`` +
  ``WindowDoesNotAcceptFocus`` + ``WA_TransparentForMouseEvents``，
  Win32 侧再补 ``WS_EX_NOACTIVATE | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW``；
* 环形提示中心留空（内环半径 > 交点采样半径），且坐标标签刻意落在
  "相邻两行交点的空档"里，任何交点的采样像素都不会被覆盖，
  避免提示图形反过来污染识别结果；
* 每约 1 秒用 ``SetWindowPos(HWND_TOPMOST)`` 重申层级，兼容无边框全屏游戏
  时不时把浮窗压下去的情况；
* 物理像素（截图/识别坐标系）与 Qt 逻辑像素之间按"显示器物理宽度 /
  Qt 逻辑宽度"实时换算，多显示器 + 不同缩放比例都能对准。
"""

from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple

from PyQt5.QtCore import QObject, QPoint, QPointF, QRectF, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import (QColor, QFont, QFontMetricsF, QPainter, QPainterPath,
                         QPen, QPolygonF, QRegion)
from PyQt5.QtWidgets import QApplication, QPushButton, QWidget

from . import theme, verify, winlayer

# 与 board.screen_marker_geometry 的几何约定：外径 ≈ 格距 * 0.46
OUTER_RATIO = 0.46
INNER_RATIO = 0.34      # 内环半径 / 格距（须大于采样半径 0.19，中心留空）

def _a(name: str, alpha: float) -> QColor:
    """按令牌名取带透明度的颜色（alpha 0~255）。"""
    return theme.qcolor(name, int(round(max(0.0, min(255.0, float(alpha))))))


# 浮窗/叠加层配色全部取自 theme 令牌，与主界面黑白主题一致
ACCENT = theme.qcolor("ACCENT")          # 主建议落点：近白双环（深底对比最高）
ACCENT_WARM = theme.qcolor("CATCH")      # 抓禁/强调：低饱和琥珀
TEXT_COLOR = theme.qcolor("FG_PRIMARY")  # 主文字
TEXT_DIM = theme.qcolor("FG_MUTED")      # 次要文字

BLINK_CYCLES = 3        # 新建议出现时闪烁次数
BLINK_SECONDS = 1.05    # 闪烁总时长
BREATHE_PERIOD = 1.9    # 闪烁结束后的呼吸周期
ANIM_INTERVAL_MS = 40   # 25 fps（闪烁 / 呼吸阶段）
HOLD_INTERVAL_MS = 100  # 10 fps（常显阶段）

HUD_CORNERS = ("bottom-right", "top-right", "bottom-left", "top-left")
HUD_MARGIN = 22
HUD_PAD = 18


# --------------------------------------------------------------- 指标换算
def suggestion_metrics(info, verify_result=None) -> Tuple[str, str, str]:
    """把 SearchInfo 换算成 (胜率文本, 评分文本, 三档验证文案)。

    ``verify_result`` 来自 ``verify.verify_info``（缺失时按"未验证"处理）。
    胜率统一经 ``verify.engine_rate`` 换算并封顶 99%，不再出现 100% 那种绝对表述；
    三档文案：已确认胜势 / 引擎自评 +Mn（未验证）/ 引擎自评（本地验证否定）。
    """
    try:
        numeric = float(getattr(info, "numeric_eval", 0.0) or 0.0)
    except Exception:
        numeric = 0.0
    mate = getattr(info, "mate", None)
    depth = int(getattr(info, "depth", 0) or 0)
    if mate:
        score = f"杀棋 {int(mate):+d}"
    else:
        score = f"评分 {numeric:+.0f}"
    if depth:
        score = f"{score} · 深度 {depth}"
    rate = verify.engine_rate(numeric, mate)
    # 已确认胜势（本地整线校验通过 / 白方抓禁杀）：胜率封顶。抓禁杀的 info 没有
    # 引擎数值分（numeric_eval=None），不封顶会显示成 50%，与"已确认胜势"矛盾，
    # 也是禁手局白棋"胜率偏低"的主因之一。
    if str((verify_result or {}).get("status") or "") == verify.STATUS_CONFIRMED:
        rate = verify.RATE_CAP
    grade = verify.grade_label(info, verify_result)
    return f"胜率 {rate:.0f}%", score, grade


def wave_value(age: float, pulse_enabled: bool) -> float:
    """动画波形：新建议先闪 BLINK_CYCLES 次，之后转为持续呼吸（始终高亮）。"""
    if not pulse_enabled:
        return 1.0
    if age < BLINK_SECONDS:
        phase = (age / BLINK_SECONDS) * BLINK_CYCLES
        return abs(math.sin(math.pi * phase))
    t = ((age - BLINK_SECONDS) % BREATHE_PERIOD) / BREATHE_PERIOD
    return 0.55 + 0.45 * (0.5 + 0.5 * math.cos(2.0 * math.pi * t))


class _TranslucentWindow(QWidget):
    """点击穿透 / 置顶 / 不抢焦点的透明底窗口基类。"""

    def __init__(self, screen=None) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._screen = screen

    # --- 原生层 ---
    def hwnd(self) -> int:
        try:
            return int(self.winId())
        except Exception:
            return 0

    def prepare_native(self) -> None:
        """创建原生窗口后补强扩展样式并立刻置顶。"""
        hwnd = self.hwnd()
        if not hwnd:
            return
        winlayer.make_overlay_window(hwnd, click_through=True)
        winlayer.assert_topmost(hwnd)

    def reassert_topmost(self) -> bool:
        hwnd = self.hwnd()
        if not hwnd:
            return False
        if not (winlayer.ex_style(hwnd) & winlayer.WS_EX_NOACTIVATE):
            winlayer.make_overlay_window(hwnd, click_through=True)
        return winlayer.assert_topmost(hwnd)


class OverlayWindow(_TranslucentWindow):
    """铺满单个显示器的透明画布，只画一枚落点提示。"""

    def __init__(self, screen=None, pulse_enabled: bool = True) -> None:
        super().__init__(screen)
        self._marker: Optional[dict] = None      # 物理像素中心 + 半径 + 标签
        self._winline: Optional[dict] = None     # 终局获胜连线（局部坐标两端点）
        self._forbidden: list = []               # 禁手点（物理像素中心 + 半径）
        self._forbidden_opponent: bool = False   # 禁手点是否属于对手（我方执白时）
        self._foul: Optional[dict] = None        # 已判定的禁手落子点（物理像素中心+半径）
        self._region: Optional[dict] = None      # 三手交换开局区域（对角点，全局物理像素）
        self._t0 = 0.0
        self._label_visible = True
        self._pulse_enabled = bool(pulse_enabled)
        self._dpr = 1.0
        self._phys: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_anim)
        self.bind_screen(screen or QApplication.primaryScreen())

    # ------------------------------------------------------------ 几何绑定
    def screen(self):
        return self._screen

    def bind_screen(self, screen, phys_rect: Optional[Tuple[int, int, int, int]] = None) -> None:
        """绑定显示器：铺满其逻辑矩形，并记录对应的物理矩形与缩放换算系数。"""
        if screen is None:
            return
        self._screen = screen
        geo = screen.geometry()
        self.setGeometry(geo)
        phys = phys_rect or winlayer.monitor_phys_rect(screen.name() or "")
        if phys is None:
            dpr = float(screen.devicePixelRatio() or 1.0)
            phys = (int(geo.x() * dpr), int(geo.y() * dpr),
                    int((geo.x() + geo.width()) * dpr),
                    int((geo.y() + geo.height()) * dpr))
        self._phys = (int(phys[0]), int(phys[1]), int(phys[2]), int(phys[3]))
        dpr = float(screen.devicePixelRatio() or 1.0)
        # 以"物理宽度 / 逻辑宽度"为准，跨不同缩放比例的显示器也能精确对准；
        # 宽高比换算不一致（取整误差或 Qt 未上报真实 DPR）时退回 devicePixelRatio。
        w_ratio = (self._phys[2] - self._phys[0]) / float(geo.width() or 1)
        h_ratio = (self._phys[3] - self._phys[1]) / float(geo.height() or 1)
        if w_ratio > 0 and abs(w_ratio - h_ratio) <= max(0.02, w_ratio * 0.02):
            dpr = w_ratio
        self._dpr = dpr if dpr > 0 else 1.0
        self.update()

    def apply_geometry(self) -> None:
        """兼容旧接口：重新铺满当前显示器。"""
        self.bind_screen(self._screen or QApplication.primaryScreen())

    def physical_rect(self) -> Tuple[int, int, int, int]:
        return self._phys

    def dpr(self) -> float:
        return self._dpr

    def contains_physical(self, px: float, py: float) -> bool:
        l, t, r, b = self._phys
        return l <= px < r and t <= py < b

    def to_local(self, px: float, py: float) -> QPointF:
        """物理像素 -> 窗口内逻辑坐标。"""
        l, t, _r, _b = self._phys
        d = self._dpr or 1.0
        return QPointF((px - l) / d, (py - t) / d)

    # ---------------------------------------------------------------- 状态
    def set_marker(self, center: Tuple[float, float], outer: float, inner: float,
                   label: str = "", restart: bool = True) -> None:
        same = (
            self._marker is not None
            and int(self._marker["cx"]) == int(center[0])
            and int(self._marker["cy"]) == int(center[1])
            and self._marker["label"] == label
        )
        self._marker = {
            "cx": float(center[0]), "cy": float(center[1]),
            "outer": float(outer), "inner": float(inner), "label": label,
        }
        if restart or not same:
            self._t0 = time.monotonic()
        self._sync_timer()
        self.update()

    def clear(self) -> None:
        if (self._marker is None and not self._forbidden and self._region is None
                and self._foul is None):
            return
        self._marker = None
        self._forbidden = []
        self._foul = None
        self._region = None
        self._timer.stop()
        self.update()

    def set_region(self, p1, p2) -> None:
        """三手交换开局区域：p1/p2 为全局物理像素的对角点。"""
        self._region = {"p1": (float(p1[0]), float(p1[1])),
                        "p2": (float(p2[0]), float(p2[1]))}
        self.update()

    def clear_region(self) -> None:
        if self._region is None:
            return
        self._region = None
        self.update()

    def has_region(self) -> bool:
        return self._region is not None

    def has_marker(self) -> bool:
        return self._marker is not None

    def set_forbidden(self, points, radius: float = 0.0, opponent: bool = False) -> None:
        """标记禁手点：points 为物理像素中心 (x, y) 列表，radius 为物理像素半径。

        opponent=True 表示这些是"对手（黑方）禁手点"，改用琥珀色只作提示，
        不表示我方不能落子（我方执白时使用）。
        """
        marks = []
        for pt in points or ():
            try:
                cx, cy = float(pt[0]), float(pt[1])
            except (TypeError, IndexError, ValueError):
                continue
            marks.append({"cx": cx, "cy": cy, "r": max(2.0, float(radius))})
        self._forbidden = marks
        self._forbidden_opponent = bool(opponent) and bool(marks)
        self.update()

    def clear_forbidden(self) -> None:
        if not self._forbidden:
            return
        self._forbidden = []
        self._forbidden_opponent = False
        self.update()

    def has_forbidden(self) -> bool:
        return bool(self._forbidden)

    def set_foul(self, point=None, radius: float = 0.0) -> None:
        """标记"已判定的禁手落子点"：point 为物理像素中心 (x, y)，radius 为像素半径。

        与禁手点提示区分：禁手点用红圈斜杠表示"此处不可落"，禁手落子点用实心圈+
        粗叉表示"黑方已落此处构成禁手、判负"，两者可同时存在。
        """
        if not point:
            self.clear_foul()
            return
        try:
            cx, cy = float(point[0]), float(point[1])
        except (TypeError, IndexError, ValueError):
            self.clear_foul()
            return
        self._foul = {"cx": cx, "cy": cy, "r": max(2.0, float(radius))}
        self.update()

    def clear_foul(self) -> None:
        if self._foul is None:
            return
        self._foul = None
        self.update()

    def has_foul(self) -> bool:
        return self._foul is not None

    # ------------------------------------------------------------ 终局连线
    def set_win_line(self, p1: QPointF, p2: QPointF, width: float = 6.0) -> None:
        """高亮获胜连线：p1/p2 为本窗口局部坐标（逻辑像素）。"""
        self._winline = {"p1": (float(p1.x()), float(p1.y())),
                         "p2": (float(p2.x()), float(p2.y())),
                         "width": max(2.0, float(width))}
        self.update()

    def clear_win_line(self) -> None:
        if self._winline is None:
            return
        self._winline = None
        self.update()

    def has_win_line(self) -> bool:
        return self._winline is not None

    def set_label_visible(self, visible: bool) -> None:
        if self._label_visible == bool(visible):
            return
        self._label_visible = bool(visible)
        self.update()

    def set_pulse_enabled(self, enabled: bool) -> None:
        self._pulse_enabled = bool(enabled)
        self._sync_timer()
        self.update()

    # ------------------------------------------------------------ 动画驱动
    def _sync_timer(self) -> None:
        if self._marker is None or not self._pulse_enabled:
            self._timer.stop()
            return
        if not self._timer.isActive():
            self._timer.start(ANIM_INTERVAL_MS)

    def _on_anim(self) -> None:
        if self._marker is None:
            self._timer.stop()
            return
        age = time.monotonic() - self._t0
        interval = ANIM_INTERVAL_MS if age < BLINK_SECONDS else HOLD_INTERVAL_MS
        if interval != self._timer.interval():
            self._timer.setInterval(interval)
        rect = self._dirty_rect()
        if rect is not None:
            # QWidget.update 只认 QRect/QRegion/整数矩形，直接塞 QRectF 会抛 TypeError；
            # 而 PyQt5 会把定时器回调里的未捕获异常升级成 qFatal -> 0xc0000409 闪退。
            self.update(rect.toAlignedRect())

    def _current_wave(self) -> float:
        return wave_value(time.monotonic() - self._t0, self._pulse_enabled)

    # --------------------------------------------------------------- 绘制
    def _metrics(self) -> Optional[dict]:
        if self._marker is None:
            return None
        m = self._marker
        c = self.to_local(m["cx"], m["cy"])
        outer = m["outer"] / (self._dpr or 1.0)
        inner = m["inner"] / (self._dpr or 1.0)
        return {"cx": c.x(), "cy": c.y(), "outer": outer, "inner": inner,
                "label": m["label"]}

    def _label_layout(self, cx: float, cy: float, outer: float, text: str,
                      inner: Optional[float] = None):
        """标签落在两行交点的空档里：整块绝不进入任何交点的采样圆。

        约束来自识别链路：采样半径为 0.19 倍格距，相邻交点距本交点 1.0 倍格距，
        所以标签块"近端 + 高度"必须小于 0.81 倍格距，否则会盖住下方（或上方）
        那一行交点的采样像素，把提示图形本身喂进识别。
        """
        spacing = max(outer / OUTER_RATIO, outer * 2.0)
        inner = float(inner if inner else outer * INNER_RATIO)
        safe_reach = spacing * 0.80          # 相邻交点采样圆的近端距离（留 1% 余量）
        block_h = max(13.0, spacing * 0.42)
        # 与交点采样圆保持硬性间隙
        clearance = max(inner * 1.12, outer * 0.74)
        # 高度受"相邻行采样圆"倒推钳制，字号随之收缩
        room = safe_reach - clearance
        block_h = min(block_h, max(12.0, room))

        font = QFont("Microsoft YaHei")
        font.setBold(True)
        font.setPixelSize(max(11, int(round(block_h * 0.80))))
        fm = QFontMetricsF(font)
        try:
            text_w = float(fm.horizontalAdvance(text))
        except AttributeError:  # pragma: no cover - 老版本 Qt
            text_w = float(fm.width(text))
        pad = block_h * 0.22
        block_w = text_w + pad * 2
        block_h = min(max(block_h, float(fm.height())), max(12.0, room))
        y = cy + clearance
        if y + block_h > self.height() - 4:
            y = cy - clearance - block_h
        y = min(max(4.0, y), max(4.0, self.height() - block_h - 4.0))
        x = min(max(4.0, cx - block_w / 2.0), max(4.0, self.width() - block_w - 4.0))
        return QRectF(x, y, block_w, block_h), font, fm, pad

    def _dirty_rect(self) -> Optional[QRectF]:
        met = self._metrics()
        if met is None:
            return None
        reach = met["outer"] * 2.1
        rect = QRectF(met["cx"] - reach, met["cy"] - reach, reach * 2, reach * 2)
        if self._label_visible and met["label"]:
            block, _font, _fm, _pad = self._label_layout(
                met["cx"], met["cy"], met["outer"], met["label"], met["inner"])
            rect = rect.united(block)
        return rect.adjusted(-6, -6, 6, 6)

    def paintEvent(self, event) -> None:  # noqa: N802
        met = self._metrics()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        # 开局区域边界独立于落点提示绘制（前三手内即使无建议点也要显示）
        self._paint_region(painter)
        # 禁手落子点同样独立于建议点：无建议（已判负停解）时仍需标出
        self._paint_foul(painter)
        # 获胜连线与禁手点也独立于建议点：终局清掉落点后仍要高亮获胜连线，
        # 轮对手落子（无我方建议）时仍要标出黑方禁手点。
        self._paint_win_line(painter)
        self._paint_forbidden(painter)
        if met is None:
            painter.end()
            return
        wave = self._current_wave()
        self._paint_marker(painter, met, wave)
        painter.end()

    def _paint_region(self, painter: QPainter) -> None:
        """开局区域用青色虚线矩形框出边界。"""
        reg = self._region
        if not reg:
            return
        a = self.to_local(*reg["p1"])
        b = self.to_local(*reg["p2"])
        rect = QRectF(a, b).normalized()
        pen = QPen(_a("SWAP_MARK", 210))
        pen.setWidthF(2.0)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(_a("SWAP_MARK", 22))
        painter.drawRect(rect)
        painter.setBrush(Qt.NoBrush)

    def _paint_win_line(self, painter: QPainter) -> None:
        wl = self._winline
        if not wl:
            return
        x1, y1 = wl["p1"]
        x2, y2 = wl["p2"]
        width = wl["width"]
        halo = QPen(_a("CATCH_MARK", 90))
        halo.setWidthF(max(2.0, width * 2.0))
        halo.setCapStyle(Qt.RoundCap)
        painter.setPen(halo)
        painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        core = QPen(_a("FG_PRIMARY", 235))
        core.setWidthF(max(1.5, width * 0.75))
        core.setCapStyle(Qt.RoundCap)
        painter.setPen(core)
        painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def _paint_forbidden(self, painter: QPainter) -> None:
        """禁手点用红色斜杠圈标出（静态，不参与脉冲动画）。

        我方执白时这些点属于对手（黑方），改用琥珀色：仅提示"逼对手走这里会禁手"，
        不表示我方不能落子。
        """
        if not self._forbidden:
            return
        d = self._dpr or 1.0
        if self._forbidden_opponent:
            line_color = _a("CATCH_MARK", 235)
            fill_color = _a("CATCH_MARK", 40)
        else:
            line_color = _a("WARN_MARK", 235)
            fill_color = _a("WARN_MARK", 46)
        pen = QPen(line_color)
        pen.setWidthF(1.8)
        halo = QPen(_a("FG_PRIMARY", 110))      # 描边：浅色棋盘上也读得清
        halo.setWidthF(3.4)
        for m in self._forbidden:
            p = self.to_local(m["cx"], m["cy"])
            rr = max(3.0, float(m["r"]) / d)
            rect = QRectF(p.x() - rr, p.y() - rr, rr * 2.0, rr * 2.0)
            painter.setPen(halo)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(rect)
            painter.setPen(pen)
            painter.setBrush(fill_color)
            painter.drawEllipse(rect)
            painter.drawLine(QPointF(rect.left(), rect.top()),
                             QPointF(rect.right(), rect.bottom()))
        painter.setBrush(Qt.NoBrush)

    def _paint_foul(self, painter: QPainter) -> None:
        """已判定的禁手落子点：深红实心圈 + 粗白边叉，与"禁手点提示"明显区分。"""
        f = self._foul
        if not f:
            return
        d = self._dpr or 1.0
        p = self.to_local(f["cx"], f["cy"])
        rr = max(4.0, float(f["r"]) / d)
        rect = QRectF(p.x() - rr, p.y() - rr, rr * 2.0, rr * 2.0)
        ring = QPen(_a("WARN_MARK", 245))
        ring.setWidthF(max(2.4, rr * 0.28))
        halo = QPen(_a("FG_PRIMARY", 120))
        halo.setWidthF(max(2.4, rr * 0.28) + 2.0)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(halo)
        painter.drawEllipse(rect)
        painter.setBrush(_a("WARN_MARK", 60))
        painter.setPen(ring)
        painter.drawEllipse(rect)
        painter.setBrush(Qt.NoBrush)
        off = rr * 0.62
        cross = QPen(_a("FG_PRIMARY", 240))
        cross.setWidthF(max(2.0, rr * 0.26))
        cross.setCapStyle(Qt.RoundCap)
        painter.setPen(cross)
        painter.drawLine(QPointF(p.x() - off, p.y() - off),
                         QPointF(p.x() + off, p.y() + off))
        painter.drawLine(QPointF(p.x() + off, p.y() - off),
                         QPointF(p.x() - off, p.y() + off))

    def _paint_marker(self, painter: QPainter, met: dict, wave: float) -> None:
        cx, cy = met["cx"], met["cy"]
        outer, inner = met["outer"], met["inner"]
        if outer <= 1.0 or inner <= 0.5:
            return
        alpha = 0.45 + 0.55 * wave
        r_out = outer * (0.94 + 0.08 * wave)
        r_in = max(inner * 0.98, 2.0)
        w_out = max(2.0, inner * 0.24)
        w_in = max(1.1, inner * 0.11)

        # 深色描边打底：近白环落在浅色棋盘格上也读得清
        halo_pen = QPen(_a("HUD_BG", 160 * alpha))
        halo_pen.setWidthF(w_out + 2.8)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(halo_pen)
        painter.drawEllipse(QRectF(cx - r_out, cy - r_out, r_out * 2, r_out * 2))

        # 双环（外粗内细），中心保持空白
        pen_outer = QPen(_a("ACCENT", 255 * alpha))
        pen_outer.setWidthF(w_out)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(pen_outer)
        painter.drawEllipse(QRectF(cx - r_out, cy - r_out, r_out * 2, r_out * 2))

        pen_inner = QPen(_a("ACCENT", 170 * alpha))
        pen_inner.setWidthF(w_in)
        painter.setPen(pen_inner)
        painter.drawEllipse(QRectF(cx - r_in, cy - r_in, r_in * 2, r_in * 2))

        # 四向向心箭头
        tip_r = r_out + inner * 0.16
        spacing = outer / OUTER_RATIO
        base_r = min(r_out + inner * 0.86, spacing * 0.62)
        base_r = max(base_r, tip_r + inner * 0.30)
        half = inner * 0.40
        painter.setPen(Qt.NoPen)
        painter.setBrush(_a("ACCENT", 240 * alpha))
        for deg in (0, 90, 180, 270):
            ang = math.radians(deg)
            dx, dy = math.cos(ang), math.sin(ang)
            px, py = -dy, dx
            tri = QPolygonF([
                QPointF(cx + dx * tip_r, cy + dy * tip_r),
                QPointF(cx + dx * base_r + px * half, cy + dy * base_r + py * half),
                QPointF(cx + dx * base_r - px * half, cy + dy * base_r - py * half),
            ])
            painter.drawPolygon(tri)

        # 四角指示线（对角短线，指向交点）
        corner_pen = QPen(_a("ACCENT", 150 * alpha))
        corner_pen.setWidthF(max(1.0, w_in * 1.4))
        corner_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(corner_pen)
        for deg in (45, 135, 225, 315):
            ang = math.radians(deg)
            dx, dy = math.cos(ang), math.sin(ang)
            painter.drawLine(QPointF(cx + dx * r_out * 1.30, cy + dy * r_out * 1.30),
                             QPointF(cx + dx * r_out * 1.58, cy + dy * r_out * 1.58))

        # 坐标标签：大号加粗描边文字
        if self._label_visible and met["label"]:
            block, font, fm, pad = self._label_layout(cx, cy, outer, met["label"], inner)
            baseline = block.top() + (block.height() - fm.height()) / 2.0 + fm.ascent()
            path = QPainterPath()
            path.addText(QPointF(block.left() + pad, baseline), font, met["label"])
            stroke = QPen(_a("HUD_BG", 215 * max(0.6, alpha)),
                          max(2.0, block.height() * 0.13),
                          Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(stroke)
            painter.setBrush(_a("ACCENT", 255 * max(0.75, alpha)))
            painter.drawPath(path)


class HudWindow(_TranslucentWindow):
    """屏幕角落常驻小组件：即使棋盘区被遮挡也能看到答案。

    底部带可点击的「执黑/执白」与「开始/停止」快捷按钮：直接在游戏画面上
    切换我方颜色、启停，无需切回主面板。HUD 这一小块接收鼠标点击（但不抢
    键盘焦点，WS_EX_NOACTIVATE），其余浮窗区域仍完全点击穿透。
    """

    color_chosen = pyqtSignal(int)   # 1=执黑 2=执白
    run_clicked = pyqtSignal()

    def __init__(self, corner: str = "bottom-right", opacity: float = 0.94) -> None:
        super().__init__(None)
        self._corner = corner if corner in HUD_CORNERS else "bottom-right"
        self._title = ""
        self._lines: List[str] = []
        self._accent = ACCENT
        self._title_px = 34
        self._line_px = 15
        self._ctrl_color = 1      # 1=黑 2=白（按钮显示用）
        self._ctrl_running = False
        self._dragging = False
        self._drag_off = QPoint(0, 0)
        self._user_moved = False   # 用户拖动后不再自动吸回角落
        # 修改反馈：换色/启停后在 HUD 顶部闪现一行确认（全屏游戏内看不到面板日志）
        self._flash = ""
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._clear_flash)
        # 可点击 HUD：用「不透明 + 统一窗口透明度(LWA_ALPHA)」而非逐像素透明。
        # 逐像素透明(WA_TranslucentBackground)的分层窗口在 Windows 上会按 alpha
        # 做命中测试，导致按钮"看得见点不动"；不透明窗口是标准矩形命中，可靠可点。
        # 圆角用窗口掩码实现；不抢键盘焦点交给原生 WS_EX_NOACTIVATE（不用 Qt 的
        # WindowDoesNotAcceptFocus，后者在部分环境会连鼠标事件一起挡掉）。
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), theme.qcolor("HUD_BG"))
        self.setPalette(pal)
        self.setCursor(Qt.SizeAllCursor)   # 背景可拖动移动的提示
        btn_qss = (
            "QPushButton{background:%s;color:%s;border:1px solid %s;"
            "border-radius:6px;padding:2px 6px;font-family:'Microsoft YaHei';"
            "font-size:13px;}"
            "QPushButton:hover{background:%s;border-color:%s;}"
            "QPushButton:checked{background:%s;border-color:%s;font-weight:700;}"
            % (theme.BG_BUTTON, theme.FG_PRIMARY, theme.BORDER,
               theme.BG_BUTTON_HOVER, theme.BORDER_STRONG,
               theme.BG_BUTTON_CHECKED, theme.BORDER_STRONG)
        )
        # 执黑 / 执白 两项：选中项打勾✓、另一项打叉✗，点击即切换我方颜色
        self._btn_black = QPushButton("✓ 执黑", self)
        self._btn_white = QPushButton("✗ 执白", self)
        for b in (self._btn_black, self._btn_white):
            b.setStyleSheet(btn_qss)
            b.setCursor(Qt.PointingHandCursor)
            b.setCheckable(True)
        self._btn_black.setToolTip("设为我方执黑")
        self._btn_white.setToolTip("设为我方执白")
        self._btn_black.clicked.connect(lambda: self.color_chosen.emit(1))
        self._btn_white.clicked.connect(lambda: self.color_chosen.emit(2))
        self._btn_run = QPushButton("开始", self)
        self._btn_run.setStyleSheet(btn_qss)
        self._btn_run.setCursor(Qt.PointingHandCursor)
        self._btn_run.setToolTip("点击开始/停止（采集+引擎+识别求解）")
        self._btn_run.clicked.connect(self.run_clicked)
        try:
            self.setWindowOpacity(max(0.35, min(1.0, float(opacity))))
        except Exception:
            pass
        self._relayout()

    def prepare_native(self) -> None:
        """HUD 可点击：补强扩展样式时不加鼠标穿透（click_through=False）。"""
        hwnd = self.hwnd()
        if not hwnd:
            return
        winlayer.make_overlay_window(hwnd, click_through=False)
        winlayer.assert_topmost(hwnd)

    def reassert_topmost(self) -> bool:
        """保活时始终确保 HUD 可点击（清除任何残留的鼠标穿透位）再置顶。"""
        hwnd = self.hwnd()
        if not hwnd:
            return False
        winlayer.make_overlay_window(hwnd, click_through=False)
        return winlayer.assert_topmost(hwnd)

    def set_controls(self, color: int, running: bool) -> None:
        """刷新快捷项：选中我方颜色打勾✓、另一项打叉✗，更新运行状态文案。"""
        self._ctrl_color = 2 if int(color) == 2 else 1
        self._ctrl_running = bool(running)
        black_sel = self._ctrl_color == 1
        self._btn_black.setChecked(black_sel)
        self._btn_white.setChecked(not black_sel)
        self._btn_black.setText(("✓ " if black_sel else "✗ ") + "执黑")
        self._btn_white.setText(("✗ " if black_sel else "✓ ") + "执白")
        self._btn_run.setText("停止" if self._ctrl_running else "开始")

    # ---------------------------------------------------------------- 修改反馈
    def _flash_font(self) -> QFont:
        f = QFont("Microsoft YaHei")
        f.setBold(True)
        f.setPixelSize(self._line_px + 2)
        return f

    def flash(self, text: str, ms: int = 1600) -> None:
        """在 HUD 顶部闪现一行确认（如「已切换：我执白」），ms 后自动消失。

        独立于 set_data：即便每帧刷新建议也不会被冲掉，到点由定时器清除。
        """
        self._flash = str(text or "")
        self._relayout()
        self.update()
        if self._flash:
            self._flash_timer.start(max(300, int(ms)))

    def _clear_flash(self) -> None:
        if not self._flash:
            return
        self._flash = ""
        self._relayout()
        self.update()

    def flash_text(self) -> str:
        return self._flash

    # ---------------------------------------------------------------- 拖动
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_off = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging and (event.buttons() & Qt.LeftButton):
            self.move(event.globalPos() - self._drag_off)
            self._user_moved = True
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False
        event.accept()

    # ---------------------------------------------------------------- 数据
    def set_data(self, title: str, lines: Sequence[str], accent: Optional[QColor] = None) -> None:
        title = title or ""
        lines = [str(x) for x in (lines or [])]
        accent = accent or ACCENT
        if (title, lines, accent.rgb()) == (self._title, self._lines, self._accent.rgb()):
            return
        self._title, self._lines, self._accent = title, lines, accent
        self._relayout()
        self.update()

    def data(self) -> Tuple[str, List[str]]:
        return self._title, list(self._lines)

    def set_corner(self, corner: str) -> None:
        corner = corner if corner in HUD_CORNERS else "bottom-right"
        if corner == self._corner:
            return
        self._corner = corner
        self._user_moved = False   # 显式改角落：重新吸附（覆盖用户拖动位置）
        self._move_to_corner()

    def corner(self) -> str:
        return self._corner

    def set_opacity(self, opacity: float) -> None:
        try:
            self.setWindowOpacity(max(0.35, min(1.0, float(opacity))))
        except Exception:
            pass

    def set_screen(self, screen) -> None:
        if screen is None or screen is self._screen:
            return
        self._screen = screen
        self._move_to_corner()

    def screen(self):
        return self._screen

    # ---------------------------------------------------------------- 布局
    def _fonts(self):
        title_font = QFont("Microsoft YaHei")
        title_font.setBold(True)
        title_font.setPixelSize(self._title_px)
        line_font = QFont("Microsoft YaHei")
        line_font.setPixelSize(self._line_px)
        return title_font, line_font

    def _relayout(self) -> None:
        title_font, line_font = self._fonts()
        fm_t = QFontMetricsF(title_font)
        fm_l = QFontMetricsF(line_font)
        fm_f = QFontMetricsF(self._flash_font())
        widths = [fm_t.horizontalAdvance(self._title)] if self._title else []
        widths += [fm_l.horizontalAdvance(text) for text in self._lines]
        if self._flash:
            widths.append(fm_f.horizontalAdvance(self._flash))
        text_w = max(widths) if widths else 60.0
        title_h = fm_t.height() if self._title else 0.0
        gap = 6.0 if (self._title and self._lines) else 0.0
        lines_h = fm_l.height() * len(self._lines) + 3.0 * max(0, len(self._lines) - 1)
        flash_h = fm_f.height() if self._flash else 0.0
        flash_gap = 6.0 if self._flash else 0.0
        # 底部快捷按钮行：执黑 + 执白 + 开始/停止
        btn_h = 28
        btn_gap = 6
        ctrl_top = 10.0          # 文本与按钮行之间的间距
        ctrl_w = 56 * 3 + btn_gap * 2
        text_block_h = flash_h + flash_gap + title_h + gap + lines_h
        width = int(max(text_w, ctrl_w) + HUD_PAD * 2)
        height = int(text_block_h + ctrl_top + btn_h + HUD_PAD * 2)
        self.setFixedSize(max(180, width), max(48, height))
        # 圆角窗口掩码：不透明窗口裁成圆角，掩码内可点击、掩码外点击穿透
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.width(), self.height()), 12.0, 12.0)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))
        inner_w = self.width() - HUD_PAD * 2
        bw = (inner_w - btn_gap * 2) // 3
        by = self.height() - HUD_PAD - btn_h
        self._btn_black.setGeometry(int(HUD_PAD), int(by), int(bw), btn_h)
        self._btn_white.setGeometry(int(HUD_PAD + bw + btn_gap), int(by), int(bw), btn_h)
        self._btn_run.setGeometry(int(HUD_PAD + 2 * (bw + btn_gap)), int(by), int(bw), btn_h)
        self._move_to_corner()

    def _move_to_corner(self) -> None:
        if self._user_moved:
            return   # 用户已拖动到自定义位置，不再自动吸回角落
        screen = self._screen or QApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        if geo.width() < 200 or geo.height() < 120:  # 全屏独占时可用区可能异常
            geo = screen.geometry()
        w, h = self.width(), self.height()
        if self._corner.endswith("right"):
            x = geo.right() - w - HUD_MARGIN
        else:
            x = geo.left() + HUD_MARGIN
        if self._corner.startswith("bottom"):
            y = geo.bottom() - h - HUD_MARGIN
        else:
            y = geo.top() + HUD_MARGIN
        self.move(int(x), int(y))

    # ---------------------------------------------------------------- 绘制
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)

        painter.setPen(Qt.NoPen)
        painter.setBrush(theme.qcolor("HUD_BG"))   # 不透明底（圆角由窗口掩码裁出）
        painter.drawRect(self.rect())

        border = QPen(QColor(self._accent.red(), self._accent.green(),
                             self._accent.blue(), 150))
        border.setWidthF(1.6)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(border)
        painter.drawRoundedRect(rect, 12.0, 12.0)

        title_font, line_font = self._fonts()
        fm_t = QFontMetricsF(title_font)
        fm_l = QFontMetricsF(line_font)
        y = float(HUD_PAD)
        if self._flash:
            flash_font = self._flash_font()
            fm_f = QFontMetricsF(flash_font)
            painter.setFont(flash_font)
            painter.setPen(ACCENT_WARM)   # 琥珀强调色，区别于常规白色标题
            painter.drawText(QRectF(HUD_PAD, y, self.width() - HUD_PAD * 2, fm_f.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, self._flash)
            y += fm_f.height() + 6.0
        if self._title:
            painter.setFont(title_font)
            painter.setPen(QColor(self._accent.red(), self._accent.green(),
                                  self._accent.blue(), 255))
            painter.drawText(QRectF(HUD_PAD, y, self.width() - HUD_PAD * 2, fm_t.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, self._title)
            y += fm_t.height() + 6.0
        painter.setFont(line_font)
        for text in self._lines:
            painter.setPen(TEXT_DIM)
            painter.drawText(QRectF(HUD_PAD, y, self.width() - HUD_PAD * 2, fm_l.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, text)
            y += fm_l.height() + 3.0
        painter.end()


PREVIEW_PAD = 14          # 迷你棋盘内边距
PREVIEW_CELL = 21         # 每格像素
PREVIEW_LABEL_H = 22      # 顶部状态行高


class BoardPreviewWindow(_TranslucentWindow):
    """识别预览悬浮窗：实时画出程序"眼中"的棋盘，识别错误一眼可见。

    用户需求：下棋时能看到程序识别出的局面是否与真实棋盘一致（幻影子、
    漏子、改色）。画 15×15 迷你棋盘 + 顶部黑白子计数；黑白比例非法
    （白>黑 或 黑>白+1）时红字提醒——正常对局黑先白后，只允许黑=白 或
    黑=白+1。可拖动、置顶、不抢键盘焦点，随落点浮窗所在屏幕摆放。
    """

    def __init__(self) -> None:
        super().__init__(None)
        self._grid = None                      # 最近绘制的棋盘（np.ndarray）
        self._grid_sig = None                  # 去重签名（tobytes+shape）
        self._screen = None
        self._dragging = False
        self._drag_off = QPoint(0, 0)
        self._user_moved = False               # 用户手动拖动后不再自动跟随 HUD
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        # 基类为点击穿透浮窗设了鼠标穿透，预览窗要可拖动，必须显式关闭
        self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(self.backgroundRole(), theme.qcolor("HUD_BG"))
        self.setPalette(pal)
        self.setCursor(Qt.SizeAllCursor)
        self._relayout()

    # ------------------------------------------------------------ 数据
    def set_grid(self, grid) -> None:
        """更新识别局面；内容无变化时不重绘（1Hz 求解节奏下省 CPU）。"""
        if grid is None:
            return
        try:
            sig = (int(grid.shape[0]), int(grid.shape[1]), grid.tobytes())
        except Exception:
            return
        if sig == self._grid_sig:
            return
        self._grid_sig = sig
        self._grid = grid.copy()
        self._relayout()
        self.update()

    def clear_grid(self) -> None:
        self._grid = None
        self._grid_sig = None
        self._relayout()
        self.update()

    def counts(self) -> Tuple[int, int, bool]:
        """返回 (黑子数, 白子数, 局面是否可疑)。无盘面返回 (0,0,False)。"""
        if self._grid is None:
            return (0, 0, False)
        black = int((self._grid == 1).sum())
        white = int((self._grid == 2).sum())
        # 黑先白后：合法增量序列只允许 黑=白 或 黑=白+1；其余必是识别错误
        # （幻影子/漏子/改色都会破坏该比例）。空盘合法。
        suspicious = (black, white) != (0, 0) and not (
            black == white or black == white + 1)
        return (black, white, suspicious)

    def set_screen(self, screen) -> None:
        if screen is None or screen is self._screen:
            return
        self._screen = screen

    def screen(self):
        return self._screen

    # ------------------------------------------------------------ 布局
    def _relayout(self) -> None:
        if self._grid is not None:
            rows, cols = int(self._grid.shape[0]), int(self._grid.shape[1])
        else:
            rows = cols = 15
        w = PREVIEW_PAD * 2 + PREVIEW_CELL * max(1, cols)
        h = (PREVIEW_PAD * 2 + PREVIEW_LABEL_H
             + PREVIEW_CELL * max(1, rows))
        self.setFixedSize(int(w), int(h))
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.width(), self.height()), 10.0, 10.0)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(theme.qcolor("HUD_BG"))
        painter.drawRect(self.rect())
        border = QPen(TEXT_DIM)
        border.setWidthF(1.4)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(border)
        painter.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0,
                                       self.height() - 1.0), 10.0, 10.0)
        # 顶部状态行：黑白计数 + 可疑红字提醒
        black, white, suspicious = self.counts()
        label_font = QFont("Microsoft YaHei")
        label_font.setPixelSize(14)
        painter.setFont(label_font)
        fm = QFontMetricsF(label_font)
        if self._grid is None:
            painter.setPen(TEXT_DIM)
            painter.drawText(QRectF(PREVIEW_PAD, 6, self.width() - PREVIEW_PAD * 2,
                                    PREVIEW_LABEL_H),
                             Qt.AlignLeft | Qt.AlignVCenter, "识别预览（等待局面）")
        else:
            warn = "  ⚠ 比例异常，疑似识别错误" if suspicious else ""
            color = theme.qcolor("WARN") if suspicious else TEXT_DIM
            painter.setPen(color)
            painter.drawText(QRectF(PREVIEW_PAD, 6, self.width() - PREVIEW_PAD * 2,
                                    PREVIEW_LABEL_H),
                             Qt.AlignLeft | Qt.AlignVCenter,
                             f"识别预览  黑{black} · 白{white}{warn}")
        # 迷你棋盘网格
        if self._grid is not None:
            rows, cols = int(self._grid.shape[0]), int(self._grid.shape[1])
        else:
            rows, cols = 15, 15
        ox = float(PREVIEW_PAD)
        oy = float(PREVIEW_PAD + PREVIEW_LABEL_H)
        grid_pen = QPen(theme.qcolor("GRID_LINE"))
        grid_pen.setWidthF(1.0)
        painter.setPen(grid_pen)
        painter.setBrush(Qt.NoBrush)
        for r in range(rows + 1):
            y = oy + r * PREVIEW_CELL
            painter.drawLine(QPointF(ox, y), QPointF(ox + cols * PREVIEW_CELL, y))
        for c in range(cols + 1):
            x = ox + c * PREVIEW_CELL
            painter.drawLine(QPointF(x, oy), QPointF(x, oy + rows * PREVIEW_CELL))
        # 天元与小星位（15 路：四个星位）
        if (rows, cols) == (15, 15):
            painter.setPen(Qt.NoPen)
            painter.setBrush(theme.qcolor("GRID_LINE"))
            for (r, c) in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
                painter.drawEllipse(QPointF(ox + (c + 0.5) * PREVIEW_CELL,
                                            oy + (r + 0.5) * PREVIEW_CELL), 2.6, 2.6)
        # 棋子
        if self._grid is not None:
            painter.setPen(Qt.NoPen)
            for r in range(rows):
                for c in range(cols):
                    v = int(self._grid[r, c])
                    if v == 0:
                        continue
                    cx = ox + (c + 0.5) * PREVIEW_CELL
                    cy = oy + (r + 0.5) * PREVIEW_CELL
                    rad = PREVIEW_CELL * 0.38
                    if v == 1:   # 黑子：深灰圆 + 浅描边（暗背景上可见）
                        painter.setBrush(theme.qcolor("STONE_BLACK"))
                        painter.drawEllipse(QPointF(cx, cy), rad, rad)
                        painter.setBrush(Qt.NoBrush)
                        painter.setPen(QPen(theme.qcolor("STONE_BLACK_EDGE"), 1.2))
                        painter.drawEllipse(QPointF(cx, cy), rad, rad)
                        painter.setPen(Qt.NoPen)
                    else:        # 白子
                        painter.setBrush(theme.qcolor("STONE_WHITE"))
                        painter.drawEllipse(QPointF(cx, cy), rad, rad)
        painter.end()

    # ------------------------------------------------------------ 拖动
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_off = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging and (event.buttons() & Qt.LeftButton):
            self.move(event.globalPos() - self._drag_off)
            self._user_moved = True
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False
        event.accept()


class OverlayManager(QObject):
    """统一管理多显示器提示窗、角落 HUD 与置顶保活。"""

    hud_color_chosen = pyqtSignal(int)
    hud_run_clicked = pyqtSignal()

    def __init__(self, pulse_enabled: bool = True, keepalive_ms: int = 1000,
                 hud_corner: str = "bottom-right", hud_opacity: float = 0.94) -> None:
        super().__init__(None)
        self._windows: List[OverlayWindow] = []
        self._hud = HudWindow(hud_corner, hud_opacity)
        self._hud.color_chosen.connect(self.hud_color_chosen)
        self._hud.run_clicked.connect(self.hud_run_clicked)
        self._preview = BoardPreviewWindow()
        self._preview_visible = False
        self._pulse_enabled = bool(pulse_enabled)
        self._label_visible = True
        self._hud_visible = True
        self._visible = False
        self._last_key: Optional[tuple] = None
        self._marker_screen = None
        self._keep = QTimer(self)
        self._keep.timeout.connect(self._reassert_all)
        self.set_keepalive_ms(keepalive_ms)
        self._bind_screen_signals()

    # ------------------------------------------------------------ 屏幕管理
    def _bind_screen_signals(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        for sig in ("screenAdded", "screenRemoved"):
            handler = getattr(app, sig, None)
            if handler is not None:
                try:
                    handler.connect(self._on_screens_changed)
                except Exception:
                    pass
        primary = getattr(app, "primaryScreenChanged", None)
        if primary is not None:
            try:
                primary.connect(self._on_screens_changed)
            except Exception:
                pass

    def _on_screens_changed(self, *_args) -> None:
        self.apply_geometry()

    def apply_geometry(self) -> None:
        """按当前显示器列表重建/校准提示窗口，并同步 HUD 位置。"""
        app = QApplication.instance()
        screens = list(app.screens()) if app is not None else []
        if not screens:
            return
        if len(self._windows) != len(screens):
            for win in self._windows:
                win.clear()
                win.hide()
                win.deleteLater()
            self._windows = []
        if not self._windows:
            for screen in screens:
                win = OverlayWindow(screen, self._pulse_enabled)
                win.set_label_visible(self._label_visible)
                win.hide()
                self._windows.append(win)
        for win, screen in zip(self._windows, screens):
            if win.screen() is not screen or win.geometry() != screen.geometry():
                win.bind_screen(screen)
            win.set_label_visible(self._label_visible)
            win.set_pulse_enabled(self._pulse_enabled)
        if self._visible:
            for win in self._windows:
                if not win.isVisible():
                    win.show()
                win.prepare_native()
            if self._hud_visible:
                self._hud.prepare_native()
        self._hud.set_screen(self._marker_screen or (app.primaryScreen() if app else None))

    def _visible_windows(self) -> List[OverlayWindow]:
        return [win for win in self._windows if win.isVisible()]

    def _window_for(self, px: float, py: float) -> Optional[OverlayWindow]:
        for win in self._windows:
            if win.contains_physical(px, py):
                return win
        return self._primary_window()

    def _primary_window(self) -> Optional[OverlayWindow]:
        app = QApplication.instance()
        primary = app.primaryScreen() if app is not None else None
        for win in self._windows:
            if primary is not None and win.screen() is primary:
                return win
        return self._windows[0] if self._windows else None

    # ---------------------------------------------------------------- 显隐
    def show(self) -> None:
        self.apply_geometry()
        for win in self._windows:
            win.show()
            win.prepare_native()
        if self._hud_visible:
            self._hud.show()
            self._hud.prepare_native()
        if self._preview_visible:
            self._position_preview()
            self._preview.set_screen(self._marker_screen
                                     or QApplication.primaryScreen())
            self._preview.show()
            self._preview.prepare_native()
        self._visible = True
        self._keep.start()

    def hide(self) -> None:
        self._keep.stop()
        for win in self._windows:
            win.clear()
            win.hide()
        self._hud.hide()
        self._preview.hide()
        self._visible = False
        self._last_key = None

    def is_visible(self) -> bool:
        return self._visible

    def set_keepalive_ms(self, ms: int) -> None:
        ms = max(200, int(ms or 1000))
        self._keep.setInterval(ms)
        if self._visible:
            self._keep.start(ms)

    def _reassert_all(self) -> None:
        """周期性重申 HWND_TOPMOST，兼容无边框全屏游戏抢占层级。"""
        for win in self._windows:
            if win.isVisible():
                win.reassert_topmost()
        if self._hud.isVisible():
            self._hud.reassert_topmost()
        if self._preview.isVisible():
            self._preview.reassert_topmost()
        if self._preview_visible and self._hud.isVisible():
            self._position_preview()       # 兜底：用户拖动 HUD 后预览窗跟随

    # ---------------------------------------------------------------- 提示
    def set_marker(self, center: Tuple[float, float], outer: float, inner: float,
                   label: str = "") -> None:
        win = self._window_for(center[0], center[1])
        if win is None:
            return
        key = (int(center[0]), int(center[1]), label)
        for other in self._windows:
            if other is not win:
                other.clear()
        if not win.isVisible() and self._visible:
            win.show()
            win.prepare_native()
        win.set_marker(center, outer, inner, label, restart=(key != self._last_key))
        self._last_key = key
        self._marker_screen = win.screen()
        self._hud.set_screen(self._marker_screen)
        self._preview.set_screen(self._marker_screen)

    def clear(self) -> None:
        for win in self._windows:
            win.clear()
        self._last_key = None

    def set_region(self, p1, p2) -> None:
        """开局区域边界按物理坐标转发到对应显示器的浮窗。"""
        win = self._window_for(p1[0], p1[1]) or self._window_for(p2[0], p2[1])
        if win is None:
            return
        if not win.isVisible() and self._visible:
            win.show()
            win.prepare_native()
        for other in self._windows:
            if other is not win:
                other.clear_region()
        win.set_region(p1, p2)

    def clear_region(self) -> None:
        for win in self._windows:
            win.clear_region()

    def set_forbidden(self, points, radius: float = 0.0,
                      opponent: bool = False) -> None:
        """把禁手点标记写到对应显示器窗口（全屏物理坐标）。

        opponent=True 时按"对手（黑方）禁手点"着琥珀色，仅作提示。
        """
        groups = {}
        for pt in points or ():
            win = self._window_for(float(pt[0]), float(pt[1]))
            if win is None:
                continue
            groups.setdefault(id(win), (win, []))[1].append(
                (float(pt[0]), float(pt[1])))
        for win in self._windows:
            if id(win) in groups:
                if not win.isVisible() and self._visible:
                    win.show()
                    win.prepare_native()
                win.set_forbidden(groups[id(win)][1], radius, opponent)
            else:
                win.clear_forbidden()

    def clear_forbidden(self) -> None:
        for win in self._windows:
            win.clear_forbidden()

    def set_foul(self, point=None, radius: float = 0.0) -> None:
        """在全屏物理坐标上标记"已判定的禁手落子点"（落在哪块屏幕就画在哪块）。"""
        if not point:
            self.clear_foul()
            return
        win = self._window_for(float(point[0]), float(point[1]))
        if win is None:
            self.clear_foul()
            return
        if not win.isVisible() and self._visible:
            win.show()
            win.prepare_native()
        for other in self._windows:
            if other is not win:
                other.clear_foul()
        win.set_foul((float(point[0]), float(point[1])), radius)

    def clear_foul(self) -> None:
        for win in self._windows:
            win.clear_foul()

    def set_win_line(self, p1: Tuple[float, float], p2: Tuple[float, float],
                     width: float = 6.0) -> None:
        """在全屏物理坐标上高亮一条连线（用于终局获胜连线）。"""
        win = self._window_for(p1[0], p1[1]) or self._window_for(p2[0], p2[1])
        if win is None:
            return
        if not win.isVisible() and self._visible:
            win.show()
            win.prepare_native()
        for other in self._windows:
            if other is not win:
                other.clear_win_line()
        win.set_win_line(win.to_local(*p1), win.to_local(*p2), width)

    def clear_win_line(self) -> None:
        for win in self._windows:
            win.clear_win_line()

    def set_label_visible(self, visible: bool) -> None:
        self._label_visible = bool(visible)
        for win in self._windows:
            win.set_label_visible(visible)

    def set_pulse_enabled(self, enabled: bool) -> None:
        self._pulse_enabled = bool(enabled)
        for win in self._windows:
            win.set_pulse_enabled(enabled)

    # ---------------------------------------------------------------- HUD
    def hud(self) -> HudWindow:
        return self._hud

    def update_hud(self, title: str, lines: Sequence[str],
                   accent: Optional[QColor] = None) -> None:
        self._hud.set_data(title, lines, accent)
        if self._preview_visible:
            self._position_preview()       # HUD 高度变化，预览窗跟随避让
        if self._visible and self._hud_visible and not self._hud.isVisible():
            self._hud.show()
            self._hud.prepare_native()

    def set_hud_controls(self, color: int, running: bool) -> None:
        """刷新 HUD 快捷按钮（我方颜色 / 运行状态）。"""
        self._hud.set_controls(color, running)

    def flash_hud(self, text: str, ms: int = 1600) -> None:
        """在 HUD 上闪现一行修改确认（换色/启停），全屏游戏内也能看到。"""
        self._hud.flash(text, ms)
        if self._preview_visible:
            self._position_preview()       # 闪现行会加高 HUD，跟随避让
        if self._visible and self._hud_visible and not self._hud.isVisible():
            self._hud.show()
            self._hud.prepare_native()

    def set_hud_visible(self, visible: bool) -> None:
        self._hud_visible = bool(visible)
        if not visible:
            self._hud.hide()
        elif self._visible:
            self._hud.set_screen(self._marker_screen or QApplication.primaryScreen())
            self._hud.show()
            self._hud.prepare_native()

    def is_hud_visible(self) -> bool:
        return self._hud_visible

    def set_hud_corner(self, corner: str) -> None:
        self._hud.set_corner(corner)
        if self._preview_visible:
            self._position_preview()

    def set_board_preview(self, grid) -> None:
        """识别预览悬浮窗：推送程序当前识别到的局面（无变化时内部去重）。"""
        self._preview.set_grid(grid)
        if (self._visible and self._preview_visible
                and not self._preview.isVisible()):
            self._position_preview()
            self._preview.set_screen(self._marker_screen
                                     or QApplication.primaryScreen())
            self._preview.show()
            self._preview.prepare_native()

    def set_preview_visible(self, visible: bool) -> None:
        """识别预览悬浮窗开关（独立于角落 HUD）。"""
        self._preview_visible = bool(visible)
        if not visible:
            self._preview.hide()
        elif self._visible:
            self._position_preview()
            self._preview.set_screen(self._marker_screen
                                     or QApplication.primaryScreen())
            self._preview.show()
            self._preview.prepare_native()
            self._reassert_all()

    def _position_preview(self) -> None:
        """把预览窗贴在角落 HUD 旁：底部角落=HUD 正上方，顶部角落=正下方。

        HUD 每次 set_data 都会重算高度并重新吸附角落（行数增减/闪现提示都会
        改变高度，底部吸附时向上生长），预览窗若只定位一次就会被变高后的
        HUD 盖住。因此 update_hud / flash_hud / set_hud_corner 等每次 HUD
        几何变化都调用本方法重摆；用户手动拖动过预览窗则不再自动跟随。
        屏幕太矮叠放不下时退而贴 HUD 左侧，再不行贴右侧，确保两窗永不重叠。
        """
        if getattr(self._preview, "_user_moved", False):
            return
        hud = self._hud
        pw, ph = self._preview.width(), self._preview.height()
        hw, hh = hud.width(), hud.height()
        hx, hy = int(hud.pos().x()), int(hud.pos().y())
        corner = hud.corner() if hasattr(hud, "corner") else "bottom-right"
        screen = (self._preview.screen() or self._marker_screen
                  or (hud.screen() if hasattr(hud, "screen") else None)
                  or QApplication.primaryScreen())
        geo = None
        if screen is not None:
            geo = screen.availableGeometry()
            if geo.width() < 200 or geo.height() < 120:  # 全屏独占时可用区异常
                geo = screen.geometry()

        def _clamp(x: int, y: int):
            if geo is None:
                return int(x), int(y)
            x = max(geo.left(), min(int(x), geo.right() - pw))
            y = max(geo.top(), min(int(y), geo.bottom() - ph))
            return int(x), int(y)

        def _overlaps(x: int, y: int) -> bool:
            # 与 HUD 矩形（留 8px 呼吸边）相交即视为遮挡
            return (x < hx + hw + 8 and x + pw > hx - 8
                    and y < hy + hh + 8 and y + ph > hy - 8)

        if corner.startswith("bottom"):
            x, y = _clamp(hx, hy - ph - 10)
        else:
            x, y = _clamp(hx, hy + hh + 10)
        if _overlaps(x, y) and geo is not None:
            x, y = _clamp(hx - pw - 10, hy)          # 兜底1：贴 HUD 左侧
            if _overlaps(x, y):
                x, y = _clamp(hx + hw + 10, hy)      # 兜底2：贴 HUD 右侧
        if self._preview.pos() != QPoint(x, y):
            self._preview.move(x, y)

    def is_preview_visible(self) -> bool:
        return self._preview_visible

    def set_hud_opacity(self, opacity: float) -> None:
        self._hud.set_opacity(opacity)

    def keepalive_fired(self) -> bool:
        """测试用：手动触发一次置顶保活。"""
        self._reassert_all()
        return True
