"""主界面：预览标定 + 识别校对 + 引擎控制 + 浮窗开关。"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .board import (
    BLACK,
    EMPTY,
    WHITE,
    BoardConfig,
    BoardDetection,
    apply_detection,
    detect_board,
)
from .capture import StaticImageSource, WGCSource
from .config import (PRESET_CUSTOM_NAME, PRESET_MATCH, PRESET_MATCH_NAME, Settings,
                     find_engine)
from .controller import (
    COLOR_AUTO,
    COLOR_BLACK,
    COLOR_SOURCE_CONFIRM,
    COLOR_SOURCE_MANUAL,
    COLOR_SOURCE_PROBE,
    COLOR_SOURCE_UNKNOWN,
    COLOR_WHITE,
    OUTCOME_BLACK,
    OUTCOME_WHITE,
    STATUS_ERROR,
    THINK_STAGE_LABEL,
    AssistantController,
    coord_text,
)
from .hotkey import GlobalHotkey, HotkeyError, parse_hotkey
from . import feedback, screenmap, theme
from .overlay import ACCENT, ACCENT_WARM, OverlayManager, suggestion_metrics
from . import verify

HUD_CORNER_LABELS = [
    ("bottom-right", "右下角"),
    ("top-right", "右上角"),
    ("bottom-left", "左下角"),
    ("top-left", "左上角"),
]

# ---------------------------------------------------------------- 界面版式常量
# 可读性基线：基础字号 11pt（原 9pt）、控件最小高度 30px（原约 22px）、行间距 10px（原 4px）
BASE_FONT_PT = 11
FONT_MIN_PT = 9             # 界面字号缩放下限
FONT_MAX_PT = 18            # 界面字号缩放上限
GROUP_TITLE_PT = 12
CTRL_MIN_H = 30
ROW_SPACING = 10
CARD_SPACING = 14
CARD_PADDING = 14
LABEL_COL_W = 118
WIN_DEFAULT = (1360, 900)   # 默认窗口（原 1100x740）
VIEW_MIN_H = 360            # 棋盘预览卡片最小高度（最小窗口下仍可读）
LOG_MIN_H = 220             # 校对与日志卡片最小高度
DESC_GAP = 3                # 控件与其下方灰色说明小字之间的间距
# 数值参数规格：(最小值, 最大值, 步进, 后缀)。滑块 / 数值框 / 下拉三种控件共用这一份真源，
# 新增数值参数时只在这里加一行，避免"控件量程各写一套"的漂移。
SLIDER_SPECS: dict = {
    "monitor_index": (1, 8, 1, ""),
    # 思考时限量程 100~30000ms（步进 500 便于键盘箭头调节；可直接键入任意数值）
    "think_ms": (100, 30000, 500, " ms"),
    "threads": (1, 32, 1, ""),
    "preview_fps": (2, 30, 1, " fps"),
    "color_probe_need": (1, 10, 1, " 帧"),
}
# 上一版就已存在的数值参数：自测据此断言"原有控件零删除"
SLIDER_LEGACY_KEYS = ("monitor_index", "think_ms", "threads")

# 只允许用「滑块」呈现的连续程度型参数（其余功能型参数一律用数值框 / 下拉 / 复选框）。
# 思考时限已改为数值框自由键入（用户反馈滑块微调不便，2026-12-01），当前无滑块参数。
SLIDER_KEYS: tuple = ()
# 用数值框（精确输入）呈现的功能型参数
SPIN_KEYS: tuple = ("threads", "think_ms")
# 用下拉（档位/序号）呈现的功能型参数，取值清单必须落在 SLIDER_SPECS 量程内
COMBO_CHOICES: dict = {
    "monitor_index": [1, 2, 3, 4, 5, 6, 7, 8],
    "preview_fps": [5, 10, 15, 20, 24, 30],
    "color_probe_need": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
}
COMBO_FMT: dict = {
    "monitor_index": "显示器 {v}",
    "preview_fps": "{v} fps",
    "color_probe_need": "{v} 帧",
}
# 数值参数 -> 控件类型（自测据此断言"滑块只在允许清单内、其余控件类型正确"）
# 滑块只留给「连续程度型」参数：调大调小是程度变化，需要边拖边看效果；
# 功能型参数（线程数/序号/档位/开关）一律用数值框、下拉或复选框，避免"一律套滑块"。
CONTROL_KINDS: dict = {
    # 功能型 → 数值框（精确输入，没有"程度"含义）
    "think_ms": "spin",
    "threads": "spin",
    # 枚举 / 档位型 → 下拉
    "monitor_index": "combo",
    "preview_fps": "combo",
    "color_probe_need": "combo",
    "rule": "button",
    "black3_strategy": "button",
    "self_color": "button",
    "hud_corner": "button",
    "color_side": "button",
    # 开关 → 勾叉按钮（隐藏 QCheckBox 作状态模型）
    "follow_turn": "button",
    "show_overlay": "button",
    "hud": "button",
    "board_preview": "button",
    "freeze_auto": "button",
    "cal_mode": "button",
    "color_auto": "button",
    "color_validate": "button",
    # 文本输入
    "engine_path": "text",
    "window_title": "text",
}

SLIDER_MIN_W = 150          # 滑块最小宽度，保证刻度可辨
SPIN_MIN_W = 84             # 数值框最小宽度，避免数值被截断
COMBO_MIN_W = 104           # 下拉最小宽度，避免档位文字被截断

# 状态文字层级（相对基础字号的偏移，随界面字号缩放同步变化；主结论最大）
PT_STATUS = 6
PT_SCORE = 2
PT_COURT = 1
PT_DETAIL = 0
PT_HINT = -1


def _t(name: str, alpha: int = 255):
    """取 theme 令牌对应的 QColor（界面绘制统一走这里，杜绝硬编码）。"""
    return theme.qcolor(name, alpha)


def _style(name: str) -> str:
    """生成只设前景色的样式串，颜色一律取 theme 令牌。"""
    return f"color:{theme.TOKENS[name]};"


def ui_qss(base_pt: int = BASE_FONT_PT) -> str:
    """全局面板样式：黑白主控，颜色一律取 theme 令牌，字号跟随界面缩放。"""
    base_pt = max(FONT_MIN_PT, min(FONT_MAX_PT, int(base_pt)))
    title_pt = base_pt + 1
    desc_pt = max(FONT_MIN_PT, base_pt - 1)
    return f"""
QWidget {{ font-family: "Microsoft YaHei"; color: {theme.FG_SECONDARY}; }}
QPushButton, QComboBox, QSpinBox, QLineEdit, QCheckBox, QSlider {{ font-size: {base_pt}pt; }}
QGroupBox {{
    font-size: {title_pt}pt; font-weight: 700;
    border: 1px solid {theme.BORDER}; border-radius: 8px;
    margin-top: 16px; padding: {CARD_PADDING}px; background: {theme.BG_CARD};
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 12px; padding: 0 6px; color: {theme.FG_PRIMARY};
}}
QLabel {{ color: {theme.FG_SECONDARY}; background: transparent; }}
QLabel#sectionTitle {{
    color: {theme.FG_PRIMARY}; font-size: {base_pt + 2}pt; font-weight: 700;
    padding: 6px 2px 2px 2px;
}}
QLabel#descLabel {{ color: {theme.FG_MUTED}; font-size: {desc_pt}pt; }}
QLabel#opsHint {{ color: {theme.FG_MUTED}; font-size: {desc_pt}pt; }}
QPushButton {{
    min-height: {CTRL_MIN_H}px; padding: 4px 14px; border-radius: 6px;
    border: 1px solid {theme.BORDER}; background: {theme.BG_BUTTON}; color: {theme.FG_PRIMARY};
}}
QPushButton:hover {{ background: {theme.BG_BUTTON_HOVER}; border-color: {theme.BORDER_STRONG}; }}
QPushButton:pressed {{ background: {theme.BG_BUTTON_PRESSED}; }}
QPushButton:checked {{
    background: {theme.BG_BUTTON_CHECKED}; border-color: {theme.BORDER_STRONG};
    color: {theme.FG_PRIMARY}; font-weight: 700;
}}
QPushButton#primaryBtn {{
    background: {theme.FG_PRIMARY}; color: {theme.BG_WINDOW};
    border: 1px solid {theme.FG_PRIMARY}; font-weight: 700;
}}
QPushButton#primaryBtn:hover {{ background: {theme.FG_PRIMARY}; color: {theme.BG_WINDOW}; }}
QPushButton#primaryBtn:disabled {{
    background: {theme.BG_INPUT_DISABLED}; color: {theme.FG_DISABLED};
    border-color: {theme.BORDER_DISABLED};
}}
QPushButton:focus {{ border-color: {theme.FOCUS_RING}; }}
QPushButton:disabled {{
    background: {theme.BG_INPUT_DISABLED}; color: {theme.FG_DISABLED};
    border-color: {theme.BORDER_DISABLED};
}}
QComboBox, QSpinBox, QLineEdit {{
    min-height: {CTRL_MIN_H}px; padding: 2px 8px; border-radius: 6px;
    border: 1px solid {theme.BORDER}; background: {theme.BG_INPUT}; color: {theme.FG_PRIMARY};
    selection-background-color: {theme.BG_BUTTON_CHECKED}; selection-color: {theme.FG_PRIMARY};
}}
QComboBox:focus, QSpinBox:focus, QLineEdit:focus {{ border-color: {theme.FOCUS_RING}; }}
QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled {{
    background: {theme.BG_INPUT_DISABLED}; color: {theme.FG_DISABLED};
    border-color: {theme.BORDER_DISABLED};
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {theme.BG_CARD}; color: {theme.FG_PRIMARY};
    border: 1px solid {theme.BORDER}; outline: none;
    selection-background-color: {theme.BG_BUTTON_CHECKED}; selection-color: {theme.FG_PRIMARY};
}}
QSpinBox::up-button, QSpinBox::down-button {{
    width: 16px; background: {theme.BG_BUTTON}; border: none;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: {theme.BG_BUTTON_HOVER}; }}
QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {theme.SLIDER_GROOVE}; }}
QSlider::sub-page:horizontal {{
    height: 4px; border-radius: 2px; background: {theme.SLIDER_GROOVE_FILL};
}}
QSlider::add-page:horizontal {{ height: 4px; border-radius: 2px; background: {theme.SLIDER_GROOVE}; }}
QSlider::handle:horizontal {{
    width: 14px; margin: -6px 0; border-radius: 7px;
    border: 1px solid {theme.BORDER_STRONG}; background: {theme.SLIDER_HANDLE};
}}
QSlider::handle:horizontal:hover {{ background: {theme.FG_PRIMARY}; border-color: {theme.FG_MUTED}; }}
QSlider::handle:horizontal:disabled {{
    background: {theme.FG_DISABLED}; border-color: {theme.BORDER_DISABLED};
}}
QSlider::sub-page:horizontal:disabled {{ background: {theme.BORDER_DISABLED}; }}
QSlider:disabled {{ color: {theme.FG_DISABLED}; }}
QCheckBox {{ min-height: {CTRL_MIN_H}px; spacing: 8px; color: {theme.FG_SECONDARY}; }}
QCheckBox:hover {{ color: {theme.FG_PRIMARY}; }}
QCheckBox:disabled {{ color: {theme.FG_DISABLED}; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 3px;
    border: 1px solid {theme.BORDER_STRONG}; background: {theme.BG_INPUT};
}}
QCheckBox::indicator:hover {{ border-color: {theme.FG_MUTED}; }}
QCheckBox::indicator:checked {{
    background: {theme.FG_PRIMARY}; border-color: {theme.FG_PRIMARY};
}}
QCheckBox::indicator:disabled {{ background: {theme.BG_INPUT_DISABLED}; border-color: {theme.BORDER_DISABLED}; }}
QTabWidget::pane {{
    border: 1px solid {theme.BORDER}; border-radius: 8px; background: {theme.BG_TAB_PANE};
}}
QTabBar::tab {{
    min-height: 26px; padding: 6px 18px; margin-right: 4px;
    border: 1px solid {theme.BORDER_SOFT}; border-bottom: none;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
    background: {theme.BG_CARD}; color: {theme.FG_MUTED};
}}
QTabBar::tab:hover {{ color: {theme.FG_PRIMARY}; }}
QTabBar::tab:selected {{
    background: {theme.BG_BUTTON_CHECKED}; color: {theme.FG_PRIMARY}; font-weight: 700;
}}
QScrollArea {{ border: none; background: transparent; }}
QTextEdit, QPlainTextEdit {{
    background: {theme.BG_INPUT}; color: {theme.FG_SECONDARY};
    border: 1px solid {theme.BORDER_SOFT}; border-radius: 6px;
    selection-background-color: {theme.BG_BUTTON_CHECKED}; selection-color: {theme.FG_PRIMARY};
}}
QScrollBar:vertical {{ width: 12px; background: {theme.SCROLL_BG}; }}
QScrollBar::handle:vertical {{
    background: {theme.SCROLL_HANDLE}; border-radius: 6px; min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: {theme.SCROLL_HANDLE_HOVER}; }}
QScrollBar:horizontal {{ height: 12px; background: {theme.SCROLL_BG}; }}
QScrollBar::handle:horizontal {{
    background: {theme.SCROLL_HANDLE}; border-radius: 6px; min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: {theme.SCROLL_HANDLE_HOVER}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QToolTip {{
    background: {theme.BG_CARD}; color: {theme.FG_PRIMARY};
    border: 1px solid {theme.BORDER}; padding: 4px;
}}
QSplitter::handle {{ background: {theme.BORDER_SOFT}; }}
"""


UI_QSS = ui_qss(BASE_FONT_PT)   # 兼容直接引用（默认字号版本）


def _slider_cell(spin: QSpinBox) -> Tuple[QWidget, QSlider]:
    """把数值框升级为「滑块 + 数值框」联动单元。

    * 滑块范围/步进与数值框完全一致，并常显刻度；
    * 拖动滑块实时回写数值框（数值框 valueChanged 已连到即时生效逻辑）；
    * 数值框被手工编辑时反向同步滑块位置；
    * 松手/编辑完成后的持久化由 MainWindow 统一挂接。
    """
    spin.setMinimumWidth(SPIN_MIN_W)
    spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

    slider = QSlider(Qt.Horizontal)
    slider.setRange(spin.minimum(), spin.maximum())
    slider.setSingleStep(max(1, spin.singleStep()))
    span = max(1, spin.maximum() - spin.minimum())
    slider.setPageStep(max(1, span // 10))
    slider.setTickPosition(QSlider.TicksBelow)
    # 刻度密度：跨度大按 10 等分，跨度小逐格显示，避免刻度挤成一片
    slider.setTickInterval(max(1, span // 10) if span > 10 else max(1, spin.singleStep()))
    slider.setMinimumWidth(SLIDER_MIN_W)
    slider.setTracking(True)            # 拖动中持续发 valueChanged → 数值实时刷新并即时生效
    slider.setValue(spin.value())

    cell = QWidget()
    row = QHBoxLayout(cell)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    row.addWidget(slider, 1)
    row.addWidget(spin, 0)

    slider.valueChanged.connect(spin.setValue)
    spin.valueChanged.connect(slider.setValue)
    return cell, slider


def _card(title: str) -> Tuple[QGroupBox, QFormLayout]:
    """可见分组卡片：返回 (卡片, 组内两列表单布局)。"""
    box = QGroupBox(title)
    form = QFormLayout(box)
    form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
    form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(ROW_SPACING)
    form.setContentsMargins(CARD_PADDING, CARD_PADDING, CARD_PADDING, CARD_PADDING)
    return box, form


def _fix_labels(form: QFormLayout, width: int = LABEL_COL_W) -> None:
    """标签列固定宽度 + 右对齐，使同页多张卡片的控件左边缘对齐。"""
    for row in range(form.rowCount()):
        item = form.itemAt(row, QFormLayout.LabelRole)
        if item is None:
            continue
        w = item.widget()
        if isinstance(w, QLabel):
            if w.minimumWidth() < width:
                w.setMinimumWidth(width)
            w.setAlignment(Qt.AlignRight | Qt.AlignVCenter)


def _scroll(inner: QWidget) -> QScrollArea:
    """内容超出时出纵向滚动条，而不是把控件压扁。"""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    area.setWidget(inner)
    return area


def _hrow(*widgets: QWidget, grow: bool = False) -> QWidget:
    """把若干控件横向排成一行，供「一行设置多个控件」的表单行使用。

    grow=True 时首个控件吃掉多余宽度（引擎路径、热键等长输入框专用）。
    """
    wrap = QWidget()
    h = QHBoxLayout(wrap)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    for i, w in enumerate(widgets):
        h.addWidget(w, 1 if (grow and i == 0) else 0)
    if not grow:
        h.addStretch(1)
    return wrap


def bgr_to_qimage(bgr: np.ndarray, max_width: int = 0) -> QImage:
    """BGR ndarray -> QImage（主线程调用，必须快）。

    max_width > 0 时先把超宽帧等比缩小再转换：整屏 1920x1080 直转
    BGR->RGB + copy 实测约 55ms，会让预览定时器和热键一起被拖住；
    缩到 1280 宽后约 3~5ms。同时用 Format_BGR888 省掉通道交换那一步。
    """
    if bgr is None:
        return QImage()
    arr = bgr
    if max_width and arr.shape[1] > max_width:
        scale = float(max_width) / float(arr.shape[1])
        arr = cv2.resize(arr, (int(max_width), max(1, int(arr.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    if arr.ndim == 2:
        h, w = arr.shape
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format_Grayscale8).copy()
    h, w, ch = arr.shape
    if ch == 4:
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format_ARGB32).copy()
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format_BGR888).copy()


class ImageView(QWidget):
    """等比缩放显示图像，并把点击换算回原图坐标。"""

    clicked = pyqtSignal(int, int)
    dragged = pyqtSignal(int, int, int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(f"background:{theme.BG_VIEW};")
        self._image: Optional[QImage] = None
        self._pixmap: Optional[QPixmap] = None
        self._src_wh: tuple = ()
        self._scale = 1.0
        self._offset = QPoint(0, 0)
        # 我方棋子图标采样框（帧内像素 x, y, w, h），用于在预览图上标出采样区域
        self._probe_rect: tuple = ()
        # 自动定位搜索区域 ROI（帧内像素 x, y, w, h），空表示按左侧栏默认区域
        self._roi_rect: tuple = ()

    def set_probe_rect(self, rect) -> None:
        """设置/清除采样框标注（传空即清除）。"""
        rect = tuple(int(v) for v in rect) if rect else ()
        if rect == self._probe_rect:
            return
        self._probe_rect = rect
        self.update()

    def probe_rect(self) -> tuple:
        return self._probe_rect

    def set_roi_rect(self, rect) -> None:
        """设置/清除自动定位 ROI 标注（传空即清除）。"""
        rect = tuple(int(v) for v in rect) if rect else ()
        if rect == self._roi_rect:
            return
        self._roi_rect = rect
        self.update()

    def roi_rect(self) -> tuple:
        return self._roi_rect

    def set_image(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None:
            self._image = None
            self._pixmap = None
            self._src_wh = ()
            self.update()
            return
        # 预览只需要看清棋盘，不必按原始整屏分辨率转换：超宽帧先降采样
        # （1920 宽直转实测 55ms/帧，是预览卡顿的主因），点击坐标再按
        # _src_wh 比例换算回原始帧，标定取点仍精确。
        limit = 1280
        self._src_wh = (int(bgr.shape[1]), int(bgr.shape[0]))
        img = bgr_to_qimage(bgr, max_width=limit)
        self._image = img
        self._pixmap = QPixmap.fromImage(img)
        self.update()

    def source_size(self) -> tuple:
        """最近一帧原始画面尺寸（降采样前的 w, h）。"""
        return tuple(self._src_wh)

    def _fit(self) -> None:
        if self._pixmap is None:
            return
        pw, ph = self._pixmap.width(), self._pixmap.height()
        if pw <= 0 or ph <= 0:
            return
        scale = min(self.width() / pw, self.height() / ph)
        self._scale = scale
        dw, dh = int(pw * scale), int(ph * scale)
        self._offset = QPoint((self.width() - dw) // 2, (self.height() - dh) // 2)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), _t("BG_VIEW"))
        if self._pixmap is None:
            painter.setPen(_t("FG_MUTED"))
            painter.drawText(self.rect(), Qt.AlignCenter, "暂无画面")
            return
        self._fit()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        dw, dh = int(pw * self._scale), int(ph * self._scale)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawPixmap(QRect(self._offset.x(), self._offset.y(), dw, dh), self._pixmap)
        self._paint_roi(painter)
        self._paint_probe(painter)
        painter.end()

    def _disp_k(self) -> tuple:
        """原帧像素 -> 预览图像素的比例（降采样后 >1）。"""
        if self._image is None or not self._src_wh:
            return 1.0, 1.0
        iw, ih = self._image.width(), self._image.height()
        kx = (self._src_wh[0] / float(iw)) if iw else 1.0
        ky = (self._src_wh[1] / float(ih)) if ih else 1.0
        return kx, ky

    def _paint_roi(self, painter: QPainter) -> None:
        """在预览图上画出自动定位 ROI（青色虚线框），便于核对搜索范围。"""
        if not self._roi_rect or self._scale <= 0:
            return
        kx, ky = self._disp_k()
        k = self._scale / max(kx, 1e-6)
        x, y, w, h = self._roi_rect
        rect = QRectF(self._offset.x() + (x * kx) * self._scale,
                      self._offset.y() + (y * ky) * self._scale,
                      max(2.0, w * k), max(2.0, h * k))
        pen = QPen(_t("SWAP_MARK", 225))
        pen.setWidthF(1.4)
        pen.setStyle(Qt.DashLine)
        painter.setBrush(_t("SWAP_MARK", 24))
        painter.setPen(pen)
        painter.drawRect(rect)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(_t("SWAP_MARK", 235))
        painter.drawText(QPointF(rect.left(), max(10.0, rect.top() - 4.0)), "自动定位区域")

    def _paint_probe(self, painter: QPainter) -> None:
        """在预览图上画出我方棋子图标采样框（黄色实线 + 角标）。"""
        if not self._probe_rect or self._scale <= 0:
            return
        kx, ky = self._disp_k()
        k = self._scale / max(kx, 1e-6)
        x, y, w, h = self._probe_rect
        rect = QRectF(self._offset.x() + (x * kx) * self._scale,
                      self._offset.y() + (y * ky) * self._scale,
                      max(2.0, w * k), max(2.0, h * k))
        pen = QPen(_t("CATCH_MARK", 235))
        pen.setWidthF(1.6)
        pen.setStyle(Qt.SolidLine)
        painter.setBrush(_t("CATCH_MARK", 38))
        painter.setPen(pen)
        painter.drawRect(rect)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(_t("CATCH_MARK", 235))
        painter.drawText(QPointF(rect.left(), max(10.0, rect.top() - 4.0)), "我方棋子图标")

    def _map_pos(self, pos) -> Optional[tuple]:
        """控件坐标 -> 原始帧内像素坐标（越界返回 None）。"""
        if self._image is None or self._scale <= 0:
            return None
        x = (pos.x() - self._offset.x()) / self._scale
        y = (pos.y() - self._offset.y()) / self._scale
        x = min(max(x, 0.0), float(self._image.width() - 1))
        y = min(max(y, 0.0), float(self._image.height() - 1))
        kx, ky = self._disp_k()
        return int(x * kx), int(y * ky)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._image is None:
            return
        # 点击前先按当前控件尺寸重算缩放与偏移：窗口刚被拉伸时 _scale 可能仍是旧值，
        # 直接使用会让点击位置偏移（标定时点四角就会点偏）。
        self._fit()
        self._press_pt = event.pos() if self._scale > 0 else None

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        """按下-拖-抬起 = 框选（采样框）；原地点击 = 单点（点四角标定）。"""
        press, self._press_pt = getattr(self, "_press_pt", None), None
        if press is None or self._image is None:
            return
        self._fit()
        moved = (event.pos() - press).manhattanLength()
        a = self._map_pos(press)
        b = self._map_pos(event.pos())
        if a is None or b is None:
            return
        if moved >= 6:
            self.dragged.emit(a[0], a[1], b[0], b[1])
            return
        if 0 <= a[0] < self._image.width() and 0 <= a[1] < self._image.height():
            self.clicked.emit(a[0], a[1])


# 三手交换开局区域可选尺寸（0=不限，3=中央 3×3，5=中央 5×5）
OPENING_AREA_SIZES = (0, 3, 5, -1)
OPENING_AREA_LABELS = ("不限", "中央 3×3", "中央 5×5", "标准连珠")

# 抓禁手法显示名（与 controller/renju 的 methods 字段对应）
CATCH_METHOD_LABELS = {
    "vcf": "连续冲四",
    "double_three": "双活三",
    "vct": "多步 VCT",
    "direct": "一步",
}


def _catch_sequence_text(st, cfg, limit: int = 6) -> str:
    """把抓禁序列拼成「白(8,8) → 黑挡(7,7) → …」形式，供状态区/HUD 查看。"""
    path = tuple(getattr(st, "catch_path", ()) or ())
    bits = []
    for step in path[:limit]:
        move = step.get("move") or ()
        if not move:
            continue
        color = step.get("color")
        who = "" if color is None else ("白" if color == WHITE else "黑")
        bits.append(f"{who}{coord_text(tuple(move), cfg)}")
    if len(path) > limit:
        bits.append("…")
    return " → ".join(bits)


def _catch_tag(st) -> str:
    """抓禁杀的括号后缀，如「（2 步·连续冲四）」；一步抓禁不显示步数冗余。"""
    steps = int(getattr(st, "catch_steps", 0) or 0)
    method = CATCH_METHOD_LABELS.get(getattr(st, "catch_method", "") or "", "")
    if steps <= 1 and not method:
        return ""
    bits = []
    if steps >= 1:
        bits.append(f"{steps} 步")
    if method:
        bits.append(method)
    return "（%s）" % "·".join(bits)


class GridEditor(QWidget):
    """15x15 校对网格，单击循环切换 空 -> 黑 -> 白。"""

    cell_changed = pyqtSignal(int, int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(300, 300)
        self.grid = np.zeros((15, 15), dtype=np.uint8)
        self.suggest: Optional[tuple] = None
        self.forbidden: list = []
        # 三手交换开局区域 (col0, row0, col1, row1)，空表示不限制
        self.region: tuple = ()

    def set_grid(self, grid: Optional[np.ndarray], suggest: Optional[tuple],
                 forbidden: Optional[list] = None,
                 region: Optional[tuple] = None) -> None:
        if grid is not None:
            # 复制一份：预览点击会就地改 self.grid，若直接引用控制器的识别盘面
            # （_on_tick 传入 st.board.grid），点击会污染实时识别结果。
            self.grid = np.array(grid, copy=True)
        self.suggest = suggest
        self.forbidden = [tuple(p) for p in (forbidden or ())]
        self.region = tuple(region or ())
        self.update()

    def _cell_rect(self) -> tuple:
        size = min(self.width(), self.height()) - 16
        size = max(size, 60)
        step = size / self.grid.shape[1]
        ox = (self.width() - size) / 2
        oy = (self.height() - size) / 2
        return ox, oy, step

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), _t("GRID_BG"))
        ox, oy, step = self._cell_rect()
        rows, cols = self.grid.shape
        painter.setPen(QPen(_t("GRID_LINE"), 1))
        for r in range(rows):
            for c in range(cols):
                rect = QRect(int(ox + c * step), int(oy + r * step),
                             int(step) - 1, int(step) - 1)
                painter.fillRect(rect, _t("SWAP_MARK", 90))
                painter.drawRect(rect)
                v = int(self.grid[r, c])
                if v == BLACK:
                    painter.setBrush(_t("STONE_BLACK"))
                    painter.setPen(QPen(_t("STONE_BLACK_EDGE"), 1))
                    painter.drawEllipse(rect.adjusted(2, 2, -2, -2))
                elif v == WHITE:
                    painter.setBrush(_t("STONE_WHITE"))
                    painter.setPen(QPen(_t("STONE_WHITE_EDGE"), 1))
                    painter.drawEllipse(rect.adjusted(2, 2, -2, -2))
        if self.region and len(self.region) == 4:
            c0, r0, c1, r1 = self.region
            rx = int(ox + c0 * step)
            ry = int(oy + r0 * step)
            rw = int((c1 - c0 + 1) * step) - 1
            rh = int((r1 - r0 + 1) * step) - 1
            painter.setBrush(_t("ACCENT", 26))
            painter.setPen(QPen(_t("ACCENT"), 2, Qt.DashLine))
            painter.drawRect(QRect(rx, ry, rw, rh))
            painter.setBrush(Qt.NoBrush)
        for (fc, fr) in self.forbidden:
            if not (0 <= fr < rows and 0 <= fc < cols):
                continue
            rect = QRect(int(ox + fc * step), int(oy + fr * step), int(step) - 1, int(step) - 1)
            painter.setBrush(_t("WARN_MARK", 60))
            painter.setPen(QPen(_t("WARN_MARK"), 2))
            painter.drawRect(rect.adjusted(1, 1, -1, -1))
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(rect.left() + 3, rect.top() + 3,
                             rect.right() - 3, rect.bottom() - 3)
            painter.drawLine(rect.right() - 3, rect.top() + 3,
                             rect.left() + 3, rect.bottom() - 3)
        if self.suggest:
            c, r = self.suggest
            if 0 <= r < rows and 0 <= c < cols:
                rect = QRect(int(ox + c * step), int(oy + r * step), int(step) - 1, int(step) - 1)
                painter.setBrush(Qt.NoBrush)
                painter.setPen(QPen(_t("ACCENT"), 2))
                painter.drawRect(rect.adjusted(1, 1, -1, -1))
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        ox, oy, step = self._cell_rect()
        c = int((event.pos().x() - ox) // step)
        r = int((event.pos().y() - oy) // step)
        rows, cols = self.grid.shape
        if not (0 <= r < rows and 0 <= c < cols):
            return
        cur = int(self.grid[r, c])
        nxt = EMPTY if cur == WHITE else (BLACK if cur == EMPTY else WHITE)
        self.grid[r, c] = nxt
        self.update()
        self.cell_changed.emit(c, r, nxt)


class MainWindow(QMainWindow):
    # 后台棋盘检测完成回主线程（Qt 信号跨线程自动排队，避免子线程直接碰 UI）
    detect_done = pyqtSignal(object)

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.controller = AssistantController()
        self.overlay = OverlayManager(
            pulse_enabled=bool(settings.get("show_pulse", True)),
            keepalive_ms=int(settings.get("keepalive_ms", 1000)),
            hud_corner=str(settings.get("hud_corner", "bottom-right")),
            hud_opacity=float(settings.get("hud_opacity", 0.94)),
        )
        # 浮窗 HUD 快捷按钮：在游戏画面上直接切换我方颜色 / 启停，无需切回面板
        self.overlay.hud_color_chosen.connect(self._on_hud_color_chosen)
        self.overlay.hud_run_clicked.connect(self._on_hud_run)
        self.cfg = BoardConfig.from_dict(settings.get("board") or {})
        self.controller.update_config(self.cfg)
        self.controller.set_self_color_mode(settings.get("self_color", COLOR_AUTO))
        self.controller.auto_solve = bool(settings.get("auto_solve", True))
        self._pick_points: list = list(self.cfg.corners)
        self._engine_ready = False
        self._last_suggest = None
        self._frame_origin = (0, 0)
        self._frame_scale = 1.0
        self._origin_shape = None
        self._origin_source = None
        self._sound_key = None
        self._sound_enabled = bool(settings.get("sound_alert", True))
        self._hud_key = None
        # 标定 / 定格状态
        self._detect: Optional[BoardDetection] = None
        self._cal_mode = False
        self._cal_geometry = None
        self._cal_min_size = None       # 进入标定模式前主窗最小尺寸
        self._cal_central_min = None    # 进入标定模式前 central 最小尺寸
        self._freeze_auto_detect = bool(settings.get("freeze_auto_detect", True))
        self._detect_busy = False
        # 后台检测发起时所依据的定格帧时间戳（None=对实时帧检测）。
        # 回填时据此判断画面是否已切换，避免旧检测结果覆盖新画面的标定。
        self._detect_frozen_stamp: Optional[float] = None
        self.detect_done.connect(self._on_detect_finished)
        self._last_frozen: Optional[bool] = None
        # 未标定自愈：采集在跑但棋盘没标定时，自动检测并写回标定（限次防抖）
        self._cal_heal_tries = 0
        self._cal_heal_at = 0.0
        self._cal_heal_conf = max(0.6, float(settings.get("detect_min_confidence", 0.3) or 0.3))
        # 一键开始（引擎 → 采集 → 定格 → 标定 → 实时）的状态机字段
        self._boot_busy = False
        self._boot_queue: list = []
        self._boot_total = 0
        self._boot_index = 0
        self._boot_tries = 0
        self._engine_error = ""
        # 终局自动清除去重键（同一终局只清一次显示层提示）
        self._cleared_key = None
        # 我方执子颜色自动识别：采样框（帧内像素）与框选态
        self._probe_rect: tuple = ()
        self._probe_pick = False
        # 自动定位搜索区域 ROI 与「框选定位区域」模式（与采样框框选互斥）
        self._roi_rect: tuple = ()
        self._roi_pick = False
        self.hotkey = GlobalHotkey(str(settings.get("hotkey") or "F8"))
        self.hotkey.triggered.connect(self._on_hotkey, Qt.QueuedConnection)
        # 全屏独占游戏里浮窗收不到鼠标点击，改用全局热键在游戏内直接操作：
        # F9 切换我方颜色（黑↔白）、F10 开始/停止。与 F8 一样系统级注册，游戏内可按。
        self.hotkey_color = GlobalHotkey(str(settings.get("hotkey_color") or "F9"))
        self.hotkey_color.triggered.connect(self._on_hotkey_color, Qt.QueuedConnection)
        self.hotkey_run = GlobalHotkey(str(settings.get("hotkey_run") or "F10"))
        self.hotkey_run.triggered.connect(self._on_hud_run, Qt.QueuedConnection)
        # F11 循环切换禁手规则（无禁手↔标准禁手），全屏游戏内无需切回面板（#4）
        self.hotkey_rule = GlobalHotkey(str(settings.get("hotkey_rule") or "F11"))
        self.hotkey_rule.triggered.connect(self._on_hotkey_rule, Qt.QueuedConnection)
        # F12 一键刷新：作废识别证据与缓存结论，重新检测局面并重新思考——
        # 识别判错 / 求解卡住时游戏内按一下即自救，无需切回面板或重启程序
        self.hotkey_refresh = GlobalHotkey(str(settings.get("hotkey_refresh") or "F12"))
        self.hotkey_refresh.triggered.connect(self._on_hotkey_refresh, Qt.QueuedConnection)

        self.setWindowTitle("Gomoku Assist - Rapfi 实时五子棋辅助")
        self.resize(int(settings.get("main_width", WIN_DEFAULT[0]) or WIN_DEFAULT[0]),
                    int(settings.get("main_height", WIN_DEFAULT[1]) or WIN_DEFAULT[1]))
        self.setMinimumSize(900, 680)   # 可自由缩放，同时保证版式不被压塌
        self._base_pt = BASE_FONT_PT        # 当前界面基础字号（字号滑块可缩放）
        self.sliders = []                  # 全部数值参数滑块（自测校验联动）
        self.slider_map = {}               # 配置键 → (数值框, 滑块)
        self.desc_labels = []              # 全部设置项下方的说明小字（自测校验覆盖率）
        self.setting_rows = {}             # 设置项 key → {label, desc, widget, kind}
        self._preset_applying = False      # 正在套用「比赛模式」预设（期间不判定为手动改动）
        self.setFont(QFont("Microsoft YaHei", self._base_pt))   # 全局基础字号（随缩放变化）
        self._build_ui()
        self.setStyleSheet(ui_qss(self._base_pt))   # 全局面板样式（黑白主题，随字号缩放）
        self._restore_settings()
        self._install_hotkey()
        self.overlay.apply_geometry()
        self.overlay.set_label_visible(bool(settings.get("show_label", True)))
        self._refresh_visibility()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self._apply_preview_fps(self.preview_fps())   # 定时器就绪后套用下拉里的帧率
        self.timer.start()

    # ------------------------------------------------------------------ 构建
    def _build_ui(self) -> None:
        """主界面：核心操作最上 → 对局状态次之 → 参数设置再次（纵向滚动，无折叠入口）。

        已取消折叠式二级入口：原先收在折叠页里的设置项全部直接落在主界面卡片上，
        首屏保留开始/停止等核心操作，其余靠纵向滚动承载，最小窗口也不挤压不遮挡。
        """
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        # ---------- 分区一：核心操作（常驻顶部，不参与滚动） ----------
        self.ops_box = QGroupBox("核心操作")
        ops = QHBoxLayout(self.ops_box)
        ops.setContentsMargins(CARD_PADDING, CARD_PADDING + 8, CARD_PADDING, CARD_PADDING)
        ops.setSpacing(8)
        self.btn_start_cap = QPushButton("开始")
        self.btn_start_cap.setObjectName("primaryBtn")
        self.btn_stop_cap = QPushButton("停止")
        self.btn_reset_session = QPushButton("重置局面")
        for btn in (self.btn_start_cap, self.btn_stop_cap, self.btn_reset_session):
            btn.setMinimumHeight(CTRL_MIN_H + 6)
            btn.setMinimumWidth(104)
            ops.addWidget(btn)
        ops.addStretch(1)
        root.addWidget(self.ops_box)

        # ---------- 分区二、三、四：纵向滚动承载 ----------
        scroll_body = QWidget()
        body = QVBoxLayout(scroll_body)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(CARD_SPACING)

        # ================= 分区二：对局状态 =================
        body.addWidget(self._section("一、对局状态"))

        state_row = QHBoxLayout()
        state_row.setSpacing(CARD_SPACING)
        view_box = QGroupBox("棋盘预览")
        vb = QVBoxLayout(view_box)
        vb.setContentsMargins(CARD_PADDING, CARD_PADDING + 6, CARD_PADDING, CARD_PADDING)
        self.view = ImageView()
        self.view.setMinimumHeight(VIEW_MIN_H)
        vb.addWidget(self.view)
        state_row.addWidget(view_box, 3)

        st_box, st_form = _card("实时状态")
        self.lbl_status = QLabel("未开始")
        self.lbl_status.setFont(self._text_font(PT_STATUS, True))
        self.lbl_status.setWordWrap(True)
        self.lbl_detail = QLabel("")
        self.lbl_detail.setWordWrap(True)
        self.lbl_detail.setFont(self._text_font(PT_DETAIL))
        # 首屏常驻赛场状态：规则 / 我方执子 / 抓禁结论
        self.lbl_court = QLabel("规则 — · 我方执子 — · 抓禁 —")
        self.lbl_court.setWordWrap(True)
        self.lbl_court.setFont(self._text_font(PT_COURT, True))
        self.lbl_court.setStyleSheet(_style("FG_SECONDARY"))
        self.lbl_score = QLabel("")
        self.lbl_score.setWordWrap(True)
        self.lbl_score.setFont(self._text_font(PT_SCORE, True))
        self.lbl_cal = QLabel("状态：未标定")
        self.lbl_cal.setWordWrap(True)
        self.lbl_cal.setFont(self._text_font(PT_DETAIL))
        self.lbl_detect = QLabel("检测：未执行")
        self.lbl_detect.setWordWrap(True)
        for _w in (self.lbl_status, self.lbl_detail, self.lbl_court,
                   self.lbl_score, self.lbl_cal, self.lbl_detect):
            st_form.addRow(_w)
        state_row.addWidget(st_box, 2)
        body.addLayout(state_row)

        # 规则与颜色（原「采集与引擎 / 禁手规则」页里的对局选项）
        rule_box, rule_form = _card("对局规则与颜色")
        self._check_groups = []   # 勾叉按钮组（隐藏下拉模型 + 按钮），回填后统一刷新
        self.rule_combo = QComboBox(self)
        # 禁手与连珠在本程序行为完全一致（都下发 Rapfi renju 规则、同一套
        # 本地禁手内核），合并为一个「标准禁手」选项；旧配置里的连珠(2)
        # 会在 config 加载时迁移为标准禁手(1)。
        self.rule_combo.addItems(["无禁手", "标准禁手"])
        self._field(rule_form, "禁手规则",
                    _hrow(*self._make_check_buttons(self.rule_combo, ["无禁手", "标准禁手"])),
                    "rule",
                    "禁手规则会同时下发给引擎（无禁手→freestyle，标准禁手→renju）；切换后立即生效，无需重启引擎",
                    kind="button")
        # 黑3 开局策略（三手交换前）：固定应对=对称折中（默认）；平衡均势=旧策略
        self.black3_combo = QComboBox(self)
        self.black3_combo.addItems(["黑3固定应对（推荐）", "黑3平衡均势"])
        self._field(rule_form, "黑3策略",
                    _hrow(*self._make_check_buttons(self.black3_combo,
                                                    ["黑3固定应对（推荐）", "黑3平衡均势"])),
                    "black3_strategy",
                    "执黑第 3 手的选点策略。固定应对：按对称性取白2的中心对称点，"
                    "指引唯一不抖动、折中稳健（推荐）；平衡均势：引擎两阶段评估"
                    "选最接近均势的点（可选对照）",
                    kind="button")
        self.opening_combo = QComboBox(self)
        self.opening_combo.addItems(list(OPENING_AREA_LABELS))
        self.opening_combo.hide()   # 开局区域固定为标准连珠(-1)，不再提供界面选择
        # 我方颜色：改用「勾/叉」三项选择（自动识别/我执黑/我执白），选中打勾✓、其余打叉✗。
        # color_combo 保留为隐藏的状态模型（大量逻辑按 currentIndex 驱动），按钮只负责显示与切换。
        self.color_combo = QComboBox(self)
        self.color_combo.addItems(["自动识别", "我执黑", "我执白"])
        self.color_combo.hide()
        self._color_auto_btn = QPushButton("✓ 自动识别")
        self._color_black_btn = QPushButton("✗ 我执黑")
        self._color_white_btn = QPushButton("✗ 我执白")
        for _b in (self._color_auto_btn, self._color_black_btn, self._color_white_btn):
            _b.setCheckable(True)
            _b.setCursor(Qt.PointingHandCursor)
        self._color_auto_btn.setToolTip("自动识别我方颜色")
        self._color_black_btn.setToolTip("手动指定我执黑")
        self._color_white_btn.setToolTip("手动指定我执白")
        self._field(rule_form, "我方颜色",
                    _hrow(self._color_auto_btn, self._color_black_btn, self._color_white_btn),
                    "self_color",
                    "自动识别：按左侧栏棋子图标自动判定我方执黑/执白，换边后自动跟随，"
                    "识别不可用时暂不出指引；也可手动指定我执黑/我执白（选中打勾✓）",
                    kind="button")
        self.chk_follow = QCheckBox(self)
        self._field(rule_form, "", self._make_toggle_button(self.chk_follow, "始终推荐当前落子方"),
                    "follow_turn", "按盘面实际落子方给建议", kind="button")
        _fix_labels(rule_form)
        body.addWidget(rule_box)

        # ================= 分区三：参数设置 =================
        body.addWidget(self._section("二、参数设置"))

        # ---- 常用参数（比赛模式核心项，默认展开可见）----
        core_box, core_form = _card("常用参数")
        self.core_box = core_box
        self.think_spin = self._make_spin("think_ms")
        self._field(core_form, "思考时限", self.think_spin, "think_ms",
                    "单步求解的最长时间（100~30000ms，可直接键入任意数值）：越大越准但提示越慢；"
                    "比赛模式默认 25000ms，快棋 1000~2000ms 够用",
                    kind="spin")
        self.thread_spin = self._make_spin("threads")
        self._field(core_form, "线程数", self.thread_spin, "threads",
                    "引擎并行搜索线程数：不超过 CPU 物理核心数，比赛模式默认 12；"
                    "算力为 CPU（SSE/AVX + NNUE），GPU 不参与计算",
                    kind="spin")
        # 自动识色已并入首屏「我方颜色」下拉（自动识别/我执黑/我执白）：
        # 这里保留一个隐藏的内部开关作为状态载体，与下拉双向同步，
        # 复用既有采样/定位/校验链路，不再在首屏单列一个重复的"自动"复选框。
        self.chk_color_probe = QCheckBox(self)
        self.chk_color_probe.hide()
        _fix_labels(core_form)
        body.addWidget(core_box)

        # ---- 高级参数折叠区（默认收起，内部控件与说明零删除）----
        adv_head = QHBoxLayout()
        adv_head.setContentsMargins(0, 0, 0, 0)
        self.btn_advanced = QToolButton()
        self.btn_advanced.setObjectName("advToggle")
        self.btn_advanced.setCheckable(True)
        self.btn_advanced.setChecked(False)
        self.btn_advanced.setMinimumHeight(CTRL_MIN_H + 2)
        self.btn_advanced.setToolTip(
            "高级参数默认收起，只保留核心操作、比赛模式与最少必要项；展开后可逐项微调全部参数")
        adv_head.addWidget(self.btn_advanced, 1)
        body.addLayout(adv_head)
        self.adv_panel = QWidget()
        adv = QVBoxLayout(self.adv_panel)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setSpacing(CARD_SPACING)
        body.addWidget(self.adv_panel)

        # ---- 采集与引擎 ----
        cap_box, cap_form = _card("采集与引擎")
        self.cap_box = cap_box
        self.monitor_combo = self._make_combo("monitor_index")
        self._field(cap_form, "显示器序号", self.monitor_combo, "monitor_index",
                    "抓取第几块显示器：多屏时选游戏所在的那一块，选错会抓到空白画面",
                    kind="combo")
        self.window_edit = QLineEdit()
        self.window_edit.setPlaceholderText("窗口标题关键字，留空则抓整块显示器")
        self._field(cap_form, "窗口标题", self.window_edit, "window_title",
                    "填窗口标题关键字可只抓该窗口（画面更小更快）；留空则抓整块显示器",
                    kind="text")
        _fix_labels(cap_form)
        adv.addWidget(cap_box)

        eng_box, eng_form = _card("引擎与思考强度")
        self.eng_box = eng_box
        self.engine_edit = QLineEdit()
        self.btn_browse_engine = QPushButton("…")
        self._field(eng_form, "引擎路径", _hrow(self.engine_edit, self.btn_browse_engine,
                                                grow=True), "engine_path",
                    "Rapfi 可执行文件位置；留空则自动在程序目录下查找",
                    kind="text")
        self.btn_start_engine = QPushButton("启动引擎")
        self.btn_stop_engine = QPushButton("停止引擎")
        self._field(eng_form, "引擎开关", _hrow(self.btn_start_engine, self.btn_stop_engine),
                    "btn_engine",
                    "单独启停引擎：换引擎版本或分步调试时用，正常用顶部「开始」即可",
                    kind="button")
        self.chk_full_power = QCheckBox(self)
        self._field(eng_form, "", self._make_toggle_button(self.chk_full_power, "完全形态（全力搜索，响应慢）"),
                    "full_power",
                    "关闭渐进即时点：每步等满思考时限全力搜索，哈希1GB、线程拉满、深度上限64，"
                    "棋力比渐进模式强一档但响应慢；慢棋/复盘建议开启，赛制时钟紧时保持关闭",
                    kind="button")
        self.chk_full_power.toggled.connect(self._on_full_power_toggled)
        _fix_labels(eng_form)
        adv.addWidget(eng_box)

        # ---- 界面与浮窗 ----
        ui_box, ui_form = _card("界面与浮窗提示")
        self.preview_fps_combo = self._make_combo("preview_fps")
        self._field(ui_form, "预览帧率", self.preview_fps_combo, "preview_fps",
                    "棋盘预览的刷新帧率：越高越流畅但更吃 CPU，一般 15~20fps 够用",
                    kind="combo")
        self.hud_corner_combo = QComboBox(self)
        for _key, _text in HUD_CORNER_LABELS:
            self.hud_corner_combo.addItem(_text, _key)
        self._field(ui_form, "浮窗位置",
                    _hrow(*self._make_check_buttons(
                        self.hud_corner_combo, [t for _k, t in HUD_CORNER_LABELS])),
                    "hud_corner",
                    "落点提示浮窗贴在屏幕的哪个角，选一个不挡关键 UI 的位置",
                    kind="button")
        self.chk_overlay = QCheckBox(self)
        self._field(ui_form, "", self._make_toggle_button(self.chk_overlay, "显示浮窗提示"),
                    "show_overlay", "浮窗总开关", kind="button")
        self.chk_hud = QCheckBox(self)
        self._field(ui_form, "", self._make_toggle_button(self.chk_hud, "角落 HUD"),
                    "hud", "角落常驻坐标/胜率/耗时/回合", kind="button")
        self.chk_preview = QCheckBox(self)
        self._field(ui_form, "", self._make_toggle_button(
                        self.chk_preview, "识别预览悬浮窗"),
                    "board_preview",
                    "实时画出程序识别到的棋盘，识别错误（幻影子/漏子）一眼可见；"
                    "黑白比例异常时红字提醒", kind="button")
        self.chk_auto = QCheckBox(self)   # 自动求解默认开启，不再提供界面开关
        self.chk_auto.hide()
        self.lbl_theme = QLabel("主色：黑底白字 · 颜色令牌统一管理")
        self.lbl_theme.setWordWrap(True)
        ui_form.addRow("主题", self.lbl_theme)
        _fix_labels(ui_form)
        adv.addWidget(ui_box)

        # ---- 识色 ----
        probe_box, probe_form = _card("识色")
        self.color_side_combo = QComboBox(self)
        self.color_side_combo.addItems(["我方在下（默认）", "我方在上"])
        self._field(probe_form, "我方所在栏位",
                    _hrow(*self._make_check_buttons(
                        self.color_side_combo, ["我方在下（默认）", "我方在上"])),
                    "color_side",
                    "我方玩家块在左侧栏的位置：决定去上方还是下方找棋子图标",
                    kind="button")
        self.btn_probe_pick = QPushButton("框选图标区域")
        self.btn_probe_pick.setCheckable(True)
        self.btn_probe_clear = QPushButton("清除采样框")
        self._field(probe_form, "手工采样", _hrow(self.btn_probe_pick, self.btn_probe_clear),
                    "btn_probe",
                    "手工框选左侧栏我方棋子图标（白圆=执白/黑圆=执黑）区域，自动定位失效时用这个兜底",
                    kind="button")
        self.chk_color_auto = QCheckBox(self)
        self.chk_color_auto.setChecked(True)
        self._field(probe_form, "", self._make_toggle_button(self.chk_color_auto, "自动定位棋子图标"),
                    "color_auto", "自动找棋子图标，失效回退手工采样", kind="button")
        self.btn_roi_pick = QPushButton("框选定位区域")
        self.btn_roi_pick.setCheckable(True)
        self.btn_roi_clear = QPushButton("清除定位区域")
        self._field(probe_form, "定位区域", _hrow(self.btn_roi_pick, self.btn_roi_clear),
                    "btn_roi",
                    "限定自动定位的搜索范围：范围越小定位越快、越不容易认错",
                    kind="button")
        self.probe_need_combo = self._make_combo("color_probe_need")
        self._field(probe_form, "连续帧确认", self.probe_need_combo, "color_probe_need",
                    "连续多少帧判定一致才真正切换我方颜色：调大更稳、调小换色更快",
                    kind="combo")
        self.chk_color_validate = QCheckBox(self)
        self.chk_color_validate.setChecked(True)
        self._field(probe_form, "", self._make_toggle_button(self.chk_color_validate, "落子颜色一致性校验"),
                    "color_validate", "落子颜色不符时告警并重判", kind="button")
        self.lbl_color_roi = QLabel("定位区域：左侧栏默认")
        self.lbl_color_roi.setWordWrap(True)
        self.lbl_color_probe = QLabel("采样：未标定")
        self.lbl_color_probe.setWordWrap(True)
        probe_form.addRow(self.lbl_color_roi)
        probe_form.addRow(self.lbl_color_probe)
        _fix_labels(probe_form)
        adv.addWidget(probe_box)

        # ---- 标定与热键 ----
        cal_box, cal_form = _card("标定与热键")
        self.btn_live = QPushButton("恢复实时")
        self._field(cal_form, "画面", _hrow(self.btn_live), "btn_live",
                    "定格后点此恢复实时采集与识别，回到持续求解",
                    kind="button")
        self.chk_freeze_auto = QCheckBox(self)
        self._field(cal_form, "", self._make_toggle_button(self.chk_freeze_auto, "定格后自动检测"),
                    "freeze_auto", "定格后自动检测棋盘四角", kind="button")
        self.chk_cal_mode = QCheckBox(self)
        self._field(cal_form, "", self._make_toggle_button(self.chk_cal_mode, "标定模式（置顶小窗）"),
                    "cal_mode", "置顶小窗方便逐角微调", kind="button")
        self.btn_clear_cal = QPushButton("清除标定")
        self.btn_save_cal = QPushButton("保存标定")
        self._field(cal_form, "标定操作", _hrow(self.btn_clear_cal, self.btn_save_cal),
                    "btn_cal",
                    "保存/清除棋盘四角标定；换分辨率、换窗口或移动游戏窗口后需要重新标定",
                    kind="button")
        _fix_labels(cal_form)
        adv.addWidget(cal_box)

        # ================= 分区四：校对与日志 =================
        adv.addWidget(self._section("三、校对与日志"))
        dbg_row = QHBoxLayout()
        dbg_row.setSpacing(CARD_SPACING)
        grid_box = QGroupBox("识别结果校对")
        gv = QVBoxLayout(grid_box)
        gv.setContentsMargins(CARD_PADDING, CARD_PADDING + 6, CARD_PADDING, CARD_PADDING)
        gv.setSpacing(ROW_SPACING)
        self.grid_editor = GridEditor()
        gv.addWidget(self.grid_editor)
        manual_form = QFormLayout()
        manual_form.setLabelAlignment(Qt.AlignRight)
        self.btn_clear_manual = QPushButton("清除手动标记")
        self._field(manual_form, "手动标记", _hrow(self.btn_clear_manual),
                    "btn_clear_manual",
                    "清掉在预览图上手工点出来的落子标记，回到完全按识别结果求解",
                    kind="button")
        _fix_labels(manual_form)
        gv.addLayout(manual_form)
        dbg_row.addWidget(grid_box, 1)
        log_box = QGroupBox("日志")
        lv = QVBoxLayout(log_box)
        lv.setContentsMargins(CARD_PADDING, CARD_PADDING + 6, CARD_PADDING, CARD_PADDING)
        lv.setSpacing(ROW_SPACING)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", max(FONT_MIN_PT - 1, self._base_pt)))
        self.log_view.setMinimumHeight(LOG_MIN_H)
        lv.addWidget(self.log_view)
        dbg_row.addWidget(log_box, 2)
        adv.addLayout(dbg_row)
        body.addStretch(1)
        self.scroll = _scroll(scroll_body)
        root.addWidget(self.scroll, 1)

        # ---------------------------------------------------------------- 事件
        self.view.clicked.connect(self._on_preview_clicked)
        self.view.dragged.connect(self._on_preview_dragged)
        self.chk_color_probe.toggled.connect(self._on_color_probe_toggled)
        self.btn_probe_pick.toggled.connect(self._on_probe_pick_toggled)
        self.btn_probe_clear.clicked.connect(self._on_probe_clear)
        self.color_side_combo.currentIndexChanged.connect(self._on_color_side_changed)
        self.chk_color_probe.toggled.connect(lambda _c: self._sync_probe_widgets())
        self.color_side_combo.currentIndexChanged.connect(lambda _i: self._sync_probe_widgets())
        # 首屏『开始』= 一键启动全流程；『停止』= 采集 + 引擎一起停
        self.btn_start_cap.clicked.connect(self._on_start_clicked)
        self.btn_stop_cap.clicked.connect(self._on_stop_all)
        self.btn_browse_engine.clicked.connect(self._browse_engine)
        self.btn_start_engine.clicked.connect(lambda: self._start_engine())
        self.btn_stop_engine.clicked.connect(self._stop_engine)
        self.grid_editor.cell_changed.connect(self._on_cell_changed)
        self.btn_clear_manual.clicked.connect(self._clear_manual)
        self.btn_reset_session.clicked.connect(self._reset_session)
        self.btn_clear_cal.clicked.connect(self._clear_calibration)
        self.btn_save_cal.clicked.connect(self._save_calibration)
        self.btn_live.clicked.connect(self._resume_live)
        self.chk_freeze_auto.toggled.connect(self._on_freeze_auto_toggled)
        self.chk_cal_mode.toggled.connect(self._on_cal_mode_toggled)
        self.color_combo.currentIndexChanged.connect(self._on_color_changed)
        self._color_auto_btn.clicked.connect(lambda: self.color_combo.setCurrentIndex(0))
        self._color_black_btn.clicked.connect(lambda: self.color_combo.setCurrentIndex(1))
        self._color_white_btn.clicked.connect(lambda: self.color_combo.setCurrentIndex(2))
        self.chk_overlay.toggled.connect(self._on_overlay_toggled)
        self.chk_auto.toggled.connect(self._on_auto_toggled)
        self.chk_hud.toggled.connect(self._on_hud_toggled)
        self.chk_preview.toggled.connect(self._on_preview_toggled)
        self.hud_corner_combo.currentIndexChanged.connect(self._on_hud_corner_changed)
        self.monitor_combo.currentIndexChanged.connect(self._on_monitor_changed)
        for sig in (self.think_spin.valueChanged, self.thread_spin.valueChanged,
                    self.rule_combo.currentIndexChanged):
            sig.connect(self._apply_engine_options)
        self.opening_combo.currentIndexChanged.connect(self._on_opening_changed)
        self.chk_follow.toggled.connect(self._on_follow_changed)
        self.black3_combo.currentIndexChanged.connect(self._on_black3_changed)
        # 颜色自动定位/一致性校验
        self.chk_color_auto.toggled.connect(self._on_color_auto_toggled)
        self.chk_color_validate.toggled.connect(self._on_color_validate_toggled)
        self.btn_roi_pick.toggled.connect(self._on_roi_pick_toggled)
        self.btn_roi_clear.clicked.connect(self._on_roi_clear)
        self.preview_fps_combo.currentIndexChanged.connect(
            lambda _i: self._apply_preview_fps(self.preview_fps_combo.currentData()))
        self.probe_need_combo.currentIndexChanged.connect(
            lambda _i: self._apply_probe_need(self.probe_need_combo.currentData()))
        for _slider in self.sliders:
            _slider.sliderReleased.connect(self._commit_slider_settings)
        # 高级参数折叠区（默认收起）
        self.btn_advanced.toggled.connect(self._on_advanced_toggled)
        # 初始折叠状态：只改界面、不写配置（真实状态等 _restore_settings 从 config.json 恢复）
        self.adv_panel.setVisible(False)
        self.btn_advanced.setText("▶ 高级参数（默认收起，点此展开全部参数）")

    def _scroll_to(self, widget: QWidget) -> None:
        """把纵向滚动区滚到某个卡片，保证失败提示指向的参数项立刻可见。"""
        try:
            self.scroll.ensureWidgetVisible(widget, 0, 0)
        except (AttributeError, RuntimeError):
            pass

    # ------------------------------------------------- 比赛模式预设 / 高级参数折叠
    def _wire_preset_watch(self) -> None:
        """把「比赛模式」覆盖的设置项接到「手动改动 → 回落自定义」的监听上。"""
        for key in PRESET_MATCH:
            item = self.setting_rows.get(key)
            if not item:
                continue
            widget = item.get("widget")
            if isinstance(widget, QSpinBox):
                widget.valueChanged.connect(lambda _v, k=key: self._on_param_changed(k))
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(lambda _i, k=key: self._on_param_changed(k))
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(lambda _c, k=key: self._on_param_changed(k))

    def _on_param_changed(self, key: str) -> None:
        """手动改动任一预设项取值：档位标签从「比赛模式」回落为「自定义」。"""
        if self._preset_applying:
            return
        if str(self.settings.get("preset", "custom")) != "match":
            return
        self.settings.mark_custom()
        self._refresh_preset_label()
        self.controller.log(f"档位已回落为「{PRESET_CUSTOM_NAME}」：手动改动 {key} 后"
                            f"不再与「{PRESET_MATCH_NAME}」预设一致")

    def _refresh_preset_label(self) -> None:
        """按 settings 里的档位刷新状态标签（比赛模式 / 自定义）。"""
        is_match = str(self.settings.get("preset", "custom")) == "match"
        name = PRESET_MATCH_NAME if is_match else PRESET_CUSTOM_NAME
        if getattr(self, "lbl_preset", None) is not None:
            self.lbl_preset.setText(f"当前：{name}")

    def _apply_preset_widgets(self, values: dict) -> None:
        """把预设字典回填到对应控件（各方控件自己的变更信号负责即时下发）。"""
        for key, val in dict(values or {}).items():
            item = self.setting_rows.get(key)
            if not item:
                continue
            widget = item.get("widget")
            if isinstance(widget, QSpinBox):
                widget.setValue(int(val))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(val))
            elif isinstance(widget, QComboBox):
                index = widget.findData(int(val))
                widget.setCurrentIndex(max(0, min(index if index >= 0 else int(val),
                                                  widget.count() - 1)))

    def _on_match_preset(self) -> None:
        """一键套用「比赛模式（最强）」：全部参数写盘 + 即时下发 + 标签显示档位。"""
        self._preset_applying = True
        try:
            applied = self.settings.apply_match_preset()
            self._apply_preset_widgets(applied)
        finally:
            self._preset_applying = False
        # 兜底再下发一次：个别取值恰好未变时不会触发变更信号，这里补一次保证引擎侧一致
        self._apply_engine_options()
        self._apply_catch_search()
        self.controller.set_color_validate(bool(self.chk_color_validate.isChecked()))
        self.controller.set_swap_advice(bool(self.settings.get("swap_advice", True)))
        self._sync_probe_widgets()
        self._refresh_visibility()
        self.settings.save()
        self._refresh_preset_label()
        self.controller.log(
            f"已套用「{PRESET_MATCH_NAME}」：标准禁手 / 思考 {int(self.think_spin.value())}ms / "
            f"线程 {int(self.thread_spin.value())} / 抓禁深度 {int(self.settings.get('catch_depth', 16))} / "
            f"节点上限 {int(self.settings.get('catch_nodes', 20000))}，参数已写入 config.json")

    def _apply_advanced_state(self, opened: bool) -> None:
        """高级参数折叠区展开/收起（默认收起，控件零删除）。"""
        opened = bool(opened)
        if getattr(self, "adv_panel", None) is not None:
            self.adv_panel.setVisible(opened)
        if getattr(self, "btn_advanced", None) is not None:
            self.btn_advanced.setText("▼ 高级参数（已展开，点此收起）" if opened
                                      else "▶ 高级参数（默认收起，点此展开全部参数）")
        self.settings.set("advanced_open", opened)

    def _on_advanced_toggled(self, on: bool) -> None:
        self._apply_advanced_state(bool(on))

    # ------------------------------------------------- 分区标题 / 设置项说明登记
    def _section(self, text: str) -> QLabel:
        """主界面分区标题：比卡片标题更醒目，用来看出「核心 → 状态 → 参数」的层级。"""
        lbl = QLabel(text)
        lbl.setObjectName("sectionTitle")
        lbl.setWordWrap(True)
        return lbl

    def _field(self, form: QFormLayout, label: str, widget: QWidget, key: str,
               desc: str, kind: str = "") -> QWidget:
        """加一行「设置项 + 控件」。界面精简后不再显示灰色说明小字，
        说明仅保留为控件 tooltip（悬停可见），并登记进 setting_rows 供自测校验控件类型。
        """
        if label:
            form.addRow(label, widget)
        else:
            form.addRow("", widget)
        if desc:
            widget.setToolTip(desc)
        # 复合行（按钮组/输入框+按钮）登记时改用真正的主控件，方便按 kind 校验控件类型
        target = widget
        _klass = {"button": QPushButton, "text": QLineEdit}.get(kind or "")
        if _klass is not None and not isinstance(widget, _klass):
            _kids = widget.findChildren(_klass)
            if _kids:
                target = _kids[0]
                if desc:
                    target.setToolTip(desc)
        self.setting_rows[key] = {"label": label, "desc": desc, "widget": target,
                                  "kind": kind or CONTROL_KINDS.get(key, ""),
                                  "cells": (widget, None)}
        return widget

    def _slider_field(self, form: QFormLayout, label: str, spin: QSpinBox, key: str,
                      desc: str) -> QSlider:
        """连续程度型参数：滑块 + 数值框联动，下面同样带一行说明小字。"""
        row, slider = _slider_cell(spin)
        slider.setObjectName(f"slider_{key}")
        spin.setObjectName(f"spin_{key}")
        self.sliders.append(slider)
        self.slider_map[key] = (spin, slider)
        self._field(form, label, row, key, desc, kind="slider")
        # 滑块行登记数值框为主控件：滑块本身另行登记在 sliders / slider_map
        self.setting_rows[key]["widget"] = spin
        slider.setToolTip(desc)
        spin.setToolTip(desc)
        return slider

    def _make_combo(self, key: str) -> QComboBox:
        """按 COMBO_CHOICES 生成档位下拉（取值清单与数值量程共用 SLIDER_SPECS）。"""
        combo = QComboBox()
        fmt = COMBO_FMT.get(key, "{v}")
        for v in COMBO_CHOICES[key]:
            combo.addItem(fmt.format(v=v), int(v))
        combo.setObjectName(f"combo_{key}")
        combo.setMinimumWidth(COMBO_MIN_W)
        return combo

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: int) -> None:
        """把下拉选到最接近 value 的档位（配置里的旧值不在档位清单时也不至于错乱）。"""
        try:
            want = int(value)
        except (TypeError, ValueError):
            want = 0
        best_i, best_d = 0, None
        for i in range(combo.count()):
            data = combo.itemData(i)
            if data is None:
                continue
            gap = abs(int(data) - want)
            if best_d is None or gap < best_d:
                best_i, best_d = i, gap
        combo.setCurrentIndex(best_i)

    def monitor_index(self) -> int:
        """当前选择的显示器序号（下拉当前项，缺省 1）。"""
        data = self.monitor_combo.currentData()
        return int(data) if data is not None else 1

    def preview_fps(self) -> int:
        """当前选择的预览帧率（下拉当前项，缺省 10fps）。"""
        data = self.preview_fps_combo.currentData()
        return int(data) if data is not None else 10

    def probe_need(self) -> int:
        """当前选择的识色连续帧确认数（下拉当前项，缺省 3 帧）。"""
        data = self.probe_need_combo.currentData()
        return int(data) if data is not None else 3

    # ------------------------------------------------- 字号层级 / 滑块登记与持久化
    def _text_font(self, offset: int = 0, bold: bool = False) -> QFont:
        """按「基础字号 + 层级偏移」生成字体：主结论最大，且随界面缩放同步变化。"""
        pt = max(FONT_MIN_PT - 2, int(self._base_pt) + int(offset))
        font = QFont("Microsoft YaHei", pt)
        font.setBold(bool(bold))
        return font

    def _make_spin(self, key: str) -> QSpinBox:
        """按 SLIDER_SPECS 创建数值框，保证范围/步进/后缀只有一个定义处。"""
        lo, hi, step, suffix = SLIDER_SPECS[key]
        spin = QSpinBox()
        spin.setRange(int(lo), int(hi))
        spin.setSingleStep(int(step))
        if suffix:
            spin.setSuffix(suffix)
        spin.setObjectName(f"spin_{key}")
        spin.setMinimumWidth(SPIN_MIN_W)
        return spin

    def _add_slider_row(self, form: QFormLayout, label: str, spin: QSpinBox,
                        key: str) -> QSlider:
        """在表单里加一行「滑块 + 数值框」，并登记到 sliders / slider_map 供自测校验。"""
        cell, slider = _slider_cell(spin)
        form.addRow(label, cell)
        slider.setObjectName(f"slider_{key}")
        spin.setObjectName(f"spin_{key}")
        self.sliders.append(slider)
        self.slider_map[key] = (spin, slider)
        return slider

    def _apply_font_scale(self, pt: int) -> None:
        """界面字号缩放：重套全局样式并同步状态区层级文字，保持可缩放不挤压。"""
        self._base_pt = max(FONT_MIN_PT, min(FONT_MAX_PT, int(pt)))
        self.setFont(QFont("Microsoft YaHei", self._base_pt))
        self.setStyleSheet(ui_qss(self._base_pt))
        self.lbl_status.setFont(self._text_font(PT_STATUS, True))
        self.lbl_score.setFont(self._text_font(PT_SCORE, True))
        self.lbl_court.setFont(self._text_font(PT_COURT, True))
        self.lbl_detail.setFont(self._text_font(PT_DETAIL))
        self.lbl_cal.setFont(self._text_font(PT_DETAIL))
        self.log_view.setFont(QFont("Consolas", max(FONT_MIN_PT - 1, self._base_pt)))
        if hasattr(self, "lbl_theme"):
            self.lbl_theme.setText(
                f"主色：黑底白字 · 基础字号 {self._base_pt}pt · 颜色令牌统一管理")
        self.updateGeometry()

    def _apply_preview_fps(self, fps: int) -> None:
        """预览帧率即时生效：重设采集定时器间隔（下限 40ms，避免空转抢 CPU）。

        构造期 _restore_settings() 会先按配置回填滑块，此时采集定时器还没创建，
        因此这里惰性下发：定时器就绪前只记住数值，由 __init__ 在创建后再套用一次。
        """
        fps = max(2, int(fps))
        self._preview_fps = fps
        timer = getattr(self, "timer", None)
        if timer is not None:
            timer.setInterval(max(40, int(round(1000.0 / fps))))

    def _apply_probe_need(self, need: int) -> None:
        """识色防抖帧数即时生效：直接下发控制层。"""
        self.controller.set_color_probe_need(max(1, int(need)))

    def _commit_slider_settings(self) -> None:
        """滑块松手后统一写入 config.json（拖动过程只做即时生效与实时数值显示）。"""
        self.settings.set("think_ms", int(self.think_spin.value()))
        self.settings.set("threads", int(self.thread_spin.value()))
        self.settings.set("monitor_index", self.monitor_index())
        self.settings.set("preview_fps", self.preview_fps())
        self.settings.set("color_probe_need", self.probe_need())

    def _on_monitor_changed(self, _index: int) -> None:
        """显示器序号下拉变更：立即把配置落到 config.json（其余数值项松手统一提交）。"""
        self.settings.set("monitor_index", self.monitor_index())


    def _on_opening_changed(self, index: int) -> None:
        """三手交换开局区域尺寸（0 不限 / 3 中央 3×3 / 5 中央 5×5）写入 config.json。"""
        size = OPENING_AREA_SIZES[max(0, min(int(index), len(OPENING_AREA_SIZES) - 1))]
        self.controller.set_opening_area(size)
        self.settings.set("opening_area", size)

    def _on_follow_changed(self, on: bool) -> None:
        """跟随落子方开关写入 config.json（开启后不再按我方颜色过滤）。"""
        self.controller.set_follow_turn(bool(on))
        self.settings.set("follow_turn", bool(on))

    def _on_black3_changed(self, index: int) -> None:
        """黑3 开局策略切换：0=固定应对（默认）/ 1=平衡均势。立即生效。"""
        strat = "balanced" if int(index) == 1 else "strong"
        self.controller.black3_strategy = strat
        # 策略切换即作废当前黑3建议/在途求解，否则同一局面旧建议被复用
        # （tick 的"建议 grid_key==key 早退"分支），新策略不生效。
        self.controller._pending_key = ()
        self.controller.state.suggestion = None
        self.settings.set("black3_strategy", strat)
        self.controller.log("已切换黑3开局策略：%s"
                            % ("黑3平衡均势" if strat == "balanced" else "黑3固定应对"))

    def _restore_settings(self) -> None:
        # 回填过程本身不是「手动改动」：期间不触发档位回落
        self._preset_applying = True
        engine_exe, workdir = find_engine()
        self.engine_edit.setText(str(self.settings.get("engine_exe") or engine_exe))
        self.settings.set("engine_workdir", workdir)
        # 思考/线程/规则三者共用 _apply_engine_options（任一改动都会按当前控件值
        # 回写 rule/think_ms）。回填时若逐个触发，先恢复的 spin 会读到尚未恢复的
        # rule_combo（默认 0）并把 rule 回写成 0，冲掉默认/已存的标准禁手。
        # 故回填期间屏蔽三者信号，全部设好后统一应用一次。
        for _w in (self.think_spin, self.thread_spin, self.rule_combo):
            _w.blockSignals(True)
        self.think_spin.setValue(int(self.settings.get("think_ms", 800)))
        self.thread_spin.setValue(int(self.settings.get("threads", 4)))
        # 旧配置的「连珠」(2) 已合并进「标准禁手」(1)，越界索引一并夹紧
        _rule_idx = int(self.settings.get("rule", 1))
        if _rule_idx >= self.rule_combo.count():
            _rule_idx = 1
        self.rule_combo.setCurrentIndex(max(0, _rule_idx))
        # 黑3 开局策略：0=最强手(默认) / 1=平衡均势
        _b3_idx = 1 if str(self.settings.get("black3_strategy", "strong")) == "balanced" else 0
        self.black3_combo.blockSignals(True)
        self.black3_combo.setCurrentIndex(_b3_idx)
        self.black3_combo.blockSignals(False)
        self.controller.black3_strategy = ("balanced" if _b3_idx == 1 else "strong")
        for _w in (self.think_spin, self.thread_spin, self.rule_combo):
            _w.blockSignals(False)
        self._apply_engine_options()
        self._apply_catch_search()
        # 开局区域已固定为标准连珠(-1)，不再读旧配置（界面已无选择项）：
        # 第1手天元、第2手3×3、第3手5×5，确保开局固定落点始终生效。
        area = -1
        area_index = (OPENING_AREA_SIZES.index(area)
                      if area in OPENING_AREA_SIZES else 1)
        self.opening_combo.blockSignals(True)
        self.opening_combo.setCurrentIndex(area_index)
        self.opening_combo.blockSignals(False)
        follow = bool(self.settings.get("follow_turn", False))
        self.chk_follow.blockSignals(True)
        self.chk_follow.setChecked(follow)
        self.chk_follow.blockSignals(False)
        self.controller.set_opening_area(area)
        self.controller.set_follow_turn(follow)
        scale = int(self.settings.get("font_scale", BASE_FONT_PT))
        self._apply_font_scale(scale)
        self._set_combo_data(self.monitor_combo, int(self.settings.get("monitor_index", 1)))
        self.window_edit.setText(str(self.settings.get("window_name") or ""))
        mode = self.settings.get("self_color", COLOR_AUTO)
        self.color_combo.setCurrentIndex({COLOR_AUTO: 0, COLOR_BLACK: 1, COLOR_WHITE: 2}.get(mode, 0))
        self._refresh_color_buttons()
        self.chk_overlay.setChecked(bool(self.settings.get("show_overlay", True)))
        self.chk_auto.setChecked(bool(self.settings.get("auto_solve", True)))
        # 完全形态开关回填：toggled 信号会走 _on_full_power_toggled 下发引擎，
        # 不再单独直调 set_full_power（避免双路径不一致）
        self.chk_full_power.setChecked(bool(self.settings.get("full_power", False)))
        self.chk_hud.setChecked(bool(self.settings.get("show_hud", True)))
        corner = str(self.settings.get("hud_corner", "bottom-right"))
        index = next((i for i, (key, _t) in enumerate(HUD_CORNER_LABELS) if key == corner), 0)
        self.hud_corner_combo.setCurrentIndex(index)
        self.overlay.set_hud_visible(self.chk_hud.isChecked())
        self.chk_preview.setChecked(bool(self.settings.get("board_preview", True)))
        self.overlay.set_preview_visible(self.chk_preview.isChecked())
        self.overlay.set_label_visible(bool(self.settings.get("show_label", True)))
        self.overlay.set_pulse_enabled(bool(self.settings.get("show_pulse", True)))
        self.overlay.set_hud_opacity(float(self.settings.get("hud_opacity", 0.94)))
        self.chk_freeze_auto.setChecked(self._freeze_auto_detect)
        # 我方执子颜色自动识别：采样框 / 栏位 / 开关（默认关闭，保持原有手动行为）
        side = str(self.settings.get("color_probe_side", "bottom") or "bottom")
        self.color_side_combo.blockSignals(True)
        self.color_side_combo.setCurrentIndex(1 if side == "top" else 0)
        self.color_side_combo.blockSignals(False)
        self.controller.set_color_probe_side(side)
        self._set_combo_data(self.preview_fps_combo, int(self.settings.get("preview_fps", 10)))
        self._set_combo_data(self.probe_need_combo,
                             int(self.settings.get("color_probe_need", 3)))
        self.controller.set_color_probe_need(int(self.settings.get("color_probe_need", 3)))
        rect = self.settings.get("color_probe_rect") or ()
        self._probe_rect = tuple(int(v) for v in rect) if len(tuple(rect)) == 4 else ()
        self.controller.set_color_probe_rect(self._probe_rect)
        self.view.set_probe_rect(self._probe_rect)
        # 自动定位图标 / 定位 ROI / 落子一致性校验（自动定位默认开，免手工框选）
        auto = bool(self.settings.get("color_auto_locate", True))
        self.chk_color_auto.blockSignals(True)
        self.chk_color_auto.setChecked(auto)
        self.chk_color_auto.blockSignals(False)
        self.controller.set_color_probe_auto(auto)
        roi = self.settings.get("color_roi") or ()
        self._roi_rect = tuple(int(v) for v in roi) if len(tuple(roi)) == 4 else ()
        self.controller.set_color_roi(self._roi_rect)
        self.view.set_roi_rect(self._roi_rect)
        validate = bool(self.settings.get("color_validate", True))
        self.chk_color_validate.blockSignals(True)
        self.chk_color_validate.setChecked(validate)
        self.chk_color_validate.blockSignals(False)
        self.controller.set_color_validate(validate)
        # 三手交换换边建议：按配置恢复（默认开启，评估窗口为前三手完成轮白方）
        self.controller.set_swap_advice(bool(self.settings.get("swap_advice", True)))
        # 自动定位开启时即便没有采样框也可启用自动识别
        # 自动识色已并入「我方颜色」下拉：选"自动识别"即开启图标识色
        on = (self.color_combo.currentIndex() == 0)
        self.chk_color_probe.blockSignals(True)
        self.chk_color_probe.setChecked(on)
        self.chk_color_probe.blockSignals(False)
        self.controller.set_color_probe(on)
        self._sync_probe_widgets()
        self._refresh_probe_label()
        self._refresh_cal_label()
        # 勾叉按钮组：部分下拉回填时屏蔽了信号，统一按当前模型刷新勾叉标记
        self._refresh_all_check_buttons()
        # 档位（比赛模式/自定义）与高级参数折叠状态：按配置恢复
        self._refresh_preset_label()
        adv_open = bool(self.settings.get("advanced_open", False))
        self.btn_advanced.blockSignals(True)
        self.btn_advanced.setChecked(adv_open)
        self.btn_advanced.blockSignals(False)
        self._apply_advanced_state(adv_open)
        self._preset_applying = False

    # ------------------------------------------------------------------ 事件
    def _on_tick(self) -> None:
        st = self.controller.tick()
        self._sync_origin(st.frame)
        if getattr(st, "session_reset", False):
            self._drop_stale_hints()
            self._cleared_key = None
        # 终局自动清除：同一终局只清一次显示层残留（获胜连线与结果由 _show_terminal 重绘）
        if getattr(st, "cleared", False):
            ckey = (getattr(st, "outcome", 0), tuple(getattr(st, "win_cells", ()) or ()))
            if ckey != self._cleared_key:
                self._cleared_key = ckey
                self._on_round_cleared()
        elif not getattr(st, "terminal", False):
            self._cleared_key = None
        if st.view is not None:
            self.view.set_image(st.view)
        elif st.frame is not None:
            self.view.set_image(st.frame)
        self.lbl_status.setText(st.status)
        detail = st.detail or ""
        hint = getattr(st, "forbidden_hint", "") or ""
        if hint and getattr(st, "forbidden", ()):
            detail = (detail + " · " + hint) if detail else hint
        # 黑方禁手落子判负：状态区显式给出落点与禁手类型
        foul_note = getattr(st, "foul_note", "") or ""
        foul_move = tuple(getattr(st, "foul_move", ()) or ())
        if foul_note and foul_move:
            flaw = "黑方禁手落子 %s（%s），已判白胜并停止求解" % (
                coord_text(foul_move, self.cfg), foul_note)
            detail = (detail + " · " + flaw) if detail else flaw
        # 三手交换换边建议：决策窗口内（前三手完成轮白方）把结论直接写进状态区
        swap_text = getattr(st, "swap_text", "") or ""
        if getattr(st, "swap_active", False) and swap_text:
            detail = (detail + " · " + swap_text) if detail else swap_text
        self.lbl_detail.setText(detail)
        # 首屏常驻赛场状态：规则 / 我方执子 / 抓禁（直接落在主界面，无需展开）
        self.lbl_court.setText(
            f"规则 {self.rule_combo.currentText()} · {self._color_source_text(st)} · "
            f"抓禁 {(_catch_tag(st).strip('（）') or '无')}")
        # 采样框标注与自动识色结果（框选后即使关闭自动识别也保留标注）
        probe_rect = tuple(getattr(st, "probe_rect", ()) or ()) or self._probe_rect
        self.view.set_probe_rect(probe_rect)
        self.view.set_roi_rect(self._roi_rect)
        self._refresh_probe_label(st)
        grid = st.board.grid if st.board is not None else None
        suggest = st.suggestion.move if st.suggestion else None
        forbidden = list(getattr(st, "forbidden", ()) or ())
        region = tuple(getattr(st, "opening_rect", ()) or ())
        self.grid_editor.set_grid(grid, suggest, forbidden, region)
        if st.suggestion and st.suggestion.move:
            info = st.suggestion.info
            self._last_suggest = st.suggestion
            catch_key = tuple(getattr(st, "catch_key", ()) or ())
            is_catch = bool(catch_key) and catch_key == tuple(
                getattr(st.suggestion, "grid_key", ()) or ())
            if is_catch:
                prefix = "可抓禁杀" + _catch_tag(st)
            else:
                prefix = "建议落点"
            self.lbl_score.setText(
                f"{prefix} {coord_text(st.suggestion.move, self.cfg)}    "
                f"{info.summary()}    消耗 {st.suggestion.elapsed_ms}ms"
            )
            self._update_overlay(st.suggestion, st)
            self._maybe_alert(st.suggestion)
        else:
            self.lbl_score.setText("")
            if not st.suggestion:
                self.overlay.clear()
        self._update_forbidden_marks(st, forbidden)
        self._update_foul_mark(st)
        self._update_opening_region(st, region)
        self._update_hud(st)
        # 浮窗 HUD 快捷按钮随状态刷新：当前我方颜色 + 是否在运行
        self.overlay.set_hud_controls(st.self_color, self.controller.source is not None)
        if getattr(st, "terminal", False):
            self._show_terminal(st)
        self._flush_logs()
        if st.frozen != self._last_frozen:
            self._last_frozen = st.frozen
            self._refresh_cal_label()

    # ------------------------------------------------------------ 终局显示
    def _show_terminal(self, st) -> None:
        """终局：浮窗清掉落点，胜局高亮获胜连线，HUD 明确显示结果。"""
        self._last_suggest = None
        self._sound_key = None
        self.overlay.clear()
        cells = tuple(getattr(st, "win_cells", ()) or ())
        accent = ACCENT_WARM
        if getattr(st, "outcome", 0) in (OUTCOME_BLACK, OUTCOME_WHITE) and cells:
            accent = ACCENT
            self._draw_win_highlight(st, cells)
        else:
            self.overlay.clear_win_line()
        title = st.status or "对局结束"
        lines = [st.detail or "", f"盘面 {st.stones} 子 · 已停止自动求解"]
        key = ("terminal", title, tuple(lines))
        if key != self._hud_key:
            self._hud_key = key
            self.overlay.update_hud(title, lines, accent)

    def _draw_win_highlight(self, st, cells) -> None:
        """获胜连线：浮窗画粗线，预览图上画细线。"""
        try:
            a = self.controller.recognizer.grid_to_screen(*cells[0])
            b = self.controller.recognizer.grid_to_screen(*cells[-1])
        except Exception:
            self.overlay.clear_win_line()
            return
        if not a or not b:
            self.overlay.clear_win_line()
            return
        ga = screenmap.to_global(a, self._frame_origin)
        gb = screenmap.to_global(b, self._frame_origin)
        self.overlay.set_win_line(ga, gb, 6.0 * max(self._frame_scale, 1.0))
        view = st.view
        if view is None:
            return
        try:
            img = view.copy()
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     (64, 196, 255), 4)
            self.view.set_image(img)
        except Exception:
            pass

    # ------------------------------------------------------------ 提示系统
    def _sync_origin(self, frame) -> None:
        """帧内像素 -> 全屏物理像素的偏移与缩放（多屏/DPI 缩放必须换算）。"""
        if frame is None:
            return
        shape = (int(frame.shape[0]), int(frame.shape[1]))
        source = self.controller.source
        if shape == self._origin_shape and source is self._origin_source:
            return
        self._origin_shape = shape
        self._origin_source = source
        self._frame_origin = screenmap.source_origin(source, frame, self.monitor_index())
        self._frame_scale = screenmap.frame_scale(shape, self._frame_origin)

    def _suggestion_label(self, sug, st) -> str:
        color = "黑" if st.self_color == BLACK else "白"
        key = getattr(st, "catch_key", ()) or ()
        if key and tuple(key) == tuple(getattr(sug, "grid_key", ()) or ()):
            return f"{coord_text(sug.move, self.cfg)} {color}抓禁" + _catch_tag(st)
        return f"{coord_text(sug.move, self.cfg)} {color}"

    def _maybe_alert(self, sug) -> None:
        if not self._sound_enabled:
            return
        if self._sound_key == sug.grid_key:
            return
        # 引擎自评已被本地验证链否定时不再提示，避免"必胜"提示音误导用户
        verdict = getattr(sug, "verify", None) or {}
        if str(verdict.get("status") or "") == verify.STATUS_REFUTED:
            return
        self._sound_key = sug.grid_key
        feedback.play_alert()

    def _color_source_text(self, st) -> str:
        """我方执子颜色 + 来源（自动/手动），用于 HUD 提示。"""
        who = "执黑" if getattr(st, "self_color", BLACK) == BLACK else "执白"
        src = getattr(st, "color_source", "")
        if src == COLOR_SOURCE_CONFIRM:
            return f"我方{who}（落子确认）"
        if src == COLOR_SOURCE_PROBE:
            return f"我方{who}（自动识别）"
        if src == COLOR_SOURCE_MANUAL:
            return f"我方{who}（手动设置）"
        if src == COLOR_SOURCE_UNKNOWN:
            return "我方颜色识别中…（可按换色键手动指定）"
        return f"我方{who}（盘面推断）"

    def _rule_text(self) -> str:
        """当前禁手规则一行提示。无禁手时显式告警：禁手局必须切标准禁手，
        否则引擎按无禁手（freestyle）棋理评估/落子，黑方早期攻势不受禁手约束，
        白棋会被判大劣甚至必输——这是"禁手局白棋必输"最常见的配置根因。"""
        rule = int(getattr(self.controller, "rule", 0) or 0)
        if rule >= 1:
            # 连珠(2)已并入标准禁手(1)，两者行为一致
            base = "规则：标准禁手"
        else:
            return "规则：无禁手（禁手局请切「标准禁手」）"
        # 引擎规则自检：若引擎实测仍走禁手点（未按 renju 运行），显式告警。
        if not getattr(self.controller, "_engine_rule_ok", True):
            base += "（引擎未按禁手运行，请重启引擎）"
        return base

    def _build_text(self) -> str:
        """构建版本一行：取自身 exe 的修改时间（打包产物即构建时刻）。

        用于排查"改了没生效"——运行中的实例永远是启动时载入的旧代码，
        磁盘文件替换不会热更新；截图里带构建号即可确认跑的是哪一版。
        开发模式（非冻结）显示 dev。"""
        import sys as _sys
        import os as _os
        import datetime as _dt
        if not getattr(_sys, "frozen", False):
            return "构建 dev"
        try:
            m = _os.path.getmtime(_sys.executable)
            return "构建 " + _dt.datetime.fromtimestamp(m).strftime("%m-%d %H:%M")
        except Exception:
            return "构建 ?"

    def _hud_thinking_text(self, st) -> tuple:
        """HUD 状态行：明确告诉用户当前是否在思考，以及是哪一阶段/用了多久。

        耗时按 0.5s 分桶：既足够实时，又不会每帧重排 HUD 窗口。阶段一引擎
        求解与阶段二后台深算分别标注；无任务时显式显示「未思考」。
        """
        phase = int(getattr(st, "thinking", 0) or 0)
        if phase:
            elapsed = max(0.0, float(getattr(st, "think_ms", 0.0) or 0.0))
            stage = THINK_STAGE_LABEL.get(phase, "求解中")
            bucket = int(elapsed // 500)
            return f"状态：思考中 · {stage} {elapsed / 1000.0:4.1f}s", (phase, bucket)
        return "状态：未思考 · 就绪", (0, 0)

    def _update_hud(self, st) -> None:
        """角落 HUD：即使棋盘区被遮挡也能看到建议坐标与形势。"""
        # 识别预览悬浮窗：每帧推送程序"眼中"的局面（窗口内部按内容去重，
        # 局面没变化不重绘；识别失效时清空显示"等待局面"）。
        board = getattr(st, "board", None)
        self.overlay.set_board_preview(
            board.grid if board is not None and board.ok else None)
        sug = st.suggestion
        color_line = self._color_source_text(st)
        think_line, think_key = self._hud_thinking_text(st)
        # 三手交换换边建议：决策窗口内单列一行，换/不换一目了然
        swap_text = getattr(st, "swap_text", "") or ""
        swap_line = ("换边：" + swap_text) if (getattr(st, "swap_active", False)
                                               and swap_text) else ""
        swap_verdict = int(getattr(st, "swap_verdict", -1) or -1)
        if sug is not None and sug.move:
            label = self._suggestion_label(sug, st)
            winrate, score, grade = suggestion_metrics(sug.info, getattr(sug, "verify", None))
            stones = st.board.stone_count if st.board is not None else 0
            round_no = stones // 2 + 1
            lines = [think_line, winrate, score,
                     f"本步耗时 {sug.elapsed_ms} ms",
                     f"第 {round_no} 回合 · 盘面 {stones} 子",
                     color_line,
                     self._rule_text()]
            # 三档验证分级：已确认胜势 / 引擎自评 +Mn（未验证）/ 本地验证否定
            if swap_line:
                lines.insert(1, swap_line)
            if grade:
                lines.insert(3, grade)
            tag = _catch_tag(st)
            if tag:
                # 多步抓禁：附带后续序列，便于直接照着走
                seq_text = _catch_sequence_text(st, self.cfg)
                if seq_text:
                    lines.insert(4 if grade else 3, f"抓禁 {tag.strip('（）')} · {seq_text}")
            lines.append(f"热键 {self.hotkey_color.spec} 换色 · {self.hotkey_run.spec} 启停 · {self.hotkey_rule.spec} 规则 · {self.hotkey_refresh.spec} 刷新")
            lines.append(self._build_text())
            key = (label, think_key, tuple(lines))
            if key != self._hud_key:
                self._hud_key = key
                accent = ACCENT if st.self_color == BLACK else ACCENT_WARM
                self.overlay.update_hud(f"落点 {label}", lines, accent)
            return
        if think_key[0]:
            # 思考期间必须压过旧建议：用户要求 HUD 实时反映"正在思考"，
            # 否则局面变化后的旧落点会一直挂在屏幕上，看起来像程序卡住。
            thinking_lines = [think_line, st.detail or "求解中", color_line,
                              self._rule_text()]
            if swap_line:
                thinking_lines.insert(1, swap_line)
            hk = f"热键 {self.hotkey_color.spec} 换色 · {self.hotkey_run.spec} 启停 · {self.hotkey_rule.spec} 规则 · {self.hotkey_refresh.spec} 刷新"
            thinking_lines.append(hk)
            thinking_lines.append(self._build_text())
            # 换边结论必须进 key：结论到达时 HUD 若处于思考态，不进 key 就不会重绘，
            # 弹窗倒计时内用户将永远看不到换边建议
            key = ("thinking", think_key, st.detail, color_line,
                   self._rule_text(), hk, swap_line)
            if key != self._hud_key:
                self._hud_key = key
                title = "思考中 · 建议换边" if (swap_line and swap_verdict == 1) else "思考中"
                self.overlay.update_hud(title, thinking_lines, ACCENT_WARM)
            return
        if self._hud_key is not None:
            if not (isinstance(self._hud_key, tuple)
                    and self._hud_key and self._hud_key[0] == "thinking"):
                return  # 已有答案时保留，避免提示被状态文字冲掉
            # 上一条是思考态、现在已结束且无建议：落到下面的待机 HUD
        idle_lines = [think_line, st.detail or "等待局面", color_line, self._rule_text()]
        if swap_line:
            idle_lines.insert(1, swap_line)
        hk = f"热键 {self.hotkey_color.spec} 换色 · {self.hotkey_run.spec} 启停 · {self.hotkey_rule.spec} 规则 · {self.hotkey_refresh.spec} 刷新"
        idle_lines.append(hk)
        idle_lines.append(self._build_text())
        self._hud_key = ("idle", st.status, st.detail, color_line,
                         self._rule_text(), hk, swap_line)
        title = st.status or "待局面"
        if swap_line and swap_verdict == 1:
            title = "建议换边"
        self.overlay.update_hud(title, idle_lines)

    def _flush_logs(self) -> None:
        logs = self.controller.logs
        if not logs:
            return
        shown = self.log_view.toPlainText().count("\n") + 1
        if len(logs) > shown:
            self.log_view.append("\n".join(logs[shown:]))
            self.log_view.verticalScrollBar().setValue(
                self.log_view.verticalScrollBar().maximum()
            )

    def _update_forbidden_marks(self, st, forbidden) -> None:
        """把当前盘面的黑方禁手点画到浮窗上（我方执白时改琥珀色，仅作提示）。"""
        if not forbidden or not self.chk_overlay.isChecked():
            self.overlay.clear_forbidden()
            return
        marks = []
        radius = 0.0
        for (c, r) in forbidden:
            try:
                center, outer, _inner = self.controller.recognizer.screen_marker_geometry(c, r)
            except Exception:  # noqa: BLE001 - 未标定时直接跳过
                continue
            gx, gy = screenmap.to_global(center, self._frame_origin)
            marks.append((gx, gy))
            radius = max(radius, float(outer) * self._frame_scale * 0.42)
        if not marks:
            self.overlay.clear_forbidden()
            return
        self.overlay.set_forbidden(marks, max(4.0, radius),
                                   bool(getattr(st, "forbidden_opponent", False)))

    def _update_foul_mark(self, st) -> None:
        """把"已判定的黑方禁手落子点"画到浮窗（无禁手规则/未触发时清除）。"""
        fmove = tuple(getattr(st, "foul_move", ()) or ())
        if not fmove or not self.chk_overlay.isChecked():
            self.overlay.clear_foul()
            return
        try:
            center, outer, _inner = self.controller.recognizer.screen_marker_geometry(
                int(fmove[0]), int(fmove[1]))
        except Exception:  # noqa: BLE001 - 未标定时直接跳过
            self.overlay.clear_foul()
            return
        gx, gy = screenmap.to_global(center, self._frame_origin)
        self.overlay.set_foul((gx, gy),
                              max(4.0, float(outer) * self._frame_scale * 0.46))

    def _update_opening_region(self, st, region) -> None:
        """前三手内把开局区域边界画到浮窗上，第四手起自动清除。"""
        if not region or not self.chk_overlay.isChecked():
            self.overlay.clear_region()
            return
        corners = []
        for (c, r) in ((region[0], region[1]), (region[2], region[3])):
            try:
                center = self.controller.recognizer.grid_to_screen(c, r)
            except Exception:
                self.overlay.clear_region()
                return
            corners.append(screenmap.to_global(center, self._frame_origin))
        self.overlay.set_region(corners[0], corners[1])

    def _update_overlay(self, sug, st) -> None:
        if not self.chk_overlay.isChecked() or not sug.move:
            self.overlay.clear()
            return
        center, outer, inner = self.controller.recognizer.screen_marker_geometry(*sug.move)
        global_center = screenmap.to_global(center, self._frame_origin)
        scale = self._frame_scale
        self.overlay.set_marker(global_center, outer * scale, inner * scale,
                                self._suggestion_label(sug, st))

    # ------------------------------------------------------ 热键 · 定格 · 检测
    def _install_hotkey(self) -> None:
        hwnd = int(self.winId())   # 注册到主窗口 HWND，后台/失焦时热键仍生效
        ok = self.hotkey.register(hwnd=hwnd)
        if ok:
            self.controller.log(f"全局热键已注册：{self.hotkey.spec}（游戏全屏时按下即定格画面）")
        else:
            self.controller.log(f"全局热键注册失败：{self.hotkey.error}")
        # 颜色 / 启停热键：全屏独占游戏内浮窗点不动，用热键直接操作
        ok_c = self.hotkey_color.register(hwnd=hwnd)
        ok_r = self.hotkey_run.register(hwnd=hwnd)
        ok_rule = self.hotkey_rule.register(hwnd=hwnd)
        ok_re = self.hotkey_refresh.register(hwnd=hwnd)
        if ok_c and ok_r:
            self.controller.log(
                f"游戏内热键：{self.hotkey_color.spec} 切换我方颜色（黑↔白）、"
                f"{self.hotkey_run.spec} 开始/停止、{self.hotkey_rule.spec} 切换禁手规则、"
                f"{self.hotkey_refresh.spec} 一键刷新（重新检测局面并重新思考）"
                f"（全屏游戏内直接按，无需切回面板）")
        else:
            if not ok_c:
                self.controller.log(f"颜色热键注册失败：{self.hotkey_color.error}")
            if not ok_r:
                self.controller.log(f"启停热键注册失败：{self.hotkey_run.error}")
        if not ok_rule:
            self.controller.log(f"规则热键注册失败：{self.hotkey_rule.error}")
        if not ok_re:
            self.controller.log(f"刷新热键注册失败：{self.hotkey_refresh.error}")
        self._refresh_cal_label()

    def _on_hotkey_color(self) -> None:
        """全局热键：切换我方执子颜色（黑↔白），全屏游戏内可直接按。
        以下拉框当前项取反（黑1↔白2），自动模式0则按当前执子色取反。"""
        idx = self.color_combo.currentIndex()
        if idx == 1:
            self.color_combo.setCurrentIndex(2)
        elif idx == 2:
            self.color_combo.setCurrentIndex(1)
        else:
            cur = int(getattr(self.controller, "self_color", BLACK) or BLACK)
            self.color_combo.setCurrentIndex(2 if cur == BLACK else 1)
        self.controller.log("热键切换我方颜色：我执%s"
                            % ("白" if self.color_combo.currentIndex() == 2 else "黑"))
        self._flash_hud_color()

    def _flash_hud_color(self) -> None:
        """在 HUD 上闪现当前我方颜色，确认换色已生效（全屏游戏内看不到面板）。"""
        idx = self.color_combo.currentIndex()
        if idx == 2:
            self.overlay.flash_hud("已切换：我执白")
        elif idx == 1:
            self.overlay.flash_hud("已切换：我执黑")
        else:
            self.overlay.flash_hud("已切换：自动识别")

    def _on_hotkey_rule(self) -> None:
        """全局热键：循环切换禁手规则（无禁手↔标准禁手），全屏游戏内可直接按。"""
        nxt = (int(self.rule_combo.currentIndex()) + 1) % max(1, self.rule_combo.count())
        self.rule_combo.setCurrentIndex(nxt)
        self._apply_engine_options()
        name = self.rule_combo.itemText(nxt) or "标准禁手"
        self.controller.log("热键切换禁手规则：%s" % name)
        self.overlay.flash_hud("规则：%s" % name)

    def _on_hotkey(self) -> None:
        """热键回调：未定格就定格，已定格则恢复实时（按一次定格、再按一次解除）。"""
        if self.controller.is_frozen:
            self._resume_live()
        else:
            self._freeze_now()

    def _on_hotkey_refresh(self) -> None:
        """全局热键：一键刷新——作废识别证据与缓存结论，重新检测局面、
        重新判定我方颜色并重新提交思考（识别判错 / 求解卡住时自救）。"""
        self.controller.force_refresh()
        # 上局残留的浮窗落点 / HUD 建议一并清掉，避免旧结论继续挂在屏幕上
        self._drop_stale_hints()
        self.overlay.flash_hud("已刷新：重新检测思考")
        self.controller.log("刷新热键：已重新检测局面并重新提交思考")

    def _on_freeze_clicked(self) -> None:
        self._freeze_now()

    def _freeze_now(self) -> bool:
        # 采集在跑时先等一帧新画面，避免定格到落子前那一帧。
        # 原实现最多忙等 200ms，把主线程（含热键响应、界面重绘）整个堵住，
        # 实测 F8 全链路 266ms 超阈值；WGC 出帧间隔 60ms，等 60ms 足够。
        src = self.controller.source
        base = getattr(src, "frame_count", None)
        if base is not None:
            deadline = time.time() + 0.06
            while time.time() < deadline and getattr(src, "frame_count", base) == base:
                time.sleep(0.004)
        frame = self.controller.grab_frame()
        if frame is None:
            self.controller.log("抓帧定格失败：当前没有可用画面")
            QMessageBox.information(
                self, "没有画面",
                "当前没有可用画面。\n请先点『开始』（游戏已进入棋盘界面），或『加载截图调试』后再定格。")
            return False
        self.controller.freeze_frame(frame)
        self._sync_origin(frame)
        self.controller.log(f"已定格整屏画面 {frame.shape[1]}x{frame.shape[0]}，可用于标定与校对")
        self._refresh_cal_label()
        if self._freeze_auto_detect:
            # 检测实测 66~226ms，放后台算：定格立刻可见，检测完再回填标定
            self._auto_detect_async()
        return True

    def _resume_live(self) -> None:
        self.controller.unfreeze()
        self._refresh_cal_label()

    def _on_auto_detect_clicked(self) -> None:
        self._auto_detect(auto=False)

    # -------------------------------------------------------------- 一键开始
    BOOT_STEPS = (
        ("engine", "启动引擎"),
        ("capture", "启动采集"),
        ("resume", "恢复实时识别"),
    )

    def _on_start_clicked(self) -> None:
        """首屏『开始』：自动串行完成 引擎 → 采集 → 定格 → 标定 → 恢复实时。"""
        if self._boot_busy:
            self._on_stop_all()
            return
        self._boot_busy = True
        self._boot_queue = [key for key, _label in self.BOOT_STEPS]
        self._boot_total = len(self._boot_queue)
        self._boot_index = 0
        self._boot_tries = 0
        self.btn_start_cap.setText("取消开始")
        self.lbl_status.setText("正在开始…")
        self.lbl_detail.setText(
            "自动执行：启动引擎 → 启动采集 → 实时识别（棋盘自动检测，直到完整）"
        )
        self.controller.log("一键开始：流程启动")
        QTimer.singleShot(0, self._boot_step)

    def _boot_step(self) -> None:
        """单个步骤推进（每次只做一步，保证界面不卡死且随时可取消）。"""
        if not self._boot_busy:
            return
        if not self._boot_queue:
            self._boot_done()
            return
        key = self._boot_queue[0]
        label = dict(self.BOOT_STEPS)[key]
        index = self._boot_total - len(self._boot_queue) + 1
        self.lbl_detail.setText(f"步骤 {index}/{self._boot_total}：{label}")
        handler = getattr(self, f"_boot_{key}", None)
        try:
            result = handler() if handler is not None else True
        except Exception as exc:                        # noqa: BLE001
            result = f"{label}出现异常：{exc}"
        if result is None:                              # 需要稍后重试同一步
            QTimer.singleShot(120, self._boot_step)
            return
        if result is not True:
            self._boot_fail(key, label, str(result))
            return
        self._boot_queue.pop(0)
        self._boot_tries = 0
        QTimer.singleShot(0, self._boot_step)

    def _boot_engine(self):
        if self.controller.engine is not None:
            self._engine_ready = True
            return True
        exe = self.engine_edit.text().strip()
        if not exe or not os.path.isfile(exe):
            return ("未找到 Rapfi 引擎可执行文件。请在下方『引擎（Rapfi）与思考强度』卡片的"
                    "『引擎路径』里选择 Rapfi 引擎后再点『开始』")
        if not self._start_engine(quiet=True):
            return (f"引擎启动失败：{self._engine_error or '未知原因'}。"
                    "请确认引擎路径、线程数与规则设置后重试")
        return True

    def _boot_capture(self):
        if self.controller.source is not None:
            return True
        if not self._start_capture(quiet=True):
            return ("采集启动失败：未能获取系统画面。请确认下方『采集与引擎』卡片里的"
                    "『窗口标题』关键字或『显示器序号』，或用『加载截图调试』后再点『开始』")
        return True

    def _boot_freeze(self):
        frame = self.controller.grab_frame()
        if frame is None:
            self._boot_tries += 1
            if self._boot_tries > 10:
                return ("定格失败：采集连续没有画面。请确认游戏画面未被最小化/遮挡，"
                       "并在下方『采集与引擎』卡片检查采集设置后重试")
            self.lbl_detail.setText(f"步骤 3/{self._boot_total}：等待画面（第 {self._boot_tries} 次）")
            return None
        self.controller.freeze_frame(frame)
        self._sync_origin(frame)
        self._refresh_cal_label()
        self.controller.log(
            f"一键开始：已定格画面 {frame.shape[1]}x{frame.shape[0]}，准备自动检测标定"
        )
        return True

    def _boot_detect(self):
        if self._auto_detect(auto=True):
            return True
        return ("自动检测标定失败：未能定位 15×15 网格线。已保持在定格状态，"
                "请点『自动检测棋盘』重试，或在下方『标定』卡片里依次点四角交叉点手动标定，"
                "完成后再点『开始』（或直接按 F8 恢复实时）")

    def _boot_resume(self):
        self._resume_live()
        self.controller.log("一键开始：已恢复实时识别，开始自动求解")
        return True

    def _boot_done(self) -> None:
        self._boot_busy = False
        self._boot_queue = []
        self.btn_start_cap.setText("开始")
        self.lbl_status.setText("运行中")
        self.lbl_detail.setText(
            "引擎 + 采集已就绪，棋盘自动检测中（检出完整网格后实时求解）；"
            "对局结束会自动清除本局残留，下一局再点『开始』即可"
        )

    def _boot_fail(self, key: str, label: str, message: str) -> None:
        self._boot_busy = False
        self._boot_queue = []
        self.btn_start_cap.setText("开始")
        self.lbl_status.setText(f"开始失败：{label}")
        self.lbl_detail.setText(message)
        self.controller.log(f"一键开始失败（{label}）：{message}")
        # 引擎/采集失败时把对应参数卡片滚到可见处（折叠入口已取消，直接滚到卡片）
        if key in ("engine", "capture"):
            self._scroll_to(self.eng_box if key == "engine" else self.cap_box)

    def _on_hud_color_chosen(self, color: int) -> None:
        """浮窗 HUD「执黑/执白」按钮：直接指定我方执子颜色（手动），无需切回面板。"""
        self.color_combo.setCurrentIndex(2 if int(color) == 2 else 1)
        self._flash_hud_color()

    def _on_hud_run(self) -> None:
        """浮窗 HUD「开始/停止」按钮：采集在跑则停止，否则一键开始。"""
        if self.controller.source is not None:
            self._on_stop_all()
            self.overlay.flash_hud("已停止")
        else:
            self._on_start_clicked()
            self.overlay.flash_hud("已开始")

    def _on_stop_all(self) -> None:
        """首屏『停止』：取消进行中的开始流程，并同时停止采集与引擎。"""
        if self._boot_busy:
            self._boot_busy = False
            self._boot_queue = []
            self.controller.log("一键开始：已被用户取消")
        self._stop_capture()
        self._stop_engine()
        self.controller.unfreeze()
        self._drop_stale_hints()
        self._refresh_cal_label()
        self.btn_start_cap.setText("开始")
        self.lbl_status.setText("已停止")
        self.lbl_detail.setText(
            "采集与引擎均已停止，浮窗提示已清空；再点『开始』可重新一键启动并重新标定"
        )

    def _on_round_cleared(self) -> None:
        """对局结束后自动清除显示层残留：旧落点、计分行、提示音去重键。

        获胜连线与终局结果 HUD 由随后的 _show_terminal() 重绘，因此这里先整体 clear。
        """
        self._last_suggest = None
        self._sound_key = None
        self.lbl_score.setText("")
        self.overlay.clear()
        board = self.controller.state.board
        self.grid_editor.set_grid(board.grid if board is not None else None, None)
        self.controller.log("已清除本局浮窗/提示残留，等待下一局（点『开始』会重新定格标定）")

    def _auto_detect(self, auto: bool = False) -> bool:
        """对定格帧（无定格则对当前实时帧）做棋盘自动检测，成功即写回标定。

        返回 True 表示标定成功，False 表示失败（失败原因已写到检测标签与日志）。
        """
        frame = self.controller.frozen_frame
        if frame is None:
            frame = self.controller.grab_frame()
            if frame is None:
                self._set_detect_label("检测：没有可用画面，请先启动采集或加载截图", ok=False)
                if not auto:
                    QMessageBox.information(self, "没有画面", "当前没有可用画面，无法检测棋盘。")
                return False
            self._sync_origin(frame)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            det = detect_board(frame, rows=self.cfg.rows, cols=self.cfg.cols,
                               origin=self._frame_origin)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            return self._apply_detection(None, f"{exc}")
        QApplication.restoreOverrideCursor()
        return self._apply_detection(det)

    def _auto_detect_async(self) -> bool:
        """后台线程跑棋盘检测：主线程立即返回，结果由 detect_done 信号送回。

        定格后自动检测原先在主线程同步执行（实测 66~226ms），这段时间界面
        不重绘、热键不响应，表现为"按 F8 定不住 / 画面不刷新"。
        """
        if self._detect_busy:
            return False
        frame = self.controller.frozen_frame
        if frame is None:
            frame = self.controller.grab_frame()
            if frame is None:
                self._set_detect_label("检测：没有可用画面，请先启动采集或加载截图", ok=False)
                return False
            self._sync_origin(frame)
        self._detect_busy = True
        # 记录本次检测所依据的定格帧：回填时若已解除定格或重新定格到别的画面，
        # 旧结果即过期，不得覆盖新画面标定（详见 _on_detect_finished）。
        self._detect_frozen_stamp = (self.controller.frozen_stamp
                                     if self.controller.frozen_frame is not None else None)
        self._set_detect_label("检测：正在后台识别网格…", ok=True)
        snap = np.array(frame, copy=True)
        args = (snap, int(self.cfg.rows), int(self.cfg.cols), tuple(self._frame_origin))
        threading.Thread(target=self._detect_worker, args=args,
                         daemon=True, name="gomoku-detect").start()
        return True

    def _detect_worker(self, frame, rows, cols, origin) -> None:
        """子线程：只做纯计算，不碰任何 Qt 控件。"""
        try:
            det = detect_board(frame, rows=rows, cols=cols, origin=origin)
            self.detect_done.emit((det, ""))
        except Exception as exc:  # noqa: BLE001
            self.detect_done.emit((None, f"{exc}"))

    def _on_detect_finished(self, payload) -> None:
        """主线程：回填后台检测结果（写标定 / 更新标签 / 刷新状态）。"""
        self._detect_busy = False
        try:
            det, err = payload
        except Exception:  # noqa: BLE001
            det, err = None, "回传数据异常"
        # 过期保护：检测基于某一帧发起，若期间已解除定格、或重新定格到别的画面，
        # 旧结果不得覆盖新画面的标定。仍处（新的）定格态时对当前帧重新检测一次。
        stamp = self._detect_frozen_stamp
        self._detect_frozen_stamp = None
        if stamp is not None and (self.controller.frozen_frame is None
                                  or self.controller.frozen_stamp != stamp):
            self.controller.log("棋盘检测结果已过期（画面已切换），本次不采用")
            if self.controller.frozen_frame is not None:
                self._auto_detect_async()
            return
        if err:
            self._apply_detection(None, err)
        else:
            self._apply_detection(det)

    def _apply_detection(self, det: Optional[BoardDetection], err: str = "") -> bool:
        """把一次检测结果落到配置与界面（同步路径与后台路径共用）。"""
        if err:
            self._detect = None
            self._set_detect_label(f"检测异常：{err}", ok=False)
            self.controller.log(f"棋盘自动检测异常: {err}")
            self._refresh_cal_label()
            return False
        self._detect = det
        if det is not None and det.ok:
            apply_detection(self.cfg, det)
            self.controller.update_config(self.cfg)
            self._pick_points = list(self.cfg.corners)
            self._save_calibration(silent=True)
            self._set_detect_label("检测：" + det.summary(), ok=True)
            self.controller.log("棋盘自动检测成功：" + det.summary())
        else:
            note = (det.note if det is not None else "") or "未能定位 15×15 网格线"
            self._set_detect_label("检测失败：" + note, ok=False)
            self.controller.log("棋盘自动检测失败：" + note)
        self._refresh_cal_label()
        return bool(det is not None and det.ok)

    def _set_detect_label(self, text: str, ok: bool) -> None:
        self.lbl_detect.setText(text)
        self.lbl_detect.setStyleSheet(_style("OK") if ok else _style("WARN"))

    def _on_freeze_auto_toggled(self, on: bool) -> None:
        self._freeze_auto_detect = bool(on)
        self.settings.set("freeze_auto_detect", self._freeze_auto_detect)

    # ------------------------------------------------------------ 标定模式
    def _on_cal_mode_toggled(self, on: bool) -> None:
        self._apply_cal_mode(bool(on))

    def _apply_cal_mode(self, on: bool) -> None:
        """标定模式：主窗置顶并缩成小窗，让游戏画面露出来，方便点四角。"""
        self._cal_mode = bool(on)
        self.settings.set("calibration_mode", self._cal_mode)
        if on:
            self._cal_geometry = self.geometry()
            self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            w = int(self.settings.get("compact_width", 860) or 860)
            h = int(self.settings.get("compact_height", 620) or 620)
            # 主窗默认受内部控件最小尺寸约束，直接 resize 会被撑回去；
            # 标定期间临时解除最小尺寸限制，保证真的能缩成不挡游戏的小窗。
            if self._cal_min_size is None:
                self._cal_min_size = self.minimumSize()
            central = self.centralWidget()
            if central is not None and self._cal_central_min is None:
                self._cal_central_min = central.minimumSize()
                central.setMinimumSize(0, 0)
            self.setMinimumSize(w, h)
            self.resize(w, h)
            self._move_to_corner()
            self.show()
            self.raise_()
            self.activateWindow()
            self.controller.log(f"已进入标定模式：窗口置顶并缩小到 {self.width()}x{self.height()}，"
                                f"可直接在预览上点四角或点自动检测")
        else:
            self.setWindowFlag(Qt.WindowStaysOnTopHint, False)
            central = self.centralWidget()
            if central is not None and self._cal_central_min is not None:
                central.setMinimumSize(self._cal_central_min)
                self._cal_central_min = None
            if self._cal_min_size is not None:
                self.setMinimumSize(self._cal_min_size)
                self._cal_min_size = None
            if self._cal_geometry is not None:
                self.setGeometry(self._cal_geometry)
                self._cal_geometry = None
            self.show()
            self.controller.log("已退出标定模式")
        self._refresh_cal_label()

    def _move_to_corner(self) -> None:
        screen = None
        try:
            screen = QApplication.screenAt(self.geometry().center())
        except Exception:
            screen = None
        screen = screen or QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        x = area.right() - self.width() - 24
        y = area.top() + 40
        self.move(max(area.left(), x), max(area.top(), y))

    # ------------------------------------------------ 我方执子颜色自动识别
    def _probe_side_name(self) -> str:
        return "top" if self.color_side_combo.currentIndex() == 1 else "bottom"

    def _sync_probe_widgets(self) -> None:
        """识色相关控件在主界面统一后，只做状态刷新（不再有第二处副本需要同步）。"""
        self._refresh_probe_label()

    def _apply_probe_rect(self, rect, autostart: bool = True) -> None:
        """保存采样框：写 config.json、推到 controller 与预览图标注。"""
        from . import selfcolor
        rect = selfcolor.normalize_rect(rect)
        self._probe_rect = tuple(rect) if rect else ()
        self.controller.set_color_probe_rect(self._probe_rect)
        self.view.set_probe_rect(self._probe_rect)
        self.settings.set("color_probe_rect", list(self._probe_rect))
        if self._probe_rect:
            self.settings.set("color_probe_side", self._probe_side_name())
        if autostart and self._probe_rect and not self.chk_color_probe.isChecked():
            self.chk_color_probe.setChecked(True)
        self._warn_probe_side()
        self._refresh_probe_label()

    def _warn_probe_side(self) -> None:
        """采样框垂直位置与我方栏位矛盾时给出提示（防止框错对手的棋子图标）。"""
        frame = getattr(self.controller, "frozen_frame", None)
        if frame is None or not self._probe_rect:
            return
        rows = float(frame.shape[0])
        cy = self._probe_rect[1] + self._probe_rect[3] / 2.0
        in_top = cy < rows / 2.0
        if in_top != (self._probe_side_name() == "top"):
            self.controller.log(
                "提示：采样框位于画面%s半部，与『我方在%s』不一致，请核对栏位或重新框选"
                % ("上" if in_top else "下", "上" if self._probe_side_name() == "top" else "下"))

    def _refresh_probe_label(self, st=None) -> None:
        """自动定位 / 采样框状态与识别结果（来源 / 置信度 / 校验）展示。"""
        auto = bool(self.chk_color_auto.isChecked())
        roi = self._roi_rect
        roi_text = (f"定位区域：({roi[0]},{roi[1]}) 尺寸 {roi[2]}×{roi[3]}"
                    if len(roi) == 4 else "定位区域：左侧栏默认")
        self.lbl_color_roi.setText(
            roi_text + ("｜自动定位开启（找不到图标自动回退手框）" if auto
                        else "｜自动定位关闭，使用手框采样"))
        self.lbl_color_roi.setStyleSheet(_style("SWAP") if auto else _style("FG_MUTED"))
        if not self.chk_color_probe.isChecked():
            self.lbl_color_probe.setText(
                "识色：自动识别已关闭，按「运行 ▸ 我方颜色」手动设置")
            self.lbl_color_probe.setStyleSheet(_style("FG_MUTED"))
            return
        if not auto and not self._probe_rect:
            self.lbl_color_probe.setText(
                "采样：未标定（点『框选图标区域』后在左侧预览图上拖框圈住我方棋子图标）")
            self.lbl_color_probe.setStyleSheet(_style("WARN"))
            return
        side = "上方" if self._probe_side_name() == "top" else "下方"
        bits = [f"{'自动定位' if auto else '采样框'}｜栏位：{side}"]
        if not auto and len(self._probe_rect) == 4:
            x, y, w, h = self._probe_rect
            bits.append(f"采样框：({x},{y}) 尺寸 {w}×{h}")
        note = getattr(st, "color_note", "") if st is not None else ""
        color = int(getattr(st, "probe_color", 0) or 0) if st is not None else 0
        source = str(getattr(st, "color_source", "") or "")
        who = {1: "我执黑", 2: "我执白"}.get(color, "识别中")
        bits.append(note or f"自动识色：{who}")
        if source:
            bits.append("来源：" + ("图标采样" if source == COLOR_SOURCE_PROBE else "手动设置"))
        self.lbl_color_probe.setText("｜".join(bits))
        ok = color in (1, 2) and source == COLOR_SOURCE_PROBE
        self.lbl_color_probe.setStyleSheet(_style("OK") if ok else _style("WARN"))

    def _on_preview_dragged(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """预览图上拖框：按当前模式框选采样框或自动定位区域。"""
        if not (self._probe_pick or self._roi_pick):
            return
        left, right = sorted((int(x0), int(x1)))
        top, bottom = sorted((int(y0), int(y1)))
        w, h = right - left, bottom - top
        if w < 4 or h < 4:
            self.controller.log(
                "定位区域太小，请重新拖框圈住左侧栏玩家块" if self._roi_pick
                else "采样框太小，请重新拖框圈住整个棋子图标")
            return
        if self._roi_pick:
            self._apply_roi_rect((left, top, w, h))
            self._roi_pick = False
            self.btn_roi_pick.setChecked(False)
            self.controller.log(f"自动定位区域已保存：{left},{top} 尺寸 {w}×{h}")
            return
        self._apply_probe_rect((left, top, w, h))
        self._probe_pick = False
        self.btn_probe_pick.setChecked(False)
        self.controller.log(f"我方棋子图标采样框已保存：{left},{top} 尺寸 {w}×{h}")

    def _on_probe_pick_toggled(self, on: bool) -> None:
        self._probe_pick = bool(on)
        if on and self._roi_pick:
            self._roi_pick = False
            self.btn_roi_pick.setChecked(False)
        self.btn_probe_pick.setText("框选中…（在预览图上拖框）" if on else "框选图标区域")
        if on:
            self.controller.log("请在预览图上拖框圈住我方棋子图标（左侧玩家块头像上方的实心圆）")

    def _on_probe_clear(self) -> None:
        self._apply_probe_rect((), autostart=False)
        self.controller.log("已清除我方棋子图标采样框")

    def _on_color_probe_toggled(self, on: bool) -> None:
        self.controller.set_color_probe(bool(on))
        # 采样框自动启用识色时，把首屏「我方颜色」下拉同步到"自动识别"
        if on and self.color_combo.currentIndex() != 0:
            self.color_combo.blockSignals(True)
            self.color_combo.setCurrentIndex(0)
            self.color_combo.blockSignals(False)
            self._refresh_color_buttons(0)
            self.controller.set_self_color_mode(COLOR_AUTO)
            self.settings.set("self_color", COLOR_AUTO)
        if on and not self._probe_rect and not self.chk_color_auto.isChecked():
            self.controller.log("已开启自动识别，但还没有采样框：请点『框选图标区域』并在预览图上拖框")
        self._refresh_probe_label()

    def _on_color_auto_toggled(self, on: bool) -> None:
        """自动定位图标开关：开启后 ROI 内自动找实心圆图标，关闭回退手框采样。"""
        on = bool(on)
        self.controller.set_color_probe_auto(on)
        self.settings.set("color_auto_locate", on)
        self.settings.set("color_probe", self.chk_color_probe.isChecked())
        self.controller.log(
            "已开启自动定位棋子图标（ROI 内自动搜索实心圆），失败自动回退手框采样"
            if on else "已关闭自动定位，按手框采样的采样框识色")
        self._refresh_probe_label()

    def _on_color_validate_toggled(self, on: bool) -> None:
        """落子颜色一致性校验开关：连续冲突时告警并强制重判我方颜色。"""
        on = bool(on)
        self.controller.set_color_validate(on)
        self.settings.set("color_validate", on)
        self.controller.log(
            "已开启落子颜色一致性校验（新增子颜色与识别结果冲突时告警并重判）"
            if on else "已关闭落子颜色一致性校验")
        self._refresh_probe_label()

    def _on_roi_pick_toggled(self, on: bool) -> None:
        self._roi_pick = bool(on)
        if on and self._probe_pick:
            self._probe_pick = False
            self.btn_probe_pick.setChecked(False)
        self.btn_roi_pick.setText("框选中…（在预览图上拖框）" if on else "框选定位区域")
        if on:
            self.controller.log("请在预览图上拖框圈住左侧栏玩家块区域（自动定位的搜索范围）")

    def _apply_roi_rect(self, rect) -> None:
        """保存自动定位区域到 config.json，并同步预览图与控制器。"""
        rect = tuple(int(v) for v in rect) if rect else ()
        self._roi_rect = rect if len(rect) == 4 else ()
        self.settings.set("color_roi", list(self._roi_rect))
        self.controller.set_color_roi(self._roi_rect)
        self.view.set_roi_rect(self._roi_rect)
        self._refresh_probe_label()

    def _on_roi_clear(self) -> None:
        self._apply_roi_rect(())
        self.controller.log("已清除自动定位区域，恢复左侧栏默认搜索范围")

    def _on_color_side_changed(self, idx: int) -> None:
        side = self._probe_side_name()
        self.controller.set_color_probe_side(side)
        self.settings.set("color_probe_side", side)
        self._refresh_probe_label()
        self.controller.log("我方所在栏位：" + ("上方" if side == "top" else "下方"))

    def _on_preview_clicked(self, x: int, y: int) -> None:
        if len(self._pick_points) >= 4:
            self._pick_points = []
        self._detect = None
        self._pick_points.append((x, y))
        self.cfg.corners = list(self._pick_points)
        self.controller.update_config(self.cfg)
        self._refresh_cal_label()
        self.controller.log(f"标定点 {len(self._pick_points)}/4: ({x},{y})（帧内像素坐标）")
        if len(self._pick_points) == 4:
            self._save_calibration(silent=True)
            self.controller.log("标定完成，四角已保存")

    def _refresh_cal_label(self) -> None:
        frozen = self.controller.is_frozen
        tag = "｜画面：定格" if frozen else "｜画面：实时"
        if self.cfg.ready():
            txt = " → ".join(f"({int(p[0])},{int(p[1])})" for p in self.cfg.corners)
            self.lbl_cal.setText(f"状态：已标定 4 点{tag}\n四角(帧内坐标)：{txt}")
            self.lbl_cal.setStyleSheet(_style("OK"))
        else:
            n = len(self.cfg.corners)
            reason = ""
            if self._detect is not None and not self._detect.ok:
                reason = f"｜上次检测失败：{self._detect.note or '未定位到网格'}"
            self.lbl_cal.setText(f"状态：未标定（已点 {n}/4 角）{tag}{reason}")
            self.lbl_cal.setStyleSheet(_style("WARN"))
        if hasattr(self, "btn_live"):
            self.btn_live.setEnabled(frozen)

    def _start_capture(self, quiet: bool = False) -> bool:
        """启动采集。quiet=True 时失败只写日志（由调用方负责在状态区提示）。"""
        self._stop_capture(quiet=True)
        win = self.window_edit.text().strip()
        label = ("窗口 " + win) if win else ("显示器 " + str(self.monitor_index()))
        try:
            src = WGCSource(monitor_index=self.monitor_index(),
                            window_name=win or None)
            if not self.controller.set_source(src):
                self.controller.log(f"采集启动失败（{label}）")
                return False
            self.controller.log(f"采集已启动（{label}）")
            return True
        except Exception as exc:
            self.controller.log(f"采集启动失败: {exc}")
            if not quiet:
                QMessageBox.warning(self, "采集失败", f"WGC 启动失败：{exc}")
            return False

    def _stop_capture(self, quiet: bool = False) -> None:
        self.controller.set_source(None)
        if not quiet:
            self.controller.log("采集已停止")

    def _load_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择截图", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        try:
            self.controller.set_source(StaticImageSource(path))
            self.controller.log(f"已加载截图: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "加载失败", str(exc))

    def _browse_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 Rapfi 引擎", "", "可执行文件 (*.exe)")
        if path:
            self.engine_edit.setText(path)

    def _start_engine(self, quiet: bool = False) -> bool:
        """启动 Rapfi 引擎。quiet=True 时失败只记录到 _engine_error（不弹窗）。"""
        exe = self.engine_edit.text().strip()
        if not exe or not os.path.isfile(exe):
            self._engine_error = "未选择有效的引擎可执行文件"
            self.controller.log("引擎启动失败：未选择有效的引擎可执行文件")
            if not quiet:
                QMessageBox.warning(self, "缺少引擎", "请先选择 Rapfi 引擎可执行文件")
            return False
        try:
            self.controller.start_engine(exe, os.path.dirname(exe),
                                         timeout_ms=self.think_spin.value(),
                                         threads=self.thread_spin.value(),
                                         rule=self.rule_combo.currentIndex())
            self._engine_ready = True
            self._engine_error = ""
            self.controller.log("引擎已启动")
            return True
        except Exception as exc:
            self._engine_ready = False
            self._engine_error = str(exc)
            self.controller.log(f"引擎启动失败: {exc}")
            if not quiet:
                QMessageBox.critical(self, "引擎启动失败", str(exc))
            return False

    def _stop_engine(self) -> None:
        self.controller.stop_engine()
        self._engine_ready = False
        self.controller.log("引擎已停止")

    def _apply_engine_options(self) -> None:
        """规则/思考时限/线程数即时生效：本地判定逻辑与引擎两侧同步更新。

        原先引擎未启动时直接 return，导致「引擎没起来之前切规则」只改了下拉框，
        controller 的 rule 仍是旧值（白方抓禁评估、禁手点标注都不会触发）。
        """
        rule = int(self.rule_combo.currentIndex())
        think = int(self.think_spin.value())
        self._apply_catch_search()
        self.controller.apply_engine_options(think, int(self.thread_spin.value()), rule)
        self.settings.set("rule", rule)
        self.settings.set("think_ms", think)
        if self._engine_ready:
            return
        self.controller.log("已更新规则本地生效（引擎未启动，启动时按该规则下发）")

    def _apply_catch_search(self) -> None:
        """多步抓禁搜索参数：界面已精简，直接按配置默认值下发控制层（棋力不降）。"""
        depth = int(self.settings.get("catch_depth", 16))
        nodes = int(self.settings.get("catch_nodes", 20000))
        max_ms = int(self.settings.get("catch_ms", 300))
        dbl = bool(self.settings.get("catch_double_three", True))
        vct = bool(self.settings.get("catch_vct", True))
        self.controller.set_catch_search(depth, nodes, max_ms, dbl, vct)

    def _on_cell_changed(self, c: int, r: int, value: int) -> None:
        self.controller.apply_manual_cell(c, r, value)

    def _clear_manual(self) -> None:
        self.controller.clear_manual()
        self.controller.log("已取消手动校对")

    def _drop_stale_hints(self) -> None:
        """换局/重置后清掉显示层上局残留：浮窗落点、HUD、提示音去重键、状态文字。"""
        self._last_suggest = None
        self._sound_key = None
        self._hud_key = None
        self.lbl_score.setText("")
        self.overlay.clear()
        self.overlay.clear_win_line()

    def _reset_session(self) -> None:
        """界面上的『重置局面 / 新对局』：与自动换局检测走同一套重置逻辑。"""
        self.controller.reset_session(reason="手动重置（新对局）")
        self._drop_stale_hints()
        self._cleared_key = None
        board = self.controller.state.board
        self.grid_editor.set_grid(board.grid if board is not None else None, None)
        self._update_hud(self.controller.state)

    def _clear_calibration(self) -> None:
        self._pick_points = []
        self._detect = None
        self.cfg.corners = []
        self.controller.update_config(self.cfg)
        self._set_detect_label("检测：未执行", ok=False)
        self._refresh_cal_label()

    def _save_calibration(self, silent: bool = False) -> None:
        self.settings.set("board", self.cfg.to_dict())
        ok = self.settings.save()
        if silent is True:
            return
        self.controller.log("标定已保存" if ok else "标定保存失败（配置不可写）")

    def _make_check_buttons(self, combo: QComboBox, labels) -> list:
        """为隐藏的下拉模型 combo 配一组勾叉按钮（选中✓其余✗），点击即切换 combo。

        下拉保留为状态模型（currentIndex/itemData 等逻辑不变），按钮只负责显示与切换。
        """
        labels = list(labels)
        combo.hide()
        btns = []
        for i, lab in enumerate(labels):
            b = QPushButton(("✓ " if i == combo.currentIndex() else "✗ ") + lab)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(lab)
            b.clicked.connect(lambda _=False, k=i, c=combo: c.setCurrentIndex(k))
            btns.append(b)
        combo.currentIndexChanged.connect(
            lambda _idx, c=combo, bs=btns, ls=labels: self._refresh_check_buttons(c, bs, ls))
        self._check_groups.append((combo, btns, labels))
        return btns

    def _refresh_check_buttons(self, combo: QComboBox, btns, labels) -> None:
        idx = combo.currentIndex()
        for i, b in enumerate(btns):
            sel = (i == idx)
            b.setChecked(sel)
            b.setText(("✓ " if sel else "✗ ") + labels[i])

    def _refresh_all_check_buttons(self) -> None:
        for c, bs, ls in getattr(self, "_check_groups", []):
            self._refresh_check_buttons(c, bs, ls)

    def _make_toggle_button(self, checkbox: QCheckBox, label: str) -> QPushButton:
        """布尔开关的勾叉按钮：隐藏 QCheckBox 作状态模型，按钮显示 ✓开/✗关。

        既有逻辑仍按 checkbox.isChecked()/setChecked() 驱动，按钮只负责显示与切换。
        """
        checkbox.setParent(self)
        checkbox.hide()
        b = QPushButton(("✓ " if checkbox.isChecked() else "✗ ") + label)
        b.setCheckable(True)
        b.setChecked(checkbox.isChecked())
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda _=False, c=checkbox: c.toggle())
        checkbox.toggled.connect(
            lambda on, bb=b, lb=label: (bb.setChecked(on),
                                        bb.setText(("✓ " if on else "✗ ") + lb)))
        if not hasattr(self, "_toggle_groups"):
            self._toggle_groups = []
        self._toggle_groups.append((checkbox, b, label))
        return b

    def _refresh_all_toggle_buttons(self) -> None:
        for c, b, lb in getattr(self, "_toggle_groups", []):
            on = c.isChecked()
            b.setChecked(on)
            b.setText(("✓ " if on else "✗ ") + lb)

    def _refresh_color_buttons(self, idx: Optional[int] = None) -> None:
        """按当前我方颜色刷新三项勾叉：选中打勾✓、其余打叉✗。"""
        if idx is None:
            idx = self.color_combo.currentIndex()
        idx = max(0, min(int(idx), 2))
        labels = ("自动识别", "我执黑", "我执白")
        for i, b in enumerate((self._color_auto_btn, self._color_black_btn,
                               self._color_white_btn)):
            sel = (i == idx)
            b.setChecked(sel)
            b.setText(("✓ " if sel else "✗ ") + labels[i])

    def _on_color_changed(self, idx: int) -> None:
        idx = max(0, min(idx, 2))
        mode = [COLOR_AUTO, COLOR_BLACK, COLOR_WHITE][idx]
        self.controller.set_self_color_mode(mode)
        # 自动识别 = 开启图标识色（识别失败按盘面推断）；我执黑/白 = 关闭识色按手动
        on = (idx == 0)
        self.chk_color_probe.blockSignals(True)
        self.chk_color_probe.setChecked(on)
        self.chk_color_probe.blockSignals(False)
        self.controller.set_color_probe(on)
        self.settings.set("color_probe", on)
        self._refresh_color_buttons(idx)
        self._refresh_probe_label()

    def _on_overlay_toggled(self, on: bool) -> None:
        self._refresh_visibility()

    def _refresh_visibility(self) -> None:
        """浮窗与 HUD 各自独立开关：任一开启就需要显示置顶层。"""
        if (self.chk_overlay.isChecked() or self.chk_hud.isChecked()
                or self.chk_preview.isChecked()):
            self.overlay.apply_geometry()
            self.overlay.show()
        else:
            self.overlay.clear()
            self.overlay.hide()

    def _on_pulse_toggled(self, on: bool) -> None:
        self.overlay.set_pulse_enabled(on)

    def _on_hud_toggled(self, on: bool) -> None:
        self.overlay.set_hud_visible(on)
        self._hud_key = None
        self._refresh_visibility()
        self._update_hud(self.controller.state)

    def _on_preview_toggled(self, on: bool) -> None:
        """识别预览悬浮窗开关：独立于角落 HUD，立即生效。"""
        self.overlay.set_preview_visible(on)
        self._refresh_visibility()
        self._update_hud(self.controller.state)

    def _on_sound_toggled(self, on: bool) -> None:
        self._sound_enabled = bool(on)
        if on:
            self._sound_key = None

    def _on_hud_corner_changed(self, idx: int) -> None:
        key = self.hud_corner_combo.itemData(idx) or "bottom-right"
        self.overlay.set_hud_corner(str(key))

    def _on_hud_opacity_changed(self, value: int) -> None:
        self.overlay.set_hud_opacity(max(0.3, min(1.0, float(value) / 100.0)))

    def _on_auto_toggled(self, on: bool) -> None:
        self.controller.auto_solve = on

    def _on_full_power_toggled(self, on: bool) -> None:
        self.controller.set_full_power(bool(on))
        self.settings.set("full_power", bool(on))
        self._hud_key = None

    def closeEvent(self, event) -> None:  # noqa: N802
        self.settings.set("engine_exe", self.engine_edit.text().strip())
        self.settings.set("think_ms", self.think_spin.value())
        self._apply_catch_search()
        self.settings.set("threads", self.thread_spin.value())
        self.settings.set("rule", self.rule_combo.currentIndex())
        self.settings.set("opening_area",
                          OPENING_AREA_SIZES[self.opening_combo.currentIndex()])
        self.settings.set("follow_turn", self.chk_follow.isChecked())
        self.settings.set("monitor_index", self.monitor_index())
        self.settings.set("window_name", self.window_edit.text().strip())
        self.settings.set("self_color", [COLOR_AUTO, COLOR_BLACK, COLOR_WHITE][self.color_combo.currentIndex()])
        self.settings.set("show_overlay", self.chk_overlay.isChecked())
        self.settings.set("show_hud", self.chk_hud.isChecked())
        self.settings.set("board_preview", self.chk_preview.isChecked())
        self.settings.set("hud_corner", self.hud_corner_combo.currentData() or "bottom-right")
        self.settings.set("auto_solve", self.chk_auto.isChecked())
        self.settings.set("board", self.cfg.to_dict())
        self.settings.set("hotkey", self.hotkey.spec)
        self.settings.set("freeze_auto_detect", self._freeze_auto_detect)
        self.settings.set("calibration_mode", self._cal_mode)
        # 我方执子颜色自动识别：开关 / 采样框（物理像素）/ 我方所在栏位
        self.settings.set("color_probe", self.chk_color_probe.isChecked())
        self.settings.set("color_probe_rect", list(self._probe_rect))
        self.settings.set("color_probe_side", self._probe_side_name())
        # 颜色自动定位（ROI / 免手框）/ 落子一致性校验
        self.settings.set("color_auto_locate", self.chk_color_auto.isChecked())
        self.settings.set("color_roi", list(self._roi_rect))
        self.settings.set("color_validate", self.chk_color_validate.isChecked())
        self.settings.set("swap_advice", bool(getattr(self.controller, "swap_advice", True)))
        if self._cal_mode:
            self.settings.set("compact_width", int(self.width()))
            self.settings.set("compact_height", int(self.height()))
        else:
            self.settings.set("main_width", int(self.width()))
            self.settings.set("main_height", int(self.height()))
        self.settings.save()
        try:
            self.hotkey.unregister()
            self.hotkey_color.unregister()
            self.hotkey_run.unregister()
            self.hotkey_rule.unregister()
            self.hotkey_refresh.unregister()
        except Exception:
            pass
        try:
            self.controller.shutdown()
        except Exception:
            pass
        self.overlay.hide()
        super().closeEvent(event)
