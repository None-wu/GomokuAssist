"""界面配色令牌（黑白主控）。

设计口径：
* 主视觉 = 近黑/深灰底 + 近白字 + 灰阶边框，去掉高饱和彩色块；
* 辅色只用于状态强调，且一律低饱和、少量使用（暗红=禁手/错误，琥珀=可抓禁杀，
  青灰=换边建议）；
* 界面代码里**不允许**再出现十六进制颜色字面量，一律引用本模块令牌，
  便于统一换肤与自测校验（selftest 会扫描 panel.py / overlay.py 的硬编码残留）。

对比度基线（WCAG 相对亮度比）：正文/次要文字对卡片底 >= 4.5，禁用态 >= 3.0。
"""

from __future__ import annotations

from typing import Dict, Tuple

from PyQt5.QtGui import QColor, QPalette

# ------------------------------------------------------------------ 基底（黑/深灰阶）
BG_WINDOW = "#0e0e0f"          # 窗口底
BG_TAB_PANE = "#121213"        # 标签页内容底
BG_CARD = "#171718"            # 分组卡片底
BG_INPUT = "#101011"           # 输入区（下拉/微调/滑块轨道槽）底
BG_INPUT_DISABLED = "#141415"  # 输入区禁用底
BG_VIEW = "#101010"            # 图像/浮窗画布底
BG_BUTTON = "#1e1e20"
BG_BUTTON_HOVER = "#2a2a2c"
BG_BUTTON_PRESSED = "#0b0b0c"
BG_BUTTON_CHECKED = "#3a3a3d"  # 选中态：浅灰块（不再用蓝色块）

# ------------------------------------------------------------------ 边框（灰阶）
BORDER = "#333333"
BORDER_STRONG = "#555555"
BORDER_SOFT = "#2a2a2b"
BORDER_DISABLED = "#262627"

# ------------------------------------------------------------------ 文本（近白 → 逐级变暗）
FG_PRIMARY = "#f2f2f2"     # 主结论
FG_SECONDARY = "#c9c9c9"   # 次要信息
FG_MUTED = "#9c9c9c"       # 辅助/说明
FG_DISABLED = "#767678"    # 禁用

# ------------------------------------------------------------------ 交互控件
FOCUS_RING = "#8a8a8a"
SCROLL_BG = "#121213"
SCROLL_HANDLE = "#4a4a4c"
SCROLL_HANDLE_HOVER = "#6a6a6c"
SLIDER_GROOVE = "#2b2b2d"
SLIDER_GROOVE_FILL = "#8a8a8a"
SLIDER_HANDLE = "#e6e6e6"

# ------------------------------------------------------------------ 辅色（低饱和，仅状态强调）
WARN = "#d06868"        # 暗红：禁手警示/错误文本
WARN_MARK = "#cf6a6a"   # 暗红（提亮）：禁手标记图形，深底对比 5.3（另叠白描边）
CATCH = "#c99a34"       # 琥珀：可抓禁杀 / 对手禁手提示
CATCH_MARK = "#b8912f"  # 琥珀：图形标记
SWAP = "#8fa8a6"        # 青灰：换边建议 / 评分中
SWAP_MARK = "#6f8f8c"   # 青灰（提亮）：图形标记（定位框/开局区域），深底对比 5.4
OK = "#f2f2f2"          # 正常态不再引彩色，直接用主白色
ACCENT = "#cfcfcf"      # 主建议落点环（黑白主控下用近白，深底最清晰）

# ------------------------------------------------------------------ 画布 / 棋具
GRID_BG = "#141415"
GRID_LINE = "#6a6a6c"
STONE_BLACK = "#141414"
STONE_BLACK_EDGE = "#8a8a8a"
STONE_WHITE = "#ebebeb"
STONE_WHITE_EDGE = "#606060"
HUD_BG = "#0b0b0c"
HUD_BORDER = "#555555"

# 令牌总表：自测按名遍历，校验「存在且生效」
TOKENS: Dict[str, str] = {
    name: value for name, value in list(globals().items())
    if name.isupper() and isinstance(value, str) and value.startswith("#")
}

# 需要保证正文可读性的 (前景, 背景) 组合，自测逐对核算对比度
TEXT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("FG_PRIMARY", "BG_WINDOW"),
    ("FG_PRIMARY", "BG_CARD"),
    ("FG_PRIMARY", "BG_INPUT"),
    ("FG_SECONDARY", "BG_CARD"),
    ("FG_MUTED", "BG_CARD"),
    ("FG_MUTED", "BG_TAB_PANE"),
    ("WARN", "BG_CARD"),
    ("CATCH", "BG_CARD"),
    ("SWAP", "BG_CARD"),
    ("FG_PRIMARY", "BG_BUTTON_CHECKED"),
)

# 图形标记（浮窗/预览）在深底上的对比要求更低（>= 3.0），逐对列出
MARK_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("ACCENT", "BG_VIEW"),
    ("WARN_MARK", "BG_VIEW"),
    ("CATCH_MARK", "BG_VIEW"),
    ("SWAP_MARK", "BG_VIEW"),
    ("STONE_BLACK_EDGE", "STONE_BLACK"),
    ("STONE_WHITE_EDGE", "STONE_WHITE"),
)


# ------------------------------------------------------------------ 工具函数
def qcolor(name: str, alpha: int = 255) -> QColor:
    """按令牌名取 QColor（alpha 缺省不透明）。"""
    hex_value = TOKENS.get(name)
    if not hex_value:
        raise KeyError(f"未知颜色令牌：{name}")
    color = QColor(hex_value)
    if alpha != 255:
        color.setAlpha(max(0, min(255, int(alpha))))
    return color


def hex_of(name: str) -> str:
    return TOKENS[name]


def _channel_luminance(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4


def luminance(name_or_hex: str) -> float:
    """WCAG 相对亮度（0~1）。"""
    hex_value = TOKENS.get(name_or_hex, name_or_hex)
    hex_value = hex_value.lstrip("#")
    r = _channel_luminance(int(hex_value[0:2], 16) / 255.0)
    g = _channel_luminance(int(hex_value[2:4], 16) / 255.0)
    b = _channel_luminance(int(hex_value[4:6], 16) / 255.0)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG 对比度比值（1.0~21.0）。参数可传令牌名或 #rrggbb。"""
    a, b = luminance(fg), luminance(bg)
    hi, lo = (a, b) if a >= b else (b, a)
    return (hi + 0.05) / (lo + 0.05)


def build_palette():
    """应用级深色调色板：保证消息框/下拉弹出层/文件对话框也是黑底白字。"""
    from PyQt5.QtGui import QColor as _QC
    from PyQt5.QtGui import QPalette as _QP

    pal = _QP()
    role = _QP
    pal.setColor(role.Window, _QC(BG_WINDOW))
    pal.setColor(role.WindowText, _QC(FG_PRIMARY))
    pal.setColor(role.Base, _QC(BG_INPUT))
    pal.setColor(role.AlternateBase, _QC(BG_CARD))
    pal.setColor(role.ToolTipBase, _QC(BG_CARD))
    pal.setColor(role.ToolTipText, _QC(FG_PRIMARY))
    pal.setColor(role.Text, _QC(FG_PRIMARY))
    pal.setColor(role.PlaceholderText, _QC(FG_MUTED))
    pal.setColor(role.Button, _QC(BG_BUTTON))
    pal.setColor(role.ButtonText, _QC(FG_PRIMARY))
    pal.setColor(role.BrightText, _QC(FG_PRIMARY))
    pal.setColor(role.Highlight, _QC(BG_BUTTON_CHECKED))
    pal.setColor(role.HighlightedText, _QC(FG_PRIMARY))
    pal.setColor(role.Link, _QC(FG_SECONDARY))
    pal.setColor(role.LinkVisited, _QC(FG_MUTED))
    for grp in (role.Disabled,):
        pal.setColor(grp, role.WindowText, _QC(FG_DISABLED))
        pal.setColor(grp, role.Text, _QC(FG_DISABLED))
        pal.setColor(grp, role.ButtonText, _QC(FG_DISABLED))
    return pal


def palette_pairs() -> Tuple[Tuple[str, str, float], ...]:
    """调色板中需要保证可读的 (前景, 背景, 最低对比度) 组合，供自测核算。

    正文按 WCAG AA 4.5 要求；禁用态属于非必要信息，按 3.0 要求。
    """
    return (
        ("FG_PRIMARY", "BG_WINDOW", 4.5),
        ("FG_PRIMARY", "BG_INPUT", 4.5),
        ("FG_DISABLED", "BG_WINDOW", 3.0),
    )
