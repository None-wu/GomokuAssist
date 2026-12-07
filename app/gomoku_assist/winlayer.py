"""Win32 原生层：置顶保活、无焦点点击穿透样式、显示器物理矩形。

设计要点：
* 只用 ``ctypes`` 调 user32，不额外依赖 pywin32，打包体积和兼容性都更稳；
* 所有函数都做异常兜底，非 Windows 或调用失败时返回中性值，绝不抛出，
  避免提示浮窗把主程序拖崩；
* 显示器矩形一律是 **物理像素**（进程为 PER_MONITOR_AWARE，与截图坐标系一致），
  供 overlay 层把识别坐标系换算成 Qt 逻辑坐标系。
"""

from __future__ import annotations

import ctypes
import ctypes.util
from typing import List, Optional, Tuple

IS_WINDOWS = hasattr(ctypes, "windll")

HWND_TOPMOST = -1
HWND_NOTOPMOST = -2

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
SWP_NOOWNERZORDER = 0x0200
SWP_NOSENDCHANGING = 0x0400

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008

MONITORINFOF_PRIMARY = 0x00000001
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

_user32 = ctypes.WinDLL("user32", use_last_error=True) if IS_WINDOWS else None


def _lparam_signed(value: int) -> int:
    """GWLP 类数值在 64 位下需要按有符号解释。"""
    return ctypes.c_long(value).value


if IS_WINDOWS:  # pragma: no branch - 运行时判定
    from ctypes import wintypes

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    _MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
        ctypes.POINTER(wintypes.RECT), wintypes.LPARAM,
    )

    _user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_uint]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.GetWindowLongW.restype = ctypes.c_long
    _user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    _user32.SetWindowLongW.restype = ctypes.c_long
    _user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.c_void_p,
                                            _MONITORENUMPROC, wintypes.LPARAM]
    _user32.EnumDisplayMonitors.restype = wintypes.BOOL
    _user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR,
                                        ctypes.POINTER(_MONITORINFOEXW)]
    _user32.GetMonitorInfoW.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL


# ---------------------------------------------------------------- 鼠标光标
def get_cursor_pos() -> Optional[Tuple[int, int]]:
    """返回系统光标的全屏物理像素坐标 (x, y)；非 Windows/失败时返回 None。

    进程为 PER_MONITOR_AWARE，GetCursorPos 口径与显示器物理矩形、WGC 帧一致，
    供识别层排除"光标悬停在棋盘交点上被误读成白子"的幻影。
    """
    if not IS_WINDOWS or _user32 is None:
        return None
    try:
        pt = wintypes.POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
    except Exception:
        pass
    return None


# --------------------------------------------------------------------- DPI
def set_per_monitor_aware() -> bool:
    """设置 PER_MONITOR_AWARE_V2，保证物理像素口径统一（原生脚本自测时用）。"""
    if not IS_WINDOWS:
        return False
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return True
    except Exception:
        pass
    try:
        return bool(_user32.SetProcessDPIAware())
    except Exception:
        return False


# ---------------------------------------------------------------- 置顶保活
def assert_topmost(hwnd: int) -> bool:
    """重申 HWND_TOPMOST 层级（moveTop 语义），并顺带恢复被隐藏的窗口。

    ``SWP_NOACTIVATE`` 保证不抢焦点，``SWP_SHOWWINDOW`` 让被全屏游戏
    顺手 hide 掉的浮窗重新可见。
    """
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        ok = _user32.SetWindowPos(
            hwnd, HWND_TOPMOST, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW
            | SWP_NOOWNERZORDER | SWP_NOSENDCHANGING,
        )
        return bool(ok)
    except Exception:
        return False


def make_overlay_window(hwnd: int, click_through: bool = True) -> bool:
    """补强扩展样式：不激活、工具窗口、必要时鼠标穿透。"""
    if not IS_WINDOWS or not hwnd:
        return False
    try:
        style = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        new_style = style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if click_through:
            new_style |= WS_EX_TRANSPARENT
        else:
            # 可点击窗口（如 HUD 按钮）：必须显式清除鼠标穿透位，
            # 否则即便去掉 Qt 的输入穿透标志，原生层残留的 WS_EX_TRANSPARENT
            # 仍会让点击穿过窗口落到游戏上（看得见按钮却点不动）。
            new_style &= ~WS_EX_TRANSPARENT
        if new_style == style:
            return True
        _user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
        _user32.SetWindowPos(
            hwnd, 0, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED
            | SWP_NOOWNERZORDER,
        )
        return True
    except Exception:
        return False


def ex_style(hwnd: int) -> int:
    if not IS_WINDOWS or not hwnd:
        return 0
    try:
        return int(_user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
    except Exception:
        return 0


def is_topmost(hwnd: int) -> bool:
    return bool(ex_style(hwnd) & WS_EX_TOPMOST)


def window_rect(hwnd: int) -> Optional[Tuple[int, int, int, int]]:
    """窗口物理像素矩形 (left, top, right, bottom)。"""
    if not IS_WINDOWS or not hwnd:
        return None
    try:
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except Exception:
        return None


# ------------------------------------------------------------ 显示器枚举
def list_monitors() -> List[dict]:
    """枚举显示器，返回物理像素矩形与设备名（与 QScreen.name() 同名）。"""
    if not IS_WINDOWS:
        return []
    out: List[dict] = []

    def _callback(hmon, hdc, lprect, lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if _user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            out.append({
                "name": str(info.szDevice),
                "left": int(info.rcMonitor.left),
                "top": int(info.rcMonitor.top),
                "right": int(info.rcMonitor.right),
                "bottom": int(info.rcMonitor.bottom),
                "primary": bool(info.dwFlags & MONITORINFOF_PRIMARY),
                "work": (int(info.rcWork.left), int(info.rcWork.top),
                         int(info.rcWork.right), int(info.rcWork.bottom)),
            })
        return True

    try:
        _user32.EnumDisplayMonitors(None, None, _MONITORENUMPROC(_callback), 0)
    except Exception:
        return out
    return out


def monitor_phys_rect(screen_name: str = "") -> Optional[Tuple[int, int, int, int]]:
    """按设备名取显示器物理矩形；名称不匹配时退回主屏。"""
    monitors = list_monitors()
    if not monitors:
        return None
    for mon in monitors:
        if screen_name and mon["name"].lower() == screen_name.lower():
            return (mon["left"], mon["top"], mon["right"], mon["bottom"])
    for mon in monitors:
        if mon["primary"]:
            return (mon["left"], mon["top"], mon["right"], mon["bottom"])
    return (monitors[0]["left"], monitors[0]["top"],
            monitors[0]["right"], monitors[0]["bottom"])


def virtual_desktop_rect() -> Optional[Tuple[int, int, int, int]]:
    """整个虚拟桌面的物理像素矩形（多屏并集）。"""
    if not IS_WINDOWS:
        return None
    try:
        x = _user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        y = _user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        w = _user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
        h = _user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
        if w <= 0 or h <= 0:
            return None
        return (x, y, x + w, y + h)
    except Exception:
        return None
