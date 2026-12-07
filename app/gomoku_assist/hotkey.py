"""全局热键：pynput 低级键盘监听（WH_KEYBOARD_LL）。

设计要点：
* 用 pynput.keyboard.Listener 监听系统级按键——它内部走 WH_KEYBOARD_LL 低级钩子，
  即使全屏独占游戏在最上层、或本程序完全在后台，也能截获热键（RegisterHotKey 在
  这些场景会失效）。这是参考项目验证过的可靠做法。
* 监听回调在独立线程，匹配到热键即跨线程发 Qt 信号（panel 侧用 QueuedConnection
  派发到主线程，保证 UI 操作在主线程执行）。
* 模块内自带解析（F8 / Ctrl+Alt+F9 / Shift+Q 等），修饰键用 GetAsyncKeyState 判定。
* 非 Windows 或 pynput 不可用时优雅降级（register 返回 False 并给出原因）。
"""

from __future__ import annotations

import ctypes
import threading
from typing import Optional

from PyQt5.QtCore import QObject, pyqtSignal

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008

ERROR_HOTKEY_ALREADY_REGISTERED = 1409
ERROR_INVALID_HOTKEY = 1401

_MOD_ALIASES = {
    "CTRL": MOD_CONTROL,
    "CONTROL": MOD_CONTROL,
    "ALT": MOD_ALT,
    "SHIFT": MOD_SHIFT,
    "WIN": MOD_WIN,
    "META": MOD_WIN,
    "CMD": MOD_WIN,
}

_NAMED_KEYS = {
    "SPACE": 0x20, "TAB": 0x09, "ENTER": 0x0D, "RETURN": 0x0D, "ESC": 0x1B,
    "ESCAPE": 0x1B, "BACKSPACE": 0x08, "INSERT": 0x2D, "DELETE": 0x2E,
    "HOME": 0x24, "END": 0x23, "PAGEUP": 0x21, "PAGEDOWN": 0x22,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28,
    "SUBTRACT": 0x6D, "ADD": 0x6B, "MULTIPLY": 0x6A, "DIVIDE": 0x6F,
    "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD, "\\": 0xDC,
    ";": 0xBA, "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF,
}

VK_CONTROL, VK_SHIFT, VK_MENU = 0x11, 0x10, 0x12
VK_LWIN, VK_RWIN = 0x5B, 0x5C

try:
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    _user32.GetAsyncKeyState.restype = ctypes.c_short
except Exception:  # pragma: no cover - 非 Windows 平台
    _user32 = None


class HotkeyError(ValueError):
    """热键字符串无法解析。"""


def parse_hotkey(spec: str) -> tuple:
    """把 ``"Ctrl+Alt+F9"`` 解析为 ``(mods, vk, 规范化文本)``。

    支持 F1~F24、A~Z、0~9 以及常用命名键；修饰键支持 Ctrl/Alt/Shift/Win。
    """
    raw = (spec or "").strip()
    if not raw:
        raise HotkeyError("热键不能为空")
    parts = [p.strip() for p in raw.replace(" ", "").split("+") if p.strip()]
    if not parts:
        raise HotkeyError("热键格式无效")
    mods = 0
    key = ""
    for part in parts:
        upper = part.upper()
        if upper in _MOD_ALIASES:
            mods |= _MOD_ALIASES[upper]
            continue
        if key:
            raise HotkeyError(f"热键只能有一个主键：{raw}")
        key = upper
    if not key:
        raise HotkeyError("热键缺少主键，例如 F8")

    vk = 0
    if len(key) == 1 and "A" <= key <= "Z":
        vk = ord(key)
    elif len(key) == 1 and "0" <= key <= "9":
        vk = ord(key)
    elif key.startswith("F") and key[1:].isdigit():
        num = int(key[1:])
        if 1 <= num <= 24:
            vk = 0x70 + num - 1
        else:
            raise HotkeyError("功能键只支持 F1~F24")
    elif key in _NAMED_KEYS:
        vk = _NAMED_KEYS[key]
    else:
        raise HotkeyError(f"无法识别的按键：{key}")

    names = [name for name, value in (("Ctrl", MOD_CONTROL), ("Alt", MOD_ALT),
                                      ("Shift", MOD_SHIFT), ("Win", MOD_WIN))
             if mods & value]
    names.append(key)
    return mods, vk, "+".join(names)


def describe_error(code: int) -> str:
    if code == ERROR_HOTKEY_ALREADY_REGISTERED:
        return "热键已被其它程序占用，请换一个（例如 Ctrl+F8）"
    if code == ERROR_INVALID_HOTKEY:
        return "热键无效（Windows 不允许该组合）"
    return f"注册失败（Win32 错误码 {code}）"


def _current_mods() -> int:
    if _user32 is None:
        return 0
    m = 0
    if _user32.GetAsyncKeyState(VK_CONTROL) & 0x8000:
        m |= MOD_CONTROL
    if _user32.GetAsyncKeyState(VK_SHIFT) & 0x8000:
        m |= MOD_SHIFT
    if _user32.GetAsyncKeyState(VK_MENU) & 0x8000:
        m |= MOD_ALT
    if (_user32.GetAsyncKeyState(VK_LWIN) & 0x8000
            or _user32.GetAsyncKeyState(VK_RWIN) & 0x8000):
        m |= MOD_WIN
    return m


def _dbg(msg: str) -> None:
    """热键诊断日志（写到模块同级 hotkey_debug.log），排查后台热键问题用。"""
    try:
        import os
        import time
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hotkey_debug.log")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("%.3f %s\n" % (time.time(), msg))
    except Exception:
        pass


def _key_vk(key) -> Optional[int]:
    """从 pynput 的按键对象提取 Windows 虚拟键码。

    功能键/特殊键是 Key 枚举（key.value.vk）；字符键是 KeyCode（key.vk）。
    """
    try:
        vk = getattr(key, "vk", None)
        if vk is not None:
            return int(vk)
        value = getattr(key, "value", None)
        vk = getattr(value, "vk", None)
        if vk is not None:
            return int(vk)
    except Exception:
        return None
    return None


class _ListenerManager:
    """共享的 pynput 键盘监听器。

    一个 Listener 线程承载所有热键；低级钩子在系统派发按键前回调，全屏游戏在
    最上层或本程序在后台时同样生效。匹配到热键即跨线程发 Qt 信号。
    """

    def __init__(self) -> None:
        self._hotkeys = {}      # id -> (mods, vk, owner)
        self._lock = threading.Lock()
        self._listener = None
        self._failed = False

    def _on_press(self, key) -> None:
        try:
            vk = _key_vk(key)
            if vk is None:
                return
            mods = _current_mods()
            with self._lock:
                items = list(self._hotkeys.values())
            hit = False
            for m, v, owner in items:
                if v == vk and m == mods:
                    hit = True
                    owner.triggered.emit()
            # 逐键诊断：能看到按键是否到达监听器（游戏在最上层时若完全没有 PRESS
            # 行，多半是游戏以管理员权限运行、本程序非管理员 → UIPI 拦截低级钩子）。
            _dbg("PRESS vk=%d mods=%d hit=%s regs=%s"
                 % (vk, mods, hit, [(v, m) for m, v, _o in items]))
        except Exception as exc:
            _dbg("on_press error: %r" % exc)

    def ensure_running(self) -> bool:
        if _user32 is None:
            return False
        if self._listener is not None:
            try:
                if self._listener.running:
                    return True
            except Exception:
                pass
            self._listener = None
        if self._failed:
            return False
        try:
            from pynput import keyboard
            self._listener = keyboard.Listener(on_press=self._on_press)
            self._listener.start()
            self._listener.wait()
            ok = bool(self._listener.running)
            _dbg("pynput listener started running=%s" % ok)
            if not ok:
                self._failed = True
            return ok
        except Exception as exc:
            _dbg("pynput listener failed: %r" % exc)
            self._failed = True
            self._listener = None
            return False

    def add(self, owner, mods: int, vk: int) -> bool:
        ok = self.ensure_running()
        if not ok:
            return False
        with self._lock:
            self._hotkeys[owner._id] = (mods, vk, owner)
        return True

    def remove(self, owner) -> None:
        with self._lock:
            self._hotkeys.pop(owner._id, None)


_MANAGER = _ListenerManager()


class GlobalHotkey(QObject):
    """单个全局热键。``triggered`` 在 pynput 监听器截获匹配按键时发出。

    经共享 pynput 低级键盘监听实现：全屏独占游戏在最上层、或本程序在后台时
    同样生效（RegisterHotKey 在这些场景会失效）。信号跨线程经 Qt 队列派发到主线程。
    """

    triggered = pyqtSignal()

    _NEXT_ID = 0xB700

    def __init__(self, spec: str = "F8", parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.error = ""
        self.registered = False
        self._id = GlobalHotkey._NEXT_ID
        GlobalHotkey._NEXT_ID += 1

    # ------------------------------------------------------------------ 注册
    def register(self, spec: Optional[str] = None, hwnd: Optional[int] = None) -> bool:
        self.unregister()
        if _user32 is None:
            self.error = "当前系统不支持全局热键（仅 Windows）"
            return False
        try:
            mods, vk, normalized = parse_hotkey(spec if spec is not None else self.spec)
        except HotkeyError as exc:
            self.error = str(exc)
            return False
        self.spec = normalized
        ok = _MANAGER.add(self, mods, vk)
        self.registered = ok
        if not ok:
            self.error = "键盘监听启动失败（请确认已安装 pynput，或被安全软件拦截）"
        else:
            self.error = ""
        return ok

    def unregister(self) -> None:
        _MANAGER.remove(self)
        self.registered = False