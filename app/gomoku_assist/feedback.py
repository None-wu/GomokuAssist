"""新建议提示音：短促、非阻塞、可重入安全。

* 优先用 ``winsound.PlaySound`` 播系统提示音别名（windowed 程序无控制台也能响）；
* 别名不可用时退回 ``MessageBeep``，再不行才用同步 Beep 的频率组合；
* 全程在后台线程执行，并有最小间隔去抖，避免连续帧里短时间狂响。
"""

from __future__ import annotations

import threading
import time
from typing import Optional

try:
    import winsound
except Exception:  # pragma: no cover - 非 Windows
    winsound = None  # type: ignore

_LOCK = threading.Lock()
_LAST_AT = 0.0
MIN_GAP_S = 0.35
_ALIAS = "SystemNotification"


def _play_once() -> None:
    if winsound is None:
        return
    flags = getattr(winsound, "SND_ALIAS", 0x00010000) | getattr(winsound, "SND_ASYNC", 0x00000001)
    try:
        winsound.PlaySound(_ALIAS, flags)
        return
    except Exception:
        pass
    try:
        winsound.MessageBeep(getattr(winsound, "MB_ICONASTERISK", 0x00000040))
        return
    except Exception:
        pass
    try:
        winsound.Beep(1180, 55)
        time.sleep(0.03)
        winsound.Beep(1560, 45)
    except Exception:
        pass


def play_alert(force: bool = False) -> bool:
    """提示音已移除：始终静音，直接返回 False（保留接口兼容旧调用）。"""
    return False


def available() -> bool:
    return winsound is not None


def last_played_at() -> Optional[float]:
    return _LAST_AT or None
