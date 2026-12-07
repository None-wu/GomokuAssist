"""崩溃兜底：把未捕获异常与原生崩溃落盘，避免 PyQt5 直接 abort 掉整个进程。

PyQt5 自 v5.5 起，事件循环（槽函数、paintEvent、定时器回调等）中未被捕获的
Python 异常会走到 Qt 的 qFatal()，最终 __fastfail(7) 直接结束进程：
    Windows 事件日志表现为 GomokuAssist.exe / Qt5Core.dll / 0xc0000409（BEX64）。
windowed 打包没有控制台，traceback 无处可去，所以看起来就是"莫名闪退"。

这里做三件事：
1. 安装自定义 sys.excepthook —— 写入 error.log 并返回，PyQt 不再 abort；
2. faulthandler 写 crash.log（C 层真崩溃时的线程栈）；
3. threading.excepthook —— 后台线程异常同样落盘。
"""

from __future__ import annotations

import datetime
import faulthandler
import os
import sys
import threading
import traceback
from typing import Optional

_MAX_LOG_BYTES = 512 * 1024
_crash_file = None


def _append(path: str, text: str) -> None:
    try:
        if os.path.exists(path) and os.path.getsize(path) > _MAX_LOG_BYTES:
            os.replace(path, path + ".1")
    except Exception:
        pass
    try:
        with open(path, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(text)
            fh.flush()
    except Exception:
        pass


def _stamp(kind: str, where: str = "") -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    head = f"\n===== {now} [{kind}]"
    if where:
        head += f" thread={where}"
    return head + " =====\n"


def install(log_dir: Optional[str] = None) -> None:
    """安装崩溃兜底，返回前即生效。可重复调用。"""
    if log_dir is None:
        if getattr(sys, "frozen", False):
            log_dir = os.path.dirname(os.path.abspath(sys.executable))
        else:
            log_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    error_path = os.path.join(log_dir, "error.log")
    crash_path = os.path.join(log_dir, "crash.log")

    # 1) C 层崩溃栈（只在真崩溃时输出）
    global _crash_file
    if _crash_file is None:
        try:
            _crash_file = open(crash_path, "a", encoding="utf-8", errors="replace")
            faulthandler.enable(file=_crash_file, all_threads=True)
        except Exception:
            _crash_file = None

    # 2) 事件循环里的 Python 异常：落盘但不终止进程
    def _hook(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        _append(error_path, _stamp("uncaught") + text)
        try:
            if sys.__stderr__ is not None:
                sys.__stderr__.write(text)
                sys.__stderr__.flush()
        except Exception:
            pass

    sys.excepthook = _hook

    # 3) 后台线程异常
    if hasattr(threading, "excepthook"):
        def _thread_hook(args) -> None:
            name = args.thread.name if args.thread is not None else "?"
            text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            _append(error_path, _stamp("thread", name) + text)

        threading.excepthook = _thread_hook
