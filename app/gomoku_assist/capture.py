"""屏幕采集源。

设计要点：
* 全程内存取帧，不落盘、不 hook 游戏进程；
* WGC（Windows Graphics Capture）为主路径，属于系统级桌面合成 API，游戏侧无法感知；
* 采集与控制解耦：后台线程只维护"最新一帧"，主循环按需取用。

所有 ``grab()`` 返回 BGR 通道顺序的 ``numpy.ndarray``（与 OpenCV 一致）。
"""

from __future__ import annotations

import os
import threading
import time
from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


class FrameSource:
    """采集源接口。实现类需提供 start / stop / grab。"""

    kind = "base"

    def __init__(self) -> None:
        self._latest: Optional[np.ndarray] = None
        self._stamp = 0.0
        self._count = 0
        self._lock = threading.Lock()
        self._running = False
        self.last_error = ""

    # ------------------------------------------------------------------ 公共
    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        self._running = False

    def grab(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest

    def grab_with_stamp(self) -> tuple:
        with self._lock:
            return self._latest, self._stamp

    @property
    def frame_count(self) -> int:
        return self._count

    @property
    def running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ 内部
    def _publish(self, bgr: np.ndarray) -> None:
        with self._lock:
            self._latest = bgr
            self._stamp = time.time()
            self._count += 1


class WGCSource(FrameSource):
    """Windows Graphics Capture。可抓整块显示器，也可抓单个窗口。"""

    kind = "wgc"

    def __init__(self, monitor_index: int = 1, window_name: Optional[str] = None,
                 window_hwnd: Optional[int] = None, min_interval_ms: int = 60) -> None:
        super().__init__()
        self.monitor_index = monitor_index  # WGC 显示器索引从 1 开始
        self.window_name = window_name or None
        self.window_hwnd = window_hwnd or None
        self.min_interval_ms = min_interval_ms
        self._capture = None
        self._control = None

    def start(self) -> None:
        from windows_capture import WindowsCapture

        kwargs = dict(
            cursor_capture=False,
            draw_border=False,
            secondary_window=False,
            minimum_update_interval=self.min_interval_ms,
            dirty_region=False,
        )
        if self.window_hwnd:
            kwargs["window_hwnd"] = int(self.window_hwnd)
        elif self.window_name:
            kwargs["window_name"] = self.window_name
        else:
            kwargs["monitor_index"] = int(self.monitor_index)

        cap = WindowsCapture(**kwargs)

        @cap.event
        def on_frame_arrived(frame, control):  # noqa: N802
            self._control = control
            try:
                raw = frame.frame_buffer
                arr = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw
                h, w = frame.height, frame.width
                arr = arr.reshape((h, w, 4)) if arr.size == h * w * 4 else arr.reshape((h, w, -1))
                self._publish(np.ascontiguousarray(arr[:, :, :3]))
            except Exception as exc:  # pragma: no cover
                self.last_error = f"帧解析失败: {exc}"

        @cap.event
        def on_closed():  # noqa: N802
            self._running = False

        self._capture = cap
        self._running = True
        try:
            cap.start_free_threaded()
        except Exception as exc:
            self._running = False
            self.last_error = f"WGC 启动失败: {exc}"
            raise

    def stop(self) -> None:
        self._running = False
        ctl = self._control
        self._control = None
        if ctl is not None:
            try:
                ctl.stop()
            except Exception:
                pass


class DXGISource(FrameSource):
    """Desktop Duplication 备用路径。"""

    kind = "dxgi"

    def __init__(self, monitor_index: int = 0) -> None:
        super().__init__()
        self.monitor_index = monitor_index  # DXGI 显示器索引从 0 开始
        self._session = None

    def start(self) -> None:
        from windows_capture import DxgiDuplicationSession

        self._session = DxgiDuplicationSession(monitor_index=int(self.monitor_index))
        self._running = True

    def grab(self) -> Optional[np.ndarray]:
        session = self._session
        if session is None:
            return None
        try:
            frame = session.acquire_frame() if hasattr(session, "acquire_frame") else None
            if frame is None:
                return super().grab()
            arr = frame.frame_buffer
            arr = np.frombuffer(arr, dtype=np.uint8) if not isinstance(arr, np.ndarray) else arr
            h, w = frame.height, frame.width
            arr = arr.reshape((h, w, 4))
            bgr = np.ascontiguousarray(arr[:, :, :3])
            self._publish(bgr)
            return bgr
        except Exception as exc:  # pragma: no cover
            self.last_error = f"DXGI 抓帧失败: {exc}"
            return super().grab()

    def stop(self) -> None:
        self._running = False
        self._session = None


class StaticImageSource(FrameSource):
    """静态图片源，供无游戏环境下调试标定与识别。"""

    kind = "static"

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def start(self) -> None:
        if cv2 is None:
            raise RuntimeError("缺少 opencv-python")
        img = cv2.imread(self.path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"无法读取图片: {self.path}")
        self._publish(img)
        self._running = True

    def grab(self) -> Optional[np.ndarray]:
        return super().grab()


def save_debug_frame(bgr: np.ndarray, path: str) -> bool:
    if cv2 is None or bgr is None:
        return False
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return bool(cv2.imwrite(path, bgr))
    except Exception:
        return False
