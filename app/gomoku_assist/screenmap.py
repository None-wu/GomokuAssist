"""采集帧坐标 <-> 全屏物理像素坐标换算。

采集链路里所有坐标（标定四角、``grid_to_screen`` 结果）都是"帧内像素"：
* WGC 抓整块显示器时，帧原点 = 该显示器物理矩形的左上角；
* 静态截图调试时，帧原点没有真实屏幕位置，退化为显示器 0 的原点。

提示浮窗工作在"全屏物理像素"坐标系里（Win32 置顶窗口 + 物理矩形），
所以必须把帧内坐标加上帧原点偏移。多显示器 + 不同缩放比例下，
这一步是提示点能否对准的唯一依据，逻辑必须集中在这里，避免各处重复推导。
"""

from __future__ import annotations

from typing import Optional, Tuple

from . import winlayer

Origin = Tuple[int, int]


def monitors() -> list:
    """当前显示器列表（物理像素矩形），失败时返回空列表。"""
    try:
        return list(winlayer.list_monitors() or [])
    except Exception:
        return []


def _index_candidates(monitor_index: int) -> int:
    # WGC / 界面上的"显示器序号"从 1 开始，这里统一换算成 0-based
    try:
        idx = int(monitor_index)
    except Exception:
        idx = 1
    return max(0, idx - 1)


def frame_origin(shape, monitor_index: int = 1) -> Origin:
    """根据帧尺寸推断该帧对应显示器的物理原点。

    优先用"帧宽高 == 显示器物理宽高"精确匹配（WGC 帧就是显示器物理像素），
    唯一命中时直接采用；多个同尺寸显示器或尺寸不匹配时，退回界面上的
    显示器序号；再无从信息则取第一块显示器。
    """
    h = int(shape[0]) if shape is not None and len(shape) >= 2 else 0
    w = int(shape[1]) if shape is not None and len(shape) >= 2 else 0
    mons = monitors()
    if not mons:
        return (0, 0)

    def rect(m) -> Tuple[int, int, int, int]:
        return (int(m.get("left", 0)), int(m.get("top", 0)),
                int(m.get("right", 0)), int(m.get("bottom", 0)))

    if w > 0 and h > 0:
        exact = [m for m in mons if (rect(m)[2] - rect(m)[0]) == w
                 and (rect(m)[3] - rect(m)[1]) == h]
        if len(exact) == 1:
            r = rect(exact[0])
            return (r[0], r[1])
        if exact:
            pick = exact[_index_candidates(monitor_index) % len(exact)]
            r = rect(pick)
            return (r[0], r[1])

    idx = _index_candidates(monitor_index)
    pick = mons[idx] if 0 <= idx < len(mons) else mons[0]
    r = rect(pick)
    return (r[0], r[1])


def to_global(point, origin: Origin) -> Tuple[int, int]:
    """帧内像素 -> 全屏物理像素。"""
    ox, oy = int(origin[0]), int(origin[1])
    return (int(round(float(point[0]))) + ox, int(round(float(point[1]))) + oy)


def to_frame(point, origin: Origin, scale: float = 1.0) -> Tuple[float, float]:
    """全屏物理像素 -> 帧内像素（``to_global`` 的逆，供光标位置反算）。

    WGC/DXGI 整屏帧 scale=1；静态截图按 ``frame_scale`` 缩小。
    """
    ox, oy = int(origin[0]), int(origin[1])
    s = float(scale) if scale and scale > 0 else 1.0
    return ((float(point[0]) - ox) / s, (float(point[1]) - oy) / s)


def frame_scale(shape, origin: Origin) -> float:
    """帧像素 -> 物理像素的缩放系数。

    WGC 帧本身就是显示器物理像素，系数为 1；静态截图（手机截图、窗口截图）
    尺寸通常大于显示器，需要等比放大提示图形才能和画面里的棋盘对齐。
    """
    if shape is None or len(shape) < 2:
        return 1.0
    w = int(shape[1])
    if w <= 0:
        return 1.0
    for m in monitors():
        try:
            if int(m.get("left", 0)) == int(origin[0]) and int(m.get("top", 0)) == int(origin[1]):
                mw = int(m.get("right", 0)) - int(m.get("left", 0))
                if mw > 0:
                    return mw / float(w)
        except Exception:
            continue
    return 1.0


def source_origin(source, frame, monitor_index: int = 1) -> Origin:
    """按采集源类型给出帧原点偏移。"""
    kind = getattr(source, "kind", "") if source is not None else ""
    if frame is None:
        return (0, 0)
    if kind == "static":
        # 静态截图可能来自手机/窗口截图，尺寸一般与显示器物理尺寸不同，
        # 若仍能精确匹配显示器（整屏截图），沿用它才有意义。
        mons = monitors()
        h, w = int(frame.shape[0]), int(frame.shape[1])
        for m in mons:
            if (int(m.get("right", 0)) - int(m.get("left", 0))) == w and \
               (int(m.get("bottom", 0)) - int(m.get("top", 0))) == h:
                return (int(m.get("left", 0)), int(m.get("top", 0)))
        return (0, 0)
    if kind in ("wgc", "dxgi"):
        idx = getattr(source, "monitor_index", monitor_index)
        if kind == "dxgi":
            try:
                idx = int(idx) + 1  # DXGI 索引 0-based，界面口径 1-based
            except Exception:
                idx = monitor_index
        return frame_origin(frame.shape, idx)
    return frame_origin(frame.shape, monitor_index)


def monitor_for_point(px: float, py: float) -> Optional[dict]:
    """返回包含指定物理坐标的显示器信息。"""
    for m in monitors():
        try:
            if (int(m.get("left", 0)) <= px < int(m.get("right", 0))
                    and int(m.get("top", 0)) <= py < int(m.get("bottom", 0))):
                return m
        except Exception:
            continue
    return None
