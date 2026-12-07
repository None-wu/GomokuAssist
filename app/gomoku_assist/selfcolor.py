"""我方执子颜色自动识别。

游戏左侧玩家栏在每个玩家块上方画一个实心圆形棋子图标：白色实心圆=执白、
黑色实心圆=执黑。这里按"框选该图标矩形 -> 取中心区亮度 -> 判黑/白 -> 多帧防抖"
的流水线给出稳定的我方颜色，供 controller 覆盖 self_color。

设计要点：
* 只依赖 numpy / cv2，不依赖 GUI，便于 selftest 用合成图直接验证；
* 采样取矩形中心区域（图标为实心圆，紧贴框边的是背景），并对亮度做 15%~85%
  分位裁剪，避免抗锯齿边缘与高光影响；
* 亮度落在灰带（既不够白也不够黑）时给低置信度，由调用方回落到手动设置。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .board import BLACK, WHITE

# 空心/深色背景常落在 30~70，白圆常落在 200~255，这里留出宽灰带做低置信度
WHITE_THRESHOLD = 150.0     # 平均亮度 >= 该值判白
BLACK_THRESHOLD = 90.0      # 平均亮度 <= 该值判黑
MIN_CONFIDENCE = 0.55       # 低于该置信度视为不可用（回落手动）
MIN_SIDE = 6                # 采样矩形最小边长（帧内像素）
# 采样时向内收缩的比例：图标圆形之外的一圈背景会把黑圆拉得更黑、把白圆拉灰
INSET_RATIO = 0.12
# 判黑白时只取中心这一块（占内缩后宽高的比例），进一步避开圆形边缘
CENTER_RATIO = 0.76
TRIM_PERCENTILE = 15.0
# 分位判色：白图标中心块中位数也必须够亮，黑图标中位数也必须够暗。
# 均值会被边缘/半透明遮罩拉进灰带，而像素分布的集中趋势不会撒谎；
# 用中位数而非 p25/p75，是为了容忍高光与阴影只污染分布尾部的情况。
WHITE_MEDIAN_FLOOR = 130.0  # 分位路线判白：中位数至少达到该值
BLACK_MEDIAN_CEIL = 70.0    # 分位路线判黑：中位数至多不超过该值
# 色度守卫：黑白棋子是无彩色的（R/G/B 接近），色偏大说明采到的是彩色
# 背景/头像而非棋子图标，禁止据此判白（彩色亮背景最易误判成白圆）
CHROMA_MAX = 30.0

# ---- 自动定位：在左侧玩家栏 ROI 内寻找"实心圆形棋子图标" ----
# 半径按整帧短边比例给范围（截图 2500×1400 时图标半径约 22px）
ICON_MIN_RADIUS_RATIO = 0.008
ICON_MAX_RADIUS_RATIO = 0.055
# 圆内实心度下限：棋盘/头像里的环状、线状圆形特征内部不均匀，据此过滤
ICON_MIN_FILL = 0.55
# 两个候选图标的圆心最小间距（按整帧短边比例），用于去掉同一个圆的重复检出
ICON_MIN_SEPARATION_RATIO = 0.02
# 默认 ROI：左侧玩家栏约占画面宽度 26%
DEFAULT_ROI_WIDTH_RATIO = 0.26


@dataclass
class ProbeReading:
    """单帧采样读数。"""

    color: int = 0                  # BLACK / WHITE / 0（未判定）
    brightness: float = 0.0         # 判色所用的平均亮度（0~255）
    confidence: float = 0.0         # 0~1
    ok: bool = False                # 本帧读数是否可用
    note: str = ""                  # 失败原因/补充说明
    p25: float = 0.0                # 采样块亮度 25 分位（诊断用）
    p75: float = 0.0                # 采样块亮度 75 分位（诊断用）
    chroma: float = 0.0             # 采样块平均色偏 max(R,G,B)-min(R,G,B)


def normalize_rect(rect: Optional[Sequence]) -> Tuple[int, int, int, int]:
    """把 (x, y, w, h) 或 左上/右下 两点形式统一成 (x, y, w, h) 整数元组。"""
    if not rect:
        return ()
    try:
        vals = [int(round(float(v))) for v in rect]
    except (TypeError, ValueError):
        return ()
    if len(vals) == 4:
        x0, y0, a, b = vals
        # 兼容"第二点也是坐标"的写法：宽高小于等于 0 时按两点矩形处理
        if a <= 0 or b <= 0:
            x1, y1 = a, b
            x0, x1 = min(x0, x1), max(x0, x1)
            y0, y1 = min(y0, y1), max(y0, y1)
            return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))
        return (x0, y0, a, b)
    return ()


def clamp_rect(rect: Sequence, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """把矩形裁剪到帧范围内（shape 为 (rows, cols)）。"""
    x, y, w, h = normalize_rect(rect) or (0, 0, 0, 0)
    rows, cols = int(shape[0]), int(shape[1])
    x0 = max(0, min(x, cols))
    y0 = max(0, min(y, rows))
    x1 = max(x0, min(x + w, cols))
    y1 = max(y0, min(y + h, rows))
    return (x0, y0, x1 - x0, y1 - y0)


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _body_brightness(patch: np.ndarray) -> float:
    """取裁剪后的分位均值，抑制高光/抗锯齿边缘。"""
    flat = patch.reshape(-1).astype(np.float32)
    if flat.size == 0:
        return 0.0
    lo = float(np.percentile(flat, TRIM_PERCENTILE))
    hi = float(np.percentile(flat, 100.0 - TRIM_PERCENTILE))
    keep = flat[(flat >= lo) & (flat <= hi)]
    if keep.size == 0:
        keep = flat
    return float(keep.mean())


def _patch_chroma(color_patch: Optional[np.ndarray]) -> float:
    """采样块平均色偏：每像素 max(R,G,B)-min(R,G,B) 再取均值（灰图返回 0）。

    黑白棋子图标是无彩色的，色偏接近 0；彩色背景/头像色偏明显。
    """
    if color_patch is None or color_patch.ndim != 3 or color_patch.shape[2] < 3:
        return 0.0
    arr = color_patch.reshape(-1, color_patch.shape[2])[:, :3].astype(np.float32)
    if arr.size == 0:
        return 0.0
    return float((arr.max(axis=1) - arr.min(axis=1)).mean())


def judge_frame(frame: Optional[np.ndarray], rect: Sequence) -> ProbeReading:
    """按采样矩形判定棋子图标是黑还是白。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
        return ProbeReading(note="无画面")
    gray = _gray(frame)
    shape = (gray.shape[0], gray.shape[1])
    x, y, w, h = clamp_rect(rect, shape)
    if w < MIN_SIDE or h < MIN_SIDE:
        return ProbeReading(note="采样框无效或过小（先框选棋子图标）")

    inset_x = int(round(w * INSET_RATIO))
    inset_y = int(round(h * INSET_RATIO))
    ix0, iy0 = x + inset_x, y + inset_y
    iw, ih = w - inset_x * 2, h - inset_y * 2
    if iw < MIN_SIDE or ih < MIN_SIDE:
        ix0, iy0, iw, ih = x, y, w, h
    # 只取中心块，避开圆形图标的边缘与框内背景
    cw = max(MIN_SIDE, int(round(iw * CENTER_RATIO)))
    ch = max(MIN_SIDE, int(round(ih * CENTER_RATIO)))
    cx = ix0 + (iw - cw) // 2
    cy = iy0 + (ih - ch) // 2
    patch = gray[cy:cy + ch, cx:cx + cw]
    if patch.size == 0:
        return ProbeReading(note="采样框超出画面")

    brightness = _body_brightness(patch)
    spread = float(patch.std())
    flat = patch.reshape(-1).astype(np.float32)
    p25 = float(np.percentile(flat, 25.0))
    median = float(np.percentile(flat, 50.0))
    p75 = float(np.percentile(flat, 75.0))
    # 色度守卫只针对判白：与采样块同区域的彩色通道算色偏
    color_patch = None
    if frame.ndim == 3 and frame.shape[2] >= 3:
        color_patch = frame[cy:cy + ch, cx:cx + cw]
    chroma = _patch_chroma(color_patch)
    chroma_ok = chroma <= CHROMA_MAX

    def _read(color: int, conf: float, note: str) -> ProbeReading:
        conf = round(min(1.0, max(0.0, conf)), 3)
        return ProbeReading(color=color, brightness=brightness, confidence=conf,
                            ok=(conf >= MIN_CONFIDENCE and color != 0), note=note,
                            p25=round(p25, 1), p75=round(p75, 1),
                            chroma=round(chroma, 1))

    # 绝对亮度路线（原逻辑）：均值够亮/够暗直接判，但判白需过色度守卫
    if brightness >= WHITE_THRESHOLD:
        if not chroma_ok:
            return _read(0, 0.1, f"采样块色偏 {chroma:.0f} 过大，疑似彩色背景而非白圆")
        conf = min(1.0, 0.55 + (brightness - WHITE_THRESHOLD) / 105.0 * 0.45)
        return _read(WHITE, conf, "白圆图标")
    if brightness <= BLACK_THRESHOLD:
        return _read(BLACK, min(1.0, 0.55 + (BLACK_THRESHOLD - brightness) / 90.0 * 0.45),
                     "黑圆图标")
    # 分位路线：均值被遮罩/边缘拉进灰带时，看像素分布的集中趋势。
    # 白图标哪怕被整体压暗，中位数依然明显偏亮；黑图标同理。
    if median >= WHITE_MEDIAN_FLOOR and brightness >= 100.0:
        if not chroma_ok:
            return _read(0, 0.1, f"采样块色偏 {chroma:.0f} 过大，疑似彩色背景而非白圆")
        conf = 0.62 + 0.33 * min(1.0, (median - WHITE_MEDIAN_FLOOR)
                                 / max(1.0, 180.0 - WHITE_MEDIAN_FLOOR))
        return _read(WHITE, conf, "白圆图标（均值偏灰，按像素分布判白）")
    if median <= BLACK_MEDIAN_CEIL and brightness <= 110.0:
        conf = 0.62 + 0.33 * min(1.0, (BLACK_MEDIAN_CEIL - median) / BLACK_MEDIAN_CEIL)
        return _read(BLACK, conf, "黑圆图标（均值偏灰，按像素分布判黑）")
    # 灰带：既不够白也不够黑，交回调用方回落手动设置
    conf = max(0.0, 0.5 - abs(brightness - 120.0) / 60.0)
    if spread < 3.0:
        conf = min(conf, 0.2)
    return _read(0, conf, "亮度落在灰带，无法区分黑白")


class ColorDebouncer:
    """多帧防抖：连续 need 帧判定一致才切换，单帧异常不改变结论。"""

    def __init__(self, need: int = 3, min_conf: float = MIN_CONFIDENCE) -> None:
        self.need = max(1, int(need))
        self.min_conf = float(min_conf)
        self.candidate = 0
        self.streak = 0
        self.stable = 0
        self.fail_streak = 0

    def reset(self) -> None:
        self.candidate = 0
        self.streak = 0
        self.stable = 0
        self.fail_streak = 0

    def usable(self, reading: ProbeReading) -> bool:
        return bool(reading.ok and reading.color in (BLACK, WHITE)
                    and reading.confidence >= self.min_conf)

    def push(self, reading: ProbeReading) -> int:
        """喂入一帧读数，返回当前稳定颜色（0=尚未确定）。"""
        if not self.usable(reading):
            self.candidate = 0
            self.streak = 0
            self.fail_streak += 1
            return self.stable
        if reading.color == self.candidate:
            self.streak += 1
        else:
            self.candidate = int(reading.color)
            self.streak = 1
        self.fail_streak = 0
        if self.candidate and self.streak >= self.need:
            self.stable = int(self.candidate)
        return self.stable


# ---------------------------------------------------------------- 自动定位图标
@dataclass
class IconHit:
    """一个候选棋子图标（实心圆）。"""

    rect: Tuple[int, int, int, int] = ()   # 图标外接框 (x, y, w, h)
    color: int = 0                         # BLACK / WHITE / 0
    brightness: float = 0.0
    confidence: float = 0.0
    fill: float = 0.0                      # 实心度 0~1
    cx: int = 0
    cy: int = 0
    radius: int = 0

    def as_dict(self) -> dict:
        return {"rect": tuple(self.rect), "color": int(self.color),
                "brightness": round(float(self.brightness), 1),
                "confidence": round(float(self.confidence), 3),
                "fill": round(float(self.fill), 3),
                "cx": int(self.cx), "cy": int(self.cy), "radius": int(self.radius)}


def default_roi(shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """默认左侧玩家栏 ROI（按画面尺寸推算，未标定时使用）。"""
    rows, cols = int(shape[0]), int(shape[1])
    w = max(40, int(round(cols * DEFAULT_ROI_WIDTH_RATIO)))
    return (0, 0, min(cols, w), rows)


def _circle_fill(gray: np.ndarray, cx: int, cy: int, r: int) -> float:
    """实心度：圆盘内亮度与圆心区域均值的平均绝对偏差越小越"实心"。

    实心棋子（纯白/纯黑）内部均匀 → 接近 1；空心环、头像、按钮描边等
    内部与边缘亮度差异大 → 明显偏低，据此把非棋子圆形特征过滤掉。
    """
    rows, cols = gray.shape[:2]
    x0, x1 = max(0, cx - r), min(cols, cx + r + 1)
    y0, y1 = max(0, cy - r), min(rows, cy + r + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= float(r * r)
    inner = (xx - cx) ** 2 + (yy - cy) ** 2 <= float((r * 0.55) ** 2)
    if int(disk.sum()) < 8 or int(inner.sum()) < 4:
        return 0.0
    mu = float(patch[inner].mean())
    mad = float(np.abs(patch[disk] - mu).mean())
    return float(max(0.0, min(1.0, 1.0 - mad / 48.0)))


def _blob_icons(gray: np.ndarray, roi: Tuple[int, int, int, int],
                rmin: int, rmax: int) -> list:
    """斑块路线：顶帽/黑帽突出局部亮斑与暗斑，补霍夫圆漏检。

    深色底上的黑色棋子图标与背景亮度差很小（实测仅十几级），全局 Otsu
    会被同屏的白色图标带偏而分不出来；顶帽/黑帽只看"比周围亮/暗的小块"，
    与画面整体亮度无关，因此亮圆与暗圆都能稳定分离。
    """
    rx, ry, rw, rh = roi
    sub = gray[ry:ry + rh, rx:rx + rw]
    if sub.size < 32:
        return []
    rows, cols = gray.shape[:2]
    ksize = max(3, 2 * int(rmax) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    out: list = []
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        try:
            resp = cv2.morphologyEx(sub, int(op), kernel)
        except cv2.error:
            continue
        peak = float(resp.max())
        if peak < 8.0:
            continue
        thr = max(6.0, peak * 0.35)
        mask = (resp >= thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
        for idx in range(1, count):
            x, y, w, h, area = (int(stats[idx][0]), int(stats[idx][1]),
                                int(stats[idx][2]), int(stats[idx][3]),
                                int(stats[idx][4]))
            if w < 2 * rmin or h < 2 * rmin or w > 2 * rmax + 8 or h > 2 * rmax + 8:
                continue
            ratio = w / float(h) if h else 0.0
            if ratio < 0.75 or ratio > 1.33:
                continue
            rad = (w + h) / 4.0
            fill_ratio = area / max(1.0, float(np.pi) * rad * rad)
            if fill_ratio < 0.68:
                continue
            blob = (labels == idx).astype(np.uint8)
            contours, _hier = cv2.findContours(blob, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            perim = float(cv2.arcLength(contours[0], True))
            if perim <= 0.0:
                continue
            circularity = 4.0 * float(np.pi) * area / (perim * perim)
            if circularity < 0.72:
                continue
            # 斑块与周围背景的平均亮度差太小，视为噪点，不当作棋子图标
            strength = float(resp[labels == idx].mean())
            if strength < 10.0:
                continue
            gx, gy = x + rx, y + ry
            gr = max(1, int(round(rad)))
            rect = clamp_rect((gx, gy, w, h), (rows, cols))
            reading = judge_frame(gray, rect)
            if not (reading.ok and reading.color in (BLACK, WHITE)):
                continue
            fill = _circle_fill(gray, gx + w // 2, gy + h // 2, gr)
            if fill < ICON_MIN_FILL:
                continue
            conf = float(min(1.0, reading.confidence
                             * (0.55 + 0.35 * fill) * min(1.0, circularity)))
            out.append(IconHit(rect=rect, color=int(reading.color),
                               brightness=reading.brightness, confidence=conf,
                               fill=fill, cx=gx + w // 2, cy=gy + h // 2, radius=gr))
    return out


def locate_icons(frame: Optional[np.ndarray], roi: Optional[Sequence] = None,
                 limit: int = 6) -> list:
    """在 ROI 内检测实心圆形棋子图标（霍夫圆 + 亮度判色 + 实心度过滤）。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3):
        return []
    gray = _gray(frame)
    rows, cols = int(gray.shape[0]), int(gray.shape[1])
    rx, ry, rw, rh = clamp_rect(roi, (rows, cols)) if roi else default_roi((rows, cols))
    if rw < 16 or rh < 16:
        return []
    sub = gray[ry:ry + rh, rx:rx + rw]
    short = float(min(rows, cols))
    rmin = max(3, int(round(short * ICON_MIN_RADIUS_RATIO)))
    rmax = max(rmin + 2, int(round(short * ICON_MAX_RADIUS_RATIO)))
    try:
        blur = cv2.GaussianBlur(sub, (3, 3), 0)
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1.2,
            minDist=max(6.0, short * ICON_MIN_SEPARATION_RATIO),
            param1=100.0, param2=16.0, minRadius=rmin, maxRadius=rmax)
    except cv2.error:
        return []
    sep = max(6, int(round(short * ICON_MIN_SEPARATION_RATIO)))
    found = ([] if circles is None else
             np.round(np.asarray(circles[0], dtype=np.float32)).astype(int).tolist())
    hits: list = []
    for (cx, cy, r) in found:
        gx, gy, gr = int(cx) + rx, int(cy) + ry, int(r)
        rect = clamp_rect((gx - gr, gy - gr, gr * 2, gr * 2), (rows, cols))
        reading = judge_frame(frame, rect)
        if not (reading.ok and reading.color in (BLACK, WHITE)):
            continue
        fill = _circle_fill(gray, gx, gy, gr)
        if fill < ICON_MIN_FILL:
            continue
        conf = float(min(1.0, reading.confidence * (0.6 + 0.4 * fill)))
        hits.append(IconHit(rect=rect, color=int(reading.color),
                            brightness=reading.brightness, confidence=conf,
                            fill=fill, cx=gx, cy=gy, radius=gr))
    # 补充一路斑块检测：深色底上的黑子图标边缘对比很低，霍夫圆容易漏检
    if len(hits) < 2:
        for hit in _blob_icons(gray, (rx, ry, rw, rh), rmin, rmax):
            if all(abs(hit.cx - k.cx) + abs(hit.cy - k.cy) >= sep for k in hits):
                hits.append(hit)
    hits.sort(key=lambda it: (-it.confidence, it.cy))
    kept: list = []
    for hit in hits:
        if len(kept) >= max(1, int(limit)):
            break
        if all(abs(hit.cx - k.cx) + abs(hit.cy - k.cy) >= sep for k in kept):
            kept.append(hit)
    return kept


def locate_pair(frame: Optional[np.ndarray], roi: Optional[Sequence] = None,
                side: str = "bottom") -> dict:
    """定位上下两个玩家块的棋子图标，并做双栏互斥校验，返回我方图标。

    返回 dict：
      ok         是否得到可采信的我方图标
      mine       我方图标 IconHit（None=未采信）
      top/bottom 上/下栏图标
      consistent 上下图标一黑一白（正常）
      conflict   上下图标同色（采样异常，不采信）
      note       人读说明
    """
    out = {"ok": False, "mine": None, "top": None, "bottom": None,
           "consistent": False, "conflict": False, "note": "", "count": 0}
    hits = locate_icons(frame, roi)
    out["count"] = len(hits)
    if not hits:
        out["note"] = "未定位到实心圆形棋子图标"
        return out
    if len(hits) == 1:
        # 只找到一个图标：无法做双栏互斥校验，按栏位直接采信
        only = hits[0]
        out["mine"] = only
        out["ok"] = True
        if side == "top":
            out["top"] = only
        else:
            out["bottom"] = only
        out["note"] = "仅定位到 1 个棋子图标，未做双栏互斥校验"
        return out
    pairs = []
    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            a, b = hits[i], hits[j]
            if a.cy > b.cy:
                a, b = b, a
            if abs(a.cy - b.cy) < max(16, 2 * max(a.radius, b.radius)):
                continue
            pairs.append((a, b))
    if not pairs:
        only = hits[0]
        out["mine"] = only
        out["ok"] = True
        out["note"] = "候选图标过于集中，未做双栏互斥校验"
        if side == "top":
            out["top"] = only
        else:
            out["bottom"] = only
        return out
    diff = [p for p in pairs if p[0].color != p[1].color]
    if diff:
        # 上下玩家块必然纵向相距最远：先看纵向间距，再看置信度
        top, bottom = max(diff, key=lambda p: (abs(p[0].cy - p[1].cy),
                                               p[0].confidence + p[1].confidence))
        out["consistent"] = True
    else:
        top, bottom = max(pairs, key=lambda p: abs(p[0].cy - p[1].cy))
        out["conflict"] = True
    out["top"], out["bottom"] = top, bottom
    if out["conflict"]:
        name = {BLACK: "黑", WHITE: "白"}.get(top.color, "同")
        out["note"] = (f"上/下栏图标同为{name}色，采样异常，本次不采信"
                       f"（上 {top.cx},{top.cy} / 下 {bottom.cx},{bottom.cy}）")
        return out
    mine = top if side == "top" else bottom
    out["mine"] = mine
    out["ok"] = True
    out["note"] = ("双栏互斥校验通过（上%s/下%s）"
                   % ({BLACK: "黑", WHITE: "白"}.get(top.color, "?"),
                      {BLACK: "黑", WHITE: "白"}.get(bottom.color, "?")))
    return out
