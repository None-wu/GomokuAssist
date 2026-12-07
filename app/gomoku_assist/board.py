"""棋盘识别：四点透视标定 -> 交点采样 -> 黑白空分类。

识别结果始终是"可人工校对"的：上层界面会展示 15x15 判定网格，
允许用户在落子失败时手动修正，避免错误局面导致引擎给出错误必胜结论。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

EMPTY = 0
BLACK = 1
WHITE = 2

# 引擎侧 side 编码：1 = 我方，2 = 对手
SIDE_SELF = 1
SIDE_OPPO = 2

WARP_SIZE = 700
# 透视矫正时在最外圈交点四周留白：最外圈交点若贴图像边界，采样圆会被裁掉一半，
# 棋盘外缘的亮边/木纹就会混进样本，把"空格"误判成白子。
# 留白 44px（约一个格距）保证任何交点的采样圆都完整落在图像内。
WARP_MARGIN = 44


def _local_background(lum: np.ndarray, ksize: int = 9) -> np.ndarray:
    """用邻域中值估计"局部底色"，抵消棋盘光照渐变与纹理差异。

    棋盘上"空点"占多数，邻域中值近似等于该处底色；棋子属于离群值不会
    污染估计，因此残差 (lum - 局部底色) 才是判断黑白的稳定依据。
    邻域取 9×9：五子棋连成一片时最多 9 个同色相邻点，81 个格点的中值
    仍是空点底色；邻域过小（5×5）会被连片棋子拉低，把黑子漏成空格。
    """
    pad = ksize // 2
    padded = np.pad(lum, pad, mode="edge")
    h, w = lum.shape
    stack = [padded[dy:dy + h, dx:dx + w]
             for dy in range(ksize) for dx in range(ksize)]
    return np.median(np.stack(stack), axis=0)


@dataclass
class BoardConfig:
    """标定与判定参数。坐标均为屏幕像素。"""

    corners: list = field(default_factory=list)  # [TL, TR, BR, BL]，最外圈交点
    cols: int = 15
    rows: int = 15
    sample_ratio: float = 0.19          # 采样半径 / 格距
    dark_offset: int = 45               # 相对背景亮度差，判定黑子
    light_offset: int = 45              # 相对背景亮度差，判定白子
    dark_abs_max: int = 110             # 黑子亮度绝对上限
    light_abs_min: int = 150            # 白子亮度绝对下限
    # 绿色标记守卫：采样圆内 75% 分位"绿色优势度"（G - max(R,B)）超过该值
    # 判为游戏自带的绿色 UI 标记而非白子。真实棋子接近中性（实拍测量白子
    # 优势度 p75 = -1、色度 p75 = 14），游戏绿色开局提示点核心优势度
    # p75 = 33~56（2026-12-01 实拍测量）——不加守卫会被亮度判成"白子"，
    # 空盘变 1 子，黑1 天元指引被拉到邻点。用绿优势而非普通色度：白子若有
    # 轻微冷暖偏色（色度可达十几）不会被误伤，绿色标记则被稳定拦下。
    green_dom_max: float = 15.0

    def ready(self) -> bool:
        return len(self.corners) == 4

    def to_dict(self) -> dict:
        return {
            "corners": [list(map(int, p)) for p in self.corners],
            "cols": self.cols,
            "rows": self.rows,
            "sample_ratio": self.sample_ratio,
            "dark_offset": self.dark_offset,
            "light_offset": self.light_offset,
            "dark_abs_max": self.dark_abs_max,
            "light_abs_min": self.light_abs_min,
            "green_dom_max": self.green_dom_max,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BoardConfig":
        cfg = cls()
        if not data:
            return cfg
        cfg.corners = [tuple(map(int, p)) for p in data.get("corners", [])]
        cfg.cols = int(data.get("cols", 15))
        cfg.rows = int(data.get("rows", 15))
        cfg.sample_ratio = float(data.get("sample_ratio", 0.19))
        cfg.dark_offset = int(data.get("dark_offset", 45))
        cfg.light_offset = int(data.get("light_offset", 45))
        cfg.dark_abs_max = int(data.get("dark_abs_max", 110))
        cfg.light_abs_min = int(data.get("light_abs_min", 150))
        cfg.green_dom_max = float(data.get("green_dom_max", 15.0))
        return cfg


@dataclass
class BoardState:
    """一次识别结果。"""

    grid: np.ndarray = field(default_factory=lambda: np.zeros((15, 15), dtype=np.uint8))
    luminance: np.ndarray = field(default_factory=lambda: np.zeros((15, 15), dtype=np.float32))
    background: float = 0.0
    cell: float = 0.0
    ok: bool = False
    note: str = ""
    # 采样圆内的 25% / 75% 分位亮度，供"整圆一致性"判定与调试使用
    lowq: Optional[np.ndarray] = None
    highq: Optional[np.ndarray] = None
    # 采样圆内 75% 分位绿色优势度（绿色 UI 标记守卫的判据），调试用
    green_dom: Optional[np.ndarray] = None
    # 本帧被"鼠标光标抑制"清掉的白子判定数（调试/自检用）
    cursor_suppressed: int = 0

    @property
    def stone_count(self) -> int:
        return int(np.count_nonzero(self.grid))

    def moves(self) -> list:
        """按行列序输出 (col, row, stone)。"""
        out = []
        rows, cols = self.grid.shape
        for r in range(rows):
            for c in range(cols):
                if self.grid[r, c]:
                    out.append((c, r, int(self.grid[r, c])))
        return out

    def same_as(self, other: "BoardState") -> bool:
        if other is None:
            return False
        if other.grid.shape != self.grid.shape:
            return False
        return bool(np.array_equal(self.grid, other.grid))


class BoardRecognizer:
    """把屏幕区域换算成棋盘状态。"""

    def __init__(self, cfg: BoardConfig) -> None:
        self.cfg = cfg

    # ---------------------------------------------------------------- 几何处理
    def warp(self, frame: np.ndarray) -> Optional[np.ndarray]:
        cfg = self.cfg
        if frame is None or not cfg.ready():
            return None
        src = np.float32(cfg.corners)
        m = float(WARP_MARGIN)
        dst = np.float32([[m, m], [WARP_SIZE - 1 - m, m],
                          [WARP_SIZE - 1 - m, WARP_SIZE - 1 - m], [m, WARP_SIZE - 1 - m]])
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, matrix, (WARP_SIZE, WARP_SIZE),
                                   flags=cv2.INTER_LINEAR)

    def _axes(self) -> tuple:
        cfg = self.cfg
        span = float(WARP_SIZE - 1 - 2 * WARP_MARGIN)
        xs = np.linspace(WARP_MARGIN, WARP_MARGIN + span, cfg.cols)
        ys = np.linspace(WARP_MARGIN, WARP_MARGIN + span, cfg.rows)
        cell = min(span / max(cfg.cols - 1, 1), span / max(cfg.rows - 1, 1))
        return xs, ys, cell

    def _refine_axes(self, gray: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                     cell: float) -> tuple:
        """网格线吸附：按棋盘内网格线峰位微调每条轴的采样坐标。

        手动标定常带数像素的系统偏差——燕云十六声的棋盘外框（亮边框）与
        真实网格线相差约 8px，把外框当最外圈交点标定会让整幅采样偏移，
        边缘交点采到外框亮带就冒出幻影棋子。网格线在"沿垂直方向取中位数"
        的投影剖面上是干净的峰（亮线偏正、暗线偏负；棋子/纹理是少数离群，
        中位数不受影响），在每条轴期望位置 ±0.30 格距窗口内找最强偏离峰，
        把采样线吸附过去。逐线独立吸附可同时修正平移与间距误差；偏离不足
        阈值不吸附，吸附量限幅 ±0.30 格距，避免被星位/残影带偏。
        """
        win = max(2, int(round(cell * 0.30)))
        # 吸附阈值：线峰偏离 ≥10 才吸附（实拍燕云网格线偏离 14~30+）。
        # 被弹窗/大片棋子遮住的线信号会很弱（实拍被换边弹窗盖住的行偏离仅 7），
        # 低阈值会把窗口内的随机噪声当成线峰、把采样线拉偏 10px+ ——弱线不吸附、
        # 维持原等距采样，与未吸附行为一致，是安全的降级。
        thr = 10.0
        y0, y1 = int(ys[0]), min(int(ys[-1]) + 1, gray.shape[0])
        x0, x1 = int(xs[0]), min(int(xs[-1]) + 1, gray.shape[1])

        def refine(base: np.ndarray, vertical: bool) -> tuple:
            if vertical:    # 竖线 -> x 剖面（沿棋盘内部各行取中位数）
                prof = np.median(gray[y0:y1, :], axis=0)
            else:           # 横线 -> y 剖面（沿棋盘内部各列取中位数）
                prof = np.median(gray[:, x0:x1], axis=1)
            dev = prof - np.median(prof)
            # 每条线窗口内先找带符号最强峰，再按全场主导极性过滤：同一棋盘
            # 的网格线极性一致（燕云是亮线；有的棋盘是暗线），而棋盘边缘的
            # 暗色斜坡/阴影极性与线相反（实拍燕云左缘 dev=-20，会把相邻
            # 采样线拉偏 10px+），按主导极性过滤即可排除。
            pos_cnt = neg_cnt = 0
            for p in base:
                c = int(round(p))
                lo, hi = max(0, c - win), min(int(dev.size), c + win + 1)
                if lo >= hi:
                    continue
                if float(dev[lo:hi].max()) >= thr:
                    pos_cnt += 1
                if float(dev[lo:hi].min()) <= -thr:
                    neg_cnt += 1
            want_pos = pos_cnt >= neg_cnt
            out, shifts = [], []
            for p in base:
                c = int(round(p))
                lo = max(0, c - win)
                hi = min(int(dev.size), c + win + 1)
                seg = dev[lo:hi]
                if seg.size:
                    k = int(np.argmax(seg)) if want_pos else int(np.argmin(seg))
                    v = float(seg[k])
                    if (v >= thr if want_pos else v <= -thr):
                        q = float(lo + k)
                        q = min(max(q, p - cell * 0.30), p + cell * 0.30)
                        out.append(q)
                        shifts.append(abs(q - float(p)))
                        continue
                out.append(float(p))
                shifts.append(0.0)
            return np.array(out, dtype=np.float32), shifts

        xs2, dx = refine(xs, vertical=True)
        ys2, dy = refine(ys, vertical=False)
        self.snap_px = (float(max(dx)) if dx else 0.0,
                        float(max(dy)) if dy else 0.0)
        return xs2, ys2

    def _sample(self, warped: np.ndarray) -> tuple:
        """返回 (中位亮度, 低分位, 高分位, 稳健噪声, 格距, 色度高分位)。

        取"中位数"而不是均值：细网格线、棋子边缘、纹理噪点只影响少量像素，
        中位数能稳定反映交点本身，适配深灰带纹理的棋盘底色。
        额外给出 25% / 75% 分位：棋子会占满整个采样圆，两个分位与中位数
        同向偏移；而星位小圆点、网格高光、棋盘外缘亮带只盖住采样圆的一部分，
        分位仍贴近底色 —— 用它做"整圆一致性"校验可挡住这类误判。
        噪声用四分位距换算（IQR/1.349）而非标准差：采样圆必然压着网格十字线，
        标准差会被这少量极值像素放大数倍，导致判定门槛虚高、把黑子漏成空格；
        IQR 只看主体分布，正是"底色抖动"的可靠估计。
        """
        xs, ys, cell = self._axes()
        rows, cols = self.cfg.rows, self.cfg.cols
        radius = max(2, int(round(cell * self.cfg.sample_ratio)))
        side = radius * 2 + 1
        mask = np.zeros((side, side), dtype=np.uint8)
        cv2.circle(mask, (radius, radius), radius, 255, -1)
        sel = mask.reshape(-1) > 0

        # 批量采样：把每个交点周围的 side×side 方块一次性重映射出来，再用一次
        # np.percentile(axis=1) 同时算 225 个格点的 25/50/75 分位。
        # 原实现逐格点 Python 循环 + 225 次 np.percentile，单帧约 45ms，是预览
        # 帧率上不去的主要开销；批量化后同样精度下降到 5ms 量级。
        # 灰度按 (0.114, 0.587, 0.299) 加权，与 COLOR_BGR2GRAY 完全等价，
        # 先把整幅灰度化再单通道重映射，省掉三通道的重复乘加。
        # 复用 _to_gray：3 通道结果与原来完全一致，同时容忍灰度/BGRA 帧不致崩。
        gray = _to_gray(warped)
        # 网格线吸附：修正标定角点的数像素系统偏差（见 _refine_axes）
        xs, ys = self._refine_axes(gray, xs, ys, cell)
        base_x = np.round(xs).astype(np.float32)
        base_y = np.round(ys).astype(np.float32)
        off = np.arange(side, dtype=np.float32) - float(radius)
        # 布局 (行块=格点行 r, 块内行 i, 列块=格点列 c, 块内列 j)：reshape 成
        # (rows*side, cols*side) 即为 remap 需要的 2D 坐标图
        mx = np.broadcast_to(base_x[None, None, :, None] + off[None, None, None, :],
                             (rows, side, cols, side))
        my = np.broadcast_to(base_y[:, None, None, None] + off[None, :, None, None],
                             (rows, side, cols, side))
        patches = cv2.remap(gray, np.ascontiguousarray(mx.reshape(rows * side, cols * side)),
                            np.ascontiguousarray(my.reshape(rows * side, cols * side)),
                            cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_REPLICATE)
        vals = (patches.reshape(rows, side, cols, side)
                .transpose(0, 2, 1, 3)
                .reshape(rows * cols, side * side)[:, sel]
                .astype(np.float32))
        q = np.percentile(vals, [25.0, 50.0, 75.0], axis=1)
        lowq = q[0].reshape(rows, cols).astype(np.float32)
        lum = q[1].reshape(rows, cols).astype(np.float32)
        highq = q[2].reshape(rows, cols).astype(np.float32)
        noise = ((highq - lowq) / 1.349).astype(np.float32)

        # 绿色优势度图（G - max(R,B)）：真实棋子接近中性（优势度≈-2~0），
        # 游戏自带的绿色提示标记显著偏绿。对每个交点取采样圆内 75% 分位
        # 优势度——白子整体无绿色倾向，75 分位仍为负；绿色标记哪怕只占
        # 采样圆一部分，75 分位也会被明显抬高（实拍绿点 33~56）。
        green75 = np.zeros((rows, cols), dtype=np.float32)
        if warped.ndim == 3 and warped.shape[2] >= 3:
            b_, g_, r_ = (warped[:, :, 0].astype(np.int16),
                          warped[:, :, 1].astype(np.int16),
                          warped[:, :, 2].astype(np.int16))
            gdom_img = np.clip(g_ - np.maximum(b_, r_), 0, 255)
            cpatches = cv2.remap(
                gdom_img.astype(np.uint8),
                np.ascontiguousarray(mx.reshape(rows * side, cols * side)),
                np.ascontiguousarray(my.reshape(rows * side, cols * side)),
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REPLICATE)
            cvals = (cpatches.reshape(rows, side, cols, side)
                     .transpose(0, 2, 1, 3)
                     .reshape(rows * cols, side * side)[:, sel]
                     .astype(np.float32))
            cq = np.percentile(cvals, [75.0], axis=1)
            green75 = cq[0].reshape(rows, cols).astype(np.float32)
        return lum, lowq, highq, noise, cell, green75

    # ------------------------------------------------------------------ 分类
    def recognize(self, frame: np.ndarray, previous: Optional[BoardState] = None,
                  suppress_cells=()) -> BoardState:
        """识别盘面。``suppress_cells`` 为格坐标 (col,row) 集合：这些交点的
        白子判定被抑制（鼠标光标悬停处常被误读成白子，由 controller 传入）。
        """
        warped = self.warp(frame)
        if warped is None:
            return BoardState(ok=False, note="未完成标定")
        lum, lowq, highq, noise, cell, green75 = self._sample(warped)
        cfg = self.cfg
        bg = float(np.median(lum))
        if bg < 25.0 or bg > 252.0:
            # 全黑/全白通常意味着画面被遮挡、切走了或采集到过渡帧
            bad = BoardState(grid=np.zeros_like(lum, dtype=np.uint8), luminance=lum,
                             background=bg, cell=cell, ok=False)
            bad.note = f"画面亮度异常 {bg:.0f}，请确认棋盘在标定区域内"
            return bad
        # 暗色棋盘自适应：燕云十六声的棋盘底色亮度只有约 36（实拍测量），
        # 固定 dark_offset=45 会让黑子判据整体失效——black_cut 变成负数、
        # dark_fill 压到 9，黑子采样圆内混入一点网格线/压缩噪声（实测黑子
        # highq≈8）就漏判，整局只看得见白子、轮转推断随之全错。底色越暗，
        # 黑方判据按底色收缩：eff = max(15, min(dark_offset, bg - 12))；
        # 底色 ≥60 的正常棋盘维持原值不受影响。白方判据无需收缩
        #（白子 205 对底色 36 裕量巨大）。
        eff_dark = float(cfg.dark_offset)
        if bg < 60.0:
            eff_dark = max(15.0, min(float(cfg.dark_offset), bg - 12.0))
        black_cut = min(bg - eff_dark, cfg.dark_abs_max)
        white_cut = max(bg + cfg.light_offset, cfg.light_abs_min)
        # 深灰纹理底色 + 光照渐变（上暗下亮）会让"全局阈值"误判：
        # 这里用邻域中值估计局部底色，按残差判定，既不会把底纹/星位点当白子，
        # 也不会把与底色对比不足 45 的黑子漏掉。
        local_bg = _local_background(lum, 9)
        resid = lum - local_bg
        noise_med = float(np.median(noise))
        # 噪声门槛封顶：最后一手的发光/光晕会在局部制造强梯度，把全局 IQR 中位数
        # 抬高，进而把残差门槛顶到 30+，使光晕旁被"照白"的黑子（残差约 -30）漏判，
        # 棋盘缺子→引擎评估错乱（白棋开局即 1%）。封顶到 0.6 倍对比度，干净棋盘
        # 不受影响（门槛本就在下限），光晕场景下仍能收回被照洗的黑子；整圆填充
        # 判据（highq/lowq）继续兜底防误判。
        gate = max(eff_dark * 0.55,
                   min(2.6 * noise_med + 10.0, eff_dark * 0.6))
        white_gate = max(cfg.light_offset * 0.55,
                         min(2.6 * noise_med + 10.0, cfg.light_offset * 0.6))
        # 整圆一致性门槛：真棋子直径远大于采样圆，圆内 25%/75% 分位与中位数同向偏移；
        # 星位小圆点、网格高光、棋盘外缘亮带只覆盖采样圆的一部分，分位仍贴近底色。
        dark_fill = bg - eff_dark * 0.6
        light_fill = bg + cfg.light_offset * 0.6
        # 第二道独立判据：整圆（75%/25% 分位）相对"局部底色"仍同向偏移 0.75 倍对比度。
        # 它不依赖残差门槛，专门兜住残差被底色估计误差吃掉的情况（连片棋、棋盘暗角）。
        # 第二道独立判据：整圆（75%/25% 分位）相对"局部底色"仍同向偏移 0.75 倍对比度。
        # 它不依赖残差门槛，专门兜住残差被底色估计误差吃掉的情况（连片棋、棋盘暗角）。
        # 上限用全局底色封顶（bg - 20）：边缘交点的 local_bg 会被亮外框/邻域亮带
        # 抬高（实拍燕云边缘点 local_bg 64~85 而点位本身 37~56），纯相对判据会把
        # 暗角/边框过渡带误判成黑子；真黑子的 highq 远低于任何合理底色，
        # 封顶不影响检出。
        dark_ring = np.minimum(local_bg - eff_dark * 0.75, bg - 20.0)
        light_ring = local_bg + cfg.light_offset * 0.75
        grid = np.zeros_like(lum, dtype=np.uint8)
        black_mask = (((resid < -gate) & (highq < dark_fill))
                      | (highq < dark_ring)
                      | ((lum < black_cut) & (highq < black_cut + 24)))
        white_mask = (((resid > white_gate) & (lowq > light_fill))
                      | (lowq > light_ring)
                      | (lowq > white_cut))
        # 绿色标记守卫：游戏自带绿色开局提示点再亮也不是白子。
        # 只守白方——绿色标记是亮色，不会触发黑方判据；真实棋子无绿色倾向。
        colored = green75 > cfg.green_dom_max
        n_colored = int(np.count_nonzero(white_mask & colored))
        white_mask &= ~colored
        # 鼠标光标抑制：光标/悬停高亮停在交点上时会被白子判据读成白子，造成
        # "凭空多一颗白子"、轮转推断与指引全乱。controller 按光标物理坐标反算
        # 出最近交点后传入，这里只清该点的白子判定（不动黑子——光标一般为亮色）。
        n_cursor = 0
        for (c, r) in (suppress_cells or ()):
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and white_mask[r, c]:
                white_mask[r, c] = False
                n_cursor += 1
        grid[black_mask] = BLACK
        grid[white_mask] = WHITE
        state = BoardState(grid=grid, luminance=lum, background=bg, cell=cell, ok=True)
        state.cursor_suppressed = n_cursor
        state.lowq = lowq
        state.highq = highq
        state.green_dom = green75
        state.note = (f"背景 {bg:.0f} 残差阈 {gate:.0f}/{white_gate:.0f} "
                      f"填充阈 {dark_fill:.0f}/{light_fill:.0f} 噪声 {noise_med:.1f}"
                      + (f" 绿标记守卫拦下 {n_colored} 点" if n_colored else ""))
        return state

    # ---------------------------------------------------------------- 调试视图
    def debug_view(self, frame: np.ndarray, state: Optional[BoardState]) -> Optional[np.ndarray]:
        """在原图坐标系里画出标定框与判定点，供界面直接预览。"""
        if frame is None or not self.cfg.ready():
            return frame
        view = frame.copy()
        pts = np.int32(self.cfg.corners).reshape(-1, 1, 2)
        cv2.polylines(view, [pts], True, (0, 200, 255), 2)
        if state is None or not state.ok:
            return view
        for (c, r, stone) in state.moves():
            pt = self.grid_to_screen(c, r)
            color = (60, 60, 255) if stone == BLACK else (40, 220, 40)
            cv2.circle(view, pt, 7, color, 2)
        return view

    def grid_to_screen(self, col: int, row: int) -> tuple:
        """棋盘格坐标（0-based，未按透视）映射回屏幕像素，用于粗略提示。"""
        cfg = self.cfg
        if not cfg.ready():
            return (0, 0)
        fx = col / max(cfg.cols - 1, 1)
        fy = row / max(cfg.rows - 1, 1)
        tl, tr, br, bl = [np.array(p, dtype=np.float64) for p in cfg.corners]
        top = tl + (tr - tl) * fx
        bottom = bl + (br - bl) * fx
        return tuple(np.round(top + (bottom - top) * fy).astype(int))

    def screen_marker_geometry(self, col: int, row: int) -> tuple:
        """返回 (中心, 外半径, 内半径)：提示环留出中心空区，避免污染采样。"""
        cfg = self.cfg
        if not cfg.ready():
            return ((0, 0), 0, 0)
        tl, tr, br, bl = [np.array(p, dtype=np.float64) for p in cfg.corners]
        spacing = (np.linalg.norm(tr - tl) / max(cfg.cols - 1, 1)
                   + np.linalg.norm(bl - tl) / max(cfg.rows - 1, 1)) / 2.0
        return (self.grid_to_screen(col, row), int(spacing * 0.46), int(spacing * 0.34))


# ======================================================================
# 棋盘自动检测
#
# 目标：给定一帧整屏画面（1920x1080 物理像素），无需人工点四角即定位
# 15x15 网格最外圈四个交点，并把结果写回 BoardConfig.corners。
#
# 难点与对策：
# * 深灰纹理底 + 浅灰细线：线宽仅 1~2px，全局阈值会被纹理淹没，改用
#   CLAHE 提升局部对比 + 自适应阈值（局部均值比较）二值化。
# * 线方向：横竖线用长条结构元开运算分离，天然滤掉文字/图标等块状 UI。
# * 棋盘外 UI 线条（侧栏边线、分隔条）：与棋盘线通常不等距，用"相位聚类
#   + 15 项等差拟合"把不共相位的强峰排除，而不是简单取最强 15 个峰。
# * 透视/缩放：先按轴独立拟合两条直线族，四角取其交点，天然容忍棋盘
#   被画成轻微梯形（只用最外圈两轴位置，等价于外接四边形）。
# ======================================================================

DETECT_MIN_LINES = 11        # 少于该命中线数视为检测失败
DETECT_PHASE_TOL = 0.20      # 相位聚类容差（相对格距）


@dataclass
class BoardDetection:
    """自动检测结果。corners 为**帧内像素**坐标（整屏帧即屏幕物理像素）。"""

    ok: bool = False
    corners: list = field(default_factory=list)   # [TL, TR, BR, BL]
    confidence: float = 0.0
    note: str = ""
    h_lines: int = 0            # 命中网格的横线数
    v_lines: int = 0            # 命中网格的竖线数
    h_found: int = 0            # 投影里找到的横线候选数（含干扰）
    v_found: int = 0
    spacing_x: float = 0.0
    spacing_y: float = 0.0
    residual: float = 0.0       # 两轴平均拟合残差（像素）
    axis: str = ""              # 线条极性：bright=亮线 / dark=暗线
    extra_lines: int = 0        # 被判为干扰并排除的候选线条数
    origin: tuple = (0, 0)      # 帧原点（全屏物理坐标偏移）

    @property
    def spacing(self) -> float:
        values = [v for v in (self.spacing_x, self.spacing_y) if v > 0]
        return float(np.mean(values)) if values else 0.0

    def physical_corners(self) -> list:
        ox, oy = int(self.origin[0]), int(self.origin[1])
        return [(int(x) + ox, int(y) + oy) for x, y in self.corners]

    def summary(self) -> str:
        if not self.ok:
            return f"检测失败：{self.note}"
        return (f"置信度 {self.confidence:.2f}｜横线 {self.h_lines}/15 竖线 {self.v_lines}/15"
                f"｜格距 {self.spacing_x:.1f}×{self.spacing_y:.1f}px"
                f"｜拟合残差 {self.residual:.1f}px"
                f"｜排除干扰线 {self.extra_lines} 条")

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "confidence": round(self.confidence, 3),
            "corners": [list(map(int, p)) for p in self.corners],
            "physical_corners": [list(map(int, p)) for p in self.physical_corners()],
            "h_lines": self.h_lines,
            "v_lines": self.v_lines,
            "spacing_x": round(self.spacing_x, 2),
            "spacing_y": round(self.spacing_y, 2),
            "residual": round(self.residual, 2),
            "axis": self.axis,
            "extra_lines": self.extra_lines,
            "note": self.note,
        }


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        return None
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _binarize(gray: np.ndarray) -> tuple:
    """返回 (亮线二值图, 暗线二值图)。亮线图对应"浅灰线 + 深灰底"。"""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    short = min(g.shape)
    bs = max(15, int(short / 24))
    if bs % 2 == 0:
        bs += 1
    bright = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, bs, -7)
    dark = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, bs, -7)
    return bright, dark


def _line_scores(mask: np.ndarray) -> tuple:
    """按行/列统计长条结构元的响应，返回 (行方向得分, 列方向得分, 开运算图)。"""
    short = min(mask.shape)
    k = max(15, int(short * 0.02))
    if k % 2 == 0:
        k += 1
    h_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    v_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    row_score = h_open.sum(axis=1).astype(np.float32) / (255.0 * mask.shape[1])
    col_score = v_open.sum(axis=0).astype(np.float32) / (255.0 * mask.shape[0])
    return row_score, col_score, h_open, v_open


def _find_peaks(score: np.ndarray, min_frac: float = 0.14, gap: int = 5) -> list:
    """一维投影峰值检测：平滑后取局部极大，并按邻近合并。"""
    if score is None or score.size < 8:
        return []
    s = np.convolve(score.astype(np.float32), np.ones(3, dtype=np.float32) / 3.0, mode="same")
    hi = float(np.percentile(s, 99.5))
    if hi <= 1e-6:
        return []
    thr = max(min_frac, hi * 0.22)
    cand = []
    for i in range(1, len(s) - 1):
        if s[i] >= thr and s[i] >= s[i - 1] and s[i] >= s[i + 1]:
            cand.append(i)
    merged = []
    for i in cand:
        if merged and i - merged[-1][0] <= gap:
            if s[i] > s[merged[-1][1]]:
                merged[-1] = [i, i]
        else:
            merged.append([i, i])
    return [(int(a), float(s[a])) for a, _b in merged]


def _spacing_candidates(peaks: list, count: int, dmin: float = 10.0,
                        dmax: float = 260.0, topn: int = 12) -> list:
    """用"两峰间距 / 格数"投票估计格距，容忍缺线与干扰线。"""
    votes: dict = {}
    xs = [p for p, _s in peaks]
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            diff = xs[j] - xs[i]
            if diff < dmin:
                continue
            kmax = min(count - 1, int(diff / dmin))
            for k in range(1, kmax + 1):
                d = diff / k
                if d < dmin or d > dmax:
                    continue
                key = round(d * 2.0) / 2.0
                votes[key] = votes.get(key, 0) + 1
    return sorted(votes.items(), key=lambda kv: -kv[1])[:topn]


def _crop_window(segments: dict, count: int) -> list:
    """从命中线段里挑出连续 count 项的窗口（优先覆盖满、强度高）。"""
    if not segments:
        return []
    keys = sorted(segments)
    best = None
    for start in keys:
        win = [k for k in keys if start <= k < start + count]
        if not win:
            continue
        strong = sum(segments[k][1] for k in win)
        # 覆盖满优先，其次强度大
        score = (len(win), strong)
        if best is None or score > best[0]:
            best = (score, start, win)
    if best is None:
        return []
    _score, start, win = best
    return [(k, segments[k]) for k in win]


def _segment_span(opened: np.ndarray, pos: float, horizontal: bool, radius: int = 2):
    """量取某条候选线在开运算图里的实际起止跨度与像素数。

    峰位置来自平滑后的投影，可能比线本身偏 1~2px，因此在 ±radius 行/列内
    取覆盖像素最多的那一行作为该线的代表。棋盘内的所有网格线同属一个矩形，
    跨度应高度一致；棋盘外的 UI 线条（贯穿整屏的分隔条、侧栏边线）跨度与
    之明显不同，可作为区分依据。
    """
    idx = int(round(pos))
    best = None
    for delta in range(-radius, radius + 1):
        j = idx + delta
        if horizontal:
            if j < 0 or j >= opened.shape[0]:
                continue
            hits = np.nonzero(opened[j])[0]
        else:
            if j < 0 or j >= opened.shape[1]:
                continue
            hits = np.nonzero(opened[:, j])[0]
        if hits.size < 2:
            continue
        cand = (float(hits.min()), float(hits.max()), float(hits.size))
        if best is None or cand[2] > best[2]:
            best = cand
    return best


def _window_consistency(opened: np.ndarray, window: list, horizontal: bool) -> float:
    """窗口内各线条跨度的一致性（0~1）。棋盘外干扰线会显著拉低该值。"""
    if opened is None or not window:
        return 0.0
    spans = []
    for _k, seg in window:
        s = _segment_span(opened, seg[0], horizontal)
        if s is not None:
            spans.append(s)
    if len(spans) < 3:
        return 0.0
    lefts = np.array([s[0] for s in spans], dtype=np.float64)
    rights = np.array([s[1] for s in spans], dtype=np.float64)
    counts = np.array([s[2] for s in spans], dtype=np.float64)
    width = max(1.0, float(np.mean(rights - lefts)))
    cons = 1.0 - (float(lefts.std()) + float(rights.std())) / (0.6 * width)
    fill = 1.0 - float(counts.std()) / (float(counts.mean()) + 1e-6)
    return max(0.0, min(1.0, cons)) * 0.7 + max(0.0, min(1.0, fill)) * 0.3


def _fit_axis(peaks: list, count: int, cands: list,
              opened: Optional[np.ndarray] = None,
              horizontal: bool = True) -> Optional[dict]:
    """在候选峰里拟合"等差 count 项"的直线族。

    做法：对每个候选格距 d，把各峰位置对 d 取模得到相位，取最大相位簇
    （共线的真实网格线），再对簇内峰做 i=(x-x0)/d 的线性回归精化步长。
    不共相位的 UI 线条自然被排除，而不是靠强度硬砍；若干扰线恰好与网格
    同相位（间距不足一格），再用窗口内线条跨度的一致性把它筛掉。
    """
    if len(peaks) < max(6, count - 5):
        return None
    xs = np.array([p for p, _s in peaks], dtype=np.float64)
    ws = np.array([s for _p, s in peaks], dtype=np.float64)
    best = None
    for d, _vote in cands:
        if d <= 0:
            continue
        phase = xs % d
        order = np.argsort(phase)
        cluster = []
        for a in order:
            center = phase[a]
            sel = [idx for idx in order
                   if min(abs(phase[idx] - center), d - abs(phase[idx] - center))
                   <= DETECT_PHASE_TOL * d]
            if len(sel) > len(cluster):
                cluster = sel
        if len(cluster) < DETECT_MIN_LINES:
            continue
        sel_idx = np.array(cluster, dtype=int)
        idxs = xs[sel_idx]
        strengths = ws[sel_idx]
        base = float(idxs.min())
        ii = np.round((idxs - base) / d).astype(int)
        segments: dict = {}
        for pos, i, st in zip(idxs, ii, strengths):
            cur = segments.get(int(i))
            if cur is None or float(st) > cur[1]:
                segments[int(i)] = (float(pos), float(st))
        if len(segments) < DETECT_MIN_LINES:
            continue
        ks = sorted(segments)
        if ks[-1] - ks[0] + 1 < count - 3:
            continue
        # 线性回归精化：位置 = a + b * i
        xi = np.array(ks, dtype=np.float64)
        yi = np.array([segments[k][0] for k in ks], dtype=np.float64)
        if len(xi) >= 2:
            b, a = np.polyfit(xi, yi, 1)
        else:
            continue
        if b <= 0 or not (0.8 * d <= b <= 1.2 * d):
            continue
        resid = float(np.mean(np.abs(yi - (a + b * xi))))
        best_win = None
        # 每个可能的连续窗口都试：窗口内重新拟合（避免窗口外的干扰线把
        # 起点拉偏），按"覆盖满 + 跨度一致 + 残差小"评分
        for start in ks:
            window = [(k, segments[k]) for k in ks if start <= k < start + count]
            if len(window) < count - 2:
                continue
            wi = np.array([k for k, _s in window], dtype=np.float64)
            wp = np.array([s[0] for _k, s in window], dtype=np.float64)
            if len(wi) < 2:
                continue
            b2, a2 = np.polyfit(wi, wp, 1)
            if b2 <= 0 or not (0.8 * d <= b2 <= 1.2 * d):
                continue
            r2 = float(np.mean(np.abs(wp - (a2 + b2 * wi))))
            cons = _window_consistency(opened, window, horizontal)
            covered = len(window)
            score = covered * 100.0 - r2 * 3.0 + cons * 60.0 - abs(b2 - d) * 0.5
            if best_win is None or score > best_win[0]:
                best_win = (score, window, cons, covered, a2, b2, r2)
        if best_win is None:
            continue
        score, window, cons, covered, a2, b2, r2 = best_win
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "a": float(a2),
                "b": float(b2),
                "resid": r2,
                "segments": segments,
                "window": window,
                "covered": covered,
                "consistency": cons,
                "total": len(segments),
            }
    return best


def _detect_axis(score: np.ndarray, count: int, opened: Optional[np.ndarray] = None,
                 horizontal: bool = True) -> Optional[dict]:
    peaks = _find_peaks(score)
    if len(peaks) < DETECT_MIN_LINES:
        return None
    cands = _spacing_candidates(peaks, count)
    if not cands:
        return None
    fit = _fit_axis(peaks, count, cands, opened=opened, horizontal=horizontal)
    if fit is None:
        return None
    fit["found"] = len(peaks)
    return fit


def detect_board(frame: np.ndarray, rows: int = 15, cols: int = 15,
                 origin: tuple = (0, 0)) -> BoardDetection:
    """自动检测棋盘：整屏帧 -> 15x15 网格最外圈四角（帧内像素）。

    参数
    ----
    frame : np.ndarray
        BGR 整屏帧；若是多通道会先转灰度。
    rows, cols : int
        网格线数（默认 15x15）。
    origin : tuple
        帧原点，仅用于 ``physical_corners()`` 换算，不参与检测。

    返回 BoardDetection；失败时 ``note`` 给出具体原因（未找到线条/线条不足/
    格距不一致等），便于界面直接展示诊断信息。
    """
    result = BoardDetection(origin=tuple(origin))
    gray = _to_gray(frame)
    if gray is None or gray.size == 0:
        result.note = "没有可用画面，请先启动采集或加载截图"
        return result
    if min(gray.shape) < 200:
        result.note = f"画面尺寸过小 {gray.shape[1]}x{gray.shape[0]}，无法检测棋盘"
        return result

    bright, dark = _binarize(gray)
    best = None
    for tag, mask in (("bright", bright), ("dark", dark)):
        row_score, col_score, h_open, v_open = _line_scores(mask)
        sharp = (float(row_score.max()) / (float(row_score.mean()) + 1e-6)
                 + float(col_score.max()) / (float(col_score.mean()) + 1e-6))
        if best is None or sharp > best[0]:
            best = (sharp, tag, row_score, col_score, h_open, v_open)
    if best is None:
        result.note = "二值化失败"
        return result
    sharp, tag, row_score, col_score, h_img, v_img = best
    result.axis = tag

    fit_v = _detect_axis(col_score, cols, opened=v_img, horizontal=False)   # 竖线 -> x 位置
    fit_h = _detect_axis(row_score, rows, opened=h_img, horizontal=True)    # 横线 -> y 位置
    if fit_v is None or fit_h is None:
        reasons = []
        if fit_v is None:
            reasons.append("竖线不足或不等距")
        if fit_h is None:
            reasons.append("横线不足或不等距")
        result.note = ("；".join(reasons)
                       + f"（候选峰：横 {len(_find_peaks(row_score))} 竖 {len(_find_peaks(col_score))}，"
                         "请确认棋盘完整显示在画面内且线条可见）")
        result.h_found = len(_find_peaks(row_score))
        result.v_found = len(_find_peaks(col_score))
        return result

    def edge(fit: dict, is_left: bool) -> float:
        ks = [k for k, _v in fit["window"]]
        i = min(ks) if is_left else max(ks)
        return fit["a"] + fit["b"] * i

    x0, x1 = edge(fit_v, True), edge(fit_v, False)
    y0, y1 = edge(fit_h, True), edge(fit_h, False)
    if x1 - x0 < 60 or y1 - y0 < 60:
        result.note = f"检测到的网格过小 {x1 - x0:.0f}x{y1 - y0:.0f}px，判定失败"
        return result

    result.corners = [(int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y0))),
                      (int(round(x1)), int(round(y1))), (int(round(x0)), int(round(y1)))]
    result.h_lines = fit_h["covered"]
    result.v_lines = fit_v["covered"]
    result.h_found = fit_h["found"]
    result.v_found = fit_v["found"]
    result.spacing_x = abs(fit_v["b"])
    result.spacing_y = abs(fit_h["b"])
    result.residual = (fit_v["resid"] + fit_h["resid"]) / 2.0
    result.extra_lines = max(0, fit_h["found"] - fit_h["covered"]) + \
        max(0, fit_v["found"] - fit_v["covered"])

    coverage = min(fit_h["covered"], fit_v["covered"]) / float(rows)
    resid_q = max(0.0, 1.0 - result.residual / max(1.0, 0.10 * min(result.spacing_x, result.spacing_y)))
    sharp_q = max(0.0, min(1.0, (sharp - 2.0) / 18.0))
    result.confidence = round(max(0.0, min(1.0, 0.52 * coverage + 0.33 * resid_q + 0.15 * sharp_q)), 3)
    result.ok = True
    detail = []
    if result.v_lines < cols:
        detail.append(f"竖线仅 {result.v_lines}/{cols}（已按等距外推补齐）")
    if result.h_lines < rows:
        detail.append(f"横线仅 {result.h_lines}/{rows}（已按等距外推补齐）")
    if result.extra_lines:
        detail.append(f"排除棋盘外干扰线 {result.extra_lines} 条")
    result.note = "；".join(detail) if detail else "网格拟合成功"
    return result


def apply_detection(cfg: BoardConfig, detection: BoardDetection) -> bool:
    """把检测结果写回配置（只改四角，其余参数保持不变）。"""
    if detection is None or not detection.ok or len(detection.corners) != 4:
        return False
    cfg.corners = [tuple(map(int, p)) for p in detection.corners]
    return True
