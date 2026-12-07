"""禁手局（Renju）规则内核：五连 / 长连 / 四四 / 三三 与黑方禁手点集合。

约定：
* 棋盘数组 ``grid[row, col]``，取值 ``board.EMPTY / BLACK / WHITE``；
* 对外坐标一律 ``(col, row)``；
* 只有黑方（BLACK）受禁手约束，白方无禁手；
* 五连优先：某落点一旦形成"恰好五连"，即使同时构成长连/四四/三三也判胜，不算禁手。

判定口径（与比赛禁手局一致）：
* 五连：落子后某个方向出现**恰好 5** 个连续黑子；
* 长连：落子后某个方向出现 **>=6** 个连续黑子；
* 四四：落子后**两个及以上方向**同时形成"四"（活四、冲四都计入；四 = 再落一子即可形成恰好五连的点存在）；
* 三三：落子后**两个及以上方向**同时形成"活三"（活三 = 再落一子能真正形成**活四**，即四连且两端皆空，
  以此排除眠三、以及"再补一子只能是冲四"的假活三）。
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

from .board import BLACK, EMPTY, WHITE

# 四个方向：横、竖、正斜、反斜
DIRS: Tuple[Tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1), (1, -1))

FIVE = 5          # 成五所需连子数
REACH = 4         # 三/四判定的搜索半径（五连窗最长跨度 4）

_OWN = "M"
_EMPTY = "."
_OPP = "O"
_WALL = "X"

FOUL_OVERLINE = "长连"
FOUL_FOUR_FOUR = "四四"
FOUL_THREE_THREE = "三三"


# ------------------------------------------------------------------ 基础工具
def _in_board(grid, c: int, r: int) -> bool:
    return 0 <= r < int(grid.shape[0]) and 0 <= c < int(grid.shape[1])


def _window(grid, c: int, r: int, dc: int, dr: int, color: int,
            radius: int = 8) -> str:
    """以 (c,r) 为中心、沿 (dc,dr) 取 2*radius+1 个格子的局面串。

    中心格恒记为 ``M``（表示"假设在此落子"），棋盘外用 ``X`` 占位。
    """
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    chars: List[str] = []
    for k in range(-radius, radius + 1):
        cc, rr = c + k * dc, r + k * dr
        if not (0 <= cc < cols and 0 <= rr < rows):
            chars.append(_WALL)
            continue
        if k == 0:
            chars.append(_OWN)
            continue
        v = int(grid[rr, cc])
        if v == color:
            chars.append(_OWN)
        elif v == EMPTY:
            chars.append(_EMPTY)
        else:
            chars.append(_OPP)
    return "".join(chars)


def _run_bounds(s: str, i: int) -> Tuple[int, int]:
    """返回 s[i] 所在连续 ``M`` 段的左右闭区间下标。"""
    lo = i
    while lo - 1 >= 0 and s[lo - 1] == _OWN:
        lo -= 1
    hi = i
    while hi + 1 < len(s) and s[hi + 1] == _OWN:
        hi += 1
    return lo, hi


def _run_len(s: str, i: int) -> int:
    if not (0 <= i < len(s)) or s[i] != _OWN:
        return 0
    lo, hi = _run_bounds(s, i)
    return hi - lo + 1


def _open_four_through(s: str, i: int) -> bool:
    """s[i] 处（已为 M）的极大连是否恰好 4 子且两端皆空（活四）。"""
    if not (0 <= i < len(s)) or s[i] != _OWN:
        return False
    lo, hi = _run_bounds(s, i)
    if hi - lo + 1 != 4:
        return False
    left_open = lo - 1 >= 0 and s[lo - 1] == _EMPTY
    right_open = hi + 1 < len(s) and s[hi + 1] == _EMPTY
    return bool(left_open and right_open)


def _cand_indexes(center: int = 8) -> range:
    """可行补点下标范围：距中心不超过 REACH 的空点。"""
    return range(center - REACH, center + REACH + 1)


def _has_four(s: str, center: int = 8) -> bool:
    """该方向是否形成"四"：存在空点，落子后成**恰好五连**（活四/冲四都算）。

    五连必须**穿过本次落子点（center）**：同一直线上远处已存在的四不是本手
    形成的，不能计入（否则会把别处的旧四误当本手新四，凑成假四四禁手）。
    """
    for i in _cand_indexes(center):
        if i == center or not (0 <= i < len(s)) or s[i] != _EMPTY:
            continue
        s2 = s[:i] + _OWN + s[i + 1:]
        if _run_len(s2, center) == FIVE:
            return True
    return False


def _has_open_three(s: str, center: int = 8) -> bool:
    """该方向是否为"活三"：存在空点，落子后能形成真正的**活四**。

    只有"补一子即成活四"才算活三，因而 ``_XXX_`` 被两侧堵死的眠三、
    以及补子后只能成冲四的假活三都不会被误判。活四同样必须穿过本次落子点
    （center），远处旧活三不计入本手。
    """
    for i in _cand_indexes(center):
        if i == center or not (0 <= i < len(s)) or s[i] != _EMPTY:
            continue
        s2 = s[:i] + _OWN + s[i + 1:]
        if _open_four_through(s2, center):
            return True
    return False


def _line_cells(grid, c: int, r: int, dc: int, dr: int,
                color: int) -> Tuple[Tuple[int, int], ...]:
    """过 (c,r) 的极大同色连（(c,r) 视为已落 color）。"""
    neg: List[Tuple[int, int]] = []
    cc, rr = c - dc, r - dr
    while _in_board(grid, cc, rr) and int(grid[rr, cc]) == color:
        neg.insert(0, (cc, rr))
        cc -= dc
        rr -= dr
    pos: List[Tuple[int, int]] = []
    cc, rr = c + dc, r + dr
    while _in_board(grid, cc, rr) and int(grid[rr, cc]) == color:
        pos.append((cc, rr))
        cc += dc
        rr += dr
    return tuple(neg + [(c, r)] + pos)


# ------------------------------------------------------- 单点落子后的形态分析
def analyze_move(grid, c: int, r: int, color: int = BLACK) -> dict:
    """分析在空点 (c,r) 落 ``color`` 后的形态与禁手结论。

    返回 dict：
    * ``five``     : 是否存在"恰好五连"（五连优先，为真时不判禁手）
    * ``overline`` : 是否存在长连（>=6）
    * ``fours``    : 形成"四"的方向数
    * ``threes``   : 形成"活三"的方向数
    * ``fouls``    : 禁手原因列表（五连优先时恒为空）
    * ``five_cells`` / ``overline_cells`` : 对应连线坐标
    """
    res = {
        "five": False,
        "overline": False,
        "fours": 0,
        "threes": 0,
        "fouls": [],
        "five_cells": (),
        "overline_cells": (),
        "lines": {},
    }
    if not _in_board(grid, c, r) or int(grid[r, c]) != EMPTY:
        return res

    for dc, dr in DIRS:
        s = _window(grid, c, r, dc, dr, color)
        length = _run_len(s, 8)
        if length == FIVE:
            res["five"] = True
            res["five_cells"] = _line_cells(grid, c, r, dc, dr, color)
            res["lines"][(dc, dr)] = length
            continue
        if length >= 6:
            res["overline"] = True
            res["overline_cells"] = _line_cells(grid, c, r, dc, dr, color)
            res["lines"][(dc, dr)] = length
            continue
        if _has_four(s):
            res["fours"] += 1
            res["lines"][(dc, dr)] = length
        elif _has_open_three(s):
            res["threes"] += 1
            res["lines"][(dc, dr)] = length

    # 五连优先：成五即胜，长连/四四/三三一律不判
    if res["five"]:
        return res
    fouls: List[str] = []
    if res["overline"]:
        fouls.append(FOUL_OVERLINE)
    if res["fours"] >= 2:
        fouls.append(FOUL_FOUR_FOUR)
    if res["threes"] >= 2:
        fouls.append(FOUL_THREE_THREE)
    res["fouls"] = fouls
    return res


def is_five(grid, c: int, r: int, color: int = BLACK) -> bool:
    """在空点落子是否形成恰好五连。"""
    return bool(analyze_move(grid, c, r, color)["five"])


def is_overline(grid, c: int, r: int, color: int = BLACK) -> bool:
    """在空点落子是否形成长连（>=6）。"""
    return bool(analyze_move(grid, c, r, color)["overline"])


def is_forbidden(grid, c: int, r: int, color: int = BLACK) -> bool:
    """黑方在空点落子是否为禁手（五连优先，成五不算禁手）。"""
    if int(color) != BLACK:
        return False
    return bool(analyze_move(grid, c, r, color)["fouls"])


# ------------------------------------------------------------------ 禁手点集合
def _might_be_foul(grid, c: int, r: int, color: int) -> bool:
    """粗筛：周围同色子太少时不可能构成三三/四四/长连。"""
    dirs_with_own = 0
    max_own = 0
    for dc, dr in DIRS:
        own = 0
        for k in range(-REACH, REACH + 1):
            if k == 0:
                continue
            cc, rr = c + k * dc, r + k * dr
            if _in_board(grid, cc, rr) and int(grid[rr, cc]) == color:
                own += 1
        if own:
            dirs_with_own += 1
        max_own = max(max_own, own)
    # 三三需两个方向各有 >=2 子；四四需 >=3 子；长连需 >=5 子
    if max_own >= 5:
        return True
    return dirs_with_own >= 2 and max_own >= 2


def forbidden_points(grid, color: int = BLACK) -> Dict[Tuple[int, int], str]:
    """返回该盘面下黑方全部禁手点 ``{(col,row): 原因}``。

    原因为 ``长连`` / ``四四`` / ``三三``，同时满足多项时用 ``+`` 连接。
    """
    out: Dict[Tuple[int, int], str] = {}
    if grid is None:
        return out
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    for r in range(rows):
        for c in range(cols):
            if int(grid[r, c]) != EMPTY:
                continue
            if not _might_be_foul(grid, c, r, color):
                continue
            fouls = analyze_move(grid, c, r, color)["fouls"]
            if fouls:
                out[(c, r)] = "+".join(fouls)
    return out


def forbidden_cells(grid, color: int = BLACK) -> Tuple[Tuple[int, int], ...]:
    """禁手点坐标元组（按行列排序），便于界面标记。"""
    return tuple(sorted(forbidden_points(grid, color).keys(), key=lambda p: (p[1], p[0])))


def foul_last_move(prev_grid, grid, color: int = BLACK):
    """判定"最后一手是否为禁手落子"，返回 ``((col, row), 原因)``；无则 ``None``。

    黑方在盘面上落下三三/四四/长连即判负，但落子后该点已非空，``analyze_move``
    无法再对该点判定，故必须用"落子前盘面 + 本帧新增黑子点"复算。一帧内新增
    黑子数不为 1（识别跳帧/新局/校对）时无法定位最后一手，一律不作判定，避免误判。
    """
    if prev_grid is None or grid is None or int(color) != BLACK:
        return None
    if tuple(getattr(prev_grid, "shape", ())) != tuple(getattr(grid, "shape", ())):
        return None
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    added = []
    for r in range(rows):
        for c in range(cols):
            v = int(grid[r, c])
            if v == int(color) and int(prev_grid[r, c]) != int(color):
                added.append((c, r))
    if len(added) != 1:
        return None
    c0, r0 = added[0]
    if int(prev_grid[r0, c0]) != EMPTY:
        return None
    res = analyze_move(prev_grid, c0, r0, color)
    if res["five"]:
        return None          # 五连优先：成五不算禁手
    fouls = res["fouls"]
    if not fouls:
        return None
    return ((c0, r0), "+".join(fouls))


# ------------------------------------------------------- 白方抓禁（逼黑走禁手）
_CATCH_RADIUS = 2     # 候选点范围：距任一已有棋子不超过该半径（按矩形外扩 2 格）
_CATCH_BUDGET = 80    # 单次评估最多计算的候选点数（防卡帧）


def _near_empty(grid, radius: int = _CATCH_RADIUS) -> List[Tuple[int, int]]:
    """距已有棋子不超过 ``radius`` 的空点（限制候选量，避免全盘扫描）。"""
    out = set()
    if grid is None:
        return []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    # 只遍历有子处，避免 225 格全扫（不依赖 numpy）
    stones = [
        (rr, cc)
        for rr in range(rows)
        for cc in range(cols)
        if int(grid[rr, cc]) != EMPTY
    ]
    for r0, c0 in stones:
        r0, c0 = int(r0), int(c0)
        for dc in range(-radius, radius + 1):
            for dr in range(-radius, radius + 1):
                cc, rr = c0 + dc, r0 + dr
                if 0 <= cc < cols and 0 <= rr < rows and int(grid[rr, cc]) == EMPTY:
                    out.add((cc, rr))
    return sorted(out, key=lambda p: (p[1], p[0]))


def _line_own_max(grid, c: int, r: int, color: int) -> int:
    """在空点 (c,r) 落 ``color`` 子后，单个方向 ±4 格内最多的同色子数量。"""
    if grid is None or int(grid[r, c]) != EMPTY:
        return 0
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    best = 0
    for dc, dr in DIRS:
        own = 0
        for k in range(-4, 5):
            if k == 0:
                continue
            cc, rr = c + k * dc, r + k * dr
            if 0 <= cc < cols and 0 <= rr < rows and int(grid[rr, cc]) == color:
                own += 1
        best = max(best, own)
    return best


def _own_reach(grid, c: int, r: int, color: int, need: int) -> bool:
    """快速判断某方向 ±4 格内同色子是否已达 ``need`` 枚（命中即返回，不再扫完全部方向）。

    与 ``_line_own_max(...) >= need`` 等价，但绝大多数空点首方向即判否，
    省去 VCF 搜索里每个候选点的剩余方向扫描。
    """
    if grid is None or int(grid[r, c]) != EMPTY:
        return False
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    for dc, dr in DIRS:
        own = 0
        for k in range(-4, 5):
            if k == 0:
                continue
            cc, rr = c + k * dc, r + k * dr
            if 0 <= cc < cols and 0 <= rr < rows and int(grid[rr, cc]) == color:
                own += 1
                if own >= need:
                    return True
    return False


def _four_making(grid, c: int, r: int, color: int) -> bool:
    """预筛：在 (c,r) 落 ``color`` 子是否可能形成"四"。

    判据：某方向上 ±4 格内已有不少于 3 枚同色子（落子后即成四连）。
    该预筛只用于"筛掉必然不可能成四的空点"，不会漏掉真正的抓禁杀点。
    """
    return _own_reach(grid, c, r, color, 3)


def _five_making(grid, c: int, r: int, color: int) -> bool:
    """预筛：单方向 ±4 内已有不少于 4 枚同色子（落子后才可能成恰好五连）。"""
    return _own_reach(grid, c, r, color, 4)


def _five_in(grid, points, color: int):
    """在给定空点中挑出"落子即成恰好五连"的点。"""
    return [q for q in points
            if int(grid[q[1], q[0]]) == EMPTY
            and _five_making(grid, q[0], q[1], color)
            and bool(analyze_move(grid, q[0], q[1], color)["five"])]


def five_all(grid, color: int) -> List[Tuple[int, int]]:
    """全盘范围内"落一子即恰好五连"的空点（用于确认对手是否已有反杀五点）。"""
    if grid is None:
        return []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out = []
    for r in range(rows):
        for c in range(cols):
            if int(grid[r, c]) != EMPTY or not _five_making(grid, c, r, color):
                continue
            if bool(analyze_move(grid, c, r, color)["five"]):
                out.append((c, r))
    return out


def _foul_reason(grid, q, color: int) -> str:
    """单点禁手原因（非黑方行棋或不成禁手时返回空串）。"""
    if int(color) != BLACK:
        return ""
    return "+".join(analyze_move(grid, q[0], q[1], color)["fouls"])


def five_points(grid, color: int = BLACK,
                points: Optional[Sequence[Tuple[int, int]]] = None) -> List[Tuple[int, int]]:
    """该色在给定空点中，落一子即形成"恰好五连"的点（若无 ``points`` 则取邻近空点）。"""
    if grid is None:
        return []
    cand = list(points) if points is not None else _near_empty(grid)
    return _five_in(grid, cand, color)


def catch_points(grid, color: int = WHITE,
                 budget: int = _CATCH_BUDGET) -> Dict[Tuple[int, int], dict]:
    """白方"抓禁杀"杀点评估 ``{(col,row): {"reason", "blocks", "fouls"}}``。

    判定口径（禁手原因统一取 ``analyze_move`` 的单点判定，与 ``forbidden_points``
    使用的同一套规则口径一致）：
    在 (col,row) 落白子后，若
      1. 白方下一手存在成五点（即该手是一记"四"，黑方必须应）；
      2. 白方全部成五点都落在黑方禁手点上（黑方没有合法挡点）；
      3. 黑方自身没有可用的成五点（否则黑方直接连五反杀）；
    则黑方无合法应手，白方下一手连五取胜，该点标为"可抓禁杀"。
    """
    out: Dict[Tuple[int, int], dict] = {}
    if grid is None:
        return out
    empties = _near_empty(grid)
    if not empties:
        return out
    opp = BLACK if color == WHITE else WHITE
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    # 预筛：只有"可能成四"的落点才谈得上逼黑应手
    cands = [p for p in empties if _four_making(grid, p[0], p[1], color)]
    if budget and len(cands) > budget:
        cands = cands[:budget]
    base = set(empties)
    for c, r in cands:
        g2 = grid.copy()
        g2[r, c] = color
        pts = set(base)
        for dc in range(-1, 2):
            for dr in range(-1, 2):
                cc, rr = c + dc, r + dr
                if 0 <= cc < cols and 0 <= rr < rows:
                    pts.add((cc, rr))
        pts = sorted(pts, key=lambda p: (p[1], p[0]))
        win_pts = _five_in(g2, pts, color)
        if not win_pts:
            continue  # 没形成"四"，不构成逼迫
        fouls = {}
        for q in win_pts:
            reason = _foul_reason(g2, q, opp)
            if reason:
                fouls[q] = reason
        if [q for q in win_pts if q not in fouls]:
            continue  # 黑方还有合法挡点，抓不住
        # 黑方若能自己连五（且该点不是自己的禁手点），白方抓不住。
        # 这里必须查全盘：黑方的成五点可能在远离本处战场的另一条线上。
        if [q for q in five_all(g2, opp) if not _foul_reason(g2, q, opp)]:
            continue
        if not all(int(g2[q[1], q[0]]) == EMPTY for q in win_pts):
            continue
        reason_hit = "+".join(sorted(set(fouls.values())))
        out[(c, r)] = {
            "reason": (f"白落此点成四，黑方须在 {len(win_pts)} 个挡点应对，"
                       f"但均为黑方禁手（{reason_hit}），黑无合法应手"),
            "blocks": tuple(win_pts),
            "fouls": dict(fouls),
        }
    return out


def best_catch(grid, color: int = WHITE):
    """取一个抓禁杀点 ``(col,row,info)``，没有则 None（按行列序取第一个，保证稳定）。"""
    table = catch_points(grid, color)
    if not table:
        return None
    key = min(table)
    return key[0], key[1], table[key]


# --------------------------------------------- 多步抓禁（VCF 逼迫 / 双活三逼禁）
# 参数默认值按实时性取：单帧抓禁评估预算默认 120ms（与 config 对齐），超时即放弃本帧结论（不阻塞采集）。
VCF_DEPTH = 6          # VCF 最大步数（白方冲四次数上限）
VCF_NODES = 600        # 单次评估最多展开的节点数
CATCH_MS = 300         # 单次多步抓禁评估的时限（毫秒），与 config 默认 catch_ms 对齐。
                       # 多步 VCF/VCT 杀棋搜索常需 100~150ms，120ms 在负载下易超时
                       # 导致"抓禁时不显示指引"；放宽到 300ms 留足余量（结果按局面缓存，
                       # 同一局面只算一次，不会每帧都耗满）。


def _out_of_time(deadline: Optional[float]) -> bool:
    """是否已超出评估时限（``deadline`` 为 ``time.perf_counter`` 时间戳）。"""
    return deadline is not None and time.perf_counter() > deadline


def _threat_points(grid, color: int, points=None):
    """可能形成"四"的候选落点（邻近空点 × 四连预筛，按行列稳定排序）。"""
    out = [p for p in (points if points is not None else _near_empty(grid))
           if _four_making(grid, p[0], p[1], color)]
    out.sort(key=lambda p: (p[1], p[0]))
    return out


def _five_points_after(grid, c: int, r: int, color: int) -> List[Tuple[int, int]]:
    """在 (c,r) 已落 ``color`` 的局面上，求"再落一子即成恰好五连"的点。

    成五点必然与 (c,r) 同线且距离不超过 4，故只需检查过 (c,r) 四条线的 ±4 格，
    比逐个遍历全部邻近空点快数倍（VCF 搜索里每个候选点都要做一次）。
    """
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out = []
    for dc, dr in DIRS:
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            cc, rr = c + k * dc, r + k * dr
            if not (0 <= cc < cols and 0 <= rr < rows):
                continue
            if int(grid[rr, cc]) != EMPTY or not _five_making(grid, cc, rr, color):
                continue
            if bool(analyze_move(grid, cc, rr, color)["five"]):
                out.append((cc, rr))
    return out


def _five_all_fast(grid, color: int, points=None) -> List[Tuple[int, int]]:
    """``five_all`` 的快速版：成五点必然紧邻该色已有棋子，故只在邻近空点中找。"""
    out = []
    for q in (points if points is not None else _near_empty(grid)):
        if not _five_making(grid, q[0], q[1], color):
            continue
        if bool(analyze_move(grid, q[0], q[1], color)["five"]):
            out.append(q)
    return out


def _has_opp_five(grid, color: int) -> bool:
    """该色是否存在合法（非禁手）的一手成五点，即可反杀。"""
    for q in five_all(grid, color):
        if not _foul_reason(grid, q, color):
            return True
    return False


def _budget_cache(budget: dict, name: str) -> dict:
    """单次评估内的结点级缓存（近邻空点 / 威胁点），随 budget 一起销毁。

    实时采集场景下同一局面会被反复评估，缓存把每个结点重复的 ``_near_empty`` /
    ``_threat_points`` 扫描摊平，是控制单帧耗时的主要手段；上限防止内存膨胀。
    """
    cache = budget.get(name)
    if cache is None:
        cache = {}
        budget[name] = cache
    return cache


def _cached_list(cache: dict, key: bytes, builder, cap: int = 3000):
    """取缓存列表，未命中则用 ``builder()`` 生成并写入（超上限不再写入）。"""
    val = cache.get(key)
    if val is not None:
        return val
    val = builder()
    if len(cache) < cap:
        cache[key] = val
    return val


def _vcf_search(grid, color: int, opp: int, depth: int, budget: dict,
                deadline: Optional[float], path: list, seen: set,
                opp_fives: Optional[list] = None):
    """VCF（连续冲四）递归搜索，返回命中路径 ``[(col,row,color), ...]`` 或 None。

    每个结点都是白方的一记"四"：黑方必须挡在成五点上；挡点若全为黑方禁手点，
    则黑方无合法应手，白方速胜（路径即抓禁序列）。黑方任一挡点可合法应对时，
    继续在挡后局面上找下一记"四"，直到深度/节点/时限耗尽。

    ``opp_fives`` 为父结点传来的黑方合法成五点：白子只可能占掉其中一处、黑子只
    可能占掉自己那处，故子结点只需按"是否有未被占掉的对手成五点"判断反杀，
    再加上黑子落点周边新出现的成五点，避免每个结点都全盘重扫（耗时降一个量级）。
    """
    if depth <= 0 or budget["nodes"] <= 0 or _out_of_time(deadline):
        return None
    budget["nodes"] -= 1
    key = grid.tobytes()
    near_cache = _budget_cache(budget, "near_cache")
    base = _cached_list(near_cache, key, lambda: _near_empty(grid))
    # 链条中段：白方已有成五点，黑方上一手必然挡不住（序列已成立）
    if path and _five_in(grid, base, color):
        return list(path)
    if key in seen:
        return None
    seen.add(key)
    # 反杀校验（结点级一次）：本局面下黑方已有的合法成五点
    if opp_fives is None:
        opp_fives = [q for q in _five_all_fast(grid, opp, base)
                     if not _foul_reason(grid, q, opp)]
    threat_cache = _budget_cache(budget, "threat_cache")
    threats = _cached_list(threat_cache, key,
                           lambda: _threat_points(grid, color, base))
    for p in threats:
        if budget["nodes"] <= 0 or _out_of_time(deadline):
            return None
        # 进攻方自身落点若为禁手，本步不可行：黑方走 VCF 时其落点必须是合法点，
        # 否则会搜出一条"经过禁手"的假杀（白方无禁手，此判断恒不成立）
        if color == BLACK and _foul_reason(grid, p, color):
            continue
        if [q for q in opp_fives if q != p]:
            continue  # 另有合法成五点，逼迫不成立（对手直接连五反杀）
        g2 = grid.copy()
        g2[p[1], p[0]] = color
        five_pts = _five_points_after(g2, p[0], p[1], color)
        if not five_pts:
            continue
        fouls = {q: _foul_reason(g2, q, opp) for q in five_pts}
        legal = [q for q in five_pts if not fouls.get(q)]
        if not legal:
            # 黑方全部挡点均为禁手，看似黑无合法应手；但黑方若自己已有 VCF 反杀
            # （连续冲四逼迫白方，白方每步都被迫应对），则白方根本没机会落成五，
            # 本手逼迫不成立。缺这道校验会把"黑方先杀"的局面误报成白方速胜。
            if not budget.get("no_counter") and _opp_vcf_win(g2, color, opp,
                                                             depth, deadline):
                continue
            return list(path) + [{
                "move": p,
                "color": color,
                "blocks": tuple(five_pts),
                "fouls": fouls,
                "methods": ("vcf",),
                "win": tuple(five_pts),
                "note": (f"白落此点成四，黑方须在 {len(five_pts)} 个挡点应对，"
                         f"但均为黑方禁手，黑无合法应手"),
            }]
        # 黑方每处合法挡点各试一手，挡后继续找下一记四；
        # 若白方同时有两处以上成五点而黑方只能挡一处，则黑方缺一路（白方速胜）
        for q in legal:
            rest = [qq for qq in opp_fives if qq != p and qq != q]
            if rest:
                continue  # 黑方挡子之外仍有成五点，逼迫不成立
            g3 = g2.copy()
            g3[q[1], q[0]] = opp
            child_fives = [qq for qq in opp_fives if qq != p and qq != q]
            for nf in _five_points_after(g3, q[0], q[1], opp):
                if nf not in child_fives and not _foul_reason(g3, nf, opp):
                    child_fives.append(nf)
            sub = _vcf_search(g3, color, opp, depth - 1, budget, deadline,
                              path + [{
                                  "move": p,
                                  "color": color,
                                  "blocks": tuple(five_pts),
                                  "fouls": {k: v for k, v in fouls.items() if v},
                                  "methods": ("vcf",),
                                  "win": (),
                                  "reply": q,
                                  "note": (f"白落此点成四，黑方挡在 "
                                           f"{(q[0], q[1])} 后继续逼迫"),
                              }], seen, child_fives)
            if sub:
                return sub
    return None


COUNTER_NODES = 800


def _opp_vcf_win(grid, color: int, opp: int, depth: int,
                 deadline: Optional[float]) -> bool:
    """反杀校验：轮到对手（opp）行棋的局面下，对手能否用连续冲四抢先成五。

    只用于"对手挡点全为禁手"这类极端结论的复核——这类结论最容易误报，
    而一旦误报就会让白方去下一手并不成立的"杀"，实战直接输棋。为避免递归
    再次触发本校验，子搜索的 budget 带 ``no_counter`` 标记且独立计数。
    """
    if grid is None:
        return False
    sub_deadline = deadline
    if deadline is not None:
        # 反杀校验只占本帧预算的一小块，宁可判"无反杀"也不拖慢实时采集
        sub_deadline = min(deadline, time.perf_counter() + 0.04)
    budget = {"nodes": COUNTER_NODES, "no_counter": True}
    # 反杀可能是 4~6 步的连续冲四（引擎常给 +M7/+M9），深度取剩余深度但下限抬到 4，
    # 上限 6 防止单个结论耗时失控（另有 COUNTER_NODES 与 40ms 子时限兜底）。
    limit = max(4, min(6, int(depth)))
    return bool(_vcf_search(grid, opp, color, limit, budget, sub_deadline, [], set()))


def _open_threes_after(grid, c: int, r: int, color: int):
    """在空点落子后，形成的活三列表 ``[{"cells": 三连格, "ends": 两端空点}]``。"""
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out = []
    g2 = grid.copy()          # 只在落子后的局面上取线，避免每个方向重复拷贝棋盘
    g2[r, c] = color
    for dc, dr in DIRS:
        if not _has_open_three(_window(g2, c, r, dc, dr, color)):
            continue
        # 取该方向过 (c,r) 的极大同色连及其两端空点（双活三必应点由两端给出）
        neg = []
        cc, rr = c - dc, r - dr
        while 0 <= cc < cols and 0 <= rr < rows and int(g2[rr, cc]) == color:
            neg.append((cc, rr))
            cc -= dc
            rr -= dr
        pos = []
        cc, rr = c + dc, r + dr
        while 0 <= cc < cols and 0 <= rr < rows and int(g2[rr, cc]) == color:
            pos.append((cc, rr))
            cc += dc
            rr += dr
        cells = tuple(reversed(neg)) + ((c, r),) + tuple(pos)
        ends = []
        if 0 <= cc < cols and 0 <= rr < rows and int(g2[rr, cc]) == EMPTY:
            ends.append((cc, rr))
        cc, rr = c - dc * (len(neg) + 1), r - dr * (len(neg) + 1)
        if 0 <= cc < cols and 0 <= rr < rows and int(g2[rr, cc]) == EMPTY:
            ends.append((cc, rr))
        out.append({"cells": cells, "ends": tuple(ends), "dir": (dc, dr)})
    return out


# --------------------------------------------- 多步 VCT（四 + 活三混合威胁杀）
# VCF 只认"连续冲四"，VCT 允许把"活三"当作中间威胁手，因此能搜到
# "双活三"、"活三接冲四"、"冲四接双活三"这类真实杀法——这是残局里
# 手数超过 2 手的杀棋能否被本地链认出来的关键。
VCT_DEPTH = 4          # 我方威胁手数上限（含首记威胁手）
VCT_NODES = 400        # 单次 VCT 最多展开的结点数
VCT_MS = 40            # 单次 VCT 时限（毫秒），与 VCF 预算独立
VCT_THREE_CAP = 8      # 单层活三候选上限（成四类候选不设上限）


def _place(grid, p, color: int):
    """返回"在 p 落 color"后的新棋盘（不改动入参）。"""
    g = grid.copy()
    g[p[1], p[0]] = color
    return g


def _opp_four_ready(grid, opp: int, cap: int = 220) -> bool:
    """对手是否有一手能做出的四（活四/冲四）。

    活三之所以算"逼手"，前提是对手必须立刻来挡；一旦对手手里有反四，他大可
    不理这记活三而先冲四——我方转活四还要一手，对手成五却只需一手，反被将死。
    因此活三节点必须先确认对手无四可走，否则整条"VCT 杀"就是假杀。
    """
    if grid is None:
        return False
    near = _near_empty(grid)
    if len(near) > cap:
        near = near[:cap]
    for (c, r) in near:
        if int(grid[r, c]) != EMPTY:
            continue
        if not _four_making(grid, c, r, opp):
            continue
        if opp == BLACK and _foul_reason(grid, (c, r), opp):
            continue      # 黑方踩禁手的四走不出来，不算反四
        g2 = grid.copy()
        g2[r, c] = opp
        if _five_points_after(g2, c, r, opp):
            return True
    return False


def _vct_candidates(grid, color: int, opp: int, points, opp_fives,
                    cap: int = VCT_THREE_CAP):
    """我方候选威胁手 ``[(point, kind, payload)]``，成五/成四优先、活三其次。

    ``kind``：``five`` 直接成五、``four`` 成四（payload 为成五点）、
    ``three`` 成活三（payload 为两端必应点）。对手已有合法成五点、本手又
    挡不住时该候选无意义，交由上层过滤，这里只负责枚举。
    """
    fours: List[tuple] = []
    threes: List[tuple] = []
    three_cap = max(0, int(cap) * 3)   # 活三候选收集上限，够了就停（单帧预算有限）
    for p in points:
        c, r = p
        if int(grid[r, c]) != EMPTY:
            continue
        if color == BLACK and _foul_reason(grid, p, color):
            continue
        # 成五 / 成四先过"同线已有子数"这道免费预筛，避免对每个空点都拷棋盘
        if _five_making(grid, c, r, color) and bool(analyze_move(grid, c, r, color)["five"]):
            fours.append((p, "five", (p,)))
            continue
        if _four_making(grid, c, r, color):
            g2 = _place(grid, p, color)
            wins = _five_points_after(g2, c, r, color)
            if wins:
                fours.append((p, "four", tuple(wins)))
                continue
        if len(threes) >= three_cap:
            continue
        if _line_own_max(grid, c, r, color) < 2:
            continue
        blocks = _open_threes_after(grid, c, r, color)
        if blocks:
            ends: List[Tuple[int, int]] = []
            for item in blocks:
                for e in item["ends"]:
                    if e not in ends:
                        ends.append(e)
            if ends:
                threes.append((p, "three", tuple(ends)))
    fours.sort(key=lambda t: (t[1] != "five", t[0][1], t[0][0]))
    # 双活三（必应点多）优先：它正是 VCF 搜不到而 VCT 能收官的那类杀法
    threes.sort(key=lambda t: (-len(t[2]), t[0][1], t[0][0]))
    return fours + threes[:cap]


def _vct_search(grid, color: int, opp: int, depth: int, budget: dict,
                deadline: Optional[float], path: list, seen: set,
                opp_fives: Optional[list] = None, banned: tuple = ()):
    """多步 VCT 递归（我方行棋层，OR 结点）。返回 ``(是否成立, 我方序列)``。

    每个结点都是"我方走一记威胁手"：成五 / 成四（含活四、冲四） / 活三。
    对手的应手若不存在（必应点全为对手禁手、或对手无合法挡点）即我方速胜；
    活三的应手是 AND 关系——对手每一个合法挡点之后我方都必须仍然成立，
    否则这条活三威胁不成立（避免"对方不理会反而先杀"的误报）。
    """
    if depth <= 0 or budget["nodes"] <= 0 or _out_of_time(deadline):
        return False, path
    budget["nodes"] -= 1
    key = grid.tobytes()
    if key in seen:
        return False, path
    seen.add(key)
    near_cache = _budget_cache(budget, "near_cache")
    base = _cached_list(near_cache, key, lambda: _near_empty(grid))
    if opp_fives is None:
        opp_fives = _cached_list(
            _budget_cache(budget, "opp_five_cache"), key,
            lambda: [q for q in _five_all_fast(grid, opp, base)
                     if not _foul_reason(grid, q, opp)])
    # 候选只与局面有关，同局面在 AND/OR 分支间会反复求，缓存后单结点只算一次；
    # 末层（depth==1）只找成五/成四——活三还要对手再应一手，末层已无深度可用。
    cand_cap = VCT_THREE_CAP if depth > 1 else 0
    cands = _cached_list(_budget_cache(budget, "vct_cand_cache"), key + bytes([cand_cap]),
                         lambda: _vct_candidates(grid, color, opp, base, opp_fives,
                                                 cap=cand_cap))
    for p, kind, payload in cands:
        if budget["nodes"] <= 0 or _out_of_time(deadline):
            return False, path
        if int(grid[p[1], p[0]]) != EMPTY:
            continue
        if banned and tuple(p) in banned:
            continue
        # 对手另有合法成五点且本手挡不住 → 对手直接连五，本手逼迫不成立
        if [q for q in opp_fives if q != p]:
            continue
        g2 = _place(grid, p, color)
        if kind == "five":
            return True, path + [{"move": p, "color": color, "kind": "five",
                                  "blocks": (), "fouls": {}, "reply": (),
                                  "methods": ("vct",), "win": (p,),
                                  "note": "落子成五"}]
        if kind == "four":
            wins = _five_points_after(g2, p[0], p[1], color)
            fouls = {q: _foul_reason(g2, q, opp) for q in wins}
            # 我方（黑方）自己在成五点上踩禁手就根本连不成五，"活四"便不成立；
            # 少了这道自检，会把"两处成五全是我方禁手"的假杀报成必胜。
            own = ({q: _foul_reason(g2, q, color) for q in wins}
                   if color == BLACK else {})
            real = [q for q in wins if not own.get(q)]
            node = {"move": p, "color": color, "kind": "four",
                    "blocks": tuple(wins), "fouls": {k: v for k, v in fouls.items() if v},
                    "reply": (), "methods": ("vct",), "win": tuple(wins), "note": ""}
            if len(real) >= 2:
                return True, path + [dict(node, note="落子成活四，两处合法成五点只能挡一路")]
            if not real:
                continue          # 成五点全是我方禁手，这记四换不来胜利
            legal = [q for q in real if not fouls.get(q)]
            if not legal:
                if not _opp_vcf_win(g2, color, opp, depth, deadline):
                    return True, path + [dict(node, note="唯一挡点为对手禁手，无合法应手")]
                continue
            q = legal[0]
            node["reply"] = (q,)
            node["note"] = f"冲四，对手挡在 {(q[0], q[1])} 后继续"
            ok, sub = _vct_search(_place(g2, q, opp), color, opp, depth - 1,
                                  budget, deadline, path + [node], seen, None)
            if ok:
                return True, sub
            continue
        # kind == "three"：活三威胁，对手必须挡两端（AND 关系）
        ends = [e for e in payload if int(g2[e[1], e[0]]) == EMPTY]
        free = [e for e in ends if not (opp == BLACK and _foul_reason(g2, e, opp))]
        node = {"move": p, "color": color, "kind": "three",
                "blocks": tuple(ends), "fouls": {}, "reply": (),
                "methods": ("vct",), "win": (), "note": ""}
        if not free:
            if not _opp_vcf_win(g2, color, opp, depth, deadline):
                return True, path + [dict(node, note="活三两端挡点均为对手禁手，无合法应手")]
            continue
        all_ok = True
        chosen = None
        for e in free:
            ok, sub = _vct_search(_place(g2, e, opp), color, opp, depth - 1,
                                  budget, deadline,
                                  path + [dict(node, reply=(e,),
                                               note=f"活三，对手挡在 {(e[0], e[1])} 后继续")],
                                  seen, None)
            if not ok:
                all_ok = False
                break
            if chosen is None:
                chosen = sub
        if all_ok and chosen is not None:
            return True, chosen
    return False, path


def _vct_line_sound(grid, color: int, path: list) -> bool:
    """回放整条 VCT 杀，确认每个"活三"节点当时对手都没有反四可走。

    活三算逼手的前提是对手必须立刻来挡。对手手里若有一手成四的手段，他大可
    不理会这记活三而先冲四：我方把活三做成活四还要一手，对手连五只需一手，
    于是"必胜"实为被反杀。搜索期逐结点验太贵（D1 档 50ms 预算扛不住），
    改为对搜出来的整条线复核一次，不合格就换根着重点重搜。
    """
    if not path:
        return False
    opp = BLACK if int(color) == WHITE else WHITE
    g = grid.copy()
    for step in path:
        mv = step.get("move") or ()
        if len(mv) != 2 or int(g[mv[1], mv[0]]) != EMPTY:
            return False
        if step.get("kind") == "three":
            g2 = g.copy()
            g2[mv[1], mv[0]] = color
            if _opp_four_ready(g2, opp):
                return False
        g[mv[1], mv[0]] = color
        # reply 在活三节点里是 (挡点,) 这种单元素元组，统一取成坐标
        rp = step.get("reply") or ()
        if isinstance(rp, (tuple, list)) and len(rp) == 1:
            rp = rp[0]
        if (isinstance(rp, (tuple, list)) and len(rp) == 2
                and all(isinstance(v, int) for v in rp)
                and int(g[rp[1], rp[0]]) == EMPTY):
            g[rp[1], rp[0]] = opp
    return True


def vct_sequence(grid, color: int = WHITE, depth: int = VCT_DEPTH,
                 nodes: int = VCT_NODES, max_ms: int = VCT_MS,
                 deadline: Optional[float] = None):
    """多步 VCT 杀棋评估，返回 info dict（``move``/``steps``/``path``/``reason``）或 None。

    与 ``catch_sequence`` 的 VCF 部分互为补充：VCF 只搜连续冲四，VCT 允许活三
    作为中间威胁手，能覆盖"双活三接冲四"等多手杀。
    """
    if grid is None or int(depth) <= 0:
        return None
    t0 = time.perf_counter()
    limit = (t0 + max(1, int(max_ms)) / 1000.0) if max_ms else None
    if deadline is not None:
        limit = deadline if limit is None else min(limit, deadline)
    budget = {"nodes": max(1, int(nodes))}
    opp = BLACK if int(color) == WHITE else WHITE
    best = None
    banned: list = []
    # 迭代加深：先浅后深，浅层先收官，省下预算给真正的多手杀。
    # 搜出的线要整线复核，根着是"假活三"就换根着重点重搜（最多 3 次）。
    for _attempt in range(3):
        best = None
        for d in range(2, max(2, int(depth)) + 1):
            seen: set = set()
            ok, seq = _vct_search(grid, int(color), opp, d, budget, limit, [], seen,
                                  None, tuple(banned))
            if ok:
                if _vct_line_sound(grid, int(color), seq):
                    best = seq
                    break
                banned.append(tuple(seq[0]["move"]))
            if budget["nodes"] <= 0 or _out_of_time(limit):
                break
        if best or budget["nodes"] <= 0 or _out_of_time(limit):
            break
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not best:
        return None
    first = dict(best[0])
    first["move"] = tuple(first["move"])
    first["steps"] = len(best)
    first["methods"] = ("vct",)
    first["path"] = tuple(dict(step) for step in best)
    first["elapsed_ms"] = round(elapsed, 1)
    first["timeout"] = False
    kinds = "".join({"five": "五", "four": "四", "three": "三"}.get(s.get("kind"), "?")
                    for s in best)
    first["reason"] = f"VCT 多步杀（威胁手 {'-'.join(kinds)}），共 {len(best)} 步成杀"
    first["blocks"] = tuple(best[-1].get("blocks") or ())
    first["fouls"] = dict(best[-1].get("fouls") or {})
    return first



def _double_three_points(grid, color: int, deadline: Optional[float] = None):
    """双活三逼禁杀点 ``{(col,row): info}``。

    判定口径（禁手原因统一取 ``analyze_move`` 单点判定，与 ``catch_points`` 同源）：
    白方落子后同时形成两条活三（两处必应点都必须堵，否则白成活四），
    而黑方两处必应点中至少一处是黑方禁手 → 黑方无法双防，白方胜势。
    """
    out: Dict[Tuple[int, int], dict] = {}
    if grid is None:
        return out
    opp = BLACK if color == WHITE else WHITE
    # 反杀校验前置：先取黑方现有合法成五点，白方落子最多只能挡掉其中一处
    opp_fives = [q for q in _five_all_fast(grid, opp)
                 if not _foul_reason(grid, q, opp)]
    for c, r in _near_empty(grid):
        if _out_of_time(deadline):
            break
        if int(grid[r, c]) != EMPTY:
            continue
        # 进攻方自身落点若为禁手则不可行（黑方走双活三路线时同样不得踩禁手）
        if color == BLACK and _foul_reason(grid, (c, r), color):
            continue
        if _line_own_max(grid, c, r, color) < 2:
            continue
        # 黑方另有未被白子挡掉的合法成五点 → 黑直接连五反杀，双活三不成立
        if [q for q in opp_fives if q != (c, r)]:
            continue
        g2 = grid.copy()
        g2[r, c] = color
        threes = _open_threes_after(grid, c, r, color)
        if len(threes) < 2:
            continue
        # 必应点：两条活三各自的两端空点（堵任意一端才能阻止成活四）
        must = []
        for t in threes:
            must.extend(t["ends"])
        must = [q for q in dict.fromkeys(must)
                if int(g2[q[1], q[0]]) == EMPTY]
        if not must:
            continue
        fouls = {q: _foul_reason(g2, q, opp) for q in must}
        foul_list = [q for q in must if fouls.get(q)]
        if not foul_list:
            continue
        # 反杀校验：黑方必应点含禁手，但黑方若自有连续冲四先杀，则白方根本没机会
        # 兑现双活三，不能报胜势（否则白方按此下会直接输棋）
        if _opp_vcf_win(g2, color, opp, 3, deadline):
            continue
        out[(c, r)] = {
            "reason": (f"白落此点形成双活三（{len(threes)} 条），黑方须在 "
                       f"{len(must)} 处必应点应对，其中 {len(foul_list)} 处为黑方"
                       f"禁手（{'+'.join(sorted(set(fouls[q] for q in foul_list)))}），"
                       f"无法双防"),
            "blocks": tuple(must),
            "fouls": {q: fouls[q] for q in foul_list},
            "methods": ("double_three",),
            "win": (),
        }
    return out


def catch_sequence(grid, color: int = WHITE, depth: int = VCF_DEPTH,
                   nodes: int = VCF_NODES, max_ms: int = CATCH_MS,
                   double_three: bool = True, vct: bool = True,
                   vct_depth: int = VCT_DEPTH, vct_nodes: int = VCT_NODES,
                   vct_ms: int = VCT_MS,
                   deadline: Optional[float] = None):
    """多步抓禁综合评估，返回 ``(info, 后续序列)``；无结论返回 ``(None, [])``。

    ``info`` 字段：``move`` 第一步、``steps`` 步数、``methods`` 手法
    （``("vcf",)`` VCF 连续冲四 / ``("double_three",)`` 双活三逼禁）、
    ``reason`` 说明、``blocks`` 必应点、``fouls`` 为禁手的必应点、``path`` 全序列、
    ``elapsed_ms`` 耗时、``timeout`` 是否因超时被截断（True 表示本帧不采纳结论）。
    """
    empty = (None, [])
    if grid is None:
        return empty
    if int(color) != WHITE:
        return empty  # 禁手只约束黑方，我方执黑不存在抓禁
    t0 = time.perf_counter()
    limit = (t0 + max(0, int(max_ms)) / 1000.0) if max_ms else None
    if deadline is not None:
        limit = deadline if limit is None else min(limit, deadline)
    budget = {"nodes": max(1, int(nodes))}
    # 迭代加深：先试 1 步（几乎零成本），逐步加深，避免深搜在死分支上烧预算
    path = None
    for step_depth in range(1, max(1, int(depth)) + 1):
        path = _vcf_search(grid, WHITE, BLACK, step_depth, budget, limit, [], set())
        if path or budget["nodes"] <= 0 or _out_of_time(limit):
            break
    elapsed = (time.perf_counter() - t0) * 1000.0
    if path:
        first = dict(path[0])
        first["move"] = tuple(first["move"])
        first["steps"] = len(path)
        first["methods"] = ("vcf",)
        first["path"] = tuple(dict(step) for step in path)
        first["elapsed_ms"] = round(elapsed, 1)
        first["timeout"] = False
        if (path[-1].get("fouls") or {}):
            first["reason"] = (f"VCF 连续冲四 {len(path)} 步逼迫，黑方挡点全为禁手，"
                               f"白方速胜")
        else:
            first["reason"] = (f"VCF 连续冲四 {len(path)} 步逼迫，黑方无法同时防守"
                               f"白方两处成五点，白方速胜")
        return first, path
    timed_out = _out_of_time(limit)
    if double_three and not timed_out:
        table = _double_three_points(grid, color, limit)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if table:
            key = min(table)
            info = dict(table[key])
            info["move"] = key
            info["steps"] = 1
            info["elapsed_ms"] = round(elapsed, 1)
            info["timeout"] = False
            info["path"] = ({k2: v2 for k2, v2 in info.items() if k2 != "path"},)
            return info, [info]
        # 双活三/ VCT 属"多搜一点"的可选阶段：它们把预算用光只说明没多找到什么，
        # 不能反过来把 VCF 已经得出的"无杀"结论改判成本帧超时。
    # 多步 VCT：VCF 只搜连续冲四，双活三点只覆盖"一手成双活三"，两者之间
    # 那些"活三接冲四""冲四接双活三"的多手杀由 VCT 补齐。预算单独切一块，
    # 免得 VCF 用尽本帧时间后 VCT 无米下锅；VCF/双活三已有结论时不再跑。
    if vct and not timed_out and int(vct_depth) > 0:
        remain = None if limit is None else (limit - time.perf_counter()) * 1000.0
        if remain is None or remain > 12.0:
            vct_limit = None if limit is None else min(
                limit, time.perf_counter() + max(1, int(vct_ms)) / 1000.0)
            info = vct_sequence(grid, color, depth=vct_depth, nodes=vct_nodes,
                                max_ms=vct_ms, deadline=vct_limit)
            if info:
                info["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                info["timeout"] = False
                return info, list(info.get("path") or [])
    if timed_out:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {"move": (), "steps": 0, "methods": (), "reason": "抓禁搜索超时，本帧跳过",
                "blocks": (), "fouls": {}, "path": (), "elapsed_ms": round(elapsed, 1),
                "timeout": True}, []
    return empty


# ------------------------------------------------------- 全盘连线（胜负判定用）
def max_lines(grid, color: int, min_len: int = FIVE) -> List[Tuple[Tuple[Tuple[int, int], ...], Tuple[int, int]]]:
    """该色所有极大连线（长度 >= min_len），元素为 (cells, (dc,dr))。"""
    if grid is None:
        return []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out: List[Tuple[Tuple[Tuple[int, int], ...], Tuple[int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            if int(grid[r, c]) != color:
                continue
            for dc, dr in DIRS:
                pc, pr = c - dc, r - dr
                if 0 <= pc < cols and 0 <= pr < rows and int(grid[pr, pc]) == color:
                    continue  # 只从线段起点开算，避免重复
                cells: List[Tuple[int, int]] = []
                cc, rr = c, r
                while 0 <= cc < cols and 0 <= rr < rows and int(grid[rr, cc]) == color:
                    cells.append((cc, rr))
                    cc += dc
                    rr += dr
                if len(cells) >= min_len:
                    out.append((tuple(cells), (dc, dr)))
    return out


# --------------------------------------------------------------- 兜底选点建议
_WEIGHTS = {5: 10 ** 7, 4: 10 ** 5, 3: 10 ** 4, 2: 10 ** 2, 1: 5}


def _shape_score(grid, c: int, r: int, color: int) -> int:
    """粗略棋形分：仅供引擎建议点被禁手排除后兜底选点，不参与正式判定。"""
    total = 0
    for dc, dr in DIRS:
        s = _window(grid, c, r, dc, dr, color, radius=REACH)
        center = REACH
        length = _run_len(s, center)
        if length >= 5:
            total += 10 ** 8
            continue
        lo, hi = _run_bounds(s, center)
        open_ends = 0
        if lo - 1 >= 0 and s[lo - 1] == _EMPTY:
            open_ends += 1
        if hi + 1 < len(s) and s[hi + 1] == _EMPTY:
            open_ends += 1
        weight = _WEIGHTS.get(length, 0)
        if open_ends == 0:
            weight = weight // 10
        elif open_ends >= 2:
            weight = weight * 2
        total += weight
    return total


def legal_move(grid, color: int = BLACK,
               banned: Sequence[Tuple[int, int]] = (),
               forbidden: Optional[Sequence[Tuple[int, int]]] = None) -> Optional[Tuple[int, int]]:
    """在合法点里挑一个棋形最好的落点（引擎建议点全为禁手时兜底）。

    ``forbidden`` 为 None 时按禁手规则现算黑方禁手点。
    """
    if grid is None:
        return None
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    ban = set(banned or ())
    if forbidden is None:
        fouls = set(forbidden_points(grid, color)) if color == BLACK else set()
    else:
        fouls = set(forbidden)
    opp = WHITE if color == BLACK else BLACK
    best: Optional[Tuple[int, int]] = None
    best_score = -1
    for r in range(rows):
        for c in range(cols):
            if int(grid[r, c]) != EMPTY:
                continue
            if (c, r) in ban or (c, r) in fouls:
                continue
            score = _shape_score(grid, c, r, color) * 10 + _shape_score(grid, c, r, opp) * 8
            if score > best_score:
                best, best_score = (c, r), score
    return best
