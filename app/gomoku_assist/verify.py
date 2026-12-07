"""引擎"必胜自评"的本地验证链（verify_win）。

设计原则：引擎的 ``+Mn`` / 高评分只是**候选结论**，本地必须用 ``renju`` 现有
VCF 连续冲四 / 双活三逼禁搜索复核后才算确认：

* 白方宣告必胜：必须存在合法杀棋路线（黑方挡点全为禁手或无合法应手），
  白方自身无禁手约束；
* 黑方宣告必胜：该路线**全程**不得出现任何黑方禁手点（三三 / 四四 / 长连），
  只要有一步踩禁手即判否定（Rapfi 在 rule=2 下实测会给出踩禁手的"必胜"）；
* 验证搜索超出时限预算且无结论：归入"未验证"，绝不冒充确认；
* 本地搜索否定：归入"不可靠"，不得再触发必胜提示。

显示层三档（``grade_label``）：
``已确认胜势（本地验证通过）`` / ``引擎自评 +Mn（未验证）`` / ``引擎自评（本地验证否定）``。
"""

from __future__ import annotations

import math
import re
import time
from typing import Dict, List, Optional, Tuple

from . import renju
from .board import BLACK, EMPTY, WHITE

STATUS_ABSENT = "absent"          # 未构成必胜宣告
STATUS_CONFIRMED = "confirmed"    # 本地验证通过 → 已确认胜势
STATUS_UNVERIFIED = "unverified"  # 本地无法确认（超时/预算耗尽）
STATUS_REFUTED = "refuted"        # 本地验证否定 → 不可靠
STATUS_DOWNGRADED = "downgraded"  # 引擎候选宣告不自洽 → 降级不采信

LABEL_CONFIRMED = "已确认胜势（本地验证通过）"
LABEL_UNVERIFIED = "引擎自评（未验证）"
LABEL_REFUTED = "引擎自评不可靠（本地验证否定）"
LABEL_DOWNGRADED = "引擎候选已降级（不采信）"

# 「引擎候选 + 自研裁决」双层参数：默认 12 线程 1s 取候选，仅待裁决时升档复核。
ENGINE_THREADS = 12
ENGINE_MEMORY_MB = 1024
ENGINE_BASE_MS = 1000     # 常规候选时限
ENGINE_DEEP_MS = 3000     # 候选待裁决时的升档复核时限
VERIFY_MS = 800           # 单次首点裁决的本地搜索时限

RATE_CAP = 99.0          # 胜率显示封顶，禁止出现 100%
RATE_FLOOR = 1.0         # 胜率下限，禁止出现 0% 的绝对表述
WINRATE_DECLARE = 99.0   # 达到该胜率即视为一处"必胜宣告"
_WINRATE_SCALE = 350.0   # 与 overlay 原 logistic 映射保持一致


def engine_rate(numeric: Optional[float] = None, mate: Optional[int] = None) -> float:
    """胜率换算：mate 一律取封顶/下限，数值分走 logistic，统一封顶 99%。"""
    try:
        m = int(mate or 0)
    except (TypeError, ValueError):
        m = 0
    if m:
        return RATE_CAP if m > 0 else RATE_FLOOR
    try:
        v = float(numeric or 0.0)
    except (TypeError, ValueError):
        v = 0.0
    v = max(-2000.0, min(2000.0, v))
    rate = 100.0 / (1.0 + math.exp(-v / _WINRATE_SCALE))
    return max(RATE_FLOOR, min(RATE_CAP, rate))


def mate_steps(info) -> int:
    """引擎自评的正向杀棋步数（``+Mn`` 中的 n）；无宣告返回 0。"""
    try:
        m = int(getattr(info, "mate", None) or 0)
    except (TypeError, ValueError):
        m = 0
    return m if m > 0 else 0


def declares_win(info) -> bool:
    """该次引擎评估是否构成"必胜宣告"（+Mn 或胜率≥99%）。"""
    if info is None:
        return False
    if mate_steps(info):
        return True
    return engine_rate(getattr(info, "numeric_eval", None)) >= WINRATE_DECLARE


def _result(status: str, note: str, steps: int = 0, elapsed: float = 0.0,
            label: str = "") -> dict:
    label = label or {STATUS_CONFIRMED: LABEL_CONFIRMED,
                      STATUS_UNVERIFIED: LABEL_UNVERIFIED,
                      STATUS_REFUTED: LABEL_REFUTED}.get(status, "")
    return {"status": status, "label": label, "note": str(note or ""),
            "steps": int(steps), "elapsed_ms": round(float(elapsed), 1)}


def _route_foul(grid, path, color: int) -> str:
    """沿杀棋路线逐子复演，返回首个禁手落点说明；全程合法返回空串。"""
    g = grid.copy()
    for idx, step in enumerate(path or (), 1):
        if isinstance(step, dict):
            mv, sc = step.get("move"), int(step.get("color", color) or color)
        else:
            mv, sc = step, int(color)
        if not mv:
            continue
        c, r = int(mv[0]), int(mv[1])
        if sc == int(color):
            reason = renju._foul_reason(g, (c, r), int(color))
            if reason:
                return f"第 {idx} 步 ({c},{r}) 构成{reason}"
        g[r, c] = sc
    return ""


def verify_win(grid, color: int, max_ms: Optional[int] = None,
               depth: Optional[int] = None, nodes: Optional[int] = None) -> dict:
    """本地验证 ``color`` 一方是否真的存在必胜路线（不复用引擎结论）。

    返回 dict：``status`` / ``label`` / ``note`` / ``steps`` / ``elapsed_ms``。
    """
    t0 = time.perf_counter()
    if grid is None:
        return _result(STATUS_UNVERIFIED, "无盘面可取，无法验证")
    color = int(color)
    max_ms = int(renju.CATCH_MS if max_ms is None else max_ms)
    depth = int(renju.VCF_DEPTH if depth is None else depth)
    nodes = int(renju.VCF_NODES if nodes is None else nodes)

    # 1) 直接成五点：最硬的确认，无需搜索
    five = [q for q in renju.five_all(grid, color)
            if not renju._foul_reason(grid, q, color)]
    if five:
        return _result(STATUS_CONFIRMED,
                       f"存在合法成五点 ({five[0][0]},{five[0][1]})，下一步即成五",
                       1, time.perf_counter() - t0)

    if color == WHITE:
        info, _path = renju.catch_sequence(
            grid, WHITE, depth=depth, nodes=nodes, max_ms=max_ms,
            double_three=True)
        elapsed = time.perf_counter() - t0
        if info and info.get("timeout"):
            return _result(STATUS_UNVERIFIED,
                           "本地抓禁搜索超时，未能完成验证", 0, elapsed)
        if info and info.get("move"):
            steps = int(info.get("steps") or 0) or 1
            methods = tuple(info.get("methods") or ())
            if "vct" in methods:
                kind = "VCT 多步杀"
            elif "double_three" in methods:
                kind = "双活三逼禁"
            else:
                kind = "VCF 连续冲四"
            return _result(STATUS_CONFIRMED,
                           f"本地 {kind} {steps} 步杀，黑方挡点无合法应手",
                           steps, elapsed)
        return _result(STATUS_REFUTED,
                       "本地 VCF / 抓禁搜索未找到白方合法杀棋路线", 0, elapsed)

    # 2) 黑方：VCF 搜索 + 全程禁手复核（黑方落子任一步踩禁手即否定）；
    #    VCF 无解再上多步 VCT——黑方的双活三/活三接冲四杀棋此前完全搜不到。
    deadline = time.perf_counter() + max_ms / 1000.0
    budget: Dict[str, object] = {"nodes": nodes}
    path = renju._vcf_search(grid, BLACK, WHITE, depth, budget, deadline, [], set())
    kind = "VCF 连续冲四"
    if not path and not renju._out_of_time(deadline):
        vct = renju.vct_sequence(grid, BLACK, depth=min(4, max(2, depth // 2)),
                                 nodes=max(200, nodes // 2),
                                 max_ms=max(20, int(max_ms * 0.6)),
                                 deadline=deadline)
        if vct and vct.get("path"):
            path = [dict(step) for step in vct["path"]]
            kind = "VCT 多步杀"
    elapsed = time.perf_counter() - t0
    if not path:
        if int(budget.get("nodes", 0) or 0) <= 0 or renju._out_of_time(deadline):
            return _result(STATUS_UNVERIFIED,
                           "本地验证搜索超出时限/节点预算，未能完成验证", 0, elapsed)
        return _result(STATUS_REFUTED,
                       "本地搜索未找到黑方不含禁手点的必胜路线", 0, elapsed)
    foul = _route_foul(grid, path, BLACK)
    if foul:
        return _result(STATUS_REFUTED,
                       f"黑方必胜路线含禁手点：{foul}", len(path), elapsed)
    return _result(STATUS_CONFIRMED,
                   f"黑方 {kind} {len(path)} 步杀，全程无禁手点", len(path), elapsed)


def grade_label(info, result: Optional[dict]) -> str:
    """三档显示文案；未构成必胜宣告时返回空串（不打扰普通形势提示）。"""
    status = str((result or {}).get("status") or "")
    if status == STATUS_CONFIRMED:
        # 渐进式两阶段会带自有文案（如“已确认杀（后台整线校验通过）”），
        # 未提供时沿用默认的三档文案，兼容既有单点/整线调用。
        return str((result or {}).get("label") or "") or LABEL_CONFIRMED
    if status == STATUS_DOWNGRADED:
        return LABEL_DOWNGRADED
    if not declares_win(info):
        return ""
    steps = mate_steps(info)
    tail = f" +M{steps}" if steps else ""
    if status == STATUS_UNVERIFIED:
        return f"引擎自评{tail}（未验证）" if steps else "引擎自评（未验证）"
    if status == STATUS_REFUTED:
        return f"引擎自评{tail}（本地验证否定）" if steps else LABEL_REFUTED
    return f"引擎自评{tail}（未验证）" if steps else ""


def verify_info(grid, color: int, info, max_ms: Optional[int] = None) -> dict:
    """按引擎评估决定是否需要验证；不构成必胜宣告返回 ``absent`` 占位。"""
    if not declares_win(info):
        return {"status": STATUS_ABSENT, "label": "", "note": "",
                "steps": 0, "elapsed_ms": 0.0}
    result = verify_win(grid, color, max_ms=max_ms)
    result["declared_steps"] = mate_steps(info)
    result["label"] = grade_label(info, result)
    return result


# ---------------------------------------------------------------------------
# 「引擎候选 + 自研裁决」双层求解
#   引擎只负责提出候选首点；该首点是否成立一律由本地强制链裁决（禁手闸门 →
#   成五 / 成四逼迫 / 成三逼迫续算）。引擎宣告 mate 但缺少评估支撑（Eval 空、
#   0 节点）或对侧复核同样宣称获胜时，一律降级为候选、不予采信。
# ---------------------------------------------------------------------------

def _stones_from_grid(grid, color: int) -> list:
    """把盘面转成引擎 BOARD 行：(x, y, side)，side=1 我方 / 2 对手。"""
    color = int(color)
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out = []
    for r in range(rows):
        for c in range(cols):
            v = int(grid[r, c])
            if v:
                out.append((c, r, 1 if v == color else 2))
    return out


def _forced_tail(grid, color: int, depth: int, nodes: int, max_ms: int,
                 deadline: Optional[float]):
    """从「由 color 行棋」的局面续算强制杀，返回 (路径 or None, 是否超时)。"""
    if depth <= 0 or max_ms <= 0:
        return None, False
    color = int(color)
    opp = WHITE if color == BLACK else BLACK
    if color == WHITE:
        info, path = renju.catch_sequence(
            grid, WHITE, depth=depth, nodes=nodes, max_ms=max_ms,
            double_three=True, vct=True, deadline=deadline)
        if info and info.get("timeout"):
            return None, True
        if info and info.get("move") and path:
            return [dict(s) for s in path], False
        return None, False
    budget = {"nodes": max(1, int(nodes))}
    path = renju._vcf_search(grid, color, opp, depth, budget, deadline, [], set())
    if path:
        return list(path), False
    if renju._out_of_time(deadline) or int(budget.get("nodes") or 0) <= 0:
        return None, True
    vct = renju.vct_sequence(
        grid, color, depth=min(4, max(2, depth // 2)),
        nodes=max(200, int(nodes) // 2),
        max_ms=max(20, int(max_ms * 0.6)), deadline=deadline)
    if vct and vct.get("path"):
        return [dict(s) for s in vct["path"]], False
    if renju._out_of_time(deadline):
        return None, True
    return None, False


def verify_move_win(grid, color: int, point, max_ms: Optional[int] = None,
                    depth: Optional[int] = None,
                    nodes: Optional[int] = None,
                    renju_rules: bool = True) -> dict:
    """校验「指定首点」是否构成 color 一方的必胜起点（自研裁决）。

    与 ``verify_win`` 的区别：不搜全盘候选，只在给定首点这条线上续算，用于裁决
    引擎候选首点。判据全部来自本地强制链：

    1. 首点必须是空点；黑方首点一律先过 ``renju.is_forbidden`` 禁手闸门；
    2. 首点直接成五 → 确认；
    3. 首点后对手仍有合法成五点 → 否定（逼迫不成立）；
    4. 首点成四：活四 → 确认；冲四则对手唯一挡点必应，挡后本地续算须仍成杀；
       唯一挡点为对手禁手且对手无连续冲四反杀 → 确认；
    5. 首点成活三：对手每个必应点挡后本地续算均须成杀；对手有反四手段则逼迫
       不成立，返回未验证；
    6. 首点既不成五、四、三 → 非强制手，返回未验证（不作否定）；
    7. 续算未找到杀路但预算未耗尽 → 同样只返回未验证：搜索没找到不等于证否。

    ``renju_rules`` 为 False（无禁手 / 纯五子棋规则）时跳过全部禁手判定。
    """
    t0 = time.perf_counter()

    def done(status: str, note: str, steps: int = 0) -> dict:
        return _result(status, note, int(steps), time.perf_counter() - t0)

    if grid is None:
        return done(STATUS_UNVERIFIED, "无盘面可取，无法校验首点")
    color = int(color)
    max_ms = int(renju.CATCH_MS if max_ms is None else max_ms)
    depth = int(renju.VCF_DEPTH if depth is None else depth)
    nodes = int(renju.VCF_NODES if nodes is None else nodes)
    renju_rules = bool(renju_rules)

    def foul(g, q, col) -> str:
        """禁手原因；无禁手规则下恒为空串。"""
        if not renju_rules:
            return ""
        return str(renju._foul_reason(g, q, col) or "")

    if not point:
        return done(STATUS_REFUTED, "未给出可校验的首点坐标")
    try:
        c, r = int(point[0]), int(point[1])
    except Exception:                       # noqa: BLE001
        return done(STATUS_REFUTED, f"首点坐标无法解析：{point!r}")
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    if not (0 <= c < cols and 0 <= r < rows):
        return done(STATUS_REFUTED, f"首点 ({c},{r}) 超出棋盘范围")
    if int(grid[r, c]) != EMPTY:
        return done(STATUS_REFUTED, f"首点 ({c},{r}) 已有子，非空点")

    # 1) 禁手闸门：黑方首点一律先过 renju.is_forbidden
    if color == BLACK and renju_rules:
        reason = foul(grid, (c, r), BLACK)
        if not reason and renju.is_forbidden(grid, c, r, BLACK):
            reason = "禁手"
        if reason:
            return done(STATUS_REFUTED,
                        f"首点 ({c},{r}) 构成黑方{reason}，落子即判负，不予采信")

    shape = renju.analyze_move(grid, c, r, color)
    g2 = grid.copy()
    g2[r, c] = color
    opp = WHITE if color == BLACK else BLACK
    if bool(shape.get("five")):
        return done(STATUS_CONFIRMED, f"首点 ({c},{r}) 直接成五", 1)

    opp_five = [q for q in renju.five_all(g2, opp) if not foul(g2, q, opp)]
    if opp_five:
        return done(STATUS_REFUTED,
                    f"首点后对手仍有合法成五点 ({opp_five[0][0]},{opp_five[0][1]})，"
                    f"先手连五，逼迫不成立")

    deadline = time.perf_counter() + max_ms / 1000.0

    def remain_ms() -> int:
        return max(0, int((deadline - time.perf_counter()) * 1000))

    # 2) 首点成四
    wins = [q for q in renju._five_points_after(g2, c, r, color)
            if bool(renju.analyze_move(g2, q[0], q[1], color).get("five"))]
    if wins:
        legal = [q for q in wins if not foul(g2, q, color)]
        if not legal:
            return done(STATUS_REFUTED,
                        f"首点成四，但成五点 {wins} 全为黑方禁手，连不成五")
        if len(legal) >= 2:
            return done(STATUS_CONFIRMED,
                        f"首点成四（活四，{len(legal)} 处合法成五点），对手只能挡一路", 2)
        q = legal[0]
        block_foul = foul(g2, q, opp)
        if block_foul:
            if renju._opp_vcf_win(g2, color, opp, depth, deadline):
                return done(STATUS_REFUTED,
                            f"唯一挡点 ({q[0]},{q[1]}) 为对手{block_foul}，"
                            f"但对手有连续冲四反杀")
            return done(STATUS_CONFIRMED,
                        f"首点成四，唯一挡点 ({q[0]},{q[1]}) 为对手{block_foul}，"
                        f"无合法应手", 2)
        if depth <= 1:
            return done(STATUS_UNVERIFIED, "首点成四，深度预算不足，未能续算")
        g3 = g2.copy()
        g3[q[1], q[0]] = opp
        tail, timed_out = _forced_tail(g3, color, depth - 1,
                                       max(1, nodes // 2), remain_ms(), deadline)
        if tail:
            return done(STATUS_CONFIRMED,
                        f"首点成四逼迫，对手挡 ({q[0]},{q[1]}) 后本地续算 "
                        f"{len(tail)} 步成杀", 1 + len(tail))
        if timed_out:
            return done(STATUS_UNVERIFIED, "首点成四后本地续算超出时限/节点预算")
        return done(STATUS_UNVERIFIED,
                    f"首点成四后对手挡在 ({q[0]},{q[1]})，本地续算未找到后续杀路"
                    f"（未证否，降级为未验证）")

    # 3) 首点成三
    threes = list(renju._open_threes_after(grid, c, r, color) or ())
    if not threes:
        return done(STATUS_UNVERIFIED,
                    f"首点 ({c},{r}) 不成五、不成四也不成活三，非强制手，"
                    f"强制链无法确认")
    if renju._opp_four_ready(g2, opp):
        return done(STATUS_UNVERIFIED,
                    f"首点 ({c},{r}) 仅成活三，但对手存在反四手段，逼迫不成立")
    must: List[Tuple[int, int]] = []
    for item in threes:
        ends = item.get("ends") if isinstance(item, dict) else None
        for e in ends or ():
            ec, er = int(e[0]), int(e[1])
            if (ec, er) == (c, r) or int(g2[er, ec]) != EMPTY:
                continue
            if (ec, er) not in must:
                must.append((ec, er))
    blocks = [e for e in must if not foul(g2, e, opp)]
    if not blocks:
        if renju._opp_vcf_win(g2, color, opp, depth, deadline):
            return done(STATUS_REFUTED,
                        f"首点成活三，必应点均为对手禁手，但对手有连续冲四反杀")
        return done(STATUS_CONFIRMED,
                    f"首点 ({c},{r}) 成活三，必应点均为对手禁手，无合法应手", 2)
    worst = 0
    for e in blocks:
        g3 = g2.copy()
        g3[e[1], e[0]] = opp
        tail, timed_out = _forced_tail(g3, color, depth - 1,
                                       max(1, nodes // 2), remain_ms(), deadline)
        if not tail:
            if timed_out:
                return done(STATUS_UNVERIFIED,
                            f"首点成活三，对手挡 ({e[0]},{e[1]}) 后本地续算超时")
            return done(STATUS_UNVERIFIED,
                        f"首点成活三，对手挡 ({e[0]},{e[1]}) 后本地续算未找到杀路"
                        f"（未证否，降级为未验证）")
        worst = max(worst, len(tail))
    return done(STATUS_CONFIRMED,
                f"首点 ({c},{r}) 成活三，{len(blocks)} 个必应点挡后本地均续算成杀",
                1 + worst)


def _mate_text(info) -> str:
    steps = mate_steps(info)
    return f"+M{steps}" if steps else "评估为正"


def candidate_downgrade_reason(info, opp_info=None) -> str:
    """引擎 mate 宣告的降级判据；返回空串表示宣告可进入裁决。"""
    if info is None:
        return "无引擎评估结果"
    if not declares_win(info):
        return ""
    text = str(getattr(info, "eval_text", "") or "").strip()
    nodes = int(getattr(info, "nodes", 0) or 0)
    if mate_steps(info) and not text:
        return ("引擎自报 mate 但 Eval 为空（零节点短路），宣告缺少评估支撑，"
                "降级为候选不采信")
    if mate_steps(info) and nodes <= 0:
        return "引擎自报 mate 但搜索节点为 0，无实质搜索支撑，降级为候选不采信"
    if declares_win(opp_info):
        return (f"对侧复核同样宣称获胜（对手 {_mate_text(opp_info)}），"
                f"引擎 mate 宣告不自洽，降级为候选不采信")
    return ""


# 有界 VCT 的预算与上限（放在 engine_candidate 之前，供其默认参数引用）
VCT_REPLY_CAP = 4          # 每一层对手应手枚举上限
VCT_DEPTH = 2              # 我方布置层数上限（2 = 首点布置 + 一层静手接续）
VCT_TOTAL_MS = 26000       # 单题 VCT 总预算（离线基准口径）
VCT_MAX_MS = 65000         # 单题硬上限（离线档放宽到 65s，实战档由 vct_ms 收窄）
VCT_PLY_MS = 500           # 单次引擎续算时限
VCT_TAIL_MS = 3000         # 分支尾段总预算（本地 VCT + 引擎拼线）
VCT_MAX_PLY = 11           # 尾段线路最长手数（双方合计）
VCT_MIN_MS = 220           # 剩余预算低于该值即停手
VCT_MAX_CALLS = 40         # 单题引擎调用次数上限（防分支爆炸拖死）
VCT_CALLS_PER_S = 8        # 每秒预算折算的调用次数（离线大预算档自动放宽）
VCT_LOCAL_NODES = 300000   # 本地 VCT 快路的搜索节点预算（过小会漏长杀）
VCT_BRANCH_MS = 6000       # 本地快路未证成时，引擎分支枚举另圈的预算
VCT_TOP_N = 8              # 引擎 top-N 候选（PV 前几手）并入首点枚举
VCT_LOCAL_ROOTS = 10       # 本地棋型首点上限（引擎首点不可用/需加宽覆盖时）
VCT_RECENT_ROOTS = 4       # 「对手上一步附近」攻击点上限
VCT_RECENT_RADIUS = 2      # 「对手附近」的切比雪夫半径
VCT_ROOTS_CAP = 22         # 单题首点枚举总上限（防首点枚举吃光预算）
VCT_DEEP_ROOTS = 8         # 前 N 个首点走完整层深，其余降档（保覆盖也保预算）
VCT_QUIET_LEFT = 3         # 尾段「静手接续」递归层数上限（连续布置手展开）
VCT_TAIL_FAST_MS = 600     # 尾段纯引擎 mate 快速判定的闸门预算
# 本地有界 VCT 的迭代加深阶梯：(层深, 节点上限, 预算占比)。宁可逐层加价，
# 也不给单一深度一次吃光预算——短杀在浅层就出结果，长杀才需要顶层。
VCT_LADDER = ((10, 200000, 0.12), (12, 500000, 0.16),
              (14, 900000, 0.24), (16, 1600000, 0.48))
ENGINE_VCT_MS = 3000       # 实时界面里 VCT 的默认预算
CAND_HARD_MS = 70000       # 单题硬墙钟上限：整条候选裁决链（含升档与 VCT）不得超此值


def screen_engine_candidate(grid, color: int, info, point=None, opp_info=None,
                            max_ms: Optional[int] = None,
                            depth: Optional[int] = None,
                            nodes: Optional[int] = None,
                            renju_rules: bool = True) -> dict:
    """引擎候选首点的完整裁决：指定首点校验 + 降级闸门。

    顺序是「先自研裁决、后降级闸门」：本地强制链确认的照常确认（引擎零节点
    短路但盘面确实成五的局面不会被误降级）；本地明确否定则否定；本地无法确认
    且引擎宣告本身不自洽（Eval 空 / 0 节点 / 对侧同样宣称获胜）时，降级为候选、
    不予采信。返回 dict 含 status / label / note / steps / move / downgrade / verify。
    """
    if info is None or not declares_win(info):
        return {"status": STATUS_ABSENT, "label": "", "note": "引擎未构成必胜宣告",
                "steps": 0, "elapsed_ms": 0.0, "move": None, "downgrade": "",
                "verify": None}
    move = point if point else getattr(info, "move", None)
    checked = None
    if move:
        checked = verify_move_win(grid, color, move, max_ms=max_ms,
                                  depth=depth, nodes=nodes,
                                  renju_rules=renju_rules)
    status = str((checked or {}).get("status") or STATUS_UNVERIFIED)
    note = str((checked or {}).get("note") or "引擎未给出首点")
    steps = int((checked or {}).get("steps") or 0)
    elapsed = float((checked or {}).get("elapsed_ms") or 0.0)
    downgrade = ""
    if status != STATUS_CONFIRMED:
        downgrade = candidate_downgrade_reason(info, opp_info)
        if downgrade:
            mv = f"({int(move[0])},{int(move[1])})" if move else "无"
            status = STATUS_DOWNGRADED
            note = f"{downgrade}；引擎首点 {mv}，本地裁决：{note}"
    return {"status": status,
            "label": grade_label(info, {"status": status}),
            "note": note, "steps": steps, "elapsed_ms": elapsed,
            "move": (int(move[0]), int(move[1])) if move else None,
            "downgrade": downgrade, "verify": checked}


def apply_engine_defaults(eng, threads: int = ENGINE_THREADS,
                          memory: int = ENGINE_MEMORY_MB) -> bool:
    """给引擎套用双层求解默认（12 线程 / 1024MB），返回线程设置是否成功。"""
    if eng is None:
        return False
    ok = False
    try:
        eng.set_threads(int(threads))
        ok = True
    except Exception:                       # noqa: BLE001
        ok = False
    try:
        eng.set_memory(int(memory))
    except Exception:                       # noqa: BLE001
        pass
    return ok


def engine_candidate(grid, color: int, eng,
                     base_ms: int = ENGINE_BASE_MS,
                     deep_ms: int = ENGINE_DEEP_MS,
                     verify_ms: Optional[int] = VERIFY_MS,
                     depth: Optional[int] = None,
                     nodes: Optional[int] = None,
                     vct: bool = True,
                     vct_ms: int = VCT_TOTAL_MS,
                     vct_reply_cap: int = VCT_REPLY_CAP,
                     vct_depth: int = VCT_DEPTH,
                     vct_ply_ms: int = VCT_PLY_MS,
                     vct_extra_roots: int = 6,
                     vct_last_point=None,
                     vct_local_roots: int = 0,
                     vct_escalate: bool = False) -> dict:
    """取一次引擎候选首点并裁决；仅在候选待裁决时升档复核。

    流程：默认 ``base_ms``（1s）取候选 → 本地裁决；若引擎宣告必胜但本地无法
    确认（待裁决），升档到 ``deep_ms`` 重取候选，并在同一档时限下做一次
    「对侧复核」（换对手执子再问一次），再带对侧结论重新裁决。

    返回 dict：``info`` / ``opp_info`` / ``opp_info_error`` / ``screen`` /
    ``escalated`` / ``threads`` / ``base_ms`` / ``deep_ms``。
    """
    blank = {"status": STATUS_ABSENT, "label": "", "note": "",
             "steps": 0, "elapsed_ms": 0.0, "move": None, "downgrade": "",
             "verify": None}
    out = {"info": None, "opp_info": None, "opp_info_error": "", "vct": None,
           "escalated": False, "threads": ENGINE_THREADS,
           "base_ms": int(base_ms), "deep_ms": int(deep_ms),
           "screen": dict(blank, note="无引擎可用")}
    if eng is None or grid is None:
        return out

    # 单题硬墙钟（含升档复核与有界 VCT）：超出剩余预算的环节一律不发起，
    # 宁可返回未验证，也不让单题拖过 30s。
    t_start = time.perf_counter()

    def left_ms() -> float:
        return CAND_HARD_MS - (time.perf_counter() - t_start) * 1000.0

    def ask(ms: int):
        try:
            eng.set_time_limit(int(ms))
        except Exception:                   # noqa: BLE001
            pass
        try:
            return eng.set_position(_stones_from_grid(grid, color), int(color),
                                    timeout=ms / 1000.0 + 30.0)
        except Exception:                   # noqa: BLE001
            return None

    def line_screen(inf, budget_ms: int) -> dict:
        """整线校验（拼线 + 逐手校验）；不通则内部回退单点裁决。"""
        return screen_engine_line(
            grid, int(color), inf, eng=eng,
            ply_ms=max(150, int(budget_ms) // 2),
            total_ms=max(1000, min(int(budget_ms) * 3,
                                   max(1000, int(left_ms() - 6000)))),
            max_ms=verify_ms, depth=depth, nodes=nodes)

    base = ask(int(base_ms))
    out["info"] = base
    first = line_screen(base, int(base_ms))
    out["line"] = first
    out["screen"] = first
    # 单点裁决与整线校验都没证成时，先退到「有界 VCT」：允许首点是非强制布置手，
    # 枚举对手应手后逐分支续算，只有全部分支都通过才采信首点。VCT 仍不成立再升档复核。
    if vct and first["status"] != STATUS_CONFIRMED and left_ms() > VCT_MIN_MS * 2:
        vct_res = screen_engine_vct(
            grid, int(color), base, eng=eng,
            reply_cap=int(vct_reply_cap), max_depth=int(vct_depth),
            ply_ms=int(vct_ply_ms),
            total_ms=int(max(VCT_MIN_MS * 2,
                             min(int(vct_ms), int(left_ms() - 3000)))),
            max_ms=verify_ms, depth=depth, nodes=nodes,
            extra_roots=int(vct_extra_roots),
            last_point=vct_last_point,
            local_roots=int(vct_local_roots))
        out["vct"] = vct_res
        if vct_res["status"] in (STATUS_CONFIRMED, STATUS_REFUTED):
            out["screen"] = vct_res
        else:
            out["screen"] = dict(first, vct_status=vct_res["status"],
                                 vct_note=vct_res["note"])
    escalate = bool(vct_escalate) or not bool(vct)
    if (escalate and base is not None and declares_win(base)
            and out["screen"]["status"] != STATUS_CONFIRMED):
        out["escalated"] = True
        deep = ask(int(deep_ms)) or base
        out["info"] = deep
        mv = getattr(deep, "move", None) or getattr(base, "move", None)
        opp = WHITE if int(color) == BLACK else BLACK
        opp_info = None
        if mv:
            g2 = grid.copy()
            g2[int(mv[1]), int(mv[0])] = int(color)
            try:
                eng.set_time_limit(int(deep_ms))
                opp_info = eng.set_position(_stones_from_grid(g2, opp), opp,
                                           timeout=deep_ms / 1000.0 + 30.0)
            except Exception as exc:        # noqa: BLE001
                out["opp_info_error"] = f"{type(exc).__name__}: {exc}"
                opp_info = None
        out["opp_info"] = opp_info
        second = screen_engine_line(
            grid, int(color), deep, eng=eng, opp_info=opp_info,
            ply_ms=max(200, int(deep_ms) // 2),
            total_ms=max(1500, int(deep_ms) * 3),
            max_ms=verify_ms, depth=depth, nodes=nodes)
        out["line"] = second
        out["screen"] = second
    try:
        eng.set_time_limit(int(base_ms))
    except Exception:                       # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------------------
# 引擎 PV 整线校验：迭代求解逐手取点拼线 + 逐手合法性 / 成五 / 反杀校验
#
# 单点证明只能覆盖"首点是强制手且本地续算能算通"的窄情形；对首点非强制、
# 或本地搜索算不动的题，引擎给的整条攻击线本身可以携带更多信息。这里把引擎
# 当成"线路生成器"，本地当成"线路校验器"：整线每一手都要过禁手闸门、成五
# 判定、必应点匹配、对手反杀复核，整线合法且最终成五才采信，否则回退单点裁决。
# ---------------------------------------------------------------------------
ENGINE_LINE_PLY_MS = 400        # 拼线时每一手给引擎的时限
ENGINE_LINE_TOTAL_MS = 4000     # 拼线的总预算
ENGINE_LINE_MAX_PLY = 15        # 线路最长手数（双方合计）


def _line_legal_fives(grid, points, color: int, renju_rules: bool = True) -> list:
    """从候选成五点里筛出 ``color`` 一方真正能落的点（黑方需过禁手闸门）。"""
    out = []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    for q in points or ():
        c, r = int(q[0]), int(q[1])
        if not (0 <= c < cols and 0 <= r < rows) or int(grid[r, c]) != EMPTY:
            continue
        if color == BLACK and renju_rules:
            if renju._foul_reason(grid, (c, r), BLACK):
                continue
            if renju.is_forbidden(grid, c, r, BLACK):
                continue
        out.append((c, r))
    return out


def _line_forcing(grid, move, color: int, renju_rules: bool = True) -> dict:
    """判断我方落子后是否构成强制手，返回 ``{"kind", "must", "must_raw", "threats"}``。

    * ``four``   : 形成单四，对手必应其唯一成五点；
    * ``dbl_four``: 形成双四（成五点≥2 处），对手无法全部封堵；
    * ``three``  : 只成活三，对手必应活三两端；
    * ``dbl_three``: 形成双活三（活三方向≥2），对手无法同时封堵；
    * ``""``     : 非强制手，整线不能作为证明。
    """
    c, r = int(move[0]), int(move[1])
    opp = WHITE if int(color) == BLACK else BLACK
    shape = renju.analyze_move(grid, c, r, int(color))
    raw = [tuple(q) for q in renju._five_points_after(grid, c, r, int(color))]
    if raw:
        kind = "dbl_four" if (len(raw) >= 2 or int(shape.get("fours") or 0) >= 2) else "four"
        return {"kind": kind, "must": _line_legal_fives(grid, raw, opp, renju_rules),
                "must_raw": raw, "threats": len(raw)}
    ends = []
    dirs = 0
    for item in renju._open_threes_after(grid, c, r, int(color)) or ():
        dirs += 1
        for q in item.get("ends") or ():
            q = (int(q[0]), int(q[1]))
            if q not in ends:
                ends.append(q)
    if ends:
        kind = "dbl_three" if (dirs >= 2 or int(shape.get("threes") or 0) >= 2) else "three"
        return {"kind": kind, "must": _line_legal_fives(grid, ends, opp, renju_rules),
                "must_raw": ends, "threats": dirs}
    return {"kind": "", "must": [], "must_raw": [], "threats": 0}


def verify_line(grid, color: int, points, max_ms: Optional[int] = None,
                allow_quiet_first: bool = False,
                depth: Optional[int] = None, nodes: Optional[int] = None,
                renju_rules: bool = True) -> dict:
    """校验一条完整攻击线（我方 / 对手交替，``points[0]`` 为我方）是否构成必胜证明。

    逐手校验内容：

    1. 落点合法（界内、空点），黑方每一手都要过 ``renju._foul_reason`` 禁手闸门；
    2. 我方每一手要么直接成五（整线终点），要么必须是强制手（成四逼迫 /
       成活三逼应），非强制手整线不成立；
    3. 对手每一手的应手必须落在必应点集合内，否则"逼迫链"断裂；
       对手若被逼到只能下禁手点（挡点全为禁手），判我方逼禁成立；
    4. 我方每一手之后，对手都不允许存在合法即时成五点；我方非四类强制手
       还要复核对手是否存在连续冲四反杀；
    5. 整线必须以我方成五（或对手挡点全禁）收尾，否则只算未验证，不算证否。
    """
    t0 = time.perf_counter()

    def done(status: str, note: str, steps: int = 0, **extra) -> dict:
        res = _result(status, note, int(steps), time.perf_counter() - t0)
        res.update(extra)
        return res

    if grid is None:
        return done(STATUS_UNVERIFIED, "无盘面可取，无法校验线路")
    color = int(color)
    opp = WHITE if color == BLACK else BLACK
    renju_rules = bool(renju_rules)
    max_ms = int(renju.CATCH_MS if max_ms is None else max_ms)
    depth = int(4 if depth is None else depth)
    nodes = int(renju.VCF_NODES if nodes is None else nodes)
    seq = [(int(p[0]), int(p[1])) for p in (points or ()) if p]
    if not seq:
        return done(STATUS_UNVERIFIED, "线路为空，无法校验")
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    deadline = t0 + max_ms / 1000.0
    g = grid.copy()
    our_moves = 0
    last_forcing = {"kind": "", "must": [], "must_raw": [], "threats": 0}
    pending: list = []          # 对手上一步造出的、我方下一手必须封堵的点
    for idx, (c, r) in enumerate(seq):
        side = color if idx % 2 == 0 else opp
        if not (0 <= c < cols and 0 <= r < rows):
            return done(STATUS_REFUTED, f"第 {idx + 1} 手 ({c},{r}) 超出棋盘范围",
                        our_moves, line=list(seq[:idx]))
        if int(g[r, c]) != EMPTY:
            return done(STATUS_REFUTED, f"第 {idx + 1} 手 ({c},{r}) 已有子，线路非法",
                        our_moves, line=list(seq[:idx]))
        shape = renju.analyze_move(g, c, r, side)
        if side == color:
            if pending and (c, r) not in pending:
                return done(STATUS_REFUTED,
                            f"第 {idx + 1} 手 ({c},{r}) 未封堵对手成五/冲四点 "
                            f"({pending[0][0]},{pending[0][1]})，整线不成立",
                            our_moves, line=list(seq[:idx]))
            if color == BLACK and renju_rules:
                reason = str(renju._foul_reason(g, (c, r), BLACK) or "")
                if not reason and renju.is_forbidden(g, c, r, BLACK):
                    reason = "禁手"
                if reason:
                    return done(STATUS_REFUTED,
                                f"第 {idx + 1} 手 ({c},{r}) 构成黑方{reason}禁手，整线不合法",
                                our_moves, line=list(seq[:idx]))
            if shape.get("overline") and color == BLACK and renju_rules:
                return done(STATUS_REFUTED,
                            f"第 {idx + 1} 手 ({c},{r}) 形成长连，黑方判负",
                            our_moves, line=list(seq[:idx]))
            g[r, c] = side
            our_moves += 1
            if shape.get("five"):
                if idx != len(seq) - 1:
                    return done(STATUS_REFUTED,
                                f"第 {idx + 1} 手已成的五后仍有 {len(seq) - idx - 1} 手多余",
                                our_moves, line=list(seq[:idx + 1]))
                return done(STATUS_CONFIRMED,
                            f"整线 {our_moves} 手全部合法，终点 ({c},{r}) 成五",
                            our_moves, line=list(seq[:idx + 1]), kind="five")
            if _line_legal_fives(g, renju.five_all(g, opp), opp, renju_rules):
                return done(STATUS_REFUTED,
                            f"第 {idx + 1} 手 ({c},{r}) 后对手仍有合法成五点，逼迫不成立",
                            our_moves, line=list(seq[:idx + 1]))
            forcing = _line_forcing(g, (c, r), color, renju_rules)
            last_forcing = forcing
            pending = []
            if not forcing["kind"]:
                if int(idx) == 0 and bool(allow_quiet_first):
                    # 有界 VCT 的布置首点：允许它不构成强制手（它的作用是抢先手/
                    # 补棋型），后续每一手仍须严格强制，终局仍须成五或逼禁。
                    continue
                return done(STATUS_UNVERIFIED,
                            f"第 {idx + 1} 手 ({c},{r}) 非强制手，线路不足以构成证明",
                            our_moves, line=list(seq[:idx + 1]))
            if not forcing["must"] and forcing["must_raw"]:
                return done(STATUS_CONFIRMED,
                            f"第 {idx + 1} 手 ({c},{r}) 后对手全部挡点均为禁手，逼禁成立",
                            our_moves, line=list(seq[:idx + 1]), kind="foul_trap")
            if forcing["kind"] == "three":
                if renju._opp_vcf_win(g, color, opp, min(4, max(2, depth)),
                                      min(deadline, time.perf_counter() + 0.05)):
                    return done(STATUS_REFUTED,
                                f"第 {idx + 1} 手 ({c},{r}) 后对手存在连续冲四反杀",
                                our_moves, line=list(seq[:idx + 1]))
            # 成杀终局只认「我方合法成五点 ≥ 2」：单个活三的两端延伸点也满足
            # must_raw≥2，但均非成五点，按必应点数判活四/双四会把活三误判成杀。
            my_fives = [q for q in renju.five_all(g, color)
                        if not (color == BLACK and renju_rules
                                and str(renju._foul_reason(g, q, BLACK) or ""))]
            if len(my_fives) >= 2 and not _line_legal_fives(
                    g, renju.five_all(g, opp), opp, renju_rules):
                return done(STATUS_CONFIRMED,
                            f"第 {idx + 1} 手 ({c},{r}) 后我方有 {len(my_fives)} 个合法成五点，"
                            f"对手一记只能封堵一处，终局成五不可避免",
                            our_moves, line=list(seq[:idx + 1]), kind="double_four")
            if idx == len(seq) - 1:
                return done(STATUS_UNVERIFIED,
                            f"线路止于第 {idx + 1} 手 ({c},{r})，未走到成五",
                            our_moves, line=list(seq[:idx + 1]))
            continue
        # 对手应手
        if side == BLACK and renju_rules and str(renju._foul_reason(g, (c, r), BLACK) or ""):
            return done(STATUS_CONFIRMED,
                        f"第 {idx + 1} 手 ({c},{r}) 为黑方唯一挡点且属禁手，逼禁成立",
                        our_moves, line=list(seq[:idx + 1]), kind="foul_trap")
        if shape.get("five"):
            return done(STATUS_REFUTED,
                        f"对手第 {idx + 1} 手 ({c},{r}) 反而成五，线路失效",
                        our_moves, line=list(seq[:idx + 1]))
        prev = (seq[idx - 1] if idx >= 1 else None)
        must = list(last_forcing.get("must") or [])
        double = str(last_forcing.get("kind") or "").startswith("dbl_")
        reply_fives = _line_legal_fives(g, renju.five_all(g, opp), opp, renju_rules)
        if must and (c, r) not in must:
            if not double:
                return done(STATUS_REFUTED,
                            f"对手第 {idx + 1} 手 ({c},{r}) 不在必应点集合内，逼迫链断裂",
                            our_moves, line=list(seq[:idx + 1]))
            if reply_fives:
                # 我方虽是双四/双活三，但对手另应一手即成冲四，我方被迫回防，威胁作废
                return done(STATUS_REFUTED,
                            f"对手第 {idx + 1} 手 ({c},{r}) 另造冲四反制，双威胁不足以速胜",
                            our_moves, line=list(seq[:idx + 1]))
            # 双四 / 双活三：对手无法全部封堵也未反制，允许其另寻应手，后续按强制手继续校验
        g[r, c] = side
        pending = list(reply_fives)
    return done(STATUS_UNVERIFIED, "线路走完仍未成五", our_moves, line=list(seq))


def engine_line(grid, color: int, eng, ply_ms: int = ENGINE_LINE_PLY_MS,
                total_ms: int = ENGINE_LINE_TOTAL_MS,
                max_ply: int = ENGINE_LINE_MAX_PLY) -> dict:
    """让引擎迭代求解，逐手取点拼出一条完整攻击线（不依赖引擎 PV 文本）。

    每一手都整盘重摆问一次引擎：轮到我方取我方着点，轮到对手取对手着点，
    直到我方成五或总预算耗尽。返回 ``points``（交替坐标）、``complete``、
    ``elapsed_ms``、``error``。
    """
    out = {"points": [], "plies": 0, "complete": False, "elapsed_ms": 0.0,
           "error": ""}
    if grid is None:
        out["error"] = "无盘面可取"
        return out
    if eng is None:
        out["error"] = "无引擎可用"
        return out
    t0 = time.perf_counter()
    deadline = t0 + max(100, int(total_ms)) / 1000.0
    color = int(color)
    opp = WHITE if color == BLACK else BLACK
    g = grid.copy()
    side = color
    for _ in range(max(2, int(max_ply))):
        remain_ms = (deadline - time.perf_counter()) * 1000.0
        if remain_ms <= 30:
            out["error"] = "拼线预算耗尽"
            break
        ms = int(min(ply_ms, remain_ms))
        try:
            eng.set_time_limit(ms)
        except Exception:                   # noqa: BLE001
            pass
        try:
            info = eng.set_position(_stones_from_grid(g, side), side,
                                    timeout=ms / 1000.0 + 30.0)
        except Exception as exc:            # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {exc}"
            break
        mv = getattr(info, "move", None)
        if not mv:
            out["error"] = "引擎未给出着点"
            break
        c, r = int(mv[0]), int(mv[1])
        if not (0 <= c < int(g.shape[1]) and 0 <= r < int(g.shape[0])):
            out["error"] = f"引擎着点越界 ({c},{r})"
            break
        if int(g[r, c]) != EMPTY:
            out["error"] = f"引擎着点 ({c},{r}) 已有子"
            break
        shape = renju.analyze_move(g, c, r, side)
        if shape.get("five") and side == opp:
            out["error"] = "对手在线路上先成五，线路无意义"
            break
        g[r, c] = side
        out["points"].append((c, r))
        out["plies"] = len(out["points"])
        if side == color and shape.get("five"):
            out["complete"] = True
            break
        side = opp if side == color else color
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return out


def _line_worth(grid, color: int, info=None, renju_rules: bool = True) -> bool:
    """是否值得为这条候选拼整线：引擎已宣告必胜，或首点本身是强制手（四/三）。"""
    if info is None or grid is None:
        return False
    if declares_win(info):
        return True
    mv = getattr(info, "move", None)
    if not mv:
        return False
    c, r = int(mv[0]), int(mv[1])
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    if not (0 <= c < cols and 0 <= r < rows) or int(grid[r, c]) != EMPTY:
        return False
    if int(color) == BLACK and renju_rules:
        if renju._foul_reason(grid, (c, r), BLACK):
            return False
        if renju.is_forbidden(grid, c, r, BLACK):
            return False
    g = grid.copy()
    g[r, c] = int(color)
    return bool(_line_forcing(g, (c, r), int(color), renju_rules)["kind"])


def screen_engine_line(grid, color: int, info, eng=None, opp_info=None,
                       ply_ms: int = ENGINE_LINE_PLY_MS,
                       total_ms: int = ENGINE_LINE_TOTAL_MS,
                       max_ply: int = ENGINE_LINE_MAX_PLY,
                       max_ms: Optional[int] = None,
                       depth: Optional[int] = None,
                       nodes: Optional[int] = None,
                       renju_rules: bool = True) -> dict:
    """整线校验优先采信：线路合法且终局成五才确认，否则回退单点裁决。"""
    if not _line_worth(grid, int(color), info, renju_rules):
        fallback = dict(screen_engine_candidate(
            grid, int(color), info, point=None, opp_info=opp_info, max_ms=max_ms,
            depth=depth, nodes=nodes, renju_rules=renju_rules))
        fallback.setdefault("line", [])
        fallback.setdefault("line_status", STATUS_ABSENT)
        fallback["line_note"] = "首点非强制手且引擎未宣告必胜，不拼整线"
        fallback.setdefault("source", "engine_candidate")
        return fallback
    line = engine_line(grid, int(color), eng, ply_ms=ply_ms, total_ms=total_ms,
                       max_ply=max_ply)
    checked = None
    if line["points"]:
        checked = verify_line(grid, int(color), line["points"], max_ms=max_ms,
                              depth=depth, nodes=nodes, renju_rules=renju_rules)
    if str((checked or {}).get("status") or "") == STATUS_CONFIRMED:
        move = line["points"][0] if line["points"] else None
        proof = [tuple(int(v) for v in pt) for pt in ((checked or {}).get("line") or [])]
        if not proof:
            proof = [tuple(int(v) for v in pt) for pt in line["points"][:1]]
        res = _result(STATUS_CONFIRMED,
                      f"PV 整线校验通过（校验 {len(proof)} 手 / 引擎线 {len(line['points'])} 手，"
                      f"逐手禁手/成五/反杀已验）："
                      + str((checked or {}).get("note") or ""),
                      int((checked or {}).get("steps") or 0),
                      float((checked or {}).get("elapsed_ms") or 0.0))
        res.update({"move": move, "downgrade": "", "verify": checked,
                    "source": "engine_line", "line": proof,
                    "engine_line": [tuple(int(v) for v in pt) for pt in line["points"]],
                    "line_kind": str((checked or {}).get("kind") or ""),
                    "line_status": STATUS_CONFIRMED, "line_elapsed_ms":
                    float(line.get("elapsed_ms") or 0.0),
                    "line_error": str(line.get("error") or "")})
        return res
    fallback = screen_engine_candidate(grid, int(color), info, point=None,
                                      opp_info=opp_info, max_ms=max_ms,
                                      depth=depth, nodes=nodes,
                                      renju_rules=renju_rules)
    fallback = dict(fallback)
    fallback["line"] = list(line["points"])
    fallback["line_status"] = str((checked or {}).get("status") or STATUS_ABSENT)
    fallback["line_note"] = str((checked or {}).get("note") or
                                line.get("error") or "线路未成形")
    fallback["line_elapsed_ms"] = float(line.get("elapsed_ms") or 0.0)
    fallback["line_error"] = str(line.get("error") or "")
    fallback.setdefault("source", "engine_candidate")
    return fallback


# ---------------------------------------------------------------------------
# 引擎驱动的有界 VCT：首点非强制手也尝试证明
#
# 单点裁决与整线校验都以「首点是强制手」为隐含前提。实战残局里正确的杀法
# 常常先下一手"做棋型"的布置手（不成五、不成四、不成活三），本地强制链与整线
# 拼线都进不去，这正是前两轮剩下的硬骨头。这里改成"假设—枚举—续算"：
#
# 1. 假设我方首点成立（含非强制布置手），只做合法性 + 黑方禁手闸门；
# 2. 枚举对手全部防守应手：局部棋型点集（按威胁评分排序）∪ 引擎首选应手，
#    去重后按上限截断；首点是强制手时改用必应点集（此时应手是穷举的）；
# 3. 每个应手分支调用引擎续算：引擎在该分支仍须宣告我方 +M，并拼出整线交给
#    ``verify_line`` 逐手过四项闸门（合法 / 黑方禁手 / 对手无更强反杀 /
#    终局成五或逼禁）；
# 4. 所有分支都通过才采信首点；任一分支被证否即否决首点；出现无法判定的
#    分支则整题归"未验证"（不冒充证否）。
#
# 有界：应手上限、层深上限、单题总预算，任一耗尽即返回 unverified；非强制
# 首点的应手集合是启发式枚举，结论统一标注 ``bounded=True``，不当作完整证明。
# ---------------------------------------------------------------------------
def _vct_placeable(grid, point, color: int, renju_rules: bool = True) -> bool:
    """该点能否由 ``color`` 合法落下（界内 + 空点 + 黑方禁手闸门）。"""
    if grid is None or point is None:
        return False
    c, r = int(point[0]), int(point[1])
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    if not (0 <= c < cols and 0 <= r < rows):
        return False
    if int(grid[r, c]) != EMPTY:
        return False
    if int(color) == BLACK and renju_rules:
        if renju._foul_reason(grid, (c, r), BLACK):
            return False
        if renju.is_forbidden(grid, c, r, BLACK):
            return False
    return True


def _vct_defense_points(grid, color: int, opp: int, cap: int,
                        renju_rules: bool = True) -> Tuple[List[Tuple[int, int]], int]:
    """枚举对手的防守应手（局部棋型点集），返回 ``(取前 cap 个, 候选总数)``。

    评分只看"该点对我方的破坏力 + 对对手自身的进攻价值"：我方在该点能成的
    棋型越强（成五 / 成四 / 活三），该点越是对手的首要防守点。
    """
    if grid is None:
        return [], 0
    scored = []
    for q in renju._near_empty(grid, 2) or ():
        c, r = int(q[0]), int(q[1])
        if not _vct_placeable(grid, (c, r), int(opp), renju_rules):
            continue            # 对手不会去下禁手点，不必枚举
        ours = renju._shape_score(grid, c, r, int(color))
        theirs = renju._shape_score(grid, c, r, int(opp))
        scored.append((ours * 10 + theirs * 8, (c, r)))
    scored.sort(key=lambda kv: -kv[0])
    cap = max(1, int(cap))
    return [p for _, p in scored[:cap]], len(scored)


def _vct_local_roots(grid, color: int, renju_rules: bool = True,
                     cap: int = 2) -> List[Tuple[int, int]]:
    """引擎首点不可用（非法 / 禁手）时，按棋型分补出本地候选首点。"""
    if grid is None:
        return []
    opp = WHITE if int(color) == BLACK else BLACK
    scored = []
    for q in renju._near_empty(grid, 2) or ():
        c, r = int(q[0]), int(q[1])
        if not _vct_placeable(grid, (c, r), int(color), renju_rules):
            continue
        shape = renju.analyze_move(grid, c, r, int(color))
        if shape.get("five"):
            scored.append((10 ** 9, (c, r)))
            continue
        ours = renju._shape_score(grid, c, r, int(color))
        theirs = renju._shape_score(grid, c, r, opp)
        bonus = 0
        if int(shape.get("fours") or 0):
            bonus += 10 ** 6
        elif int(shape.get("threes") or 0):
            bonus += 10 ** 4
        scored.append((ours * 10 + theirs * 6 + bonus, (c, r)))
    scored.sort(key=lambda kv: -kv[0])
    return [p for _, p in scored[:max(1, int(cap))]]


def _vct_pv_roots(grid, info, cap: int) -> List[Tuple[int, int]]:
    """把引擎 PV 前 ``cap`` 手转成首点候选（越界/已占/重复一律剔除）。"""
    if grid is None or info is None or int(cap) <= 0:
        return []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out: List[Tuple[int, int]] = []
    for tok in list(getattr(info, "pv", None) or ())[:int(cap)]:
        s = str(tok or "").strip().upper()
        if len(s) < 2:
            continue
        col = ord(s[0]) - ord("A")
        try:
            row = int(s[1:]) - 1
        except Exception:                   # noqa: BLE001
            continue
        if not (0 <= col < cols and 0 <= row < rows):
            continue
        if int(grid[row, col]) != EMPTY:
            continue
        q = (col, row)
        if q not in out:
            out.append(q)
    return out


def _vct_recent_roots(grid, color: int, anchor=None,
                      renju_rules: bool = True,
                      cap: int = VCT_RECENT_ROOTS) -> List[Tuple[int, int]]:
    """「对手上一步附近」的攻击点：以对手落点为锚，取邻域内我方最有价值的手。

    ``anchor`` 为空时退化为「对手棋型最强点」作锚（离线基准无落子历史时可复现
    同一来源），保证这条首点来源在实战与离线两档都能生效。
    """
    if grid is None:
        return []
    opp = WHITE if int(color) == BLACK else BLACK
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    pt = None
    if anchor is not None:
        try:
            pt = (int(anchor[0]), int(anchor[1]))
        except Exception:                   # noqa: BLE001
            pt = None
        if pt is not None and not (0 <= pt[0] < cols and 0 <= pt[1] < rows):
            pt = None
    if pt is None:
        best = -1
        for q in renju._near_empty(grid, 2) or ():
            c, r = int(q[0]), int(q[1])
            if int(grid[r, c]) != opp:
                continue
            sc = renju._shape_score(grid, c, r, opp)
            if sc > best:
                best, pt = sc, (c, r)
    if pt is None:
        return []
    rad = max(1, int(VCT_RECENT_RADIUS))
    scored = []
    for dc in range(-rad, rad + 1):
        for dr in range(-rad, rad + 1):
            c, r = pt[0] + dc, pt[1] + dr
            if not (0 <= c < cols and 0 <= r < rows):
                continue
            if int(grid[r, c]) != EMPTY:
                continue
            if not _vct_placeable(grid, (c, r), int(color), renju_rules):
                continue
            shape = renju.analyze_move(grid, c, r, int(color))
            if shape.get("five"):
                scored.append((10 ** 9, (c, r)))
                continue
            ours = renju._shape_score(grid, c, r, int(color))
            theirs = renju._shape_score(grid, c, r, opp)
            bonus = 0
            if int(shape.get("fours") or 0):
                bonus += 10 ** 6
            elif int(shape.get("threes") or 0):
                bonus += 10 ** 4
            # 附近的点额外加权：贴着对手上一步的做棋点，威胁转换最快
            near = (10 - (abs(dc) + abs(dr))) * 4
            scored.append((ours * 10 + theirs * 6 + bonus + near, (c, r)))
    scored.sort(key=lambda kv: -kv[0])
    return [p for _, p in scored[:max(1, int(cap))]]



def _vct_ask(grid, color: int, eng, ctx: dict):
    """请引擎为 ``color`` 出一手；返回 ``(info, err)``，预算不足返回 ``(None, 原因)``。"""
    if eng is None:
        return None, "无引擎可用"
    if int(ctx.get("calls") or 0) >= int(ctx.get("max_calls") or VCT_MAX_CALLS):
        return None, "引擎调用次数已达上限"
    remain_ms = (float(ctx["deadline"]) - time.perf_counter()) * 1000.0
    if remain_ms <= VCT_MIN_MS:
        return None, "VCT 总预算耗尽"
    ms = int(min(int(ctx.get("ply_ms") or VCT_PLY_MS), remain_ms))
    ctx["calls"] = int(ctx.get("calls") or 0) + 1
    try:
        eng.set_time_limit(ms)
    except Exception:                       # noqa: BLE001
        pass
    try:
        info = eng.set_position(_stones_from_grid(grid, int(color)), int(color),
                                timeout=ms / 1000.0 + 30.0)
    except Exception as exc:                # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    return info, ""


def _vct_quiet_point(note: str, seq):
    """从 ``verify_line`` 的"第 N 手非强制手"结论里取出断点索引与该手坐标。"""
    m = re.search(r"第\s*(\d+)\s*手\s*\((\d+)\s*,\s*(\d+)\)\s*非强制手", str(note or ""))
    if not m:
        return None
    idx = int(m.group(1)) - 1
    pt = (int(m.group(2)), int(m.group(3)))
    if 0 <= idx < len(seq):
        q = tuple(int(v) for v in seq[idx])
        if q == pt:
            return idx, pt
    for i, q in enumerate(seq):
        if tuple(int(v) for v in q) == pt:
            return i, pt
    return None


def _vct_pv_line(grid, color: int, info, renju_rules: bool = True):
    """把引擎 PV 直接当线路（逐手剔掉非法/已占/越界），供尾段快路使用。"""
    if grid is None or info is None:
        return []
    rows, cols = int(grid.shape[0]), int(grid.shape[1])
    out: List[Tuple[int, int]] = []
    for c, r in _vct_pv_roots(grid, info, len(getattr(info, "pv", None) or ())):
        if not (0 <= c < cols and 0 <= r < rows):
            continue
        if int(grid[r, c]) != EMPTY:
            continue
        out.append((c, r))
    if len(out) < 2:
        return []
    return out


def _vct_tail(grid, color: int, eng, ctx: dict,
              renju_rules: bool = True) -> dict:
    """分支尾段：先本地跑有界 VCT / VCF，再让引擎拼线复核。

    顺序：本地强制链最懂"每手必须强制"，命中就交给 ``verify_line`` 逐手过四项
    闸门；本地不成再问引擎。引擎在该分支不宣告必胜时**不再直接证否**——非强制
    首点的对手应手是启发式枚举，宣告不到只说明这支算不出，不等于杀法被防住，
    一律退回未验证（超预算/算不出都不冒充否定，也不冒充成功）。
    """
    color = int(color)
    opp = WHITE if color == BLACK else BLACK
    remain_ms = (float(ctx["deadline"]) - time.perf_counter()) * 1000.0
    local_ms = int(min(int(ctx.get("tail_ms") or VCT_TAIL_MS),
                       max(0.0, remain_ms - 150.0)))
    seq = None
    if local_ms > VCT_MIN_MS:
        seq = _vct_local_line(grid, color, int(local_ms), ctx)
    if seq:
        checked = verify_line(grid, int(color), seq,
                              max_ms=ctx.get("verify_ms"), depth=ctx.get("depth"),
                              nodes=ctx.get("nodes"), renju_rules=renju_rules)
        st = str(checked.get("status") or STATUS_UNVERIFIED)
        if st == STATUS_REFUTED and "非强制手" in str(checked.get("note") or ""):
            # 线只是「某手不强制」而断：这是线路不合格，不是首点被防住，
            # 不据此证否整支，继续问引擎（静手接续已在下面处理）。
            st = STATUS_UNVERIFIED
        if st in (STATUS_CONFIRMED, STATUS_REFUTED):
            return {"status": st, "note": str(checked.get("note") or ""),
                    "line": [tuple(int(v) for v in p)
                             for p in (checked.get("line") or seq)],
                    "kind": str(checked.get("kind") or ""), "via": "local"}
        # 静手接续：线在某个「非强制手」处被闸门挡下时，不再直接放弃——把该手
        # 当作新的布置首点，对它继续做有界 VCT（对手应手枚举 + 逐分支续算）。
        quiet = _vct_quiet_point(str(checked.get("note") or ""), seq)
        if quiet is not None and int(ctx.get("quiet_left") or 0) > 0:
            qidx, qpt = quiet
            ctx["quiet_left"] = int(ctx.get("quiet_left") or 0) - 1
            sub = _vct_node(grid, int(color), eng, ctx, 1, renju_rules,
                            root=False, force_point=qpt)
            ctx["quiet_left"] = int(ctx.get("quiet_left") or 0) + 1
            st2 = str(sub.get("status") or "")
            if st2 in (STATUS_CONFIRMED, STATUS_REFUTED):
                head = [tuple(int(v) for v in p) for p in seq[:qidx]]
                body = [tuple(int(v) for v in p) for p in (sub.get("line") or [])]
                return {"status": st2,
                        "note": (f"第 {qidx + 1} 手 ({qpt[0]},{qpt[1]}) 为布置手，"
                                 f"自该手起续做有界 VCT：{sub.get('note') or ''}"),
                        "line": head + body,
                        "kind": str(sub.get("kind") or ""), "via": "quiet_chain"}
    # 本地没成线：问引擎。引擎不宣告我方必胜时只算「这支算不出」，一律未验证——
    # 非强制首点的对手应手是启发式枚举，宣告不到不等于杀法被防住。
    info, err = _vct_ask(grid, int(color), eng, ctx)
    if info is None:
        return {"status": STATUS_UNVERIFIED, "note": f"引擎续算无应答（{err}）",
                "line": [], "kind": ""}
    if not declares_win(info):
        return {"status": STATUS_UNVERIFIED,
                "note": "该应手后引擎不宣告我方必胜、本地亦未成线（未证否）",
                "line": [], "kind": ""}

    # 尾段快路（纯引擎 mate 快速判定 + 短闸门）：引擎已宣告必胜且给得出 PV 时，
    # 直接把 PV 当线路，只用短预算过一遍闸门。预算紧张时不至于只能空手返回；
    # 闸门口径不放松——仍只认合法成五点/逼禁/双四，通过才采信。
    fast = _vct_pv_line(grid, int(color), info, renju_rules)
    if fast:
        fast_ms = int(min(VCT_TAIL_FAST_MS,
                          max(VCT_MIN_MS,
                              (float(ctx["deadline"]) - time.perf_counter()) * 1000.0)))
        checked = verify_line(grid, int(color), fast, max_ms=fast_ms,
                              depth=ctx.get("depth"), nodes=ctx.get("nodes"),
                              renju_rules=renju_rules)
        if str(checked.get("status") or "") == STATUS_CONFIRMED:
            return {"status": STATUS_CONFIRMED,
                    "note": f"引擎 PV 直判过闸门（{checked.get('note') or ''}）",
                    "line": [tuple(int(v) for v in p)
                             for p in (checked.get("line") or fast)],
                    "kind": str(checked.get("kind") or ""), "via": "pv_fast"}

    # 本地没搜到 / 搜到但未定论：用引擎拼线补一手，仍然逐手过闸门
    remain_ms = (float(ctx["deadline"]) - time.perf_counter()) * 1000.0
    total_ms = int(min(int(ctx.get("tail_ms") or VCT_TAIL_MS), remain_ms))
    if total_ms <= VCT_MIN_MS:
        return {"status": STATUS_UNVERIFIED,
                "note": "尾段预算不足（本地未成线，引擎拼线未发起）",
                "line": [], "kind": ""}
    line = engine_line(grid, int(color), eng,
                       ply_ms=max(120, total_ms // 4), total_ms=total_ms,
                       max_ply=int(ctx.get("max_ply") or VCT_MAX_PLY))
    if not line.get("points"):
        return {"status": STATUS_UNVERIFIED,
                "note": f"续算未拼出线路（{line.get('error') or '未知原因'}）",
                "line": [], "kind": ""}
    checked = verify_line(grid, int(color), line["points"],
                          max_ms=ctx.get("verify_ms"), depth=ctx.get("depth"),
                          nodes=ctx.get("nodes"), renju_rules=renju_rules)
    status = str(checked.get("status") or STATUS_UNVERIFIED)
    return {"status": status, "note": str(checked.get("note") or ""),
            "line": [tuple(int(v) for v in p)
                     for p in (checked.get("line") or line["points"])],
            "kind": str(checked.get("kind") or ""), "via": "engine"}


def _vct_expand(grid, color: int, path_steps, renju_rules: bool = True):
    """把本地搜索回的我方威胁手序列展开成"我方 / 对手"交替的完整线路。

    ``path_steps`` 既可以是 ``[(c, r), ...]`` 纯着手序列，也可以是
    ``renju._vct_search`` 回的步骤字典列表（含 ``blocks`` 提示）。每一手按下该手
    形成的必应点补出对手应手；同一手存在多个必应点时按深度优先尝试，直到能
    一路拼到成五 / 逼禁 / 活四收尾，拼不通就回溯换一个应手。
    """
    if not path_steps:
        return None
    color = int(color)
    opp = WHITE if color == BLACK else BLACK
    moves = []
    hints = []
    for step in path_steps:
        if isinstance(step, dict):
            mv = step.get("move")
            moves.append((int(mv[0]), int(mv[1])))
            hints.append([(int(b[0]), int(b[1]))
                          for b in (step.get("blocks") or ())])
        else:
            moves.append((int(step[0]), int(step[1])))
            hints.append([])
    rows, cols = int(grid.shape[0]), int(grid.shape[1])

    def legal(g, q):
        return 0 <= q[0] < cols and 0 <= q[1] < rows and int(g[q[1], q[0]]) == EMPTY

    def walk(g, idx, line):
        if idx >= len(moves):
            return None
        q = moves[idx]
        if not legal(g, q):
            return None
        c, r = q
        g[r, c] = color
        line.append(q)
        if renju.analyze_move(g, c, r, color).get("five"):
            return list(line)
        fr = _line_forcing(g, (c, r), color, renju_rules)
        must = [tuple(int(v) for v in pt) for pt in (fr.get("must") or ())]
        raw = [tuple(int(v) for v in pt) for pt in (fr.get("must_raw") or ())]
        if not must:
            if raw:
                return list(line)            # 对手挡点全为禁手 / 无法封堵
            g[r, c] = EMPTY
            line.pop()
            return None
        if idx == len(moves) - 1:
            # 末手：双四 / 活四由 verify_line 的终局闸门判定
            return list(line)
        # 应手优先取搜索自己的假设，其余必应点按 DFS 依次尝试
        cands = [pt for pt in hints[idx] if pt in must]
        cands += [pt for pt in must if pt not in cands]
        for resp in cands:
            if not legal(g, resp):
                continue
            g[resp[1], resp[0]] = opp
            line.append(resp)
            got = walk(g, idx + 1, line)
            if got:
                return got
            line.pop()
            g[resp[1], resp[0]] = EMPTY
        g[r, c] = EMPTY
        line.pop()
        return None

    return walk(grid.copy(), 0, [])


def _vct_local_line(grid, color: int, budget_ms: int, ctx: dict):
    """本地有界 VCT / VCF 搜一条杀法，返回交替线路（我方首手起）或 None。"""
    depth = int(ctx.get("local_depth") or 8)
    nodes = int(ctx.get("local_nodes") or 12000)
    renju_rules = bool(ctx.get("renju_rules", True))
    seq = None
    try:
        found = renju.vct_sequence(grid, int(color), depth=depth, nodes=nodes,
                                   max_ms=max(VCT_MIN_MS, int(budget_ms * 0.6)))
    except Exception:                       # noqa: BLE001
        found = None
    if found and found.get("path"):
        seq = list(found["path"])
    if seq:
        line = _vct_expand(grid, int(color), seq, renju_rules)
        if line:
            return line
    try:
        info, path = renju.catch_sequence(
            grid, int(color), max_ms=max(VCT_MIN_MS, int(budget_ms * 0.4)),
            vct=bool(int(color) == WHITE), vct_depth=depth, vct_nodes=nodes,
            vct_ms=max(VCT_MIN_MS, int(budget_ms * 0.35)))
    except Exception:                       # noqa: BLE001
        return None
    if not info or not info.get("move") or info.get("timeout"):
        return None
    head = tuple(int(v) for v in info["move"])
    moves = [head]
    for step in (path or ()):
        q = step.get("move") if isinstance(step, dict) else step
        if q is None:
            continue
        q = tuple(int(v) for v in q)
        if q not in moves:
            moves.append(q)
    return _vct_expand(grid, int(color), moves, renju_rules)


def _vct_node(grid, color: int, eng, ctx: dict, depth_left: int,
              renju_rules: bool = True, root: bool = True,
              force_point=None) -> dict:
    """VCT 单节点：我方一手 + 对手应手枚举 + 逐分支续算。"""
    def res(status: str, note: str, line=None, **extra) -> dict:
        out = {"status": status, "note": str(note or ""),
               "line": [tuple(int(v) for v in p) for p in (line or [])]}
        out.update(extra)
        return out

    if (float(ctx["deadline"]) - time.perf_counter()) * 1000.0 <= VCT_MIN_MS:
        return res(STATUS_UNVERIFIED, "VCT 总预算耗尽，分支未验证完")

    if force_point is not None:
        move = (int(force_point[0]), int(force_point[1]))
    else:
        info, err = _vct_ask(grid, int(color), eng, ctx)
        if info is None:
            return res(STATUS_UNVERIFIED, f"引擎无应答，无法取候选首点（{err}）")
        if not declares_win(info):
            if root:
                return res(STATUS_ABSENT, "引擎未构成必胜宣告，无候选首点可假设")
            # 非根节点引擎宣告不到只说明这支算不出，不据此证否（未验证）。
            return res(STATUS_UNVERIFIED,
                       "该应手后引擎不宣告我方必胜（未证否）")
        mv = getattr(info, "move", None)
        if not mv:
            return res(STATUS_UNVERIFIED, "引擎未给出着点")
        move = (int(mv[0]), int(mv[1]))

    if not _vct_placeable(grid, move, int(color), renju_rules):
        return res(STATUS_REFUTED,
                   f"首点 ({move[0]},{move[1]}) 非法或构成黑方禁手，不可采信")
    shape = renju.analyze_move(grid, move[0], move[1], int(color))
    g1 = grid.copy()
    g1[move[1], move[0]] = int(color)
    if shape.get("five"):
        return res(STATUS_CONFIRMED, f"({move[0]},{move[1]}) 直接成五",
                   [move], kind="five", branches=[])
    opp = WHITE if int(color) == BLACK else BLACK
    opp_fives = _line_legal_fives(g1, renju.five_all(g1, opp), opp, renju_rules)
    if opp_fives:
        return res(STATUS_REFUTED,
                   f"({move[0]},{move[1]}) 落子后对手可直接成五 "
                   f"({opp_fives[0][0]},{opp_fives[0][1]})，杀法不成立")

    forcing = _line_forcing(g1, move, int(color), renju_rules)
    exhaustive = bool(forcing.get("kind"))
    if exhaustive:
        raw = [tuple(int(v) for v in q) for q in (forcing.get("must_raw") or ())]
        replies = [tuple(int(v) for v in q) for q in (forcing.get("must") or ())]
        if raw and not replies:
            return res(STATUS_CONFIRMED,
                       f"({move[0]},{move[1]}) 后对手全部挡点均为禁手，逼禁成立",
                       [move], kind="foul_trap", branches=[])
        if str(forcing.get("kind")) == "three":
            if renju._opp_vcf_win(g1, int(color), opp, 4,
                                  min(float(ctx["deadline"]),
                                      time.perf_counter() + 0.05)):
                return res(STATUS_REFUTED,
                           f"({move[0]},{move[1]}) 后对手存在连续冲四反杀")
        total_cand = len(replies)
    else:
        replies, total_cand = _vct_defense_points(
            g1, int(color), opp, ctx.get("reply_cap") or VCT_REPLY_CAP, renju_rules)
        ctx["bounded"] = True
        # 引擎首选应手：补上局部棋型点集之外的防守（只在根层问一次，防分支爆炸）
        if root and int(ctx.get("calls") or 0) < int(ctx.get("max_calls") or VCT_MAX_CALLS):
            info_r, _err = _vct_ask(g1, opp, eng, ctx)
            mv_r = getattr(info_r, "move", None) if info_r is not None else None
            if mv_r:
                q = (int(mv_r[0]), int(mv_r[1]))
                if q not in replies and _vct_placeable(g1, q, opp, renju_rules):
                    replies.insert(0, q)
                    total_cand += 1
    cap = max(1, int(ctx.get("reply_cap") or VCT_REPLY_CAP))
    replies = replies[:cap]
    if not replies:
        return res(STATUS_UNVERIFIED,
                   f"({move[0]},{move[1]}) 后枚举不到对手合法应手，无法验证")
    covered = (total_cand <= len(replies))
    branches = []
    fail = None
    uncertain = None
    first_line = []
    for q in replies:
        g2 = g1.copy()
        g2[q[1], q[0]] = opp
        if int(depth_left) > 1:
            sub = _vct_node(g2, int(color), eng, ctx, int(depth_left) - 1,
                            renju_rules, root=False)
        else:
            sub = _vct_tail(g2, int(color), eng, ctx, renju_rules)
        branches.append({"reply": q, "status": str(sub.get("status") or ""),
                         "note": str(sub.get("note") or "")[:90]})
        st = str(sub.get("status") or "")
        if st == STATUS_CONFIRMED:
            if not first_line:
                first_line = [move, q] + list(sub.get("line") or [])
        elif st == STATUS_REFUTED:
            fail = (q, sub)
            break
        else:
            uncertain = (q, sub)
        if (float(ctx["deadline"]) - time.perf_counter()) * 1000.0 <= VCT_MIN_MS:
            uncertain = uncertain or (q, {"note": "总预算耗尽"})
            break
    extra = {"branches": branches, "covered": covered,
             "exhaustive": exhaustive, "replies": len(replies),
             "cand_total": int(total_cand)}
    if fail is not None:
        q, sub = fail
        return res(STATUS_REFUTED,
                   f"对手应手 ({q[0]},{q[1]}) 分支失败：{sub.get('note') or ''}",
                   [move], **extra)
    if uncertain is not None:
        q, sub = uncertain
        return res(STATUS_UNVERIFIED,
                   f"对手应手 ({q[0]},{q[1]}) 分支无法判定：{sub.get('note') or ''}",
                   [move], **extra)
    note = (f"({move[0]},{move[1]}) "
            + ("为强制手，" if exhaustive else "为非强制布置手，")
            + f"对手 {len(replies)} 个应手分支逐一续算均仍为我方 +M 且整线过闸门"
            + ("" if covered else f"（应手候选共 {total_cand} 个，按上限截取 {len(replies)} 个）"))
    return res(STATUS_CONFIRMED, note, first_line, kind="vct", **extra)


def screen_engine_vct(grid, color: int, info=None, eng=None, point=None,
                      reply_cap: int = VCT_REPLY_CAP,
                      max_depth: int = VCT_DEPTH,
                      ply_ms: int = VCT_PLY_MS,
                      total_ms: int = VCT_TOTAL_MS,
                      max_ms: Optional[int] = None,
                      depth: Optional[int] = None,
                      nodes: Optional[int] = None,
                      renju_rules: bool = True,
                      extra_roots: int = 1,
                      last_point=None,
                      local_roots: int = 0) -> dict:
    """引擎驱动的有界 VCT 屏选：首点可以不是强制手。

    返回 dict 含 ``status`` / ``label`` / ``note`` / ``move`` / ``line`` /
    ``branches`` / ``bounded`` / ``calls`` / ``elapsed_ms`` / ``source``。
    ``bounded=True`` 表示应手枚举是启发式集合（非强制首点），结论不等于
    完整证明；``covered`` 表示枚举未因上限被截断。
    """
    t0 = time.perf_counter()
    total_ms = max(VCT_MIN_MS * 2, min(int(total_ms), int(VCT_MAX_MS)))
    ctx = {"deadline": t0 + total_ms / 1000.0,
           "ply_ms": max(120, int(ply_ms)),
           "tail_ms": max(250, int((ply_ms or VCT_PLY_MS) * VCT_TAIL_MS / VCT_PLY_MS)),
           "reply_cap": max(1, int(reply_cap)),
           "max_calls": max(int(VCT_MAX_CALLS),
                         int(total_ms) // 1000 * int(VCT_CALLS_PER_S)),
           "calls": 0, "bounded": False,
           "max_ply": VCT_MAX_PLY,
           "local_depth": 8, "local_nodes": 12000,
           "quiet_left": int(VCT_QUIET_LEFT),
           "renju_rules": bool(renju_rules),
           "verify_ms": max_ms, "depth": depth, "nodes": nodes}

    def done(status: str, note: str, **extra) -> dict:
        res = _result(status, note, 0, time.perf_counter() - t0)
        res.update({"move": None, "line": [], "branches": [], "bounded": False,
                    "calls": int(ctx.get("calls") or 0),
                    "source": "engine_vct",
                    "ladder": list(ctx.get("ladder") or []),
                    "trace": list(ctx.get("trace") or []),
                    "trials": [tuple(int(v) for v in q)
                               for q in (ctx.get("trials") or [])]})
        res.update(extra)
        return res

    if grid is None:
        return done(STATUS_UNVERIFIED, "无盘面可取，VCT 无法启动")
    if renju_rules is not None:
        ctx["renju_rules"] = bool(renju_rules)

    # 快路：本地有界 VCT / VCF 先在整盘上搜一条杀线。它不要求首点是强制手，
    # 天然覆盖「非强制布置手」，且比逐分支问引擎便宜；线搜出来后仍要过
    # verify_line 的四项闸门（含活四/双四终局）才采信，通不过就继续走引擎分支。
    local_note = ""
    rungs = []
    ladder_ms = int(total_ms * 0.75)
    for rung_depth, rung_nodes, rung_frac in VCT_LADDER:
        remain_ms = int((float(ctx["deadline"]) - time.perf_counter()) * 1000.0)
        if remain_ms <= VCT_MIN_MS * 2:
            break
        rung_ms = min(int(ladder_ms * float(rung_frac)), remain_ms - VCT_MIN_MS)
        if rung_ms < VCT_MIN_MS:
            break
        local_line = _vct_local_line(
            grid, int(color), rung_ms,
            dict(ctx, local_depth=int(rung_depth),
                 local_nodes=int(max(rung_nodes, int(VCT_LOCAL_NODES // 4)))))
        rung_rec = {"depth": int(rung_depth), "nodes": int(rung_nodes),
                    "budget_ms": int(rung_ms), "found": bool(local_line),
                    "status": "no_path"}
        if local_line:
            chk = verify_line(grid, int(color), local_line, max_ms=max_ms,
                              depth=depth, nodes=nodes, renju_rules=renju_rules)
            rung_rec["status"] = str(chk.get("status"))
            if str(chk.get("status")) == STATUS_CONFIRMED:
                rungs.append(rung_rec)
                res = _result(STATUS_CONFIRMED,
                              f"本地有界 VCT 线过闸门（第 {rung_depth} 层，"
                              f"{chk.get('note') or ''}）",
                              int(chk.get("steps") or 0),
                              time.perf_counter() - t0)
                res.update({"move": tuple(local_line[0]),
                            "line": [tuple(int(v) for v in p) for p in local_line],
                            "line_kind": str(chk.get("kind") or "vct"),
                            "branches": [], "bounded": True,
                            "covered": False, "calls": 0,
                            "source": "local_vct", "ladder": rungs})
                return res
            local_note = f"本地 VCT 线未过闸门（{chk.get('note') or ''}）"
        rungs.append(rung_rec)
    ctx["ladder"] = rungs

    if eng is None:
        return done(STATUS_UNVERIFIED,
                    "无引擎可用，VCT 无法启动" + (f"；{local_note}" if local_note else ""))

    # 本地快路没证成时，给引擎分支枚举单独圈一段预算（不把剩余全吃掉），
    # 避免在明显算不动的题上把单题总耗时顶到上限。分支预算随总预算放大（离线 60s 档）
    branch_ms = max(int(VCT_BRANCH_MS), int(total_ms * 0.6))
    ctx["deadline"] = min(float(ctx["deadline"]),
                          time.perf_counter() + branch_ms / 1000.0)

    roots: List[Tuple[int, int]] = []
    if point is not None:
        roots.append((int(point[0]), int(point[1])))
    else:
        mv = getattr(info, "move", None) if info is not None else None
        if mv:
            roots.append((int(mv[0]), int(mv[1])))
    # 引擎 top-N：把 PV 前几手并入首点枚举（与首点去重），让「引擎驱动」
    # 不只体现在单一首点，也覆盖引擎次优线路的起点。
    for q in _vct_pv_roots(grid, info, int(VCT_TOP_N)):
        if q not in roots:
            roots.append(q)
    trials = list(roots)
    # 加宽首点覆盖（一）：对手上一步附近的攻击点。对手刚落的子往往是威胁转换的
    # 枢纽，贴着它做棋 / 反冲四的点常是引擎 top-N 之外的正解首点。
    for q in _vct_recent_roots(grid, int(color), last_point, renju_rules,
                               int(VCT_RECENT_ROOTS)):
        if q not in trials:
            trials.append(q)
    # 加宽首点覆盖（二）：本地棋型首点。这条来源不依赖引擎是否宣告 +M——
    # 引擎未宣告时也照样进入有界 VCT（P19 这类 absent 卡点的关键入口）。
    wide = int(local_roots) if int(local_roots) > 0 else int(VCT_LOCAL_ROOTS)
    extra = max(wide, int(extra_roots))
    for q in _vct_local_roots(grid, int(color), renju_rules, extra):
        if q not in trials:
            trials.append(q)
    trials = trials[:max(1, int(VCT_ROOTS_CAP))]
    ctx["trials"] = list(trials)

    best = None
    last = None
    for idx, q in enumerate(trials):
        # 所有首点一律以「布置手」方式进入有界 VCT：本地棋型点 / 附近攻击点
        # 不因引擎没宣告必胜就被 ASK 模式直接判 absent（旧实现的漏解来源）。
        if idx >= int(VCT_DEEP_ROOTS):
            depth_left = 1              # 靠后的首点降档，只做首点+尾段，保预算
        else:
            depth_left = max(1, int(max_depth))
        node = _vct_node(grid, int(color), eng, ctx, depth_left,
                         renju_rules, root=(idx == 0), force_point=q)
        last = node
        node["root"] = q
        tr = ctx.setdefault("trace", [])
        if len(tr) < 16:
            tr.append({"root": [int(q[0]), int(q[1])],
                       "status": str(node.get("status") or ""),
                       "note": str(node.get("note") or "")[:110]})
        if str(node.get("status")) == STATUS_CONFIRMED:
            best = node
            break
        if (float(ctx["deadline"]) - time.perf_counter()) * 1000.0 <= VCT_MIN_MS:
            break
    if best is None:
        node = last or {"status": STATUS_UNVERIFIED, "note": "未取到候选首点",
                        "line": [], "root": None, "branches": []}
        st = str(node.get("status") or STATUS_UNVERIFIED)
        if st == STATUS_ABSENT:
            return done(STATUS_ABSENT, "引擎未宣告必胜且本地无候选首点，VCT 未启动",
                        move=node.get("root"))
        return done(st, f"有界 VCT 未通过：{node.get('note') or ''}",
                    move=node.get("root"),
                    line=list(node.get("line") or []),
                    branches=list(node.get("branches") or []),
                    bounded=bool(ctx.get("bounded")),
                    covered=bool(node.get("covered")))
    # 汇总闸门：分支内的 verify_line 都从「对手应手之后」的盘面起算，
    # 拼回完整线路后须再从根盘面整线重放一次，确保逐手仍过四项闸门。
    full_line = [tuple(int(v) for v in p) for p in (best.get("line") or [])]
    if full_line:
        again = verify_line(grid, int(color), full_line, max_ms=max_ms,
                            allow_quiet_first=bool(best.get("covered")) and
                            not bool(best.get("exhaustive")),
                            depth=depth, nodes=nodes, renju_rules=renju_rules)
        if str(again.get("status")) != STATUS_CONFIRMED:
            return done(str(again.get("status") or STATUS_UNVERIFIED),
                        f"分支全过但整线重放未过闸门（{again.get('note') or ''}）",
                        move=tuple(int(v) for v in (best.get("root") or ())),
                        line=full_line,
                        branches=list(best.get("branches") or []),
                        bounded=bool(ctx.get("bounded")),
                        covered=bool(best.get("covered")))
    res = _result(STATUS_CONFIRMED,
                  f"有界 VCT 通过（首点 {'强制手' if best.get('exhaustive') else '非强制布置手'}，"
                  f"分支 {len(best.get('branches') or [])} 个全部过闸门）："
                  f"{best.get('note') or ''}",
                  len(best.get("line") or []), time.perf_counter() - t0)
    res.update({"move": tuple(int(v) for v in (best.get("root") or ())),
                "line": list(best.get("line") or []),
                "line_kind": str(best.get("kind") or "vct"),
                "branches": list(best.get("branches") or []),
                "bounded": bool(ctx.get("bounded")),
                "covered": bool(best.get("covered")),
                "calls": int(ctx.get("calls") or 0),
                "source": "engine_vct"})
    return res
