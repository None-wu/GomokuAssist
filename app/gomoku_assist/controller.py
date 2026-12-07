"""串联采集 -> 识别 -> 求解的调度层（不依赖 GUI 框架）。

设计要点：
* 引擎求解放在独立线程，界面只读状态，永不阻塞；
* 落子顺序无法从静态画面还原，这里按"黑白交替"重建合法序列，
  对无禁手/标准/连珠三类规则的棋形与手番判断均等价；
* 只在局面真正变化时重新求解，避免无谓算力消耗。
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .board import (BLACK, EMPTY, WHITE, BoardConfig, BoardRecognizer, BoardState,
                    detect_board, apply_detection)
from .capture import FrameSource
from .engine import (EngineError, RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD,
                     RapfiEngine, SearchInfo, rapfi_rule_id)
from . import renju
from . import verify
from . import selfcolor
from . import screenmap
from . import winlayer

COLOR_BLACK = "black"
COLOR_WHITE = "white"
COLOR_AUTO = "auto"

# 我方颜色来源（状态区/浮窗提示"自动/手动"用）
COLOR_SOURCE_PROBE = "probe"
COLOR_SOURCE_MANUAL = "manual"
COLOR_SOURCE_BOARD = "board"
COLOR_SOURCE_UNKNOWN = "unknown"   # 自动识色开启但尚未识别出我方颜色
COLOR_SOURCE_CONFIRM = "confirm"   # 落子确认：按建议落子自动确认的我方颜色

STATUS_IDLE = "未开始"
STATUS_WAIT = "等待对手落子"
STATUS_THINK = "引擎思考中"
# HUD 思考阶段：区分阶段一引擎求解与阶段二后台深算（UiState.thinking）
THINK_PHASE_ENGINE = 1
THINK_PHASE_VERIFY = 2
THINK_STAGE_LABEL = {
    THINK_PHASE_ENGINE: "引擎求解中",
    THINK_PHASE_VERIFY: "后台深算中",
}
STATUS_READY = "已给出建议"
STATUS_ERROR = "异常"
STATUS_OVER = "对局结束"
STATUS_LOST = "棋盘未检出"

# 终局种类
OUTCOME_NONE = 0
OUTCOME_BLACK = 1
OUTCOME_WHITE = 2
OUTCOME_DRAW = 3
OUTCOME_LOST = 4

WIN_LEN = 5          # 连线长度门槛（无禁手规则下长连同样算胜）
# 引擎建议点落在禁手点上时，最多重算次数；超过则本地兜底选点
MAX_FORBIDDEN_RETRY = 1


def _pv_point(cand):
    """把引擎 PV 里的一个候选转成 ``(col, row)``；无法可靠转换时返回 None。

    引擎 PV 既可能是坐标元组，也可能是 ``H8`` 一类记谱串。记谱串的字母/数字
    与画面行列朝向不保证一致，硬解会给出偏移一格的错误建议，因此这里只接受
    数值形式（元组或 ``"7 7"`` 这类空格分隔串），其余一律丢弃并由兜底逻辑补位。
    """
    if isinstance(cand, (tuple, list)) and len(cand) >= 2:
        try:
            return (int(cand[0]), int(cand[1]))
        except (TypeError, ValueError):
            return None
    if isinstance(cand, str):
        parts = cand.replace(",", " ").replace("(", " ").replace(")", " ").split()
        if len(parts) >= 2:
            try:
                return (int(parts[0]), int(parts[1]))
            except ValueError:
                return None
    return None
BOARD_CELLS = 225    # 15 x 15 满盘
# 连续识别不到棋盘多久判定为"可能进入结算/对局结束"（秒）
BOARD_LOST_SECONDS = 1.5
# 时域防抖：实时采集下，新识别局面需连续多少帧一致才采纳（防对手落子动画/预览过渡帧）
BOARD_STABLE_FRAMES = 2

# ---- 渐进式两阶段求解 -------------------------------------------------------
# 阶段一：取引擎在「比赛级时限」内算出的最强点即时出点。早期版本硬卡 800ms，
#         实战（尤其禁手局执白对高手）浅搜算不透禁手逼迫线，容易必输；现放宽到
#         PHASE1_MS_CAP（4s）这一档——对 ~27s/步的赛制时钟绰绰有余，棋力远胜 800ms。
#         实际下发取 min(思考时限, PHASE1_MS_CAP)：调低「思考时限」可再提速，
#         调高也不超过此上限（要无上限深算请用「完全形态」）。
# 阶段二：独立线程 + 独立引擎实例跑有界 VCT，收敛成杀才回填并升级文案，
#         未收敛保持阶段一建议不动，绝不阻断对局。
PHASE1_MS_CAP = 4000         # 阶段一下发给引擎的时限上限（比赛级强点，仍快）
PHASE1_BUDGET_MS = 5500      # 阶段一首次出点的验收上限（统计口径，含通信开销）
PHASE2_BUDGET_MS = 10000     # 阶段二后台有界 VCT 默认预算
PHASE2_BUDGET_MIN = 3000     # 阶段二预算下限
PHASE2_BUDGET_MAX = 60000    # 阶段二预算上限（离线评测 60s 档）
PHASE2_IDLE_CLOSE_S = 90.0   # 阶段二引擎空闲多久后自动关闭，避免常驻占用
# 五连结论需连续多少帧识别结果一致才确认（防单帧误判）
WIN_CONFIRM_FRAMES = 2


@dataclass
class Suggestion:
    move: Optional[tuple] = None           # (col, row) 0-based
    info: SearchInfo = field(default_factory=SearchInfo)
    grid_key: tuple = ()
    stamp: float = 0.0
    elapsed_ms: int = 0
    # 该建议面向的落子方（0=未知）：换边或切换跟随落子方后据此丢弃旧建议
    color: int = 0
    # 引擎必胜自评的本地验证结论（verify.verify_win 结果），display 层据此三档分级
    verify: dict = field(default_factory=dict)
    phase: int = 1            # 1 即时建议（阶段一）/ 2 后台已回填（阶段二）
    first_ms: float = 0.0     # 阶段一首次出点耗时（ms）
    phase2_ms: float = 0.0    # 阶段二收敛耗时（ms），0 表示尚未回填
    # 阶段二收敛到另一杀点并替换建议时，保留阶段一的即时点以便追溯
    prev_move: tuple = ()


@dataclass
class UiState:
    frame: Optional[np.ndarray] = None
    view: Optional[np.ndarray] = None
    board: Optional[BoardState] = None
    suggestion: Optional[Suggestion] = None
    status: str = STATUS_IDLE
    detail: str = ""
    # HUD 实时思考指示：0=空闲，1=阶段一引擎求解，2=阶段二后台深算
    thinking: int = 0
    think_ms: float = 0.0     # 当前阶段已持续思考时间（ms）
    self_color: int = BLACK
    stones: int = 0
    to_move: int = 0
    manual: bool = False
    frozen: bool = False
    # 本帧判定为"新对局"并已清空旧会话状态，显示层据此丢弃上局残留提示
    session_reset: bool = False
    # 终局判定结果：0=未终局，1=黑胜，2=白胜，3=和局，4=棋盘未检出
    outcome: int = OUTCOME_NONE
    # 获胜连线（(col,row) 序列，仅胜局有值）
    win_cells: tuple = ()
    # 本帧处于终局状态（不再求解、不再给落点）
    terminal: bool = False
    # 本局终局残留已被自动清除（显示层丢弃旧提示，但保留获胜连线与结果）
    cleared: bool = False
    # 当前生效规则（0 无禁手 / 1 标准禁手 / 2 连珠）
    rule: int = RULE_FREESTYLE
    # 当前盘面黑方禁手点（(col, row) 元组，仅禁手规则且轮到黑方时非空）
    forbidden: tuple = ()
    # 禁手点对应的盘面 key，显示层据此判断是否需要重绘标记
    forbidden_key: tuple = ()
    # 建议点因落在禁手点被排除时的提示文案
    forbidden_hit: str = ""
    # 引擎在当前禁手规则下是否原生避禁（自检结论，False 表示已回退本地兜底）
    engine_rule_ok: bool = True
    # 引擎给出的建议点落在禁手点的累计次数（原生避禁的主量化指标，正常情况下恒为 0）
    engine_foul_count: int = 0
    # 三手交换开局区域边长（0=不限，3=中央 3×3，5=中央 5×5）
    opening_area: int = 0
    # 本帧是否仍处前三手区域限制内（第四手起自动解除）
    opening_active: bool = False
    # 本帧生效的开局区域 (col0, row0, col1, row1)，未生效时为空
    opening_rect: tuple = ()
    # 开局区域限制相关的提示文案（建议点在区域外 / 已改判区域内点）
    opening_hit: str = ""
    # 本帧建议面向的落子方（跟随落子方开启时等于盘面当前落子方）
    advise_color: int = BLACK
    # 我方颜色来源：probe=图标自动识别 / manual=手动指定 / board=按盘面自动推断
    color_source: str = ""
    # 我方颜色识别说明（自动识色读数或回落提示）
    color_note: str = ""
    # 本帧采样框 (x, y, w, h)（帧内像素），未启用自动识色时为空
    probe_rect: tuple = ()
    # 自动识别得到的我方颜色（0=未定）
    probe_color: int = 0
    # 禁手点归属：True 表示标记的是对手（黑方）禁手点，仅作提示不阻断我方推荐
    forbidden_opponent: bool = False
    # 禁手点语义提示文案
    forbidden_hint: str = ""
    # 本局已判定的"黑方禁手落子"点位 (col, row)，落此处即判黑方负
    foul_move: tuple = ()
    # 黑方禁手落子的判定原因（三三 / 四四 / 长连）
    foul_note: str = ""
    # 白方抓禁杀点 (col, row)，本帧评估出"白落此点可逼黑走禁手"时非空
    catch_point: tuple = ()
    # 抓禁杀依据（黑方必须应的挡点、挡点为何是禁手）
    catch_note: str = ""
    # 抓禁杀点对应的盘面 key，显示层据此判断是否需要重绘
    catch_key: tuple = ()
    # 抓禁杀步数（1=一步抓禁；2 及以上为多步逼迫）
    catch_steps: int = 0
    # 抓禁手法：vcf（连续冲四逼迫）/ double_three（双活三逼禁）
    catch_method: str = ""
    # 抓禁后续序列 [{"move", "note", ...}, ...]，供界面查看
    catch_path: tuple = ()
    # 本次抓禁评估耗时（ms），null 值 0 表示未评估
    catch_elapsed_ms: float = 0.0
    # 抓禁搜索超时（超时帧不采纳结论，避免拖慢采集）
    catch_timeout: bool = False
    # 三手交换换边建议：开关、当前是否处于决策窗口（前三手完成、轮白方）
    swap_enabled: bool = True
    swap_active: bool = False
    # 结论：1=建议换边，0=建议不换边，-1=数据不足/未生效
    swap_verdict: int = -1
    # 结论文案（含两侧期望分）与依据说明（评分来源、深度、换算方式）
    swap_text: str = ""
    swap_detail: str = ""
    # 引擎评分来源深度与本局面评估耗时
    swap_depth: int = 0
    swap_ms: int = 0
    # 两侧期望分：不换边（我执白）与换边（我执黑）
    swap_white: Optional[float] = None
    swap_black: Optional[float] = None
    # 本帧正在等引擎评估换边结论
    swap_pending: bool = False
    # 我方颜色识别：来源（auto=自动定位图标 / manual=手工框选）、双栏互斥校验、置信度
    color_probe_source: str = ""
    color_pair_note: str = ""
    color_validate_note: str = ""
    # 落子一致性冲突次数与是否已触发强制重判
    color_conflicts: int = 0
    color_reprobe: bool = False


def grid_key(grid: np.ndarray) -> tuple:
    return tuple(int(v) for v in grid.reshape(-1))


def alternate_sequence(grid: np.ndarray) -> list:
    """把静态棋盘重建为"黑先、双方交替"的落子序列。

    返回 ``[(col, row, color), ...]``，color 取 BLACK / WHITE。
    """
    rows, cols = grid.shape
    blacks, whites = [], []
    for r in range(rows):
        for c in range(cols):
            v = int(grid[r, c])
            if v == BLACK:
                blacks.append((c, r, BLACK))
            elif v == WHITE:
                whites.append((c, r, WHITE))
    seq = []
    for i in range(max(len(blacks), len(whites))):
        if i < len(blacks):
            seq.append(blacks[i])
        if i < len(whites):
            seq.append(whites[i])
    return seq


def max_lines(grid: np.ndarray, color: int, min_len: int = WIN_LEN) -> list:
    """该色所有极大连线：返回 ``[(cells, (dc, dr)), ...]``，cells 长度 >= min_len。"""
    return renju.max_lines(grid, color, min_len)


def judge_result(grid: np.ndarray, rule: int = RULE_FREESTYLE) -> tuple:
    """按规则判定胜负：返回 ``(winner, cells, note)``。

    * 无禁手规则：任一色连续 >= WIN_LEN 即判胜（长连同样算胜）；
    * 禁手规则（标准禁手/连珠）：黑方恰好五连判黑胜（五连优先于各类禁手形态）；
      黑方长连（>= 6 子）判黑负、白方胜；白方长连仍算胜。
    """
    if grid is None:
        return (0, (), "")
    black_lines = renju.max_lines(grid, BLACK, WIN_LEN)
    white_lines = renju.max_lines(grid, WHITE, WIN_LEN)
    black_five = [c for c, _d in black_lines if len(c) == WIN_LEN]
    black_over = [c for c, _d in black_lines if len(c) > WIN_LEN]
    white_cells = [c for c, _d in white_lines]
    if rule in (RULE_STANDARD, RULE_RENJU):
        if black_five:
            return (BLACK, black_five[0], "")
        if white_cells:
            return (WHITE, max(white_cells, key=len), "")
        if black_over:
            cells = max(black_over, key=len)
            return (WHITE, cells, "黑方长连（%d 子）判负" % len(cells))
        return (0, (), "")
    if black_lines or white_lines:
        b_cells = max((c for c, _d in black_lines), key=len, default=())
        w_cells = max((c for c, _d in white_lines), key=len, default=())
        if b_cells and len(b_cells) >= len(w_cells):
            return (BLACK, b_cells, "")
        if w_cells:
            return (WHITE, w_cells, "")
    return (0, (), "")


def find_win(grid: np.ndarray, rule: int = RULE_FREESTYLE) -> tuple:
    """网格连线判定（兼容旧接口）：返回 ``(winner, cells)``。

    ``rule`` 为禁手规则时按禁手口径区分黑方长连判负，默认无禁手（长连算胜）。
    """
    winner, cells, _note = judge_result(grid, rule)
    return (winner, cells)


def rule_text(rule: int) -> str:
    return {RULE_FREESTYLE: "无禁手", RULE_STANDARD: "标准禁手",
            RULE_RENJU: "连珠"}.get(int(rule), "无禁手")


def is_full(grid: np.ndarray) -> bool:
    """棋盘是否已被填满（用于和局判定）。"""
    return grid is not None and int(np.count_nonzero(grid)) >= int(grid.size)


def outcome_text(outcome: int) -> str:
    if outcome == OUTCOME_BLACK:
        return "黑方胜"
    if outcome == OUTCOME_WHITE:
        return "白方胜"
    if outcome == OUTCOME_DRAW:
        return "和局"
    if outcome == OUTCOME_LOST:
        return "棋盘未检出，可能对局结束"
    return ""


# 换边评估里 mate（必胜步数）换算成的分值：必然优于任何静态分，
# 且步数越少分越高；仅用于"有杀优于无杀"的排序，不参与细微比较。
SWAP_MATE_SCORE = 100000.0


def mover_score(info: Optional[SearchInfo]) -> Optional[float]:
    """把一次搜索的评分换算成"轮走方"一方的期望分。

    Rapfi 的 Eval 是轮走方视角（实测：轮黑走时黑优为正、轮白走时白优为正），
    因此数值本身即为轮走方的期望分；mate 一律换算成大分，保证有杀必胜的
    结论不会被任何静态分数压过。
    """
    if info is None:
        return None
    if info.mate:
        base = SWAP_MATE_SCORE - abs(float(info.mate)) * 10.0
        return -base if int(info.mate) < 0 else base
    if info.numeric_eval is not None:
        return float(info.numeric_eval)
    return None


def swap_sides(white_score: Optional[float], black_score: Optional[float]) -> tuple:
    """比较两侧期望分，返回 ``(verdict, text)``。

    ``white_score`` 为不换边（我执白）时的期望分，``black_score`` 为换边后
    （我执黑）时的期望分；verdict 取 1=建议换边、0=建议不换边、-1=数据不足。
    两侧持平时不换边，避免无依据地改变执子。
    """
    if white_score is None or black_score is None:
        return (-1, "")
    if black_score > white_score:
        return (1, "建议换边（换边后我执黑 %s，优于不换边我执白 %s）"
                % (_fmt_score(black_score), _fmt_score(white_score)))
    if black_score < white_score:
        return (0, "建议不换边（不换边我执白 %s，优于换边后我执黑 %s）"
                % (_fmt_score(white_score), _fmt_score(black_score)))
    return (0, "建议不换边（两侧评分持平 %s，保持现状）" % _fmt_score(white_score))


def _fmt_score(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if abs(value) >= SWAP_MATE_SCORE / 2:
        steps = int(round((SWAP_MATE_SCORE - abs(value)) / 10.0))
        head = "必胜" if value > 0 else "必负"
        return "%s%d 步" % (head, max(1, steps))
    return "%.0f" % value


class EngineWorker(threading.Thread):
    """单线程串行执行求解请求，始终只处理最新局面。"""

    def __init__(self, engine: RapfiEngine, on_result) -> None:
        super().__init__(daemon=True)
        self.engine = engine
        self.on_result = on_result
        # 任务列表（swap 优先）+ 条件变量：替代原"单队列只留最新任务"。
        # 原设计有两个致命时序问题（用户实测换边建议整个 20s 窗口卡"排队中…"）：
        #   ①常规 submit 清队列会把排队中的 swap 评估顶掉——黑3 平衡评估在途
        #     （5×5 区域 23 候选可串行数秒）时第 3 子落定提交 swap，同帧的本手
        #     求解 submit 清掉它，swap 永不执行、_swap_inflight 占位不释放；
        #   ②swap/常规双队列版里 run() 阻塞等待常规队列时，后插入的 swap 无法
        #     唤醒它，swap 反而被压后。条件变量任何提交都会唤醒，取任务时
        #     swap 恒定优先，常规任务仍保持"清旧留新"语义。
        self._cv = threading.Condition()
        self._jobs: list = []
        self._stop = False
        # 最近一次已下发给引擎的思考时限（ms），相同则跳过重复下发
        self._think_ms: int = 0
        # HUD 思考指示：忙碌起点（time.monotonic）；0 表示空闲。
        # 提交即置位，结果回填/作废后清零，主线程只读快照。
        self._busy_lock = threading.Lock()
        self._busy_since: float = 0.0

    def busy_snapshot(self) -> tuple:
        with self._busy_lock:
            since = self._busy_since
        if not since:
            return False, 0.0
        return True, max(0.0, (time.monotonic() - since) * 1000.0)

    def _mark_busy(self) -> None:
        with self._busy_lock:
            if not self._busy_since:
                self._busy_since = time.monotonic()

    def _release_busy(self) -> None:
        with self._busy_lock:
            # 队列里还有新任务时保持忙碌（衔接下一段思考，避免 HUD 闪一下空闲）
            with self._cv:
                has_more = bool(self._jobs)
            self._busy_since = time.monotonic() if has_more else 0.0

    def sync_think(self, ms: int) -> None:
        """主线程改过引擎时限后调用（0=未知），保证 worker 下次请求重新下发。"""
        self._think_ms = max(0, int(ms))

    def _has_queued(self) -> bool:
        """是否有排队（未开始执行）的任务。worker 线程在长任务中途轮询。"""
        with self._cv:
            return bool(self._jobs)

    def submit(self, payload: dict) -> None:
        kind = str(payload.get("kind") or "")
        with self._cv:
            if kind == "swap":
                # swap 只顶旧 swap，常规任务（在途等待的本手求解）保留
                self._jobs = [j for j in self._jobs
                              if str(j.get("kind") or "") != "swap"]
                self._jobs.insert(0, payload)   # 优先执行
            else:
                # 常规任务保持"清旧留新"（始终只处理最新局面），不顶掉 swap
                self._jobs = [j for j in self._jobs
                              if str(j.get("kind") or "") == "swap"]
                self._jobs.append(payload)
            self._cv.notify()
        self._mark_busy()

    def stop(self) -> None:
        self._stop = True
        with self._cv:
            self._cv.notify_all()
        with self._busy_lock:
            self._busy_since = 0.0

    def _pop_job(self) -> Optional[dict]:
        """取下一个任务：swap 恒定优先（结论只在 20s 换边窗口内有意义，
        常规任务被延后一两秒可接受）。无任务返回 None。"""
        with self._cv:
            while not self._jobs and not self._stop:
                self._cv.wait(timeout=0.2)
            if self._stop and not self._jobs:
                return None
            idx = 0
            for i, j in enumerate(self._jobs):
                if str(j.get("kind") or "") == "swap":
                    idx = i
                    break
            return self._jobs.pop(idx)

    def run(self) -> None:
        while not self._stop:
            payload = self._pop_job()
            if payload is None:
                break
            t0 = time.time()
            kind = str(payload.get("kind") or "move")
            try:
                # 时限必须在 worker 线程内下发：set_position 走同一条串行通道，
                # 主线程若同时改时限会与本次搜索交错，导致"这一步实际用了别的时限"
                think_ms = int(payload.get("think_ms") or 0)
                if think_ms > 0 and think_ms != self._think_ms:
                    try:
                        self.engine.set_time_limit(think_ms)
                        self._think_ms = think_ms
                    except Exception:
                        pass
                # 求解前核对规则：引擎规则与界面不一致时重发 INFO rule（防漂移），
                # 保证禁手局始终按 renju 搜索，而非无禁手。
                rule = payload.get("rule")
                if rule is not None and int(rule) != int(getattr(self.engine, "rule", -1)):
                    try:
                        self.engine.set_rule(int(rule))
                    except Exception:
                        pass
                if kind == "balance":
                    result = self._run_balance(payload, t0)
                    try:
                        self.on_result(result)
                    except Exception:
                        pass
                    continue
                try:
                    info = self.engine.set_position(
                        payload["stones"], payload["my_color"],
                        timeout=payload.get("timeout", 15.0)
                    )
                    result = {"ok": True, "info": info, "key": payload["key"],
                              "ms": int((time.time() - t0) * 1000), "kind": kind}
                except EngineError as exc:
                    result = {"ok": False, "error": str(exc), "key": payload["key"],
                              "ms": int((time.time() - t0) * 1000), "kind": kind}
                except Exception as exc:  # pragma: no cover
                    result = {"ok": False, "error": f"{exc}", "key": payload["key"], "ms": 0,
                              "kind": kind}
                try:
                    self.on_result(result)
                except Exception:
                    pass
            finally:
                # 工作量用尽即清忙碌；若期间又提交新任务，则接着显示新一段思考
                self._release_busy()

    def _run_balance(self, payload: dict, t0: float) -> dict:
        """平衡开局：两阶段评估黑3候选落点后的局面（轮白），选黑优最小（|eval| 最小）者。

        三手交换规则下引擎默认会最大化黑棋优势，对手随即换边拿走黑棋；这里改为
        挑选最接近均势的黑3，避免开出黑必胜/大优局面（如花月/浦月）。

        两阶段（2026-12-01 自对弈实测 300ms 浅评估严重失准：选出的"均势"点
        深搜后全是白大优，12 局白 12:0 全胜）：①粗评全部候选（eval_ms）排序；
        ②复评 |eval| 最小的前 deep_top 名（deep_eval_ms 深算），以深算结论选点。
        深算阶段被打断（队列有新任务）则回退粗评最优——宁浅勿缺。
        """
        eval_ms = max(50, int(payload.get("eval_ms") or 350))
        deep_ms = max(eval_ms, int(payload.get("deep_eval_ms") or 2200))
        deep_top = max(0, int(payload.get("deep_top") if payload.get("deep_top") is not None else 4))
        try:
            self.engine.set_time_limit(eval_ms)
            self._think_ms = eval_ms
        except Exception:
            pass
        positions = payload.get("positions") or []
        moves = payload.get("moves") or []
        cancelled = False

        def _eval_one(stones: list, ms: int) -> Optional[float]:
            """单候选评估（轮白视角），mate 归一为 ±30000，失败返回 None。"""
            try:
                info = self.engine.set_position(stones, 2, timeout=ms / 1000.0 + 5.0)
            except Exception:
                return None
            ev = getattr(info, "numeric_eval", None)
            mate = getattr(info, "mate", None)
            if mate:
                ev = 30000.0 if int(mate) > 0 else -30000.0
            return None if ev is None else float(ev)

        # ---- 阶段①：粗评全部候选 ----
        ranked: list = []          # (|eval|, move, eval)
        for stones, mv in zip(positions, moves):
            if self._has_queued():
                cancelled = True
                break
            ev = _eval_one(stones, eval_ms)
            if ev is not None:
                ranked.append((abs(ev), tuple(mv), ev))
        best, best_score, best_eval = None, None, None
        if ranked:
            ranked.sort(key=lambda t: t[0])
            best, best_score, best_eval = ranked[0][1], -ranked[0][0], ranked[0][2]

        # ---- 阶段②：深算复评前 deep_top 名（粗评浅，安静开局经常误判）----
        if ranked and deep_top > 0 and not cancelled:
            try:
                self.engine.set_time_limit(deep_ms)
                self._think_ms = deep_ms
            except Exception:
                pass
            finalists = ranked[:deep_top]
            deep_ranked: list = []
            for _, mv, _coarse in finalists:
                if self._has_queued():
                    cancelled = True
                    break
                idx = list(moves).index(mv) if mv in list(moves) else None
                if idx is None:
                    continue
                ev = _eval_one(positions[idx], deep_ms)
                if ev is not None:
                    deep_ranked.append((abs(ev), mv, ev))
            if deep_ranked:
                deep_ranked.sort(key=lambda t: t[0])
                best, best_score, best_eval = (deep_ranked[0][1],
                                               -deep_ranked[0][0], deep_ranked[0][2])
        if best is None and moves and not cancelled:
            best, best_eval = tuple(moves[0]), None
        return {"ok": best is not None, "kind": "balance", "key": payload.get("key"),
                "cancelled": cancelled,
                "move": best, "eval": best_eval,
                "ms": int((time.time() - t0) * 1000)}


def adjudicate_candidate(grid, color: int, info, *, eng=None, renju_rules: bool = True,
                         verify_ms: Optional[int] = None,
                         vct_ms: Optional[int] = None,
                         line_ply_ms: Optional[int] = None,
                         line_total_ms: Optional[int] = None,
                         last_point=None, local_roots: int = 0,
                         dual_solve: bool = True,
                         hit: Optional[dict] = None) -> dict:
    """引擎候选首点的自研裁决（模块级实现，主线程与阶段二后台线程共用）。

    引擎只负责提出候选首点；首点是否成立一律由本地强制链裁决（禁手闸门 →
    成五 / 成四逼迫 / 成三逼迫续算）。本函数不读写控制器状态，因此可以被
    阶段二后台线程用独立的引擎实例并发调用。

    ``hit`` 为前置的 ``verify.verify_info`` 结论，缺省时现算。返回值在
    ``_cand`` / ``_vct`` 两个下划线键里带整线与 VCT 的原始诊断，调用方用完剥离。
    """
    if hit is None:
        hit = verify.verify_info(grid, int(color), info,
                                 max_ms=int(verify_ms or verify.VERIFY_MS))
    if not dual_solve:
        return dict(hit or {})
    if str((hit or {}).get("status") or "") == verify.STATUS_CONFIRMED:
        return dict(hit or {})
    rules = bool(renju_rules)
    vms = int(verify_ms or verify.VERIFY_MS)
    try:
        cand = verify.screen_engine_line(
            grid, int(color), info, eng=eng,
            ply_ms=max(150, int(line_ply_ms or verify.ENGINE_LINE_PLY_MS)),
            total_ms=max(1000, int(line_total_ms or verify.ENGINE_LINE_TOTAL_MS)),
            max_ms=vms, renju_rules=rules)
    except Exception:  # noqa: BLE001
        return dict(hit or {})
    vct = None
    if str((cand or {}).get("status") or "") != verify.STATUS_CONFIRMED:
        # 整线校验没证成（常常是首点非强制的布置手）：退到有界 VCT，
        # 枚举对手应手逐分支续算，全部分支通过才采信首点。
        try:
            vct = verify.screen_engine_vct(
                grid, int(color), info, eng=eng,
                reply_cap=int(verify.VCT_REPLY_CAP),
                max_depth=int(verify.VCT_DEPTH),
                ply_ms=max(200, int(verify.VCT_PLY_MS) * 2 // 3),
                total_ms=max(1200, int(vct_ms or verify.ENGINE_VCT_MS)),
                max_ms=vms, renju_rules=rules,
                last_point=last_point,
                local_roots=int(local_roots or verify.VCT_LOCAL_ROOTS))
        except Exception:  # noqa: BLE001
            return dict(hit or {}, _cand=cand)
        if str((vct or {}).get("status") or "") != verify.STATUS_CONFIRMED:
            return dict(hit or {}, _cand=cand, _vct=vct)
        cand = vct
    out = dict(hit or {})
    out["status"] = verify.STATUS_CONFIRMED
    out["label"] = verify.LABEL_CONFIRMED
    out["note"] = str(cand.get("note") or "")
    out["steps"] = int(cand.get("steps") or (hit or {}).get("steps") or 0)
    out["elapsed_ms"] = float((hit or {}).get("elapsed_ms") or 0.0) + float(
        cand.get("elapsed_ms") or 0.0)
    out["engine_move"] = cand.get("move")
    out["source"] = str(cand.get("source") or "engine_candidate")
    out["line"] = list(cand.get("line") or [])
    out["_cand"] = cand
    out["_vct"] = vct
    return out


class ProgressWorker(threading.Thread):
    """阶段二后台有界 VCT：独立引擎实例，不占用阶段一引擎、不阻塞界面。

    只保留最新任务：新任务提交会覆盖排队中的旧任务，出结果时再校验一次
    generation，过期结果直接丢弃，保证"局面变化即作废旧结果"。
    """

    def __init__(self, on_result) -> None:
        super().__init__(daemon=True, name="gomoku-progress")
        self.on_result = on_result
        self._q: "queue.Queue" = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._stop = False
        self._gen = 0
        self._eng: Optional[RapfiEngine] = None
        self._eng_args = None      # (exe, workdir, rule, threads)
        self._idle_at = 0.0
        self.stats = {"submitted": 0, "done": 0, "dropped": 0,
                      "confirmed": 0, "error": 0}
        self.last: dict = {}
        # HUD 思考指示：阶段二后台校验的忙碌起点（time.monotonic）
        self._busy_lock = threading.Lock()
        self._busy_since: float = 0.0

    def busy_snapshot(self) -> tuple:
        with self._busy_lock:
            since = self._busy_since
        if not since:
            return False, 0.0
        return True, max(0.0, (time.monotonic() - since) * 1000.0)

    def _release_busy(self) -> None:
        with self._busy_lock:
            self._busy_since = time.monotonic() if not self._q.empty() else 0.0

    # -- 引擎生命周期 ------------------------------------------------------
    def configure(self, exe_path, workdir=None, rule: int = 0, threads: int = 4) -> None:
        with self._lock:
            self._eng_args = (str(exe_path), workdir, int(rule), max(1, int(threads)))
            self._close_locked()

    def _close_locked(self) -> None:
        eng, self._eng = self._eng, None
        if eng is not None:
            try:
                eng.close()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()
            self._eng_args = None

    def _ensure_engine(self) -> Optional[RapfiEngine]:
        with self._lock:
            if self._eng is not None:
                return self._eng
            if not self._eng_args:
                return None
            exe, workdir, rule, threads = self._eng_args
            try:
                eng = RapfiEngine(exe, workdir) if workdir else RapfiEngine(exe)
                eng.start(board_size=15, rule=rule, timeout=30.0)
                eng.set_threads(int(threads))
            except Exception:  # noqa: BLE001
                return None
            self._eng = eng
            return eng

    # -- 任务提交 ----------------------------------------------------------
    def submit(self, payload: dict) -> int:
        with self._lock:
            self._gen += 1
            gen = self._gen
        job = dict(payload)
        job["gen"] = gen
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        try:
            self._q.put_nowait(job)
        except queue.Full:
            pass
        with self._busy_lock:
            if not self._busy_since:
                self._busy_since = time.monotonic()
        self.stats["submitted"] += 1
        return gen

    @property
    def generation(self) -> int:
        with self._lock:
            return self._gen

    def cancel(self) -> int:
        """作废在途与排队任务（局面已变化或对局结束时调用）。"""
        with self._lock:
            self._gen += 1
        with self._busy_lock:
            self._busy_since = 0.0
        return self._gen

    def stop(self) -> None:
        self._stop = True
        with self._busy_lock:
            self._busy_since = 0.0

    # -- 主循环 ------------------------------------------------------------
    def run(self) -> None:
        while not self._stop:
            try:
                job = self._q.get(timeout=0.2)
            except queue.Empty:
                self._idle_close()
                continue
            if job.get("gen") != self.generation:
                self.stats["dropped"] += 1
                continue
            t0 = time.perf_counter()
            try:
                try:
                    res = self._run_job(job)
                except Exception as exc:  # noqa: BLE001
                    self.stats["error"] += 1
                    res = {"ok": False, "error": f"{exc}"[:200]}
                res.update({"key": job.get("key"), "gen": job.get("gen"),
                            "color": int(job.get("color") or 0), "phase": 2,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)})
                self.last = res
                if job.get("gen") != self.generation:
                    self.stats["dropped"] += 1    # 算完才发现局面已变，丢弃
                    continue
                self.stats["done"] += 1
                if str(res.get("status") or "") == verify.STATUS_CONFIRMED:
                    self.stats["confirmed"] += 1
                try:
                    self.on_result(res)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                self._release_busy()

    def _idle_close(self) -> None:
        if self._eng is None:
            return
        if not self._idle_at:
            self._idle_at = time.monotonic()
            return
        if time.monotonic() - self._idle_at >= PHASE2_IDLE_CLOSE_S:
            with self._lock:
                self._close_locked()
            self._idle_at = 0.0

    # -- 单任务 ------------------------------------------------------------
    def _run_job(self, job: dict) -> dict:
        grid = job.get("grid")
        color = int(job.get("color") or 0)
        info = job.get("info")
        if grid is None or not color:
            return {"ok": False, "error": "任务缺少盘面或落子方"}
        self._idle_at = 0.0
        vms = int(job.get("verify_ms") or 0) or int(verify.VERIFY_MS)
        budget = int(job.get("budget_ms") or PHASE2_BUDGET_MS)
        budget = max(PHASE2_BUDGET_MIN, min(PHASE2_BUDGET_MAX, budget))
        rules = bool(job.get("renju_rules", True))
        eng = self._ensure_engine()
        if info is not None and verify.declares_win(info):
            hit = verify.verify_info(grid, color, info, max_ms=vms)
            if str((hit or {}).get("status") or "") == verify.STATUS_CONFIRMED:
                return {"ok": True, "status": verify.STATUS_CONFIRMED,
                        "label": verify.LABEL_CONFIRMED,
                        "note": str(hit.get("note") or ""), "source": "local",
                        "move": getattr(info, "move", None),
                        "steps": int(hit.get("steps") or 0), "hit": hit}
            out = adjudicate_candidate(
                grid, color, info, eng=eng, renju_rules=rules, verify_ms=vms,
                vct_ms=budget,
                line_ply_ms=int(job.get("line_ply_ms") or 0) or None,
                line_total_ms=int(job.get("line_total_ms") or 0) or None,
                last_point=job.get("last_point"),
                local_roots=int(job.get("local_roots") or 0),
                dual_solve=bool(job.get("dual_solve", True)), hit=hit)
            return {"ok": True, "status": str(out.get("status") or ""),
                    "label": str(out.get("label") or ""),
                    "note": str(out.get("note") or ""),
                    "source": str(out.get("source") or ""),
                    "move": out.get("engine_move") or getattr(info, "move", None),
                    "line": list(out.get("line") or []),
                    "steps": int(out.get("steps") or 0), "hit": out}
        # 引擎未宣告必胜：仍跑有界 VCT 找强制杀（首点不强制的题同样覆盖）
        vct = verify.screen_engine_vct(
            grid, color, None, eng=eng,
            reply_cap=int(verify.VCT_REPLY_CAP), max_depth=int(verify.VCT_DEPTH),
            ply_ms=max(200, int(verify.VCT_PLY_MS) * 2 // 3),
            total_ms=budget, max_ms=vms, renju_rules=rules,
            last_point=job.get("last_point"),
            local_roots=int(job.get("local_roots") or 0))
        return {"ok": True, "status": str(vct.get("status") or ""),
                "label": str(vct.get("label") or ""),
                "note": str(vct.get("note") or ""),
                "source": str(vct.get("source") or ""),
                "move": vct.get("move"),
                "line": list(vct.get("line") or []),
                "steps": int(vct.get("steps") or 0), "vct": vct}


class AssistantController:
    """面向界面的门面。"""

    def __init__(self) -> None:
        self.cfg = BoardConfig()
        self.source: Optional[FrameSource] = None
        self.engine: Optional[RapfiEngine] = None
        self.recognizer = BoardRecognizer(self.cfg)
        self.worker: Optional[EngineWorker] = None

        self.self_color_mode = COLOR_AUTO
        self.self_color = BLACK
        # 我方执子颜色自动识别：采样我方棋子图标矩形（帧内像素 x, y, w, h）
        self.color_probe: bool = False
        self.color_probe_rect: tuple = ()
        self.color_probe_need: int = 3
        self.color_probe_side: str = "bottom"
        self.color_probe_min_conf: float = selfcolor.MIN_CONFIDENCE
        # 防抖器与最近一次读数/稳定颜色（0=尚未识别出结果）
        self._color_debounce = selfcolor.ColorDebouncer(self.color_probe_need,
                                                       self.color_probe_min_conf)
        self.color_reading: Optional[selfcolor.ProbeReading] = None
        self._auto_color: int = 0
        self.color_probe_note: str = ""
        # 自动定位图标：在左侧栏 ROI 内找实心圆棋子图标，免手工框选
        self.color_probe_auto: bool = True
        # 自动定位 ROI（帧内像素 x, y, w, h）；空表示按帧宽取左侧栏默认比例
        self.color_roi: tuple = ()
        self._locate_stamp: float = 0.0
        # 图标定位在后台线程刷新：locate_pair 实测约 600ms，进界面线程必卡预览
        self._locate_interval_ms: int = 1500
        self._locate_cache: dict = {}
        self._locate_inflight: bool = False
        self._locate_lock = threading.Lock()
        self.color_probe_fallback: bool = False
        self.color_pair_note: str = ""
        self.color_probe_source: str = ""
        # 落子一致性校验：我方落子后新增子颜色应与识别出的我方颜色一致
        self.color_validate: bool = True
        self.color_conflict_limit: int = 2
        self._color_conflicts: int = 0
        self.color_validate_note: str = ""
        self._prev_grid: Optional[np.ndarray] = None
        self._prev_to_move: int = 0
        # UI 遮挡保持：换边弹窗/确认弹窗盖住棋盘时，深色面板会被识别成
        # 多颗"黑子"、倒计时文字每秒变化让局面高频抖动 → 求解反复提交、
        # 指引乱跳。触发（单帧 ≥3 格突变 / 3 秒 ≥4 次变化）后沿用最近
        # 稳定局面求解，遮挡期间任何局面变化顺延窗口，弹窗关闭后自动解除。
        self._prev_tick_key: tuple = ()
        self._prev_raw_grid: Optional[np.ndarray] = None
        self._key_changes: list = []
        self._occluded_until: float = 0.0
        self._occlude_logged: bool = False
        self._stable_grid: Optional[np.ndarray] = None
        self._empty_streak: int = 0          # 连续识别为空盘的帧数（防抖）
        self._color_reprobe: bool = False
        self._fast_reprobe_frames: int = 0
        # 落子确认锁定的我方颜色：换边后两个玩家块图标仍是一黑一白，图标识色
        # 原理上读不出"哪块是我"。用户照建议落子（对手不会看本程序 HUD）是
        # 对局中唯一可靠的身份证据，据此锁定颜色并压过图标读数（见
        # _detect_advice_follow）。手动指定（面板/换色热键）优先级更高。
        self._color_lock: int = 0
        # 换边确认期：换边窗口结束且我方曾建议换边（或结论缺失）时开启，
        # 期间颜色信念与实际落子方冲突也按实际落子方给建议，等待落子确认
        self._swap_confirm_moves: int = 0
        self._swap_last_verdict: int = -1
        self._follow_prev_grid: Optional[np.ndarray] = None
        self.manual_grid: Optional[np.ndarray] = None
        self.auto_solve = True
        # 鼠标光标抑制：光标悬停在棋盘交点上时，其白色指针/悬停高亮常被白子
        # 判据读成白子（用户实测"经常把鼠标识别成白子"）。开启后按系统光标
        # 物理坐标反算，抑制半径内所有交点的白子判定。
        self.cursor_guard: bool = True
        # 抑制半径，单位=格距。游戏瞄准器圆环半径约 0.75 格距（外缘装饰更大，
        # 用户实测瞄准器下缘 1.0 格距处仍被读成假白子），取 1.1 覆盖圆环全缘；
        # 半径外偶发假白由下方「白>黑 奇偶守卫」兜底。
        self.cursor_guard_radius: float = 1.1
        # 光标最近交点提示（cursor_suppress_cells 每帧回写）：奇偶守卫"就近
        # 剔除"兜底用；无有效光标时为 None
        self._cursor_hint: Optional[tuple] = None
        self.black3_strategy = "strong"   # 黑3 开局策略：strong=固定应对 / balanced=平衡均势
        # 定格帧：非空时 tick() 只用这一帧做识别，实时帧不会覆盖它
        self.frozen_frame: Optional[np.ndarray] = None
        self.frozen_stamp: float = 0.0

        self.state = UiState()
        self._last_key: tuple = ()
        self._last_solve_stamp = 0.0
        self._lock = threading.Lock()
        self._pending_key: tuple = ()
        # 在途求解的归属色：None=无在途 move 求解（换边评估不占用）。tick 的
        # 提交门用它发现"颜色已变、在途求解作废"并重算（换边后切色第一手
        # 无指引的根因之一：旧结果归属色不符被过滤后不会再重新提交）
        self._pending_color: Optional[int] = None
        # HUD 实时思考指示：1=阶段一引擎求解，2=阶段二后台深算，0=未思考。
        # _think_started_at 记录当前阶段开始时刻（time.monotonic），用于 HUD 显示已用时间。
        self._think_phase: int = 0
        self._think_started_at: float = 0.0
        # 上一帧识别到的落子总数，用于判定"新对局"（落子数明显回落）
        self._last_stone_count: int = 0
        # 识别到的原始局面 key（未套用手动校对），以及手动校对生效时的基准 key
        self._raw_key: tuple = ()
        self._manual_base_key: tuple = ()
        # 规则（0 无禁手 / 1 标准禁手 / 2 连珠）、黑方禁手点缓存、被排除的禁手落点
        self.rule = RULE_FREESTYLE
        self._forbidden_key: tuple = ()
        self._forbidden_map: dict = {}
        # 白方抓禁杀点缓存（按局面 key）
        self._catch_key: tuple = ()
        self._catch_map: dict = {}
        # 多步抓禁（VCF/双活三）结论缓存与参数：深度、节点上限、单帧时限（ms）
        self._catch_seq_key: tuple = ()
        self._catch_seq_info: Optional[dict] = None
        self.catch_depth: int = renju.VCF_DEPTH
        self.catch_nodes: int = renju.VCF_NODES
        self.catch_ms: int = renju.CATCH_MS
        self.catch_double_three: bool = True
        self.catch_vct: bool = True
        self.vct_depth: int = renju.VCT_DEPTH
        self.vct_nodes: int = renju.VCT_NODES
        self.vct_ms: int = renju.VCT_MS
        # 最近一次多步抓禁评估的原始结论（含超时帧，供热路径提示）
        self._catch_last: Optional[dict] = None
        # 禁手规则下单独使用的思考时限（ms）。0 或小于普通时限时按普通时限执行
        self.renju_think_ms: int = 0
        # 禁手规则下单独使用的线程数。0 或不高于普通线程数时按普通线程数执行
        # （Rapfi 无可靠深度命令，搜索深度由时限与线程数共同决定）
        self.renju_threads: int = 0
        self.engine_threads: int = 4
        # 当前引擎思考时限（ms），切换规则时据此重设
        self.engine_timeout_ms: int = 800
        # 按步延长时限：引擎上一手给出禁手点（说明它在当前时限下没算到禁手）时，
        # 本步自动用更长时限复算一次。0 表示不启用，见 boost_max_ms
        self._boost_once: bool = False
        self.boost_factor: int = 3
        self.boost_max_ms: int = 30000
        self._banned: dict = {}
        self._forbidden_retry: dict = {}
        # 引擎原生避禁的实测结论与违规计数：连珠规则下引擎本应自行避开三三/四四/长连，
        # 每次仍吐禁手点都计一次违规（用于衡量原生避禁是否真正生效）
        self._engine_rule_ok: bool = True
        self._engine_foul_count: int = 0
        # 上一帧盘面（仅用于"黑方禁手落子"判定：落子后该点已非空，需用落子前盘面复算）
        self._prev_board_grid: Optional[np.ndarray] = None
        self._last_submit_board = None
        # 终局判定：已确认的终局信息（kind/cells/key/stamp），非空时该局面不再求解
        self.terminal: Optional[dict] = None
        self.board_lost_sec: float = BOARD_LOST_SECONDS
        self._miss_since: Optional[float] = None
        self._miss_frames: int = 0
        # 时域防抖状态：已采纳的稳定局面 key、候选局面 key 与连续一致帧数、上一帧计数
        self._stable_key: tuple = ()
        self._cand_key: tuple = ()
        self._cand_frames: int = 0
        self._last_frame_count = None
        self._win_candidate: tuple = ()
        self._win_streak: int = 0
        # 本次对局结束后的残留是否已自动清除（显示层据此丢弃旧提示，保留获胜连线）
        self._round_cleared: bool = False
        # 三手交换：前三手须落在开局区域内，边长 0=不限 / 3=中央 3×3 / 5=中央 5×5
        self.opening_area: int = 3
        self.state.opening_area = 3
        # 三手交换换边建议：默认开启（三手交换策略：对手摆完黑1-白2-黑3后
        # 评估换/不换边）。评估用短时限，不占用本手求解的时长预算。
        self.swap_advice: bool = True
        self._swap_key: tuple = ()
        self._swap_cache: Optional[dict] = None
        self._swap_inflight: tuple = ()
        self._swap_error: str = ""
        # 换边决策窗口的状态位（用于第四手落定后触发颜色快速重判）
        self._swap_window_on: bool = False
        # 跟随落子方：开启后始终按盘面实际落子方给建议（换边后依然出建议）
        self.follow_turn: bool = False
        # 最近一次提交求解所面向的落子方，用于给建议打归属标记
        self._submit_color: int = BLACK
        # 最近一次 tick 判定的开局区域（随盘面尺寸变化）
        self._opening_rect_now: tuple = ()
        self.logs: list = []
        # ---- 渐进式两阶段求解 ------------------------------------------
        # progressive=True 时主线程只等阶段一即时建议，深算交给 ProgressWorker；
        # 没有进度线程（未启引擎 / 自测桩）时回落到同步验证，行为与旧版一致。
        self.progressive: bool = True
        # 完全形态：关闭渐进式浅搜即时点，让引擎用满思考时限全力搜索；
        # 同时放宽哈希内存 / 线程 / 深度上限。响应变慢但棋力最强。
        self.full_power: bool = False
        self.phase2_budget_ms: int = PHASE2_BUDGET_MS
        self.phase2_threads: int = 4
        self.progress: Optional[ProgressWorker] = None
        self._progress_gen: int = 0
        self._submit_grid: Optional[np.ndarray] = None
        # 两阶段统计（首点耗时 / 阶段二收敛与丢弃计数）
        self.phase_stats: dict = {"first_ms": [], "phase1": 0, "phase2_done": 0,
                                  "phase2_confirmed": 0, "phase2_dropped": 0,
                                  "phase2_retarget": 0}

    # ------------------------------------------------------------------ 采集
    def set_source(self, source: Optional[FrameSource]) -> bool:
        """切换采集源。返回 True 表示（切换后）采集可用，False 表示启动失败。"""
        if self.source is not None and self.source is not source:
            try:
                self.source.stop()
            except Exception:
                pass
        self.source = source
        if source is not None:
            try:
                source.start()
            except Exception as exc:
                self.log(f"采集启动失败: {exc}")
                self.source = None
                return False
        return True

    # ------------------------------------------------------------------ 定格
    def grab_frame(self) -> Optional[np.ndarray]:
        """从当前采集源抓一帧（不改变定格状态）。"""
        if self.source is None:
            return None
        try:
            return self.source.grab()
        except Exception as exc:
            self.log(f"抓帧失败: {exc}")
            return None

    def freeze_frame(self, frame: Optional[np.ndarray] = None) -> bool:
        """定格：后续识别一律基于这一帧，实时帧不再覆盖。"""
        if frame is None:
            frame = self.grab_frame()
        if frame is None:
            return False
        self.frozen_frame = np.array(frame, copy=True)
        self.frozen_stamp = time.time()
        self._pending_key = ()
        self.log(f"已定格 {self.frozen_frame.shape[1]}x{self.frozen_frame.shape[0]} 画面")
        return True

    def unfreeze(self) -> None:
        if self.frozen_frame is not None:
            self.log("已恢复实时画面")
        self.frozen_frame = None

    @property
    def is_frozen(self) -> bool:
        return self.frozen_frame is not None

    # ------------------------------------------------------------------ 引擎
    def start_engine(self, exe_path: str, workdir: Optional[str] = None,
                     timeout_ms: int = 800, threads: int = 4, rule: int = 0) -> None:
        self.stop_engine()
        engine = RapfiEngine(exe_path, workdir)
        engine.start(board_size=self.cfg.cols, rule=rule, timeout=30.0)
        self.rule = int(rule)
        self._reset_forbidden_cache()
        self.engine_timeout_ms = int(timeout_ms)
        engine.set_time_limit(self.effective_think_ms(timeout_ms))
        engine.set_threads(threads)
        self.engine = engine
        self.worker = EngineWorker(engine, self._on_search_done)
        self.worker.start()
        self._start_progress(exe_path, workdir, rule=int(rule),
                             threads=max(2, int(threads) // 2))
        self.log(f"引擎已启动: {exe_path}")
        self.log(f"引擎规则: {rule_text(self.rule)}（Rapfi INFO rule="
                 f"{rapfi_rule_id(self.rule)}）")
        # 启动即实测引擎原生避禁能力，避免"以为引擎避禁、实际没避"的静默失效
        self.verify_engine_rule()
        # 完全形态在恢复设置时已置位，但彼时引擎未启动；启动后补下发内存/线程/深度
        self._apply_full_power_engine()

    def stop_engine(self) -> None:
        self._stop_progress()
        if self.worker is not None:
            self.worker.stop()
            self.worker = None
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = None

    # ------------------------------------------------- 渐进式两阶段（阶段二）
    def _progressive_active(self) -> bool:
        """两阶段模式是否真正生效：开关打开且后台进度线程已就绪。"""
        return bool(self.progressive and self.progress is not None)

    def _start_progress(self, exe_path: str, workdir: Optional[str],
                        rule: int, threads: int = 4) -> None:
        self._stop_progress()
        worker = ProgressWorker(self._on_progress_done)
        worker.configure(exe_path, workdir, rule=int(rule),
                         threads=max(1, int(threads)))
        worker.start()
        self.progress = worker
        self.log("阶段二后台校验线程已启动（独立引擎实例，不阻塞即时建议）")

    def _stop_progress(self) -> None:
        worker, self.progress = self.progress, None
        self._progress_gen = 0
        if worker is not None:
            worker.cancel()
            worker.stop()
            worker.close()

    def _phase1_verify(self, info) -> dict:
        """阶段一结论占位：只标“即时建议”，深算全部留给后台阶段二。"""
        win = bool(info is not None and verify.declares_win(info))
        steps = int(verify.mate_steps(info) or 0) if win else 0
        return {"status": verify.STATUS_UNVERIFIED if win else verify.STATUS_ABSENT,
                "label": "", "note": "即时建议（后台校验中）", "steps": steps,
                "elapsed_ms": 0.0, "phase": 1, "instant": True}

    def _submit_progress(self, sug: Optional[Suggestion]) -> bool:
        """把当前局面交给阶段二后台线程；返回 False 表示只能同步兜底。"""
        if not self._progressive_active() or sug is None or sug.move is None:
            return False
        # 定格期间不提交后台深算：用户要的是"这一帧的画面和建议都定住"，
        # 后台算完再回填只会让定格内容被悄悄改掉。
        if self.frozen_frame is not None:
            return False
        grid = self._submit_grid
        if grid is None or self.terminal is not None:
            return False
        payload = {
            "grid": np.array(grid, copy=True),
            "key": sug.grid_key,
            "color": int(sug.color or 0),
            "info": sug.info,
            "budget_ms": int(self.phase2_budget_ms or 0) or PHASE2_BUDGET_MS,
            "verify_ms": int(getattr(self, "verify_ms", 0) or 0) or int(verify.VERIFY_MS),
            "renju_rules": bool(getattr(self, "renju", True)),
            "dual_solve": bool(getattr(self, "dual_solve", True)),
            "last_point": getattr(self, "_prev_to_move", None),
            "local_roots": int(getattr(self, "vct_local_roots", 0) or 0)
            or int(verify.VCT_LOCAL_ROOTS),
            "line_ply_ms": int(verify.ENGINE_LINE_PLY_MS),
            "line_total_ms": int(verify.ENGINE_LINE_TOTAL_MS),
        }
        self._progress_gen = int(self.progress.submit(payload))
        self.phase_stats["phase1"] = int(self.phase_stats.get("phase1") or 0) + 1
        return True

    def _on_progress_done(self, res: dict) -> None:
        """阶段二回填：同一局面才替换阶段一建议，局面变化 / 终局一律丢弃。"""
        if self.terminal is not None:
            self.phase_stats["phase2_dropped"] += 1
            return
        # 定格期间一律不覆盖：否则画面定住了、结果却被后台线程改掉，
        # 用户看到的就是"定格了还在自己变"。
        if self.frozen_frame is not None:
            self.phase_stats["phase2_frozen"] = int(
                self.phase_stats.get("phase2_frozen") or 0) + 1
            self.phase_stats["phase2_dropped"] += 1
            return
        sug = self.state.suggestion
        if sug is None or not res.get("ok"):
            self.phase_stats["phase2_dropped"] += 1
            return
        if (tuple(res.get("key") or ()) != tuple(sug.grid_key or ())
                or int(res.get("color") or 0) != int(sug.color or 0)):
            self.phase_stats["phase2_dropped"] += 1      # 建议已被新局面的结果替换
            return
        cur = tuple(getattr(self, "_last_key", ()) or ())
        if cur and cur != tuple(sug.grid_key or ()):
            self.phase_stats["phase2_dropped"] += 1      # 盘面已变，结果过期
            self.log("丢弃过期后台校验结果（局面已变化）")
            return
        status = str(res.get("status") or "")
        # 后台线程改的是副本，最后一次引用赋值替换，UI 线程不会读到半更新对象
        new = replace(sug, verify=dict(sug.verify or {}))
        new.phase = 2
        new.phase2_ms = float(res.get("elapsed_ms") or 0.0)
        mv = res.get("move")
        if status == verify.STATUS_CONFIRMED and mv is not None:
            mv = (int(mv[0]), int(mv[1]))
            same = (sug.move is not None
                    and (int(sug.move[0]), int(sug.move[1])) == mv)
            hit = dict(res.get("hit") or {})
            hit.update({"status": verify.STATUS_CONFIRMED,
                        "label": "已确认杀（后台整线校验通过）",
                        "note": str(res.get("note") or ""),
                        "steps": int(res.get("steps") or 0),
                        "source": str(res.get("source") or ""),
                        "line": list(res.get("line") or ()),
                        "phase": 2, "confirmed_ms": sug.phase2_ms})
            new.verify = hit
            if not same:
                # 同一局面下后台收敛到另一杀点（已过禁手闸门与整线校验）：
                # 直接采纳该点并刷新浮窗，阶段一即时点留档便于追溯。
                new.prev_move = tuple(sug.move) if sug.move else ()
                new.move = mv
                self.phase_stats["phase2_retarget"] += 1
                self.log("阶段二在另一杀点 "
                         f"{coord_text(mv, self.cfg)} 收敛，已替换即时建议"
                         + (f"（原 {coord_text(tuple(new.prev_move), self.cfg)}）"
                            if new.prev_move else ""))
            self.phase_stats["phase2_confirmed"] += 1
            self.log(f"阶段二确认杀：{coord_text(new.move, self.cfg)}"
                     f"（{new.phase2_ms:.0f} ms，{hit.get('source') or '-'}）")
        else:
            prev = new.verify
            prev["phase"] = 2
            prev["phase2_status"] = status or verify.STATUS_UNVERIFIED
            prev["phase2_ms"] = new.phase2_ms
            prev["phase2_note"] = str(res.get("note") or "")
            self.log(f"阶段二未收敛（{status or '-'}），保留即时建议")
        self.phase_stats["phase2_done"] += 1
        if self.terminal is None:
            self.state.suggestion = new

    def _phase_label(self, sug: Optional[Suggestion]) -> str:
        """两阶段模式下的分级文案：即时建议 / 已确认杀 / 后台未收敛。"""
        if sug is None:
            return ""
        v = sug.verify or {}
        steps = int(v.get("steps") or 0)
        if int(getattr(sug, "phase", 1) or 1) >= 2:
            if str(v.get("status") or "") == verify.STATUS_CONFIRMED:
                label = f"已确认杀（后台校验 {sug.phase2_ms / 1000.0:.1f}s）"
                if steps:
                    label += f" · {steps} 步"
                prev = getattr(sug, "prev_move", ()) or ()
                if prev:
                    label += f" · 原即时点 {coord_text(tuple(prev), self.cfg)}"
                return label
            note = "后台未收敛，保持即时建议"
            return f"即时建议（{note}）"
        if verify.declares_win(sug.info):
            tail = f"+M{steps}" if steps else ""
            return f"即时建议 · 引擎自评{tail}（后台校验中）"
        return "即时建议（后台校验中）"

    def apply_engine_options(self, timeout_ms: int, threads: int, rule: int) -> None:
        self.rule = int(rule)
        self.engine_timeout_ms = int(timeout_ms)
        self.engine_threads = max(1, int(threads))
        self._reset_forbidden_cache()
        if self.engine is None:
            return
        try:
            self.engine.set_time_limit(self.effective_think_ms(timeout_ms))
            self.engine.set_threads(self.effective_threads(threads))
            self.engine.set_rule(rule)
        except EngineError as exc:
            self.log(f"引擎参数更新失败: {exc}")
            return
        # 换规则后重新实测原生避禁（standard/renju 才会下发 renju 档，需确认生效）
        self.verify_engine_rule()

    def set_full_power(self, on: bool) -> None:
        """完全形态：关闭渐进式即时点，让引擎用满思考时限全力搜索。

        开启后：progressive=False（不再走渐进即时点，等满「思考时限」的深算结果）、
        哈希内存放宽到 1GB、线程数取满 CPU 核心、深度上限放宽。棋力最强但响应慢，
        适合复盘/慢棋；赛制时钟紧时改用默认渐进模式（已是比赛级强点），或把
        「思考时限」调到几秒再开完全形态，兼顾棋力与用时。
        """
        on = bool(on)
        if on == self.full_power:
            return
        self.full_power = on
        self.progressive = not on
        self._apply_full_power_engine()
        self.log("完全形态：" + ("开启（全力搜索，响应较慢）" if on
                              else "关闭（渐进即时点）"))

    def _apply_full_power_engine(self) -> None:
        """把完全形态的引擎参数（内存/线程/深度）下发；引擎未启动时跳过。"""
        if self.engine is None:
            return
        try:
            import os
            cores = max(1, os.cpu_count() or 1)
            if self.full_power:
                self.engine.set_memory(1024)
                self.engine.set_threads(max(self.effective_threads(), cores))
                self.engine.set_max_depth(64)
            else:
                self.engine.set_memory(400)
                self.engine.set_threads(self.effective_threads())
        except EngineError as exc:
            self.log(f"完全形态切换失败: {exc}")

    def set_renju_think_ms(self, ms: int) -> None:
        """禁手规则下的单独思考时限（0=关闭，沿用普通时限）。立即作用于引擎。"""
        self.renju_think_ms = max(0, int(ms))
        if self.engine is None:
            return
        try:
            self.engine.set_time_limit(self.effective_think_ms(self.engine_timeout_ms))
        except EngineError as exc:
            self.log(f"引擎时限更新失败: {exc}")
        self.log("禁手局思考时限：%s" % (
            f"{self.renju_think_ms}ms（仅禁手规则生效）" if self.renju_think_ms
            else "关闭（沿用普通时限）"))

    def set_renju_threads(self, threads: int) -> None:
        """禁手规则下的单独线程数（0=关闭，沿用普通线程数）。立即作用于引擎。"""
        self.renju_threads = max(0, int(threads))
        if self.engine is None:
            return
        try:
            self.engine.set_threads(self.effective_threads(self.engine_threads))
        except EngineError as exc:
            self.log(f"引擎线程数更新失败: {exc}")
        self.log("禁手局线程数：%s" % (
            f"{self.renju_threads}（仅禁手规则生效）" if self.renju_threads
            else "关闭（沿用普通线程数）"))

    def effective_threads(self, threads: Optional[int] = None) -> int:
        """实际下发给引擎的线程数。禁手规则下允许单独配置更高线程数以加深搜索。"""
        base = max(1, int(self.engine_threads if threads is None else threads))
        extra = int(getattr(self, "renju_threads", 0) or 0)
        if self.renju and extra > base:
            return extra
        return base

    def effective_think_ms(self, timeout_ms: Optional[int] = None) -> int:
        """实际下发给引擎的思考时限。

        禁手局（标准禁手/连珠）下允许单独配置更高时限 ``renju_think_ms``（绝对毫秒）；
        未配置（0）或不高于普通时限时，行为与原来完全一致。
        """
        base = int(self.engine_timeout_ms if timeout_ms is None else timeout_ms)
        extra = int(getattr(self, "renju_think_ms", 0) or 0)
        if self.renju and extra > base:
            return extra
        return base

    def solve_think_ms(self) -> int:
        """本次求解实际下发的思考时限（ms）。

        在 ``effective_think_ms`` 基础上叠加「按步延长」：上一手引擎给出禁手点
        （说明当前时限下没算到禁手约束）时，本步用 ``boost_factor`` 倍时限复算，
        上限 ``boost_max_ms``，且只在下一手生效一次，避免长期拖慢节奏。
        """
        ms = int(self.effective_think_ms(self.engine_timeout_ms))
        if not self._boost_once:
            return max(1, ms)
        self._boost_once = False
        boosted = max(ms * max(2, int(self.boost_factor)), ms + 2000)
        boosted = min(max(1, int(self.boost_max_ms)), boosted)
        self.log(f"引擎上一手给出禁手点，本步时限延长至 {boosted}ms 复核")
        return max(1, boosted)

    # ------------------------------------------------------------------ 逻辑
    def set_self_color_mode(self, mode: str) -> None:
        """手动指定我方执子颜色（黑/白/自动）。

        有效颜色发生变化时必须作废当前局面的在途/已完成求解并重算：
        同一局面此前已按旧颜色提交过求解（_pending_key==key），结果回来
        归属色不符被"建议归属色过滤"清掉后不会再重新提交——换边后切色，
        第一手将永远等不到指引（用户实测）。"""
        if mode == self.self_color_mode:
            return
        self.self_color_mode = mode
        # 新模式下的有效颜色：手动黑/白直接确定；自动则看识色读数（未就绪=0）
        implied = (BLACK if mode == COLOR_BLACK
                   else WHITE if mode == COLOR_WHITE else 0)
        eff = implied if implied else (
            self._auto_color if self.color_probe else self.self_color)
        if eff != self.self_color:
            if eff:
                self.self_color = eff
            self._pending_key = ()
            self.state.suggestion = None
            self.log("我方颜色切换：%s，作废旧求解并按新颜色重算"
                     % ("我执" + self._color_name(eff) if eff else "回自动，等待识别"))

    # -------------------------------------------------- 我方执子颜色自动识别
    def set_color_probe(self, enabled: bool) -> None:
        """开关"我方执子颜色自动识别"（关闭后回到手动/盘面推断，行为不变）。"""
        enabled = bool(enabled)
        if enabled == self.color_probe:
            return
        self.color_probe = enabled
        self._auto_color = 0
        self._color_debounce.reset()
        self.color_reading = None
        self.color_probe_note = ""
        self.log("我方执子颜色自动识别：已开启" if enabled else "我方执子颜色自动识别：已关闭")

    def set_color_probe_rect(self, rect) -> None:
        """设置我方棋子图标采样框（帧内物理像素 x, y, w, h）。"""
        parsed = selfcolor.normalize_rect(rect)
        if parsed == self.color_probe_rect:
            return
        self.color_probe_rect = parsed
        self._auto_color = 0
        self._color_debounce.reset()
        self.color_reading = None
        self.color_probe_note = ""
        if parsed:
            self.log("我方棋子图标采样框：{0[0]},{0[1]} 尺寸 {0[2]}x{0[3]}".format(parsed))

    def set_color_probe_side(self, side: str) -> None:
        """我方所在栏位（bottom=下方 / top=上方），仅用于提示与日志。"""
        self.color_probe_side = "top" if str(side) == "top" else "bottom"

    def set_color_probe_need(self, need: int) -> None:
        """防抖所需连续帧数（越小切换越快，越大越抗抖动）。"""
        try:
            need = max(1, int(need))
        except (TypeError, ValueError):
            return
        if need == self.color_probe_need:
            return
        self.color_probe_need = need
        self._color_debounce.need = need

    def _color_name(self, color: int) -> str:
        return "黑" if int(color) == BLACK else ("白" if int(color) == WHITE else "未定")

    def set_color_probe_auto(self, enabled: bool) -> None:
        """自动定位图标开关：开启后在 ROI 内自动找实心圆棋子图标，免手工框选。"""
        enabled = bool(enabled)
        if enabled == self.color_probe_auto:
            return
        self.color_probe_auto = enabled
        self._locate_cache = {}
        self._locate_stamp = 0.0
        self.color_probe_fallback = not enabled
        self._auto_color = 0
        self._color_debounce.reset()
        self.log("自动定位棋子图标：" + ("开启" if enabled else "关闭（回退手工框选）"))

    def set_color_roi(self, roi) -> None:
        """设置自动定位搜索区域 ROI（帧内像素 x, y, w, h）；空表示左侧栏默认。"""
        parsed = selfcolor.normalize_rect(roi)
        if parsed == tuple(self.color_roi or ()):
            return
        self.color_roi = parsed
        self._locate_cache = {}
        self._locate_stamp = 0.0
        if parsed:
            self.log("自动定位 ROI：{0[0]},{0[1]} 尺寸 {0[2]}x{0[3]}".format(parsed))

    def set_color_validate(self, enabled: bool) -> None:
        """落子一致性校验开关。"""
        enabled = bool(enabled)
        if enabled == self.color_validate:
            return
        self.color_validate = enabled
        if not enabled:
            self._color_conflicts = 0
            self.color_validate_note = ""
        self.log("落子一致性校验：" + ("开启" if enabled else "关闭"))

    def set_swap_advice_enabled(self, enabled: bool) -> None:
        """兼容界面命名的换边建议开关入口。"""
        self.set_swap_advice(enabled)

    def _apply_probe_state(self, st: UiState) -> None:
        """把采样框/自动识色结果与来源写入状态快照，供界面显示。"""
        st.probe_rect = tuple(self.color_probe_rect)
        st.probe_color = self._auto_color if self.color_probe else 0
        st.color_note = self.color_probe_note if self.color_probe else ""
        st.color_probe_source = self.color_probe_source if self.color_probe else ""
        st.color_pair_note = self.color_pair_note if self.color_probe else ""
        st.color_validate_note = self.color_validate_note
        st.color_conflicts = int(self._color_conflicts)
        st.color_reprobe = bool(self._fast_reprobe_frames > 0)
        # 来源展示与 tick 的颜色解析优先级保持一致：
        # 手动指定 > 落子确认锁 > 图标识色 > 盘面推断
        # （手动排最前：换色热键切换后 HUD 必须立即反映，否则用户以为
        # 切换没生效——"落子确认"只是无手动时的自动结论）
        if self.self_color_mode in (COLOR_BLACK, COLOR_WHITE):
            st.color_source = COLOR_SOURCE_MANUAL
        elif self._color_lock in (BLACK, WHITE):
            st.color_source = COLOR_SOURCE_CONFIRM
            st.color_note = ("落子确认：我执%s（按建议落子自动确认，"
                             "换边后图标读不出身份，此结论更可靠；"
                             "可按换色键改手动）"
                             % self._color_name(self._color_lock))
        elif self.color_probe and self._auto_color in (BLACK, WHITE):
            st.color_source = COLOR_SOURCE_PROBE
        elif self.color_probe:
            st.color_source = COLOR_SOURCE_UNKNOWN
        else:
            st.color_source = COLOR_SOURCE_BOARD

    def _locate_icons(self, frame: Optional[np.ndarray]) -> dict:
        """图标定位缓存：只读缓存 + 后台线程刷新，界面线程绝不等定位结果。

        实测 locate_pair 单次约 600ms（左侧整栏跑 HoughCircles）。原实现即使
        带 250ms 间隔，也等于几乎每帧都在界面线程里同步阻塞 600ms，预览因此
        只剩 1~2fps、按 F8 也像没反应（tick 卡住 → 定时器排不上、热键回调
        排不上）。这里改为：主线程只读缓存（过期也继续用旧结论判色），缓存
        过期且无在途任务时把当前帧复制一份交给后台线程重算，算完回写。
        """
        if frame is None:
            return self._locate_cache
        now = time.time() * 1000.0
        # 定位成功后位置基本不变（换边只改图标颜色，靠每帧判色就能跟上），
        # 间隔放宽省 CPU；未定位成功时保持较短间隔继续找。
        ok = bool(self._locate_cache.get("ok"))
        interval = float(self._locate_interval_ms) * (3.0 if ok else 1.0)
        stale = (not self._locate_cache) or (now - self._locate_stamp >= interval)
        if stale and not self._locate_inflight:
            self._locate_inflight = True
            self._locate_stamp = now
            roi = tuple(self.color_roi) if self.color_roi else None
            side = self.color_probe_side

            def work(img) -> None:
                try:
                    pair = selfcolor.locate_pair(img, roi=roi, side=side)
                except Exception as exc:      # 后台异常不能带崩预览链路
                    pair = {"ok": False, "mine": None,
                            "note": "图标定位异常：%s" % (exc,)}
                with self._locate_lock:
                    self._locate_cache = pair
                    self._locate_inflight = False

            try:
                snapshot = frame.copy()       # 采集缓冲可能被下一帧复用，必须复制
            except Exception:
                snapshot = frame
            threading.Thread(target=work, args=(snapshot,), daemon=True,
                             name="gomoku-locate").start()
        return self._locate_cache

    def probe_self_color(self, frame: Optional[np.ndarray] = None) -> int:
        """采样我方棋子图标，返回防抖后稳定的我方颜色（0=尚未识别出结果）。

        采样顺序：自动定位（左侧栏 ROI 内找实心圆图标 + 上下双栏互斥校验）
        优先，定位失败再回退到手工框选矩形。采样失败或置信度低时保持上次稳定
        结论，并由 color_probe_note 给出"沿用当前设置"的提示。
        """
        if not self.color_probe:
            self.color_probe_note = ""
            self.color_probe_source = ""
            self.color_pair_note = ""
            return 0
        if frame is None:
            frame = self.frozen_frame if self.frozen_frame is not None else None
        rect = tuple(self.color_probe_rect)
        source = "manual"
        self.color_pair_note = ""
        if self.color_probe_auto:
            pair = self._locate_icons(frame)
            if pair.get("conflict"):
                # 上下栏图标同色 = 采样异常，本帧整帧不采信
                self.color_probe_source = ""
                self.color_pair_note = pair.get("note") or "上下栏图标同色，采样异常"
                keep = self._color_name(self._auto_color) if self._auto_color else "手动设置"
                self.color_probe_note = (
                    "自动识色：双栏互斥校验失败（%s），本帧不采信，沿用%s"
                    % (pair.get("note") or "同色", keep))
                return self._auto_color
            pair_ok = bool(pair.get("ok")) and pair.get("mine") is not None
            if pair_ok:
                rect = tuple(pair["mine"].rect)
                source = "auto"
                self.color_probe_fallback = False
                self.color_pair_note = pair.get("note") or "自动定位命中"
            else:
                self.color_probe_fallback = True
                if self._locate_inflight and not self._locate_cache:
                    # 首次定位在后台算，界面线程不等它，提示保持中性避免误导
                    self.color_pair_note = "正在后台定位棋子图标…"
                else:
                    self.color_pair_note = (
                        "自动定位不可用：%s" % (pair.get("note") or "未定位到图标"))
                self.color_probe_source = "manual"
        if self.color_probe_fallback and not rect:
            self.color_probe_source = ""
            stable = self._auto_color
            self.color_probe_note = (
                ("正在后台定位棋子图标，定位完成前沿用"
                 if self._locate_inflight and not self._locate_cache
                 else "自动定位失败且未设置手动采样框，沿用")
                + (self._color_name(stable) if stable else "手动设置"))
            return stable
        if not rect:
            self.color_probe_note = "未设置采样框，沿用当前设置"
            return self._auto_color
        self.color_probe_source = source
        # 换边/强制重判窗口：只需 1 帧一致即采信，避免换边后迟迟跟不上翻色
        need = 1 if self._fast_reprobe_frames > 0 else self.color_probe_need
        self._color_debounce.need = need
        reading = selfcolor.judge_frame(frame, rect)
        self.color_reading = reading
        stable = self._color_debounce.push(reading)
        src_text = "自动定位" if source == "auto" else "手工框选"
        if stable in (BLACK, WHITE):
            flipped = bool(self._auto_color) and int(self._auto_color) != int(stable)
            self._auto_color = stable
            if self._fast_reprobe_frames > 0:
                self._fast_reprobe_frames = 1 if self._fast_reprobe_frames > 1 else 0
                if flipped:
                    self.log("换边后重判：我执%s" % self._color_name(stable))
            self.color_probe_note = (
                f"自动识色（{src_text}）：我执{'黑' if stable == BLACK else '白'}"
                f"（亮度 {reading.brightness:.0f}，置信度 {reading.confidence:.2f}，"
                f"连续 {self._color_debounce.streak} 帧一致）")
        elif reading.ok and reading.color in (BLACK, WHITE):
            self.color_probe_note = (
                f"自动识色（{src_text}）：候选{self._color_name(reading.color)}，"
                f"待连续 {need} 帧确认"
                f"（亮度 {reading.brightness:.0f}，置信度 {reading.confidence:.2f}）")
        else:
            fallback = self._color_name(self._auto_color) if self._auto_color else "手动设置"
            self.color_probe_note = (
                f"自动识色（{src_text}）：{reading.note or '采样失败'}，沿用{fallback}"
                f"（亮度 {reading.brightness:.0f}，置信度 {reading.confidence:.2f}）")
        return self._auto_color

    def _check_stone_consistency(self, grid: Optional[np.ndarray],
                                 to_move: int) -> None:
        """落子一致性校验：轮我方落子时，新增子颜色应等于识别出的我方颜色。

        连续冲突达到阈值说明颜色判定或棋盘识别有问题，清空防抖并强制重判。
        """
        if grid is None:
            self._prev_grid = None
            return
        prev = self._prev_grid
        self._prev_grid = grid.copy()
        last_move = self._prev_to_move
        self._prev_to_move = int(to_move or 0)
        if not self.color_validate or not self.color_probe:
            self.color_validate_note = ""
            return
        # 用当前有效我方颜色（手动/落子确认锁优先于图标读数）作比对基准
        mine = (self.self_color if self.self_color in (BLACK, WHITE)
                else self._auto_color)
        if prev is None or prev.shape != grid.shape or mine not in (BLACK, WHITE):
            self.color_validate_note = ""
            return
        added = np.argwhere((prev == EMPTY) & (grid != EMPTY))
        if len(added) == 0:
            return
        if len(added) > 1:
            self._color_conflicts = 0
            self.color_validate_note = "落子校验：本帧新增 %d 子，跳过校验" % len(added)
            return
        if last_move and int(last_move) != int(mine):
            # 上一手轮到对手，新增子本就不该是我方颜色，不作冲突
            self.color_validate_note = (
                "落子校验：上一手轮到%s方，跳过" % self._color_name(last_move))
            return
        row, col = int(added[0][0]), int(added[0][1])
        value = int(grid[row, col])
        if value == int(mine):
            self._color_conflicts = 0
            self.color_validate_note = (
                "落子校验：新增%s子与我方执%s一致" % (self._color_name(value),
                                            self._color_name(mine)))
            return
        self._color_conflicts += 1
        self.color_validate_note = (
            "落子校验：新增%s子与我方执%s冲突（%d/%d）"
            % (self._color_name(value), self._color_name(mine),
               self._color_conflicts, self.color_conflict_limit))
        if self._color_conflicts >= max(1, self.color_conflict_limit):
            self.force_reprobe("落子一致性连续冲突")

    def _detect_advice_follow(self, grid: Optional[np.ndarray],
                              to_move: int) -> None:
        """落子确认：新增子恰好落在当前建议点上 → 执行建议的是用户本人。

        对手不会看着本程序的 HUD 落子，因此"新增子==建议点"是对局中唯一
        可靠的身份证据。换边后两个玩家块图标仍是一黑一白，图标识色原理上
        读不出"哪块是我"，本方法给出并锁定真实我方颜色（_color_lock）。

        ``to_move`` 为本帧（落子后）的轮转方；落子方颜色 = 其相反数
        （轮转奇偶铁律），须与建议的归属色一致才采信。
        """
        if grid is None:
            self._follow_prev_grid = None
            return
        prev = self._follow_prev_grid
        self._follow_prev_grid = grid.copy()
        if prev is None or prev.shape != grid.shape:
            return
        added = np.argwhere((prev == EMPTY) & (grid != EMPTY))
        if len(added) != 1:
            return
        if self._swap_confirm_moves > 0:
            self._swap_confirm_moves -= 1
        sug = self.state.suggestion
        if sug is None:
            return
        move = tuple(getattr(sug, "move", ()) or ())
        if len(move) != 2:
            return
        row, col = int(added[0][0]), int(added[0][1])
        if (int(move[0]), int(move[1])) != (col, row):
            return
        to_move_before = WHITE if int(to_move or 0) == BLACK else BLACK
        if int(getattr(sug, "color", 0) or 0) != int(to_move_before):
            return
        if self._color_lock != int(to_move_before):
            self._color_lock = int(to_move_before)
            self.log("落子确认：建议点 %s 被执行，确认并锁定我执%s"
                     % (coord_text(move, self.cfg),
                        self._color_name(self._color_lock)))

    def force_reprobe(self, reason: str = "") -> None:
        """强制重新判定我方颜色：清空防抖与旧结论，下个采样帧重新积累。"""
        self._auto_color = 0
        self._color_conflicts = 0
        # 只重判颜色，不丢已经定位好的光标位置：换边只改图标明暗，图标位置
        # 不变；把缓存也清掉会让重判落到"后台重新定位"上，颜色要多等几百毫秒
        # 甚至在这期间回落旧色。位置真变了靠常规周期重定位自愈。
        if hasattr(self._color_debounce, "reset"):
            self._color_debounce.reset()
        self._fast_reprobe_frames = 2
        self._color_reprobe = True
        self.color_validate_note = "已强制重判我方颜色（%s）" % (reason or "手动触发")
        self.log("强制重判我方颜色：%s" % (reason or "手动触发"))

    def _resolve_color(self, state: BoardState) -> int:
        if self.self_color_mode == COLOR_BLACK:
            return BLACK
        if self.self_color_mode == COLOR_WHITE:
            return WHITE
        # 自动：把"后落的一方"当作我方，回合制小游戏里玩家通常后手应对
        if state is None:
            return self._auto_color or BLACK
        blacks = int(np.count_nonzero(state.grid == BLACK))
        whites = int(np.count_nonzero(state.grid == WHITE))
        return BLACK if blacks <= whites else WHITE

    def update_config(self, cfg: BoardConfig) -> None:
        self.cfg = cfg
        self.recognizer = BoardRecognizer(cfg)

    def log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.logs.append(f"[{stamp}] {text}")
        if len(self.logs) > 300:
            del self.logs[:150]

    # -------------------------------------------------------------- 赛场流程
    def set_opening_area(self, size: int) -> None:
        """开局区域：0=不限，3=中央3×3，5=中央5×5，-1=标准连珠（按手数 天元/3×3/5×5）。"""
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        if size == -1:
            pass                       # 标准连珠开局：按手数动态决定区域
        elif size <= 0:
            size = 0
        elif size % 2 == 0:
            size -= 1
        if size == self.opening_area:
            return
        self.opening_area = size
        self.state.opening_area = size
        self.state.opening_active = False
        self.state.opening_rect = ()
        self.state.opening_hit = ""
        self._opening_rect_now = ()
        self.log("开局区域：" + ("标准连珠（天元/3×3/5×5）" if size == -1
                              else "不限" if not size else "%d×%d" % (size, size)))

    def set_follow_turn(self, enabled: bool) -> None:
        """跟随落子方：开启后不再按我方颜色过滤，始终给盘面当前落子方建议。"""
        enabled = bool(enabled)
        if enabled == self.follow_turn:
            return
        self.follow_turn = enabled
        # 目标落子方变了，旧建议与在途求解结果都不再适用
        self.state.suggestion = None
        self._pending_key = ()
        self.log("跟随落子方：" + ("开启" if enabled else "关闭"))

    def opening_rect(self, grid=None) -> tuple:
        """当前开局区域 (col0, row0, col1, row1)；未启用或盘面不可用时返回空元组。

        opening_area=-1 为标准连珠开局：按盘面手数动态决定——第1手(0子)仅天元、
        第2手(1子)中央3×3、第3手(2子)中央5×5。
        """
        size = int(self.opening_area or 0)
        if size == 0:
            return ()
        if grid is None:
            board = self.state.board
            grid = None if board is None else board.grid
        if grid is None:
            rows, cols = 15, 15
        else:
            rows, cols = int(grid.shape[0]), int(grid.shape[1])
        if size == -1:
            stones = int(np.count_nonzero(grid)) if grid is not None else 0
            size = {0: 1, 1: 3, 2: 5}.get(stones, 0)
            if size <= 0:
                return ()
        size = min(size, rows, cols)
        if size % 2 == 0:
            size -= 1
        if size <= 0:
            return ()
        half = size // 2
        cc, cr = cols // 2, rows // 2
        return (cc - half, cr - half, cc + half, cr + half)

    @staticmethod
    def in_opening_area(move, rect) -> bool:
        """落点是否在开局区域内。"""
        if not rect or not move:
            return False
        try:
            c, r = int(move[0]), int(move[1])
        except (TypeError, ValueError, IndexError):
            return False
        c0, r0, c1, r1 = rect
        return c0 <= c <= c1 and r0 <= r <= r1

    def opening_limit_active(self, stones: int) -> bool:
        """按盘面已落子数判断是否仍处前三手（0/1/2 子）。"""
        return int(self.opening_area or 0) != 0 and int(stones) < 3

    def _opening_hint(self, stones: int, rect=None) -> str:
        """生成"第 N 手须在开局区域内落子"的提示文案（行列按 1 起计数）。"""
        rect = rect or self._opening_rect_now or self.opening_rect()
        if not rect:
            return ""
        c0, r0, c1, r1 = rect
        if int(self.opening_area or 0) == -1:
            rule = {0: "第 1 手须下天元", 1: "第 2 手须在中央 3×3 内",
                    2: "第 3 手须在中央 5×5 内"}.get(int(stones), "")
            if rule:
                return rule
        return ("第 %d 手须在开局区域内落子（%d-%d 列 / %d-%d 行）"
                % (int(stones) + 1, c0 + 1, c1 + 1, r0 + 1, r1 + 1))

    # ------------------------------------------------------------ 三手交换换边
    def set_swap_advice(self, enabled: bool) -> None:
        """三手交换换边建议开关（默认开）；关闭后不再评估也不再显示结论。"""
        enabled = bool(enabled)
        if enabled == self.swap_advice:
            return
        self.swap_advice = enabled
        if not enabled:
            self._swap_key = ()
            self._swap_cache = None
            self._swap_inflight = ()
            self._swap_error = ""
            self._swap_window_on = False
            st = self.state
            st.swap_active = False
            st.swap_verdict = -1
            st.swap_text = ""
            st.swap_detail = ""
            st.swap_pending = False
        self.log("三手交换换边建议：" + ("开启" if enabled else "关闭"))

    def _reset_swap(self, key: tuple = ()) -> None:
        self._swap_key = key
        self._swap_cache = None
        self._swap_inflight = ()
        self._swap_error = ""

    def _submit_swap(self, board: BoardState, key: tuple) -> bool:
        """提交一次"轮到白方"的局面评估，用于三手交换换边比较。"""
        if self.worker is None or board is None:
            return False
        if self._swap_inflight:
            return False
        seq = alternate_sequence(board.grid)
        stones = []
        for (c, r, stone_color) in seq:
            # 与普通求解一致："我"一律映射 side=1；此处"我"取白方，即轮白走
            side = 1 if stone_color == WHITE else 2
            stones.append((c, r, side))
        # 换边评估用短时限：分辨花月/浦月级黑大优与均势开局只需 1 秒量级
        # （大优局面 Eval 数值差异极大，且必胜会返回 mate），同时避免长时间
        # 占用串行求解队列、拖慢换边窗口内的第 4 手本手建议。
        try:
            swap_ms = int(min(1500, max(300,
                         self.effective_think_ms(self.engine_timeout_ms))))
        except Exception:
            swap_ms = 800
        timeout = max(5.0, swap_ms / 1000.0 + 5.0)
        self.worker.submit({
            "stones": stones,
            "my_color": 2,
            "key": key,
            "timeout": timeout,
            "think_ms": swap_ms,
            "kind": "swap",
        })
        self._swap_inflight = key
        self.log("提交换边评估：%d 子局面（轮白方）" % len(stones))
        return True

    def _on_swap_done(self, result: dict) -> None:
        self._swap_inflight = ()
        if not result.get("ok"):
            self._swap_error = str(result.get("error") or "求解失败")
            self.log("换边评估失败：%s" % self._swap_error)
            return
        if result.get("key") != self._swap_key:
            # 局面已变（第 4 手已落 / 新局），结论作废
            return
        info = result.get("info")
        score = mover_score(info)
        if score is None:
            self._swap_error = "引擎未返回评分（Eval 缺失）"
            return
        self._swap_error = ""
        self._swap_cache = {
            "key": result.get("key"),
            "score": score,
            "depth": int(getattr(info, "depth", 0) or 0),
            "eval_text": str(getattr(info, "eval_text", "") or ""),
            "ms": int(result.get("ms", 0) or getattr(info, "elapsed_ms", 0) or 0),
            "nodes": int(getattr(info, "nodes", 0) or 0),
            "stamp": time.time(),
        }
        self.log("换边评估完成：轮白 Eval %s（深度 %d）"
                 % (_fmt_score(score), self._swap_cache["depth"]))

    def _update_swap(self, st: UiState, board: BoardState, key: tuple,
                     stones_now: int, to_move: int) -> None:
        """维护三手交换换边建议：只在"前三手完成且轮到白方"窗口内生效。"""
        st.swap_enabled = bool(self.swap_advice)
        # 3 子即进入换边窗口（连珠 3 子必轮白）。不再依赖 to_move 判定：
        # 识别抖动瞬间轮转可能误判为黑，窗口漏开会让整个 20+ 秒换边倒计时没有建议。
        active = bool(self.swap_advice and stones_now == 3)
        # 换边窗口关闭的那一刻（第 4 手落定）触发一次我方颜色快速重判
        if self._swap_window_on and not active:
            self._swap_window_on = False
            if self.color_probe:
                self._fast_reprobe_frames = max(self._fast_reprobe_frames, 3)
                self.log("换边窗口结束：我方颜色转入快速重判（防抖降为 1 帧）")
            # 换边落子确认期：换边后两个玩家块图标仍是一黑一白，图标识色
            # 原理上读不出"哪块是我"（用户实测换边后识别不翻转）。若我方曾
            # 建议换边（或评估未出结论），用户可能已换边执黑——按实际落子方
            # 给建议，用户照建议落子即确认身份（_detect_advice_follow）。
            # 结论为"不换边"时用户大概率未换边，不开确认期以免给对手回合
            # 出指引。
            if int(self._swap_last_verdict) != 0:
                self._swap_confirm_moves = 4
                self.log("换边窗口结束：进入落子确认期（最多 4 步），"
                         "按实际落子方给建议以确认我方颜色")
        st.swap_active = active
        if not active:
            st.swap_verdict = -1
            st.swap_text = ""
            st.swap_detail = ""
            st.swap_depth = 0
            st.swap_ms = 0
            st.swap_white = None
            st.swap_black = None
            st.swap_pending = False
            if key != self._swap_key:
                self._reset_swap(key)
            return
        self._swap_window_on = True
        if key != self._swap_key:
            self._reset_swap(key)
        if self._swap_cache is None or self._swap_cache.get("key") != key:
            st.swap_pending = True
            st.swap_verdict = -1
            st.swap_text = "正在评估换边（引擎计算两侧期望…）" if not self._swap_error else (
                "换边评估失败：%s" % self._swap_error)
            st.swap_detail = ""
            if board is not None and not self._swap_inflight:
                if not self._submit_swap(board, key):
                    st.swap_text = "换边评估排队中…"
            return
        cache = self._swap_cache
        score = float(cache["score"])
        # Rapfi 的 Eval 是轮走方视角：本局面轮白方落第 4 手，
        # 故 我执白（不换边）期望 = +score，我执黑（换边）期望 = -score。
        white_score = score
        black_score = -score
        verdict, text = swap_sides(white_score, black_score)
        st.swap_pending = False
        st.swap_verdict = verdict
        self._swap_last_verdict = int(verdict)
        st.swap_text = text
        st.swap_white = white_score
        st.swap_black = black_score
        st.swap_depth = int(cache.get("depth") or 0)
        st.swap_ms = int(cache.get("ms") or 0)
        bits = ["评分来源：Rapfi 引擎 Eval（受评局面为第 3 手后轮到白方）"]
        if cache.get("eval_text"):
            bits.append(str(cache["eval_text"]))
        bits.append("搜索深度 d%d" % st.swap_depth if st.swap_depth else "深度未报告")
        if st.swap_ms:
            bits.append("%dms" % st.swap_ms)
        bits.append("换算：我执白期望=轮白方视角评分，我执黑期望=其相反数（零和）")
        st.swap_detail = " · ".join(bits)

    def opening_candidates(self, grid, color, rect, banned=()) -> list:
        """开局区域内的合法空点，靠近已有棋子者优先（越靠中心越优）。"""
        cells = []
        if grid is None or not rect:
            return cells
        rows, cols = int(grid.shape[0]), int(grid.shape[1])
        c0, r0, c1, r1 = rect
        cc, cr = (c0 + c1) / 2.0, (r0 + r1) / 2.0
        fouls = set()
        if self.renju and int(color) == BLACK:
            fouls = set(self.forbidden_points(grid).keys())
        for r in range(max(0, r0), min(rows - 1, r1) + 1):
            for c in range(max(0, c0), min(cols - 1, c1) + 1):
                if int(grid[r, c]) != 0:
                    continue
                if (c, r) in fouls or (c, r) in set(banned or ()):
                    continue
                near = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if not dr and not dc:
                            continue
                        rr, ccc = r + dr, c + dc
                        if 0 <= rr < rows and 0 <= ccc < cols and int(grid[rr, ccc]) != 0:
                            near += 1
                # 先内圈贴近已有棋子，再尽量贴近区域中心，最后按行列稳定排序
                cells.append(((-near, abs(r - cr) + abs(c - cc), r, c), (c, r)))
        cells.sort(key=lambda it: it[0])
        return [mv for _k, mv in cells]

    def pick_opening_move(self, grid, color, rect, banned=()) -> Optional[tuple]:
        """在开局区域内挑一个合法落点（避开禁手），无可用点时返回 None。"""
        cells = self.opening_candidates(grid, color, rect, banned)
        return tuple(cells[0]) if cells else None

    def pick_black3_move(self, grid, color, rect=()) -> Optional[tuple]:
        """黑3（执黑第 3 手）确定性开局应对：白2 关于天元的中心对称点。

        用户反馈第 3 步指引"乱跳"。根因：strong 策略走引擎求解，短时限下
        多个等价点评分接近，识别噪声/搜索抖动都会让最优点在它们之间反复跳。
        改为确定性开局库：黑1天元、白2 落定后，黑3 取白2 关于天元的中心
        对称点——完全由盘面决定、幂等、不受引擎与识别抖动影响；黑棋以天元
        为轴向两侧呼应，属稳健折中下法（不开大优、降低被换边动机）。

        白2 取"离天元最近的白子"，容忍零星幻影白子；对称点越界/被占/禁手
        时回退到开局区域最靠中心的合法点。
        """
        if grid is None:
            return None
        rows, cols = int(grid.shape[0]), int(grid.shape[1])
        cc, cr = cols // 2, rows // 2                      # 天元
        whites = np.argwhere(grid == WHITE)

        def in_rect(c, r):
            return (not rect) or (int(rect[0]) <= c <= int(rect[2])
                                  and int(rect[1]) <= r <= int(rect[3]))

        if whites.size == 0:
            return self.pick_opening_move(grid, color, rect)
        wr, wc = min(((int(p[0]), int(p[1])) for p in whites),
                     key=lambda rc: (rc[0] - cr) ** 2 + (rc[1] - cc) ** 2)
        mr, mc = 2 * cr - wr, 2 * cc - wc                  # 中心对称
        fouls = set()
        if self.renju and int(color) == BLACK:
            fouls = set(self.forbidden_points(grid).keys())
        if (0 <= mr < rows and 0 <= mc < cols
                and grid[mr, mc] == 0 and (mc, mr) not in fouls
                and in_rect(mc, mr)):
            return (mc, mr)
        return self.pick_opening_move(grid, color, rect)

    def cursor_suppress_cells(self, frame) -> set:
        """把系统光标物理坐标反算成棋盘交点，返回需抑制白子判定的格集合。

        游戏内瞄准器/光标图案直径可达 1~2 个格距（亮白圆环+装饰箭头），只抑制
        最近一个交点罩不住图案边缘（用户实测：瞄准器圆环下缘被读成假白子，
        预览 HUD 报"黑1·白3 比例异常"）。改为抑制光标半径
        ``cursor_guard_radius`` 格距内的**所有**交点；被误清的真实白子由
        棋子持久化补回机制兜底（下一帧自动补回，不丢子）。棋盘未标定、
        非 Windows、静态帧（无真实屏幕位置）时返回空集合。
        """
        if not getattr(self, "cursor_guard", False) or frame is None:
            self._cursor_hint = None
            return set()
        if not self.cfg.ready():
            self._cursor_hint = None
            return set()
        # 静态图片/定格帧没有真实屏幕光标语义，不抑制
        if self.frozen_frame is not None:
            self._cursor_hint = None
            return set()
        kind = getattr(self.source, "kind", "") if self.source is not None else ""
        if kind not in ("wgc", "dxgi"):
            self._cursor_hint = None
            return set()
        cursor = winlayer.get_cursor_pos()
        if cursor is None:
            self._cursor_hint = None
            return set()
        origin = screenmap.source_origin(self.source, frame,
                                          getattr(self, "monitor_index", 1))
        scale = screenmap.frame_scale(frame.shape, origin)
        fx, fy = screenmap.to_frame(cursor, origin, scale)
        rows, cols = self.cfg.rows, self.cfg.cols
        # 采样轴为最近交点，用 grid_to_screen 的帧内坐标近似（与 warp 前同系）
        spacing = 0.0
        corners = self.cfg.corners
        if corners:
            c0x, c0y = corners[0]
            c1x, c1y = corners[1]
            spacing = (float(np.hypot(c1x - c0x, c1y - c0y))
                       / max(cols - 1, 1))
        if spacing <= 0:
            self._cursor_hint = None
            return set()
        radius2 = (self.cursor_guard_radius * spacing) ** 2
        hint_d2 = (3.0 * spacing) ** 2
        cells = set()
        best = None
        best_d2 = 1e18
        for r in range(rows):
            for c in range(cols):
                sx, sy = self.recognizer.grid_to_screen(c, r)
                d2 = (sx - fx) ** 2 + (sy - fy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = (c, r)
                if d2 <= radius2:
                    cells.add((c, r))
        # 光标最近交点提示（≤3 格距内有效）：白>黑 奇偶守卫的"就近剔除"
        # 兜底要用——瞄准器假白子紧贴光标，超出抑制半径时按距离剔除
        self._cursor_hint = best if (best is not None
                                     and best_d2 <= hint_d2) else None
        return cells

    # -------------------------------------------------------------- 禁手规则
    def set_rule(self, rule: int) -> None:
        """切换规则（0 无禁手 / 1 标准禁手 / 2 连珠），并清空禁手点/抓禁缓存。

        规则会同步下发给引擎（Rapfi ``INFO rule``），禁手局还按需提高搜索时限。
        """
        rule = int(rule)
        if rule == self.rule:
            return
        self.rule = rule
        self._reset_forbidden_cache()
        # 规则切换后旧结论一律作废：拉黑点/重算计数只在同一规则内有效，否则切到
        # 无禁手再切回标准禁手时，旧的"已排除点"仍被跳过；禁手落子判定同样清空
        self._banned = {}
        self._forbidden_retry = {}
        self._boost_once = False
        self.state.forbidden = ()
        self.state.forbidden_key = ()
        self.state.forbidden_hit = ""
        self.state.foul_move = ()
        self.state.foul_note = ""
        self._prev_board_grid = None
        self._engine_foul_count = 0
        self.state.engine_foul_count = 0
        self.state.catch_point = ()
        self.state.catch_note = ""
        self.state.catch_key = ()
        if self.engine is not None:
            try:
                self.engine.set_rule(rule)
                self.engine.set_time_limit(self.effective_think_ms(self.engine_timeout_ms))
            except EngineError as exc:
                self.log(f"规则同步引擎失败: {exc}")
            except AttributeError as exc:
                # 引擎对象不具备规则接口（测试桩/第三方实现）时不应中断界面线程
                self.log(f"引擎不支持规则下发: {exc}")
        self.log("规则切换为 %s" % rule_text(rule))
        # 禁手规则下立刻实测引擎是否原生避禁，把结论固化到状态里
        if self.renju:
            self.verify_engine_rule()

    def verify_engine_rule(self) -> bool:
        """实测引擎在当前规则下是否原生规避黑方禁手（三三自检局面）。

        这是"引擎原生避禁"唯一的可信依据：Rapfi 分 standard(1)/renju(2) 两档，
        本程序标准禁手与连珠都下发 renju(2)。下发改错或引擎版本差异都会让引擎
        重新吐禁手点，届时本地兜底仍能救场，但必须显式告警并计入违规次数。
        """
        if not self.renju or self.engine is None:
            return True
        probe = getattr(self.engine, "probe_renju_avoid", None)
        if probe is None:
            return True
        try:
            avoided, move = probe(probe_ms=300,
                                  restore_ms=self.effective_think_ms(self.engine_timeout_ms))
        except Exception as exc:                # 自检失败不阻塞主流程
            self.log(f"引擎规则自检异常（忽略）：{exc}")
            return True
        self._engine_rule_ok = bool(avoided)
        self.state.engine_rule_ok = bool(avoided)
        if avoided:
            self.log("引擎规则自检通过：Rapfi 在连珠规则下原生规避黑方禁手（自检落点 %s）"
                     % (coord_text(move, self.cfg) if move else "无"))
        else:
            self.log("引擎规则自检未通过：Rapfi 在自检局面仍走三三禁手点 %s，"
                     "已回退本地禁手兜底"
                     % (coord_text(move, self.cfg) if move else "未知"))
        return self._engine_rule_ok

    @property
    def renju(self) -> bool:
        """当前是否为禁手规则（标准禁手/连珠）。"""
        return self.rule in (RULE_STANDARD, RULE_RENJU)

    def _reset_forbidden_cache(self) -> None:
        self._forbidden_key = ()
        self._forbidden_map = {}
        self._catch_key = ()
        self._catch_map = {}
        self._catch_seq_key = ()
        self._catch_seq_info = None

    def forbidden_points(self, grid) -> dict:
        """当前盘面黑方禁手点 -> 原因；非禁手规则返回空字典（按局面 key 缓存）。"""
        if not self.renju or grid is None:
            return {}
        key = grid_key(grid)
        if key != self._forbidden_key:
            self._forbidden_key = key
            self._forbidden_map = renju.forbidden_points(grid)
        return self._forbidden_map

    def forbidden_cells(self, grid) -> tuple:
        """当前盘面黑方禁手点坐标元组（按行列排序）。"""
        return tuple(sorted(self.forbidden_points(grid).keys(), key=lambda p: (p[1], p[0])))

    def catch_points(self, grid) -> dict:
        """白方抓禁杀点 -> 依据（按局面 key 缓存）；非禁手规则返回空字典。"""
        if not self.renju or grid is None:
            return {}
        key = grid_key(grid)
        if key != self._catch_key:
            self._catch_key = key
            self._catch_map = renju.catch_points(grid, WHITE)
        return self._catch_map

    def catch_move(self, grid, prefer: Optional[tuple] = None) -> tuple:
        """取本局面推荐的白方抓禁杀点 ``(col, row, info)``；无则空元组。

        ``prefer`` 给出引擎建议点时，若该点本身可抓禁则优先（避免与引擎结论冲突）。
        """
        table = self.catch_points(grid)
        if not table:
            return ()
        if prefer:
            p = (int(prefer[0]), int(prefer[1]))
            if p in table:
                return p[0], p[1], table[p]
        key = min(table)
        return key[0], key[1], table[key]

    def set_catch_search(self, depth: Optional[int] = None,
                         nodes: Optional[int] = None,
                         max_ms: Optional[int] = None,
                         double_three: Optional[bool] = None,
                         vct: Optional[bool] = None,
                         vct_depth: Optional[int] = None,
                         vct_nodes: Optional[int] = None,
                         vct_ms: Optional[int] = None) -> None:
        """多步抓禁搜索参数（深度/节点上限/单帧时限/双活三/VCT），改后清缓存。"""
        if depth is not None:
            self.catch_depth = max(1, int(depth))
        if nodes is not None:
            self.catch_nodes = max(1, int(nodes))
        if max_ms is not None:
            self.catch_ms = int(max_ms)
        if double_three is not None:
            self.catch_double_three = bool(double_three)
        if vct is not None:
            self.catch_vct = bool(vct)
        if vct_depth is not None:
            self.vct_depth = max(0, int(vct_depth))
        if vct_nodes is not None:
            self.vct_nodes = max(1, int(vct_nodes))
        if vct_ms is not None:
            self.vct_ms = max(1, int(vct_ms))
        self._catch_seq_key = ()
        self._catch_seq_info = None

    def verify_hint(self, grid, color: int, info) -> dict:
        """引擎必胜自评的本地验证结论（按"盘面 + 落子方"缓存，不每帧重搜）。

        返回 ``verify.verify_win`` 结果 dict；引擎本次评估未构成必胜宣告时
        返回 ``absent`` 占位，不触发搜索。超时返回 ``unverified``、本地搜索否定
        返回 ``refuted``，二者都不允许显示成"已确认胜势"。
        """
        if grid is None or info is None or not verify.declares_win(info):
            return {"status": verify.STATUS_ABSENT, "label": "", "note": "",
                    "steps": 0, "elapsed_ms": 0.0}
        try:
            key = (grid.tobytes(), int(color))
        except Exception:
            key = (grid_key(grid), int(color))
        cache = getattr(self, "_verify_cache", None)
        if not isinstance(cache, dict):
            cache = self._verify_cache = {}
        hit = cache.get(key)
        if hit is None:
            ms = int(getattr(self, "verify_ms", 0) or 0) or max(int(renju.CATCH_MS), 120)
            hit = verify.verify_info(grid, int(color), info, max_ms=ms)
            hit = self._adjudicate_engine_candidate(grid, int(color), info, hit)
            if len(cache) > 32:
                cache.clear()
            cache[key] = hit
        return hit

    def _adjudicate_engine_candidate(self, grid, color: int, info, hit: dict) -> dict:
        """引擎候选首点的自研裁决（「引擎候选 + 自研裁决」双层求解）。

        判据与模块级 ``adjudicate_candidate`` 完全一致；这里只负责把控制器配置
        传进去，并把最近一次的整线 / VCT 诊断留在 ``last_candidate`` /
        ``last_vct`` 上供界面与自测查看。
        """
        out = adjudicate_candidate(
            grid, int(color), info, eng=getattr(self, "engine", None),
            renju_rules=bool(getattr(self, "renju", True)),
            verify_ms=int(getattr(self, "verify_ms", 0) or 0) or int(verify.VERIFY_MS),
            vct_ms=int(verify.ENGINE_VCT_MS),
            line_ply_ms=int(verify.ENGINE_LINE_PLY_MS),
            line_total_ms=int(verify.ENGINE_LINE_TOTAL_MS),
            last_point=getattr(self, "_prev_to_move", None),
            local_roots=int(getattr(self, "vct_local_roots", 0) or 0)
            or int(verify.VCT_LOCAL_ROOTS),
            dual_solve=bool(getattr(self, "dual_solve", True)),
            hit=hit)
        if not isinstance(out, dict):
            return hit
        if out.get("_cand") is not None:
            self.last_candidate = out.get("_cand")
        if out.get("_vct") is not None:
            self.last_vct = out.get("_vct")
        return {k: v for k, v in out.items() if not str(k).startswith("_")}


    def catch_sequence(self, grid, color: int = WHITE) -> Optional[dict]:
        """多步抓禁结论（按局面 key 缓存）；非禁手规则或非白方返回 None。

        结论含 ``move`` 第一步、``steps`` 步数、``methods`` 手法、``path`` 后续序列、
        ``elapsed_ms`` 耗时；``timeout`` 为 True 表示本帧搜索超时、结论不采纳。
        """
        if not self.renju or grid is None or int(color) != WHITE:
            return None
        key = grid_key(grid)
        # 该局面的确定结论（命中或确认无杀）已缓存 → 稳定复用，绝不逐帧重算，
        # 避免抓禁结论在帧间抖动导致 HUD 窗口反复缩放/移位。
        if key == self._catch_seq_key:
            return self._catch_seq_info
        info, _path = renju.catch_sequence(
            grid, WHITE, depth=self.catch_depth, nodes=self.catch_nodes,
            max_ms=self.catch_ms, double_three=self.catch_double_three,
            vct=self.catch_vct, vct_depth=self.vct_depth,
            vct_nodes=self.vct_nodes, vct_ms=self.vct_ms)
        self._catch_last = info
        if info and info.get("timeout"):
            # 超时=本帧未算完、结论不定：不写缓存、不冲掉旧局面已缓存的确定结论，
            # 留待下帧重试（原实现把 key 清空，会在命中后又被超时帧打回重算→抖动）。
            return info
        self._catch_seq_key = key
        self._catch_seq_info = info if info and info.get("move") else None
        return self._catch_seq_info

    def _grid_for_key(self, key):
        """取与该局面 key 对应的棋盘；局面已变化则返回 None。"""
        board = self.state.board
        if board is None or board.grid is None:
            return None
        if key and grid_key(board.grid) != tuple(key):
            return None
        return board.grid

    def _forbidden_reason(self, grid, move, color: Optional[int] = None) -> str:
        """落点若是黑方禁手点，返回禁手原因（非禁手 / 非黑方行棋返回空串）。"""
        if not self.renju or grid is None or not move:
            return ""
        color = self.self_color if color is None else int(color)
        if color != BLACK:
            return ""
        return self.forbidden_points(grid).get((int(move[0]), int(move[1])), "")

    def _handle_forbidden_suggestion(self, key, info,
                                     color: Optional[int] = None) -> bool:
        """处理"引擎建议点落在禁手点"：排除该点后重算，重算仍禁手则本地兜底。

        返回 True 表示该建议已被处理（不应当作有效建议展示）。
        """
        grid = self._grid_for_key(key)
        color = self.self_color if color is None else int(color)
        reason = self._forbidden_reason(grid, info.move, color)
        if not reason:
            return False
        # 引擎在连珠规则下本应自行避开禁手，命中说明原生避禁未生效：
        # 计一次违规并标注，交给本地兜底救场（不再作为常规换点手段使用）
        self._engine_foul_count = int(self._engine_foul_count) + 1
        self.state.engine_foul_count = self._engine_foul_count
        self._engine_rule_ok = False
        self.state.engine_rule_ok = False
        point = (int(info.move[0]), int(info.move[1]))
        k = tuple(key) if key else ()
        banned = self._banned.setdefault(k, set())
        banned.add(point)
        # 引擎可能反复返回同一禁手点，用独立的尝试计数控制重算次数，避免死循环
        retry = int(self._forbidden_retry.get(k, 0)) + 1
        self._forbidden_retry[k] = retry
        self.state.suggestion = None
        self.state.forbidden_hit = ("引擎未按连珠规则避禁：建议点 %s 为禁手（%s），已排除"
                                    % (coord_text(point, self.cfg), reason))
        self.log(self.state.forbidden_hit + "，重新计算")
        # 引擎一次会给出多个候选（PV），不能只校验首个点就把整手判死：
        # 先从其余候选里取第一个合法点作为建议，其次才走重算/本地兜底
        alt = None
        for cand in (getattr(info, "pv", ()) or ()):
            cp = _pv_point(cand)
            if cp is None or cp == point or cp in banned:
                continue
            try:
                if int(grid[cp[1], cp[0]]) != EMPTY:
                    continue
            except (IndexError, TypeError):
                continue
            if self._forbidden_reason(grid, cp, color):
                continue
            alt = cp
            break
        if alt is not None:
            info2 = SearchInfo(move=alt, messages=["引擎候选中取首个合法点"])
            self.state.suggestion = Suggestion(move=alt, info=info2, grid_key=key,
                                               stamp=time.time(), elapsed_ms=0,
                                               color=color)
            self.state.status = STATUS_READY
            self.state.detail = ("%s；已改取引擎候选里的合法点 %s"
                                 % (self.state.forbidden_hit,
                                    coord_text(alt, self.cfg)))
            self.log(self.state.detail)
            return True
        if retry <= MAX_FORBIDDEN_RETRY and self._last_submit_board is not None:
            self._pending_key = k
            # 同一时限下引擎很可能再次给出同一禁手点：重算这一步用更长时限，
            # 让它真正算到禁手约束后再给点（只延长一步，不长期拖慢节奏）
            self._boost_once = True
            self._submit_solve(self._last_submit_board, key, color)
            self.state.status = STATUS_THINK
            self.state.detail = self.state.forbidden_hit + "，正在重算"
            return True
        fallback = renju.legal_move(grid, color, banned)
        if fallback is None:
            self.state.status = STATUS_IDLE
            self.state.detail = (self.state.forbidden_hit
                                 + "，且盘面无可用合法点（仅剩禁手点），本手请自行避开")
            self.log(self.state.detail)
            return True
        info2 = SearchInfo(move=tuple(fallback),
                           messages=["本地兜底选点（引擎建议点为禁手）"])
        self.state.suggestion = Suggestion(move=tuple(fallback), info=info2,
                                           grid_key=key, stamp=time.time(), elapsed_ms=0,
                                           color=color)
        self.state.status = STATUS_READY
        self.state.detail = ("%s；引擎重算仍为禁手，已本地选择合法点 %s"
                             % (self.state.forbidden_hit, coord_text(fallback, self.cfg)))
        self.log(self.state.detail)
        return True

    def _thinking_snapshot(self) -> tuple:
        """当前是否在思考，以及本阶段已用时间（ms）。

        阶段一（引擎求解）优先于阶段二（后台深算）：两者都忙时先显示最影响
        当前着法的那一段。结果回调在后台线程，故只读取 worker 的原子快照。
        """
        for phase, worker in ((THINK_PHASE_ENGINE, self.worker),
                              (THINK_PHASE_VERIFY, self.progress)):
            if worker is None:
                continue
            try:
                busy, ms = worker.busy_snapshot()
            except Exception:  # pragma: no cover - 老桩线程无快照接口
                continue
            if busy:
                return phase, ms
        return 0, 0.0

    def tick(self) -> UiState:
        """由界面定时器驱动，返回最新状态快照。"""
        st = UiState(self_color=self.self_color)
        st.thinking, st.think_ms = self._thinking_snapshot()
        st.frozen = self.frozen_frame is not None
        # 禁手提示随状态快照一起下发，覆盖未求解/未标定等早退分支
        st.forbidden_hit = self.state.forbidden_hit
        # 黑方禁手落子判定结果同样随快照下发，覆盖未求解/早退分支
        st.foul_move = self.state.foul_move
        st.foul_note = self.state.foul_note

        if self.frozen_frame is not None:
            frame = self.frozen_frame
        elif self.source is None:
            st.status = STATUS_IDLE
            st.detail = "未选择采集源"
            st.suggestion = self.state.suggestion
            return st
        else:
            frame = self.source.grab()

        st.frame = frame
        # 我方执子颜色自动识别：每帧采样图标矩形（不依赖棋盘标定，未标定时也生效）
        # 开启自动定位时无需手工采样框，故只要求 auto 或已有采样框其一
        if self.color_probe and (self.color_probe_rect or self.color_probe_auto):
            self.probe_self_color(frame)
        self._apply_probe_state(st)
        if frame is None:
            st.status = STATUS_IDLE
            st.detail = "等待画面"
            st.suggestion = self.state.suggestion
            return st

        if not self.cfg.ready():
            # 开局自动标定：每帧尝试检测棋盘，直到检出「完整」网格——无需手动定格/点角，
            # 用户点「开始」后程序自行反复检测，非完整棋盘则下一帧继续（#6）。
            # 只接受近完整（每轴至少 13/15 条命中线）且置信度≥0.70 的拟合：detect_board
            # 对缺线网格会按等距外推补齐，低质量拟合一旦写入就会把四角定歪且不再复检
            # （cfg.ready() 此后恒真），正是「定位有问题」的根源。宁可继续等待完整棋盘，
            # 也不要把歪网格锁死；手动标定（btn_cal）仍可兜底。
            det = detect_board(frame)
            complete = (det is not None and det.ok
                        and min(det.h_lines, det.v_lines) >= 13
                        and det.confidence >= 0.70)
            if complete and apply_detection(self.cfg, det):
                self.log("自动标定完成：%s" % (getattr(det, "note", "") or "网格拟合成功"))
                # 标定成功，落下去继续识别本帧
            else:
                st.status = STATUS_IDLE
                st.detail = "自动检测棋盘中…（请确保完整棋盘在画面内）"
                st.view = frame
                return st

        # 鼠标光标抑制：光标悬停在交点上的白色指针/高亮常被误判成白子，
        # 先按系统光标反算，在识别层清掉周边交点的白子判定。
        suppress = self.cursor_suppress_cells(frame)
        board = self.recognizer.recognize(frame, suppress_cells=suppress)
        if not board.ok:
            # 连续识别不到棋盘（结算界面/切走画面）→ 判定可能对局结束
            self._miss_frames += 1
            if self._miss_since is None:
                self._miss_since = time.monotonic()
            if self._miss_elapsed() >= self.board_lost_sec:
                if self.terminal is None:
                    self._enter_terminal(OUTCOME_LOST, (), note=board.note or "")
                term = self.terminal or {"kind": OUTCOME_LOST, "cells": (), "key": ()}
                self._apply_terminal_state(st, term)
                st.detail = "棋盘未检出，可能对局结束"
                if self._round_cleared:
                    st.detail += " · 已清除本局残留，等待下一局（点『开始』重新标定）"
                return st
            st.status = STATUS_ERROR
            st.detail = board.note or "识别不可用"
            st.suggestion = self.state.suggestion
            return st
        # 识别恢复：重置"棋盘消失"计数；若此前因消失判定终局，则视为新局恢复求解
        self._miss_since = None
        self._miss_frames = 0
        if self.terminal is not None and not self.terminal.get("key"):
            self.reset_session(reason="棋盘重新检出，恢复求解")
            st.session_reset = True
        # 棋子持久化（仅实时采集）：真实对局棋子只增不减、且永不改色。最后一手的
        # 发光光晕会短暂"照洗"邻近棋子（漏判 1~2 子）或把黑子照成白子（改色），
        # 使识别局面来回跳→grid_key 振荡→建议反复作废重算（用户报「指引一下又消失
        # 跳到其他位置」）。此处沿用上一帧「已稳定」的棋子补回小幅漏子与改色；大幅
        # 回落（新局/清空）不补，仍走新对局检测。桩源/定格无帧计数，不受影响。
        # 关键：_persist_grid 只在画面稳定后更新（见 _board_settled 之后），避免把
        # 过渡帧的误识别锁进持久网格。
        fc = getattr(self.source, "frame_count", None)
        if self.frozen_frame is None and fc is not None:
            pg = getattr(self, "_persist_grid", None)
            if pg is not None and pg.shape == board.grid.shape:
                lost = (pg != 0) & (board.grid == 0)
                n_lost = int(np.count_nonzero(lost))
                pc = int(np.count_nonzero(pg))
                nc = int(np.count_nonzero(board.grid))
                if 0 < n_lost <= 2 and nc >= 1 and nc >= pc - 2:
                    # 奇偶联动：补回白子不得造成 白>黑（非法局面）——启动期
                    # 假白子若已混入持久网格，瞄准器移开后假白"消失"会被当
                    # 成漏子补回而永久锁死（用户实测黑1白3反复出现），故白
                    # 子补回前先做奇偶校验；黑子不受限（黑漏检使白>黑，补
                    # 黑正是恢复合法）。
                    _b_now = int(np.count_nonzero(board.grid == BLACK))
                    _w_now = int(np.count_nonzero(board.grid == WHITE))
                    _lost_black = lost & (pg == BLACK)
                    _lost_white = lost & (pg == WHITE)
                    _nb = int(np.count_nonzero(_lost_black))
                    _nw = int(np.count_nonzero(_lost_white))
                    if _w_now + _nw <= _b_now + _nb:
                        board.grid[lost] = pg[lost]
                    elif _nb > 0:
                        board.grid[_lost_black] = pg[_lost_black]
                # 改色补回：真子永不改色，孤立(≤2)且总数不减的改色判为光晕误识别。
                flip = (pg != 0) & (board.grid != 0) & (pg != board.grid)
                n_flip = int(np.count_nonzero(flip))
                nc2 = int(np.count_nonzero(board.grid))
                if 0 < n_flip <= 2 and nc2 >= pc:
                    board.grid[flip] = pg[flip]
        # 【已回退】奇偶守卫（白>黑自动改判最暗白子为黑）：识别抖动时黑子被
        # 光标/落子动画短暂遮挡漏检一帧，画面瞬间"白=黑+1"，守卫会把真白子
        # 改判成黑子，且改判结果被上面的"改色补回"持久化钉死——用户实测
        # 检测大面积出错（2026-11-30 反馈），整体回退，恢复原版识别行为。
        # ---- UI 遮挡保持：弹窗覆盖棋盘的判定与稳定局面沿用 ----
        # 燕云十六声的换边/确认弹窗是深色面板，压在棋盘下沿会被识别成多颗
        # "黑子"（实拍：弹窗出现瞬间 (6,10)/(11,10)/(12,10) 同时冒出 3 颗
        # 幻影黑），倒计时文字还让局面以 1Hz 持续抖动。触发信号：
        # ①单帧突变：≥3 个空点同帧变棋子（纯新增——弹窗只加幻影子；新局重排
        #   是"消失+出现"混合变化，不判），或 ≥3 颗子同帧消失且盘面仍有子
        #   （整盘清空是新局特征，放行新局检测）——真实对局一手只加 1 子、
        #   三手换边只翻色，都构不成这种突变；
        # ②高频抖动兜底（3 秒 ≥4 次变化，覆盖渐现式弹窗）；
        # ③遮挡期间任何局面变化（含倒计时 1Hz 抖动）都顺延保持窗口——弹窗
        #   整个存活期沿用最近稳定局面，关闭且画面稳定后自动解除。
        now_m = time.monotonic()
        tick_key = grid_key(board.grid)
        if tick_key != self._prev_tick_key:
            self._key_changes.append(now_m)
            while self._key_changes and now_m - self._key_changes[0] > 3.0:
                self._key_changes.pop(0)
            burst = False
            if (self._prev_raw_grid is not None
                    and self._prev_raw_grid.shape == board.grid.shape):
                was_empty = self._prev_raw_grid == 0
                was_stone = self._prev_raw_grid != 0
                now_stone = board.grid != 0
                n_appear = int(np.count_nonzero(was_empty & now_stone))
                n_vanish = int(np.count_nonzero(was_stone & ~now_stone))
                # 出现突变须"纯新增"：弹窗出现只加幻影子；新局重排是
                # "旧子消失+新子出现"的混合变化，不能判成弹窗。
                # 消失突变须盘面仍有子：整盘清空是新局特征，放行新局检测。
                burst = (n_appear >= 3 and n_vanish == 0) or (
                    n_vanish >= 3 and n_appear == 0
                    and int(np.count_nonzero(board.grid)) >= 1)
            flicker = len(self._key_changes) >= 4
            if burst or flicker or now_m < self._occluded_until:
                if not self._occlude_logged:
                    self.log("检测到弹窗/界面覆盖棋盘（局面突变或高频抖动），"
                             "暂时沿用最近稳定局面，弹窗关闭后自动恢复")
                    self._occlude_logged = True
                self._occluded_until = now_m + 3.0
            if burst or flicker:
                self._key_changes = []
            # 换边弹窗往往在"第3子刚落定"的同一瞬间弹出——第3子与弹窗幻影
            # 同帧出现（用户实测：黑3 落子瞬间游戏立即弹换边弹窗）。若整批
            # 新增都当幻影挡掉，第3子从未进入稳定局面，stones 恒为 2，换边
            # 评估根本不启动，等弹窗关闭才看到 3 子才思考。
            # 修复（前3手 5×5 白名单，用户提议）：burst 时稳定局面 = 上一帧
            # 干净局面 + 新增子中位于「中心 5×5」或「预期黑3 对称点」者——
            # 开局棋都落在天元附近，弹窗幻影几乎都在棋盘外围。≥4 子阶段
            # （第 4 手起）维持旧语义整批吸收。消失突变（弹窗关闭/抖动回落）
            # 不升级稳定局面——此刻 prev 是被幻影污染的原始识别，锁进去会把
            # 幻影钉死（实测 stones=6 回归）。
            prev = self._prev_raw_grid
            if burst and prev is not None and prev.shape == board.grid.shape:
                n_prev = int(np.count_nonzero(prev))
                n_stable = (int(np.count_nonzero(self._stable_grid))
                            if self._stable_grid is not None
                            and self._stable_grid.shape == prev.shape else -1)
                # n_prev>0 必须成立：空盘（识别抖动/新局）不能作为遮挡期稳定
                # 局面，否则会用空网格顶替当前有子盘面（实测识色用例回归）。
                # 纯新增突变才升级：上一帧 prev 未被弹窗污染，可在其上吸收。
                pure_appear = (n_appear >= 3 and n_vanish == 0)
                if n_prev > 0 and pure_appear:
                    merged = prev.copy()
                    appear = (prev == 0) & (board.grid != 0)
                    if n_prev <= 3:
                        keep = np.zeros(board.grid.shape, dtype=bool)
                        rows_, cols_ = board.grid.shape
                        keep[max(0, rows_ // 2 - 2):rows_ // 2 + 3,
                             max(0, cols_ // 2 - 2):cols_ // 2 + 3] = True
                        if n_prev == 2:
                            mv = self.pick_black3_move(prev, BLACK)
                            if mv is not None:
                                mc, mr = int(mv[0]), int(mv[1])
                                if 0 <= mr < rows_ and 0 <= mc < cols_:
                                    keep[mr, mc] = True
                        absorb = appear & keep
                    else:
                        absorb = appear
                    merged[absorb] = board.grid[absorb]
                    n_merged = int(np.count_nonzero(merged))
                    if n_merged > n_stable:
                        self._stable_grid = merged
                        self.log("弹窗遮挡：沿用落子后 %d 子局面"
                                 "（前3手仅吸收中心5×5/预期黑3，保留换边窗口）"
                                 % n_merged)
        else:
            self._key_changes.clear()
        occluded = now_m < self._occluded_until
        if not occluded and self._occlude_logged:
            self._occlude_logged = False
        # 空稳定网格（未初筛出任何稳定局面）不可用于遮挡期顶替——测试桩/刚启动
        # 场景 _stable_grid 可能全 0，若顶替有子盘面会误判成新局、清空建议。
        if (occluded and self._stable_grid is not None
                and self._stable_grid.shape == board.grid.shape
                and int(np.count_nonzero(self._stable_grid)) > 0):
            board.grid = self._stable_grid.copy()
        # 白>黑 奇偶守卫：黑先白后，任何真实局面都满足 白≤黑（轮黑时白=黑，
        # 轮白时白=黑-1；五子棋无提子）。识别出 白>黑 必含幻影白子或黑子漏检
        # ——游戏瞄准器圆环/装饰在光标抑制半径外仍可能被读成假白子（用户实测
        # 黑1白3"比例异常"）。放在遮挡顶替之后：≥3 颗弹窗幻影会先触发 burst/
        # 抖动遮挡（守卫若抢跑会把幻影清掉、遮挡失去触发信号——实测回归）；
        # 瞄准器假白子通常只有 1~2 颗构不成突变，才落到本守卫兜底。
        # 从相对最近参照局面的「新增白子」中剔除超额部分：幻影白是本帧凭空
        # 冒出的，真白子已在参照局面里；若因黑子漏检导致超额而误剔真白，该
        # 子画面仍在，下一帧会重新识别进入，且持久化补回机制会兜底，不会永
        # 久丢子。无参照局面（刚启动）时跳过，交给预览 HUD 比例异常警告提示。
        _b = int(np.count_nonzero(board.grid == BLACK))
        _w = int(np.count_nonzero(board.grid == WHITE))
        if _w > _b:
            _k = _w - _b
            _ref = None
            _pg = getattr(self, "_persist_grid", None)
            if _pg is not None and _pg.shape == board.grid.shape:
                _ref = _pg
            elif (self._prev_raw_grid is not None
                  and self._prev_raw_grid.shape == board.grid.shape):
                _ref = self._prev_raw_grid
            if _ref is not None:
                # 新增白子优先：幻影白是本帧凭空冒出的，真白子已在参照局面里
                _cand = [(int(c), int(r)) for r, c in
                         zip(*np.nonzero((_ref == 0) & (board.grid == WHITE)))]
                if len(_cand) > _k:
                    # 候选多于超额时剔除离参照棋子最远者（幻影通常离真实棋子更远）
                    _stones = [(int(c), int(r)) for r, c in
                               zip(*np.nonzero(_ref != 0))]
                    if _stones:
                        _cand.sort(key=lambda cr: -min(
                            (cr[0] - sc) ** 2 + (cr[1] - sr) ** 2
                            for sc, sr in _stones))
                    _cand = _cand[:_k]
            else:
                # 启动首帧无参照：假白/真白无法按"新增"区分，只靠光标就近兜底
                _cand = []
            if len(_cand) < _k:
                # 候选不足（超额白子已在参照局面里——启动期假白混入，或黑子
                # 漏检）：瞄准器假白紧贴光标，用光标最近交点就近剔除剩余
                # 超额；距光标超过 2.5 格距的白子绝不剔（避免误删真实白子）。
                _hint = getattr(self, "_cursor_hint", None)
                if _hint is not None:
                    _hx, _hy = _hint
                    _near = [(int(c), int(r)) for r, c in
                             zip(*np.nonzero(board.grid == WHITE))
                             if ((int(c), int(r)) not in _cand
                                 and (int(c) - _hx) ** 2
                                 + (int(r) - _hy) ** 2 <= 6.25)]
                    _near.sort(key=lambda cr: (cr[0] - _hx) ** 2
                               + (cr[1] - _hy) ** 2)
                    _cand = _cand + _near[:_k - len(_cand)]
            if _cand:
                for c, r in _cand:
                    board.grid[r, c] = 0
                self.log("白>黑 奇偶守卫：剔除 %d 颗疑似幻影白子 %s"
                         % (len(_cand), _cand))
        # _prev_tick_key / _prev_raw_grid 记录"本帧最终生效"的局面（遮挡顶替
        # 之后）：否则弹窗存活期的幻影会进参照，下一帧"幻影消失"构成消失
        # 突变把污染局面锁进稳定局面（实测 stones=6 回归）。
        self._prev_tick_key = tick_key
        self._prev_raw_grid = board.grid.copy()
        raw_key = grid_key(board.grid)
        # 手动校对只对"校对时那一帧识别到的局面"有效；识别局面一变即真正清空
        if self.manual_grid is not None and self._manual_base_key != raw_key:
            self.log("识别局面已变化，作废手动校对")
            self.manual_grid = None
            self._manual_base_key = ()
        if self.manual_grid is not None and self.manual_grid.shape == board.grid.shape:
            board.grid = self.manual_grid.copy()
            board.ok = True
            st.manual = True
        self._raw_key = raw_key
        st.board = board
        st.stones = board.stone_count
        st.view = self.recognizer.debug_view(frame, board)
        # 供 apply_manual_cell / force_solve 取当前局面（此前从未赋值，导致二者静默失效）
        self.state.board = board

        # 我方执子颜色判定（颜色是否"已知"决定要不要给指引）：
        #  1) 图标识色已识别 → 直接用（稳定，不随回合翻转，换边后自动跟随）；
        #  2) 手动指定执黑/执白 → 用手动色；
        #  3) 自动模式 + 识色开启但尚未识别出颜色 → 颜色未知。绝不把"当前落子方"
        #     当作我方：旧逻辑此处回退盘面推断（后落方=当前落子方），使 self_color
        #     恒等于 to_move，"非我方回合"过滤永远不触发，于是对手回合也被当成我方
        #     而出指引——正是"轮到对方下却自动替对方指定落子"的根因。改为未知时
        #     暂不出指引，提示等待识色或手动指定颜色。
        #  4) 自动模式 + 识色关闭（旧版/自测桩源）→ 沿用盘面推断，保持原行为。
        # 优先级（2026-11-30 修正倒挂）：手动指定 > 落子确认锁 > 图标识色。
        # 原实现把识色读数放在手动之前，导致换边识别失败时用户按"换色"热键
        # 手动修正会被识色旧读数当帧覆盖回去——兜底手段完全失效。
        if self.self_color_mode in (COLOR_BLACK, COLOR_WHITE):
            self.self_color = (BLACK if self.self_color_mode == COLOR_BLACK else WHITE)
            color_known = True
        elif self._color_lock in (BLACK, WHITE):
            self.self_color = self._color_lock
            color_known = True
        elif self.color_probe and self._auto_color in (BLACK, WHITE):
            self.self_color = self._auto_color
            color_known = True
        elif self.color_probe:
            color_known = False
        else:
            self.self_color = self._resolve_color(board)
            color_known = True
        st.self_color = self.self_color
        # 我方执白时禁手点属于对手（黑方），标记只作提示，不阻断白方推荐
        st.forbidden_opponent = (self.self_color == WHITE)
        self._apply_probe_state(st)

        blacks = int(np.count_nonzero(board.grid == BLACK))
        whites = int(np.count_nonzero(board.grid == WHITE))
        to_move = BLACK if blacks == whites else (WHITE if blacks == whites + 1 else BLACK)
        st.to_move = to_move
        # 赛场流程：开局区域按盘面已落子数判断是否仍处前三手（以盘面实际为准）
        stones_now = blacks + whites
        self._opening_rect_now = self.opening_rect(board.grid)
        opening_active = self.opening_limit_active(stones_now)
        st.opening_area = int(self.opening_area or 0)
        st.opening_active = bool(opening_active)
        st.opening_rect = self._opening_rect_now if opening_active else ()
        st.advise_color = (to_move if self.follow_turn else self.self_color)
        # 开局身份自证：自动识色开启、身份既未手动指定也无落子确认锁、仍在前三手、
        # 且当前轮转方与"信念中的我方"不一致（或信念尚未就绪）。此时按轮转奇偶给
        # 当前行棋方出指引——用户照建议落子即被 _detect_advice_follow 锁定真实
        # 我方颜色。否则信念判反时（识色把对手图标当成我方）用户整个开局都会被
        # "非我方"挡住、一枚建议都拿不到（用户实测：换边前前三步全程无指引）。
        color_pinned = (self.self_color_mode in (COLOR_BLACK, COLOR_WHITE)
                        or self._color_lock in (BLACK, WHITE))
        opening_bootstrap = (self.color_probe and not color_pinned
                             and bool(opening_active) and to_move in (BLACK, WHITE)
                             and (not color_known or to_move != self.self_color))

        # 时域防抖：实时采集下，对手落子动画/预览的过渡帧会让识别局面短暂跳变，
        # 导致"对手没下完就给出指引"。新识别局面需连续两帧一致才采纳；未稳定前
        # 只刷新预览与状态，不提交求解、不给落点指引（定格/静态/桩源不受影响）。
        if not self._board_settled(grid_key(board.grid)):
            st.status = STATUS_WAIT
            st.detail = "对手落子中，等待画面稳定…"
            st.suggestion = None
            return st

        # 画面已稳定：把本帧（已补回漏子/改色）的网格记为持久网格，供后续帧补回。
        # 只在稳定后更新，过渡帧的误识别不会污染持久网格。
        if (self.frozen_frame is None
                and getattr(self.source, "frame_count", None) is not None):
            # 白>黑 非法局面不入持久/稳定网格：启动首两帧假白子若在场
            # （守卫尚无参照），不校验就会随稳定确认被钉死，之后瞄准器
            # 移开还会被补回机制反复救活。合法局面（白≤黑）才更新。
            _b2 = int(np.count_nonzero(board.grid == BLACK))
            _w2 = int(np.count_nonzero(board.grid == WHITE))
            if _w2 <= _b2:
                self._persist_grid = board.grid.copy()
                # 同步记为"最近稳定局面"：UI 遮挡（弹窗倒计时）期间沿用本网格求解
                self._stable_grid = board.grid.copy()

        # 落子一致性校验（我方落子颜色是否与识别出的我方颜色一致）
        self._check_stone_consistency(board.grid, to_move)
        # 落子确认：新增子==建议点 → 执行建议的是用户本人，锁定我方颜色
        self._detect_advice_follow(board.grid, to_move)

        if blacks == 0 and whites == 0:
            # 空盘视为新局：清掉上一局遗留的建议、手动校对与求解记录。
            # 但识别抖动（对手落子动画把石子读丢一帧）会瞬间"变空盘"，立即重置
            # 会反复清掉建议与会话状态（用户报「指引乱跳」）；连续 2 帧空盘才确认。
            key = grid_key(board.grid)
            self._empty_streak += 1
            need_reset = (self._last_stone_count > 0 or self.manual_grid is not None
                          or self.state.suggestion is not None or self._pending_key
                          or self._last_solve_stamp)
            if need_reset and self._empty_streak >= 2:
                self.reset_session(reason="棋盘为空，视为新对局")
                st.session_reset = True
            self._last_key = key
            self._last_stone_count = 0
            self.state.board = board
            st.status = STATUS_IDLE
            st.detail = "棋盘为空，等待开局"
            if st.opening_active:
                st.detail = ("棋盘为空，等待开局 · "
                             + self._opening_hint(stones_now, st.opening_rect))
            st.suggestion = None
            # 开局第 1 手（空盘）必轮黑方：连珠规则黑第一手必须下最中间（天元），
            # 这是强制点，与颜色识别无关。只要不是跟随落子方、且「我方执黑」或
            # 「自动识色尚未就绪」，都给出天元首手——否则空盘执黑（或识色慢半拍）
            # 时完全没有指引（用户报「初始棋盘不会指引下哪里」）。识色就绪为白时
            # 不在此列（to_move==BLACK!=self_color，下方按非我方回合处理）。
            if (not self.follow_turn and to_move == BLACK
                    and (self.self_color == BLACK or not color_known)):
                rows, cols = board.grid.shape
                center = (cols // 2, rows // 2)
                picked = self.pick_opening_move(board.grid, BLACK,
                                                st.opening_rect) or center
                info2 = SearchInfo(move=tuple(picked), messages=["开局首手"])
                sug = Suggestion(move=tuple(picked), info=info2, grid_key=key,
                                 stamp=time.time(), elapsed_ms=0,
                                 color=BLACK)
                st.suggestion = sug
                st.status = STATUS_READY
                who = "" if color_known else "（黑方）"
                st.detail = ("开局首手%s %s" % (who, coord_text(picked, self.cfg))
                             + (" · " + self._opening_hint(stones_now, st.opening_rect)
                                if st.opening_rect else " · 黑第一手须下天元"))
            return st

        key = grid_key(board.grid)
        self._empty_streak = 0
        stones_now = blacks + whites
        dropped = self._last_stone_count - stones_now
        # 新对局检测：落子数明显回落（减少量不少于 2 且达到上局的半数，含"有子变空"）
        if (self._last_stone_count >= 2 and dropped >= 2
                and dropped * 2 >= self._last_stone_count):
            self.reset_session(
                reason=f"检测到新对局（落子 {self._last_stone_count} → {stones_now}）"
            )
            st.session_reset = True
        self._last_stone_count = stones_now

        # 终局锁定：同一局面已判定终局时不再求解；局面变了才当作新局解开
        if self.terminal is not None:
            if self.terminal.get("key") == key:
                self._apply_terminal_state(st, self.terminal)
                return st
            self.reset_session(reason="检测到新局，终局状态解除")
            st.session_reset = True

        # 五连 / 和局判定（五连需连续多帧一致才确认，防单帧误判）
        outcome, win_cells, term_note = self._judge_terminal(board.grid)
        if outcome:
            if self._confirm_terminal(outcome, win_cells):
                term = self._enter_terminal(outcome, win_cells, key=key,
                                            note=term_note)
                self._apply_terminal_state(st, term)
                return st
        else:
            self._win_candidate = ()
            self._win_streak = 0

        # 黑方禁手落子判负（三三/四四；长连已由上一步终局判定覆盖）。
        # 落子后该点已非空、analyze_move 无法再判定，故用"上一帧盘面 + 本帧新增黑子点"
        # 复算；命中即判白胜、标记该点并立刻停止求解（_enter_terminal 已清待求解局面）。
        prev_board = self._prev_board_grid
        self._prev_board_grid = board.grid.copy()
        if self.renju:
            foul = renju.foul_last_move(prev_board, board.grid, BLACK)
            if foul is not None:
                fpt, freason = foul
                foul_point = (int(fpt[0]), int(fpt[1]))
                foul_note = str(freason)
                term = self._enter_terminal(
                    OUTCOME_WHITE, (foul_point,), key=key,
                    note=f"黑方禁手落子（{foul_note}）判负")
                # _enter_terminal 内部会清理本局残留（含 foul_move/foul_note），
                # 故判定结果必须在终局登记之后写回，否则标记与原因会被一起抹掉
                self.state.foul_move = foul_point
                self.state.foul_note = foul_note
                self._apply_terminal_state(st, term)
                st.foul_move = foul_point
                st.foul_note = foul_note
                st.detail = (f"{st.detail} · 黑方在 "
                             f"{coord_text(foul_point, self.cfg)} "
                             f"落子构成{foul_note}禁手")
                return st
        elif self.state.foul_move:
            # 无禁手规则：清掉旧的禁手落子结论，避免规则切换后残留
            self.state.foul_move = ()
            self.state.foul_note = ""
            st.foul_move = ()
            st.foul_note = ""

        # 禁手点快照：仅禁手规则且轮到黑方时计算（按局面 key 缓存，不必每帧重算）
        # 我方执白时黑方是"对手"，其禁手点属于战术信息，白方自己的回合也要标出来
        if self.renju and (to_move == BLACK or self.self_color == WHITE):
            fouls = self.forbidden_points(board.grid)
            st.forbidden = tuple(sorted(fouls.keys(), key=lambda p: (p[1], p[0])))
            st.forbidden_key = key
        else:
            st.forbidden = ()
            st.forbidden_key = ()
        st.forbidden_hint = ""
        if st.forbidden:
            st.forbidden_hint = (
                "黑方禁手点（对手落此处即判禁手，可用于逼迫；不阻断我方推荐）"
                if st.forbidden_opponent else "禁手点（我方执黑时不可落子，已排除）")

        if key != self._last_key:
            # 局面 key 变化：刷新基准；识别局面（raw_key）变化时真正清空手动校对
            # （原为 ``self.manual_grid = self.manual_grid`` 自赋值空操作，导致旧局面被反复套用）
            self._last_key = key
            # 局面已变化：阶段二在途/排队的后台任务作废，结果不再回填
            if self.progress is not None:
                self.progress.cancel()
            # 局面已变化：上一局的禁手提示不再适用
            st.forbidden_hit = ""
            self.state.forbidden_hit = ""
            if key == raw_key:
                self.manual_grid = None
                self._manual_base_key = ()

        # 三手交换换边建议：前三手完成且轮到白方时给出结论，第 4 手落定后消失
        self._update_swap(st, board, key, stones_now, to_move)

        # 本帧沿用"建议点被禁手排除"的提示，直到局面变化
        st.forbidden_hit = self.state.forbidden_hit
        suggestion = self.state.suggestion
        # 跟随落子方：开启后按盘面实际落子方给建议；关闭时保持按我方颜色过滤
        # 换边落子确认期：颜色信念与实际落子方冲突时也按实际落子方给建议——
        # 信念错（用户已换边）时用户照建议落子即被 _detect_advice_follow 纠正；
        # 信念对（对手回合）时对手不会照 HUD 落子，确认期步数耗尽即恢复。
        # 换边窗口期（三手交换：黑1白2黑3 落定、轮白方走第4手）：必须同步计算
        # 第4手落点。否则"非我方"早退让整个换边倒计时里 swap 评估在跑、却一步
        # 建议都不给，用户只能"换完边切色后又等一轮才算下一步"（2026-12-03 实测）。
        # 无论换不换边，白方第4手都要落子：换边后我执白即按此建议走；不换边则
        # 提前看到对手着点。按实际落子方(to_move)给建议，与 swap 评估并行。
        swap_window = bool(st.swap_active and color_known
                           and int(to_move or 0) != int(self.self_color))
        confirm_mode = (not self.follow_turn and color_known
                        and (self._swap_confirm_moves > 0 or swap_window)
                        and int(to_move or 0) != int(self.self_color))
        advise_color = to_move if (self.follow_turn or confirm_mode
                                   or opening_bootstrap) else self.self_color
        st.advise_color = advise_color
        if (not self.follow_turn and not opening_bootstrap and not color_known):
            # 自动识色尚未识别出我方颜色：不猜测、不把当前落子方当我方，暂不出指引
            # （开局自证模式除外：轮转奇偶是铁律，按行棋方给指引让用户自证身份）
            st.status = STATUS_WAIT
            st.detail = ("自动识色未就绪：等待识别我方棋子图标，"
                         "或按换色键/在面板手动指定我方执黑或执白")
            st.suggestion = None
            return st
        if (not self.follow_turn and not confirm_mode and not opening_bootstrap
                and to_move != self.self_color):
            st.status = STATUS_WAIT
            st.detail = f"轮到{'黑' if to_move == BLACK else '白'}方，非我方"
            if opening_active:
                st.detail = (st.detail + " · "
                             + self._opening_hint(stones_now, st.opening_rect))
            st.suggestion = None
            return st

        # 黑1强制天元（开局策略硬规则）：开局阶段盘上没有任何黑子，即为黑1
        # ——必须直接指天元，不走"贴近已有棋子"的候选排序。否则游戏自带的
        # 开局提示标记（绿框/绿点/准星光标）被误读成"白子"时，黑1 指引会被
        # 拉到天元邻点（用户实测首手指引 H7 而非天元 H8）。黑1 前盘上不可能
        # 有任何白子（白2 在黑1 之后），白子读数全部按标记/误识别处理，
        # 容忍至 2 颗（绿点+光标同时误读的极端情况）。
        if (st.opening_active and to_move == BLACK and blacks == 0 and whites <= 2
                and advise_color == BLACK and not self.follow_turn):
            rows_g, cols_g = board.grid.shape
            picked = (cols_g // 2, rows_g // 2)
            info2 = SearchInfo(move=picked, messages=["开局首手·天元"])
            sug = Suggestion(move=picked, info=info2, grid_key=key,
                             stamp=time.time(), elapsed_ms=0, color=BLACK)
            self.state.suggestion = sug
            st.suggestion = sug
            st.status = STATUS_READY
            st.detail = ("开局首手（黑1）天元 " + coord_text(picked, self.cfg)
                         + (" · " + self._opening_hint(stones_now, st.opening_rect)
                            if st.opening_rect else " · 黑第一手须下天元"))
            return st

        # 建议是给另一种落子方算出来的（换边 / 切换跟随开关），不能当作本手建议
        if (suggestion is not None and int(getattr(suggestion, "color", 0) or 0)
                and int(suggestion.color) != int(advise_color)):
            suggestion = None
            self.state.suggestion = None

        # 白方抓禁杀：禁手规则 + 我方执白时，先按"多步抓禁"（VCF 连续冲四逼迫 /
        # 双活三逼禁）搜索，再退回一步抓禁评估。优先级高于引擎普通建议（引擎自身
        # 不会主动算禁手逼迫，实测在经典抓禁局面里返回的都不是抓禁点），命中后
        # 直接覆盖本帧建议；首步之外的黑方必应点记录在 catch_path 供界面查看。
        st.catch_key = ()
        st.catch_steps = 0
        st.catch_method = ""
        st.catch_path = ()
        st.catch_timeout = False
        timeout_note = ""
        if self.renju and advise_color == WHITE:
            # 引擎已给出必胜（+Mn / 已确认杀）时，优先用引擎的干净杀，不被本地抓禁
            # 覆盖——本地 VCF/VCT 是启发式有界搜索，可能给出更复杂甚至误报的"杀"，
            # 盖掉引擎的可靠胜着会让白棋反而走输。抓禁只补引擎算不到的禁手逼迫。
            engine_wins = bool(
                suggestion is not None and suggestion.grid_key == key
                and verify.declares_win(suggestion.info))
            seq = self.catch_sequence(board.grid, WHITE)
            hit = ()
            path = ()
            if seq and seq.get("move"):
                move = tuple(seq["move"])
                hit = (move[0], move[1], seq)
                path = tuple(seq.get("path") or ())
            elif seq and seq.get("timeout"):
                st.catch_timeout = True
                st.catch_elapsed_ms = float(seq.get("elapsed_ms") or 0.0)
                # 超时只跳过本帧结论，不阻塞采集与引擎建议，界面说明原因
                timeout_note = ("抓禁搜索超时 %.0fms，本帧跳过"
                                % st.catch_elapsed_ms)
            if not hit:
                raw = self.catch_move(
                    board.grid,
                    prefer=(suggestion.move if suggestion is not None else None))
                if raw:
                    hit = raw
                    path = ({"move": (raw[0], raw[1]),
                             "methods": ("direct",),
                             "note": str(raw[2].get("reason", ""))},)
            # 只用"可靠强制"的抓禁覆盖引擎：VCF 连续冲四 / 双活三逼禁 / 一步直接抓禁。
            # 启发式 VCT（混合威胁、有界 depth4）可能误报杀棋，盖掉引擎的强位置着会
            # 让白棋反而走输——VCT 只作补充提示，不覆盖引擎建议。
            hit_method = ""
            if hit:
                _m = tuple(hit[2].get("methods") or ("direct",))
                hit_method = _m[0] if _m else "direct"
            override_catch = bool(hit) and hit_method != "vct"
            if override_catch and not engine_wins:
                ccol, crow, cdata = hit
                steps = int(cdata.get("steps") or 0) or 1
                methods = tuple(cdata.get("methods") or ("direct",))
                method = methods[0] if methods else "direct"
                st.catch_point = (ccol, crow)
                st.catch_key = key
                st.catch_note = str(cdata.get("reason", ""))
                st.catch_steps = steps
                st.catch_method = method
                st.catch_path = path
                st.catch_elapsed_ms = float(cdata.get("elapsed_ms") or 0.0)
                self.state.catch_point = st.catch_point
                self.state.catch_key = key
                self.state.catch_note = st.catch_note
                self.state.catch_steps = steps
                self.state.catch_method = method
                self.state.catch_path = path
                info2 = SearchInfo(move=(ccol, crow), messages=["白方抓禁杀"])
                sug = Suggestion(move=(ccol, crow), info=info2, grid_key=key,
                                 stamp=time.time(), elapsed_ms=0, color=WHITE)
                # 抓禁结论本身即本地链路的验证结果 → 直接归入"已确认胜势"档
                kind_text = {"double_three": "双活三逼禁",
                             "vct": "多步 VCT"}.get(method, "连续冲四")
                sug.verify = {"status": verify.STATUS_CONFIRMED,
                              "label": verify.LABEL_CONFIRMED,
                              "note": f"{steps} 步·{kind_text}，黑方挡点无合法应手",
                              "steps": int(steps or 0),
                              "elapsed_ms": float(st.catch_elapsed_ms or 0.0)}
                self.state.suggestion = sug
                st.suggestion = sug
                st.status = STATUS_READY
                method_text = "双活三逼禁" if method == "double_three" else "连续冲四"
                head = (f"可抓禁杀 {coord_text((ccol, crow), self.cfg)}"
                        f"（{steps} 步·{method_text}）")
                detail = f"{head}：{st.catch_note}"
                if len(path) > 1:
                    tail = " → ".join(
                        coord_text(tuple(step.get("move") or ()), self.cfg)
                        if step.get("move") else "黑挡"
                        for step in path[1:6])
                    detail = f"{detail}；后续 {tail}"
                st.detail = detail
                if st.forbidden_hit:
                    st.detail = f"{st.detail} · {st.forbidden_hit}"
                self.log(detail)
                return st

        if suggestion is not None and suggestion.grid_key == key:
            move = suggestion.move
            opening_hit = ""
            if opening_active and not self.in_opening_area(move, st.opening_rect):
                picked = self.pick_opening_move(board.grid, advise_color, st.opening_rect)
                hint = self._opening_hint(stones_now, st.opening_rect)
                if move:
                    hint += f"，引擎建议 {coord_text(move, self.cfg)} 在区域外"
                if picked is None:
                    hint += "，区域内已无空点，按原建议落子"
                else:
                    hint += f"，已改为区域内合法点 {coord_text(picked, self.cfg)}"
                    info2 = SearchInfo(move=tuple(picked),
                                       messages=["开局区域限制"])
                    st.suggestion = Suggestion(move=tuple(picked), info=info2,
                                               grid_key=key, stamp=time.time(),
                                               elapsed_ms=0, color=advise_color)
                    st.opening_hit = hint
                    st.status = STATUS_READY
                    st.detail = hint
                    if st.forbidden_hit:
                        st.detail = f"{st.detail} · {st.forbidden_hit}"
                    self.log(hint)
                    return st
                opening_hit = hint
                st.opening_hit = hint
            st.status = STATUS_READY
            prog = self._progressive_active()
            if not prog:
                # 兼容路径（自测桩 / 未启引擎）：引擎自评必胜 → 本地验证链
                suggestion.verify = self.verify_hint(board.grid, advise_color,
                                                     suggestion.info)
            v = suggestion.verify or {}
            upgraded = (prog and int(getattr(suggestion, "phase", 1) or 1) >= 2
                        and str(v.get("status") or "") == verify.STATUS_CONFIRMED)
            if upgraded:
                # 阶段二已回填：不再复述引擎"未验证"自评，直接给确认结论
                st.detail = (f"已确认杀 {coord_text(suggestion.move, self.cfg)}"
                             f"（后台校验 {suggestion.phase2_ms / 1000.0:.1f}s）")
                extra = []
                if int(v.get("steps") or 0):
                    extra.append(f"{int(v['steps'])} 步")
                prev_move = getattr(suggestion, "prev_move", ()) or ()
                if prev_move:
                    extra.append("原即时点 " + coord_text(tuple(prev_move), self.cfg))
                if extra:
                    st.detail = f"{st.detail} · " + " · ".join(extra)
                vgrade = ""
            else:
                st.detail = (f"建议 {coord_text(suggestion.move, self.cfg)} "
                             f"{suggestion.info.summary()}")
                # 两阶段模式：阶段一给"即时建议"，阶段二收敛后升级为"已确认杀"
                vgrade = (self._phase_label(suggestion) if prog
                          else verify.grade_label(suggestion.info, suggestion.verify))
            if vgrade:
                st.detail = f"{st.detail} · {vgrade}"
            vstatus = str(v.get("status") or "")
            if vstatus == verify.STATUS_REFUTED:
                st.detail = f"{st.detail}（不作为胜势依据）"
            if timeout_note:
                st.detail = f"{st.detail} · {timeout_note}"
            if st.forbidden_hit:
                st.detail = f"{st.detail} · {st.forbidden_hit}"
            if opening_hit:
                st.detail = f"{st.detail} · {opening_hit}"
            st.suggestion = suggestion
            return st

        # 换边评估（kind=swap）与本手建议是两条独立请求，互不作废：
        # 换边评估在途时仍要正常提交本手求解，否则第 4 手落在换边窗口内会一直
        # 拿不到落点建议（换边结论只在 swap 窗口内做补充提示）。
        # 三手交换平衡开局：执黑第 3 手（黑天元+白2手）改选黑优最小的点，
        # 而非引擎最强点（最强点会开出黑大优，对手随即换边拿走黑棋）。
        # 黑3 开局策略（三手交换前）：black3_wait = 执黑第 3 手且开局区域生效。
        # strong（默认）：黑3 走确定性固定应对（白2 关于天元的中心对称点），
        #   不再提交引擎求解——短时限下引擎在多个等价点间抖动导致"第3步指引
        #   乱跳"（2026-12-02 用户反馈），固定开局彻底消除抖动；折中下法也
        #   不会开大优被对手换边。
        # balanced：旧的平衡评估（|eval| 最小，两阶段，保留作可选对照）。
        black3_wait = (self.renju and stones_now == 2 and to_move == BLACK
                       and advise_color == BLACK and st.opening_active
                       and not self.follow_turn)
        balance_mode = bool(black3_wait
                            and str(getattr(self, "black3_strategy", "strong")
                                    or "strong") == "balanced")
        strong_black3 = bool(black3_wait and not balance_mode)
        cached_balance = (getattr(self, "_balance_cache", {}) or {}).get(key) \
            if balance_mode else None
        # 同一局面已提交过求解但归属色与本帧 advise_color 不符 → 颜色在途变了
        # （用户按换色键 / 识色读数翻转 / 确认期进出）：作废重算。否则旧结果
        # 回来被"建议归属色过滤"清掉后 _pending_key 仍占位，该局面永远没有指引
        # （用户实测：换边后切色，第一子几乎没指引）。
        if (self._pending_key == key and self._pending_color is not None
                and int(self._pending_color) != int(advise_color)):
            self._pending_key = ()
            self.state.suggestion = None
            self.log("我方颜色已变化（%s→%s），本局面按新颜色重算"
                     % (self._color_name(self._pending_color),
                        self._color_name(advise_color)))
        if (self.auto_solve and self.worker is not None
                and self._pending_key != key and cached_balance is None):
            # 前三手固定指引（开局区域启用、非跟随）：不提交任何引擎求解，指引由
            # 下方"开局即时提示"固定给出——避免"临时点→引擎结果"反复换点（用户报
            # 「前三手指引老是乱跳」）。黑 3 平衡评估除外；自证模式同属固定指引。
            opening_fixed = (st.opening_active and stones_now < 3
                             and not self.follow_turn)
            if balance_mode and self._submit_balance(board, key):
                self._pending_key = key
            elif strong_black3:
                # 黑3 strong：固定开局应对，提交求解通路已关闭（见下方开局
                # 即时提示分支给固定点）。不占 _pending_key、不出临时点，指引
                # 由盘面对称性唯一决定，永不抖动。
                pass
            elif not opening_fixed:
                self._pending_key = key
                self._submit_solve(board, key, advise_color)

        # 过期建议清理：局面已变化时旧建议必须从 state 里清掉，否则下方开局
        # 即时提示分支（要求 self.state.suggestion 为空）被永久阻塞——前三手
        # 不提交引擎求解、没有新结果回填，旧建议会一直滞留（用户实测：前三步
        # 第二、三手完全不出指引，状态停在"局面已变化，重新计算"）。
        if suggestion is not None and suggestion.grid_key != key:
            self.state.suggestion = None
            suggestion = None

        # 开局前 3 手即时提示：按开局区域规则给一个固定合法点。前三手不做引擎
        # 求解（见上），提示点在整手期间保持不变；平衡开局（黑 3）等待评估结果，
        # 评估在途不出临时点，避免临时点→平衡点来回跳。
        if (st.opening_active and self.state.suggestion is None
                and not self.follow_turn
                and (advise_color == self.self_color or opening_bootstrap)):
            # strong 黑3 不再有在途求解，直接给固定应对点；balanced 评估在途
            # 才等待（避免临时点→平衡点来回跳）。
            black3_pending = bool(balance_mode and black3_wait
                                  and self._pending_key == key
                                  and cached_balance is None)
            if not black3_pending:
                if strong_black3:
                    picked = self.pick_black3_move(board.grid, advise_color,
                                                   st.opening_rect)
                    tag = "黑3固定应对"
                else:
                    picked = cached_balance or self.pick_opening_move(
                        board.grid, advise_color, st.opening_rect)
                    tag = "平衡开局" if cached_balance else "开局即时提示"
                if picked is not None:
                    info_h = SearchInfo(move=tuple(picked), messages=[tag])
                    hs = Suggestion(move=tuple(picked), info=info_h, grid_key=key,
                                    stamp=time.time(), elapsed_ms=0, color=advise_color)
                    self.state.suggestion = hs
                    st.suggestion = hs
                    st.status = STATUS_READY
                    hint = self._opening_hint(stones_now, st.opening_rect)
                    st.detail = ("%s %s" % (tag, coord_text(picked, self.cfg))
                                 + (" · " + hint if hint else ""))
                    if opening_bootstrap:
                        st.detail += (" · 身份自证：按当前行棋方（执"
                                      + ("黑" if advise_color == BLACK else "白")
                                      + "）给指引，照走即锁定我方颜色")
                    return st

        st.status = STATUS_THINK if self._pending_key == key else STATUS_IDLE
        if self._pending_key == key:
            st.detail = ("平衡开局评估中…" if balance_mode else "求解中")
        else:
            st.detail = ""
        # 前三手内无论是否已出建议，状态区都带上区域要求
        if st.opening_active:
            hint = self._opening_hint(stones_now, st.opening_rect)
            if hint:
                st.detail = (st.detail + " · " + hint) if st.detail else hint
                st.opening_hit = st.opening_hit or hint
        return st

    # -------------------------------------------------------------- 终局判定
    def _miss_elapsed(self) -> float:
        if self._miss_since is None:
            return 0.0
        return time.monotonic() - self._miss_since

    def _board_settled(self, key: tuple) -> bool:
        """时域防抖：实时采集下，新识别局面需连续 BOARD_STABLE_FRAMES 帧一致才采纳。

        对手落子动画 / 落子预览会产生过渡帧，让识别局面短暂跳变；若立即据此求解
        就会"对手没下完就给出指引"。这里要求新画面稳定若干帧再采纳。仅对会推进
        帧计数的实时源（WGC/DXGI）生效；定格帧、静态截图、无帧计数的桩源一律
        立即采纳（画面本就是同一张，不存在过渡帧）。
        """
        fc = getattr(self.source, "frame_count", None)
        live = (self.frozen_frame is None and fc is not None)
        if not live:
            self._stable_key = key
            self._cand_key = ()
            self._cand_frames = 0
            self._last_frame_count = fc
            return True
        fresh = (fc != self._last_frame_count)
        self._last_frame_count = fc
        if key == self._stable_key:
            self._cand_key = ()
            self._cand_frames = 0
            return True
        if fresh:
            if key == self._cand_key:
                self._cand_frames += 1
            else:
                self._cand_key = key
                self._cand_frames = 1
        if self._cand_frames >= max(1, int(BOARD_STABLE_FRAMES)):
            self._stable_key = key
            self._cand_key = ()
            self._cand_frames = 0
            return True
        return False

    def _judge_terminal(self, grid: np.ndarray) -> tuple:
        """按当前规则判定终局：返回 (outcome, cells, note)；无终局返回 (NONE, (), "")。"""
        winner, cells, note = judge_result(grid, self.rule)
        if winner == BLACK:
            return (OUTCOME_BLACK, cells, note)
        if winner == WHITE:
            return (OUTCOME_WHITE, cells, note)
        if is_full(grid):
            return (OUTCOME_DRAW, (), "")
        return (OUTCOME_NONE, (), "")

    def _confirm_terminal(self, outcome: int, cells: tuple) -> bool:
        """五连/和局需连续 WIN_CONFIRM_FRAMES 帧结论一致才确认。"""
        sig = (int(outcome), tuple(sorted(cells)) if cells else ())
        if sig == self._win_candidate:
            self._win_streak += 1
        else:
            self._win_candidate = sig
            self._win_streak = 1
        return self._win_streak >= WIN_CONFIRM_FRAMES

    def _enter_terminal(self, outcome: int, cells: tuple, key: tuple = (),
                        note: str = "") -> dict:
        """记录终局并立即停止求解：清空建议与待求解局面，并清除本局残留。"""
        term = {"kind": int(outcome), "cells": tuple(cells), "key": key,
                "stamp": time.time(), "note": note}
        self.terminal = term
        self._pending_key = ()
        self.state.suggestion = None
        # 终局即作废阶段二后台任务，结果不再回填（结算画面不弹落点）
        if self.progress is not None:
            self.progress.cancel()
        self._win_candidate = ()
        self._win_streak = 0
        self.log(f"对局结束判定：{outcome_text(outcome)}"
                 + (f"（连线 {len(cells)} 子）" if cells else ""))
        # 终局即自动清除本局会话残留（保留终局结论与获胜连线，棋盘标定不动）
        self.clear_round_residue()
        return term

    def clear_round_residue(self) -> None:
        """对局结束后自动清除本局残留：建议落点/待求解局面/识别计数/手动校对。

        与 reset_session() 的区别：不动 ``self.terminal``，因此终局结论、获胜连线
        与"停止求解"状态都保留；也不动 ``self.cfg``，棋盘标定保留，下一局重新
        点『开始』时会重新定格标定覆盖。
        """
        self.manual_grid = None
        self._manual_base_key = ()
        self._raw_key = ()
        self._pending_key = ()
        self._last_stone_count = 0
        self._persist_grid = None
        self._balance_cache = {}
        self.black3_strategy = "strong"   # 黑3 开局策略：strong=最强手 / balanced=平衡均势
        self._last_solve_stamp = 0.0
        self._win_candidate = ()
        self._win_streak = 0
        self.state.suggestion = None
        self.state.manual = False
        self._round_cleared = True
        self._banned = {}
        self._forbidden_retry = {}
        self._boost_once = False
        self._prev_board_grid = None
        self.state.forbidden_hit = ""
        self.state.foul_move = ()
        self.state.foul_note = ""
        self.log("已清除本局残留（建议落点/待求解/识别计数），等待下一局")

    def _apply_terminal_state(self, st: "UiState", term: dict) -> None:
        kind = int(term.get("kind", OUTCOME_NONE))
        note = str(term.get("note") or "")
        st.rule = self.rule
        cells = tuple(term.get("cells") or ())
        st.outcome = kind
        st.win_cells = cells
        st.terminal = True
        st.suggestion = None
        st.cleared = bool(self._round_cleared)
        if kind == OUTCOME_LOST:
            st.status = STATUS_LOST
            st.detail = "棋盘未检出，可能对局结束"
        else:
            st.status = STATUS_OVER
            if kind == OUTCOME_DRAW:
                st.detail = "和局 · 棋盘已满仍无五连"
            else:
                tail = ""
                if cells:
                    a, b = cells[0], cells[-1]
                    tail = f" · 连线 {coord_text(a, self.cfg)}→{coord_text(b, self.cfg)}"
                head = f"{outcome_text(kind)}（{note}）" if note else outcome_text(kind)
                st.detail = f"{head}{tail} · 已停止求解"
        if st.cleared:
            st.detail = f"{st.detail} · 已清除本局残留，等待下一局（点『开始』重新标定）"
        self.state.status = st.status
        self.state.detail = st.detail
        self.state.suggestion = None

    def _submit_balance(self, board: BoardState, key: tuple) -> bool:
        """提交平衡开局评估：黑3候选落点逐个让引擎评分，选黑优最小者（三手交换）。"""
        if self.worker is None:
            return False
        rect = self.opening_rect(board.grid)
        cands = self.opening_candidates(board.grid, BLACK, rect)[:12]
        if not cands:
            return False
        positions, moves = [], []
        for cv in cands:
            g2 = np.array(board.grid, copy=True)
            g2[int(cv[1]), int(cv[0])] = BLACK
            seq = alternate_sequence(g2)
            # 评估"黑3落定后轮白"的局面：我方取白→side1，与引擎评分视角一致
            stones = [(c, r, 1 if col == WHITE else 2) for (c, r, col) in seq]
            positions.append(stones)
            moves.append(tuple(cv))
        eval_ms = 350
        deep_eval_ms = 2200
        deep_top = 4
        self._submit_grid = np.array(board.grid, copy=True)
        self._submit_color = BLACK
        self.worker.submit({
            "kind": "balance", "key": key, "positions": positions, "moves": moves,
            "eval_ms": eval_ms, "deep_eval_ms": deep_eval_ms, "deep_top": deep_top,
            "rule": int(self.rule),
            "timeout": max(15.0, eval_ms / 1000.0 * len(moves)
                           + deep_eval_ms / 1000.0 * min(deep_top, len(moves)) + 8.0),
        })
        self._pending_color = None   # 平衡评估不是 move 求解，不参与颜色比对
        self.log(f"提交平衡开局评估：{len(moves)} 个黑3候选"
                 f"（粗评 {eval_ms}ms → 复评前 {deep_top} 名各 {deep_eval_ms}ms）")
        return True

    def _submit_solve(self, board: BoardState, key: tuple,
                      advise_color: Optional[int] = None) -> None:
        """提交引擎求解；advise_color 为本手要建议的落子方（默认我方颜色）。"""
        color = self.self_color if advise_color is None else int(advise_color)
        seq = alternate_sequence(board.grid)
        stones = []
        for (c, r, stone_color) in seq:
            side = 1 if stone_color == color else 2
            stones.append((c, r, side))
        think_ms = self.solve_think_ms()
        if self._progressive_active():
            # 阶段一只取引擎强点当即时建议，时限压在 PHASE1_MS_CAP 以内；
            # 深算（整线 / 有界 VCT）全部下放到阶段二后台线程。
            think_ms = max(200, min(int(think_ms), int(PHASE1_MS_CAP)))
        payload = {
            "stones": stones,
            "my_color": 1 if color == BLACK else 2,
            "key": key,
            # 兜底等待要覆盖"引擎时限 + 通信开销"，否则长时限下会被误判求解超时
            "timeout": max(15.0, think_ms / 1000.0 + 8.0),
            # 本步要下发的引擎时限（worker 串行执行，负责真正发 INFO timeout_turn）
            "think_ms": think_ms,
            # 本步规则：worker 求解前核对引擎规则，漂移则重发 INFO rule，
            # 杜绝"界面标准禁手、引擎却按无禁手算"导致白棋开局即必输。
            "rule": int(self.rule),
        }
        self._last_submit_board = board
        self._submit_grid = np.array(board.grid, copy=True)
        self._submit_color = color
        self._pending_color = color
        self.worker.submit(payload)
        self.log(f"提交求解：{len(stones)} 子")
        self.state.status = STATUS_THINK

    def _on_search_done(self, result: dict) -> None:
        # 换边评估走独立分支：结论只写换边缓存，不覆盖本手建议
        if str(result.get("kind") or "move") == "swap":
            self._on_swap_done(result)
            return
        # 平衡开局：选定的黑3写入缓存并作为本手建议（三手交换避免黑大优）
        if str(result.get("kind") or "") == "balance":
            mv = result.get("move")
            if result.get("cancelled"):
                # 平衡评估被更新的任务（swap/本手）打断提前让位：结论作废，
                # 且不得清 _pending_key——它可能已被后续本手求解占用
                return
            if (not result.get("ok") or mv is None
                    or (self._pending_key and result.get("key") != self._pending_key)):
                self._pending_key = ()
                return
            mv = (int(mv[0]), int(mv[1]))
            if (self._submit_grid is not None
                    and 0 <= mv[1] < self._submit_grid.shape[0]
                    and 0 <= mv[0] < self._submit_grid.shape[1]
                    and self._submit_grid[mv[1], mv[0]] != 0):
                self._pending_key = ()
                return
            if not hasattr(self, "_balance_cache"):
                self._balance_cache = {}
            self._balance_cache[tuple(result.get("key") or ())] = mv
            info_b = SearchInfo(move=mv, messages=["平衡开局"])
            sug = Suggestion(move=mv, info=info_b, grid_key=result.get("key"),
                             stamp=time.time(), elapsed_ms=result.get("ms", 0),
                             color=BLACK)
            self.state.suggestion = sug
            self._pending_key = ()
            self.log("平衡开局 %s（黑优最小 eval=%s）"
                     % (coord_text(mv, self.cfg), result.get("eval")))
            return
        if not result.get("ok"):
            self.log(f"求解失败: {result.get('error')}")
            self._pending_key = ()
            return
        info = result["info"]
        # 终局后到达的求解结果一律丢弃，避免结算画面仍弹出落点
        if self.terminal is not None:
            self._pending_key = ()
            self.log("对局已结束，丢弃求解结果")
            return
        # 重置/换局后返回的旧局面结果直接丢弃，避免把上局建议塞回新局
        if self._pending_key and result.get("key") != self._pending_key:
            self.log("丢弃过期求解结果（局面已重置）")
            return
        # 抓禁杀优先：该局面已得出抓禁结论时，丢弃普通引擎建议。否则异步引擎结果
        # 会把抓禁落点冲掉，下一帧 tick 又算回抓禁，两者来回拉扯让 HUD 窗口反复跳。
        # 例外：引擎给出必胜（+Mn）时放行，让引擎的可靠胜着盖过本地启发式抓禁。
        rkey = tuple(result.get("key") or ())
        _cm = (self._catch_seq_info or {}).get("methods") or ("direct",)
        if (self.renju and self._catch_seq_info
                and self._catch_seq_info.get("move")
                and rkey == tuple(self._catch_seq_key or ())
                and (_cm[0] if _cm else "direct") != "vct"
                and not verify.mate_steps(info)):
            self._pending_key = ()
            return
        # 禁手规则下引擎建议点若为黑方禁手点，一律不展示，排除后重算
        if self._handle_forbidden_suggestion(result.get("key"), info,
                                             self._submit_color):
            return
        # 安全闸：建议点若在提交求解的盘面上已被占用，说明识别漏子或结果过期，
        # 绝不展示非法落点（曾把对方刚落的发光子漏识别，导致建议该已占用点）。
        mv = info.move
        if (mv is not None and self._submit_grid is not None
                and 0 <= int(mv[1]) < self._submit_grid.shape[0]
                and 0 <= int(mv[0]) < self._submit_grid.shape[1]
                and self._submit_grid[int(mv[1]), int(mv[0])] != 0):
            self._pending_key = ()
            self.log("建议点已被占用（识别可能漏子），丢弃本次结果，请校对盘面")
            return
        ms = float(result.get("ms", 0) or 0.0)
        sug = Suggestion(move=info.move, info=info, grid_key=result["key"],
                         stamp=time.time(), elapsed_ms=result.get("ms", 0),
                         color=self._submit_color)
        sug.first_ms = ms
        if self._progressive_active():
            # 阶段一：先把引擎强点当天花板，立刻给建议，不等深算结果
            sug.phase = 1
            sug.verify = self._phase1_verify(info)
        samples = self.phase_stats.setdefault("first_ms", [])
        samples.append(round(ms, 1))
        if len(samples) > 200:
            del samples[:-200]
        self.state.suggestion = sug
        self._submit_progress(sug)
        self.log(f"建议 {info.move} ({info.summary()}) · 首点耗时 {ms:.0f} ms")

    # ------------------------------------------------------------------ 校对
    def apply_manual_cell(self, col: int, row: int, value: int) -> None:
        base = self.state.board.grid if self.state.board is not None else None
        if base is None:
            return
        grid = self.manual_grid if self.manual_grid is not None else base.copy()
        grid[row, col] = value
        self.manual_grid = grid
        # 记录本次校对针对的识别局面，识别局面一变才作废，避免校对被自身改动冲掉
        self._manual_base_key = self._raw_key or grid_key(base)
        self._pending_key = ()
        self.state.suggestion = None
        self.log(f"手动校对 ({col},{row}) -> {value}")

    def clear_manual(self) -> None:
        self.manual_grid = None
        self._pending_key = ()
        self.state.suggestion = None

    def reset_session(self, reason: str = "") -> None:
        """清空上一局遗留的全部会话状态（新对局检测与手动重置共用同一套逻辑）。"""
        self.manual_grid = None
        self._manual_base_key = ()
        self._raw_key = ()
        self._last_key = ()
        self._pending_key = ()
        self._empty_streak = 0
        # 新局身份证据作废：落子确认锁与换边确认期只属于上一局
        self._color_lock = 0
        self._swap_confirm_moves = 0
        self._follow_prev_grid = None
        # 重置/换局：作废阶段二在途任务，旧局结果不得回填到新局
        if self.progress is not None:
            self.progress.cancel()
        self._last_stone_count = 0
        self._last_solve_stamp = 0.0
        # 终局状态一并解除：重置后重新开始判定与求解
        self.terminal = None
        self._miss_since = None
        self._miss_frames = 0
        self._stable_key = ()
        self._cand_key = ()
        self._cand_frames = 0
        self._last_frame_count = None
        self._win_candidate = ()
        self._win_streak = 0
        self._round_cleared = False
        self._banned = {}
        self._forbidden_retry = {}
        self._boost_once = False
        self._prev_board_grid = None
        self._persist_grid = None
        # UI 遮挡保持一并复位（新局/手动重置后按真实画面重新积累）
        self._prev_tick_key = ()
        self._prev_raw_grid = None
        self._key_changes = []
        self._occluded_until = 0.0
        self._occlude_logged = False
        self._stable_grid = None
        self._forbidden_key = ()
        self._forbidden_map = {}
        self.state.forbidden = ()
        self.state.forbidden_key = ()
        self.state.forbidden_hit = ""
        self.state.foul_move = ()
        self.state.foul_note = ""
        self.state.suggestion = None
        self.state.board = None
        self.state.stones = 0
        self.state.to_move = 0
        self.state.manual = False
        self.state.status = STATUS_IDLE
        self.state.detail = reason or ""
        if reason:
            self.log(f"重置局面：{reason}")

    def force_solve(self) -> None:
        board = self.state.board
        if board is None:
            return
        if self.terminal is not None:
            self.log("对局已结束，忽略手动求解请求（需先重置局面）")
            return
        self._pending_key = ()
        if self.worker is not None:
            self._submit_solve(board, grid_key(board.grid))

    def force_refresh(self) -> None:
        """一键刷新（刷新热键 F12）：作废全部识别证据 / 在途求解 / 缓存结论，
        从下一帧起重新检测局面、重新判定我方颜色、重新提交思考。

        覆盖三类"卡死 / 判错"场景（用户按一下即可自救，无需重启程序）：
        1. 识别证据被污染：持久网格把误识别钉死、识色防抖锁死旧读数、
           落子确认锁判反——全部清空，重新积累证据；
        2. 求解卡住：pending 占位（局面 key 相同不再重算）、阶段二在途
           旧任务——全部作废，下一帧 tick 必然重新提交；
        3. 缓存结论过期：禁手点 / 抓禁 / 平衡开局 / 换边评估缓存按局面
           key 一直持有——刷新时一并清除。
        保留棋盘标定（cfg / recognizer）与采集源，不中断实时识别。
        """
        self.reset_session(reason="")
        self._pending_color = None
        # UI 遮挡保持一并复位：刷新后立即按真实画面重新积累稳定局面
        self._prev_tick_key = ()
        self._prev_raw_grid = None
        self._key_changes = []
        self._occluded_until = 0.0
        self._occlude_logged = False
        self._stable_grid = None
        # 识色证据全部清空：防抖读数、自动定位缓存、冲突计数、回退标记
        self._color_debounce = selfcolor.ColorDebouncer(self.color_probe_need,
                                                       self.color_probe_min_conf)
        self.color_reading = None
        self._auto_color = 0
        self.color_probe_note = ""
        self.color_probe_fallback = False
        self.color_pair_note = ""
        self.color_probe_source = ""
        self._color_conflicts = 0
        self.color_validate_note = ""
        self._locate_stamp = 0.0
        try:
            with self._locate_lock:
                self._locate_cache = {}
        except Exception:
            self._locate_cache = {}
        # 落子一致性 / 落子确认的上一帧盘面证据一并作废
        self._prev_grid = None
        self._prev_to_move = 0
        # 缓存结论：换边评估 / 平衡开局 / 抓禁（含多步结论）
        self._reset_swap()
        self._swap_window_on = False
        self._balance_cache = {}
        self._catch_key = ()
        self._catch_map = {}
        self._catch_seq_key = ()
        self._catch_seq_info = None
        self._catch_last = None
        self.log("手动刷新：已作废全部识别证据与缓存，重新检测局面、"
                 "重新判定我方颜色并重新思考")

    def shutdown(self) -> None:
        self.stop_engine()
        if self.source is not None:
            try:
                self.source.stop()
            except Exception:
                pass
            self.source = None


def coord_text(move: Optional[tuple], cfg: BoardConfig) -> str:
    """把 0-based (col,row) 渲染成 A1..O15 形式。"""
    if not move:
        return "--"
    c, r = move
    if not (0 <= c < 26 and r >= 0):
        return f"{c},{r}"
    return f"{chr(ord('A') + c)}{r + 1}"
