"""自对弈测试工具：两个独立的 Rapfi 引擎进程在标准禁手规则下对下。

设计要点
--------
* 两个 ``pbrain-rapfi`` 进程各自独立 spawn、各自握手，互不共享进程与搜索状态；
  每局重新拉起进程，避免上局残留的置换表 / NNUE 权重影响下一局（两局交换先后手，
  黑白权重文件不同，必须换进程）。
* 规则固定为标准禁手：内部编号 ``RULE_STANDARD``，向引擎下发 Rapfi 的 ``INFO rule 2``
  （Rapfi 的 standard=1 并不禁三三/四四，只有 renju=2 才与禁手局一致）。
* 盘面沿用 ``gomoku_assist.board`` 的 15x15 ``BoardState.grid``；胜负与禁手一律由
  ``gomoku_assist.renju`` 判定：五连胜、长连（>=6）判黑负、三三/四四判黑负、满盘和局。
* 每步真实下发 ``INFO timeout_turn <ms>``，并记录墙钟耗时；墙钟超过时限的步会在报告中
  标出（用 ``!`` 记号）。
* 产物：每局一张终局棋盘 PNG（含坐标标签，中文用系统雅黑字体）+ 一份 Markdown 逐手
  记录；另有一份 ``summary.md`` 汇总。

用法
----
    python app/selfplay.py --ms 5000 --games 2 --out temp\\selfplay

退出码：0 正常完成，1 发生异常。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import numpy as np  # noqa: E402

from gomoku_assist import renju  # noqa: E402
from gomoku_assist.board import BLACK, EMPTY, WHITE, BoardState  # noqa: E402
from gomoku_assist.engine import (  # noqa: E402
    RULE_STANDARD,
    EngineError,
    RapfiEngine,
)

BOARD_SIZE = 15
ENGINE_PREFERENCE = (
    "pbrain-rapfi-windows-avx2.exe",
    "pbrain-rapfi-windows-avx512.exe",
    "pbrain-rapfi-windows-avxvnni.exe",
    "pbrain-rapfi-windows-avx512vnni.exe",
    "pbrain-rapfi-windows-sse.exe",
)
COL_LABELS = "ABCDEFGHIJKLMNO"
COLOR_TEXT = {BLACK: "黑", WHITE: "白"}


# ------------------------------------------------------------------ 进程清理
def list_stale_engines() -> List[str]:
    """列出残留的 rapfi 引擎进程（``pid|name``）。"""
    script = (
        "Get-Process -Name 'pbrain-rapfi*' -ErrorAction SilentlyContinue | "
        "ForEach-Object { \"$($_.Id)|$($_.ProcessName)\" }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=40,
        )
    except Exception as exc:  # pragma: no cover - 环境异常时仅提示
        print(f"[warn] 检查残留引擎进程失败：{exc}", flush=True)
        return []
    return [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]


def kill_stale_engines() -> List[str]:
    """清理残留引擎进程，返回被清理的 ``pid|name`` 列表。"""
    stale = list_stale_engines()
    killed: List[str] = []
    for item in stale:
        pid = item.split("|", 1)[0].strip()
        if not pid.isdigit():
            continue
        try:
            subprocess.run(
                ["taskkill", "/F", "/PID", pid],
                capture_output=True,
                text=True,
                timeout=30,
            )
            killed.append(item)
        except Exception as exc:  # pragma: no cover
            print(f"[warn] 结束进程 {item} 失败：{exc}", flush=True)
    return killed


# ------------------------------------------------------------------ 引擎封装
def pick_engine(engine_dir: str, override: str = "") -> str:
    if override:
        path = override if os.path.isabs(override) else os.path.join(ROOT_DIR, override)
        if not os.path.isfile(path):
            raise SystemExit(f"指定的引擎不存在：{path}")
        return path
    for name in ENGINE_PREFERENCE:
        path = os.path.join(engine_dir, name)
        if os.path.isfile(path):
            return path
    raise SystemExit(f"在 {engine_dir} 下找不到 pbrain-rapfi 引擎可执行文件")


class Player:
    """一个独立的引擎进程（含名字与进程生命周期）。"""

    def __init__(self, name: str, exe: str, workdir: str, threads: int) -> None:
        self.name = name
        self.exe = exe
        self.workdir = workdir
        self.threads = threads
        self.engine: Optional[RapfiEngine] = None

    def start(self, ms: int) -> None:
        engine = RapfiEngine(self.exe, workdir=self.workdir)
        engine.start(board_size=BOARD_SIZE, rule=RULE_STANDARD, timeout=90.0)
        # start() 内部会用默认线程数，这里覆盖成两进程各占一半 CPU 的配置
        engine.set_threads(self.threads)
        engine.set_memory(512)
        engine.set_time_limit(int(ms))
        self.engine = engine

    def stop(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = None

    def restart(self, ms: int) -> None:
        self.stop()
        time.sleep(0.4)
        self.start(ms)


# ------------------------------------------------------------------ 对局记录
@dataclass
class Step:
    no: int
    color: int
    x: int
    y: int
    wall_ms: int
    engine_ms: int
    depth: int
    score: str
    forbidden: bool = False
    foul_reason: str = ""
    replaced: bool = False
    original: str = ""
    note: str = ""

    @property
    def coord(self) -> str:
        return f"{COL_LABELS[self.x]}{BOARD_SIZE - self.y}"

    def to_dict(self) -> dict:
        return {
            "no": self.no,
            "color": COLOR_TEXT[self.color],
            "coord": self.coord,
            "xy0": [self.x, self.y],
            "wall_ms": self.wall_ms,
            "engine_ms": self.engine_ms,
            "depth": self.depth,
            "score": self.score,
            "forbidden": self.forbidden,
            "foul_reason": self.foul_reason,
            "replaced": self.replaced,
            "original": self.original,
            "note": self.note,
        }


@dataclass
class GameResult:
    index: int
    black_player: str
    white_player: str
    ms: int
    steps: List[Step] = field(default_factory=list)
    winner: str = "未完成"
    reason: str = ""
    total_moves: int = 0
    foul_count: int = 0
    timeout_steps: int = 0
    aborted: bool = False
    png_path: str = ""
    md_path: str = ""
    grid: Optional[np.ndarray] = None

    @property
    def avg_ms(self) -> float:
        return (sum(s.wall_ms for s in self.steps) / len(self.steps)) if self.steps else 0.0

    @property
    def longest(self) -> Step:
        return max(self.steps, key=lambda s: s.wall_ms) if self.steps else None

    def to_dict(self) -> dict:
        longest = self.longest
        return {
            "game": self.index,
            "black": self.black_player,
            "white": self.white_player,
            "time_limit_ms": self.ms,
            "winner": self.winner,
            "reason": self.reason,
            "total_moves": self.total_moves,
            "avg_move_ms": round(self.avg_ms, 1),
            "longest_move_ms": longest.wall_ms if longest else 0,
            "longest_move_no": longest.no if longest else 0,
            "black_forbidden_hits": self.foul_count,
            "timeout_steps": self.timeout_steps,
            "aborted": self.aborted,
            "png": self.png_path,
            "md": self.md_path,
            "steps": [s.to_dict() for s in self.steps],
        }


def judge(prev_grid: np.ndarray, x: int, y: int, color: int) -> Tuple[Optional[str], str]:
    """按禁手局规则判定刚落的一子的结果。返回 (winner, reason)。"""
    res = renju.analyze_move(prev_grid, x, y, color)
    if color == BLACK:
        if res["five"]:
            return "black", "黑方五连"
        if res["overline"]:
            return "white", "黑方长连（>=6）判负"
        if res["fouls"]:
            return "white", "黑方禁手：" + "、".join(str(f) for f in res["fouls"])
        return None, ""
    if res["five"]:
        return "white", "白方五连"
    if res["overline"]:
        return None, "白方长连不算胜，继续"
    return None, ""


def build_stones(grid: np.ndarray, my_color: int) -> List[Tuple[int, int, int]]:
    stones: List[Tuple[int, int, int]] = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            v = int(grid[r, c])
            if v:
                stones.append((c, r, 1 if v == my_color else 2))
    return stones


def ask_move(player: Player, grid: np.ndarray, color: int, ms: int) -> Tuple[int, int, int, int, str, int]:
    """让引擎在当前局面下走一手。

    返回 (x, y, wall_ms, engine_ms, score_text, depth)。
    """
    engine = player.engine
    if engine is None:
        raise EngineError("引擎未启动")
    engine.set_time_limit(int(ms))
    stones = build_stones(grid, color)
    timeout = max(30.0, ms / 1000.0 * 4 + 25)
    t0 = time.perf_counter()
    if stones:
        info = engine.set_position(stones, my_color=color, timeout=timeout)
    else:
        info = engine.begin(timeout=timeout)
    wall_ms = int(round((time.perf_counter() - t0) * 1000))
    move = info.move if info else None
    if not move:
        raise EngineError("引擎未返回着法")
    x, y = int(move[0]), int(move[1])
    score = (info.eval_text or "").strip()
    if not score and info.mate:
        score = f"mate {info.mate}"
    return x, y, wall_ms, int(info.elapsed_ms or 0), score, int(info.depth or 0)


# ------------------------------------------------------------------ 平衡开局
def balance_third_move(player: Player, grid: np.ndarray,
                       eval_ms: int = 300, deep_ms: int = 2200,
                       deep_top: int = 4) -> Tuple[int, int, Optional[float]]:
    """平衡黑3：两阶段评估天元 5×5 区域候选（轮白视角），选 |eval| 最小者。

    与主程序 controller._run_balance 同款逻辑（含两阶段——2026-12-01 自对弈
    实测单阶段 300ms 浅评估严重失准，选出的"均势"点深搜后全是白大优，
    12 局白 12:0）：①粗评全部候选排序；②复评 |eval| 最小的前 deep_top 名，
    以深算结论选点。深算被打断/失败则回退粗评最优。
    """
    engine = player.engine
    cx, cy = BOARD_SIZE // 2, BOARD_SIZE // 2
    candidates: List[Tuple[int, int]] = []
    for y in range(max(0, cy - 2), min(BOARD_SIZE, cy + 3)):
        for x in range(max(0, cx - 2), min(BOARD_SIZE, cx + 3)):
            if int(grid[y, x]) == EMPTY and not renju.is_forbidden(grid, x, y, BLACK):
                candidates.append((x, y))
    base = build_stones(grid, 2)          # my_color=2（白）：side1=白、side2=黑

    def _eval_one(x: int, y: int, ms: int) -> Optional[float]:
        stones = base + [(x, y, 2)]       # 黑3 候选：黑是白方的对手 → side 2
        try:
            engine.set_time_limit(int(ms))
            info = engine.set_position(stones, 2, timeout=ms / 1000.0 + 5.0)
        except Exception:
            return None
        ev = getattr(info, "numeric_eval", None)
        mate = getattr(info, "mate", None)
        if mate:
            ev = 30000.0 if int(mate) > 0 else -30000.0
        return None if ev is None else float(ev)

    # ---- 阶段①：粗评全部候选 ----
    ranked: List[Tuple[float, Tuple[int, int], float]] = []
    for (x, y) in candidates:
        ev = _eval_one(x, y, eval_ms)
        if ev is not None:
            ranked.append((abs(ev), (x, y), ev))
    if not ranked:
        if candidates:
            c = candidates[len(candidates) // 2]
            return c[0], c[1], None
        return candidates[0][0], candidates[0][1], None if candidates else None
    ranked.sort(key=lambda t: t[0])

    # ---- 阶段②：深算复评前 deep_top 名 ----
    deep_ranked: List[Tuple[float, Tuple[int, int], float]] = []
    for _, (x, y), _coarse in ranked[:max(0, deep_top)]:
        ev = _eval_one(x, y, deep_ms)
        if ev is not None:
            deep_ranked.append((abs(ev), (x, y), ev))
    pool = deep_ranked if deep_ranked else ranked
    pool.sort(key=lambda t: t[0])

    # ---- 阶段③：优势带选择（2026-12-01 大样本实测优化）----
    # 白视角 eval：负=黑优、正=白优。NNUE 对 3 子安静开局 |eval|≈0 区严重失准
    # （J6"均势"点实测白 28:0 全胜，评估却判黑略优），而对明显不平衡判得准
    # （花月 -519 与理论"黑必胜"一致）。故不选 |eval| 最小，改选"黑方有明确
    # 但适度优势"带内（[-800,-100]）最接近 -100 的点：对手不换边则黑握先手
    # 优势，对手换边也只是拿走适度优势（非必胜）；同时避开评估噪声区陷阱。
    band_pool = [t for t in pool if -800.0 <= t[2] <= -100.0]
    if band_pool:
        band_pool.sort(key=lambda t: -t[2])   # eval 最大（最接近 -100）优先
        _, best, best_eval = band_pool[0]
    else:
        _, best, best_eval = pool[0]
    return best[0], best[1], best_eval


def play_game(
    index: int,
    black: Player,
    white: Player,
    ms: int,
    out_dir: str,
    verbose: bool = True,
    balanced: bool = False,
) -> GameResult:
    result = GameResult(index=index, black_player=black.name, white_player=white.name, ms=ms)
    state = BoardState(grid=np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8))
    grid = state.grid

    for move_no in range(1, BOARD_SIZE * BOARD_SIZE + 1):
        color = BLACK if move_no % 2 == 1 else WHITE
        player = black if color == BLACK else white
        if balanced and move_no == 3:
            t0 = time.perf_counter()
            x, y, bal_eval = balance_third_move(player, grid)
            wall_ms = int(round((time.perf_counter() - t0) * 1000))
            score = f"平衡 {bal_eval:.0f}" if bal_eval is not None else "平衡(无评估)"
            print(f"[局{index}]   3 黑 平衡选点 {COL_LABELS[x]}{BOARD_SIZE - y}"
                  f"（评估 {score}，{len(grid[grid != 0]) + 1} 子）", flush=True)
            engine_ms, depth = wall_ms, 0
        else:
            try:
                x, y, wall_ms, engine_ms, score, depth = ask_move(player, grid, color, ms)
            except EngineError as exc:
                print(f"[局{index}] 第 {move_no} 手 {player.name} 搜索失败：{exc}，重启进程后重试", flush=True)
                try:
                    player.restart(ms)
                    x, y, wall_ms, engine_ms, score, depth = ask_move(player, grid, color, ms)
                except Exception as exc2:
                    result.aborted = True
                    result.reason = f"{player.name} 搜索失败：{exc2}"
                    print(f"[局{index}] 引擎异常，本局中止：{exc2}", flush=True)
                    break

        step = Step(
            no=move_no,
            color=color,
            x=x,
            y=y,
            wall_ms=wall_ms,
            engine_ms=engine_ms,
            depth=depth,
            score=score,
        )
        if wall_ms > ms:
            result.timeout_steps += 1

        # --- 合法性：越界 / 已有子 / 引擎给出 -1
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE) or int(grid[y, x]) != EMPTY:
            alt = renju.legal_move(grid, color)
            if alt is None:
                result.aborted = True
                result.reason = "盘面已无合法点却仍继续对局"
                break
            step.note = f"引擎着法 {x},{y} 非法，改用 renju 兜底 {alt[0]},{alt[1]}"
            step.original = f"({x},{y})"
            step.replaced = True
            x, y = alt
            step.x, step.y = x, y

        # --- 黑方禁手：先判定引擎这一手是否踩禁手，踩了才记一次并换点
        if color == BLACK:
            if renju.is_forbidden(grid, x, y, BLACK):
                detail = renju.analyze_move(grid, x, y, BLACK).get("fouls") or []
                step.forbidden = True
                step.foul_reason = "、".join(str(f) for f in detail) or "禁手"
                step.original = f"({x},{y})"
                result.foul_count += 1
                alt = renju.legal_move(grid, BLACK, banned={(x, y)})
                if alt is not None:
                    step.replaced = True
                    step.note = (step.note + "；" if step.note else "") + \
                        f"命中禁手 {step.original}，改用合法点 ({alt[0]},{alt[1]})"
                    x, y = alt
                    step.x, step.y = x, y

        prev = grid.copy()
        grid[y, x] = color
        result.steps.append(step)

        winner, reason = judge(prev, x, y, color)
        if verbose:
            flag = " [禁手]" if step.forbidden else ""
            flag += " [超时]" if wall_ms > ms else ""
            print(
                f"[局{index}] {move_no:3d} {COLOR_TEXT[color]} {step.coord:<4}"
                f" wall={wall_ms:5d}ms depth={depth:<2d} {score:<14}{flag}",
                flush=True,
            )
        if winner is not None:
            result.winner = black.name if winner == "black" else white.name
            result.winner += "（黑）" if winner == "black" else "（白）"
            result.reason = reason
            result.total_moves = move_no
            break
        if move_no == BOARD_SIZE * BOARD_SIZE:
            result.winner = "和局"
            result.reason = "满盘无五连"
            result.total_moves = move_no

    if result.aborted and result.total_moves == 0:
        result.total_moves = len(result.steps)
        result.winner = "未完成"
    result.grid = grid
    return result


# ------------------------------------------------------------------ 出图
def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    cands = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in cands:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_board_png(
    grid: np.ndarray,
    last: Optional[Tuple[int, int]],
    path: str,
    title: str,
    subtitle: str,
    footer: str,
) -> bool:
    """绘制终局棋盘 PNG。返回是否成功。"""
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:  # pragma: no cover
        print(f"[warn] Pillow 不可用，跳过棋盘图：{exc}", flush=True)
        return False

    cell = 46.0
    left = 104.0
    right = 52.0
    top = 150.0
    bottom = 120.0
    width = int(left + cell * (BOARD_SIZE - 1) + right)
    height = int(top + cell * (BOARD_SIZE - 1) + bottom)

    img = Image.new("RGB", (width, height), (250, 248, 243))
    draw = ImageDraw.Draw(img)

    bx0, by0 = left, top
    bx1, by1 = left + cell * (BOARD_SIZE - 1), top + cell * (BOARD_SIZE - 1)

    draw.rounded_rectangle(
        [bx0 - 34, by0 - 34, bx1 + 34, by1 + 34],
        radius=10,
        fill=(228, 193, 136),
        outline=(146, 106, 64),
        width=2,
    )

    for i in range(BOARD_SIZE):
        lw = 2 if i in (0, BOARD_SIZE - 1) else 1
        x = bx0 + i * cell
        y = by0 + i * cell
        draw.line([x, by0, x, by1], fill=(72, 54, 34), width=lw)
        draw.line([bx0, y, bx1, y], fill=(72, 54, 34), width=lw)

    for sc, sr in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
        cx, cy = bx0 + sc * cell, by0 + sr * cell
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(72, 54, 34))

    font_axis = _font(18)
    for i in range(BOARD_SIZE):
        cx = bx0 + i * cell
        draw.text((cx, by0 - 48), COL_LABELS[i], font=font_axis, fill=(70, 60, 48), anchor="mm")
        cy = by0 + i * cell
        draw.text((bx0 - 52, cy), str(BOARD_SIZE - i), font=font_axis, fill=(70, 60, 48), anchor="mm")

    radius = cell * 0.44
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            v = int(grid[r, c])
            if not v:
                continue
            cx, cy = bx0 + c * cell, by0 + r * cell
            box = [cx - radius, cy - radius, cx + radius, cy + radius]
            if v == BLACK:
                draw.ellipse(box, fill=(26, 26, 28), outline=(0, 0, 0), width=1)
                draw.ellipse(
                    [cx - radius * 0.42, cy - radius * 0.48,
                     cx - radius * 0.02, cy - radius * 0.08],
                    fill=(84, 84, 88),
                )
            else:
                draw.ellipse(box, fill=(252, 252, 250), outline=(92, 88, 82), width=2)
                draw.ellipse(
                    [cx - radius * 0.46, cy - radius * 0.5,
                     cx - radius * 0.04, cy - radius * 0.1],
                    fill=(255, 255, 255),
                )

    if last is not None:
        cx, cy = bx0 + last[0] * cell, by0 + last[1] * cell
        r2 = radius * 0.72
        draw.ellipse(
            [cx - r2, cy - r2, cx + r2, cy + r2],
            outline=(214, 44, 44),
            width=3,
        )

    draw.text((width / 2, 44), title, font=_font(27, bold=True), fill=(32, 30, 28), anchor="mm")
    draw.text((width / 2, 82), subtitle, font=_font(19), fill=(72, 66, 58), anchor="mm")
    draw.text((width / 2, by1 + 62), footer, font=_font(18), fill=(72, 66, 58), anchor="mm")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, format="PNG")
    return True


# ------------------------------------------------------------------ 报告
def write_markdown(res: GameResult, path: str, exe_name: str) -> None:
    lines: List[str] = []
    lines.append(f"# 自对弈第 {res.index} 局")
    lines.append("")
    lines.append("## 基本设定")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("| --- | --- |")
    lines.append(f"| 规则 | 标准禁手（内部 RULE_STANDARD，向引擎下发 INFO rule 2） |")
    lines.append(f"| 判定 | renju.py（五连/长连/四四/三三/满盘和局） |")
    lines.append(f"| 引擎 | {exe_name}（两个独立进程，各自握手） |")
    lines.append(f"| 黑方 | {res.black_player} |")
    lines.append(f"| 白方 | {res.white_player} |")
    lines.append(f"| 每步时限 | {res.ms} ms（逐手 INFO timeout_turn 下发） |")
    lines.append("")
    lines.append("## 对局结果")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("| --- | --- |")
    lines.append(f"| 胜方 | {res.winner} |")
    lines.append(f"| 结束原因 | {res.reason or '-'} |")
    lines.append(f"| 总手数 | {res.total_moves} |")
    longest = res.longest
    lines.append(f"| 平均单步耗时 | {res.avg_ms:.1f} ms |")
    if longest is not None:
        over = "（超出时限）" if longest.wall_ms > res.ms else ""
        lines.append(
            f"| 最长单步耗时 | {longest.wall_ms} ms，第 {longest.no} 手 "
            f"{COLOR_TEXT[longest.color]} {longest.coord}{over} |"
        )
    else:
        lines.append("| 最长单步耗时 | - |")
    lines.append(f"| 引擎踩禁手次数 | {res.foul_count} |")
    lines.append(f"| 实际耗时超时限的步数 | {res.timeout_steps} |")
    lines.append(f"| 终局棋盘图 | {os.path.basename(res.png_path) if res.png_path else '未生成'} |")
    lines.append("")
    lines.append(
        f"坐标说明：列 A-O 自左向右，行 1-15 自下而上；"
        f"耗时(ms) 为墙钟实测（含进程通信），引擎(ms) 为引擎自报的搜索耗时。"
        f"实际耗时 >{res.ms} ms 的步在表中以 “超时” 标出。"
    )
    lines.append("")
    lines.append("## 逐手记录")
    lines.append("")
    lines.append("| 手数 | 执子 | 坐标 | 耗时(ms) | 引擎(ms) | 深度 | 评分 | 禁手 | 备注 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in res.steps:
        flags: List[str] = []
        if s.forbidden:
            flags.append(f"是（{s.foul_reason}）")
        if s.wall_ms > res.ms:
            flags.append("超时")
        note = s.note or ""
        lines.append(
            f"| {s.no} | {COLOR_TEXT[s.color]} | {s.coord} | {s.wall_ms} | {s.engine_ms} | "
            f"{s.depth} | {s.score or '-'} | {' '.join(flags) or '否'} | {note or '-'} |"
        )
    lines.append("")
    if res.foul_count:
        lines.append(f"> 黑方引擎共踩禁手 {res.foul_count} 次，已按 renju.legal_move 换成合法点继续对局。")
        lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def write_summary(results: Sequence[GameResult], path: str, exe_name: str, ms: int) -> None:
    lines: List[str] = []
    lines.append("# 自对弈测试汇总")
    lines.append("")
    lines.append(f"- 引擎：{exe_name}（每局两个独立进程）")
    lines.append(f"- 规则：标准禁手，向引擎下发 INFO rule 2；胜负禁手由 renju.py 判定")
    lines.append(f"- 每步时限：{ms} ms")
    lines.append(f"- 对局数：{len(results)}（第 1 局引擎A执黑，第 2 局交换先后手）")
    lines.append("")
    lines.append("| 局次 | 黑方 | 白方 | 结果 | 结束原因 | 总手数 | 平均耗时(ms) | 最长耗时(ms) | 踩禁手 | 超时步 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        longest = r.longest
        lines.append(
            f"| {r.index} | {r.black_player} | {r.white_player} | {r.winner} | {r.reason or '-'} | "
            f"{r.total_moves} | {r.avg_ms:.1f} | {longest.wall_ms if longest else 0} | "
            f"{r.foul_count} | {r.timeout_steps} |"
        )
    lines.append("")
    total_foul = sum(r.foul_count for r in results)
    total_steps = sum(len(r.steps) for r in results)
    lines.append(f"- 合计手数：{total_steps} 手，黑方引擎踩禁手合计 {total_foul} 次")
    if results:
        worst = max(results, key=lambda r: (r.longest.wall_ms if r.longest else 0))
        if worst.longest:
            lines.append(
                f"- 全局最长单步：{worst.longest.wall_ms} ms（第 {worst.index} 局第 "
                f"{worst.longest.no} 手，{COLOR_TEXT[worst.longest.color]} {worst.longest.coord}）"
            )
    lines.append("")
    for r in results:
        lines.append(f"- 第 {r.index} 局明细：[{os.path.basename(r.md_path)}]({os.path.basename(r.md_path)})"
                     f" / 棋盘图 `{os.path.basename(r.png_path) if r.png_path else '未生成'}`")
    lines.append("")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


# ------------------------------------------------------------------ 主流程
def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="两个 Rapfi 引擎在标准禁手规则下自对弈测试")
    parser.add_argument("--ms", type=int, default=5000, help="每步时限（毫秒），默认 5000")
    parser.add_argument("--games", type=int, default=2, help="对局数，默认 2")
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "temp", "selfplay"),
                        help="输出目录，默认 temp\\selfplay")
    parser.add_argument("--engine", default="", help="引擎可执行文件路径（默认自动探测 avx2）")
    parser.add_argument("--threads", type=int, default=0,
                        help="每个引擎进程的线程数，默认 CPU 核数的一半（至少 2）")
    parser.add_argument("--balanced", action="store_true",
                        help="黑3 用平衡选点（天元 5×5 内 |eval| 最小，同主程序换边策略），"
                             "用于测量带交换规则精神下的黑白胜率是否均势")
    args = parser.parse_args(argv)

    ms = max(200, int(args.ms))
    games = max(1, int(args.games))
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    engine_dir = os.path.join(ROOT_DIR, "engine")
    exe = pick_engine(engine_dir, args.engine)
    exe_name = os.path.basename(exe)

    cpu = os.cpu_count() or 4
    threads = int(args.threads) if args.threads > 0 else max(2, min(8, cpu // 2))

    print(f"引擎：{exe}", flush=True)
    print(f"规则：标准禁手（INFO rule 2）；时限 {ms} ms；局数 {games}；每引擎线程 {threads}"
          f"{'；平衡开局（--balanced）' if args.balanced else ''}", flush=True)

    stale = list_stale_engines()
    if stale:
        print(f"发现残留 rapfi 进程 {len(stale)} 个：{', '.join(stale)}，开始清理", flush=True)
        killed = kill_stale_engines()
        print(f"已清理：{', '.join(killed) if killed else '无'}", flush=True)
        time.sleep(0.5)
        remain = list_stale_engines()
        if remain:
            print(f"[error] 仍存在残留进程：{remain}", flush=True)
            return 1
    else:
        print("残留 rapfi 进程检查：无", flush=True)

    results: List[GameResult] = []
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    t_all = time.perf_counter()

    for idx in range(1, games + 1):
        # 单数局：引擎A执黑；双数局：引擎B执黑（交换先后手）
        a_is_black = (idx % 2 == 1)
        black = Player("引擎A" if a_is_black else "引擎B", exe, engine_dir, threads)
        white = Player("引擎B" if a_is_black else "引擎A", exe, engine_dir, threads)
        print(f"\n===== 第 {idx} 局：{black.name}(黑) vs {white.name}(白) =====", flush=True)
        try:
            black.start(ms)
            white.start(ms)
            res = play_game(idx, black, white, ms, out_dir, balanced=args.balanced)
        finally:
            black.stop()
            white.stop()

        # 产物
        png_path = os.path.join(out_dir, f"game{idx}.png")
        md_path = os.path.join(out_dir, f"game{idx}.md")
        last_xy = (res.steps[-1].x, res.steps[-1].y) if res.steps else None
        title = f"第 {idx} 局　{res.black_player}(黑) vs {res.white_player}(白)"
        subtitle = f"规则：标准禁手（rule 2）　每步时限 {ms} ms"
        footer = f"结果：{res.winner}　{res.reason}　共 {res.total_moves} 手"
        if res.grid is not None:
            ok = render_board_png(res.grid, last_xy, png_path, title, subtitle, footer)
            res.png_path = png_path if ok else ""
        res.md_path = md_path
        write_markdown(res, md_path, exe_name)

        print(f"--- 第 {idx} 局结束：{res.winner}（{res.reason}），共 {res.total_moves} 手", flush=True)
        print(
            f"    平均 {res.avg_ms:.1f} ms / 最长 {(res.longest.wall_ms if res.longest else 0)} ms"
            f" / 踩禁手 {res.foul_count} 次 / 超时步 {res.timeout_steps} / 棋盘图 "
            f"{'已生成' if res.png_path else '未生成'}",
            flush=True,
        )
        results.append(res)

    summary_path = os.path.join(out_dir, "summary.md")
    write_summary(results, summary_path, exe_name, ms)

    elapsed = time.perf_counter() - t_all
    run_info = {
        "engine": exe_name,
        "rule": "standard (INFO rule 2)",
        "time_limit_ms": ms,
        "games": len(results),
        "threads_per_engine": threads,
        "started_at": started,
        "elapsed_sec": round(elapsed, 1),
        "stale_processes_killed": stale,
        "results": [r.to_dict() for r in results],
    }
    json_path = os.path.join(out_dir, "run.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(run_info, fh, ensure_ascii=False, indent=2)

    print("\n===== 汇总 =====", flush=True)
    for r in results:
        longest = r.longest
        print(
            f"第 {r.index} 局 {r.black_player}(黑) vs {r.white_player}(白)：{r.winner} / {r.reason} / "
            f"{r.total_moves} 手 / 平均 {r.avg_ms:.1f} ms / 最长 "
            f"{longest.wall_ms if longest else 0} ms / 踩禁手 {r.foul_count} 次",
            flush=True,
        )
    print(f"产物目录：{out_dir}", flush=True)
    print(f"总耗时：{elapsed:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover
        import traceback

        traceback.print_exc()
        print(f"[error] 自对弈失败：{exc}", flush=True)
        sys.exit(1)
