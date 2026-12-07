"""引擎必胜自评准确率审计（A 项量化 + B3 禁手换点强度对比）。

复用 ``selfplay`` 的双进程对弈链路与 ``renju`` 的禁手判定，逐手记录引擎
搜索返回的 ``mate`` / 数值评分，按"构成必胜宣告（+Mn 或胜率≥99%）"打点，
跟踪该宣告方最终是否真的获胜，输出宣告总数、命中数、被翻盘数与分组统计；
黑方宣告点还会过 ``renju`` 禁手判定，并在收尾阶段对比"禁手首选点被换掉后
的替换点"与"原本首选点"的搜索评分差（B3 证据）。

用法::

    python winrate_audit.py --ms 1500 --games 3 --out ..\\temp\\audit

产物：``winrate_audit.json``（原始数据）+ ``audit_report.md``（统计表）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gomoku_assist import renju, verify  # noqa: E402
from gomoku_assist.board import BLACK, EMPTY, WHITE, BoardState  # noqa: E402
from gomoku_assist.engine import EngineError, RULE_STANDARD  # noqa: E402

import selfplay as sp  # noqa: E402

BOARD_SIZE = sp.BOARD_SIZE


# --------------------------------------------------------------- 引擎交互
def probe(player: sp.Player, grid: np.ndarray, color: int, ms: int):
    """让引擎评估当前局面，返回 (info, wall_ms)。"""
    engine = player.engine
    if engine is None:
        raise EngineError("引擎未启动")
    engine.set_time_limit(int(ms))
    stones = sp.build_stones(grid, color)
    timeout = max(30.0, ms / 1000.0 * 4 + 25)
    t0 = time.perf_counter()
    if stones:
        info = engine.set_position(stones, my_color=color, timeout=timeout)
    else:
        info = engine.begin(timeout=timeout)
    wall_ms = int(round((time.perf_counter() - t0) * 1000))
    if info is None or not info.move:
        raise EngineError("引擎未返回着法")
    return info, wall_ms


def is_foul_point(grid: np.ndarray, point: Tuple[int, int], color: int) -> str:
    """该点对 color 是否禁手（仅黑方有意义），返回禁手说明或空串。"""
    if int(color) != BLACK:
        return ""
    try:
        reason = renju._foul_reason(grid, (int(point[0]), int(point[1])), BLACK)
    except Exception:
        reason = ""
    return str(reason or "")


# --------------------------------------------------------------- 单局对弈
def play_audited(index: int, black: sp.Player, white: sp.Player, ms: int,
                 audit: dict, verbose: bool = True) -> None:
    grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    state = BoardState(grid=grid)
    declarations: List[dict] = []
    plies: List[dict] = []
    foul_swap_samples: List[dict] = []
    winner: Optional[str] = None
    reason = ""
    ply = 0
    max_plies = BOARD_SIZE * BOARD_SIZE

    while ply < max_plies:
        color = BLACK if ply % 2 == 0 else WHITE
        prev = grid.copy()
        player = black if color == BLACK else white
        info, wall_ms = probe(player, grid, color, ms)
        raw_x, raw_y = int(info.move[0]), int(info.move[1])
        points = [(int(c), int(r)) for r in range(BOARD_SIZE)
                  for c in range(BOARD_SIZE) if int(grid[r, c]) == EMPTY]
        if (raw_x, raw_y) not in points:
            fallback = renju.legal_move(grid, color)
            if not fallback:
                break
            raw_x, raw_y = int(fallback[0]), int(fallback[1])

        decl = verify.declares_win(info)
        foul_reason = is_foul_point(prev, (raw_x, raw_y), color)
        x, y = raw_x, raw_y
        replaced = False
        if foul_reason:
            legal = renju.legal_move(grid, BLACK, banned={(raw_x, raw_y)})
            if legal:
                x, y = int(legal[0]), int(legal[1])
                replaced = True

        rec = {
            "game": index,
            "ply": ply + 1,
            "side": "black" if color == BLACK else "white",
            "mover": "先手(黑)" if color == BLACK else "后手(白)",
            "declares_win": bool(decl),
            "mate": int(info.mate or 0),
            "eval_text": (info.eval_text or "").strip(),
            "numeric_eval": (None if info.numeric_eval is None else float(info.numeric_eval)),
            "winrate": verify.engine_rate(info.numeric_eval, info.mate),
            "depth": int(info.depth or 0),
            "engine_ms": int(info.elapsed_ms or 0),
            "wall_ms": wall_ms,
            "move": [raw_x, raw_y],
            "coord": sp.Step(no=ply + 1, color=color, x=raw_x, y=raw_y, wall_ms=wall_ms,
                             engine_ms=int(info.elapsed_ms or 0), depth=int(info.depth or 0),
                             score="").coord,
            "forbidden_risk": bool(foul_reason),
            "foul_reason": foul_reason,
            "replaced": replaced,
            "played": [x, y],
        }
        plies.append(rec)
        if decl:
            declarations.append(rec)
        if foul_reason and replaced:
            foul_swap_samples.append({
                "game": index,
                "ply": ply + 1,
                "grid": grid.copy(),
                "banned": [raw_x, raw_y],
                "replacement": [x, y],
                "foul_reason": foul_reason,
                "engine_eval": (info.eval_text or "").strip(),
                "engine_mate": int(info.mate or 0),
            })

        result, why = sp.judge(prev, x, y, color)
        state.grid[y, x] = color
        grid = state.grid
        if verbose and (ply % 10 == 0 or decl):
            tag = " [宣告]" if decl else ""
            print(f"  第{ply + 1}手 {rec['side']} {rec['coord']} "
                  f"{rec['eval_text'] or '-'} {rec['engine_ms']}ms{tag}")
        if result:
            winner, reason = result, why
            break
        ply += 1

    if winner is None:
        winner, reason = "draw", "满盘和局"

    # 回填宣告结果
    for rec in declarations:
        side = rec["side"]
        rec["declared_side_win"] = (winner == side)
        rec["final_winner"] = winner
        rec["final_reason"] = reason
        rec["mate_bucket"] = _mate_bucket(rec["mate"], rec["winrate"])

    audit["games"].append({
        "game": index,
        "winner": winner,
        "reason": reason,
        "plies": plies,
        "declarations": declarations,
        "ms": ms,
    })
    audit["foul_swaps"].extend([{k: v for k, v in s.items() if k != "grid"}
                                for s in foul_swap_samples])
    _pending = audit.setdefault("_foul_grids", [])
    _pending.extend(foul_swap_samples)
    print(f"第{index}局：{winner} 胜（{reason}），共 {len(plies)} 手，"
          f"必胜宣告 {len(declarations)} 次，禁手换点 {len(foul_swap_samples)} 次")


def _mate_bucket(mate: int, winrate: float) -> str:
    if mate and mate > 0:
        return "M1-M3" if mate <= 3 else "M4+"
    if winrate >= verify.WINRATE_DECLARE:
        return "胜率≥99%(无M步数)"
    return "其他"


# ------------------------------------------------- 禁手换点的强度对比（B3）
def compare_foul_swaps(black: sp.Player, white: sp.Player, samples: List[dict],
                       ms: int) -> List[dict]:
    """对比"黑方走禁手首选点"与"改走合法替换点"后白方视角的引擎评分。"""
    rows: List[dict] = []
    for s in samples:
        grid: np.ndarray = s["grid"]
        banned = s["banned"]
        repl = s["replacement"]
        out = {"game": s["game"], "ply": s["ply"], "foul_reason": s["foul_reason"],
               "banned": banned, "replacement": repl,
               "engine_eval": s["engine_eval"], "engine_mate": s["engine_mate"]}
        try:
            g_bad = grid.copy()
            g_bad[banned[1], banned[0]] = BLACK
            info_bad, _ = probe(white, g_bad, WHITE, ms)
            out["white_after_banned"] = _eval_of(info_bad)
            g_ok = grid.copy()
            g_ok[repl[1], repl[0]] = BLACK
            info_ok, _ = probe(white, g_ok, WHITE, ms)
            out["white_after_replacement"] = _eval_of(info_ok)
            a = out["white_after_banned"]["numeric"]
            b = out["white_after_replacement"]["numeric"]
            if a is not None and b is not None:
                # 白方视角评分：替换点更高 = 对白更好 = 黑方损失
                out["delta_for_white"] = round(float(b) - float(a), 1)
            ma = out["white_after_banned"]["mate"]
            mb = out["white_after_replacement"]["mate"]
            if mb and not ma:
                out["verdict"] = "替换后白方出现杀棋，黑方损失明显"
            elif out.get("delta_for_white") is not None and out["delta_for_white"] > 200:
                out["verdict"] = "替换点令黑方明显变弱"
            elif out.get("delta_for_white") is not None and out["delta_for_white"] < -200:
                out["verdict"] = "替换点并未明显变弱"
            else:
                out["verdict"] = "替换点与首选差别不大"
        except Exception as exc:  # 引擎异常不影响主流程
            out["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(out)
    return rows


def _eval_of(info) -> dict:
    return {"eval_text": (info.eval_text or "").strip(),
            "numeric": (None if info.numeric_eval is None else float(info.numeric_eval)),
            "mate": int(info.mate or 0),
            "depth": int(info.depth or 0)}


# ------------------------------------------------------------------ 统计
def summarize(audit: dict) -> dict:
    decls = [d for g in audit["games"] for d in g["declarations"]]
    total = len(decls)
    won = sum(1 for d in decls if d.get("declared_side_win"))
    lost = total - won
    stat = {
        "total_declarations": total,
        "declared_side_won": won,
        "overturned": lost,
        "overturn_rate": (round(lost / total * 100, 1) if total else 0.0),
        "accuracy": (round(won / total * 100, 1) if total else 0.0),
        "total_plies": sum(len(g["plies"]) for g in audit["games"]),
        "games": len(audit["games"]),
        "ms": audit["ms"],
        "by_side": _group(decls, lambda d: d["mover"]),
        "by_mate": _group(decls, lambda d: d["mate_bucket"]),
        "by_side_mate": _group(decls, lambda d: (d["mover"], d["mate_bucket"])),
        "forbidden_risk": {
            "risk_count": sum(1 for d in decls if d["forbidden_risk"]),
            "risk_decls": [{"game": d["game"], "ply": d["ply"], "coord": d["coord"],
                            "reason": d["foul_reason"], "mate": d["mate"]}
                           for d in decls if d["forbidden_risk"]],
        },
        "foul_moves_all": [
            {"game": p["game"], "ply": p["ply"], "side": p["side"], "coord": p["coord"],
             "reason": p["foul_reason"], "declares_win": p["declares_win"]}
            for g in audit["games"] for p in g["plies"] if p["forbidden_risk"]
        ],
    }
    return stat


def _group(decls: List[dict], keyfn) -> list:
    buckets = {}
    for d in decls:
        k = keyfn(d)
        b = buckets.setdefault(k, {"key": k if isinstance(k, str) else "/".join(k),
                                   "total": 0, "won": 0, "overturned": 0})
        b["total"] += 1
        if d.get("declared_side_win"):
            b["won"] += 1
        else:
            b["overturned"] += 1
    for b in buckets.values():
        b["overturn_rate"] = round(b["overturned"] / b["total"] * 100, 1) if b["total"] else 0.0
    return sorted(buckets.values(), key=lambda x: x["key"])


def write_report(audit: dict, stat: dict, path: str) -> None:
    lines = ["# 引擎必胜自评准确率审计", ""]
    lines.append(f"- 引擎单步时限：{stat['ms']} ms")
    lines.append(f"- 对局数：{stat['games']} 局，合计 {stat['total_plies']} 手")
    lines.append(f"- 必胜宣告总数：**{stat['total_declarations']}** 次")
    lines.append(f"- 宣告方最终获胜：**{stat['declared_side_won']}** 次")
    lines.append(f"- 被翻盘：**{stat['overturned']}** 次，被翻盘率 **{stat['overturn_rate']}%**，"
                 f"准确率 {stat['accuracy']}%")
    lines.append("")
    lines.append("## 按先/后手分组")
    lines.append("")
    lines.append("| 分组 | 宣告数 | 获胜 | 被翻盘 | 被翻盘率 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for b in stat["by_side"]:
        lines.append(f"| {b['key']} | {b['total']} | {b['won']} | {b['overturned']} | {b['overturn_rate']}% |")
    lines.append("")
    lines.append("## 按宣告 M 步数分组")
    lines.append("")
    lines.append("| 分组 | 宣告数 | 获胜 | 被翻盘 | 被翻盘率 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for b in stat["by_mate"]:
        lines.append(f"| {b['key']} | {b['total']} | {b['won']} | {b['overturned']} | {b['overturn_rate']}% |")
    lines.append("")
    lines.append("## 先/后手 × M 步数")
    lines.append("")
    lines.append("| 分组 | 宣告数 | 获胜 | 被翻盘 | 被翻盘率 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for b in stat["by_side_mate"]:
        lines.append(f"| {b['key']} | {b['total']} | {b['won']} | {b['overturned']} | {b['overturn_rate']}% |")
    lines.append("")
    lines.append("## 宣告点的禁手风险")
    lines.append("")
    risk = stat["forbidden_risk"]
    lines.append(f"- 黑方宣告时首选点即禁手：**{risk['risk_count']}** 处")
    for r in risk["risk_decls"]:
        lines.append(f"  - 第{r['game']}局第{r['ply']}手 {r['coord']}：{r['reason']}（mate={r['mate']}）")
    lines.append(f"- 全流程踩禁手总次数：**{len(stat['foul_moves_all'])}** 次")
    for f in stat["foul_moves_all"]:
        flag = "（且同时是必胜宣告）" if f["declares_win"] else ""
        lines.append(f"  - 第{f['game']}局第{f['ply']}手 {f['side']} {f['coord']}：{f['reason']}{flag}")
    lines.append("")
    lines.append("## 逐局宣告明细")
    lines.append("")
    for g in audit["games"]:
        lines.append(f"### 第 {g['game']} 局（{g['winner']} 胜：{g['reason']}，{len(g['plies'])} 手）")
        lines.append("")
        if not g["declarations"]:
            lines.append("- 本局无必胜宣告")
            lines.append("")
            continue
        lines.append("| 手数 | 宣告方 | 坐标 | 引擎 | mate | 胜率 | 命中 | 禁手风险 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for d in g["declarations"]:
            lines.append(f"| {d['ply']} | {d['mover']} | {d['coord']} | {d['eval_text'] or '-'} | "
                         f"{d['mate']} | {d['winrate']}% | {'是' if d['declared_side_win'] else '否'} | "
                         f"{'是' if d['forbidden_risk'] else '否'} |")
        lines.append("")
    swaps = audit.get("foul_swap_compare") or []
    if swaps:
        lines.append("## 禁手换点强度对比（B3）")
        lines.append("")
        lines.append("| 局/手 | 禁手首选 | 替换点 | 白方评分(禁手点) | 白方评分(替换点) | 差值 | 结论 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for s in swaps:
            a = s.get("white_after_banned") or {}
            b = s.get("white_after_replacement") or {}
            lines.append(f"| 第{s['game']}局第{s['ply']}手 | {s['banned']} | {s['replacement']} | "
                         f"{a.get('eval_text', '-')} | {b.get('eval_text', '-')} | "
                         f"{s.get('delta_for_white', '-')} | {s.get('verdict', s.get('error', '-'))} |")
        lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ 主流程
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="引擎必胜自评准确率审计")
    ap.add_argument("--ms", type=int, default=1500, help="单步时限（毫秒）")
    ap.add_argument("--games", type=int, default=3, help="对局数")
    ap.add_argument("--threads", type=int, default=2, help="每个引擎的线程数")
    ap.add_argument("--engine", default="", help="指定引擎可执行文件")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "temp", "audit"), help="输出目录")
    ap.add_argument("--quiet", action="store_true", help="不打印逐手进度")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    stale = sp.kill_stale_engines()
    if stale:
        print(f"已清理残留引擎进程：{', '.join(stale)}")
    exe = sp.pick_engine(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "engine"), args.engine)
    print(f"引擎：{exe}｜单步 {args.ms} ms｜{args.games} 局")
    audit = {"engine": exe, "ms": args.ms, "games": [], "foul_swaps": [],
             "_foul_grids": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    for i in range(1, args.games + 1):
        black = sp.Player("引擎A", exe, os.path.dirname(exe), args.threads)
        white = sp.Player("引擎B", exe, os.path.dirname(exe), args.threads)
        black.start(args.ms)
        white.start(args.ms)
        try:
            play_audited(i, black, white, args.ms, audit, verbose=not args.quiet)
        finally:
            black.stop()
            white.stop()
            time.sleep(0.4)
    audit["statistics"] = summarize(audit)

    # B3：禁手换点强度对比（最多取 5 个样本，控制耗时）
    samples = audit.get("_foul_grids") or []
    if samples:
        black = sp.Player("引擎A", exe, os.path.dirname(exe), args.threads)
        white = sp.Player("引擎B", exe, os.path.dirname(exe), args.threads)
        black.start(args.ms)
        white.start(args.ms)
        try:
            audit["foul_swap_compare"] = compare_foul_swaps(black, white, samples[:5], args.ms)
        finally:
            black.stop()
            white.stop()
    audit.pop("_foul_grids", None)
    audit["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")

    json_path = os.path.join(args.out, "winrate_audit.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    md_path = os.path.join(args.out, "audit_report.md")
    write_report(audit, audit["statistics"], md_path)

    st = audit["statistics"]
    print(f"\n宣告 {st['total_declarations']} 次，命中 {st['declared_side_won']}，"
          f"被翻盘 {st['overturned']}（{st['overturn_rate']}%）")
    print(f"原始数据：{json_path}")
    print(f"统计报告：{md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
