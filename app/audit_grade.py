"""修复前后对照：把审计出的"必胜宣告点"重放盘面，跑本地验证链分档。

读取 ``winrate_audit.py`` 产出的 ``winrate_audit.json``，按每局 ``plies`` 的
落子序列重放到每个宣告手的"落子前盘面"，用 ``verify.verify_win`` 重新判定
该宣告属于"已确认胜势 / 引擎自评未验证 / 本地验证否定"哪一档，并与修复前
显示层（mate>0 → 胜率 100% + "我方 N 步内必胜"）逐条对照。

用法::

    python audit_grade.py --json ..\\temp\\audit\\winrate_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gomoku_assist import verify  # noqa: E402
from gomoku_assist.board import BLACK, WHITE  # noqa: E402
from gomoku_assist.engine import SearchInfo  # noqa: E402

BOARD_SIZE = 15


def grade_point(grid: np.ndarray, rec: dict, max_ms: int) -> dict:
    color = BLACK if rec["side"] == "black" else WHITE
    info = SearchInfo(mate=int(rec.get("mate") or 0),
                      numeric_eval=rec.get("numeric_eval"))
    if not verify.declares_win(info):
        return {"status": verify.STATUS_ABSENT, "label": "", "note": "", "steps": 0}
    res = verify.verify_win(grid, color, max_ms=max_ms)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="修复前后对照分档")
    ap.add_argument("--json", required=True, help="winrate_audit.json 路径")
    ap.add_argument("--ms", type=int, default=150, help="单点验证时限（毫秒）")
    ap.add_argument("--out", default="", help="对照报告输出路径")
    args = ap.parse_args(argv)

    with open(args.json, "r", encoding="utf-8") as fh:
        audit = json.load(fh)

    rows: List[dict] = []
    per_game: Dict[int, List[dict]] = {}
    for g in audit["games"]:
        grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        items: List[dict] = []
        for rec in g["plies"]:
            color = BLACK if rec["side"] == "black" else WHITE
            if rec["declares_win"]:
                res = grade_point(grid.copy(), rec, args.ms)
                items.append({
                    "game": g["game"], "ply": rec["ply"], "side": rec["side"],
                    "mover": rec["mover"], "coord": rec["coord"],
                    "engine": rec.get("eval_text", ""), "mate": rec.get("mate", 0),
                    "winrate_before": "100%",
                    "verdict_before": (f"我方 {rec['mate']} 步内必胜"
                                       if rec.get("mate", 0) > 0 else "必胜"),
                    "winrate_after": f"{min(99.0, float(rec.get('winrate') or 99.0)):.0f}%",
                    "status_after": res.get("status"),
                    "label_after": res.get("label") or verify.LABEL_UNVERIFIED,
                    "note_after": res.get("note", ""),
                    "declared_side_win": rec.get("declared_side_win"),
                })
            x, y = rec["played"]
            grid[y, x] = color
        per_game[g["game"]] = items
        rows.extend(items)

    def count(status: str) -> int:
        return sum(1 for r in rows if r["status_after"] == status)

    total = len(rows)
    stat = {
        "total": total,
        "confirmed": count(verify.STATUS_CONFIRMED),
        "unverified": count(verify.STATUS_UNVERIFIED),
        "refuted": count(verify.STATUS_REFUTED),
        "confirmed_rate": round(count(verify.STATUS_CONFIRMED) / total * 100, 1) if total else 0.0,
        "unverified_rate": round(count(verify.STATUS_UNVERIFIED) / total * 100, 1) if total else 0.0,
        "refuted_rate": round(count(verify.STATUS_REFUTED) / total * 100, 1) if total else 0.0,
        "refuted_and_overturned": sum(1 for r in rows
                                      if r["status_after"] == verify.STATUS_REFUTED
                                      and r["declared_side_win"] is False),
        "confirmed_but_overturned": sum(1 for r in rows
                                        if r["status_after"] == verify.STATUS_CONFIRMED
                                        and r["declared_side_win"] is False),
    }

    lines = ["# 修复前后对照（引擎必胜自评 → 本地验证链）", ""]
    lines.append(f"- 统计样本：{stat['total']} 处必胜宣告（数据源 {os.path.basename(args.json)}）")
    lines.append(f"- 修复前：一律显示「胜率 100%」+「我方 N 步内必胜」")
    lines.append(f"- 修复后：胜率封顶 99%，并按本地验证分三档：")
    lines.append(f"  - 已确认胜势：{stat['confirmed']} 处（{stat['confirmed_rate']}%）")
    lines.append(f"  - 引擎自评未验证：{stat['unverified']} 处（{stat['unverified_rate']}%）")
    lines.append(f"  - 本地验证否定（不可靠）：{stat['refuted']} 处（{stat['refuted_rate']}%）")
    lines.append(f"- 被判「不可靠」且最终确实被翻盘：{stat['refuted_and_overturned']} 处")
    lines.append(f"- 被判「已确认」但最终仍被翻盘：{stat['confirmed_but_overturned']} 处")
    lines.append("")
    lines.append("## 逐条对照")
    lines.append("")
    lines.append("| 局/手 | 宣告方 | 坐标 | 引擎 | 修复前显示 | 修复后胜率 | 修复后分档 | 最终结果 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        final = "命中" if r["declared_side_win"] else "被翻盘"
        lines.append(f"| {r['game']}/{r['ply']} | {r['mover']} | {r['coord']} | {r['engine']} | "
                     f"胜率100% / {r['verdict_before']} | {r['winrate_after']} | "
                     f"{r['label_after']} | {final} |")
    lines.append("")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.json)),
                                   "grade_compare.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    json_out = os.path.join(os.path.dirname(out), "grade_compare.json")
    with open(json_out, "w", encoding="utf-8") as fh:
        json.dump({"statistics": stat, "rows": rows}, fh, ensure_ascii=False, indent=2)

    print(json.dumps(stat, ensure_ascii=False, indent=2))
    print(f"对照报告：{out}")
    print(f"对照数据：{json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
