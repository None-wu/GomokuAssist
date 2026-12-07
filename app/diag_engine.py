# -*- coding: utf-8 -*-
"""引擎诊断：在已知胜负局面下核对 Rapfi 的评分视角与禁手规则。

用法（Windows，项目根目录）：
    venv\\Scripts\\python.exe app\\diag_engine.py

把整段输出发回即可。重点看：
  * 规则自检：renju 下引擎是否避开黑方三三禁手点；
  * 白方活四（轮白走应 +M）/ 黑方活四（轮白走应 -M）的评分符号是否正确；
  * 开局平稳局面（轮白走）评分应接近 0，而非 -M 大负。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from gomoku_assist import config as cfg
from gomoku_assist.board import BLACK, WHITE
from gomoku_assist.controller import alternate_sequence
from gomoku_assist.engine import RapfiEngine, RULE_RENJU


def grid(stones):
    g = np.zeros((15, 15), dtype=np.uint8)
    for (c, r), col in stones.items():
        g[r, c] = col
    return g


def feed(eng, g, ms=2000):
    # 与程序完全一致：黑先交替重建 + 我方=白→side1
    seq = alternate_sequence(g)
    stones = [(c, r, 1 if col == WHITE else 2) for (c, r, col) in seq]
    eng.set_time_limit(ms)
    return eng.set_position(stones, 2, timeout=ms / 1000.0 + 8.0)


def main():
    exe, workdir = cfg.find_engine()
    print("engine exe:", exe)
    if not exe:
        print("未找到引擎，请把引擎 exe 放到 engine/ 目录")
        return 1
    eng = RapfiEngine(exe, workdir)
    eng.start(board_size=15, rule=RULE_RENJU, timeout=30)
    eng.set_threads(4)
    print("engine.rule(app)=", eng.rule, "(1=标准禁手→Rapfi renju id 2)")

    avoided, move = eng.probe_renju_avoid(probe_ms=800, restore_ms=2000)
    print("[规则自检] 避开禁手=", avoided, "落点=", move, "(应避开 (8,8))")

    # A) 白活四 + 轮白走（白4黑5）→ 应 +M
    a = {(c, 7): WHITE for c in range(3, 7)}
    a.update({(c, 12): BLACK for c in range(2, 7)})
    info = feed(eng, grid(a))
    print("[白活四 轮白] move=", info.move, "mate=", info.mate,
          "numeric=", info.numeric_eval, "(mate 应为正)")

    # B) 黑活四 + 轮白走（黑4白3）→ 应 -M
    b = {(c, 7): BLACK for c in range(3, 7)}
    b.update({(c, 12): WHITE for c in range(2, 5)})
    info = feed(eng, grid(b))
    print("[黑活四 轮白] move=", info.move, "mate=", info.mate,
          "numeric=", info.numeric_eval, "(mate 应为负)")

    # C) 开局平稳 + 轮白走（黑4白3，无三连）→ 应接近 0、无 mate
    c = {(7, 5): BLACK, (8, 5): BLACK, (7, 7): BLACK, (8, 8): BLACK,
         (6, 7): WHITE, (6, 8): WHITE, (7, 8): WHITE}
    info = feed(eng, grid(c), ms=3000)
    print("[开局平稳 轮白] move=", info.move, "mate=", info.mate,
          "numeric=", info.numeric_eval, "depth=", info.depth,
          "(应接近 0 / 无 mate)")
    for m in info.messages[:6]:
        print("   msg:", m[:120])

    eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())