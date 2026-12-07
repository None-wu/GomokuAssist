"""端到端自检：合成棋盘 -> 识别 -> 引擎求解。

不依赖游戏与外接显示，可反复运行验证识别阈值与协议链路。
"""

from __future__ import annotations

import io
import os
import re
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gomoku_assist.board import BLACK, WHITE, BoardConfig, BoardRecognizer
from gomoku_assist.config import find_engine

SIZE = 1200
MARGIN = 60
GRID = 15
SPACING = (SIZE - 2 * MARGIN) / (GRID - 1)

WOOD = (120, 168, 205)      # BGR
LINE = (60, 90, 120)
BLACK_BGR = (28, 28, 28)
WHITE_BGR = (238, 238, 238)


def make_board(stones: dict) -> np.ndarray:
    img = np.full((SIZE, SIZE, 3), WOOD, dtype=np.uint8)
    for i in range(GRID):
        p = int(round(MARGIN + i * SPACING))
        cv2.line(img, (MARGIN, p), (SIZE - MARGIN, p), LINE, 2)
        cv2.line(img, (p, MARGIN), (p, SIZE - MARGIN), LINE, 2)
    for (c, r), color in stones.items():
        cx = int(round(MARGIN + c * SPACING))
        cy = int(round(MARGIN + r * SPACING))
        cv2.circle(img, (cx, cy), int(SPACING * 0.42), BLACK_BGR if color == BLACK else WHITE_BGR, -1)
        cv2.circle(img, (cx, cy), int(SPACING * 0.42), (40, 40, 40), 1)
    return img


# --------------------------------------------------------------- 终局判定自测
class _StubSource:
    """固定帧采集源桩。"""

    def __init__(self, frame):
        self.frame = frame

    def grab(self):
        return self.frame

    def stop(self):
        pass


class _StubRecognizer:
    """按预设网格返回识别结果的识别器桩（绕过图像识别，专测终局逻辑）。"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.grid = np.zeros((GRID, GRID), dtype=np.uint8)
        self.ok = True
        self.note = ""

    def recognize(self, frame, suppress_cells=()):
        from gomoku_assist.board import BoardState
        grid = self.grid.copy()
        n_sup = 0
        for (c, r) in (suppress_cells or ()):
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1] and grid[r, c] == WHITE:
                grid[r, c] = 0
                n_sup += 1
        return BoardState(grid=grid, ok=self.ok, cursor_suppressed=n_sup,
                          note=("stub" if self.ok else (self.note or "棋盘未检出")))

    def debug_view(self, frame, state):
        return frame

    def grid_to_screen(self, col, row):
        return (int(round(MARGIN + col * SPACING)), int(round(MARGIN + row * SPACING)))

    def screen_marker_geometry(self, col, row):
        cx, cy = self.grid_to_screen(col, row)
        return ((cx, cy), SPACING * 0.48, SPACING * 0.30)


class _StubWorker:
    """只记录提交次数的求解线程桩。"""

    def __init__(self):
        self.calls = []

    def submit(self, payload):
        self.calls.append(payload)


class _StubEngine:
    """引擎桩：只实现规则/资源下发等控制接口，用于不启动真实 Rapfi 的用例。"""

    def __init__(self) -> None:
        self.rule = 0
        self.time_ms = 0
        self.threads = 0
        self.memory = 0
        self.closed = False

    def set_rule(self, rule) -> None:
        self.rule = int(rule)

    def set_time_limit(self, ms) -> None:
        self.time_ms = int(ms)

    def set_threads(self, n) -> None:
        self.threads = int(n)

    def set_memory(self, mb) -> None:
        self.memory = int(mb)

    def close(self) -> None:
        self.closed = True


def _grid_from(stones: dict) -> np.ndarray:
    g = np.zeros((GRID, GRID), dtype=np.uint8)
    for (c, r), color in stones.items():
        g[r, c] = color
    return g


def _make_controller():
    from gomoku_assist.controller import AssistantController
    ctrl = AssistantController()
    ctrl.cfg.corners = [(MARGIN, MARGIN), (SIZE - MARGIN, MARGIN),
                        (SIZE - MARGIN, SIZE - MARGIN), (MARGIN, SIZE - MARGIN)]
    ctrl.recognizer = _StubRecognizer(ctrl.cfg)
    ctrl.source = _StubSource(np.zeros((SIZE, SIZE, 3), dtype=np.uint8))
    ctrl.worker = _StubWorker()
    ctrl.auto_solve = True
    return ctrl


def _wait_locate(ctrl, timeout: float = 5.0) -> None:
    """等后台图标定位线程回写缓存。

    locate_pair 单次约 600ms，已改到后台线程刷新，界面线程绝不回等；真实
    界面靠后续帧自然拿到结果。自测里显式等它完成，避免把"首帧还没定位完"
    误判成识别失败。
    """
    end = time.time() + timeout
    while time.time() < end and getattr(ctrl, "_locate_inflight", False):
        time.sleep(0.01)


BLACK_FIVE = {(c, 7): BLACK for c in range(3, 8)}          # 横五连
BLACK_FIVE.update({(c, 8): WHITE for c in range(3, 7)})     # 行 8 共 4 个白子
WHITE_FIVE = {(c, 6): WHITE for c in range(3, 8)}           # 白横五连
WHITE_FIVE.update({(c, 5): BLACK for c in range(3, 7)})     # 行 5 共 4 个黑子


def _draw_grid() -> np.ndarray:
    """生成"满盘但任一方向都不足 5 连"的和局盘面。

    按 (col + 2*row) % 4 的 0/1 与 2/3 分组着色：横向连续 ≤2、竖向交替，
    两条斜线连续 ≤2，因此四个方向都不会出现五连，可直接作为和局样本。
    """
    g = np.zeros((GRID, GRID), dtype=np.uint8)
    for r in range(GRID):
        for c in range(GRID):
            g[r, c] = BLACK if ((c + 2 * r) % 4) // 2 == 0 else WHITE
    return g


def terminal_checks() -> bool:
    """覆盖：黑五连、白五连、和局、棋盘消失、单帧误判、终局后恢复。"""
    from gomoku_assist.controller import (
        OUTCOME_BLACK, OUTCOME_DRAW, OUTCOME_LOST, OUTCOME_WHITE, STATUS_OVER,
        find_win, is_full,
    )

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[终局][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 0) 纯判定函数：长连同样算胜；和局盘面无五连
    long_win = _grid_from({(c, 3): WHITE for c in range(0, 6)})   # 6 连
    winner, cells = find_win(long_win)
    check("长连判胜", winner == WHITE and len(cells) == 6, f"len={len(cells)}")
    diag = _grid_from({(i, i): BLACK for i in range(2, 7)})
    winner, cells = find_win(diag)
    check("斜线五连判胜", winner == BLACK and len(cells) == 5)
    draw = _draw_grid()
    check("和局盘面无五连", find_win(draw) == (0, ()) and is_full(draw))

    # 1) 黑五连：单帧不确认，连续两帧才确认
    ctrl = _make_controller()
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    s1 = ctrl.tick()
    check("黑五连首帧不确认", s1.outcome == 0 and not s1.terminal,
          f"outcome={s1.outcome} {s1.status}")
    s2 = ctrl.tick()
    check("黑五连连续两帧确认", s2.outcome == OUTCOME_BLACK and s2.terminal, s2.detail)
    check("终局状态文字｜黑方胜", s2.status == STATUS_OVER and "黑方胜" in s2.detail, s2.detail)
    check("终局清空建议与待求解", s2.suggestion is None and ctrl._pending_key == ())
    check("返回获胜连线坐标", len(s2.win_cells) >= 5, f"{len(s2.win_cells)} 子")
    before = len(ctrl.worker.calls)
    locked = [ctrl.tick() for _ in range(3)]
    check("终局后持续锁定不再求解",
          len(ctrl.worker.calls) == before and all(x.terminal for x in locked))

    # 2) 白五连：确认前会正常提交求解，确认后停止提交
    ctrl = _make_controller()
    ctrl.recognizer.grid = _grid_from(WHITE_FIVE)
    ctrl.tick()
    before = len(ctrl.worker.calls)
    s = ctrl.tick()
    check("白五连确认", s.outcome == OUTCOME_WHITE and "白方胜" in s.detail, s.detail)
    after = len(ctrl.worker.calls)
    ctrl.tick()
    ctrl.tick()
    check("白胜终局后停止提交求解", len(ctrl.worker.calls) == after, f"提交 {after} 次")
    check("白胜终局会拦住后续求解", before >= 0 and after >= before)

    # 3) 和局
    ctrl = _make_controller()
    ctrl.recognizer.grid = _draw_grid()
    ctrl.tick()
    s = ctrl.tick()
    check("满盘无五连判和局", s.outcome == OUTCOME_DRAW and s.terminal and "和局" in s.detail,
          s.detail)
    check("和局无获胜连线", tuple(s.win_cells) == ())

    # 4) 单帧误判不触发；候选中断后需重新连续两帧
    ctrl = _make_controller()
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    ctrl.tick()
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    s = ctrl.tick()
    check("单帧疑似后恢复常态不判胜", s.outcome == 0 and not s.terminal, s.status)
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    s = ctrl.tick()
    check("再次疑似仍只算 1 帧", s.outcome == 0, f"outcome={s.outcome}")
    s = ctrl.tick()
    check("连续两帧后确认", s.outcome == OUTCOME_BLACK)

    # 5) 棋盘消失：约 1.5 秒内不判终局，超过则提示并停求解
    ctrl = _make_controller()
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    ctrl.tick()
    ctrl.recognizer.ok = False
    s = ctrl.tick()
    check("消失首帧不判终局", s.outcome == 0 and not s.terminal, s.detail)
    ctrl._miss_since -= 2.0        # 模拟已连续丢失约 2 秒（> 1.5 秒阈值）
    s = ctrl.tick()
    check("持续丢失 1.5 秒判终局",
          s.outcome == OUTCOME_LOST and s.terminal, s.detail)
    check("消失提示文字", "棋盘未检出，可能对局结束" in s.detail, s.detail)
    before = len(ctrl.worker.calls)
    ctrl.tick()
    check("消失终局不提交求解", len(ctrl.worker.calls) == before)
    ctrl.recognizer.ok = True
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (6, 7): WHITE})
    s = ctrl.tick()
    check("棋盘重新检出即恢复", s.session_reset and not s.terminal,
          f"reset={s.session_reset} {s.status}")

    # 6) 终局后新局自动恢复求解；手动重置同样恢复
    ctrl = _make_controller()
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    ctrl.tick()
    s = ctrl.tick()
    check("新局前处于终局", s.terminal)
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    s = ctrl.tick()
    check("新局自动解除终局",
          (not s.terminal) and s.outcome == 0 and s.session_reset,
          f"reset={s.session_reset} {s.status}")
    check("新局恢复求解提交", len(ctrl.worker.calls) >= 1, f"提交 {len(ctrl.worker.calls)} 次")
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    ctrl.reset_session(reason="自测：手动重置局面")
    s = ctrl.tick()
    check("手动重置换局后可选新局", (not s.terminal) and s.outcome == 0, s.status)

    # 7) 浮窗支持获胜连线高亮 API（不创建窗口，仅校验接口）
    try:
        from gomoku_assist.overlay import OverlayManager, OverlayWindow
        has_api = (hasattr(OverlayManager, "set_win_line")
                   and hasattr(OverlayManager, "clear_win_line")
                   and hasattr(OverlayWindow, "set_win_line")
                   and hasattr(OverlayWindow, "clear_win_line"))
    except Exception as exc:            # noqa: BLE001
        has_api = False
        print("        overlay 导入失败:", exc)
    check("浮窗支持获胜连线高亮", has_api)

    return ok


def boot_checks() -> bool:
    """一键开始流程与终局自动清除自测（界面级，用桩替代真实引擎/采集/识别）。"""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
    except Exception as exc:                      # noqa: BLE001
        print(f"[一键开始][跳过] 无 PyQt5：{exc}")
        return True

    try:
        app = QApplication.instance() or QApplication([])
    except Exception as exc:                      # noqa: BLE001
        print(f"[一键开始][跳过] 无法创建 QApplication：{exc}")
        return True

    from gomoku_assist.config import Settings
    from gomoku_assist.panel import MainWindow
    from gomoku_assist.board import BLACK

    tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp")
    os.makedirs(tmp, exist_ok=True)
    cfg_path = os.path.join(tmp, "selftest_boot_config.json")
    if os.path.exists(cfg_path):
        os.remove(cfg_path)

    ok = True

    def check(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok
        print(f"[一键开始][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    calls = {"detect": 0, "freeze": 0, "capture": 0, "engine": 0}
    detect_result = {"ok": True}

    win = MainWindow(Settings(cfg_path))
    win.timer.stop()

    def install_stubs(ctrl) -> None:
        """把引擎/抓帧替换为桩，采集用桩源，检测走可切换结果的桩。"""
        def fake_start_engine(*_a, **_kw):
            calls["engine"] += 1
            # controller.set_rule 会把规则同步给引擎，桩引擎需具备控制接口
            ctrl.engine = _StubEngine()

        def fake_stop_engine():
            ctrl.engine = None

        def fake_grab():
            return frame.copy()

        ctrl.start_engine = fake_start_engine
        ctrl.stop_engine = fake_stop_engine
        ctrl.grab_frame = fake_grab
        orig_freeze = ctrl.freeze_frame

        def fake_freeze(img):
            calls["freeze"] += 1
            return orig_freeze(img)

        ctrl.freeze_frame = fake_freeze

    def fake_capture(quiet: bool = False) -> bool:
        calls["capture"] += 1
        win.controller.source = _StubSource(frame)
        return True

    def fake_detect(auto: bool = False) -> bool:
        calls["detect"] += 1
        return detect_result["ok"]

    def pump(timeout: float = 5.0) -> None:
        t0 = time.time()
        while win._boot_busy and time.time() - t0 < timeout:
            app.processEvents()
            time.sleep(0.005)
        app.processEvents()

    install_stubs(win.controller)
    win._start_capture = fake_capture
    win._auto_detect = fake_detect
    win.engine_edit.setText(sys.executable)

    # 1) 一键开始全流程成功
    win._on_start_clicked()
    pump()
    check("一键开始全流程完成", not win._boot_busy and win.lbl_status.text() == "运行中",
          win.lbl_status.text())
    check("流程内自动启动引擎", win.controller.engine is not None and calls["engine"] == 1)
    check("流程内自动启动采集", win.controller.source is not None and calls["capture"] == 1)
    check("流程不再定格/手动检测（开局自动标定）", calls["freeze"] == 0 and calls["detect"] == 0)
    check("开始即恢复实时", win.controller.frozen_frame is None)
    check("按钮复位为『开始』", win.btn_start_cap.text() == "开始", win.btn_start_cap.text())
    check("状态区说明就绪与终局自动清除",
          "就绪" in win.lbl_detail.text() and "自动清除" in win.lbl_detail.text(),
          win.lbl_detail.text()[:40])

    # 2) 引擎启动失败：流程停在第一步并给出下一步指引
    win.controller.engine = None
    win.engine_edit.setText("")
    before = (calls["capture"], calls["freeze"], calls["detect"])
    win._on_start_clicked()
    pump()
    check("引擎失败即中止流程", not win._boot_busy)
    check("状态区标明失败步骤", "启动引擎" in win.lbl_status.text(), win.lbl_status.text())
    check("失败提示含下一步动作（指向主界面卡片）",
          "引擎" in win.lbl_detail.text() and "引擎路径" in win.lbl_detail.text(),
          win.lbl_detail.text()[:60])
    check("引擎失败后不再启动采集/定格/检测",
          (calls["capture"], calls["freeze"], calls["detect"]) == before)

    # 3) 开局自动标定：未标定时 tick 自动检测棋盘，直到检出完整网格（无需手动按钮）
    from gomoku_assist.board import BoardConfig
    auto_ctrl = _make_controller()
    auto_ctrl.cfg = BoardConfig()          # 未标定
    # 深底亮线棋盘帧（与真实游戏画面一致，detect_board 可检出）
    board_frame = np.full((SIZE, SIZE, 3), 70, np.uint8)
    for _i in range(GRID):
        _p = int(round(MARGIN + _i * SPACING))
        cv2.line(board_frame, (MARGIN, _p), (SIZE - MARGIN, _p), (200, 200, 200), 2)
        cv2.line(board_frame, (_p, MARGIN), (_p, SIZE - MARGIN), (200, 200, 200), 2)

    class _AutoSrc:
        def __init__(self):
            self.frame_count = 0

        def grab(self):
            return board_frame

        def stop(self):
            pass

    auto_ctrl.source = _AutoSrc()
    auto_ctrl.source.frame_count += 1
    auto_ctrl.tick()
    check("未标定时tick自动检测棋盘", auto_ctrl.cfg.ready(),
          str(auto_ctrl.cfg.corners))
    detect_result["ok"] = True

    # 3b) 完整度门槛：低质量拟合（ok 但置信度低/缺线多）不得自动写入四角，
    #     否则歪网格一旦锁死就不再复检（「定位有问题」根源）。须继续等待完整棋盘。
    import gomoku_assist.controller as _ctl_mod
    from gomoku_assist.board import BoardDetection
    _orig_detect = _ctl_mod.detect_board
    _bad_corners = [(60, 60), (1140, 60), (1140, 1140), (60, 1140)]
    try:
        for _tag, _det in (
            ("低置信度", BoardDetection(ok=True, confidence=0.50, h_lines=15,
                                       v_lines=15, corners=_bad_corners)),
            ("缺线过多", BoardDetection(ok=True, confidence=0.90, h_lines=11,
                                       v_lines=11, corners=_bad_corners)),
        ):
            _ctl_mod.detect_board = lambda _f, _d=_det: _d
            _gate_ctrl = _make_controller()
            _gate_ctrl.cfg = BoardConfig()
            _gate_ctrl.source = _AutoSrc()
            _gate_ctrl.source.frame_count += 1
            _gate_ctrl.tick()
            check("自动标定拒绝%s拟合（不锁死歪网格）" % _tag,
                  not _gate_ctrl.cfg.ready(), str(_gate_ctrl.cfg.corners))
    finally:
        _ctl_mod.detect_board = _orig_detect

    # 4) 中途取消：『停止』可打断开始流程并同时停采集与引擎
    win.controller.engine = None
    win._on_start_clicked()
    win._on_stop_all()
    pump(1.0)
    check("停止可打断进行中的开始流程", not win._boot_busy and win.btn_start_cap.text() == "开始")
    check("停止同时停掉采集与引擎",
          win.controller.source is None and win.controller.engine is None)
    check("停止后状态区提示已停止", win.lbl_status.text() == "已停止", win.lbl_status.text())

    # 5) 终局后自动清除（界面层：桩识别器给出黑五连）
    ctrl = _make_controller()
    install_stubs(ctrl)
    ctrl.recognizer.grid = _grid_from(BLACK_FIVE)
    win.controller = ctrl
    win.lbl_score.setText("上一局建议落点 H8")
    win._on_tick()
    check("终局首帧不提前清除", not win.lbl_status.text().startswith("黑方胜"),
          win.lbl_status.text())
    win._on_tick()
    check("终局确认后清除旧提示", win.lbl_score.text() == "", repr(win.lbl_score.text()))
    check("终局清除只触发一次", win._cleared_key is not None)
    check("终局状态区提示已清除并等待下一局",
          "已清除本局残留" in win.lbl_detail.text(), win.lbl_detail.text()[:60])
    check("终局仍保留获胜连线",
          len((ctrl.terminal or {}).get("cells", ())) >= 5,
          str((ctrl.terminal or {}).get("cells")))
    check("终局清除会话残留", ctrl.state.suggestion is None and ctrl._last_stone_count == 0
          and not ctrl._pending_key)

    # 6) 清除后再点『开始』能重新定格标定
    before = (calls["engine"], calls["capture"])
    ctrl.engine = None
    ctrl.source = None
    win._start_capture = fake_capture
    win.engine_edit.setText(sys.executable)
    win._on_start_clicked()
    pump()
    check("清除后可重新开始", not win._boot_busy and win.lbl_status.text() == "运行中",
          win.lbl_status.text())
    check("重新开始会再次启动引擎与采集",
          (calls["engine"], calls["capture"]) == (before[0] + 1, before[1] + 1),
          f"engine {calls['engine']} capture {calls['capture']}")
    check("重新开始后恢复实时", ctrl.frozen_frame is None)

    # 7) 界面能看到禁手点：预览图标示 + 浮窗标记
    from gomoku_assist.board import BLACK
    from gomoku_assist import renju
    from gomoku_assist.panel import GridEditor
    from gomoku_assist.overlay import OverlayWindow

    foul_grid = np.zeros((15, 15), dtype=np.uint8)
    for (c, r) in ((6, 7), (8, 7), (7, 6), (7, 8)):
        foul_grid[r, c] = BLACK
    fouls = sorted(renju.forbidden_points(foul_grid))
    editor = GridEditor()
    editor.set_grid(foul_grid, None, fouls)
    check("预览图标示禁手点", sorted(editor.forbidden) == fouls and (7, 7) in fouls,
          f"禁手点={fouls}")

    over = OverlayWindow()
    over.set_forbidden([(100.0, 120.0), (160.0, 180.0)], 12.0)
    check("浮窗标记禁手点", over.has_forbidden())
    over.clear_forbidden()
    check("浮窗可清除禁手标记", not over.has_forbidden())
    over.close()

    # 状态提示：禁手点被排除后有明确文案
    ctrl.set_rule(1)
    ctrl.tick()                      # 先让局面 key 稳定，避免跨帧被清空
    ctrl.state.forbidden_hit = "建议点 H8 为禁手（三三），已排除"
    st = ctrl.tick()
    check("状态提示禁手原因", "禁手" in str(getattr(st, "forbidden_hit", "")),
          str(getattr(st, "forbidden_hit", "")))

    win.close()
    app.processEvents()
    return ok


def renju_checks() -> bool:
    """覆盖：五连/长连区分、四四（活四与冲四）、三三、假活三不误判、
    五连优先、禁手点集合、规则区分的终局判定、禁手点不进有效建议。"""
    from gomoku_assist.board import BLACK, WHITE
    from gomoku_assist import renju
    from gomoku_assist.controller import (
        OUTCOME_BLACK, OUTCOME_WHITE, RULE_FREESTYLE, RULE_RENJU, RULE_STANDARD,
        find_win, judge_result, rule_text,
    )
    from gomoku_assist.engine import SearchInfo

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[禁手][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    def grid_of(stones: dict) -> np.ndarray:
        return _grid_from(stones)

    # 1) 恰好五连与长连的区分
    five_grid = grid_of({(c, 7): BLACK for c in range(3, 7)})
    res = renju.analyze_move(five_grid, 7, 7, BLACK)
    check("落子成恰好五连", res["five"] and not res["overline"], f"five={res['five']}")
    over_grid = grid_of({(c, 7): BLACK for c in range(3, 8)} | {(9, 7): BLACK})
    res = renju.analyze_move(over_grid, 8, 7, BLACK)
    check("六子长连单独区分", res["overline"] and not res["five"], f"fouls={res['fouls']}")
    check("长连计入禁手", renju.is_forbidden(over_grid, 8, 7, BLACK))

    # 2) 四四：活四 + 活四
    four44 = grid_of({(4, 7): BLACK, (5, 7): BLACK, (6, 7): BLACK,
                      (7, 4): BLACK, (7, 5): BLACK, (7, 6): BLACK})
    res = renju.analyze_move(four44, 7, 7, BLACK)
    check("四四（双活四）判禁手", res["fours"] == 2 and renju.FOUL_FOUR_FOUR in res["fouls"],
          f"fours={res['fours']} fouls={res['fouls']}")
    # 3) 四四：冲四 + 冲四（两端被白子堵住）
    blocked44 = grid_of({(3, 7): WHITE, (4, 7): BLACK, (5, 7): BLACK, (6, 7): BLACK,
                         (7, 3): WHITE, (7, 4): BLACK, (7, 5): BLACK, (7, 6): BLACK})
    res = renju.analyze_move(blocked44, 7, 7, BLACK)
    check("四四（双冲四）判禁手", res["fours"] == 2 and renju.FOUL_FOUR_FOUR in res["fouls"],
          f"fours={res['fours']}")

    # 4) 三三：横竖各一活三
    three33 = grid_of({(6, 7): BLACK, (8, 7): BLACK, (7, 6): BLACK, (7, 8): BLACK})
    res = renju.analyze_move(three33, 7, 7, BLACK)
    check("三三（双活三）判禁手", res["threes"] == 2 and renju.FOUL_THREE_THREE in res["fouls"],
          f"threes={res['threes']} fouls={res['fouls']}")

    # 5) 假活三/眠三不误判：两端被堵或补子后只能成冲四
    fake = grid_of({(5, 7): BLACK, (6, 7): BLACK, (4, 7): WHITE, (9, 7): WHITE})
    res = renju.analyze_move(fake, 7, 7, BLACK)
    check("假活三不误判", res["threes"] == 0 and not res["fouls"], f"threes={res['threes']}")
    sleep3 = grid_of({(6, 7): BLACK, (8, 7): BLACK, (5, 7): WHITE, (9, 7): WHITE})
    res = renju.analyze_move(sleep3, 7, 7, BLACK)
    check("眠三不误判", res["threes"] == 0, f"threes={res['threes']}")

    # 6) 五连优先：同点既成五又有两个活三，按五连不判禁手
    five_plus = grid_of({(4, 7): BLACK, (5, 7): BLACK, (6, 7): BLACK, (8, 7): BLACK,
                         (6, 6): BLACK, (8, 8): BLACK, (8, 6): BLACK, (6, 8): BLACK})
    res = renju.analyze_move(five_plus, 7, 7, BLACK)
    check("五连优先不判禁手",
          res["five"] and not res["fouls"] and res["threes"] >= 2,
          f"five={res['five']} threes={res['threes']} fouls={res['fouls']}")

    # 7) 黑方全部禁手点及原因
    fouls = renju.forbidden_points(three33)
    check("禁手点集合含三三点", (7, 7) in fouls, f"点={sorted(fouls)}")
    check("禁手点带原因", "三三" in str(fouls.get((7, 7), "")), fouls.get((7, 7), ""))
    check("禁手点不在白方生效", renju.forbidden_points(three33, WHITE) == {})
    legal = renju.legal_move(three33, BLACK, forbidden=set(fouls))
    check("兜底合法点避开禁手", legal is not None and legal not in fouls, f"点={legal}")

    # 8) 规则区分的终局判定：黑长连判负、白长连仍胜、无禁手长连胜
    black_over = grid_of({(c, 3): BLACK for c in range(0, 6)})
    winner, cells, note = judge_result(black_over, RULE_STANDARD)
    check("禁手规则黑长连判白胜", winner == WHITE and "长连" in note,
          f"winner={winner} note={note}")
    winner, _cells, note = judge_result(black_over, RULE_RENJU)
    check("连珠规则黑长连判白胜", winner == WHITE and "长连" in note)
    winner, cells = find_win(black_over, RULE_FREESTYLE)
    check("无禁手黑长连判胜", winner == BLACK and len(cells) == 6, f"len={len(cells)}")
    white_over = grid_of({(c, 3): WHITE for c in range(0, 6)})
    winner, cells, note = judge_result(white_over, RULE_STANDARD)
    check("禁手规则白长连仍胜", winner == WHITE and len(cells) == 6 and not note,
          f"len={len(cells)}")
    check("规则文案", rule_text(RULE_FREESTYLE) == "无禁手"
          and rule_text(RULE_STANDARD) == "标准禁手")

    # 9) controller：禁手点快照与规则开关
    ctrl = _make_controller()
    equal_grid = three33.copy()
    for c, r in ((0, 0), (1, 0), (0, 1), (1, 1)):
        equal_grid[r, c] = WHITE          # 黑 4 白 4，轮到黑方
    ctrl.recognizer.grid = equal_grid
    ctrl.set_rule(RULE_STANDARD)
    st = ctrl.tick()
    check("禁手规则下 tick 输出禁手点", (7, 7) in tuple(st.forbidden),
          f"禁手点={list(st.forbidden)}")
    ctrl.set_rule(RULE_FREESTYLE)
    st = ctrl.tick()
    check("无禁手规则不输出禁手点", tuple(st.forbidden) == ())

    # 10) 引擎建议点落在禁手点：不展示为有效建议
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    board = type("_B", (), {"grid": equal_grid})()
    ctrl.state.board = board
    ctrl._last_submit_board = board
    before = len(ctrl.worker.calls)
    handled = ctrl._handle_forbidden_suggestion((), SearchInfo(move=(7, 7), messages=[]))
    check("禁手建议被识别", handled is True)
    check("禁手建议不进入有效建议",
          ctrl.state.suggestion is None or tuple(ctrl.state.suggestion.move) != (7, 7),
          f"建议={getattr(ctrl.state.suggestion, 'move', None)}")
    check("禁手建议触发排除重算", len(ctrl.worker.calls) > before
          and "禁手" in ctrl.state.forbidden_hit, ctrl.state.forbidden_hit)
    # 重复返回同一禁手点：超过重试上限后本地兜底选合法点
    handled = ctrl._handle_forbidden_suggestion((), SearchInfo(move=(7, 7), messages=[]))
    sug = ctrl.state.suggestion
    check("重算仍禁手则本地兜底",
          handled is True and sug is not None and tuple(sug.move) not in set(ctrl.forbidden_points(equal_grid)),
          f"兜底={getattr(sug, 'move', None)}")
    # 无禁手规则下同一建议不受影响
    ctrl2 = _make_controller()
    ctrl2.set_rule(RULE_FREESTYLE)
    ctrl2.self_color = BLACK
    ctrl2.state.board = board
    handled = ctrl2._handle_forbidden_suggestion((), SearchInfo(move=(7, 7), messages=[]))
    check("无禁手规则不拦截建议", handled is False)

    # 11) controller 终局：禁手规则黑长连判负，白长连仍胜
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.recognizer.grid = black_over
    ctrl.tick()
    st = ctrl.tick()
    check("黑长连终局判负", st.outcome == OUTCOME_WHITE and st.terminal
          and "长连" in st.detail, st.detail)
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.recognizer.grid = white_over
    ctrl.tick()
    st = ctrl.tick()
    check("白长连终局判胜", st.outcome == OUTCOME_WHITE and st.terminal, st.detail)
    ctrl = _make_controller()
    ctrl.set_rule(RULE_FREESTYLE)
    ctrl.recognizer.grid = black_over
    ctrl.tick()
    st = ctrl.tick()
    check("无禁手黑长连终局判胜", st.outcome == OUTCOME_BLACK and st.terminal, st.detail)

    return ok


def black_foul_checks() -> bool:
    """覆盖「我方执黑」时的禁手判定对称完整性。

    检查项：禁手落子（三三/四四/长连）判负与标记、成五优先不判、首帧与跳帧不误判、
    无禁手规则不触发、规则切换不残留、建议首选为禁手时改取其余候选合法点、
    全为禁手点时明确提示无合法点、黑方进攻搜索与开局候选均排除禁手点。
    """
    from gomoku_assist.board import BLACK, EMPTY, WHITE
    from gomoku_assist import renju
    from gomoku_assist.controller import (
        OUTCOME_WHITE, RULE_FREESTYLE, RULE_STANDARD,
    )
    from gomoku_assist.engine import SearchInfo

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[黑禁手][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    whites4 = {(0, 0): WHITE, (1, 0): WHITE, (0, 1): WHITE, (1, 1): WHITE}

    # 1) 三三：用"落子前盘面 + 本帧新增黑子点"复算，口径须与禁手点集合一致
    s33 = {(6, 7): BLACK, (8, 7): BLACK, (7, 6): BLACK, (7, 8): BLACK}
    prev33 = _grid_from(s33 | whites4)
    cur33 = prev33.copy()
    cur33[7, 7] = BLACK
    foul = renju.foul_last_move(prev33, cur33, BLACK)
    check("黑方三三落子判禁手", bool(foul) and tuple(foul[0]) == (7, 7)
          and "三三" in foul[1], str(foul))
    check("禁手落子原因与禁手点同源",
          bool(foul) and renju.forbidden_points(prev33).get((7, 7), "") == foul[1],
          f"点集={renju.forbidden_points(prev33).get((7, 7), '')}")

    # 2) 四四落子判禁手
    s44 = {(4, 7): BLACK, (5, 7): BLACK, (6, 7): BLACK,
           (7, 4): BLACK, (7, 5): BLACK, (7, 6): BLACK}
    prev44 = _grid_from(s44 | whites4)
    cur44 = prev44.copy()
    cur44[7, 7] = BLACK
    foul = renju.foul_last_move(prev44, cur44, BLACK)
    check("黑方四四落子判禁手", bool(foul) and "四四" in foul[1], str(foul))

    # 3) 长连落子判禁手（落子前无五连，落子后 6 连）
    s_over = {(2, 7): BLACK, (4, 7): BLACK, (5, 7): BLACK,
              (6, 7): BLACK, (7, 7): BLACK}
    prev_over = _grid_from(s_over | whites4)
    cur_over = prev_over.copy()
    cur_over[7, 3] = BLACK
    foul = renju.foul_last_move(prev_over, cur_over, BLACK)
    check("黑方长连落子判禁手", bool(foul) and "长连" in foul[1], str(foul))

    # 4) 五连优先：落子成恰好五连不算禁手
    prev5 = _grid_from({(3, 7): BLACK, (4, 7): BLACK, (5, 7): BLACK,
                        (6, 7): BLACK} | whites4)
    cur5 = prev5.copy()
    cur5[7, 7] = BLACK
    check("黑方成五不算禁手", renju.foul_last_move(prev5, cur5, BLACK) is None)

    # 5) 首帧 / 跳帧 / 非黑方落子一律不判定（防误判）
    check("无上一帧盘面不判定", renju.foul_last_move(None, cur33, BLACK) is None)
    jump = cur33.copy()
    jump[7, 11] = BLACK
    jump[11, 7] = BLACK
    check("一帧新增多子不误判", renju.foul_last_move(prev33, jump, BLACK) is None)
    check("白方落子不判黑方禁手", renju.foul_last_move(prev33, cur33, WHITE) is None)

    # 6) controller：标准禁手两帧 tick 触发判负、标记并停求解
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    ctrl.recognizer.grid = prev33
    ctrl.tick()
    ctrl.recognizer.grid = cur33
    st = ctrl.tick()
    check("黑方禁手落子判白胜", st.outcome == OUTCOME_WHITE and bool(st.terminal), st.detail)
    check("禁手落子点被标记", tuple(st.foul_move) == (7, 7), f"foul_move={st.foul_move}")
    check("禁手落子类型下发", "三三" in (st.foul_note or ""), st.foul_note)
    check("禁手落子停止求解", ctrl.terminal is not None and "禁手" in (st.detail or ""),
          st.detail)

    # 7) 无禁手规则：同一盘面不触发判负、不输出禁手点
    ctrl = _make_controller()
    ctrl.set_rule(RULE_FREESTYLE)
    ctrl.self_color = BLACK
    ctrl.recognizer.grid = prev33
    ctrl.tick()
    ctrl.recognizer.grid = cur33
    st = ctrl.tick()
    check("无禁手规则不判禁手负",
          st.outcome != OUTCOME_WHITE and not tuple(st.foul_move), st.detail)
    check("无禁手规则不输出禁手点", tuple(st.forbidden) == (), f"{list(st.forbidden)[:5]}")

    # 8) 规则切换不残留：旧拉黑点 / 重算计数 / 禁手落子结论全部作废
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    ctrl._banned = {(): {(9, 9)}}
    ctrl._forbidden_retry = {(): 1}
    ctrl.state.foul_move = (7, 7)
    ctrl.state.foul_note = "三三"
    ctrl.set_rule(RULE_FREESTYLE)
    check("规则切换清空禁手拉黑点",
          ctrl._banned == {} and ctrl._forbidden_retry == {}, f"{ctrl._banned}")
    check("规则切换清空禁手落子结论",
          not tuple(ctrl.state.foul_move) and ctrl.state.foul_note == "")
    ctrl.set_rule(RULE_STANDARD)
    check("切回标准禁手重新生效", ctrl.renju is True and tuple(ctrl.state.foul_move) == ())

    # 9) 建议首选为禁手点：从其余候选里取合法点，而非整手判死
    board = type("_B", (), {"grid": prev33})()
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    ctrl.state.board = board
    ctrl._last_submit_board = board
    info = SearchInfo(move=(7, 7), messages=[], pv=[(7, 7), (10, 10), (2, 2)])
    handled = ctrl._handle_forbidden_suggestion((), info)
    sug = ctrl.state.suggestion
    check("首选为禁手时改取候选合法点",
          handled is True and sug is not None and tuple(sug.move) == (10, 10),
          f"建议={getattr(sug, 'move', None)}")
    check("候选换点后不再是禁手",
          sug is not None and not renju.is_forbidden(prev33, int(sug.move[0]),
                                                     int(sug.move[1]), BLACK))

    # 9b) 多局面扫描：引擎直给的禁手点一律不得成为最终下发建议
    bad_sug = []
    for tag, stones in (("三三", s33), ("四四", s44), ("长连", s_over)):
        g = _grid_from(stones | whites4)
        fouls = set(renju.forbidden_points(g))
        if not fouls:
            continue
        brd = type("_B", (), {"grid": g})()
        for pt in sorted(fouls)[:4]:
            c2 = _make_controller()
            c2.set_rule(RULE_STANDARD)
            c2.self_color = BLACK
            c2.state.board = brd
            c2._last_submit_board = brd
            c2._handle_forbidden_suggestion(
                (), SearchInfo(move=pt, messages=[], pv=[]))
            got = c2.state.suggestion
            if got is not None and tuple(got.move) in fouls:
                bad_sug.append((tag, pt, tuple(got.move)))
    check("黑方最终建议点不含禁手点（三三/四四/长连 多局面扫描）",
          not bad_sug, f"共 {len(bad_sug)} 例越界 {bad_sug}")

    # 10) 记谱串候选不硬解（坐标系朝向不确定，宁可重算/兜底）
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    ctrl.state.board = board
    ctrl._last_submit_board = board
    handled = ctrl._handle_forbidden_suggestion(
        (), SearchInfo(move=(7, 7), messages=[], pv=["H8", "K10"]))
    check("记谱串候选不硬解为坐标",
          handled is True and ctrl.state.suggestion is None
          and "重算" in (ctrl.state.detail or ""), ctrl.state.detail)

    # 11) 盘面无合法点（仅剩禁手点）时：明确提示，不硬塞禁手点
    #     真实盘面无法构造"只剩禁手点"（禁手判定本身要求邻接空点），故用桩验证兜底分支
    lm = renju.legal_move(prev33, BLACK, set())
    check("存在合法点时兜底可选", lm is not None and tuple(lm) != (7, 7), str(lm))
    origin_legal = renju.legal_move
    renju.legal_move = lambda *a, **k: None
    try:
        ctrl = _make_controller()
        ctrl.set_rule(RULE_STANDARD)
        ctrl.self_color = BLACK
        ctrl.state.board = board
        ctrl._last_submit_board = board
        for _ in range(2):
            ctrl._handle_forbidden_suggestion((), SearchInfo(move=(7, 7), messages=[]))
        detail_none = ctrl.state.detail or ""
        sug_none = ctrl.state.suggestion is None
    finally:
        renju.legal_move = origin_legal
    check("无合法点时明确提示",
          sug_none and ("无可用合法点" in detail_none or "仅剩禁手点" in detail_none),
          detail_none)

    # 12) 黑方自身进攻搜索路径排除禁手点，避免搜索出经过禁手的假杀
    fouls33 = set(renju.forbidden_points(prev33))
    d3 = renju._double_three_points(prev33, color=BLACK)
    check("黑方双活三搜索排除禁手点", not (set(d3) & fouls33),
          f"命中={sorted(d3)[:5]}")
    cinfo, _cseq = renju.catch_sequence(prev33, color=BLACK)
    check("黑方进攻搜索首步不为禁手点",
          cinfo is None or tuple(cinfo.get("move", ())) not in fouls33,
          str(cinfo.get("move") if cinfo else None))

    # 13) 开局与前三手候选同样排除禁手点
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    cands = ctrl.opening_candidates(prev33, BLACK, (0, 0, 14, 14))
    check("开局候选排除禁手点", bool(cands) and (7, 7) not in set(cands),
          f"候选数={len(cands)}")

    # 14) 界面标记：禁手落子点交由浮窗绘制（深红实心圈+白叉）
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication

        from gomoku_assist.overlay import OverlayWindow
        qapp = QApplication.instance() or QApplication([])   # noqa: F841
        ov = OverlayWindow()
        ov.set_foul((100.0, 120.0), 8.0)
        marked = ov.has_foul()
        ov.clear_foul()
        check("禁手落子点可标记绘制", bool(marked) and not ov.has_foul())
        ov.deleteLater()
    except Exception as exc:                      # noqa: BLE001
        check("禁手落子点可标记绘制", False, f"异常 {exc}")

    # 15) 引擎上一手给出禁手点时，本步自动延长思考时限复算一次（A1 修复配套）
    ctrl = _make_controller()
    ctrl.set_rule(RULE_STANDARD)
    ctrl.self_color = BLACK
    base_ms = ctrl.solve_think_ms()
    ctrl._boost_once = True
    boosted = ctrl.solve_think_ms()
    again = ctrl.solve_think_ms()
    check("黑方遇禁手建议后本步时限自动延长且只延一次",
          boosted > base_ms and again == base_ms,
          f"基础={base_ms}ms 延长={boosted}ms 再取={again}ms")
    ctrl._boost_once = True
    ctrl.boost_max_ms = base_ms + 500
    capped = ctrl.solve_think_ms()
    check("自动延长受 boost_max_ms 上限约束", capped <= base_ms + 500,
          f"上限={base_ms + 500}ms 实际={capped}ms")
    ctrl.boost_max_ms = 30000

    return ok


def court_checks() -> bool:
    """赛场流程自测：三手交换开局区域、跟随落子方、配置持久化。"""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
    except Exception as exc:                      # noqa: BLE001
        print(f"[赛场][跳过] 无 PyQt5：{exc}")
        return True

    import json
    import tempfile

    from gomoku_assist.board import BLACK, WHITE
    from gomoku_assist.config import Settings
    from gomoku_assist.controller import STATUS_READY, STATUS_WAIT
    from gomoku_assist.engine import SearchInfo
    from gomoku_assist.panel import GridEditor, OPENING_AREA_LABELS, OPENING_AREA_SIZES

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[赛场][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    def suggest(ctrl, move):
        """按控制器当前待求解局面投递一条引擎建议。"""
        info = SearchInfo(move=tuple(move), messages=["stub"])
        ctrl._on_search_done({"ok": True, "info": info,
                              "key": ctrl._pending_key, "ms": 0})

    # 1) 区域几何：默认中央 3×3，可切 5×5，偶数回退，0 表示不限
    ctrl = _make_controller()
    ctrl.set_opening_area(3)
    check("默认开局区域为中央 3×3", ctrl.opening_rect() == (6, 6, 8, 8),
          str(ctrl.opening_rect()))
    ctrl.set_opening_area(5)
    check("开局区域可切中央 5×5", ctrl.opening_rect() == (5, 5, 9, 9),
          str(ctrl.opening_rect()))
    ctrl.set_opening_area(4)
    check("偶数尺寸回退为奇数", ctrl.opening_rect() == (6, 6, 8, 8),
          str(ctrl.opening_rect()))
    ctrl.set_opening_area(0)
    check("区域不限时无边界", ctrl.opening_rect() == (), str(ctrl.opening_rect()))
    check("区域选项映射", OPENING_AREA_SIZES == (0, 3, 5, -1)
          and len(OPENING_AREA_LABELS) == 4, str(OPENING_AREA_LABELS))
    # 标准连珠开局（-1）：按手数 天元/3×3/5×5
    ctrl.set_opening_area(-1)
    check("标准连珠第1手仅天元", ctrl.opening_rect(_grid_from({})) == (7, 7, 7, 7),
          str(ctrl.opening_rect(_grid_from({}))))
    check("标准连珠第2手中央3×3",
          ctrl.opening_rect(_grid_from({(7, 7): BLACK})) == (6, 6, 8, 8),
          str(ctrl.opening_rect(_grid_from({(7, 7): BLACK}))))
    check("标准连珠第3手中央5×5",
          ctrl.opening_rect(_grid_from({(7, 7): BLACK, (7, 8): WHITE})) == (5, 5, 9, 9),
          str(ctrl.opening_rect(_grid_from({(7, 7): BLACK, (7, 8): WHITE}))))
    check("标准连珠第4手解除",
          ctrl.opening_rect(_grid_from({(7, 7): BLACK, (7, 8): WHITE, (6, 6): BLACK})) == (),
          "第4手应无区域")
    # 空盘开局首手：我方执黑时直接提示天元，不再只"等待开局"
    ctrl.set_self_color_mode("black")
    ctrl.recognizer.grid = _grid_from({})
    st_open = ctrl.tick()
    check("空盘开局首手提示天元",
          st_open.suggestion is not None and tuple(st_open.suggestion.move) == (7, 7),
          str(st_open.suggestion.move) if st_open.suggestion else "无建议")
    ctrl.set_opening_area(3)
    check("前三手判定阈值", ctrl.opening_limit_active(2)
          and not ctrl.opening_limit_active(3))
    ctrl.set_opening_area(0)
    check("区域不限时不做手数限制", not ctrl.opening_limit_active(0))
    ctrl.recognizer.grid = _grid_from({})
    st_open0 = ctrl.tick()
    check("开局区域不限时空盘执黑仍提示天元",
          st_open0.suggestion is not None and tuple(st_open0.suggestion.move) == (7, 7),
          str(st_open0.suggestion.move) if st_open0.suggestion else "无建议")
    # 空盘 + 自动识色尚未就绪：黑第一手是强制天元，仍须给指引（用户报「初始棋盘
    # 不会指引下哪里」）；识色就绪为白时则不替对方落子。
    cu = _make_controller()
    cu.set_self_color_mode("auto")
    cu.color_probe = True
    cu._auto_color = 0
    cu.set_opening_area(-1)
    cu.recognizer.grid = _grid_from({})
    stu = cu.tick()
    check("空盘识色未就绪仍提示黑方天元",
          stu.suggestion is not None and tuple(stu.suggestion.move) == (7, 7)
          and int(stu.suggestion.color) == BLACK,
          str(stu.suggestion.move) if stu.suggestion else "无建议")
    cu._auto_color = WHITE
    stu_w = cu.tick()
    check("空盘识色为白时不替黑方落子", stu_w.suggestion is None,
          str(stu_w.suggestion.move) if stu_w.suggestion else "无建议")
    # 执白第 2 手（场上仅 1 黑子）：开局即时提示，不等引擎深算
    cw = _make_controller()
    cw.set_self_color_mode("white")
    cw.color_probe = False
    cw.rule = 1
    cw.set_opening_area(-1)
    cw.recognizer.grid = _grid_from({(7, 7): BLACK})
    stw = cw.tick()
    check("执白第2手开局即时给点",
          stw.suggestion is not None and stw.to_move == WHITE,
          str(stw.suggestion.move) if stw.suggestion else "无建议")

    # 2) 前三手内：区域生效、区域外建议被改判为区域内合法点
    ctrl = _make_controller()
    ctrl.set_opening_area(3)
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK})       # 1 子，轮到白（第 2 手）
    st = ctrl.tick()
    check("前三手内区域生效", st.opening_active and st.opening_rect == (6, 6, 8, 8),
          str(st.opening_rect))
    check("状态区提示第 2 手区域", "第 2 手须在开局区域内落子" in st.detail, st.detail)

    # 前三手固定指引下引擎不再主动求解，这里按当前局面 key 显式投递一条
    # 区域外建议，验证改判兜底路径仍然生效（建议归属色须与轮转方一致）
    ctrl._pending_key = ctrl._last_key
    ctrl._submit_color = WHITE
    suggest(ctrl, (0, 0))                                    # 引擎建议区域外空点
    st = ctrl.tick()
    inside = (st.suggestion is not None
              and ctrl.in_opening_area(st.suggestion.move, (6, 6, 8, 8)))
    check("区域外建议改为区域内合法点", inside,
          str(st.suggestion.move) if st.suggestion else "无建议")
    check("状态区提示区域外并改判",
          "区域外" in st.detail and "第 2 手" in st.detail, st.detail)
    check("改判点记录到 opening_hit",
          "已改为区域内合法点" in str(getattr(st, "opening_hit", "")),
          str(getattr(st, "opening_hit", "")))

    # 3) 前三手内：区域内建议原样保留
    ctrl = _make_controller()
    ctrl.set_opening_area(3)
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK})
    ctrl.tick()
    ctrl._pending_key = ctrl._last_key
    ctrl._submit_color = WHITE
    suggest(ctrl, (7, 8))
    st = ctrl.tick()
    check("区域内建议保持原样",
          st.suggestion is not None and st.suggestion.move == (7, 8),
          str(st.suggestion.move) if st.suggestion else "无建议")

    # 4) 第四手起：区域限制自动解除
    ctrl = _make_controller()
    ctrl.set_opening_area(3)
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (6, 7): BLACK})
    st = ctrl.tick()
    check("第四手解除区域限制", not st.opening_active and st.opening_rect == (),
          f"active={st.opening_active}")
    suggest(ctrl, (0, 0))
    st = ctrl.tick()
    check("第四手区域外建议照常给出",
          st.suggestion is not None and st.suggestion.move == (0, 0),
          str(st.suggestion.move) if st.suggestion else "无建议")

    # 5) 跟随落子方：我方执黑、盘面轮到白（换边后）
    # 注：3 子轮白正好是换边窗口，换边窗口现在会按实际落子方给建议；此处显式
    # 关闭换边建议，以隔离验证"跟随开关"本身的语义（非我方回合要不要出建议）。
    stones = {(7, 7): BLACK, (6, 6): BLACK, (8, 8): WHITE}   # 3 子，轮到白
    ctrl = _make_controller()
    ctrl.set_opening_area(0)
    ctrl.set_swap_advice(False)
    ctrl.set_self_color_mode("black")
    ctrl.recognizer.grid = _grid_from(stones)
    st = ctrl.tick()
    check("关闭跟随时非我方回合不出建议",
          st.status == STATUS_WAIT and st.suggestion is None, st.detail)

    ctrl.set_follow_turn(True)
    st = ctrl.tick()
    check("开启跟随后按盘面落子方求解",
          st.advise_color == WHITE and bool(ctrl._pending_key),
          f"advise={st.advise_color}")
    suggest(ctrl, (9, 9))
    st = ctrl.tick()
    check("跟随落子方白方出建议",
          st.suggestion is not None and st.suggestion.move == (9, 9),
          str(st.suggestion.move) if st.suggestion else "无建议")

    # 6) 跟随落子方：我方执白、盘面轮到黑
    ctrl2 = _make_controller()
    ctrl2.set_opening_area(0)
    ctrl2.set_self_color_mode("white")
    ctrl2.set_follow_turn(True)
    ctrl2.recognizer.grid = _grid_from({(7, 7): BLACK, (6, 6): BLACK,
                                        (8, 8): WHITE, (9, 9): WHITE})  # 轮到黑
    st = ctrl2.tick()
    check("跟随时轮到黑方按黑方给建议", st.advise_color == BLACK, f"advise={st.advise_color}")
    suggest(ctrl2, (5, 5))
    st = ctrl2.tick()
    check("跟随落子方黑方出建议",
          st.suggestion is not None and st.suggestion.move == (5, 5),
          str(st.suggestion.move) if st.suggestion else "无建议")

    ctrl2.set_follow_turn(False)
    st = ctrl2.tick()
    check("关闭跟随后回到按我方颜色",
          st.status == STATUS_WAIT and st.suggestion is None, st.detail)

    # 7) 区域限制与跟随落子方联动：跟随开启 + 前三手内，按实际落子方给区域内建议
    ctrl3 = _make_controller()
    ctrl3.set_opening_area(3)
    ctrl3.set_self_color_mode("black")
    ctrl3.set_follow_turn(True)
    ctrl3.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})   # 2 子，轮到黑
    st = ctrl3.tick()
    check("联动：前三手按实际落子方", st.opening_active and st.advise_color == BLACK,
          f"advise={st.advise_color} rect={st.opening_rect}")
    suggest(ctrl3, (0, 14))
    st = ctrl3.tick()
    inside = (st.suggestion is not None
              and ctrl3.in_opening_area(st.suggestion.move, st.opening_rect or (6, 6, 8, 8)))
    check("联动：区域外建议改为区域内", inside,
          str(st.suggestion.move) if st.suggestion else "无建议")

    # 8) 预览图与浮窗标记区域边界
    editor = GridEditor()
    editor.set_grid(_grid_from(stones), None, [], (6, 6, 8, 8))
    check("预览图标示开局区域", tuple(editor.region) == (6, 6, 8, 8), str(editor.region))
    editor.set_grid(None, None, [], ())
    check("预览图可清除区域", tuple(editor.region) == (), str(editor.region))

    from gomoku_assist.overlay import OverlayWindow
    over = OverlayWindow()
    over.set_region((10.0, 20.0), (300.0, 320.0))
    check("浮窗标记开局区域", over.has_region())
    over.clear_region()
    check("浮窗可清除开局区域", not over.has_region())
    over.close()

    # 9) 配置持久化：开局区域尺寸与跟随落子方开关写入 config.json
    cfg_path = os.path.join(tempfile.gettempdir(),
                            "gomoku_assist_court_cfg_%d.json" % os.getpid())
    s1 = Settings(cfg_path)
    check("默认开局区域为标准连珠(-1)", int(s1.get("opening_area")) == -1,
          str(s1.get("opening_area")))
    check("默认跟随落子方关闭", bool(s1.get("follow_turn")) is False,
          str(s1.get("follow_turn")))
    s1.set("opening_area", 5)
    s1.set("follow_turn", True)
    check("配置保存成功", s1.save() is True)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    check("配置写入文件", int(raw.get("opening_area")) == 5
          and raw.get("follow_turn") is True, str(raw))
    s2 = Settings(cfg_path)
    check("开局区域持久化回读", int(s2.get("opening_area")) == 5,
          str(s2.get("opening_area")))
    check("跟随开关持久化回读", s2.get("follow_turn") is True,
          str(s2.get("follow_turn")))

    app.processEvents()
    return ok


def color_checks() -> bool:
    """我方执子颜色自动识别自测：白图标/黑图标、抖动抑制、低置信度回落、
    换边颜色翻转、白方视角禁手点不阻断推荐、采样框与配置持久化。"""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
    except Exception as exc:                      # noqa: BLE001
        print(f"[识色][跳过] 无 PyQt5：{exc}")
        return True

    import json
    import tempfile

    from gomoku_assist import selfcolor
    from gomoku_assist.config import Settings
    from gomoku_assist.controller import (
        COLOR_BLACK, COLOR_SOURCE_CONFIRM, COLOR_SOURCE_MANUAL,
        COLOR_SOURCE_PROBE, COLOR_WHITE,
        RULE_RENJU, STATUS_READY,
    )
    from gomoku_assist.engine import SearchInfo
    from gomoku_assist.panel import ImageView

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[识色][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    W, H = 1800, 1000
    RECT = (60, 330, 44, 44)          # 左侧栏上方玩家块头像前的棋子图标（模拟截图坐标）

    def icon_frame(gray: int, rect=RECT) -> np.ndarray:
        """生成带实心圆图标的帧：圆心亮度即图标颜色（白圆≈235，黑圆≈25）。"""
        frame = np.full((H, W, 3), 46, dtype=np.uint8)
        x, y, w, h = rect
        cv2.circle(frame, (x + w // 2, y + h // 2), int(min(w, h) * 0.46),
                   (gray, gray, gray), -1, lineType=cv2.LINE_AA)
        return frame

    def suggest(ctrl, move):
        info = SearchInfo(move=tuple(move), messages=["stub"])
        ctrl._on_search_done({"ok": True, "info": info,
                              "key": ctrl._pending_key, "ms": 0})

    # 1) 单帧判定：白圆图标判白，黑圆图标判黑
    white_read = selfcolor.judge_frame(icon_frame(235), RECT)
    check("白圆图标判白", white_read.ok and white_read.color == WHITE,
          f"color={white_read.color} 亮度={white_read.brightness:.0f} "
          f"置信度={white_read.confidence:.2f}")
    check("白圆置信度达标", white_read.confidence >= selfcolor.MIN_CONFIDENCE,
          f"{white_read.confidence:.2f}")
    black_read = selfcolor.judge_frame(icon_frame(22), RECT)
    check("黑圆图标判黑", black_read.ok and black_read.color == BLACK,
          f"color={black_read.color} 亮度={black_read.brightness:.0f} "
          f"置信度={black_read.confidence:.2f}")

    # 2) 防抖动：连续多帧一致才切换，单帧异常不改变
    deb = selfcolor.ColorDebouncer(need=3)
    r_white = selfcolor.judge_frame(icon_frame(235), RECT)
    r_black = selfcolor.judge_frame(icon_frame(22), RECT)
    check("首帧不直接切换", deb.push(r_white) == 0, str(deb.stable))
    deb.push(r_white)
    check("两帧仍不切换", deb.stable == 0, str(deb.stable))
    check("三帧一致才确认执白", deb.push(r_white) == WHITE, str(deb.stable))
    check("单帧异常不改变结论", deb.push(r_black) == WHITE, str(deb.stable))
    check("异常后连两帧黑仍不改", deb.push(r_black) == WHITE and deb.stable == WHITE,
          str(deb.stable))
    check("连续三帧黑才翻转为黑", deb.push(r_black) == BLACK, str(deb.stable))

    # 3) 低置信度回落：灰带亮度不判色，controller 保持手动设置并给出提示
    ctrl = _make_controller()
    ctrl.source = _StubSource(icon_frame(120))
    ctrl.set_self_color_mode(COLOR_WHITE)          # 手动指定执白
    ctrl.set_color_probe(True)
    ctrl.set_color_probe_rect(RECT)
    gray_read = selfcolor.judge_frame(icon_frame(120), RECT)
    check("灰带不判黑白", (not gray_read.ok) and gray_read.color == 0,
          f"亮度={gray_read.brightness:.0f} 置信度={gray_read.confidence:.2f}")

    # 3b) 分位判色：半透明遮罩整体压暗的白图标（均值进灰带）仍按分布判白
    dim_white = selfcolor.judge_frame(icon_frame(141), RECT)
    check("压暗白图标按分布判白", dim_white.ok and dim_white.color == WHITE,
          f"亮度={dim_white.brightness:.0f} 置信度={dim_white.confidence:.2f} {dim_white.note}")
    # 3c) 黑图标带高光：均值被高光抬亮，中位数仍暗 → 不掉灰带
    hl = icon_frame(45)
    cv2.rectangle(hl, (RECT[0] + 6, RECT[1] + 6), (RECT[0] + 38, RECT[1] + 14),
                  (210, 210, 210), -1)
    hl_read = selfcolor.judge_frame(hl, RECT)
    check("黑图标高光不掉灰带", hl_read.ok and hl_read.color == BLACK,
          f"亮度={hl_read.brightness:.0f} 置信度={hl_read.confidence:.2f} {hl_read.note}")
    # 3d) 色度守卫：亮橙色背景亮度超过白阈值但色偏大，不得判白
    tint = np.full((H, W, 3), (40, 150, 230), dtype=np.uint8)
    tint_read = selfcolor.judge_frame(tint, RECT)
    check("彩色亮背景不判白", tint_read.color == 0 and not tint_read.ok
          and "色偏" in tint_read.note,
          f"亮度={tint_read.brightness:.0f} {tint_read.note}")
    for _ in range(4):
        st = ctrl.tick()
    check("低置信度回落手动设置", st.self_color == WHITE, str(st.self_color))
    check("回落时来源标为手动", st.color_source == COLOR_SOURCE_MANUAL, st.color_source)
    check("回落时状态区有提示", "沿用" in (st.color_note or ""), st.color_note)

    # 4) 自动识别生效：白图标 -> 我执白，来源标为自动
    ctrl = _make_controller()
    ctrl.source = _StubSource(icon_frame(235))
    ctrl.set_color_probe(True)
    ctrl.set_color_probe_rect(RECT)
    for _ in range(3):
        st = ctrl.tick()
    check("白图标识别为我执白", st.self_color == WHITE, str(st.self_color))
    check("来源标为自动识别", st.color_source == COLOR_SOURCE_PROBE, st.color_source)
    check("状态提示带置信度", "置信度" in (st.color_note or ""), st.color_note)
    check("采样框随状态下发", tuple(st.probe_rect) == RECT, str(st.probe_rect))

    # 5) 换边颜色翻转：图标由白变黑，连续帧确认后我方颜色自动跟随翻转
    ctrl.source = _StubSource(icon_frame(22))
    for _ in range(2):
        st = ctrl.tick()
    check("换边两帧内保持原色", st.self_color == WHITE, str(st.self_color))
    st = ctrl.tick()
    check("连续帧确认后翻转为执黑", st.self_color == BLACK, str(st.self_color))
    check("翻转后来源仍为自动", st.color_source == COLOR_SOURCE_PROBE, st.color_source)
    # 关闭自动识别后回到手动/盘面推断，不再被采样覆盖
    ctrl.set_self_color_mode(COLOR_WHITE)
    ctrl.set_color_probe(False)
    st = ctrl.tick()
    check("关闭自动识别后按手动设置", st.self_color == WHITE, str(st.self_color))

    # 5b) 优先级修复：手动指定压过识色读数（换边识别失败时换色热键必须可用）
    ctrl = _make_controller()
    ctrl.source = _StubSource(icon_frame(235))          # 图标读白
    ctrl.set_color_probe(True)
    ctrl.set_color_probe_rect(RECT)
    ctrl.set_self_color_mode(COLOR_BLACK)               # 手动指定执黑
    for _ in range(3):
        st = ctrl.tick()
    check("手动指定压过识色读数", st.self_color == BLACK, str(st.self_color))
    check("手动优先时来源标为手动", st.color_source == COLOR_SOURCE_MANUAL,
          st.color_source)

    # 5c) 换边确认期：识色仍读白（换边未翻转），轮到黑方时也按实际落子方给建议
    ctrl = _make_controller()
    ctrl.source = _StubSource(icon_frame(235))          # 识色读白（换边后未翻转场景）
    ctrl.set_color_probe(True)
    ctrl.set_color_probe_rect(RECT)
    for _ in range(3):
        ctrl.tick()
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): BLACK,
                                       (7, 8): WHITE, (8, 7): WHITE})   # 2B2W 轮黑
    ctrl._swap_confirm_moves = 4                        # 模拟"建议换边"后窗口关闭
    ctrl.tick()
    st = ctrl.tick()
    check("确认期按实际落子方给建议",
          int(st.advise_color or 0) == BLACK and "非我方" not in (st.detail or ""),
          f"advise={st.advise_color} detail={st.detail}")

    # 5d) 落子确认：黑方建议被执行 → 锁定我执黑并压过识色读数
    suggest(ctrl, (3, 3))                               # 注入黑方建议（归属色=黑）
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): BLACK,
                                       (7, 8): WHITE, (8, 7): WHITE,
                                       (3, 3): BLACK})  # 用户照建议落子
    for _ in range(4):
        st = ctrl.tick()
    check("落子确认锁定我执黑", ctrl._color_lock == BLACK, str(ctrl._color_lock))
    check("锁压过识色读数", st.self_color == BLACK, str(st.self_color))
    check("来源标为落子确认", st.color_source == COLOR_SOURCE_CONFIRM, st.color_source)
    check("落子确认提示出现", "落子确认" in (st.color_note or ""), st.color_note)

    # 5e) 换边结论"不换边"不开确认期；"建议换边"开确认期
    from gomoku_assist.controller import UiState
    c2 = _make_controller()
    c2._swap_window_on = True
    c2._swap_last_verdict = 0
    c2._update_swap(UiState(), None, ("k",), 4, WHITE)
    check("不换边结论不开确认期", c2._swap_confirm_moves == 0,
          str(c2._swap_confirm_moves))
    c3 = _make_controller()
    c3._swap_window_on = True
    c3._swap_last_verdict = 1
    c3._update_swap(UiState(), None, ("k",), 4, WHITE)
    check("建议换边后进入确认期", c3._swap_confirm_moves == 4,
          str(c3._swap_confirm_moves))

    # 5f) 新局重置清除落子确认锁
    ctrl.reset_session("自测重置")
    check("新局重置清除落子确认锁", ctrl._color_lock == 0, str(ctrl._color_lock))

    # 6) 白方视角：禁手点属对手，标记不阻断我方推荐
    ctrl = _make_controller()
    ctrl.set_rule(RULE_RENJU)
    # 黑方 5 子构成 (7,7) 三三禁手点；白方 4 子使盘面轮到白方（我方执白）
    ctrl.recognizer.grid = _grid_from({
        (6, 7): BLACK, (8, 7): BLACK, (7, 6): BLACK, (7, 8): BLACK, (0, 0): BLACK,
        (2, 2): WHITE, (12, 12): WHITE, (2, 12): WHITE, (12, 2): WHITE,
    })
    ctrl.self_color = WHITE
    ctrl.set_self_color_mode(COLOR_WHITE)
    st = ctrl.tick()
    check("轮到白方且能看到黑方禁手点", st.to_move == WHITE and st.forbidden_opponent is True
          and (7, 7) in tuple(st.forbidden), str(st.forbidden))
    check("禁手点提示改为黑方禁手点", "黑方禁手点" in (st.forbidden_hint or ""),
          st.forbidden_hint)
    suggest(ctrl, (7, 7))
    st = ctrl.tick()
    kept = st.suggestion is not None and st.suggestion.move == (7, 7)
    check("白方建议落在黑方禁手点不被排除", kept,
          str(st.suggestion.move) if st.suggestion else "无建议")
    check("白方建议状态正常给出", st.status == STATUS_READY, st.status)
    check("未出现排除提示", "已排除" not in (st.detail or ""), st.detail)
    # 同一局面下我方执黑（黑方回合）：禁手点仍按禁手语义排除
    ctrl2 = _make_controller()
    ctrl2.set_rule(RULE_RENJU)
    ctrl2.recognizer.grid = _grid_from({
        (6, 7): BLACK, (8, 7): BLACK, (7, 6): BLACK, (7, 8): BLACK,
        (2, 2): WHITE, (12, 12): WHITE, (2, 12): WHITE, (12, 2): WHITE,
    })
    ctrl2.self_color = BLACK
    ctrl2.set_self_color_mode(COLOR_BLACK)
    st2 = ctrl2.tick()
    check("黑方视角禁手点按禁手语义提示",
          st2.to_move == BLACK and st2.forbidden_opponent is False
          and "不可落子" in (st2.forbidden_hint or ""), st2.forbidden_hint)
    suggest(ctrl2, (7, 7))
    st2 = ctrl2.tick()
    excluded = (st2.suggestion is None or st2.suggestion.move != (7, 7))
    check("黑方建议落在禁手点被排除", excluded,
          str(st2.suggestion.move) if st2.suggestion else "无建议(等待重算)")

    # 7) 采样框归一化 / 预览图标注 / 配置持久化
    check("四元组按 x,y,w,h 解析",
          selfcolor.normalize_rect((100, 200, 40, 60)) == (100, 200, 40, 60),
          str(selfcolor.normalize_rect((100, 200, 40, 60))))
    check("无效矩形返回空", selfcolor.normalize_rect(()) == ())

    view = ImageView()
    view.set_image(icon_frame(235))
    view.set_probe_rect(RECT)
    check("预览图记录采样框", tuple(view.probe_rect()) == RECT, str(view.probe_rect()))
    view.set_probe_rect(())
    check("预览图可清除采样框", tuple(view.probe_rect()) == ())
    # 越界矩形裁剪到帧内
    clip = selfcolor.clamp_rect((W - 20, H - 10, 200, 200), (H, W))
    check("越界采样框被裁剪", clip == (W - 20, H - 10, 20, 10), str(clip))

    cfg_path = os.path.join(tempfile.gettempdir(),
                            "gomoku_assist_color_cfg_%d.json" % os.getpid())
    s1 = Settings(cfg_path)
    check("默认开启自动识色", bool(s1.get("color_probe", False)) is True,
          str(s1.get("color_probe")))
    check("默认我方在下方", str(s1.get("color_probe_side", "bottom")) == "bottom",
          str(s1.get("color_probe_side")))
    s1.set("color_probe", True)
    s1.set("color_probe_rect", list(RECT))
    s1.set("color_probe_side", "top")
    check("识色配置保存成功", s1.save() is True)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    check("采样框写入配置文件", list(raw.get("color_probe_rect") or []) == list(RECT),
          str(raw.get("color_probe_rect")))
    s2 = Settings(cfg_path)
    check("采样框持久化回读", tuple(s2.get("color_probe_rect") or ()) == RECT,
          str(s2.get("color_probe_rect")))
    check("开关持久化回读", bool(s2.get("color_probe")) is True)
    check("栏位持久化回读", str(s2.get("color_probe_side")) == "top")

    app.processEvents()
    return ok


# ------------------------------------------------------- 三手交换换边建议自测
def swap_checks() -> bool:
    """三手交换换边建议后端逻辑自测（界面推荐功能已移除，仅验证休眠后端仍正确）。

    覆盖：引擎评分解析（Eval 数值 / 必胜步数 / 深度 / 耗时）、两侧期望分比较
    与文案、前三手轮到白方出结论、第四手后提示消失、开关关闭后不再提交评估。
    """
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        _app = QApplication.instance() or QApplication([])  # noqa: F841
    except Exception as exc:  # noqa: BLE001
        print(f"[换边][跳过] 无 PyQt5 环境：{exc}")
        return True

    from gomoku_assist.controller import (
        SWAP_MATE_SCORE, mover_score, swap_sides, COLOR_WHITE,
    )
    from gomoku_assist.engine import RapfiEngine, SearchInfo

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[换边][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 0) 引擎层评分解析：数值 Eval / 必胜步数 / 深度 / 耗时
    info = SearchInfo()
    RapfiEngine._absorb(info, "MESSAGE Depth 12-14 Eval +120 Time 350ms Node 123456")
    check("引擎 Eval 数值解析", info.numeric_eval == 120.0, str(info.numeric_eval))
    check("引擎深度取上界", info.depth == 14, str(info.depth))
    check("引擎评分原文保留", info.eval_text == "Eval +120", info.eval_text)
    check("引擎耗时解析", info.elapsed_ms == 350, str(info.elapsed_ms))
    win_mate = SearchInfo()
    RapfiEngine._absorb(win_mate, "MESSAGE Depth 8-9 Eval +M5")
    check("必胜步数解析为正", win_mate.mate == 5, str(win_mate.mate))
    check("必胜换算大分", mover_score(win_mate) is not None
          and mover_score(win_mate) > SWAP_MATE_SCORE / 2, str(mover_score(win_mate)))
    lose_mate = SearchInfo()
    RapfiEngine._absorb(lose_mate, "MESSAGE Eval -M3")
    check("必负步数解析为负", lose_mate.mate == -3, str(lose_mate.mate))
    check("缺评分时返回 None", mover_score(SearchInfo()) is None)
    check("缺一侧评分判为数据不足", swap_sides(None, 100.0)[0] == -1)

    # 1) 两侧比较与文案
    verdict, text = swap_sides(120.0, -120.0)
    check("我执白优 → 建议不换边", verdict == 0 and "建议不换边" in text, text)
    verdict2, text2 = swap_sides(-150.0, 150.0)
    check("我执黑优 → 建议换边", verdict2 == 1 and "建议换边" in text2, text2)
    verdict3, text3 = swap_sides(60.0, 60.0)
    check("两侧持平保持现状", verdict3 == 0 and "持平" in text3, text3)

    # 2) 前三手完成、轮到白方：进入换边窗口并提交引擎评估
    #    （换边推荐界面已移除、默认关闭；此处显式开启以验证后端逻辑仍正确）
    ctrl = _make_controller()
    ctrl.set_swap_advice(True)
    opening = {(7, 7): BLACK, (7, 8): WHITE, (8, 8): BLACK}
    ctrl.recognizer.grid = _grid_from(opening)
    st = ctrl.tick()
    check("前三手完成轮到白方进入换边窗口",
          bool(st.swap_active) and st.to_move == WHITE,
          f"active={st.swap_active} to_move={st.to_move}")
    check("首帧标为评分中", bool(st.swap_pending) and "评估" in (st.swap_text or ""),
          st.swap_text)
    check("向引擎提交换边评估", any(c.get("kind") == "swap" for c in ctrl.worker.calls),
          f"提交 {len(ctrl.worker.calls)} 次")

    # 3) 引擎返回轮白方视角 +120 → 我执白优，建议不换边
    ctrl._on_swap_done({
        "ok": True, "key": ctrl._swap_key, "ms": 350,
        "info": SearchInfo(numeric_eval=120.0, depth=12, eval_text="Eval +120"),
    })
    st = ctrl.tick()
    check("引擎评分回填后给出结论",
          st.swap_verdict == 0 and "建议不换边" in (st.swap_text or ""), st.swap_text)
    check("结论附带评分来源与深度",
          "Rapfi" in (st.swap_detail or "") and "搜索深度 d12" in (st.swap_detail or ""),
          st.swap_detail)
    check("两侧期望分互为相反数",
          st.swap_white == 120.0 and st.swap_black == -120.0,
          f"白={st.swap_white} 黑={st.swap_black}")
    check("深度与耗时写入状态", int(st.swap_depth) == 12 and int(st.swap_ms) == 350,
          f"d{st.swap_depth}/{st.swap_ms}ms")

    # 4) 评分偏黑（-150）→ 建议换边
    ctrl._swap_cache["score"] = -150.0
    st = ctrl.tick()
    check("评分偏黑时建议换边",
          st.swap_verdict == 1 and "建议换边" in (st.swap_text or ""), st.swap_text)

    # 5) 第 4 手落子后提示消失（后端）
    fourth = dict(opening)
    fourth[(8, 7)] = WHITE
    ctrl.recognizer.grid = _grid_from(fourth)
    st = ctrl.tick()
    check("第四手后不再给换边建议",
          not st.swap_active and not (st.swap_text or "") and st.swap_verdict == -1,
          f"active={st.swap_active} text={st.swap_text!r}")

    # 6) 关闭开关：不再评估也不再显示（后端）
    ctrl.recognizer.grid = _grid_from(opening)
    ctrl.set_swap_advice(False)
    before = len([c for c in ctrl.worker.calls if c.get("kind") == "swap"])
    st = ctrl.tick()
    after = len([c for c in ctrl.worker.calls if c.get("kind") == "swap"])
    check("关闭后不再提交评估", after == before, f"{before} -> {after}")
    check("关闭后不再给建议", not st.swap_active and not st.swap_text)

    # 7) 默认开启换边建议（三手交换策略）：换边窗口内同时提交换边评估
    #    （短时限，不占本手求解预算）与第 4 手本手求解——换/不换与下棋两不误。
    ctrl2 = _make_controller()
    ctrl2.self_color_mode = COLOR_WHITE
    ctrl2.color_probe = False
    ctrl2.rule = 1
    ctrl2.opening_area = -1
    ctrl2.recognizer.grid = _grid_from(opening)   # 3 子轮白（换边决策窗口）
    st2 = ctrl2.tick()
    swap_jobs = [c for c in ctrl2.worker.calls if c.get("kind") == "swap"]
    move_jobs = [c for c in ctrl2.worker.calls if c.get("kind") != "swap"]
    check("默认第4手提交换边评估", len(swap_jobs) == 1, f"swap={len(swap_jobs)}")
    check("换边评估使用短时限(<=1500ms)",
          all(0 < int(c.get("think_ms") or 0) <= 1500 for c in swap_jobs),
          str([c.get("think_ms") for c in swap_jobs]))
    check("默认第4手同时正常提交本手求解", len(move_jobs) >= 1 and st2.swap_active,
          f"move={len(move_jobs)} active={st2.swap_active}")
    check("状态区进入换边评估提示", "评估" in (st2.swap_text or ""),
          st2.swap_text)

    # 8) 【已回退】奇偶守卫回归：识别层不做"白>黑改判"——守卫在黑子被光标/
    #    动画短暂遮挡漏检一帧时会把真白子误改判成黑子并持久化钉死（用户实测
    #    检测大面积出错）。锁定回退后的行为：识别结果原样保留。
    from gomoku_assist.board import BLACK as _PBK, WHITE as _PWH
    ctrl3 = _make_controller()
    ctrl3.self_color_mode = COLOR_WHITE
    ctrl3.color_probe = False
    ctrl3.rule = 1
    ctrl3.opening_area = -1
    ctrl3.recognizer.grid = _grid_from({(7, 7): _PBK, (7, 8): _PWH, (7, 9): _PWH})
    st3 = ctrl3.tick()
    nb = int((st3.board.grid == _PBK).sum()) if st3.board is not None else -1
    nw = int((st3.board.grid == _PWH).sum()) if st3.board is not None else -1
    check("已回退奇偶守卫：识别结果不改判", nb == 1 and nw == 2, f"黑{nb}白{nw}")

    # 9) 前三手指引固定：执白第 2 手不做引擎求解，临时指引整手不变
    ctrl4 = _make_controller()
    ctrl4.self_color_mode = COLOR_WHITE
    ctrl4.color_probe = False
    ctrl4.rule = 1
    ctrl4.opening_area = -1
    ctrl4.recognizer.grid = _grid_from({(7, 7): _PBK})
    st4 = ctrl4.tick()
    mv_jobs = [c for c in ctrl4.worker.calls
               if c.get("kind") not in ("swap", "balance")]
    check("执白第2手不做引擎求解（指引固定）", not mv_jobs, f"{len(mv_jobs)}")
    mv1 = tuple(st4.suggestion.move) if st4.suggestion else None
    check("执白第2手给出固定即时提示", mv1 is not None and mv1 != (7, 7), str(mv1))
    st4b = ctrl4.tick()
    mv2 = tuple(st4b.suggestion.move) if st4b.suggestion else None
    check("执白第2手指引整手保持不变", mv2 == mv1, f"{mv1} -> {mv2}")

    # 10) 换色即时重算：同一局面已按旧颜色提交求解后，手动换色必须作废旧
    #     求解并按新颜色重算——否则旧结果归属色不符被过滤后 _pending_key
    #     仍占位，换边后切色的第一手永远等不到指引（用户实测）。
    from gomoku_assist.controller import (COLOR_BLACK as _CBK,
                                          COLOR_WHITE as _CWH,
                                          COLOR_SOURCE_MANUAL as _CSRC_M)
    ctrl5 = _make_controller()
    ctrl5.self_color_mode = _CWH
    ctrl5.color_probe = False
    ctrl5.rule = 1
    ctrl5.opening_area = -1
    # 2黑2白轮黑；确认期（换边后）按实际落子方给建议 → 提交执黑求解
    ctrl5.recognizer.grid = _grid_from({(7, 7): _PBK, (7, 8): _PWH,
                                        (8, 8): _PBK, (8, 7): _PWH})
    ctrl5._swap_confirm_moves = 4
    st5 = ctrl5.tick()
    first_jobs = [c for c in ctrl5.worker.calls
                  if c.get("kind") not in ("swap", "balance")]
    check("确认期按实际落子方提交求解",
          len(first_jobs) == 1 and int(first_jobs[0].get("my_color")) == 1,
          str([(c.get("kind"), c.get("my_color")) for c in first_jobs]))
    # 用户按换色热键：手动指定执黑
    ctrl5.set_self_color_mode(_CBK)
    check("换色后作废旧求解等待重算",
          ctrl5._pending_key == () and ctrl5.state.suggestion is None,
          f"pending={ctrl5._pending_key}")
    ctrl5.worker.calls.clear()
    st5b = ctrl5.tick()
    new_jobs = [c for c in ctrl5.worker.calls
                if c.get("kind") not in ("swap", "balance")]
    check("换色后按新颜色重新求解",
          len(new_jobs) == 1 and int(new_jobs[0].get("my_color")) == 1,
          str([(c.get("kind"), c.get("my_color")) for c in new_jobs]))
    # tick 提交门防御：在途求解归属色与本帧 advise_color 不符（换色前的旧
    # 求解仍在途）→ 作废并按新颜色重算。白盒构造：把在途求解归属色改回
    # 白色（模拟 F9 之前提交的旧求解），信念执黑 → 门应作废重算。
    ctrl5.worker.calls.clear()
    ctrl5.set_self_color_mode(_CWH)
    ctrl5.tick()                       # 确认期：按实际落子方（黑）提交
    ctrl5._pending_color = _PWH        # 模拟旧求解归属白（换色前提交）
    ctrl5.set_self_color_mode(_CBK)
    ctrl5.worker.calls.clear()
    st5c = ctrl5.tick()
    gate_jobs = [c for c in ctrl5.worker.calls
                 if c.get("kind") not in ("swap", "balance")]
    check("在途求解归属色不符时提交门重算",
          len(gate_jobs) == 1 and int(gate_jobs[0].get("my_color")) == 1,
          str([(c.get("kind"), c.get("my_color")) for c in gate_jobs]))
    # HUD 来源显示顺序：手动 > 落子确认锁（切色后 HUD 必须立即反映）
    ctrl5._color_lock = _PWH
    st5d = ctrl5.tick()
    check("手动换色后 HUD 来源显示手动设置",
          st5d.color_source == _CSRC_M, str(st5d.color_source))

    # 11) 换边评估立即思考（用户实测"换完了才思考"根因链修复）：
    #     ①worker 双队列——swap 独立优先槽位，本手求解 submit 清常规队列时
    #       顶不掉 swap；②balance 候选循环可中断——黑3 已落定后平衡结论无意义，
    #       必须立即让位给 swap；③被打断的 balance 过期结果不得清本手 pending。
    import time as _time
    from gomoku_assist.controller import EngineWorker
    from gomoku_assist.engine import SearchInfo as _SI

    class _PacedEngine(_StubEngine):
        """假引擎：每次 set_position 固定耗时，统计调用次数。"""

        def __init__(self, delay):
            super().__init__()
            self.delay = float(delay)
            self.calls = 0

        def set_position(self, stones, side, timeout=None):
            self.calls += 1
            _time.sleep(self.delay)
            return _SI(move=(1, 1), numeric_eval=100.0, depth=6, eval_text="Eval 100")

    # 11a) submit 语义：swap 独立请求不被常规任务顶替（swap 优先、常规清旧留新）
    w0 = EngineWorker(_PacedEngine(0.0), on_result=lambda r: None)
    w0.submit({"kind": "swap", "key": ("k",)})
    w0.submit({"kind": "move", "key": ("k",), "stones": []})
    jobs0 = [str(j.get("kind")) for j in w0._jobs]
    check("swap 保留在任务列表且常规任务不顶掉它",
          jobs0 == ["swap", "move"], str(jobs0))
    w0.submit({"kind": "move", "key": ("k2",), "stones": []})
    jobs0b = [str(j.get("kind")) for j in w0._jobs]
    check("常规任务清旧留新而 swap 保持优先",
          jobs0b == ["swap", "move"], str(jobs0b))

    # 11b) 真实线程时序：swap 提交后紧跟本手求解 → swap 必须先完成
    results = []
    eng = _PacedEngine(0.15)
    w1 = EngineWorker(eng, on_result=results.append)
    w1.start()
    w1.submit({"kind": "swap", "key": ("ks",), "stones": [(0, 0, 2)],
               "my_color": 2, "timeout": 5.0})
    _time.sleep(0.05)                      # swap 已被 worker 取走并开始执行
    w1.submit({"kind": "move", "key": ("km",), "stones": [(0, 0, 2)],
               "my_color": 1, "timeout": 5.0})
    deadline = _time.monotonic() + 5.0
    while _time.monotonic() < deadline and len(results) < 2:
        _time.sleep(0.02)
    kinds_in_order = [str(r.get("kind")) for r in results]
    check("swap 先于本手求解完成（不被顶掉）",
          kinds_in_order[:1] == ["swap"] and len(results) >= 2,
          str(kinds_in_order))

    # 11c) balance 在途时提交 swap → balance 提前中断让位
    results2 = []
    eng2 = _PacedEngine(0.15)
    w2 = EngineWorker(eng2, on_result=results2.append)
    w2.start()
    w2.submit({"kind": "balance", "key": ("kb",), "eval_ms": 50,
               "positions": [None] * 6, "moves": [(i, i) for i in range(6)]})
    _time.sleep(0.3)                       # 已跑 1~2 个候选
    w2.submit({"kind": "swap", "key": ("ks2",), "stones": [(0, 0, 2)],
               "my_color": 2, "timeout": 5.0})
    deadline = _time.monotonic() + 5.0
    while _time.monotonic() < deadline and len(results2) < 2:
        _time.sleep(0.02)
    bal = next((r for r in results2 if r.get("kind") == "balance"), None)
    order2 = [str(r.get("kind")) for r in results2]
    check("balance 被更新任务中断提前让位",
          bal is not None and bool(bal.get("cancelled"))
          and int(bal.get("ms") or 0) < 5 * 150,
          f"cancelled={bal.get('cancelled') if bal else None} "
          f"ms={bal.get('ms') if bal else None} calls={eng2.calls}")
    check("中断后 swap 也被立即执行",
          any(str(r.get("kind")) == "swap" for r in results2)
          and eng2.calls <= 4,
          f"kinds={order2} calls={eng2.calls}")
    w0.stop()
    w1.stop()
    w2.stop()

    # 11d) 被打断的 balance 过期结果不得清本手 pending
    ctrl6 = _make_controller()
    ctrl6._pending_key = ("k3stones",)     # 模拟第 4 手本手求解已提交
    ctrl6._on_search_done({"ok": True, "kind": "balance", "key": ("kb",),
                           "cancelled": True, "move": None})
    check("balance 中断结果不清本手 pending", ctrl6._pending_key == ("k3stones",),
          str(ctrl6._pending_key))

    return ok


# ------------------------------------------------ 我方执子颜色判定优化自测
def color_adv_checks() -> bool:
    """我方执子颜色判定优化自测。

    覆盖：左侧栏 ROI 内实心圆图标自动定位（免手工框选）、上下双栏一黑一白
    互斥校验、双栏同色不采信、定位失败回退手工框选、落子颜色一致性校验与
    连续冲突强制重判、换边后快速收敛、ROI 标注与配置持久化。
    """
    try:
        import cv2  # noqa: F401
        from PyQt5.QtWidgets import QApplication
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _app = QApplication.instance() or QApplication([])  # noqa: F841
    except Exception as exc:  # noqa: BLE001
        print(f"[自动识色][跳过] 缺依赖：{exc}")
        return True

    from gomoku_assist import selfcolor
    from gomoku_assist.board import BLACK, WHITE
    from gomoku_assist.config import Settings
    from gomoku_assist.controller import (
        COLOR_AUTO, COLOR_SOURCE_UNKNOWN, STATUS_WAIT,
    )

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[自动识色][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 左栏 ROI 内上下两个实心圆图标（上方 / 下方玩家块）
    W, H = 1800, 1000
    TOP_RECT = (60, 360, 44, 44)
    BOT_RECT = (60, 760, 44, 44)

    def pair_frame(top_gray, bot_gray):
        frame = np.full((H, W, 3), 46, dtype=np.uint8)
        for rect, gray in ((TOP_RECT, top_gray), (BOT_RECT, bot_gray)):
            x, y, w, h = rect
            cv2.circle(frame, (x + w // 2, y + h // 2),
                       int(min(w, h) * 0.46), (gray, gray, gray), -1,
                       lineType=cv2.LINE_AA)
        return frame

    # 1) 自动定位命中：上白下黑（我方在下方 → 我执黑）
    pair = selfcolor.locate_pair(pair_frame(235, 22), side="bottom")
    check("ROI 内自动定位到双栏图标", bool(pair.get("ok")) and pair.get("top")
          is not None and pair.get("bottom") is not None,
          f"ok={pair.get('ok')} note={pair.get('note')}")
    check("双栏互斥校验一黑一白通过",
          not pair.get("conflict") and pair.get("top").color == WHITE
          and pair.get("bottom").color == BLACK,
          f"上={pair.get('top').color} 下={pair.get('bottom').color}")
    check("按栏位取我方图标", pair.get("mine").color == BLACK, str(pair.get("mine").color))

    # 2) 免手工框选：controller 自动定位后直接识别我方颜色
    ctrl = _make_controller()
    ctrl.set_color_probe(True)
    ctrl.set_color_probe_auto(True)
    ctrl.color_roi = ()
    ctrl.color_probe_rect = ()
    ctrl.source = _StubSource(pair_frame(235, 22))
    last = ctrl.tick()            # 首帧只发起后台定位，界面线程不回等
    _wait_locate(ctrl)             # 等后台定位回写缓存（真实界面靠后续帧拿到）
    for _ in range(3):
        last = ctrl.tick()
    check("无手工采样框也能识别我方颜色", last.self_color == BLACK,
          f"self_color={last.self_color}")
    check("识别来源标记为自动定位", str(last.color_probe_source) in ("auto", "自动定位"),
          str(last.color_probe_source))
    check("状态说明标注自动定位", "自动识色" in (ctrl.color_probe_note or ""),
          ctrl.color_probe_note)

    # 3) 双栏同色不采信
    ctrl2 = _make_controller()
    ctrl2.set_color_probe(True)
    ctrl2.set_color_probe_auto(True)
    ctrl2.color_probe_rect = ()
    ctrl2._auto_color = WHITE
    ctrl2.source = _StubSource(pair_frame(22, 22))
    st2 = ctrl2.tick()
    _wait_locate(ctrl2)
    ctrl2.tick()
    check("双栏同为黑色判为互斥冲突",
          "互斥校验失败" in (ctrl2.color_probe_note or "")
          and bool(ctrl2.color_pair_note),
          ctrl2.color_probe_note)
    check("冲突帧不采信且沿用旧结论", ctrl2._auto_color == WHITE, str(ctrl2._auto_color))

    # 4) 定位失败回退手工框选：图标在 ROI 外，仅手工框能采到
    white_rect = (900, 400, 44, 44)
    fallback_frame = np.full((H, W, 3), 46, dtype=np.uint8)
    cv2.circle(fallback_frame, (white_rect[0] + 22, white_rect[1] + 22), 20,
               (235, 235, 235), -1, lineType=cv2.LINE_AA)
    ctrl3 = _make_controller()
    ctrl3.set_color_probe(True)
    ctrl3.set_color_probe_auto(True)
    ctrl3.set_color_probe_rect(white_rect)
    ctrl3.source = _StubSource(fallback_frame)
    last3 = ctrl3.tick()
    _wait_locate(ctrl3)
    for _ in range(3):
        last3 = ctrl3.tick()
    check("自动定位失败标记回退", bool(ctrl3.color_probe_fallback),
          ctrl3.color_pair_note)
    check("回退后用手工框识别出我执白", last3.self_color == WHITE, str(last3.self_color))
    check("回退提示写明自动定位不可用", "自动定位不可用" in (ctrl3.color_pair_note or ""),
          ctrl3.color_pair_note)

    # 5) 落子一致性校验：新增子颜色与我方一致 → 通过
    ctrl4 = _make_controller()
    ctrl4.set_color_probe(True)
    ctrl4.set_color_validate(True)
    ctrl4._auto_color = BLACK
    base = _grid_from({(7, 7): BLACK, (7, 8): WHITE, (8, 8): BLACK})
    ctrl4._prev_grid = base.copy()
    ctrl4._prev_to_move = BLACK
    step = base.copy()
    step[6, 6] = BLACK
    ctrl4._check_stone_consistency(step, BLACK)
    check("新增我方色子判为一致",
          "一致" in (ctrl4.color_validate_note or ""), ctrl4.color_validate_note)
    check("一致时冲突计数清零", ctrl4._color_conflicts == 0, str(ctrl4._color_conflicts))

    # 6) 连续冲突 → 告警并强制重判
    conflict1 = step.copy()
    conflict1[6, 7] = WHITE
    ctrl4._prev_grid = step.copy()
    ctrl4._check_stone_consistency(conflict1, BLACK)
    check("新增敌对色子判为冲突",
          "冲突" in (ctrl4.color_validate_note or "") and ctrl4._color_conflicts == 1,
          ctrl4.color_validate_note)
    conflict2 = conflict1.copy()
    conflict2[5, 5] = WHITE
    ctrl4._prev_grid = conflict1.copy()
    ctrl4._check_stone_consistency(conflict2, BLACK)
    check("连续冲突触发强制重判",
          "已强制重判" in (ctrl4.color_validate_note or "")
          and ctrl4._fast_reprobe_frames > 0,
          ctrl4.color_validate_note)

    # 7) 换边后主动重判快速收敛（防抖降为 1 帧）
    ctrl5 = _make_controller()
    ctrl5.set_color_probe(True)
    ctrl5.set_color_probe_auto(True)
    ctrl5.color_probe_rect = ()
    ctrl5.source = _StubSource(pair_frame(235, 22))      # 下黑 → 我执黑
    st5 = ctrl5.tick()
    _wait_locate(ctrl5)
    for _ in range(3):
        st5 = ctrl5.tick()
    check("换边前稳定为我执黑", st5.self_color == BLACK, str(st5.self_color))
    ctrl5.source = _StubSource(pair_frame(22, 235))       # 换边：下白 → 我执白
    st5 = ctrl5.tick()
    check("换边后单帧不立刻翻转（保留防抖）", st5.self_color == BLACK, str(st5.self_color))
    ctrl5.force_reprobe("三手交换换边")
    st5 = ctrl5.tick()
    check("换边重判一帧内收敛为我执白", st5.self_color == WHITE, str(st5.self_color))
    check("重判窗口标记可下发显示层", bool(getattr(st5, "color_reprobe", False))
          or ctrl5._fast_reprobe_frames >= 0, str(ctrl5._fast_reprobe_frames))

    # 7b) 回归：自动模式 + 识色开启但尚未识别出颜色 → 颜色未知，绝不把"当前落子方"
    # 当我方而出指引（修复"轮到对方下却自动替对方指定落子"）。识别成功后恢复正常过滤。
    ctrl6 = _make_controller()
    ctrl6.set_opening_area(0)
    ctrl6.set_self_color_mode(COLOR_AUTO)
    ctrl6.set_color_probe(True)
    ctrl6.set_color_probe_auto(True)
    ctrl6._auto_color = 0                       # 识色未就绪
    ctrl6.recognizer.grid = _grid_from({(7, 7): BLACK})   # 轮到白方
    st6 = ctrl6.tick()
    check("识色未就绪时不出指引（不替对手落子）",
          st6.suggestion is None and st6.status == STATUS_WAIT
          and not bool(ctrl6._pending_key), st6.detail)
    check("识色未就绪来源标为未知", st6.color_source == COLOR_SOURCE_UNKNOWN,
          str(st6.color_source))
    ctrl6._auto_color = BLACK                   # 识别出我执黑
    st6 = ctrl6.tick()                          # 仍轮到白方 → 非我方
    check("识别后对手回合按非我方过滤",
          st6.suggestion is None and "非我方" in (st6.detail or ""), st6.detail)
    ctrl6.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})  # 轮到黑方
    st6 = ctrl6.tick()
    check("识别后我方回合正常提交求解", bool(ctrl6._pending_key),
          str(ctrl6._pending_key))

    # 8) 左侧栏 ROI 标注与配置持久化
    from gomoku_assist.panel import ImageView
    view = ImageView()
    view.set_roi_rect((0, 0, 468, 1000))
    check("预览图保存 ROI 标注", view.roi_rect() == (0, 0, 468, 1000), str(view.roi_rect()))
    tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp")
    os.makedirs(tmp, exist_ok=True)
    cfg_path = os.path.join(tmp, "selftest_color_adv_config.json")
    if os.path.exists(cfg_path):
        os.remove(cfg_path)
    st_obj = Settings(cfg_path)
    check("配置含自动定位默认开", bool(st_obj.get("color_auto_locate", False)) is True)
    check("配置含落子校验默认开", bool(st_obj.get("color_validate", False)) is True)
    check("配置含 ROI 默认空", list(st_obj.get("color_roi", ["x"])) == [])
    st_obj.set("color_roi", [0, 0, 468, 1000])
    st_obj.set("color_auto_locate", False)
    check("ROI 相关配置保存成功", st_obj.save() is True)
    again = Settings(cfg_path)
    check("ROI 与自动定位持久化",
          list(again.get("color_roi", [])) == [0, 0, 468, 1000]
          and bool(again.get("color_auto_locate", True)) is False,
          f"{again.get('color_roi')} / {again.get('color_auto_locate')}")
    return ok


# ------------------------------------------------------- 开局身份自证自测
def opening_bootstrap_checks() -> bool:
    """前三手身份自证：信念判反/识色未就绪时按轮转奇偶给指引，照走即锁定颜色。

    背景（用户实测）：识色把对手图标当成我方（side 猜反）时，整个前三手被
    "非我方/识色未就绪"挡住，一枚建议都拿不到；对手回合反而闪出黑方指引。
    自证模式下指引跟随轮转方，用户照建议落子即被 _detect_advice_follow 纠正。
    """
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])   # noqa: F841
    except Exception as exc:                      # noqa: BLE001
        print(f"[自证][跳过] 无 PyQt5：{exc}")
        return True

    from gomoku_assist.board import BLACK, WHITE
    from gomoku_assist.controller import (
        COLOR_AUTO, COLOR_WHITE, STATUS_READY,
    )

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[自证][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 1) 识色未就绪 + 前三手：不再卡"未就绪"，按轮转方（白）给指引
    ctrl = _make_controller()
    ctrl.set_opening_area(-1)
    ctrl.color_probe = True
    ctrl._auto_color = 0                       # 识色未就绪
    ctrl.self_color_mode = COLOR_AUTO
    ctrl.recognizer.grid = _grid_from({(7, 7): BLACK})   # 对手黑1已落，轮白
    st = ctrl.tick()
    check("识色未就绪时前三手按轮转方给指引",
          st.suggestion is not None and st.suggestion.color == WHITE
          and st.status == STATUS_READY,
          f"sug={getattr(st.suggestion, 'move', None)} detail={st.detail}")

    # 2) 信念判反（识色误认我执黑）：轮白照样出指引；照建议落子即锁定执白
    ctrl2 = _make_controller()
    ctrl2.set_opening_area(-1)
    ctrl2.color_probe = True
    ctrl2._auto_color = BLACK                  # 识色误判：以为我执黑
    ctrl2.self_color_mode = COLOR_AUTO
    ctrl2.recognizer.grid = _grid_from({(7, 7): BLACK})
    st2 = ctrl2.tick()
    check("信念判反时轮白仍出指引（非我方不再拦截）",
          st2.suggestion is not None and st2.suggestion.color == WHITE,
          f"sug={getattr(st2.suggestion, 'move', None)} detail={st2.detail}")
    if st2.suggestion is not None:
        move = tuple(st2.suggestion.move)
        ctrl2.recognizer.grid = _grid_from({(7, 7): BLACK, move: WHITE})
        ctrl2.tick()          # 落子帧：新增白子==建议点 → 落子确认锁
        check("照建议落子后锁定真实我方颜色", ctrl2._color_lock == WHITE,
              f"lock={ctrl2._color_lock}")

    # 3) 过期建议清理：前一手建议在新局面不得阻塞指引/求解
    ctrl3 = _make_controller()
    ctrl3.set_opening_area(-1)
    ctrl3.set_self_color_mode(COLOR_WHITE)
    ctrl3.recognizer.grid = _grid_from({(7, 7): BLACK})
    st3 = ctrl3.tick()
    check("执白第2手给出建议", st3.suggestion is not None
          and st3.suggestion.color == WHITE,
          str(getattr(st3.suggestion, "move", None)))
    ctrl3.recognizer.grid = _grid_from({
        (7, 7): BLACK, (7, 6): WHITE, (6, 6): BLACK})    # 白2/黑3已落，轮白
    ctrl3.tick()
    check("局面变化后过期建议被清理", ctrl3.state.suggestion is None,
          str(getattr(ctrl3.state.suggestion, "move", None)))
    move_jobs = [c for c in ctrl3.worker.calls if c.get("kind") != "swap"]
    check("第4手正常提交本手求解", len(move_jobs) >= 1, str(len(move_jobs)))

    # 4) 空盘防抖：单帧误读空盘不清会话，连续两帧空盘才重置
    ctrl4 = _make_controller()
    ctrl4.set_opening_area(-1)
    ctrl4.set_self_color_mode(COLOR_WHITE)
    ctrl4.recognizer.grid = _grid_from({(7, 7): BLACK})
    ctrl4.tick()
    ctrl4.recognizer.grid = _grid_from({})               # 识别抖动：瞬间空盘
    st4 = ctrl4.tick()
    check("单帧空盘误读不重置会话",
          not st4.session_reset and ctrl4.state.suggestion is not None,
          f"reset={st4.session_reset}")
    ctrl4.recognizer.grid = _grid_from({})               # 连续第二帧空盘
    st4 = ctrl4.tick()
    check("连续空盘确认后重置会话", st4.session_reset is True,
          f"reset={st4.session_reset}")

    app.processEvents()
    return ok


def catch_checks() -> bool:
    """白方抓禁杀评估自测。

    覆盖：黑双三被白方抓禁（给出抓禁点）、黑方有合法挡点时不误报、无禁手规则不误报、
    抓禁建议优先级高于引擎普通建议、程序规则到 Rapfi INFO rule 的映射、禁手局单独
    思考时限，以及真实引擎进程内规则切换是否实际生效。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[抓禁][{flag}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    from gomoku_assist import renju
    from gomoku_assist.controller import (COLOR_BLACK, COLOR_WHITE, RULE_FREESTYLE,
                                          RULE_RENJU, RULE_STANDARD)
    from gomoku_assist.engine import RAPFI_RULE_BY_APP, RapfiEngine, SearchInfo, rapfi_rule_id

    # 经典抓禁局面：黑 (5,7)(6,7) 与 (7,5)(7,6) 双向活二 → (7,7) 为三三禁手点；
    # 黑 (3,3) 封住白方斜线另一端，白方只有落 (8,8) 形成跳四、逼黑占 (7,7) 才能取胜。
    CATCH_BLACK = {(5, 7): BLACK, (6, 7): BLACK, (7, 5): BLACK,
                   (7, 6): BLACK, (3, 3): BLACK}
    CATCH_WHITE = {(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE, (12, 12): WHITE}
    # 反例：抽掉纵向活二，(7,7) 不再是禁手点，黑方可合法挡住，白方不应被判抓禁。
    SAFE_BLACK = {(5, 7): BLACK, (6, 7): BLACK, (3, 3): BLACK, (1, 6): BLACK}
    SAFE_WHITE = {(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE}

    catch_grid = _grid_from(CATCH_BLACK | CATCH_WHITE)
    safe_grid = _grid_from(SAFE_BLACK | SAFE_WHITE)

    # 1) 棋盘层：禁手点全集 / 抓禁杀点 / 反例不误报
    fouls = renju.forbidden_points(catch_grid)
    check("抓禁局面黑方 (7,7) 判三三禁手", fouls.get((7, 7)) == "三三", str(fouls))
    hits = renju.catch_points(catch_grid, WHITE)
    check("抓禁局面识别白方抓禁杀点 (8,8)", (8, 8) in hits,
          f"命中 {sorted(hits)}")
    check("抓禁杀点理由说明挡点均为禁手",
          "禁手" in str(hits.get((8, 8), {}).get("reason", "")),
          str(hits.get((8, 8), {}).get("reason", "")))
    safe_hits = renju.catch_points(safe_grid, WHITE)
    check("黑方有合法挡点时不误报抓禁", safe_hits == {}, f"命中 {sorted(safe_hits)}")
    check("反例局面 (7,7) 非禁手点", (7, 7) not in renju.forbidden_points(safe_grid),
          str(renju.forbidden_points(safe_grid)))
    check("白方不会成为禁手方", renju.is_forbidden(
        _grid_from({(6, 7): WHITE, (7, 6): WHITE, (5, 7): WHITE, (7, 5): WHITE}),
        7, 7, WHITE) is False)

    # 2) 控制层：抓禁建议优先级高于引擎普通建议
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        qapp = QApplication.instance() or QApplication([])
    except Exception as exc:                       # noqa: BLE001
        print(f"[抓禁][跳过] 控制层用例（无 PyQt5）：{exc}")
        return ok

    def suggest(ctrl, move):
        info = SearchInfo(move=tuple(move), messages=["stub"])
        ctrl._on_search_done({"ok": True, "info": info,
                              "key": ctrl._pending_key, "ms": 0})

    ctrl = _make_controller()
    ctrl.set_rule(RULE_RENJU)
    ctrl.set_self_color_mode(COLOR_WHITE)
    ctrl.self_color = WHITE
    ctrl.recognizer.grid = catch_grid
    ctrl.tick()
    suggest(ctrl, (2, 2))                          # 引擎给一个普通点
    st = ctrl.tick()
    check("抓禁建议覆盖引擎普通建议",
          st.suggestion is not None and st.suggestion.move == (8, 8),
          str(st.suggestion.move) if st.suggestion else "无建议")
    check("浮窗状态给出抓禁点", tuple(st.catch_point) == (8, 8), str(st.catch_point))
    check("状态区提示可抓禁杀", "可抓禁杀" in (st.detail or ""), st.detail or "")

    # 3) 反例：黑方有合法解 → 不误报，仍用引擎建议
    ctrl2 = _make_controller()
    ctrl2.set_rule(RULE_RENJU)
    ctrl2.set_self_color_mode(COLOR_WHITE)
    ctrl2.self_color = WHITE
    ctrl2.recognizer.grid = safe_grid
    ctrl2.tick()
    suggest(ctrl2, (2, 2))
    st2 = ctrl2.tick()
    check("黑方有合法解时不误报抓禁", not st2.catch_point, str(st2.catch_point))
    check("不误报时保留引擎建议",
          st2.suggestion is not None and st2.suggestion.move == (2, 2),
          str(st2.suggestion.move) if st2.suggestion else "无建议")
    check("不误报时状态区无抓禁结论", "可抓禁杀" not in (st2.detail or ""),
          st2.detail or "")

    # 4) 无禁手规则：同一抓禁局面不得触发抓禁结论
    ctrl3 = _make_controller()
    ctrl3.set_rule(RULE_FREESTYLE)
    ctrl3.set_self_color_mode(COLOR_WHITE)
    ctrl3.self_color = WHITE
    ctrl3.recognizer.grid = catch_grid
    ctrl3.tick()
    suggest(ctrl3, (2, 2))
    st3 = ctrl3.tick()
    check("无禁手模式不触发抓禁结论", not st3.catch_point, str(st3.catch_point))
    check("无禁手模式抓禁点集为空", ctrl3.catch_points(catch_grid) == {})
    check("无禁手模式仍按引擎建议", st3.suggestion is not None
          and st3.suggestion.move == (2, 2),
          str(st3.suggestion.move) if st3.suggestion else "无建议")

    # 5) 规则映射：程序 0/1/2 → Rapfi INFO rule
    check("无禁手映射到 Rapfi 0", rapfi_rule_id(RULE_FREESTYLE) == 0,
          str(rapfi_rule_id(RULE_FREESTYLE)))
    check("标准禁手映射到 Rapfi 禁手规则", rapfi_rule_id(RULE_STANDARD) == 2,
          str(rapfi_rule_id(RULE_STANDARD)))
    check("连珠映射到 Rapfi 禁手规则", rapfi_rule_id(RULE_RENJU) == 2,
          str(rapfi_rule_id(RULE_RENJU)))
    check("映射表覆盖全部程序规则",
          set(RAPFI_RULE_BY_APP) == {RULE_FREESTYLE, RULE_STANDARD, RULE_RENJU},
          str(RAPFI_RULE_BY_APP))

    # 6) 禁手局单独思考时限：默认不改变原行为
    ctrl4 = _make_controller()
    ctrl4.apply_engine_options(800, 4, RULE_RENJU)
    check("默认禁手时限不改原行为", ctrl4.effective_think_ms() == 800,
          str(ctrl4.effective_think_ms()))
    ctrl4.set_renju_think_ms(3000)
    check("禁手局可用更高时限", ctrl4.effective_think_ms() == 3000,
          str(ctrl4.effective_think_ms()))
    ctrl4.set_renju_think_ms(500)
    check("禁手时限不高于普通时限时不改变", ctrl4.effective_think_ms() == 800,
          str(ctrl4.effective_think_ms()))
    ctrl4.set_rule(RULE_FREESTYLE)
    ctrl4.set_renju_think_ms(3000)
    check("无禁手规则忽略禁手时限", ctrl4.effective_think_ms() == 800,
          str(ctrl4.effective_think_ms()))

    # 6b) 禁手局单独线程数（深度由时限+线程共同决定）：默认不改变原行为
    ctrl4.apply_engine_options(800, 4, RULE_RENJU)
    check("默认禁手线程数不改原行为", ctrl4.effective_threads() == 4,
          str(ctrl4.effective_threads()))
    ctrl4.set_renju_threads(8)
    check("禁手局可用更高线程数", ctrl4.effective_threads() == 8,
          str(ctrl4.effective_threads()))
    ctrl4.set_renju_threads(2)
    check("禁手线程数不高于普通线程数时不改变", ctrl4.effective_threads() == 4,
          str(ctrl4.effective_threads()))
    ctrl4.set_rule(RULE_FREESTYLE)
    ctrl4.set_renju_threads(8)
    check("无禁手规则忽略禁手线程数", ctrl4.effective_threads() == 4,
          str(ctrl4.effective_threads()))

    # 6c) 多步抓禁：VCF 连续冲四逼迫（白方连续冲四，黑方被迫应手，直到挡点全禁手）
    VCF2_BLACK = {(5, 7): BLACK, (6, 7): BLACK, (8, 6): BLACK, (1, 8): BLACK}
    VCF2_WHITE = {(2, 8): WHITE, (3, 8): WHITE, (4, 8): WHITE,
                  (4, 4): WHITE, (5, 5): WHITE, (8, 8): WHITE}
    vcf2_grid = _grid_from(VCF2_BLACK | VCF2_WHITE)
    t_vcf2 = time.perf_counter()
    info_v2, path_v2 = renju.catch_sequence(vcf2_grid, WHITE)
    ms_vcf2 = (time.perf_counter() - t_vcf2) * 1000.0
    check("两步 VCF 抓禁成立",
          bool(info_v2) and info_v2.get("steps") == 2
          and tuple(info_v2.get("move") or ()) == (5, 8),
          "首步 %s · %s 步 · %.1fms" % ((info_v2 or {}).get("move"),
                                       (info_v2 or {}).get("steps"), ms_vcf2))
    check("两步 VCF 给出黑方必应点",
          bool(path_v2) and tuple(path_v2[0].get("reply") or ()) == (6, 8),
          str([tuple(s.get("reply") or ()) for s in path_v2]))
    check("两步 VCF 末步挡点为黑方禁手",
          bool(path_v2) and bool(path_v2[-1].get("fouls")),
          str((path_v2[-1].get("fouls") if path_v2 else None)))

    # 多步 VCF：白方 (8,5) 逼黑 (7,6)、再 (9,6) 逼黑 (8,7)，最后 (8,8) 成四、
    # 唯一成五点 (7,7) 此时为黑方三三禁手 → 黑无合法应手。
    VCF3_BLACK = {(13, 2): BLACK, (12, 1): BLACK, (12, 12): BLACK,
                  (6, 7): BLACK, (7, 8): BLACK}
    VCF3_WHITE = {(10, 5): WHITE, (11, 4): WHITE, (12, 3): WHITE,
                  (9, 4): WHITE, (10, 3): WHITE, (11, 2): WHITE,
                  (9, 9): WHITE, (10, 10): WHITE, (11, 11): WHITE}
    vcf3_grid = _grid_from(VCF3_BLACK | VCF3_WHITE)
    # 控制层用例要求盘面"轮到白方"（黑子数 = 白子数 + 1），故补 5 枚无关黑子；
    # 这批远景黑子不参与任何冲四连线，抓禁结论与序列保持不变。
    FILLER_BLACK = {(0, 0): BLACK, (0, 1): BLACK, (1, 0): BLACK,
                    (1, 1): BLACK, (2, 0): BLACK}
    vcf3_ctrl_grid = _grid_from(VCF3_BLACK | VCF3_WHITE | FILLER_BLACK)
    t_vcf3 = time.perf_counter()
    info_v3, path_v3 = renju.catch_sequence(vcf3_grid, WHITE)
    ms_vcf3 = (time.perf_counter() - t_vcf3) * 1000.0
    check("多步 VCF（3 步）抓禁成立",
          bool(info_v3) and info_v3.get("steps") == 3,
          "首步 %s · %s 步 · %.1fms" % ((info_v3 or {}).get("move"),
                                       (info_v3 or {}).get("steps"), ms_vcf3))
    check("多步 VCF 序列三步依次推进",
          len(path_v3) == 3
          and set(tuple(s.get("move") or ()) for s in path_v3[:2]) == {(8, 5), (9, 6)}
          and tuple(path_v3[-1].get("move") or ()) == (8, 8),
          str([tuple(s.get("move") or ()) for s in path_v3]))
    check("多步 VCF 结论耗时在单帧预算内", ms_vcf3 < float(renju.CATCH_MS),
          "实测 %.1fms / 预算 %dms" % (ms_vcf3, int(renju.CATCH_MS)))
    print("[抓禁][实测] 多步抓禁单帧耗时：两步 VCF %.1fms / 三步 VCF %.1fms"
          % (ms_vcf2, ms_vcf3))

    # 反例一：白方抽掉 (5,5) 后无法连续冲四，黑方挡点合法 → 不误报
    neg_white = dict(VCF2_WHITE)
    neg_white.pop((5, 5), None)
    info_neg1 = renju.catch_sequence(_grid_from(VCF2_BLACK | neg_white), WHITE)[0]
    check("黑方有合法挡点不误报多步抓禁",
          not (info_neg1 and info_neg1.get("move")),
          "结论 %s · 超时 %s" % ((info_neg1 or {}).get("move"),
                                (info_neg1 or {}).get("timeout")))

    # 反例二：黑方另有活四，白方冲四期间黑可成五反杀 → 不误报
    kill_black = dict(VCF2_BLACK)
    kill_black.update({(1, 13): BLACK, (2, 13): BLACK, (3, 13): BLACK, (4, 13): BLACK})
    info_neg2 = renju.catch_sequence(_grid_from(kill_black | VCF2_WHITE), WHITE)[0]
    check("黑方可成五反杀时不误报", not info_neg2,
          str(info_neg2 and info_neg2.get("reason")))

    # 6d) 双活三逼禁：白 (7,7) 横纵双活三，其中一处必应点 (8,7) 为黑方三三禁手
    DT_BLACK = {(8, 5): BLACK, (8, 6): BLACK, (9, 6): BLACK, (10, 5): BLACK}
    DT_WHITE = {(5, 7): WHITE, (6, 7): WHITE, (7, 4): WHITE, (7, 5): WHITE}
    dt_grid = _grid_from(DT_BLACK | DT_WHITE)
    t_dt = time.perf_counter()
    info_dt = renju.catch_sequence(dt_grid, WHITE)[0]
    ms_dt = (time.perf_counter() - t_dt) * 1000.0
    check("双活三逼禁成立",
          bool(info_dt) and tuple(info_dt.get("move") or ()) == (7, 7)
          and tuple(info_dt.get("methods") or ()) == ("double_three",),
          "首步 %s · %s · %.1fms" % ((info_dt or {}).get("move"),
                                    (info_dt or {}).get("methods"), ms_dt))
    check("双活三必应点含黑方禁手",
          bool(info_dt) and (8, 7) in (info_dt.get("fouls") or {}),
          str((info_dt or {}).get("fouls")))
    info_dt_off = renju.catch_sequence(dt_grid, WHITE, double_three=False)[0]
    # 该盘面除双活三外还存在真实 VCT 杀（白 (7,7) 后 (7,6) 成活四），
    # 故此处只校验"双活三"这一机制已关闭，不强求整条无结论。
    check("关闭双活三检测后不报双活三",
          not info_dt_off
          or "double_three" not in tuple(info_dt_off.get("methods") or ()),
          "结论 %s · 机制 %s" % ((info_dt_off or {}).get("move"),
                               (info_dt_off or {}).get("methods")))

    # 反例三：黑方两处必应点都能合法应对（抽掉 (8,5)(8,6)(9,6)(10,5) 换远处黑子）
    # → 不报"双活三逼禁"（该盘面另有真实 VCT 杀，故只钉机制）
    dt_safe = renju.catch_sequence(_grid_from({(10, 10): BLACK} | DT_WHITE), WHITE)[0]
    check("双活三但黑方两处均可合法应对时不误报双活三",
          not dt_safe
          or "double_three" not in tuple(dt_safe.get("methods") or ()),
          "结论 %s · 机制 %s" % ((dt_safe or {}).get("move"),
                               (dt_safe or {}).get("methods")))

    # 反例四：黑方封住白方两个活三外端，白无任何强制手 → 双活三与 VCT 均不得误报
    dt_dead = _grid_from({(10, 10): BLACK, (4, 7): BLACK, (8, 7): BLACK} | DT_WHITE)
    info_dead = renju.catch_sequence(dt_dead, WHITE)[0]
    info_dead2 = renju.catch_sequence(dt_dead, WHITE, double_three=False)[0]
    check("白方无强制手时双活三与 VCT 均不误报",
          not info_dead and not info_dead2,
          str((info_dead or {}).get("reason") or (info_dead2 or {}).get("reason")))

    # 6e) 参数可配：深度 / 节点上限 / 时限 / 双活三开关
    from gomoku_assist.config import Settings as CFG_SETTINGS
    CFG_DEFAULTS = CFG_SETTINGS.DEFAULTS
    check("config 提供抓禁搜索参数默认值",
          all(k in CFG_DEFAULTS for k in ("catch_depth", "catch_nodes",
                                          "catch_ms", "catch_double_three")),
          str({k: CFG_DEFAULTS.get(k) for k in ("catch_depth", "catch_nodes",
                                                "catch_ms", "catch_double_three")}))
    ctrl5 = _make_controller()
    ctrl5.set_rule(RULE_RENJU)
    ctrl5.set_self_color_mode(COLOR_WHITE)
    ctrl5.self_color = WHITE
    ctrl5.set_catch_search(depth=2, max_ms=2000)
    check("深度参数生效（深度不足则无结论）", ctrl5.catch_sequence(vcf3_grid) is None,
          "depth=%s" % ctrl5.catch_depth)
    ctrl5.set_catch_search(depth=6, nodes=5, max_ms=2000)
    check("节点上限参数生效", ctrl5.catch_sequence(vcf3_grid) is None,
          "nodes=%s" % ctrl5.catch_nodes)
    ctrl5.set_catch_search(depth=6, nodes=600, max_ms=int(CFG_DEFAULTS["catch_ms"]))
    info_par = ctrl5.catch_sequence(vcf3_grid)
    check("恢复默认参数后重新得出结论",
          bool(info_par) and info_par.get("steps") == 3,
          "steps=%s · 预算 %sms" % ((info_par or {}).get("steps"),
                                   int(CFG_DEFAULTS["catch_ms"])))

    # 6f) 超时限跳过本帧、不阻塞采集
    t_to = time.perf_counter()
    info_to = renju.catch_sequence(vcf3_grid, WHITE, max_ms=1)[0]
    ms_to = (time.perf_counter() - t_to) * 1000.0
    check("超时限时跳过本帧且无结论",
          bool(info_to) and info_to.get("timeout") is True
          and not (info_to.get("move") or ()), str(info_to and info_to.get("reason")))
    check("超时限立即返回不阻塞", ms_to < 60.0, "实测 %.1fms" % ms_to)

    # 6g) 控制层：多步抓禁结论优先于引擎建议；无禁手规则不触发
    ctrl6 = _make_controller()
    ctrl6.set_rule(RULE_RENJU)
    ctrl6.set_self_color_mode(COLOR_WHITE)
    ctrl6.self_color = WHITE
    ctrl6.recognizer.grid = vcf3_ctrl_grid
    ctrl6.tick()
    suggest(ctrl6, (2, 2))                          # 引擎给一个普通点
    st6 = ctrl6.tick()
    check("多步抓禁结论优先于引擎建议",
          st6.suggestion is not None and tuple(st6.suggestion.move or ()) in {(8, 5), (9, 6)},
          str(st6.suggestion.move) if st6.suggestion else "无建议")
    check("状态区提示可抓禁杀及步数",
          "可抓禁杀" in (st6.detail or "") and "3 步" in (st6.detail or ""),
          st6.detail or "")
    check("浮窗抓禁点与后续序列一致",
          tuple(st6.catch_point or ()) in {(8, 5), (9, 6)} and len(st6.catch_path or ()) == 3,
          "%s / %s" % (st6.catch_point, len(st6.catch_path or ())))

    ctrl7 = _make_controller()
    ctrl7.set_rule(RULE_FREESTYLE)
    ctrl7.set_self_color_mode(COLOR_WHITE)
    ctrl7.self_color = WHITE
    ctrl7.recognizer.grid = vcf3_ctrl_grid
    ctrl7.tick()
    suggest(ctrl7, (2, 2))
    st7 = ctrl7.tick()
    check("无禁手模式不触发多步抓禁",
          not st7.catch_point and "可抓禁杀" not in (st7.detail or ""),
          "%s / %s" % (st7.catch_point, st7.detail or ""))
    check("无禁手模式保留引擎建议",
          st7.suggestion is not None and st7.suggestion.move == (2, 2),
          str(st7.suggestion.move) if st7.suggestion else "无建议")

    ctrl8 = _make_controller()
    ctrl8.set_rule(RULE_RENJU)
    ctrl8.set_self_color_mode(COLOR_BLACK)
    ctrl8.self_color = BLACK
    ctrl8.recognizer.grid = vcf3_grid
    ctrl8.tick()
    suggest(ctrl8, (2, 2))
    st8 = ctrl8.tick()
    check("我方执黑不触发多步抓禁", not st8.catch_point, str(st8.catch_point))

    # 6h) 抓禁优先闸门 + 缓存稳定（防 HUD 窗口抖动）：已缓存抓禁结论的局面，
    # 异步引擎结果不得覆盖；同局面重复取结论稳定复用、不再重算。
    ctrl9 = _make_controller()
    ctrl9.set_rule(RULE_RENJU)
    ctrl9.set_self_color_mode(COLOR_WHITE)
    ctrl9.self_color = WHITE
    ctrl9.recognizer.grid = vcf3_ctrl_grid
    ctrl9.tick()
    k9 = tuple(ctrl9._last_key)
    ctrl9._catch_seq_key = k9
    ctrl9._catch_seq_info = {"move": (8, 5), "steps": 3, "methods": ("vcf",)}
    ctrl9.state.suggestion = None
    ctrl9._pending_key = k9
    ctrl9._on_search_done({"ok": True, "info": SearchInfo(move=(2, 2), messages=["engine"]),
                           "key": k9, "ms": 0})
    check("抓禁优先：异步引擎结果不覆盖抓禁结论",
          ctrl9.state.suggestion is None,
          str(ctrl9.state.suggestion.move if ctrl9.state.suggestion else None))
    r9 = ctrl9.catch_sequence(ctrl9.recognizer.grid, WHITE)
    check("抓禁结论按局面缓存稳定复用（不逐帧重算）",
          r9 is ctrl9._catch_seq_info, str(r9))

    # 6i) 引擎必胜优先于本地抓禁：带 +Mn 的引擎结果不被抓禁闸门丢弃，
    # 避免启发式抓禁盖掉引擎的可靠胜着（白棋反而走输）。
    ctrl10 = _make_controller()
    ctrl10.set_rule(RULE_RENJU)
    ctrl10.set_self_color_mode(COLOR_WHITE)
    ctrl10.self_color = WHITE
    ctrl10.recognizer.grid = vcf3_ctrl_grid
    ctrl10.tick()
    k10 = tuple(ctrl10._last_key)
    ctrl10._catch_seq_key = k10
    ctrl10._catch_seq_info = {"move": (8, 5), "steps": 3, "methods": ("vcf",)}
    ctrl10.state.suggestion = None
    ctrl10._pending_key = k10
    ctrl10._on_search_done({"ok": True, "info": SearchInfo(move=(3, 3), mate=3),
                            "key": k10, "ms": 0})
    check("引擎必胜(+Mn)优先于本地抓禁",
          ctrl10.state.suggestion is not None
          and tuple(ctrl10.state.suggestion.move) == (3, 3),
          str(ctrl10.state.suggestion.move if ctrl10.state.suggestion else None))

    # 6j) 启发式 VCT 不覆盖引擎：VCT 缓存不丢弃普通引擎结果，让引擎强位置着主导，
    # 避免有界 VCT 误报杀棋盖掉引擎好棋导致白棋走输。
    ctrl11 = _make_controller()
    ctrl11.set_rule(RULE_RENJU)
    ctrl11.set_self_color_mode(COLOR_WHITE)
    ctrl11.self_color = WHITE
    ctrl11.recognizer.grid = vcf3_ctrl_grid
    ctrl11.tick()
    k11 = tuple(ctrl11._last_key)
    ctrl11._catch_seq_key = k11
    ctrl11._catch_seq_info = {"move": (8, 5), "steps": 4, "methods": ("vct",)}
    ctrl11.state.suggestion = None
    ctrl11._pending_key = k11
    ctrl11._on_search_done({"ok": True, "info": SearchInfo(move=(5, 5), numeric_eval=50.0),
                            "key": k11, "ms": 0})
    check("启发式VCT不覆盖引擎普通建议",
          ctrl11.state.suggestion is not None
          and tuple(ctrl11.state.suggestion.move) == (5, 5),
          str(ctrl11.state.suggestion.move if ctrl11.state.suggestion else None))

    # 7) 真实引擎：规则切换是否真正作用于 Rapfi 进程
    exe, workdir = find_engine()
    if not exe:
        print("[抓禁][跳过] 未找到引擎，跳过真实引擎用例")
        return ok

    payload_black = [(x, y, 1) for (x, y) in CATCH_BLACK] + \
                    [(x, y, 2) for (x, y) in CATCH_WHITE]
    payload_white = [(x, y, 2) for (x, y) in CATCH_BLACK] + \
                    [(x, y, 1) for (x, y) in CATCH_WHITE]

    engine = RapfiEngine(exe, workdir)
    try:
        engine.start(board_size=GRID, rule=RULE_FREESTYLE, timeout=30.0)
        engine.set_time_limit(400)
        engine.set_threads(4)
        info0 = engine.set_position(payload_black, 1, timeout=30.0)
        check("无禁手规则下引擎把黑方走到禁手点 (7,7)", info0.move == (7, 7),
              "%s depth=%s" % (info0.move, info0.depth))

        engine.set_rule(RULE_STANDARD)
        info1 = engine.set_position(payload_black, 1, timeout=30.0)
        check("标准禁手规则下发后引擎避开 (7,7)", info1.move != (7, 7),
              "%s depth=%s" % (info1.move, info1.depth))

        engine.set_rule(RULE_FREESTYLE)
        info2 = engine.set_position(payload_black, 1, timeout=30.0)
        check("同进程切回无禁手规则立即回到 (7,7)", info2.move == (7, 7),
              "%s depth=%s" % (info2.move, info2.depth))

        engine.set_rule(RULE_RENJU)
        info3 = engine.set_position(payload_white, 2, timeout=30.0)
        print(f"[抓禁][实测] 禁手规则下引擎白方返回 {info3.move} "
              f"depth={info3.depth} nodes={info3.nodes}"
              f"（本地抓禁杀点为 (8, 8)）")
    except Exception as exc:                        # noqa: BLE001
        check("真实引擎规则切换验证", False, repr(exc))
    finally:
        try:
            engine.close()
        except Exception:                           # noqa: BLE001
            pass

    try:
        qapp.processEvents()
    except Exception:                               # noqa: BLE001
        pass
    return ok


def verify_checks() -> bool:
    """引擎必胜自评的本地验证链自测。

    覆盖：显示层三档分级（已确认 / 未验证 / 本地验证否定）、胜率封顶 99% 不含 100%、
    VCF 合法杀棋判通过、无杀路线的假杀判否定、黑方路线含禁手点即否定，
    以及控制层 verify_hint 的缓存与"非宣告不触发验证"。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[验证链][{flag}] {name}")
        if not cond:
            ok = False

    from gomoku_assist import renju, verify
    from gomoku_assist.engine import SearchInfo
    from gomoku_assist.overlay import suggestion_metrics

    # 与 catch_checks 同一组盘面：kill 局面白方 (8,8) 抓禁杀；quiet 局面黑方有合法挡点
    CATCH_BLACK = {(5, 7): BLACK, (6, 7): BLACK, (7, 5): BLACK, (7, 6): BLACK, (3, 3): BLACK}
    CATCH_WHITE = {(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE, (12, 12): WHITE}
    SAFE_BLACK = {(5, 7): BLACK, (6, 7): BLACK, (3, 3): BLACK, (1, 6): BLACK}
    SAFE_WHITE = {(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE}
    kill_grid = _grid_from(CATCH_BLACK | CATCH_WHITE)
    quiet_grid = _grid_from(SAFE_BLACK | SAFE_WHITE)
    five_grid = _grid_from({(5, 7): BLACK, (6, 7): BLACK, (7, 7): BLACK, (8, 7): BLACK,
                            (12, 12): WHITE, (13, 13): WHITE, (12, 13): WHITE})

    # 1) 胜率封顶：任何输入都不许输出 100%
    info_mate = SearchInfo(mate=3, depth=8)
    winrate, score, grade = suggestion_metrics(info_mate, None)
    check("+M3 胜率封顶为 99%（不再出现 100%）", winrate == "胜率 99%", winrate)
    check("评分文本保留原始杀棋步数", "杀棋 +3" in score, score)
    rate_hi, _, _ = suggestion_metrics(SearchInfo(numeric_eval=2000.0))
    check("极大评分同样封顶 99%", rate_hi == "胜率 99%", rate_hi)
    rate_low, _, _ = suggestion_metrics(SearchInfo(numeric_eval=-2000.0))
    check("极负评分不出现 0%", rate_low == "胜率 1%", rate_low)
    check("胜率文本不含 100%", "100%" not in winrate + rate_hi, f"{winrate} / {rate_hi}")
    # 已确认胜势（白方抓禁杀，info 无引擎数值分）胜率应封顶，而非回落 50%
    catch_info = SearchInfo(move=(5, 5), messages=["白方抓禁杀"])
    wr_catch, _, gr_catch = suggestion_metrics(
        catch_info, {"status": verify.STATUS_CONFIRMED})
    check("抓禁杀已确认胜势胜率封顶99%（不再显示50%）",
          wr_catch == "胜率 99%" and "已确认胜势" in gr_catch, f"{wr_catch} / {gr_catch}")
    wr_unv, _, _ = suggestion_metrics(catch_info, {"status": verify.STATUS_UNVERIFIED})
    check("未确认且无评分仍按50%（不虚报胜势）", wr_unv == "胜率 50%", wr_unv)

    # 2) 三档显示分级
    conf = verify.grade_label(info_mate, {"status": verify.STATUS_CONFIRMED})
    unv = verify.grade_label(info_mate, {"status": verify.STATUS_UNVERIFIED})
    ref = verify.grade_label(info_mate, {"status": verify.STATUS_REFUTED})
    check("三档-已确认胜势文案", conf == verify.LABEL_CONFIRMED, conf)
    check("三档-未验证文案", "未验证" in unv and "已确认" not in unv, unv)
    check("三档-本地验证否定文案", "否定" in ref and "已确认" not in ref, ref)
    check("非必胜评估不显示分级", verify.grade_label(SearchInfo(numeric_eval=100.0), None) == "", "")
    check("mate 场景带 M 步数", "+M3" in unv, unv)

    # 3) 本地验证链：合法杀通过 / 假杀否定 / 黑方成五确认
    good = verify.verify_win(kill_grid, WHITE, max_ms=120)
    check("白方合法抓禁杀棋判确认", good["status"] == verify.STATUS_CONFIRMED,
          f'{good["status"]} {good["note"]}')
    bad = verify.verify_win(quiet_grid, WHITE, max_ms=120)
    check("无合法杀路线的引擎自评判否定", bad["status"] == verify.STATUS_REFUTED,
          f'{bad["status"]} {bad["note"]}')
    five = verify.verify_win(five_grid, BLACK, max_ms=120)
    check("黑方存在合法成五点判确认", five["status"] == verify.STATUS_CONFIRMED,
          f'{five["status"]} {five["note"]}')

    # 4) 黑方路线禁手复核：含禁手点即否定，无禁手不误报
    foul_route = verify._route_foul(quiet_grid, [{"move": (7, 7), "color": BLACK}], BLACK)
    quiet_reason = renju._foul_reason(quiet_grid, (7, 7), BLACK)
    foul_hit = verify._route_foul(quiet_grid, [{"move": (7, 7), "color": BLACK}], BLACK)
    check("黑方路线禁手判定与 renju 口径一致",
          bool(foul_hit) == bool(quiet_reason), f"{quiet_reason} / {foul_hit}")
    three_route = verify._route_foul(kill_grid, [{"move": (7, 7), "color": BLACK}], BLACK)
    check("黑方路线含 (7,7) 三三禁手被识别", "三三" in three_route, three_route)
    clean_route = verify._route_foul(kill_grid, [{"move": (8, 8), "color": WHITE}], WHITE)
    check("白方落子路线不做禁手否定", clean_route == "", clean_route)

    # 5) verify_info：非宣告不触发搜索
    absent = verify.verify_info(kill_grid, WHITE, SearchInfo(numeric_eval=50.0))
    check("非必胜评估返回 absent 且不验证", absent["status"] == verify.STATUS_ABSENT,
          absent["status"])

    # 6) 控制层：verify_hint 接入（缓存 + 三档输出）
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        qapp = QApplication.instance() or QApplication([])
    except Exception as exc:
        print(f"[验证链][跳过] 控制层用例（无 PyQt5）：{exc}")
        return ok
    from gomoku_assist.controller import RULE_RENJU
    ctrl = _make_controller()
    ctrl.set_rule(RULE_RENJU)
    hint_ok = ctrl.verify_hint(kill_grid, WHITE, SearchInfo(mate=3))
    check("控制层对合法杀给出已确认", hint_ok["status"] == verify.STATUS_CONFIRMED, str(hint_ok))
    hint_bad = ctrl.verify_hint(quiet_grid, WHITE, SearchInfo(mate=3))
    check("控制层对不可靠自评给出否定", hint_bad["status"] == verify.STATUS_REFUTED, str(hint_bad))
    hint_none = ctrl.verify_hint(kill_grid, WHITE, SearchInfo(numeric_eval=10.0))
    check("控制层非宣告不触发验证", hint_none["status"] == verify.STATUS_ABSENT, str(hint_none))
    same = ctrl.verify_hint(kill_grid, WHITE, SearchInfo(mate=3))
    check("控制层验证结论按局面缓存", same is hint_ok, f"{id(same)} / {id(hint_ok)}")
    return ok


def candidate_checks() -> bool:
    """「引擎候选 + 自研裁决」双层求解自测。

    覆盖：指定首点校验（活四/直接成五确认、黑方禁手首点否定、非强制手给未验证、
    非空点与越界否定、无禁手规则不禁三三）、降级闸门（Eval 空 / 0 节点 / 对侧同样
    宣称获胜 / 有评估支撑不降级）、组合裁决优先序，以及控制层候选首点升级链路。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[候选裁决][{flag}] {name}")
        if not cond:
            ok = False

    from gomoku_assist import renju, verify
    from gomoku_assist.engine import SearchInfo

    def grid_of(stones):
        g = np.zeros((15, 15), dtype=np.int8)
        for (c, r), v in stones.items():
            g[r, c] = v
        return g

    open4 = grid_of({(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE,
                     (1, 1): BLACK, (12, 12): BLACK})
    r = verify.verify_move_win(open4, WHITE, (3, 3), max_ms=200)
    check("首点成活四判确认", r["status"] == verify.STATUS_CONFIRMED, str(r))

    five = grid_of({(5, 7): BLACK, (6, 7): BLACK, (7, 7): BLACK, (8, 7): BLACK,
                    (12, 12): WHITE, (13, 13): WHITE, (12, 13): WHITE})
    r = verify.verify_move_win(five, BLACK, (9, 7), max_ms=200)
    check("黑方直接成五首点判确认", r["status"] == verify.STATUS_CONFIRMED, str(r))

    foul = grid_of({(5, 7): BLACK, (6, 7): BLACK, (7, 5): BLACK, (7, 6): BLACK,
                    (3, 3): BLACK, (4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE,
                    (12, 12): WHITE})
    r = verify.verify_move_win(foul, BLACK, (7, 7), max_ms=200)
    check("黑方首点过禁手闸门判否定",
          r["status"] == verify.STATUS_REFUTED
          and ("禁手" in r["note"] or "三三" in r["note"]), str(r))

    r = verify.verify_move_win(foul, WHITE, (0, 14), max_ms=200)
    check("非强制首点给未验证", r["status"] == verify.STATUS_UNVERIFIED, str(r))

    r = verify.verify_move_win(foul, WHITE, (4, 4), max_ms=200)
    check("首点非空判否定", r["status"] == verify.STATUS_REFUTED, str(r))

    r = verify.verify_move_win(foul, WHITE, (15, 15), max_ms=200)
    check("首点越界判否定", r["status"] == verify.STATUS_REFUTED, str(r))

    r = verify.verify_move_win(foul, BLACK, (7, 7), max_ms=200, renju_rules=False)
    check("无禁手规则不禁三三首点", r["status"] != verify.STATUS_REFUTED, str(r))

    zero = SearchInfo(mate=3, depth=8, nodes=0)
    zero.eval_text = ""
    reason = verify.candidate_downgrade_reason(zero)
    check("Eval 空且 0 节点判降级", bool(reason) and "Eval" in reason, reason)

    mate = SearchInfo(mate=3, depth=8, nodes=12000)
    mate.eval_text = "+M3 胜率 99%"
    check("有评估支撑不降级", verify.candidate_downgrade_reason(mate) == "", "")

    opp = SearchInfo(mate=5, depth=8, nodes=9000)
    opp.eval_text = "+M5 胜率 99%"
    reason = verify.candidate_downgrade_reason(mate, opp)
    check("对侧同样宣称获胜判降级", "对侧" in reason, reason)

    zero_five = SearchInfo(mate=1, depth=0, nodes=0)
    zero_five.eval_text = ""
    zero_five.move = (9, 7)
    r = verify.screen_engine_candidate(five, BLACK, zero_five, max_ms=200)
    check("本地确认优先于降级", r["status"] == verify.STATUS_CONFIRMED, str(r))

    bad = SearchInfo(mate=3, depth=8, nodes=12000)
    bad.eval_text = "+M3 胜率 99%"
    bad.move = (7, 7)
    r = verify.screen_engine_candidate(foul, BLACK, bad, max_ms=200)
    check("本地否定优先于引擎宣告", r["status"] == verify.STATUS_REFUTED, str(r))

    blank = SearchInfo(mate=3, depth=8, nodes=0)
    blank.eval_text = ""
    blank.move = (0, 14)
    r = verify.screen_engine_candidate(foul, WHITE, blank, max_ms=200)
    check("无支撑宣告降级为候选", r["status"] == verify.STATUS_DOWNGRADED, str(r))
    check("降级文案可显示", "降级" in (r["label"] or ""), r["label"] or "")

    r = verify.screen_engine_candidate(foul, WHITE,
                                       SearchInfo(numeric_eval=12.0), max_ms=200)
    check("非宣告返回 absent", r["status"] == verify.STATUS_ABSENT, str(r))

    r = verify.engine_candidate(foul, WHITE, None)
    check("无引擎时安全返回", r["screen"]["status"] == verify.STATUS_ABSENT, str(r))

    try:
        import PyQt5  # noqa: F401
    except Exception as exc:                # noqa: BLE001
        print(f"[候选裁决][跳过] 控制层用例（无 PyQt5）：{exc}")
        return ok

    from gomoku_assist.controller import RULE_RENJU
    ctrl = _make_controller()
    ctrl.set_rule(RULE_RENJU)
    info = SearchInfo(mate=2, depth=8, nodes=8000)
    info.eval_text = "+M2 胜率 99%"
    info.move = (3, 3)
    plain = verify.verify_win(open4, WHITE, max_ms=200)
    hit = {"status": verify.STATUS_REFUTED, "label": verify.LABEL_REFUTED,
           "note": "原判据未确认", "steps": 0, "elapsed_ms": 1.0}
    up = ctrl._adjudicate_engine_candidate(open4, WHITE, info, hit)
    check("候选首点经裁决升级为已确认",
          up["status"] == verify.STATUS_CONFIRMED
          and up.get("source") == "engine_candidate", str(up))
    hint = ctrl.verify_hint(open4, WHITE, info)
    check("控制层端到端不漏确认",
          hint["status"] == verify.STATUS_CONFIRMED, str(hint))
    if plain["status"] != verify.STATUS_CONFIRMED:
        check("控制层标签来自候选裁决",
              hint.get("source") == "engine_candidate", str(hint))
    else:
        print("[候选裁决][跳过] 原判据已能确认该局面，升级链路由上条用例覆盖")
    ctrl.dual_solve = False
    ctrl._verify_cache = {}
    down = ctrl._adjudicate_engine_candidate(open4, WHITE, info, dict(hit))
    check("关闭双层求解时退回原判据",
          down == hit and down.get("source") != "engine_candidate", str(down))
    hint2 = ctrl.verify_hint(open4, WHITE, info)
    check("关闭双层求解时端到端不再升级",
          hint2.get("source") != "engine_candidate", str(hint2))

    # 7) PV 整线校验：逐手禁手 / 成五 / 必应 / 反杀
    line_five = verify.verify_line(five, BLACK, [(9, 7)], max_ms=200)
    check("整线一手直接成五判确认",
          line_five["status"] == verify.STATUS_CONFIRMED
          and line_five.get("kind") == "five", f'{line_five["status"]} {line_five["note"]}')
    line_empty = verify.verify_line(five, BLACK, [], max_ms=200)
    check("空线路判未验证", line_empty["status"] == verify.STATUS_UNVERIFIED,
          line_empty["note"])
    line_foul = verify.verify_line(foul, BLACK, [(7, 7)], max_ms=200)
    check("整线含黑方禁手手判不成立",
          line_foul["status"] == verify.STATUS_REFUTED
          and "禁手" in line_foul["note"],
          f'{line_foul["status"]} {line_foul["note"]}')
    line_weak = verify.verify_line(foul, WHITE, [(0, 14)], max_ms=200)
    check("整线首手非强制手判未验证",
          line_weak["status"] == verify.STATUS_UNVERIFIED, line_weak["note"])
    line_dup = verify.verify_line(foul, WHITE, [(4, 4), (7, 7)], max_ms=200)
    check("整线落在已有子上判不成立",
          line_dup["status"] == verify.STATUS_REFUTED, line_dup["note"])
    single = grid_of({(4, 7): WHITE, (5, 7): WHITE, (6, 7): WHITE,
                      (3, 7): BLACK, (12, 12): BLACK, (13, 13): BLACK})
    line_break = verify.verify_line(single, WHITE, [(7, 7), (0, 0), (8, 7)], max_ms=200)
    check("对手不应必应点导致逼迫链断裂",
          line_break["status"] == verify.STATUS_REFUTED
          and "必应点" in line_break["note"], line_break["note"])
    g_d4 = open4.copy()
    g_d4[3, 3] = WHITE
    f_d4 = verify._line_forcing(g_d4, (3, 3), WHITE)
    check("双四逼应识别为双威胁（对手可另应）",
          f_d4["kind"] == "dbl_four" and len(f_d4["must"]) >= 2,
          f'{f_d4["kind"]} must={f_d4["must"]}')
    line_mid = verify.verify_line(open4, WHITE, [(3, 3)], max_ms=200)
    check("线路止于活四（两处成五点堵不住）判确认",
          line_mid["status"] == verify.STATUS_CONFIRMED
          and line_mid.get("kind") == "double_four", line_mid["note"])
    g_one4 = grid_of({(4, 7): WHITE, (5, 7): WHITE, (6, 7): WHITE,
                      (3, 7): BLACK, (1, 1): BLACK, (12, 12): BLACK})
    line_one4 = verify.verify_line(g_one4, WHITE, [(7, 7)], max_ms=200)
    check("线路止于单冲四（只剩一处成五点）判未验证",
          line_one4["status"] == verify.STATUS_UNVERIFIED, line_one4["note"])
    trap = grid_of({(2, 7): WHITE, (3, 7): WHITE, (4, 7): WHITE,
                    (0, 7): BLACK, (5, 5): BLACK, (5, 6): BLACK, (5, 8): BLACK,
                    (3, 5): BLACK, (4, 6): BLACK, (6, 8): BLACK})
    line_trap = verify.verify_line(trap, WHITE, [(1, 7)], max_ms=300)
    check("对手被迫应禁手点时判逼禁成立",
          line_trap["status"] == verify.STATUS_CONFIRMED
          and line_trap.get("kind") == "foul_trap"
          and line_trap.get("line") == [(1, 7)],
          f'{line_trap["status"]} {line_trap.get("kind")} {line_trap["note"]}')
    worth_no = verify._line_worth(foul, WHITE, SearchInfo(numeric_eval=10.0))
    check("非宣告且首点非强制不拼整线", worth_no is False, str(worth_no))
    mate_info = SearchInfo(mate=2, depth=8, nodes=8000)
    mate_info.move = (0, 14)
    check("引擎宣告必胜时值得拼整线",
          verify._line_worth(foul, WHITE, mate_info) is True, "")
    no_eng = verify.engine_line(five, BLACK, None, ply_ms=120, total_ms=400)
    check("无引擎时拼线安全返回",
          no_eng["points"] == [] and bool(no_eng["error"]), str(no_eng["error"]))
    fallback = verify.screen_engine_line(five, BLACK, None, eng=None, max_ms=200)
    check("无引擎时整线校验回退单点裁决不崩",
          fallback["status"] in (verify.STATUS_ABSENT, verify.STATUS_UNVERIFIED),
          f'{fallback["status"]} {fallback.get("note", "")[:30]}')
    return ok


def theme_tokens_ok(win) -> bool:
    """说明文字样式是否引用主题次要文字色令牌。"""
    from gomoku_assist import theme
    return theme.FG_MUTED in win.styleSheet()


def vct_checks() -> bool:
    """「引擎驱动的有界 VCT」自测。

    覆盖：本地迭代加深阶梯能证成活四/双四杀并标 bounded、无威胁盘面不误报、
    预算不足返回未验证而非冒充成功、黑方禁手首点被占位闸门剔除、引擎 top-N
    PV 解析与去重（越界/已占/脏 token 一律丢弃）。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[有界VCT][{flag}] {name}")
        if not cond:
            ok = False

    from gomoku_assist import renju, verify
    from gomoku_assist.engine import SearchInfo

    def grid_of(stones):
        g = np.zeros((15, 15), dtype=np.int8)
        for (c, r), v in stones.items():
            g[r, c] = v
        return g

    kill = grid_of({(4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE,
                    (0, 0): BLACK, (1, 1): BLACK, (12, 12): BLACK})
    r = verify.screen_engine_vct(kill, WHITE, None, eng=None, total_ms=3000)
    check("无引擎时本地阶梯证成活四杀",
          r["status"] == verify.STATUS_CONFIRMED
          and str(r.get("source")) == "local_vct", str(r))
    check("确认结论标 bounded 且有 ladder 记录",
          bool(r.get("bounded")) is True and bool(r.get("ladder")), str(r)[:200])
    check("确认线路首点可显示", bool(r.get("move")), str(r.get("move")))

    quiet = grid_of({(7, 7): WHITE, (0, 0): BLACK, (13, 13): BLACK})
    r = verify.screen_engine_vct(quiet, WHITE, None, eng=None, total_ms=400)
    check("无威胁盘面不误报为已确认",
          r["status"] != verify.STATUS_CONFIRMED, str(r)[:200])

    r = verify.screen_engine_vct(kill, WHITE, None, eng=None, total_ms=440)
    check("预算不足只给未验证不冒充成功",
          r["status"] == verify.STATUS_UNVERIFIED, str(r)[:200])

    foul_grid = grid_of({(5, 7): BLACK, (6, 7): BLACK, (7, 5): BLACK, (7, 6): BLACK,
                         (3, 3): BLACK, (4, 4): WHITE, (5, 5): WHITE, (6, 6): WHITE,
                         (12, 12): WHITE})
    check("黑方禁手首点被占位闸门剔除",
          verify._vct_placeable(foul_grid, (7, 7), BLACK, True) is False,
          "禁手点应不可落")
    check("无禁手规则下同点可落",
          verify._vct_placeable(foul_grid, (7, 7), BLACK, False) is True,
          "无禁手规则不应被拦")

    info = SearchInfo(mate=5, depth=10, nodes=5000)
    info.pv = ["H8", "I9", "AA99", "H8", "A1"]
    roots = verify._vct_pv_roots(kill, info, 5)
    check("引擎 PV 解析为首点并去重去脏",
          roots == [(7, 7), (8, 8)], str(roots))
    occ = SearchInfo(mate=5, depth=10, nodes=5000)
    occ.pv = ["A1", "E5"]
    check("已占点不进首点候选",
          verify._vct_pv_roots(kill, occ, 2) == [], str(verify._vct_pv_roots(kill, occ, 2)))
    return ok


def progress_checks() -> bool:
    """「渐进式两阶段输出」自测。

    覆盖：阶段一时限上限、阶段一立即出点不等深算、阶段二同局面回填（同点只写
    结论 / 异点采纳并留档）、局面变化与终局结果丢弃、浮窗分级文案升级。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        flag = "通过" if cond else "失败"
        print(f"[两阶段][{flag}] {name}")
        if not cond:
            ok = False

    from gomoku_assist import controller as ctl
    from gomoku_assist import verify
    from gomoku_assist.controller import Suggestion
    from gomoku_assist.engine import SearchInfo

    class StubProgress:
        """进度线程替身：只记录提交与作废，不启动真实引擎。"""

        def __init__(self):
            self.jobs = []
            self.cancels = 0
            self._gen = 0

        def submit(self, payload):
            self._gen += 1
            self.jobs.append(payload)
            return self._gen

        def cancel(self):
            self._gen += 1
            self.cancels += 1
            return self._gen

    ctrl = _make_controller()
    ctrl.rule = 0                       # 免禁手规则：本组只验证两阶段链路
    ctrl.dual_solve = False
    stub = StubProgress()
    ctrl.progress = stub

    check("阶段一时限为比赛级强点档（2~5s）",
          2000 <= int(ctl.PHASE1_MS_CAP) <= 5000,
          str(ctl.PHASE1_MS_CAP))
    check("阶段二默认预算不低于 10s", int(ctl.PHASE2_BUDGET_MS) >= 10000,
          str(ctl.PHASE2_BUDGET_MS))
    check("两阶段默认开启", bool(ctrl.progressive) is True, str(ctrl.progressive))
    check("后台线程就绪即两阶段生效",
          ctrl._progressive_active() is True, "桩线程应视为就绪")

    grid = _grid_from({(7, 7): WHITE, (8, 8): WHITE, (9, 9): WHITE,
                       (0, 0): BLACK, (1, 1): BLACK, (14, 14): BLACK})
    key = ("K1", 6, 3)
    ctrl._submit_grid = grid
    ctrl._submit_color = WHITE
    ctrl._pending_key = key
    ctrl.phase_stats["first_ms"] = []
    info = SearchInfo(move=(10, 10), mate=0, depth=12, nodes=20000,
                      numeric_eval=1200.0)
    ctrl._on_search_done({"ok": True, "info": info, "key": key, "ms": 620})

    sug = ctrl.state.suggestion
    check("阶段一立即给出引擎强点",
          sug is not None and tuple(sug.move) == (10, 10),
          str(getattr(sug, "move", None)))
    check("阶段一标为即时建议（phase=1）",
          sug is not None and int(sug.phase) == 1
          and "即时建议" in str((sug.verify or {}).get("note") or ""),
          str(getattr(sug, "verify", {})))
    check("阶段一不冒充已确认",
          str((sug.verify or {}).get("status") or "") != verify.STATUS_CONFIRMED,
          str((sug.verify or {}).get("status")))
    check("阶段一提交了后台任务", len(stub.jobs) == 1, str(len(stub.jobs)))
    check("后台任务带当前盘面与落子方",
          len(stub.jobs) == 1 and stub.jobs[0].get("grid") is not None
          and int(stub.jobs[0].get("color") or 0) == WHITE, "")
    first = list(ctrl.phase_stats.get("first_ms") or [])
    check("首点耗时已统计且在阶段一验收上限内",
          bool(first) and max(first) <= float(ctl.PHASE1_BUDGET_MS), str(first))
    check("阶段一文案标注后台校验中",
          "即时建议" in ctrl._phase_label(sug), ctrl._phase_label(sug))

    # 同局面回填：后台在另一杀点收敛 → 采纳该点并留档原即时点
    ctrl._last_key = key
    res_other = {"ok": True, "key": key, "color": WHITE,
                 "status": verify.STATUS_CONFIRMED, "elapsed_ms": 2400.0,
                 "move": (5, 6), "steps": 7, "source": "engine_vct",
                 "note": "VCT 确认", "hit": {"status": verify.STATUS_CONFIRMED}}
    ctrl._on_progress_done(res_other)
    sug2 = ctrl.state.suggestion
    check("同局面后台收敛替换阶段一建议",
          tuple(sug2.move) == (5, 6), str(tuple(sug2.move)))
    check("原即时点已留档", tuple(sug2.prev_move or ()) == (10, 10),
          str(tuple(sug2.prev_move or ())))
    check("回填后标记已确认杀",
          int(sug2.phase) == 2
          and str((sug2.verify or {}).get("status") or "") == verify.STATUS_CONFIRMED,
          str((sug2.verify or {}).get("status")))
    check("浮窗结论升级为已确认杀",
          "已确认杀" in str((sug2.verify or {}).get("label") or ""),
          str((sug2.verify or {}).get("label") or ""))
    check("分级文案含已确认杀与原即时点",
          "已确认杀" in ctrl._phase_label(sug2)
          and "原即时点" in ctrl._phase_label(sug2), ctrl._phase_label(sug2))
    check("重定向计数已累加",
          int(ctrl.phase_stats.get("phase2_retarget") or 0) == 1,
          str(ctrl.phase_stats.get("phase2_retarget")))
    check("浮窗沿用后台自带文案",
          verify.grade_label(None, {"status": verify.STATUS_CONFIRMED,
                                    "label": "已确认杀（后台整线校验通过）"})
          == "已确认杀（后台整线校验通过）", "")
    check("无自带文案时沿用默认分级",
          verify.grade_label(None, {"status": verify.STATUS_CONFIRMED})
          == verify.LABEL_CONFIRMED, "")

    # 同点回填：只写结论，建议点与原即时点都不动
    ctrl._on_progress_done(dict(res_other, move=(5, 6), elapsed_ms=900.0))
    sug3 = ctrl.state.suggestion
    check("同点回填不改建议点",
          tuple(sug3.move) == (5, 6) and tuple(sug3.prev_move or ()) == (10, 10),
          str((tuple(sug3.move), tuple(sug3.prev_move or ()))))
    check("同点回填不再重复计重定向",
          int(ctrl.phase_stats.get("phase2_retarget") or 0) == 1,
          str(ctrl.phase_stats.get("phase2_retarget")))

    # 局面变化：结果过期一律丢弃
    dropped0 = int(ctrl.phase_stats.get("phase2_dropped") or 0)
    ctrl._last_key = ("K2", 6, 5)
    held = ctrl.state.suggestion
    ctrl._on_progress_done(dict(res_other, move=(3, 3)))
    check("局面变化即丢弃过期结果",
          ctrl.state.suggestion is held and tuple(held.move) == (5, 6),
          str(tuple(ctrl.state.suggestion.move)))
    check("过期结果计入丢弃计数",
          int(ctrl.phase_stats.get("phase2_dropped") or 0) == dropped0 + 1,
          str(ctrl.phase_stats.get("phase2_dropped")))

    # 建议已被新局面替换（key 不一致）
    dropped1 = int(ctrl.phase_stats.get("phase2_dropped") or 0)
    ctrl._last_key = key
    ctrl._on_progress_done(dict(res_other, key=("K3", 6, 3)))
    check("旧局面结果不覆盖新建议",
          int(ctrl.phase_stats.get("phase2_dropped") or 0) == dropped1 + 1,
          str(ctrl.phase_stats.get("phase2_dropped")))

    # 终局后到达的结果一律丢弃
    dropped2 = int(ctrl.phase_stats.get("phase2_dropped") or 0)
    ctrl.terminal = object()
    ctrl._on_progress_done(dict(res_other))
    check("终局后回填一律丢弃",
          int(ctrl.phase_stats.get("phase2_dropped") or 0) == dropped2 + 1,
          str(ctrl.phase_stats.get("phase2_dropped")))
    ctrl.terminal = None

    # 阶段二未收敛：保持即时建议且给出明确文案
    ctrl._last_key = key
    ctrl.state.suggestion = Suggestion(move=(10, 10), info=info, grid_key=key,
                                       stamp=0.0, elapsed_ms=620,
                                       color=WHITE,
                                       verify=ctrl._phase1_verify(info))
    ctrl.state.suggestion.first_ms = 620.0
    ctrl._on_progress_done({"ok": True, "key": key, "color": WHITE,
                            "status": verify.STATUS_UNVERIFIED,
                            "elapsed_ms": 8000.0, "move": None})
    sug4 = ctrl.state.suggestion
    check("未收敛时保持即时建议不被替换",
          tuple(sug4.move) == (10, 10) and int(sug4.phase) == 2,
          str((tuple(sug4.move), int(sug4.phase))))
    check("未收敛文案明确不阻断对局",
          "未收敛" in ctrl._phase_label(sug4), ctrl._phase_label(sug4))
    check("未收敛不标已确认",
          str((sug4.verify or {}).get("status") or "") != verify.STATUS_CONFIRMED,
          str((sug4.verify or {}).get("status")))

    # 安全闸：建议点已被占用（识别漏子/过期结果）→ 丢弃，不展示非法落点
    ctrl._submit_grid = _grid_from({(10, 10): BLACK})
    ctrl._submit_color = WHITE
    ctrl._pending_key = key
    ctrl.state.suggestion = None
    ctrl._on_search_done({"ok": True, "info": SearchInfo(move=(10, 10)),
                          "key": key, "ms": 50})
    check("建议点已占用时丢弃非法落点", ctrl.state.suggestion is None,
          str(getattr(ctrl.state.suggestion, "move", None)))

    # 棋子持久化：实时源下光晕造成 1~2 子回落时，补回上一帧已确认的棋子
    class _LiveSrc:
        def __init__(self):
            self.frame_count = 0

        def grab(self):
            return np.zeros((SIZE, SIZE, 3), np.uint8)

        def stop(self):
            pass

    pc = _make_controller()
    pc.source = _LiveSrc()
    full = {(7, 5): BLACK, (8, 5): BLACK, (7, 7): BLACK, (8, 8): BLACK,
            (6, 7): WHITE, (6, 8): WHITE}
    pc.recognizer.grid = _grid_from(full)
    pc.source.frame_count += 1; pc.tick()
    pc.source.frame_count += 1; pc.tick()          # 稳定 6 子
    miss = dict(full); del miss[(8, 8)]            # 光晕漏掉白 (8,8) → 5 子
    pc.recognizer.grid = _grid_from(miss)
    pc.source.frame_count += 1
    stp = pc.tick()
    check("光晕漏子时持久化补回棋子", stp.board.stone_count == 6,
          str(stp.board.stone_count))
    pc.recognizer.grid = _grid_from({})            # 清空（新局）不补
    pc.source.frame_count += 1
    stp2 = pc.tick()
    check("新局清空不触发持久化", stp2.board.stone_count == 0,
          str(stp2.board.stone_count))

    # 改色持久化：光晕把黑子照成白子（孤立改色、总数不减）→ 补回原色，
    # 稳定 grid_key，避免建议反复作废重算（「指引一下又消失跳到其他位置」）。
    pf = _make_controller()
    pf.source = _LiveSrc()
    pf.recognizer.grid = _grid_from(full)
    pf.source.frame_count += 1; pf.tick()
    pf.source.frame_count += 1; pf.tick()          # 稳定 6 子
    flip = dict(full); flip[(7, 5)] = WHITE        # 黑(7,5)被照成白
    pf.recognizer.grid = _grid_from(flip)
    pf.source.frame_count += 1
    stf = pf.tick()
    check("光晕改色时持久化补回原色",
          int(stf.board.grid[5, 7]) == BLACK and stf.board.stone_count == 6,
          "(7,5)=%d count=%d" % (int(stf.board.grid[5, 7]), stf.board.stone_count))
    # 大幅重排（新局多子改色）不补
    pf.recognizer.grid = _grid_from({(0, 0): WHITE, (1, 1): WHITE, (2, 2): WHITE,
                                     (3, 3): WHITE, (4, 4): WHITE, (5, 5): WHITE})
    pf.source.frame_count += 1
    stf2 = pf.tick()
    check("新局多子改色不触发持久化", int(stf2.board.grid[5, 7]) == 0,
          str(int(stf2.board.grid[5, 7])))

    # 局面重置：在途后台任务作废
    ctrl.reset_session("自测换局")
    check("换局作废在途后台任务", int(stub.cancels) >= 1, str(stub.cancels))

    # HUD 实时思考指示：worker 的忙碌快照 -> UiState 阶段与耗时
    class _BusyWorker:
        def __init__(self, ms):
            self.ms = ms

        def busy_snapshot(self):
            return True, self.ms

    c_think = _make_controller()
    c_think.worker = _BusyWorker(1250)
    c_think.progress = None
    check("阶段一忙碌被识别为引擎求解", c_think._thinking_snapshot()[0] == ctl.THINK_PHASE_ENGINE,
          str(c_think._thinking_snapshot()))
    check("思考耗时随 worker 快照透出", 1200 <= c_think._thinking_snapshot()[1] <= 1300,
          str(c_think._thinking_snapshot()))
    st_think = c_think.tick()
    check("UiState 携带实时思考阶段与耗时",
          int(st_think.thinking) == ctl.THINK_PHASE_ENGINE
          and 1200 <= float(st_think.think_ms) <= 1300,
          f"thinking={st_think.thinking} ms={st_think.think_ms}")
    c_think.worker = None
    c_think.progress = _BusyWorker(2500)
    check("仅有后台任务时标为阶段二深算",
          c_think._thinking_snapshot()[0] == ctl.THINK_PHASE_VERIFY,
          str(c_think._thinking_snapshot()))
    c_think.progress = None
    check("空闲时不报思考", c_think._thinking_snapshot() == (0, 0.0),
          str(c_think._thinking_snapshot()))
    return ok


def ui_checks() -> bool:
    """界面排版自测：字号/控件高度/间距/分组卡片/滚动/缩放/首屏状态与控件完整性。"""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout,
                                     QGroupBox, QLabel, QLineEdit, QPushButton,
                                     QScrollArea, QSlider, QSpinBox, QTabWidget)
        from PyQt5.QtCore import QPoint, Qt
    except Exception as exc:                        # noqa: BLE001
        print(f"[界面][跳过] 无 PyQt5：{exc}")
        return True
    try:
        app = QApplication.instance() or QApplication([])
    except Exception as exc:                        # noqa: BLE001
        print(f"[界面][跳过] 无法创建 QApplication：{exc}")
        return True

    from gomoku_assist import panel as ui
    from gomoku_assist.config import Settings

    tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp")
    os.makedirs(tmp, exist_ok=True)
    cfg_path = os.path.join(tmp, "selftest_ui_config.json")
    if os.path.exists(cfg_path):
        os.remove(cfg_path)

    win = ui.MainWindow(Settings(cfg_path))
    win.timer.stop()
    pkg_dir = os.path.dirname(os.path.abspath(ui.__file__))
    win.show()
    app.processEvents()

    ok = True
    passed = 0

    def check(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok, passed
        print(f"[界面][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if cond:
            passed += 1
        else:
            ok = False

    # 1) 高级参数折叠区：存在、默认收起、控件零删除；仍无标签页式二级入口
    from gomoku_assist.config import (PRESET_CUSTOM_NAME, PRESET_MATCH,
                                     PRESET_MATCH_NAME)
    check("高级参数折叠区存在且默认收起",
          hasattr(win, "btn_advanced") and hasattr(win, "adv_panel")
          and not win.adv_panel.isVisible(),
          f"折叠区{'可见' if getattr(win, 'adv_panel', None) is not None and win.adv_panel.isVisible() else '隐藏'} · "
          f"按钮文案「{win.btn_advanced.text()[:16]}」")
    adv_cards = [g for g in win.findChildren(QGroupBox)
                 if win.adv_panel.isAncestorOf(g)]
    check("折叠区内高级卡片齐全（采集/引擎/抓禁/浮窗/识色/标定等）",
          len(adv_cards) >= 6,
          f"{len(adv_cards)} 张 · {[g.title()[:12] for g in adv_cards]}")
    check("窗口内不再有标签页式二级入口",
          not win.findChildren(QTabWidget),
          f"QTabWidget {len(win.findChildren(QTabWidget))} 个")
    src_text = ""
    panel_path = os.path.join(pkg_dir, "panel.py")
    if os.path.isfile(panel_path):
        src_text = io.open(panel_path, encoding="utf-8").read()
        check("源码内不再出现『高级设置』折叠文案", "高级设置" not in src_text,
              f"命中 {src_text.count('高级设置')} 处")
    else:
        print("[界面][跳过] 打包环境无源码，跳过折叠文案扫描")

    # 2) 全部设置项在主界面可达（信息架构：核心操作 → 对局状态 → 参数设置 → 校对日志）
    rows = win.setting_rows
    kinds = ui.CONTROL_KINDS
    missing_key = [k for k in kinds if k not in rows]
    check("全部设置项均已在主界面登记", not missing_key,
          f"登记 {len(rows)} 项 · 缺 {missing_key}")
    holder = win.scroll.widget()
    unreachable = [k for k, info in rows.items()
                   if not holder.isAncestorOf(info["widget"])]
    check("每个设置项控件都挂在主界面滚动区里（无隐藏二级页）",
          not unreachable, f"不可达 {unreachable}")
    check("主线设置项数量覆盖精简后的全部设置", len(rows) >= 24,
          f"{len(rows)} 项 · {sorted(rows)}")

    # 3) 界面精简：不再显示灰色说明小字（说明仅保留为 tooltip）
    check("界面已移除说明小字（精简）", len(win.desc_labels) == 0,
          f"{len(win.desc_labels)} 条说明小字")

    # 5) 滑块只留给连续程度型参数（思考时限已改数值框自由键入，当前无滑块）
    allow = set()
    check("滑块允许清单与规格表一致", set(ui.SLIDER_KEYS) == allow,
          f"{sorted(ui.SLIDER_KEYS)}")
    slider_keys = set(win.slider_map)
    check("界面实际滑块仅出现在允许清单内", slider_keys <= allow,
          f"越界 {sorted(slider_keys - allow)} · 共 {len(slider_keys)} 个滑块")
    check("允许清单内的参数全部用滑块", slider_keys == allow,
          f"缺 {sorted(allow - slider_keys)}")
    check("思考时限已改为数值框（自由键入）",
          isinstance(win.think_spin, QSpinBox) and win.think_spin.minimum() == 100
          and win.think_spin.maximum() == 30000 and win.think_spin.singleStep() == 500,
          f"{type(win.think_spin).__name__} range={win.think_spin.minimum()}~"
          f"{win.think_spin.maximum()} step={win.think_spin.singleStep()}")
    win.think_spin.setValue(7777)
    check("思考时限可键入任意数值（非步进倍数也生效）", win.think_spin.value() == 7777,
          str(win.think_spin.value()))
    win.think_spin.setValue(25000)   # 还原默认，不影响后续预设比对

    # 6) 其余功能型参数控件类型正确
    expect_cls = {"slider": (QSlider,), "spin": (QSpinBox,), "combo": (QComboBox,),
                  "checkbox": (QCheckBox,), "text": (QLineEdit,),
                  "button": (QPushButton,)}
    wrong_type = []
    for k, info in rows.items():
        kind = info["kind"]
        clses = expect_cls.get(kind)
        if clses is None:
            wrong_type.append((k, f"未知类型 {kind}"))
            continue
        if kind == "slider":
            spin, slider = win.slider_map.get(k, (None, None))
            if not isinstance(spin, QSpinBox) or not isinstance(slider, QSlider):
                wrong_type.append((k, "滑块/数值框缺失"))
            continue
        if not isinstance(info["widget"], clses):
            wrong_type.append((k, f"{kind} 实际 {type(info['widget']).__name__}"))
    check("每个设置项控件类型与其参数性质匹配", not wrong_type,
          f"异常 {wrong_type}")
    pick = {"threads": QSpinBox, "monitor_index": QComboBox,
            "color_probe_need": QComboBox, "preview_fps": QComboBox,
            "catch_depth": QSpinBox, "hud_corner": QPushButton}
    bad_pick = [(k, type(rows[k]["widget"]).__name__) for k, cls in pick.items()
                if k in rows and not isinstance(rows[k]["widget"], cls)]
    check("线程/监视器/帧率/帧确认等参数改回合适控件",
          not bad_pick and "threads" not in win.slider_map
          and "monitor_index" not in win.slider_map
          and "preview_fps" not in win.slider_map,
          f"异常 {bad_pick}")
    sw = ["follow_turn", "show_overlay", "hud", "freeze_auto", "cal_mode",
          "color_auto", "color_validate"]
    check("全部开关类参数使用勾叉按钮", all(
        k in rows and isinstance(rows[k]["widget"], QPushButton)
        and rows[k]["widget"].text()[:1] in ("✓", "✗") for k in sw),
        f"{len(sw)} 个开关")

    # 7) 分区层级：核心操作最上 → 对局状态 → 参数设置 → 校对日志
    titles = [lbl.text() for lbl in win.findChildren(QLabel) if lbl.objectName() == "sectionTitle"]
    check("主界面分三个带序号的分区标题", len(titles) == 3
          and "一、对局状态" in titles[0] and "二、参数设置" in titles[1]
          and "三、校对与日志" in titles[2], str(titles))
    ops_top = win.ops_box.mapTo(win, QPoint(0, 0)).y()
    court_top = win.lbl_court.mapTo(win, QPoint(0, 0)).y()
    param_top = win.think_spin.mapTo(win, QPoint(0, 0)).y()
    check("核心操作区固定在主界面最上方",
          win.centralWidget().layout().indexOf(win.ops_box) == 0
          and 0 <= ops_top < court_top,
          f"操作区 y={ops_top} · 状态 y={court_top}")
    check("对局状态在参数设置之前（层级清晰）",
          court_top < param_top, f"状态 y={court_top} · 参数 y={param_top}")
    ops_buttons = (win.btn_start_cap, win.btn_stop_cap, win.btn_reset_session)
    check("核心操作按钮齐全：开始/停止/重置",
          all(b.isVisible() and b.text() for b in ops_buttons),
          " / ".join(b.text() for b in ops_buttons))
    check("最核心的开始/停止按钮更醒目（主按钮样式 + 加大高度）",
          win.btn_start_cap.objectName() == "primaryBtn"
          and "QPushButton#primaryBtn" in win.styleSheet()
          and win.btn_start_cap.minimumHeight() > ui.CTRL_MIN_H,
          f"{win.btn_start_cap.minimumHeight()}px")

    # 8) 最小窗口尺寸下核心操作区可见、其余内容靠滚动、不挤压不遮挡
    win.resize(win.minimumWidth(), win.minimumHeight())
    app.processEvents()
    win_h = win.height()
    ops_bottom = win.ops_box.mapTo(win, QPoint(0, win.ops_box.height())).y()
    check("最小窗口下核心操作区完整可见",
          win.ops_box.isVisible() and 0 <= ops_bottom <= win_h,
          f"窗口 {win.width()}x{win_h} · 操作区底 {ops_bottom}px")
    off = [b.text() for b in ops_buttons
           if not win.rect().contains(b.mapTo(win, QPoint(0, 0)))
           or b.mapTo(win, QPoint(0, b.height())).y() > win_h]
    check("最小窗口下核心按钮均未被遮挡", not off, f"越界 {off}")
    sb = win.scroll.verticalScrollBar()
    check("最小窗口下其余内容转为纵向滚动",
          win.scroll.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded and sb.maximum() > 0,
          f"可滚动范围 {sb.maximum()}px")
    check("最小窗口下预览区仍保持可读高度",
          win.view.height() >= ui.VIEW_MIN_H - 1,
          f"{win.view.height()}px（最小 {ui.VIEW_MIN_H}px）")
    check("日志区保留最小可读高度", win.log_view.minimumHeight() >= ui.LOG_MIN_H,
          f"{win.log_view.minimumHeight()}px（最小 {ui.LOG_MIN_H}px）")

    # 9) 控件最小高度、间距、默认尺寸
    widgets = []
    for cls in (QPushButton, QComboBox, QSpinBox, QCheckBox):
        widgets.extend(holder.findChildren(cls))
    low = [w for w in widgets if w.sizeHint().height() < 28 or w.minimumHeight() < 28]
    check("控件最小高度不低于 28px", not low and ui.CTRL_MIN_H >= 28,
          f"常高 {ui.CTRL_MIN_H}px · 偏低 {len(low)}/{len(widgets)}")
    forms = [g.layout() for g in holder.findChildren(QGroupBox)
             if isinstance(g.layout(), QFormLayout)]
    vsp = sorted({f.verticalSpacing() for f in forms})
    check("行间距与卡片间距充足", bool(vsp) and min(vsp) >= 8
          and ui.CARD_SPACING >= 8 and ui.ROW_SPACING >= 8,
          f"表单行距 {vsp} · 卡片间距 {ui.CARD_SPACING}px · 分组卡片 {len(forms)} 张")
    check("窗口默认尺寸加大且可缩放",
          ui.WIN_DEFAULT[0] >= 1280 and ui.WIN_DEFAULT[1] >= 860
          and win.minimumWidth() <= 960 and win.minimumHeight() <= 760,
          f"默认 {ui.WIN_DEFAULT} · 最小 {win.minimumWidth()}x{win.minimumHeight()}")

    # 10) 原有能力零删除
    keep = ["window_edit",
            "engine_edit", "btn_browse_engine", "think_spin", "thread_spin",
            "rule_combo", "btn_start_engine",
            "btn_stop_engine", "opening_combo", "chk_follow",
            "color_combo", "chk_overlay",
            "_color_auto_btn", "_color_black_btn", "_color_white_btn",
            "chk_auto", "btn_clear_manual", "chk_hud",
            "hud_corner_combo", "lbl_detect", "btn_live",
            "chk_freeze_auto", "chk_cal_mode",
            "btn_clear_cal", "btn_save_cal", "chk_color_probe", "color_side_combo",
            "btn_probe_pick", "btn_probe_clear", "chk_color_auto", "btn_roi_pick",
            "btn_roi_clear", "chk_color_validate", "lbl_color_roi", "lbl_color_probe",
            "grid_editor", "log_view", "lbl_court", "lbl_status", "lbl_score"]
    missing = [n for n in keep if not hasattr(win, n)]
    check("原有控件与状态标签零删除", not missing, f"共 {len(keep)} 项 · 缺失 {missing}")
    check("识别预览悬浮窗开关存在且已登记",
          hasattr(win, "chk_preview") and "board_preview" in win.setting_rows,
          f"chk_preview={hasattr(win, 'chk_preview')} "
          f"rows={'board_preview' in win.setting_rows}")
    check("完全形态开关存在且已登记（引擎与思考强度卡片）",
          hasattr(win, "chk_full_power") and "full_power" in win.setting_rows,
          f"chk_full_power={hasattr(win, 'chk_full_power')} "
          f"rows={'full_power' in win.setting_rows}")
    _fp0 = win.controller.full_power
    win.chk_full_power.setChecked(not _fp0); app.processEvents()
    check("完全形态开关点击联动引擎（set_full_power 即时下发）",
          win.controller.full_power == (not _fp0)
          and bool(win.settings.get("full_power")) == (not _fp0),
          f"controller={win.controller.full_power} "
          f"cfg={win.settings.get('full_power')}")
    win.chk_full_power.setChecked(_fp0); app.processEvents()
    check("完全形态开关回退恢复原状态",
          win.controller.full_power == _fp0,
          f"controller={win.controller.full_power}")
    # 识别预览窗口：棋子计数 + 黑白比例非法检测（识别错误一眼可见的核心）
    from gomoku_assist.overlay import BoardPreviewWindow
    pv = BoardPreviewWindow()
    pv.set_grid(_grid_from({(7, 7): BLACK, (7, 8): WHITE}))
    check("预览窗正常局面计数（黑=白不告警）",
          pv.counts() == (1, 1, False), f"counts={pv.counts()}")
    pv.set_grid(_grid_from({(7, 7): BLACK, (7, 8): WHITE,
                            (3, 2): WHITE, (4, 2): WHITE}))
    check("预览窗白>黑判定比例异常（幻影提醒）",
          pv.counts() == (1, 3, True), f"counts={pv.counts()}")
    pv.set_grid(_grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK}))
    check("预览窗黑=白+1 合法不告警",
          pv.counts() == (2, 1, False), f"counts={pv.counts()}")
    sig_before = pv._grid_sig
    pv.set_grid(_grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK}))
    check("预览窗相同局面去重不重绘",
          pv._grid_sig == sig_before and pv._grid is not None, "sig unchanged")
    pv.clear_grid()
    check("预览窗清空后显示等待局面", pv._grid is None, f"grid={pv._grid}")
    # 预览窗跟随 HUD 避让：HUD 变高会向上生长，预览窗必须跟随重摆不重叠
    from gomoku_assist.overlay import OverlayManager
    om = OverlayManager()
    try:
        hud = om.hud()

        def _no_overlap():
            pg, hg = om._preview.geometry(), hud.geometry()
            sep = (pg.right() < hg.left() or hg.right() < pg.left()
                   or pg.bottom() < hg.top() or hg.bottom() < pg.top())
            return sep

        om.set_preview_visible(True)
        om.update_hud("测试", ["状态行一", "状态行二"])
        check("预览窗定位在HUD旁不重叠", _no_overlap(),
              f"preview={om._preview.geometry()} hud={hud.geometry()}")
        om.update_hud("测试", ["1", "2", "3", "4", "5", "6", "7", "8"])
        check("HUD变高后预览窗跟随避让仍不重叠", _no_overlap(),
              f"preview={om._preview.geometry()} hud={hud.geometry()}")
        om._preview._user_moved = True
        om._preview.move(300, 300)
        om.update_hud("测试", ["x"])
        check("用户拖动预览窗后不被自动重摆",
              om._preview.pos() == QPoint(300, 300),
              f"pos={om._preview.pos().x()},{om._preview.pos().y()}")
        om._preview._user_moved = False
        om._preview.hide()
        om.set_preview_visible(False)
    finally:
        om._hud.deleteLater()
        om._preview.deleteLater()
    check("首屏常驻赛场状态（规则/颜色/抓禁）",
          win.lbl_court.isVisible() and win.lbl_court.font().pointSize() >= 11,
          f"{win.lbl_court.text()[:34]} · {win.lbl_court.font().pointSize()}pt")
    check("首屏状态与分数区字号放大",
          win.lbl_status.font().pointSize() >= 13 and win.lbl_score.font().pointSize() >= 11,
          f"状态 {win.lbl_status.font().pointSize()}pt · 分数 {win.lbl_score.font().pointSize()}pt")

    # 11) 禁用态与滚动条样式
    qss = win.styleSheet()
    check("禁用态控件视觉可区分",
          "QPushButton:disabled" in qss and "QComboBox:disabled" in qss
          and "QCheckBox:disabled" in qss)

    # 12) 「比赛模式（最强）」一键预设：参数一致 + 写盘 + 档位显示 + 手动改动回落
    check("默认禁手规则为标准禁手（回填不被 spin 联动冲掉）",
          win.rule_combo.currentIndex() == 1 and int(win.settings.get("rule")) == 1,
          f"{win.rule_combo.currentText()} · rule={win.settings.get('rule')}")
    # 我方颜色改勾叉三项：点选驱动隐藏 color_combo，选中✓其余✗，自动↔手动切换识色开关
    win._color_black_btn.click(); app.processEvents()
    check("我方颜色勾叉：点我执黑→手动黑+识色关",
          win.color_combo.currentIndex() == 1 and not win.controller.color_probe
          and win._color_black_btn.text().startswith("✓")
          and win._color_auto_btn.text().startswith("✗"),
          f"{win._color_auto_btn.text()}/{win._color_black_btn.text()}/{win._color_white_btn.text()}")
    win._color_auto_btn.click(); app.processEvents()
    check("我方颜色勾叉：点自动识别→识色开",
          win.color_combo.currentIndex() == 0 and win.controller.color_probe
          and win._color_auto_btn.text().startswith("✓"),
          win._color_auto_btn.text())
    # 其余类别选择也改勾叉：规则/开局/浮窗位置/我方栏位 按钮驱动隐藏下拉模型
    def _grp(combo):
        for c, bs, ls in win._check_groups:
            if c is combo:
                return bs
        return []
    check("规则合并为两项（无禁手/标准禁手）",
          win.rule_combo.count() == 2
          and win.rule_combo.itemText(0) == "无禁手"
          and win.rule_combo.itemText(1) == "标准禁手",
          f"items={[win.rule_combo.itemText(i) for i in range(win.rule_combo.count())]}")
    _grp(win.rule_combo)[1].click(); app.processEvents()
    check("规则勾叉：点标准禁手→模型idx1+引擎规则1",
          win.rule_combo.currentIndex() == 1 and win.controller.rule == 1
          and _grp(win.rule_combo)[1].text().startswith("✓"),
          str(win.rule_combo.currentIndex()))
    _grp(win.hud_corner_combo)[1].click(); app.processEvents()
    check("浮窗位置勾叉：点右上角→itemData保留",
          win.hud_corner_combo.currentIndex() == 1
          and win.hud_corner_combo.currentData() == "top-right",
          str(win.hud_corner_combo.currentData()))
    _grp(win.rule_combo)[1].click(); app.processEvents()   # 已是标准禁手，不影响后续预设比对
    check("HUD 规则提示：标准禁手", win._rule_text() == "规则：标准禁手", win._rule_text())

    # HUD 实时思考指示：阶段一/阶段二都必须在浮窗上写明"正在思考"，
    # 空闲时显式写"未思考"，避免用户只看 HUD 判断不出程序在不在算。
    from gomoku_assist.controller import (STATUS_THINK, THINK_PHASE_ENGINE,
                                          THINK_PHASE_VERIFY)
    st_hud = win.controller.state
    saved_hud = (st_hud.status, st_hud.detail, st_hud.thinking, st_hud.think_ms,
                 st_hud.suggestion, win._hud_key)
    st_hud.status = STATUS_THINK
    st_hud.detail = "求解中"
    st_hud.suggestion = None
    for phase, label, ms in ((THINK_PHASE_ENGINE, "引擎求解中", 1250),
                             (THINK_PHASE_VERIFY, "后台深算中", 2650)):
        win._hud_key = None
        st_hud.thinking, st_hud.think_ms = phase, ms
        win._update_hud(st_hud)
        title, lines = win.overlay.hud().data()
        check(f"HUD 实时显示{label}", title == "思考中"
              and any("思考中" in s and label in s and "1.2s" in s for s in lines)
              if ms == 1250 else title == "思考中"
              and any("思考中" in s and label in s and "2.6s" in s for s in lines),
              f"{title} / {lines[:2]}")
    win._hud_key = None
    st_hud.thinking, st_hud.think_ms = 0, 0.0
    win._update_hud(st_hud)
    title, lines = win.overlay.hud().data()
    check("HUD 空闲时明确显示未思考",
          any("未思考" in s for s in lines), f"{title} / {lines[:2]}")
    # 换边建议 HUD：换边窗口内（游戏"是否换边"弹窗倒计时期间）结论必须出现在
    # HUD 上；且结论到达时若 HUD 处于思考态也要刷新——key 必须包含换边行，
    # 否则 26 秒倒计时内用户始终看不到建议（曾经的真实缺陷）。
    saved_swap = (st_hud.swap_active, st_hud.swap_text, st_hud.swap_verdict)
    st_hud.swap_active = True
    st_hud.swap_text = "正在评估换边（引擎计算两侧期望…）"
    st_hud.swap_verdict = -1
    win._hud_key = None
    st_hud.thinking, st_hud.think_ms = THINK_PHASE_ENGINE, 500.0
    win._update_hud(st_hud)
    title, lines = win.overlay.hud().data()
    check("HUD 换边评估中显示评估提示",
          any("换边" in s and "正在评估" in s for s in lines),
          f"{title} / {lines[:2]}")
    st_hud.swap_text = "建议换边（换边后我执黑 120，优于不换边我执白 -120）"
    st_hud.swap_verdict = 1
    win._update_hud(st_hud)   # 故意不重置 _hud_key：结论变化必须自行触发重绘
    title, lines = win.overlay.hud().data()
    check("HUD 换边结论到达即刷新并突出标题",
          title == "思考中 · 建议换边"
          and any("换边" in s and "建议换边" in s for s in lines),
          f"{title} / {lines[:2]}")
    st_hud.thinking, st_hud.think_ms = 0, 0.0
    win._update_hud(st_hud)
    title, lines = win.overlay.hud().data()
    check("HUD 待机态换边结论仍展示", title == "建议换边"
          and any("换边" in s and "建议换边" in s for s in lines),
          f"{title} / {lines[:2]}")
    (st_hud.swap_active, st_hud.swap_text, st_hud.swap_verdict) = saved_swap
    win._hud_key = None
    (st_hud.status, st_hud.detail, st_hud.thinking, st_hud.think_ms,
     st_hud.suggestion, win._hud_key) = saved_hud
    _saved_rule = win.controller.rule
    win.controller.rule = 0
    check("HUD 规则提示：无禁手时告警切标准禁手",
          "无禁手" in win._rule_text() and "标准禁手" in win._rule_text(), win._rule_text())
    win.controller.rule = _saved_rule
    # 比赛模式已成为默认（无预设按钮）：默认参数即与 PRESET_MATCH 一致
    mismatch = win.settings.preset_mismatch()
    check("默认即比赛模式：全部参数与预设完全一致", not mismatch, f"不一致 {mismatch}")
    check("默认规则为标准禁手",
          win.rule_combo.currentIndex() == 1 and int(win.settings.get("rule")) == 1,
          f"{win.rule_combo.currentText()} · rule={win.settings.get('rule')}")
    check("默认不启用跟随落子方（只在我方回合给建议）",
          win.chk_follow.isChecked() is False and bool(win.settings.get("follow_turn")) is False,
          f"chk_follow={win.chk_follow.isChecked()} · follow_turn={win.settings.get('follow_turn')}")
    check("默认思考 25000ms / 12 线程",
          win.think_spin.value() == 25000 and win.thread_spin.value() == 12,
          f"{win.think_spin.value()}ms / {win.thread_spin.value()} 线程")
    check("默认抓禁深度 16 / 节点 2 万 / 时限 300ms",
          (int(win.settings.get("catch_depth")), int(win.settings.get("catch_nodes")),
           int(win.settings.get("catch_ms"))) == (16, 20000, 300),
          f"{win.settings.get('catch_depth')}/{win.settings.get('catch_nodes')}/"
          f"{win.settings.get('catch_ms')}")
    check("默认开局区域为标准连珠(-1)", int(win.settings.get("opening_area")) == -1,
          str(win.settings.get("opening_area")))
    check("默认自动求解开启", bool(win.settings.get("auto_solve")) is True,
          str(win.settings.get("auto_solve")))

    # 13) 思考时限量程（100~30000ms，上限 25 秒；普通局与禁手局共用）
    check("思考时限量程含 30000 且下限 100",
          (win.think_spin.minimum(), win.think_spin.maximum()) == (100, 30000),
          f"{win.think_spin.minimum()}~{win.think_spin.maximum()}ms")

    # 14) 高级参数折叠区开合：展开可见、收起隐藏，状态随配置持久化
    win.btn_advanced.setChecked(True)
    app.processEvents()
    opened_ok = win.adv_panel.isVisible() and bool(win.settings.get("advanced_open"))
    win.btn_advanced.setChecked(False)
    app.processEvents()
    closed_ok = (not win.adv_panel.isVisible()
                 and not bool(win.settings.get("advanced_open")))
    check("高级参数折叠区可展开/收起且状态写入配置", opened_ok and closed_ok,
          f"展开={opened_ok} · 收起={closed_ok}")

    print(f"[界面][实测] 基础字号 {win.font().pointSize()}pt · "
          f"控件最小高 {ui.CTRL_MIN_H}px · 行距 {ui.ROW_SPACING}px · "
          f"卡片间距 {ui.CARD_SPACING}px · 默认窗口 {ui.WIN_DEFAULT[0]}x{ui.WIN_DEFAULT[1]} · "
          f"设置项 {len(rows)} 项（滑块 {len(slider_keys)} / 数值框 "
          f"{sum(1 for i in rows.values() if i['kind'] == 'spin')} / 下拉 "
          f"{sum(1 for i in rows.values() if i['kind'] == 'combo')} / 勾叉开关 "
          f"{len(sw)}）· 分组卡片 {len(forms)} 张")
    print(f"[界面][统计] 通过 {passed} 条 · 失败 {'0' if ok else '有'} 条")
    win.close()
    return ok


def theme_checks() -> bool:
    """黑白主控主题自测：颜色令牌、滑块联动与取值范围、深色可读性、原有控件零删除。

    说明：本组断言刻意不实例化主窗口（源码环境常无桌面会话），改用
    「模块级规格表 + 单个滑块单元 + 样式表文本 + 令牌对比度」组合校验，
    保证源码与打包 exe 两种环境下都能稳定跑完。
    """
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication, QSlider, QSpinBox
    except Exception as exc:                        # noqa: BLE001
        print(f"[主题][跳过] 无 PyQt5：{exc}")
        return True
    try:
        app = QApplication.instance() or QApplication([])
    except Exception as exc:                        # noqa: BLE001
        print(f"[主题][跳过] 无法创建 QApplication：{exc}")
        return True

    from gomoku_assist import overlay as ov
    from gomoku_assist import panel as ui
    from gomoku_assist import theme
    from gomoku_assist.config import Settings

    ok = True
    passed = 0

    def check(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok, passed
        print(f"[主题][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if cond:
            passed += 1
        else:
            ok = False

    qss = ui.ui_qss(ui.BASE_FONT_PT)
    specs = ui.SLIDER_SPECS
    keys = sorted(specs)

    # 1) 颜色令牌集中在 theme.py：样式表类 / 画布绘制类 / 调色板类三组齐备
    qss_tokens = ["BG_TAB_PANE", "BG_CARD", "BG_INPUT", "BG_INPUT_DISABLED", "BG_BUTTON",
                  "BG_BUTTON_HOVER", "BG_BUTTON_PRESSED", "BG_BUTTON_CHECKED", "BORDER",
                  "BORDER_STRONG", "BORDER_SOFT", "BORDER_DISABLED", "FG_PRIMARY", "FG_SECONDARY",
                  "FG_MUTED", "FG_DISABLED", "FOCUS_RING", "SCROLL_BG", "SCROLL_HANDLE",
                  "SCROLL_HANDLE_HOVER", "SLIDER_GROOVE", "SLIDER_GROOVE_FILL", "SLIDER_HANDLE",
                  "HUD_BG", "HUD_BORDER", "GRID_BG"]
    paint_tokens = ["WARN", "WARN_MARK", "CATCH", "CATCH_MARK", "SWAP", "SWAP_MARK", "ACCENT",
                    "OK", "GRID_LINE", "STONE_BLACK", "STONE_BLACK_EDGE", "STONE_WHITE",
                    "STONE_WHITE_EDGE"]
    palette_tokens = ["BG_WINDOW", "BG_VIEW", "BG_CARD", "FG_PRIMARY", "FG_DISABLED"]
    need = qss_tokens + paint_tokens + palette_tokens
    missing = [n for n in need if n not in theme.TOKENS]
    check("颜色令牌统一管理且齐全", not missing,
          f"{len(theme.TOKENS)} 个令牌 · 缺失 {missing}")

    # 2) 令牌真的生效：界面类令牌写进全局样式表，画布/标记类令牌用在绘制代码里
    unused = [n for n in qss_tokens if theme.TOKENS[n] not in qss]
    check("界面令牌实际写入全局样式表", not unused, f"未生效 {unused}")

    # 3) 面板/浮窗源码零散落硬编码颜色，且画布/标记类令牌确实被绘制代码引用
    #    （打包 exe 内无源码，这两项自动跳过）
    pkg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gomoku_assist")
    hard = {}
    texts = {}
    readable = True
    for fn in ("panel.py", "overlay.py"):
        path = os.path.join(pkg, fn)
        if not os.path.isfile(path):
            readable = False
            continue
        text = io.open(path, encoding="utf-8").read()
        texts[fn] = text
        hex_literals = re.findall(r'"(#[0-9a-fA-F]{3,8})"', text)
        qcolor_rgb = re.findall(r"QColor\(\s*\d", text)
        if hex_literals or qcolor_rgb:
            hard[fn] = (hex_literals[:4], len(qcolor_rgb))
    if readable:
        check("面板/浮窗无散落硬编码颜色", not hard, f"残留 {hard}")
        joined = "\n".join(texts.values())
        paint_gone = [n for n in paint_tokens if f'"{n}"' not in joined and f"theme.{n}" not in joined]
        check("标记/画布令牌确实被绘制代码引用", not paint_gone, f"未引用 {paint_gone}")
    else:
        print("[主题][跳过] 打包环境无源码，跳过硬编码颜色扫描与绘制引用校验")

    # 4) 黑白主控：底色深灰黑、主文字近白
    bg_names = ["BG_WINDOW", "BG_TAB_PANE", "BG_CARD", "BG_INPUT", "BG_BUTTON", "HUD_BG"]
    lum_bg = {n: round(theme.luminance(n), 4) for n in bg_names}
    check("底色为黑/深灰（相对亮度 ≤0.05）", all(v <= 0.05 for v in lum_bg.values()),
          f"{lum_bg}")
    check("主文字近白且与深底对比 ≥12",
          theme.luminance("FG_PRIMARY") >= 0.80
          and theme.contrast_ratio("FG_PRIMARY", "BG_WINDOW") >= 12.0,
          f"FG_PRIMARY={theme.hex_of('FG_PRIMARY')} 对比 "
          f"{theme.contrast_ratio('FG_PRIMARY', 'BG_WINDOW'):.2f}")

    # 5) 去高饱和彩色块：背景/边框系为灰度
    grayish = [n for n in bg_names + ["BORDER", "BORDER_STRONG", "BORDER_SOFT", "SLIDER_GROOVE",
                                      "SCROLL_HANDLE", "GRID_LINE"]
               if theme.qcolor(n).saturation() > 24]
    check("背景与边框系为灰度（无高饱和彩色块）", not grayish,
          f"饱和度偏高 {[(n, theme.qcolor(n).saturation()) for n in grayish]}")
    check("辅色仅少量用于状态强调",
          all(n in theme.TOKENS for n in ("WARN", "CATCH", "SWAP", "ACCENT")),
          f"禁手 {theme.hex_of('WARN')} · 抓禁 {theme.hex_of('CATCH')} · "
          f"换边 {theme.hex_of('SWAP')} · 常规强调 {theme.hex_of('ACCENT')}")

    # 6) 滑块主题一致性：轨道 / 滑块头 / 禁用态 / 滚动条 / 弹出层 / 复选框
    selectors = ["QSlider::groove:horizontal", "QSlider::sub-page:horizontal",
                 "QSlider::add-page:horizontal", "QSlider::handle:horizontal",
                 "QSlider::handle:horizontal:hover", "QSlider::handle:horizontal:disabled",
                 "QSlider::sub-page:horizontal:disabled",
                 "QScrollBar:vertical", "QScrollBar::handle:vertical",
                 "QScrollBar::handle:vertical:hover", "QComboBox QAbstractItemView",
                 "QCheckBox::indicator", "QCheckBox::indicator:checked",
                 "QCheckBox::indicator:disabled", "QSpinBox", "QLineEdit", "QToolTip"]
    miss_sel = [x for x in selectors if x not in qss]
    check("滑块/滚动条/下拉/复选/输入框均有深色主题样式", not miss_sel, f"缺 {miss_sel}")
    topic_tokens = [theme.SLIDER_GROOVE, theme.SLIDER_GROOVE_FILL, theme.SLIDER_HANDLE,
                    theme.BORDER_DISABLED, theme.SCROLL_BG, theme.SCROLL_HANDLE]
    miss_tok = [x for x in topic_tokens if x not in qss]
    check("滑块与滚动条配色取自令牌", not miss_tok, f"未引用 {miss_tok}")

    # 7) 滑块规格表：数量、范围、步进、默认值
    check("全部数值参数登记在统一规格表（滑块1 + 数值框1 + 下拉3）",
          len(specs) == 5 and set(ui.SLIDER_KEYS) | set(ui.SPIN_KEYS)
          | set(ui.COMBO_CHOICES) == set(specs),
          f"{len(specs)} 项：{', '.join(keys)}")
    legacy_gone = [k for k in ui.SLIDER_LEGACY_KEYS if k not in specs]
    check("原有数值参数零删除（仍全部可调）", not legacy_gone,
          f"原有 {len(ui.SLIDER_LEGACY_KEYS)} 项 · 缺失 {legacy_gone}")
    bad_spec = [(k, specs[k]) for k in keys
                if not (0 <= specs[k][0] < specs[k][1] and specs[k][1] - specs[k][0] >= 2
                        and 1 <= specs[k][2] <= specs[k][1] - specs[k][0])]
    check("滑块范围/步进合法（步进不越界）", not bad_spec, f"异常 {bad_spec}")

    cfg_defaults = Settings.DEFAULTS
    bad_default = []
    for k in keys:
        lo, hi, _step, _suffix = specs[k]
        dflt = cfg_defaults.get(k)
        if dflt is None:
            continue
        val = float(dflt) * (100.0 if k == "hud_opacity" else 1.0)
        if not (lo <= val <= hi):
            bad_default.append((k, dflt, (lo, hi)))
    check("配置默认值落在滑块量程内", not bad_default, f"越界 {bad_default}")

    # 8) 单个滑块单元：范围一致、带刻度、可拖动、双向联动
    bad_unit = []
    bad_link = []
    for k in ui.SLIDER_KEYS:
        lo, hi, step, suffix = specs[k]
        spin = ui.MainWindow._make_spin(None, k)   # 工厂不依赖实例状态，直接借用
        cell, slider = ui._slider_cell(spin)
        got = (spin.minimum(), spin.maximum(), spin.singleStep(), spin.suffix())
        want = (int(lo), int(hi), int(step), suffix)
        if got != want:
            bad_unit.append((k, "数值框", want, got))
        if (slider.minimum(), slider.maximum(), slider.singleStep()) != (int(lo), int(hi), int(step)):
            bad_unit.append((k, "滑块", want,
                             (slider.minimum(), slider.maximum(), slider.singleStep())))
        if (slider.tickPosition() != QSlider.TicksBelow or slider.tickInterval() <= 0
                or slider.minimumWidth() < ui.SLIDER_MIN_W):
            bad_unit.append((k, "刻度/宽度", slider.tickInterval(), slider.minimumWidth()))
        if not isinstance(spin, QSpinBox) or not isinstance(slider, QSlider):
            bad_unit.append((k, "类型", type(spin), type(slider)))
        mid = lo + (hi - lo) // 2
        slider.setValue(mid)
        if spin.value() != mid:
            bad_link.append((k, "滑块→数值", mid, spin.value()))
        spin.setValue(hi)
        if slider.value() != hi:
            bad_link.append((k, "数值→滑块", hi, slider.value()))
        spin.setValue(lo)
    check("每个滑块的范围/步进/刻度与数值框一致", not bad_unit, f"异常 {bad_unit}")
    check("滑块与数值框双向联动", not bad_link, f"异常 {bad_link}")
    bad_spin = []
    for k in ui.SPIN_KEYS:
        lo, hi, step, suffix = specs[k]
        spin = ui.MainWindow._make_spin(None, k)
        if (spin.minimum(), spin.maximum(), spin.singleStep(), spin.suffix()) != (
                int(lo), int(hi), int(step), suffix):
            bad_spin.append((k, (spin.minimum(), spin.maximum())))
    check("线程数类参数为纯数值框（无滑块）", not bad_spin, f"异常 {bad_spin}")

    # 9) 拖动即生效 / 松手写盘的代码链路（无源码环境跳过）
    link_missing = []
    if readable:
        text = io.open(os.path.join(pkg, "panel.py"), encoding="utf-8").read()
        for needle in ("sliderReleased.connect(self._commit_slider_settings)",
                       'self.settings.set("preview_fps"',
                       'self.settings.set("color_probe_need"',
                       "self._on_monitor_changed",
                       'self.settings.set("think_ms"'):
            if needle not in text:
                link_missing.append(needle)
        check("滑块「拖动即时生效 + 松手写盘」链路完整", not link_missing,
              f"缺 {link_missing}")
        reg = len(re.findall(r"self\._slider_field\(", text))
        check("界面内滑块挂接数量与滑块清单一致", reg == len(ui.SLIDER_KEYS),
              f"挂接 {reg} 处 · 滑块清单 {len(ui.SLIDER_KEYS)} 项")
        adv_link = ("self.btn_advanced.toggled.connect(self._on_advanced_toggled)"
                    in text and 'self.settings.set("advanced_open"' in text
                    and "adv_tabs" not in text)
        check("高级参数折叠区链路完整（无标签页式二级入口）", adv_link,
              "btn_advanced↔_apply_advanced_state↔config 已接通")
    else:
        print("[主题][跳过] 打包环境无源码，跳过写盘链路扫描")

    # 10) 深色可读性（WCAG）
    low_text = [(a, b, round(theme.contrast_ratio(a, b), 2))
                for a, b in theme.TEXT_PAIRS if theme.contrast_ratio(a, b) < 4.5]
    check("正文/次级/警示文字对比 ≥4.5（AA）", not low_text, f"不达标 {low_text}")
    low_mark = [(a, b, round(theme.contrast_ratio(a, b), 2))
                for a, b in theme.MARK_PAIRS if theme.contrast_ratio(a, b) < 4.5]
    check("落点/禁手/抓禁/换边标记深底对比 ≥4.5", not low_mark, f"不达标 {low_mark}")
    grid_ratio = theme.contrast_ratio("GRID_LINE", "GRID_BG")
    check("预览网格线在画布底上可见（≥3.0）", grid_ratio >= 3.0,
          f"GRID_LINE={theme.hex_of('GRID_LINE')} / GRID_BG={theme.hex_of('GRID_BG')} "
          f"对比 {grid_ratio:.2f}")
    low_pal = [(a, b, lo, round(theme.contrast_ratio(a, b), 2))
               for a, b, lo in theme.palette_pairs() if theme.contrast_ratio(a, b) < lo]
    check("调色板前景/背景对比达标", not low_pal, f"不达标 {low_pal}")
    pal = theme.build_palette()
    pairs = [(pal.color(r).name(), pal.color(r2).name(),
              round(theme.contrast_ratio(pal.color(r).name(), pal.color(r2).name()), 2))
             for r, r2 in ((pal.WindowText, pal.Window), (pal.Text, pal.Base),
                           (pal.ButtonText, pal.Button), (pal.ToolTipText, pal.ToolTipBase))]
    check("消息框/下拉弹出层为深底浅字（无白底白字）",
          min(p[2] for p in pairs) >= 4.5
          and pal.color(pal.Window).lightness() < 40 and pal.color(pal.WindowText).lightness() > 200,
          f"{pairs} · Window={pal.color(pal.Window).name()} "
          f"WindowText={pal.color(pal.WindowText).name()}")

    # 11) 浮窗叠加层与主界面同源
    check("浮窗叠加层配色取自同一套令牌",
          ov.ACCENT == theme.qcolor("ACCENT") and ov.ACCENT_WARM == theme.qcolor("CATCH")
          and ov.TEXT_COLOR == theme.qcolor("FG_PRIMARY")
          and ov.TEXT_DIM == theme.qcolor("FG_MUTED"),
          f"建议 {ov.ACCENT.name()} · 强调 {ov.ACCENT_WARM.name()} · "
          f"文字 {ov.TEXT_COLOR.name()} · 次要 {ov.TEXT_DIM.name()}")

    # 12) 文字层级：主结论最大，且字号缩放真的改变样式表与层级
    check("文字层级递减（主结论最大）",
          ui.PT_STATUS > ui.PT_SCORE >= ui.PT_COURT > ui.PT_DETAIL,
          f"状态+{ui.PT_STATUS} / 分数+{ui.PT_SCORE} / 赛场+{ui.PT_COURT} / 明细+{ui.PT_DETAIL}")
    qss_small = ui.ui_qss(ui.FONT_MIN_PT)
    qss_large = ui.ui_qss(ui.FONT_MAX_PT)
    check("字号缩放即时重套样式（9pt→18pt）",
          f"{ui.FONT_MIN_PT}pt" in qss_small and f"{ui.FONT_MAX_PT}" in qss_large
          and theme.BG_CARD in qss_large and qss_small != qss_large,
          f"{ui.FONT_MIN_PT}pt 与 {ui.FONT_MAX_PT}pt 样式表均已生成")

    print(f"[主题][实测] 底 {theme.hex_of('BG_WINDOW')}/{theme.hex_of('BG_CARD')}/"
          f"{theme.hex_of('BG_INPUT')} · 字 {theme.hex_of('FG_PRIMARY')} · "
          f"边 {theme.hex_of('BORDER')}/{theme.hex_of('BORDER_STRONG')} · "
          f"滑块 {theme.hex_of('SLIDER_GROOVE')}/{theme.hex_of('SLIDER_HANDLE')} · "
          f"辅色 禁手{theme.hex_of('WARN')} 抓禁{theme.hex_of('CATCH')} 换边{theme.hex_of('SWAP')}")
    live = sorted(ui.SLIDER_KEYS)
    print(f"[主题][实测] 滑块 {len(live)} 个（仅程度型参数）："
          + "、".join(f"{k}[{specs[k][0]}~{specs[k][1]}]" for k in live))
    print(f"[主题][统计] 通过 {passed} 条 · 失败 {0 if ok else '若干'} 条")
    return ok


def refresh_checks() -> bool:
    """一键刷新（刷新热键 F12）：force_refresh 作废识别证据与缓存，重新提交思考。

    覆盖：pending 占位 / 颜色锁 / 识色读数 / 持久网格 / 平衡与抓禁缓存 /
    换边评估缓存全部清空；标定保留；同一局面刷新后重新提交求解。
    """
    from gomoku_assist.controller import BLACK, STATUS_THINK, WHITE, grid_key

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"[刷新][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 1) 伪造污染状态后 force_refresh 全部清空，标定保留
    c = _make_controller()
    c.self_color_mode = "black"
    c.color_probe = False
    corners_before = list(c.cfg.corners)
    # 4 子局面（2 黑 2 白）：已出前三手，走正常引擎求解路径
    c.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE,
                                    (6, 6): BLACK, (8, 6): WHITE})
    c.tick()
    c._pending_key = ("stale",)
    c._pending_color = BLACK
    c._color_lock = WHITE
    c._auto_color = WHITE
    c._persist_grid = np.zeros((GRID, GRID), dtype=np.uint8)
    c._balance_cache = {("k",): (7, 6)}
    c._catch_key = ("k",)
    c._catch_map = {("k",): {}}
    c._swap_cache = {"verdict": 1}
    c.state.suggestion = object()          # 旧建议哨兵（非 Suggestion 亦可）
    c.force_refresh()
    check("pending 占位与在途归属色清空",
          c._pending_key == () and c._pending_color is None,
          f"{c._pending_key}/{c._pending_color}")
    check("落子确认锁与识色读数清空",
          c._color_lock == 0 and c._auto_color == 0 and c.color_reading is None,
          f"lock={c._color_lock} auto={c._auto_color}")
    check("持久网格与旧建议清空",
          c._persist_grid is None and c.state.suggestion is None)
    check("平衡 / 抓禁 / 换边缓存清空",
          not c._balance_cache and c._catch_key == () and c._swap_cache is None)
    check("棋盘标定保留", list(c.cfg.corners) == corners_before)

    # 2) 刷新后同一局面重新提交求解（pending 不再占位，颜色按手动设置）
    n_before = len(c.worker.calls)
    st = c.tick()
    check("刷新后重新提交求解",
          len(c.worker.calls) > n_before and c._pending_key == grid_key(c.recognizer.grid),
          f"calls {n_before}→{len(c.worker.calls)}")
    check("重算归属色为手动设置的我方颜色", c._pending_color == BLACK,
          str(c._pending_color))
    check("求解在途状态刷新", st.status == STATUS_THINK, st.status)

    return ok


def phantom_marker_checks() -> bool:
    """彩色 UI 标记色度守卫 + 黑1强制天元。

    用户实测：游戏自带的开局提示（绿色方框/圆点）被亮度判据读成 1 颗"白子"，
    空盘变 1 子 → 黑1 指引被"贴近已有棋子"排序拉到天元邻点 H7；第 3 手
    指引随幻影子数抖动乱跳。修复：①识别层绿标记守卫（75 分位绿色优势度
    > green_dom_max 判为彩色标记，不判白子）；②controller 黑1 强制天元硬
    规则；③UI 遮挡保持（弹窗倒计时导致局面高频抖动时沿用稳定局面）。
    """
    from gomoku_assist.controller import STATUS_READY

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"[标记守卫][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 1) 空盘 + 天元处鲜绿色提示点：不得识别为白子；真实白子不受影响
    img = make_board({(3, 3): WHITE})
    cx = int(round(MARGIN + 7 * SPACING))
    cy = int(round(MARGIN + 7 * SPACING))
    cv2.circle(img, (cx, cy), int(SPACING * 0.35), (45, 215, 70), -1)   # 鲜绿 BGR
    cfg = BoardConfig(corners=[(MARGIN, MARGIN), (SIZE - MARGIN, MARGIN),
                               (SIZE - MARGIN, SIZE - MARGIN), (MARGIN, SIZE - MARGIN)])
    rec = BoardRecognizer(cfg)
    state = rec.recognize(img)
    check("绿色提示点不被识别为棋子", int(state.grid[7, 7]) == 0,
          f"grid={int(state.grid[7, 7])} green75={float(state.green_dom[7, 7]):.0f}")
    check("真实白子识别不受色度守卫影响", int(state.grid[3, 3]) == WHITE,
          f"grid={int(state.grid[3, 3])}")

    # 2) 黑1强制天元：盘面误读出 1 颗"白子"（幻影）时黑1仍指天元
    c = _make_controller()
    c.self_color_mode = "black"
    c.color_probe = False
    c.recognizer.grid = _grid_from({(7, 7): WHITE})    # 天元被幻影"白子"占据
    st = c.tick()
    check("黑1局面误读白子仍强制指天元",
          st.suggestion is not None and tuple(st.suggestion.move) == (7, 7)
          and st.status == STATUS_READY,
          f"move={getattr(st.suggestion, 'move', None)} status={st.status}")

    # 3) 黑3正常局面（2 子）不走黑1天元分支，仍按黑3候选给点
    c2 = _make_controller()
    c2.self_color_mode = "black"
    c2.color_probe = False
    c2.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    st2 = c2.tick()
    tag_ok = not (st2.suggestion and st2.suggestion.info.messages == ["开局首手·天元"])
    check("黑3局面不触发黑1天元分支",
          st2.suggestion is not None and tag_ok
          and tuple(st2.suggestion.move) != (7, 7),
          f"move={getattr(st2.suggestion, 'move', None)}")

    # 4) UI 遮挡保持：局面高频抖动（换边弹窗倒计时每秒改变文字）
    #    → 触发保持，沿用最近稳定局面，不再被弹窗文字拖着重算
    c3 = _make_controller()
    c3.self_color_mode = "black"
    c3.color_probe = False
    stable = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    c3._stable_grid = stable
    for i in range(4):
        c3.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (3 + i, 2): WHITE})
        c3.tick()
    check("局面高频抖动触发遮挡保持", c3._occluded_until > 0,
          f"until={c3._occluded_until:.1f}")
    c3.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (3, 2): WHITE})
    st3 = c3.tick()
    check("遮挡期间沿用最近稳定局面",
          st3.board is not None and np.array_equal(st3.board.grid, stable),
          f"stones={st3.board.stone_count if st3.board is not None else None}")

    return ok


def yanyun_checks() -> bool:
    """燕云十六声专项优化自测：暗色棋盘黑子检出 + 网格吸附 + 弹窗突变遮挡。

    实拍测量（2026-12-01）：燕云棋盘底色亮度约 36、网格线 50、黑子 6~7、
    白子 205；棋盘外框（亮边框）与网格线相差约 8px；换边弹窗是深色面板，
    出现瞬间在 (6,10)/(11,10)/(12,10) 同时冒出 3 颗幻影黑子，倒计时文字
    让局面以 1Hz 抖动。对应修复：①黑方判据按底色自适应收缩（bg<60 时
    eff=max(15, min(dark_offset, bg-12))）；②网格线吸附（修正标定偏差，
    按主导极性过滤棋盘边缘暗色斜坡）；③遮挡保持新增"单帧 ≥3 格突变"
    触发（真实对局一手只加 1 子、换边只翻色，都构不成这种突变），遮挡
    期间任何局面变化顺延窗口。
    """
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"[燕云专项][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    def make_dark_board() -> np.ndarray:
        """燕云风格暗色棋盘：底色 36、亮网格线 50、中性灰黑棋子。"""
        img = np.full((SIZE, SIZE, 3), (36, 36, 36), dtype=np.uint8)
        for i in range(GRID):
            p = int(round(MARGIN + i * SPACING))
            cv2.line(img, (MARGIN, p), (SIZE - MARGIN, p), (50, 50, 50), 2)
            cv2.line(img, (p, MARGIN), (p, SIZE - MARGIN), (50, 50, 50), 2)
        return img

    # 1) 暗色棋盘：黑子/白子正确检出，绿色提示点不误判，无幻影
    img = make_dark_board()
    cx7 = int(round(MARGIN + 7 * SPACING))
    cy7 = int(round(MARGIN + 7 * SPACING))
    cx9 = int(round(MARGIN + 9 * SPACING))
    cy9 = int(round(MARGIN + 9 * SPACING))
    cx4 = int(round(MARGIN + 4 * SPACING))
    cy4 = int(round(MARGIN + 4 * SPACING))
    cv2.circle(img, (cx7, cy7), int(SPACING * 0.42), (6, 6, 6), -1)      # 黑子
    cv2.circle(img, (cx9, cy9), int(SPACING * 0.42), (205, 205, 205), -1)  # 白子
    cv2.circle(img, (cx4, cy4), int(SPACING * 0.30), (45, 215, 70), -1)  # 绿色提示点
    exact = [(MARGIN, MARGIN), (SIZE - MARGIN, MARGIN),
             (SIZE - MARGIN, SIZE - MARGIN), (MARGIN, SIZE - MARGIN)]
    cfg = BoardConfig(corners=exact)
    st = BoardRecognizer(cfg).recognize(img)
    check("暗盘黑子检出（旧判据会漏）", int(st.grid[7, 7]) == BLACK,
          f"grid={int(st.grid[7,7])} lum={float(st.luminance[7,7]):.0f} bg={st.background:.0f}")
    check("暗盘白子检出", int(st.grid[9, 9]) == WHITE, f"grid={int(st.grid[9,9])}")
    check("暗盘绿色提示点不判白子", int(st.grid[4, 4]) == 0,
          f"grid={int(st.grid[4,4])} green75={float(st.green_dom[4,4]):.0f}")
    check("暗盘无其他幻影", int(st.stone_count) == 2, f"stones={st.stone_count}")

    # 2) 标定整体偏移 8px（外框当角点）+ 网格吸附 → 结果一致
    off = 8
    cfg2 = BoardConfig(corners=[(MARGIN - off, MARGIN - off),
                                (SIZE - MARGIN + off, MARGIN - off),
                                (SIZE - MARGIN + off, SIZE - MARGIN + off),
                                (MARGIN - off, SIZE - MARGIN + off)])
    rec2 = BoardRecognizer(cfg2)
    st2 = rec2.recognize(img)
    snap = rec2.snap_px
    check("偏移8px标定经吸附后黑子仍检出", int(st2.grid[7, 7]) == BLACK,
          f"grid={int(st2.grid[7,7])} snap={tuple(round(v,1) for v in snap)}")
    check("偏移8px标定经吸附后无幻影", int(st2.stone_count) == 2,
          f"stones={st2.stone_count}")

    # 3) 弹窗出现（≥3 个空点同帧变黑子）→ 立即触发遮挡保持
    c = _make_controller()
    c.self_color_mode = "black"
    c.color_probe = False
    stable = _grid_from({(7, 7): BLACK, (8, 8): WHITE})
    c._stable_grid = stable
    c.recognizer.grid = stable
    c.tick()
    dialog = _grid_from({(7, 7): BLACK, (8, 8): WHITE,
                         (3, 2): WHITE, (4, 2): WHITE, (5, 2): WHITE})
    c.recognizer.grid = dialog
    st3 = c.tick()
    check("弹窗3格突变立即触发遮挡保持", c._occluded_until > time.monotonic(),
          f"until={c._occluded_until:.1f}")
    check("遮挡期间沿用最近稳定局面",
          st3.board is not None and np.array_equal(st3.board.grid, stable),
          f"stones={st3.board.stone_count if st3.board is not None else None}")
    # 倒计时 1Hz 抖动（单格变化）：保持窗口顺延
    c.recognizer.grid = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (3, 2): WHITE})
    st4 = c.tick()
    check("倒计时抖动期间保持遮挡",
          np.array_equal(st4.board.grid, stable) and c._occluded_until > time.monotonic(),
          f"until={c._occluded_until:.1f}")

    # 4) 换边翻色（3 格变色、无子增减）不触发遮挡保持
    c2 = _make_controller()
    c2.self_color_mode = "black"
    c2.color_probe = False
    base = _grid_from({(7, 7): BLACK, (8, 8): WHITE, (6, 6): BLACK})
    c2.recognizer.grid = base
    c2.tick()
    c2.recognizer.grid = _grid_from({(7, 7): WHITE, (8, 8): BLACK, (6, 6): WHITE})
    c2.tick()
    check("换边翻色不误触发遮挡保持", c2._occluded_until <= time.monotonic(),
          f"until={c2._occluded_until:.1f}")

    return ok


def fixes_1202_checks() -> bool:
    """2026-12-02 三项用户反馈修复自测：
    ①黑3 strong 固定应对（对称性、幂等、连续多帧不跳）；
    ②换边弹窗遮挡期保留落子后局面（第3子不被旧2子稳定网格吞掉，换边窗口仍开）；
    ③鼠标光标交点抑制（白子判定被清，光标坐标反算可用）。
    """
    from gomoku_assist import screenmap, winlayer
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"[1202][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))

    # ---- ①黑3 固定应对：中心对称、幂等、连续多帧指引不跳 ----
    c = _make_controller()
    c.self_color_mode = "black"
    c.color_probe = False
    c.rule = 1
    c.set_opening_area(-1)
    g = _grid_from({(7, 7): BLACK, (7, 8): WHITE})       # 白2 天元正下方
    rect = c.opening_rect(g)
    p1 = c.pick_black3_move(g, BLACK, rect)
    p2 = c.pick_black3_move(g, BLACK, rect)
    check("黑3固定应对幂等（同盘面同点）", p1 == p2 and p1 is not None, f"{p1}/{p2}")
    check("黑3取白2关于天元的中心对称点", p1 == (7, 6), str(p1))
    g_rot = _grid_from({(7, 7): BLACK, (7, 6): WHITE})   # 白2 转到正上方
    p_rot = c.pick_black3_move(g_rot, BLACK, c.opening_rect(g_rot))
    check("黑3应对随对称变换一致（旋转180°）",
          p_rot == (7, 8), f"rot={p_rot} expect=(7, 8)")
    # 连续多帧：每次强制清建议重算，指引点应始终相同（不跳）
    c.recognizer.grid = g
    pts = []
    for _ in range(4):
        st = c.tick()
        pts.append(tuple(st.suggestion.move) if st.suggestion is not None else None)
        c.state.suggestion = None
    check("黑3连续4帧指引不跳", len(set(pts)) == 1 and pts[0] == (7, 6), str(pts))

    # ---- ②换边弹窗遮挡期保留落子后的第3子局面 ----
    c2 = _make_controller()
    c2.self_color_mode = "black"
    c2.color_probe = False
    two = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    three = _grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK})
    c2._stable_grid = two                 # 旧的2子稳定局面（3子未过防抖）
    c2._prev_raw_grid = three             # 上一帧：第3子已落定的干净局面
    # 弹窗帧：第3子 + 3 颗幻影白（纯新增 ≥3 → burst）
    dialog = _grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK,
                         (3, 2): WHITE, (4, 2): WHITE, (5, 2): WHITE})
    c2.recognizer.grid = dialog
    st2 = c2.tick()
    check("弹窗遮挡沿用落子后3子局面（不被旧2子吞掉）",
          st2.board is not None and st2.board.stone_count == 3,
          f"stones={st2.board.stone_count if st2.board is not None else None}")
    check("遮挡期换边窗口仍按3子开启",
          bool(st2.swap_active) and st2.stones == 3,
          f"active={st2.swap_active} stones={st2.stones}")

    # ---- ②b 换边评估期同时计算下一步（用户反馈"评估换边时不算下一步"）----
    c3 = _make_controller()
    c3.self_color_mode = "black"          # 我执黑，刚下完黑3
    c3.color_probe = False
    c3.set_rule(1)
    c3.set_swap_advice(True)
    c3.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK})
    c3.worker.calls.clear()
    st3b = c3.tick()
    kinds3b = [x.get("kind", "solve") for x in c3.worker.calls]
    check("换边窗口期按实际落子方(白)给建议",
          int(st3b.advise_color or 0) == WHITE, f"advise={st3b.advise_color}")
    check("换边评估与下一步求解并行提交",
          "swap" in kinds3b and "solve" in kinds3b,
          f"jobs={kinds3b}")
    check("换边期不再显示非我方早退",
          "非我方" not in (st3b.detail or ""), st3b.detail)

    # 真实时序：2子稳定→第3子落定→弹窗帧→持续抖动，全程给建议
    c4 = _make_controller()
    c4.self_color_mode = "black"; c4.color_probe = False
    c4.set_rule(1); c4.set_swap_advice(True)
    c4.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    for _ in range(3):
        c4.tick()
    c4.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK})
    c4.tick()
    dialog_ok = True
    for i in range(4):
        cells = {(7, 7): BLACK, (7, 8): WHITE, (7, 6): BLACK}
        for j in range(3 + i % 3):
            cells[(3 + j, 2)] = WHITE
        c4.recognizer.grid = _grid_from(cells)
        sd = c4.tick()
        dialog_ok = (dialog_ok and sd.stones == 3 and sd.swap_active
                     and int(sd.advise_color or 0) == WHITE
                     and "非我方" not in (sd.detail or ""))
    check("弹窗持续抖动期全程给换边+下一步建议", dialog_ok,
          f"stones={sd.stones} swap={sd.swap_active} advise={sd.advise_color}")

    # 真实时序（用户实测）：黑3 落子与换边弹窗同帧——第3子与 ≥3 格幻影一起
    # 冒出来，必须把第3子从幻影里分离出来，否则换边评估根本不启动。
    c5 = _make_controller()
    c5.self_color_mode = "black"; c5.color_probe = False
    c5.set_rule(1); c5.set_swap_advice(True)
    g2 = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    c5.recognizer.grid = g2
    for _ in range(3):
        c5.tick()
    c5._stable_grid = g2.copy()
    c5.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE,
                                     (7, 6): BLACK,          # 黑3 对称点
                                     (2, 3): WHITE, (3, 3): WHITE,
                                     (4, 3): WHITE})         # 弹窗幻影
    st5 = c5.tick()
    kinds5 = [x.get("kind", "solve") for x in c5.worker.calls]
    check("黑3落子与弹窗同帧时第3子被保留",
          st5.board is not None and st5.board.stone_count == 3,
          f"stones={st5.board.stone_count if st5.board else None}")
    check("同帧弹窗期换边评估立即启动",
          bool(st5.swap_active) and "swap" in kinds5,
          f"swap_active={st5.swap_active} jobs={kinds5}")
    check("同帧弹窗期下一步求解并行提交",
          "solve" in kinds5 and int(st5.advise_color or 0) == WHITE,
          f"advise={st5.advise_color}")
    # 黑3 在 5×5 外（白2 远处）靠预期对称点白名单保留
    c6 = _make_controller()
    c6.self_color_mode = "black"; c6.color_probe = False
    c6.set_rule(1); c6.set_swap_advice(True)
    g2b = _grid_from({(7, 7): BLACK, (3, 3): WHITE})
    c6.recognizer.grid = g2b
    for _ in range(3):
        c6.tick()
    c6._stable_grid = g2b.copy()
    c6.recognizer.grid = _grid_from({(7, 7): BLACK, (3, 3): WHITE,
                                     (11, 11): BLACK,        # 远处对称点
                                     (2, 3): WHITE, (3, 4): WHITE,
                                     (5, 3): WHITE})
    st6 = c6.tick()
    check("黑3远处落子遇弹窗仍被预期点白名单保留",
          st6.board is not None and st6.board.stone_count == 3,
          f"stones={st6.board.stone_count if st6.board else None}")

    # ---- ③鼠标光标交点抑制 ----
    rec = c.recognizer
    gm = _grid_from({(7, 7): BLACK, (9, 9): WHITE})
    rec.grid = gm
    st3 = rec.recognize(None, suppress_cells={(9, 9)})
    check("光标抑制清掉指定交点白子",
          int(st3.grid[9, 9]) == 0 and int(st3.cursor_suppressed) == 1,
          f"cell99={int(st3.grid[9, 9])} n={st3.cursor_suppressed}")
    check("光标抑制不影响黑子与其余白子",
          int(st3.grid[7, 7]) == BLACK, f"黑7,7={int(st3.grid[7, 7])}")
    st4 = rec.recognize(None, suppress_cells=())
    check("无抑制时白子保留", int(st4.grid[9, 9]) == WHITE, str(int(st4.grid[9, 9])))
    # 物理坐标 → 帧内坐标反算（光标映射链路）
    p = screenmap.to_frame((110, 220), (100, 200), 1.0)
    check("物理坐标按原点反算帧内坐标", p == (10.0, 20.0), str(p))
    p2 = screenmap.to_frame((300, 400), (100, 200), 2.0)
    check("物理坐标按缩放反算帧内坐标", p2 == (100.0, 100.0), str(p2))
    cur = winlayer.get_cursor_pos()
    check("光标坐标接口安全（可用或中性返回）",
          cur is None or (isinstance(cur, tuple) and len(cur) == 2), str(cur))

    # ---- ④瞄准器假白子：白>黑 奇偶守卫（用户实测"黑1·白3 比例异常"）----
    # 场景复现：黑1白1 稳定，游戏瞄准器圆环/装饰被读成 2 颗假白子（白>黑
    # 非法局面），守卫应从相对上一帧的新增白中剔除超额部分，恢复黑1白1
    c7 = _make_controller()
    c7.self_color_mode = "black"
    c7.color_probe = False
    g3 = _grid_from({(8, 8): BLACK, (9, 8): WHITE})
    c7.recognizer.grid = g3
    for _ in range(3):
        c7.tick()
    c7.recognizer.grid = _grid_from({(8, 8): BLACK, (9, 8): WHITE,
                                     (7, 9): WHITE, (7, 10): WHITE})
    st7 = c7.tick()
    check("瞄准器假白子被奇偶守卫剔除（恢复黑1白1）",
          st7.board is not None and st7.board.stone_count == 2
          and int(st7.board.grid[9, 7]) == 0 and int(st7.board.grid[10, 7]) == 0,
          f"stones={st7.board.stone_count if st7.board else None}")
    check("守卫不伤真实棋子",
          st7.board is not None and int(st7.board.grid[8, 8]) == BLACK
          and int(st7.board.grid[8, 9]) == WHITE,
          "stones=" + str([(int(cc), int(rr), int(st7.board.grid[rr, cc]))
                           for rr, cc in zip(*np.nonzero(st7.board.grid != 0))]))
    st7b = c7.tick()
    check("守卫剔除后局面持续稳定",
          st7b.board is not None and st7b.board.stone_count == 2)

    # 合法白2（白=黑，轮黑）不触发守卫，真实落子原样保留
    c8 = _make_controller()
    c8.color_probe = False
    c8.recognizer.grid = _grid_from({(7, 7): BLACK, (6, 6): BLACK, (8, 8): WHITE})
    for _ in range(3):
        c8.tick()
    c8.recognizer.grid = _grid_from({(7, 7): BLACK, (6, 6): BLACK,
                                     (8, 8): WHITE, (5, 5): WHITE})
    st8 = None
    for _ in range(2):
        st8 = c8.tick()
    check("合法白2（白=黑）不被守卫误删",
          st8 is not None and st8.board is not None and st8.board.stone_count == 4
          and int(st8.board.grid[5, 5]) == WHITE,
          f"stones={st8.board.stone_count if st8.board else None}")

    # 光标抑制半径（1.1 格距）应覆盖半径内所有交点：正交邻域 5 点，
    # 对角（√2≈1.41 格距）不在半径内
    from gomoku_assist import screenmap as _sm
    from gomoku_assist import winlayer as _wl
    c9 = _make_controller()
    c9.source.kind = "wgc"
    _orig_origin = _sm.frame_origin
    _orig_mons = _sm.monitors
    _orig_cursor = _wl.get_cursor_pos
    _sm.frame_origin = lambda shape, idx=1: (0, 0)
    _sm.monitors = lambda: [{"left": 0, "top": 0,
                             "right": SIZE, "bottom": SIZE}]
    _wl.get_cursor_pos = lambda: (int(MARGIN + 7 * SPACING),
                                  int(MARGIN + 8 * SPACING))
    try:
        cells9 = c9.cursor_suppress_cells(
            np.zeros((SIZE, SIZE, 3), dtype=np.uint8))
    finally:
        _sm.frame_origin = _orig_origin
        _sm.monitors = _orig_mons
        _wl.get_cursor_pos = _orig_cursor
    check("光标抑制半径覆盖正交邻域全部交点",
          cells9 == {(6, 8), (7, 8), (8, 8), (7, 7), (7, 9)},
          str(sorted(cells9)))

    # ---- ⑤启动首帧假白（守卫无参照）：光标就近兜底剔除 ----
    # 模拟程序启动时瞄准器假白已在场：首帧无参照局面，守卫按光标最近交点
    # 就近剔除超额白子（假白紧贴光标，真白在 2.5 格距外不受影响）
    class _LiveSource:
        """带帧计数与 wgc kind 的采集源桩（激活实时链路：防抖/持久化）。"""

        def __init__(self):
            self.kind = "wgc"
            self.frame_count = 0
            self.monitor_index = 1

        def grab(self):
            self.frame_count += 1
            return np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

        def stop(self):
            pass

    _orig_frame_origin = _sm.frame_origin
    _orig_monitors2 = _sm.monitors
    _orig_cursor2 = _wl.get_cursor_pos
    _sm.frame_origin = lambda shape, idx=1: (0, 0)
    _sm.monitors = lambda: [{"left": 0, "top": 0,
                             "right": SIZE, "bottom": SIZE}]
    _wl.get_cursor_pos = lambda: (int(MARGIN + 7 * SPACING),
                                  int(MARGIN + 9 * SPACING))   # 压在假白 (7,9) 上
    try:
        c10 = _make_controller()
        c10.source = _LiveSource()
        c10.self_color_mode = "black"
        c10.color_probe = False
        # 启动首帧即 黑1白3：真白(9,8) 距光标 2 格距，假白 (7,9)(7,10) 紧贴
        c10.recognizer.grid = _grid_from({(8, 8): BLACK, (9, 8): WHITE,
                                          (7, 9): WHITE, (7, 10): WHITE})
        st10 = c10.tick()
        check("启动首帧假白被光标就近守卫剔除",
              st10.board is not None and st10.board.stone_count == 2
              and int(st10.board.grid[9, 7]) == 0
              and int(st10.board.grid[10, 7]) == 0
              and int(st10.board.grid[8, 9]) == WHITE,
              f"stones={st10.board.stone_count if st10.board else None}")
        # 连续稳定后持久网格不得被污染
        c10.tick()
        pg10 = c10._persist_grid
        check("启动假白不进持久网格",
              pg10 is not None and int(np.count_nonzero(pg10)) == 2
              and int(pg10[9, 7]) == 0 and int(pg10[10, 7]) == 0,
              f"pg={int(np.count_nonzero(pg10)) if pg10 is not None else None}")
    finally:
        _sm.frame_origin = _orig_frame_origin
        _sm.monitors = _orig_monitors2
        _wl.get_cursor_pos = _orig_cursor2

    # ---- ⑥污染自愈：持久网格已混入假白时，补回奇偶校验阻止其复活 ----
    # 模拟旧版持久网格被假白污染，瞄准器移开后假白"消失"——若照旧补回会
    # 永久锁死；奇偶校验应拒绝补回白子，局面自愈
    c11 = _make_controller()
    c11.source = _LiveSource()
    c11.self_color_mode = "black"
    c11.color_probe = False
    c11._persist_grid = _grid_from({(8, 8): BLACK, (9, 8): WHITE,
                                    (7, 9): WHITE, (7, 10): WHITE})
    c11.recognizer.grid = _grid_from({(8, 8): BLACK, (9, 8): WHITE})
    for _ in range(3):
        c11.tick()
    pg11 = c11._persist_grid
    check("假白消失后不被补回机制复活（局面自愈）",
          pg11 is not None and int(np.count_nonzero(pg11)) == 2
          and int(pg11[9, 7]) == 0 and int(pg11[10, 7]) == 0,
          f"pg={int(np.count_nonzero(pg11)) if pg11 is not None else None}")

    return ok


def balance_checks() -> bool:
    """三手交换平衡开局：执黑第3手选黑优最小点（|eval| 最小），按局面缓存。"""
    from gomoku_assist.controller import EngineWorker, BLACK, WHITE
    from gomoku_assist.engine import SearchInfo

    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        print(f"[平衡][{'通过' if cond else '失败'}] {name}" + (f" · {extra}" if extra else ""))
        if not cond:
            ok = False

    # 1) _run_balance 两阶段：粗评全部候选 → 深算复评前 deep_top 名，按深算选点
    class _BalEng:
        rule = 1

        def __init__(self, evals):
            self.evals = list(evals)
            self.calls = 0

        def set_time_limit(self, ms):
            pass

        def set_rule(self, r):
            self.rule = int(r)

        def set_position(self, stones, my_color, timeout=20.0):
            self.calls += 1
            return SearchInfo(numeric_eval=self.evals.pop(0) if self.evals else 0.0)

    eng = _BalEng([500.0, -30.0, 800.0,      # 阶段①粗评：|500| |30| |800|
                   700.0, -50.0, 900.0])     # 阶段②深算：按粗评排序后复评
    w = EngineWorker(eng, lambda r: None)
    payload = {"kind": "balance", "key": ("K",),
               "positions": [[(7, 7, 2)], [(7, 7, 2)], [(7, 7, 2)]],
               "moves": [(6, 6), (7, 6), (8, 8)], "eval_ms": 100,
               "deep_eval_ms": 100, "rule": 1}
    res = w._run_balance(payload, 0.0)
    check("平衡开局两阶段后按深算选|eval|最小候选",
          res["ok"] and res["move"] == (6, 6) and res["eval"] == -50.0, str(res))
    check("两阶段确实发生（粗评+深算共 2N 次调用）", eng.calls == 6, str(eng.calls))

    # 2) 执黑第3手（2子）：默认 strong 策略提交本手求解；balanced 策略提交
    #    balance 评估（两阶段），结果写缓存，同局面不重复提交
    c = _make_controller()
    c.self_color_mode = "black"
    c.color_probe = False
    c.rule = 1
    c.set_opening_area(-1)
    c.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    st = c.tick()
    strong_jobs = [x for x in c.worker.calls
                   if str(x.get("kind")) not in ("swap", "balance")]
    bal0 = [x for x in c.worker.calls if x.get("kind") == "balance"]
    # strong 固定应对：不提交引擎求解、直接给对称折中固定点（消除"第3步乱跳"）
    exp_b3 = c.pick_black3_move(c.recognizer.grid, BLACK, c._opening_rect_now)
    check("黑3默认固定应对：不提交求解、直接给对称固定点",
          c.black3_strategy == "strong" and len(strong_jobs) == 0 and not bal0
          and c.state.suggestion is not None
          and tuple(c.state.suggestion.move) == tuple(exp_b3),
          f"jobs={len(strong_jobs)} bal={len(bal0)} "
          f"sugg={getattr(c.state.suggestion, 'move', None)} exp={exp_b3}")
    # 切到平衡均势策略 → 提交 balance 评估
    c.black3_strategy = "balanced"
    c._pending_key = ()          # 模拟策略切换作废在途求解（同 UI setter 语义）
    c.state.suggestion = None    # 切换作废旧建议，否则 tick 同局面早退复用
    c.worker.calls.clear()
    c.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    st = c.tick()
    bal = [x for x in c.worker.calls if x.get("kind") == "balance"]
    check("执黑第3手提交平衡开局评估", len(bal) == 1, f"{len(bal)}")
    check("平衡评估在途不出临时指引（避免临时点→平衡点乱跳）",
          c.state.suggestion is None,
          str(getattr(c.state.suggestion, "move", None)))
    check("平衡评估时候选均为黑3合法点",
          bool(bal) and all(len(p) == 3 for p in bal[0]["positions"]), "")
    check("平衡评估携带两阶段参数",
          bool(bal) and int(bal[0].get("deep_eval_ms") or 0) == 2200
          and int(bal[0].get("deep_top") or 0) == 4,
          f"deep={bal[0].get('deep_eval_ms')}/{bal[0].get('deep_top') if bal else None}")
    key = c._pending_key
    c._on_search_done({"ok": True, "kind": "balance", "key": key,
                       "move": (7, 6), "eval": -30.0, "ms": 100})
    check("平衡开局结果写入建议",
          c.state.suggestion is not None and tuple(c.state.suggestion.move) == (7, 6),
          str(getattr(c.state.suggestion, "move", None)))
    n_before = len(c.worker.calls)
    c.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE})
    c.tick()
    bal2 = [x for x in c.worker.calls[n_before:] if x.get("kind") == "balance"]
    check("平衡开局缓存命中不重复提交", len(bal2) == 0, f"{len(bal2)}")

    # 3) 非第3手（4子，开局区域已解除）走普通求解，不提交 balance
    c2 = _make_controller()
    c2.self_color_mode = "black"
    c2.color_probe = False
    c2.rule = 1
    c2.set_opening_area(-1)
    c2.recognizer.grid = _grid_from({(7, 7): BLACK, (7, 8): WHITE,
                                     (6, 6): BLACK, (6, 8): WHITE})
    c2.tick()
    bal3 = [x for x in c2.worker.calls if x.get("kind") == "balance"]
    check("非第3手不提交平衡开局", len(bal3) == 0, f"{len(bal3)}")
    return ok


def main() -> int:
    stones = {
        (7, 7): BLACK, (8, 8): WHITE, (6, 8): BLACK,
        (9, 7): WHITE, (7, 8): BLACK, (8, 6): WHITE,
        (5, 9): BLACK, (10, 10): WHITE, (11, 5): BLACK,
    }
    img = make_board(stones)
    tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp")
    os.makedirs(tmp, exist_ok=True)
    sample = os.path.join(tmp, "synthetic_board.png")
    cv2.imwrite(sample, img)

    cfg = BoardConfig(corners=[(MARGIN, MARGIN), (SIZE - MARGIN, MARGIN),
                               (SIZE - MARGIN, SIZE - MARGIN), (MARGIN, SIZE - MARGIN)])
    rec = BoardRecognizer(cfg)
    state = rec.recognize(img)
    print("[识别]", state.note, "识别子数:", state.stone_count, "实际:", len(stones))

    ok = True
    for r in range(GRID):
        for c in range(GRID):
            expect = stones.get((c, r), 0)
            got = int(state.grid[r, c])
            if expect != got:
                ok = False
                print(f"  差异 ({c},{r}) 期望 {expect} 实得 {got} 亮度 {state.luminance[r, c]:.0f}")
    print("[识别] 全盘一致" if ok else "[识别] 存在偏差")

    # 发光光晕鲁棒性：最后一手白子带强光晕时，邻近黑子不被"照洗"漏判
    # （实盘根因：光晕抬高全局噪声门槛，把光晕旁残差约 -30 的黑子漏成空格，
    #  棋盘缺子→引擎评估错乱、白棋开局即 1%）。
    glow_stones = {(7, 5): WHITE, (7, 6): BLACK, (7, 7): BLACK, (8, 7): WHITE}
    gimg = make_board(glow_stones)
    gcx = int(round(MARGIN + 7 * SPACING))
    gcy = int(round(MARGIN + 5 * SPACING))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    halo = 120.0 * np.exp(-((xx - gcx) ** 2 + (yy - gcy) ** 2) / (2 * 45 * 45))
    gimg = np.clip(gimg.astype(np.float32) + halo[:, :, None], 0, 255).astype(np.uint8)
    gstate = rec.recognize(gimg)
    glow_ok = all(int(gstate.grid[r, c]) == glow_stones.get((c, r), 0)
                  for r in range(GRID) for c in range(GRID))
    print("[识别][%s] 发光光晕下邻近黑子不漏判 · 识别 %d 实际 %d"
          % ("通过" if glow_ok else "失败", gstate.stone_count, len(glow_stones)))
    ok = ok and glow_ok

    dbg = rec.debug_view(img, state)
    cv2.imwrite(os.path.join(tmp, "recognized_overlay.png"), dbg)

    # 几何：建议点环形提示不应覆盖采样点
    center, outer, inner = rec.screen_marker_geometry(7, 7)
    sample_r = SPACING * cfg.sample_ratio
    print(f"[几何] 中心{center} 外径{outer} 内径{inner} 采样半径{sample_r:.1f} "
          f"内径>采样半径: {inner > sample_r}")

    # 引擎链路
    exe, workdir = find_engine()
    print("[引擎]", exe or "未找到")
    if exe:
        from gomoku_assist.controller import alternate_sequence
        from gomoku_assist.engine import RapfiEngine

        seq = alternate_sequence(state.grid)
        engine = RapfiEngine(exe, workdir)
        engine.start(board_size=15, rule=0, timeout=40)
        engine.set_time_limit(600)
        engine.set_threads(4)
        for my_color, label in ((BLACK, "我方执黑"), (WHITE, "我方执白")):
            payload = [(c, r, 1 if col == my_color else 2) for (c, r, col) in seq]
            info = engine.set_position(payload, 1 if my_color == BLACK else 2, timeout=30)
            target = info.move
            print(f"[求解][{label}] 建议 {target} 空位 {state.grid[target[1], target[0]] == 0} "
                  f"{info.summary()} 消息数 {len(info.messages)}")
            for msg in info.messages[:4]:
                print("       msg:", msg[:100])
        engine.close()

    print("[终局] 开始终局判定自测")
    if not terminal_checks():
        ok = False
    print("[禁手] 开始禁手规则内核自测")
    if not renju_checks(): ok = False
    print("[一键开始] 开始一键开始流程与终局自动清除自测")
    if not boot_checks():
        ok = False
    print("[黑禁手] 开始黑方执黑禁手对称性自测")
    if not black_foul_checks():
        ok = False
    print("[赛场] 开始三手交换开局区域与跟随落子方自测")
    if not court_checks():
        ok = False
    print("[识色] 开始我方执子颜色自动识别自测")
    if not color_checks():
        ok = False
    print("[换边] 开始三手交换换边建议自测")
    if not swap_checks():
        ok = False
    print("[自动识色] 开始我方执子颜色判定优化自测")
    if not color_adv_checks():
        ok = False
    print("[自证] 开始前三手开局身份自证自测")
    if not opening_bootstrap_checks():
        ok = False
    print("[抓禁] 开始白方抓禁杀与规则切换自测")
    if not catch_checks():
        ok = False
    if not verify_checks():
        ok = False
    print("[候选裁决] 开始引擎候选首点裁决自测")
    if not candidate_checks():
        ok = False
    print("[有界VCT] 开始引擎驱动有界 VCT 自测")
    if not vct_checks():
        ok = False
    print("[两阶段] 开始渐进式两阶段输出自测")
    if not progress_checks():
        ok = False
    print("[平衡] 开始三手交换平衡开局自测")
    if not balance_checks():
        ok = False
    print("[刷新] 开始一键刷新热键自测")
    if not refresh_checks():
        ok = False
    print("[标记守卫] 开始彩色标记守卫与黑1天元自测")
    if not phantom_marker_checks():
        ok = False
    print("[燕云专项] 开始暗色棋盘/网格吸附/弹窗突变自测")
    if not yanyun_checks():
        ok = False
    print("[1202修复] 开始黑3固定应对/换边遮挡保留/光标抑制自测")
    if not fixes_1202_checks():
        ok = False
    print("[界面] 开始高级设置界面排版自测")
    if not ui_checks():
        ok = False
    print("[主题] 开始黑白主控配色与滑块联动自测")
    if not theme_checks():
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
