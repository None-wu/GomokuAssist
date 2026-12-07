"""Rapfi 引擎客户端。

通过 ConPTY 驱动 Rapfi 官方 pbrain 可执行文件，使用 Piskvork + Yixin 扩展协议通信。
坐标一律使用引擎原生的 0-based ``x,y`` 整数格式（config.toml 中
``coord_conversion_mode = "none"``）。
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple

try:
    from winpty import PtyProcess
except Exception:  # pragma: no cover
    PtyProcess = None

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\x1b[()][A-Za-z0-9]")
_MOVE_RE = re.compile(r"^(\d{1,2}),(\d{1,2})$")
_MSG_RE = re.compile(r"^MESSAGE\s+(.*)$")
_EVAL_RE = re.compile(r"Eval\s+([+-]?M?\d+(?:\.\d+)?)")
_DEPTH_RE = re.compile(r"Depth\s+(\d+)(?:-(\d+))?")
_TIME_RE = re.compile(r"Time\s+(\d+)ms")
_NODE_RE = re.compile(r"Node\s+(\d+)")
_PV_PART_RE = re.compile(r"^[A-O](?:[1-9]|1[0-5])$", re.I)

# 规则编号：0 无禁手 / 1 标准禁手 / 2 连珠（本程序内部编号）
RULE_FREESTYLE = 0
RULE_STANDARD = 1
RULE_RENJU = 2

# 本程序编号 → Rapfi ``INFO rule`` 编号。实测依据（同一局面：黑 (6,7) 为四四禁手点）：
#   Rapfi 0/1/3 会让黑方照走 (6,7)，说明 0=freestyle、1=standard、3=caro 都不带禁手；
#   Rapfi 2/4 会让黑方避开 (6,7) 改走 (10,11)，说明 2=renju、4=renju 变体带禁手。
# 权重也印证同一映射：rule 0/3 载入 mix9svqfreestyle、1 载入 mix9svqstandard、
# 2/4 载入 mix9svqrenju。故「标准禁手」必须下发 2，否则标准禁手局里引擎会走禁手点。
RAPFI_RULE_BY_APP = {RULE_FREESTYLE: 0, RULE_STANDARD: 2, RULE_RENJU: 2}

# 规则自检局面（黑方唯一挡冲四点恰好是三三禁手点）。构造与判定口径：
#   白方在 r=8 行冲四 (4,8)-(7,8)，(3,8) 已被黑占 → 黑只能挡 (8,8)；
#   黑方若落 (8,8)，同时形成竖三 (8,6)(8,7)(8,8) 与斜三 (6,6)(7,7)(8,8) → 三三禁手。
# 因此引擎只要不落 (8,8)，就只可能是规则层排除禁手，排除"别的点分更高"的干扰。
RULE_PROBE_BLACK = 1
RULE_PROBE_WHITE = 2
_RULE_PROBE_FOUL = (8, 8)
_RULE_PROBE_BLACKS = [(3, 8), (8, 6), (8, 7), (6, 6), (7, 7), (12, 12), (0, 14)]
_RULE_PROBE_WHITES = [(4, 8), (5, 8), (6, 8), (7, 8), (0, 0), (1, 1)]


def rapfi_rule_id(rule: int) -> int:
    """把本程序规则编号换算成 Rapfi ``INFO rule`` 参数。"""
    return int(RAPFI_RULE_BY_APP.get(int(rule), 0))


class EngineError(RuntimeError):
    """引擎返回 ERROR 或通信异常。"""


@dataclass
class SearchInfo:
    """一次搜索的产出。"""

    move: Optional[tuple] = None
    eval_text: str = ""
    numeric_eval: Optional[float] = None
    mate: Optional[int] = None
    depth: int = 0
    nodes: int = 0
    elapsed_ms: int = 0
    pv: list = field(default_factory=list)
    messages: list = field(default_factory=list)

    def verdict(self) -> str:
        """把原始评估换算成人类可读的形势判断。

        mate 分数一律标注"引擎自评"：是否真能赢要经 ``verify.verify_win``
        的本地验证链复核，这里不给出"必胜"这种绝对结论。
        """
        if self.mate:
            if self.mate > 0:
                return f"我方 {abs(self.mate)} 步内杀棋（引擎自评，未验证）"
            return f"对方 {abs(self.mate)} 步内杀棋（引擎自评，未验证）"
        if self.numeric_eval is not None:
            v = self.numeric_eval
            if v > 800:
                return "我方大优"
            if v > 300:
                return "我方占优"
            if v > -300:
                return "形势接近"
            if v > -800:
                return "我方偏劣"
            return "我方劣势"
        return ""

    def summary(self) -> str:
        bits = []
        head = self.verdict()
        if head:
            bits.append(head)
        if self.eval_text:
            bits.append(self.eval_text)
        if self.depth:
            bits.append(f"d{self.depth}")
        if self.elapsed_ms:
            bits.append(f"{self.elapsed_ms}ms")
        return " | ".join(bits)


class RapfiEngine:
    """常驻引擎进程封装，线程安全地串行化请求。"""

    def __init__(self, exe_path: str, workdir: Optional[str] = None) -> None:
        if PtyProcess is None:
            raise EngineError("缺少 pywinpty 依赖，无法以终端模式驱动引擎")
        if not os.path.isfile(exe_path):
            raise EngineError(f"引擎不存在: {exe_path}")
        self.exe_path = exe_path
        self.workdir = workdir or os.path.dirname(exe_path)
        self._proc = None
        self._lines: list = []
        self._lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._reader = None
        self._stop = False
        self._partial = ""
        self._echo: list = []
        self.board_size = 15
        self.rule = RULE_FREESTYLE
        self.last_error = ""

    # ---------------------------------------------------------------- 生命周期
    def start(self, board_size: int = 15, rule: int = RULE_FREESTYLE,
              timeout: float = 25.0) -> None:
        if self._proc is not None:
            return
        self._proc = PtyProcess.spawn(
            self.exe_path, cwd=self.workdir, dimensions=(40, 240)
        )
        self._stop = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.board_size = board_size
        self.rule = rule
        self.send(f"START {board_size}")
        self.wait_ok(timeout=timeout)
        # Rapfi 的规则命令是 INFO rule，参数是 Rapfi 自己的规则编号（不是本程序的 0/1/2），
        # 必须经 rapfi_rule_id() 映射，否则「标准禁手」会被下发成 Rapfi 的 standard 规则，
        # 而 Rapfi standard 并不禁止黑方三三/四四（实测），表现为规则切换没生效。
        self.send(f"INFO rule {rapfi_rule_id(rule)}")
        self.set_time_limit(1000)
        self.set_threads(4)
        self.set_memory(400)

    def close(self) -> None:
        self._stop = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.write("END\r\n")
                time.sleep(0.15)
            except Exception:
                pass
            try:
                proc.terminate()
            except Exception:
                pass

    @property
    def alive(self) -> bool:
        return self._proc is not None and not self._stop

    # ------------------------------------------------------------------ IO 层
    def _read_loop(self) -> None:
        proc = self._proc
        while not self._stop and proc is not None:
            try:
                chunk = proc.read(8192)
            except Exception:
                break
            if not chunk:
                break
            self._feed(chunk)
            time.sleep(0.005)

    def _feed(self, chunk: str) -> None:
        text = _ANSI_RE.sub("", chunk).replace("\x00", "")
        text = self._partial + text
        parts = re.split(r"\r\n|\n|\r", text)
        self._partial = parts.pop() if parts else ""
        with self._lock:
            for line in parts:
                line = line.strip()
                if not line:
                    continue
                # 过滤 ConPTY 回显：我们发出去的命令不应被当作引擎输出。
                # 引擎自身只以 MESSAGE / 着法 / OK / ERROR 形式回应，从不输出 INFO 开头行。
                if line.startswith("INFO "):
                    if line in self._echo:
                        self._echo.remove(line)
                    continue
                if self._echo and line == self._echo[0]:
                    self._echo.pop(0)
                    continue
                if line in self._echo:
                    self._echo.remove(line)
                    continue
                self._lines.append(line)
            if len(self._lines) > 4000:
                del self._lines[:2000]

    def send(self, command: str) -> None:
        proc = self._proc
        if proc is None:
            raise EngineError("引擎未启动")
        self._echo.append(command)
        while len(self._echo) > 64:
            self._echo.pop(0)
        try:
            proc.write(command + "\r\n")
        except Exception as exc:  # pragma: no cover
            raise EngineError(f"写入引擎失败: {exc}") from exc

    def _mark(self) -> int:
        with self._lock:
            return len(self._lines)

    def _resync(self, settle: float = 0.06) -> int:
        """清空上一轮搜索的尾巴，避免陈旧 MESSAGE 混入本次结果。"""
        time.sleep(settle)
        with self._lock:
            self._lines.clear()
            self._partial = ""
            # 保留 _echo：迟到的回显仍需过滤
        return 0

    def _since(self, mark: int) -> list:
        with self._lock:
            return list(self._lines[mark:])

    def wait_ok(self, mark: int = 0, timeout: float = 20.0) -> list:
        t0 = time.time()
        while time.time() - t0 < timeout:
            new = self._since(mark)
            for line in new:
                if line.startswith("OK"):
                    return new
                if line.startswith("ERROR"):
                    raise EngineError(line)
            time.sleep(0.02)
        raise EngineError("引擎响应超时")

    # ------------------------------------------------------------- 参数设定项
    def set_time_limit(self, ms: int) -> None:
        self.send(f"INFO timeout_turn {int(ms)}")
        self.send("INFO time_left 600000")

    def set_threads(self, n: int) -> None:
        self.send(f"INFO thread_num {int(n)}")

    def set_memory(self, mb: int) -> None:
        self.send(f"INFO max_memory {int(mb) * 1000 * 1000}")

    def set_max_depth(self, depth: int) -> None:
        """搜索深度上限（INFO max_depth）。完全形态下放宽到深层，避免浅搜截断。"""
        self.send(f"INFO max_depth {int(depth)}")

    def set_pondering(self, on: bool) -> None:
        """后台思考（INFO pondering）：对方用时也持续搜索，进一步加深。"""
        self.send(f"INFO pondering {1 if on else 0}")

    def set_rule(self, rule: int) -> None:
        """切换规则。Rapfi 用 ``INFO rule``，且无需重启进程即可生效（实测）。"""
        rule = int(rule)
        if self._proc is None:
            self.rule = rule
            return
        self.rule = rule
        self.send(f"INFO rule {rapfi_rule_id(rule)}")
        # 规则切换后引擎内部局面仍保留，但每次求解都会整盘下 BOARD，故不 RESTART，
        # 避免打断线程中正在进行的搜索。实测（同进程 0→2→0→2 反复切换）：禁手行为
        # 立即跟随变化，无需重启进程；但 NNUE 权重只在首次搜索时按当时的规则加载，
        # 中途切换不会重新载入权重文件，禁手判定本身不受影响。

    def restart(self) -> None:
        mark = self._mark()
        self.send("RESTART")
        self.wait_ok(mark, timeout=15)

    # ----------------------------------------------------------- 规则自检
    def probe_renju_avoid(self, probe_ms: int = 300, restore_ms: Optional[int] = None,
                          timeout: float = 3.0) -> Tuple[bool, Optional[Tuple[int, int]]]:
        """实测当前 rule 下引擎是否原生规避黑方禁手，返回 (是否避禁, 落点)。

        局面为「黑方唯一挡冲四点恰好是三三禁手点」：黑若走该点，不仅走了禁手，
        也是唯一能挡白方冲四的点，因此只要引擎不落该点，就只能是因为规则层面
        排除了禁手（而非"别的点分更高"）。用于启动/切规则时把实测结论固化，
        不依赖对 rule 取值的猜测。
        """
        if self._proc is None:
            return (True, None)
        probe_set_pos = getattr(self, "set_position", None)
        if probe_set_pos is None:
            return (True, None)
        stones = [(c, r, RULE_PROBE_BLACK) for c, r in _RULE_PROBE_BLACKS]
        stones += [(c, r, RULE_PROBE_WHITE) for c, r in _RULE_PROBE_WHITES]
        try:
            self.set_time_limit(int(probe_ms))
            info = probe_set_pos(stones, RULE_PROBE_BLACK, timeout=timeout)
        except Exception:                       # 引擎异常不应影响主流程
            return (True, None)
        finally:
            if restore_ms is not None:
                try:
                    self.set_time_limit(int(restore_ms))
                except Exception:
                    pass
        move = info.move if info is not None else None
        if move is None:
            return (True, None)
        return (tuple(move) != _RULE_PROBE_FOUL, tuple(move))

    # --------------------------------------------------------------- 搜索入口
    def begin(self, timeout: float = 20.0) -> SearchInfo:
        """空棋盘开局，引擎执黑先行。"""
        mark = self._resync()
        self.send("BEGIN")
        return self._collect(mark, timeout)

    def turn(self, x: int, y: int, timeout: float = 20.0) -> SearchInfo:
        """对手在 (x, y) 落子，返回引擎的应对着法。"""
        mark = self._resync()
        self.send(f"TURN {int(x)},{int(y)}")
        return self._collect(mark, timeout)

    def set_position(self, stones: Iterable[Sequence[int]], my_color: int,
                     timeout: float = 20.0) -> SearchInfo:
        """用完整局面搜索最佳着法。

        ``stones``: ``(x, y, side)``，side 1 表示我方、2 表示对手（棋盘格坐标 0-based）。
        ``my_color``: 1 表示我方执黑，2 表示我方执白。
        """
        mark = self._resync()
        self.send("BOARD")
        for x, y, side in stones:
            self.send(f"{int(x)},{int(y)},{int(side)}")
        self.send("DONE")
        return self._collect(mark, timeout)

    def _collect(self, mark: int, timeout: float) -> SearchInfo:
        info = SearchInfo()
        t0 = time.time()
        while time.time() - t0 < timeout:
            new = self._since(mark)
            if new:
                mark += len(new)
                for line in new:
                    if line.startswith("ERROR"):
                        self.last_error = line
                        raise EngineError(line)
                    m = _MOVE_RE.match(line)
                    if m:
                        info.move = (int(m.group(1)), int(m.group(2)))
                        if info.elapsed_ms == 0:
                            info.elapsed_ms = int((time.time() - t0) * 1000)
                        return info
                    self._absorb(info, line)
            time.sleep(0.02)
        raise EngineError("搜索超时")

    @staticmethod
    def _absorb(info: SearchInfo, line: str) -> None:
        msg = line
        mm = _MSG_RE.match(line)
        if mm:
            msg = mm.group(1).strip()
        if msg:
            info.messages.append(msg)
        em = _EVAL_RE.search(msg)
        if em:
            raw = em.group(1)
            info.eval_text = f"Eval {raw}"
            if "M" in raw:
                try:
                    steps = int(raw.replace("+", "").replace("-", "").replace("M", ""))
                    info.mate = -steps if raw.startswith("-") else steps
                except ValueError:
                    pass
            else:
                try:
                    info.numeric_eval = float(raw)
                except ValueError:
                    pass
        dm = _DEPTH_RE.search(msg)
        if dm:
            try:
                info.depth = int(dm.group(2) or dm.group(1))
            except ValueError:
                pass
        tm = _TIME_RE.search(msg)
        if tm:
            try:
                info.elapsed_ms = int(tm.group(1))
            except ValueError:
                pass
        nm = _NODE_RE.search(msg)
        if nm:
            try:
                info.nodes = int(nm.group(1))
            except ValueError:
                pass
        if " PV " in f" {msg} " or msg.startswith("PV "):
            tokens = msg.split()
            pv = []
            for tok in tokens:
                if _PV_PART_RE.match(tok):
                    pv.append(tok)
            if pv:
                info.pv = pv

