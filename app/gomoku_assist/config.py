"""配置持久化（便携，写在程序同级目录）。"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional

APP_NAME = "GomokuAssist"

# 「比赛模式（最强）」一键预设：键名与 config.json / 界面控件一一对应。
# 一键套用后写盘，界面状态显示「当前：比赛模式（最强）」；任一参数被手动改动即回落「自定义」。
PRESET_MATCH: dict = {
    "rule": 1,                    # 标准禁手（Rapfi 禁手规则 renju）
    "think_ms": 25000,            # 单步思考 25 秒上限（普通局与禁手局共用）
    "threads": 12,
    "catch_depth": 16,
    "catch_nodes": 20000,
    "catch_ms": 300,
    "catch_double_three": True,
    # 三手交换换边建议：比赛模式开启（前三手完成后评估换/不换边，短时限不拖慢求解）
    "swap_advice": True,
    # 跟随落子方默认关闭：比赛模式只在我方回合给建议，不替对手落子。
    # （开启后按当前落子方给建议，会在对手回合也出指引，与"只帮我下"相悖。）
    "follow_turn": False,
    "color_probe": True,
    "color_validate": True,
    "auto_solve": True,
    "show_overlay": True,
}
PRESET_MATCH_NAME = "比赛模式（最强）"
PRESET_CUSTOM_NAME = "自定义"


def base_dir() -> str:
    """程序所在目录：打包后为 exe 目录，源码运行时为项目目录。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_dir() -> str:
    """只读资源目录：onefile 打包时为解包临时目录。"""
    return getattr(sys, "_MEIPASS", base_dir())


def user_data_dir() -> str:
    """配置持久化目录（用户目录，不受重建/覆盖安装 exe 影响）。"""
    root = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(root, APP_NAME)


def default_config_path() -> str:
    """配置文件路径：放用户目录，重建 exe（--clean 清空 dist）不再丢失标定。

    兼容旧版：用户目录还没有配置时，把程序目录里已有的 config.json
    （含已完成的 board.corners 标定）原样迁移过去。
    """
    path = os.path.join(user_data_dir(), "config.json")
    legacy = os.path.join(base_dir(), "config.json")
    if not os.path.exists(path) and os.path.isfile(legacy):
        try:
            with open(legacy, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
            else:
                return legacy
        except Exception:
            return legacy
    return path


class Settings:
    """轻量键值配置。"""

    DEFAULTS: dict = {
        "engine_exe": "",
        "engine_workdir": "",
        # 单步思考时限（ms）：上限 25000（25 秒），默认按比赛模式的 25 秒。
        # 普通局与禁手局共用同一时限（已合并，不再单独配置禁手强度）。
        "think_ms": 25000,
        # 多步抓禁（VCF 连续冲四逼迫 / 双活三逼禁）搜索参数。
        # catch_depth：VCF 最大步数；catch_nodes：单次评估节点上限；
        # catch_ms：单帧抓禁评估时限（ms，超出即跳过本帧结论）。多步杀棋搜索常需
        # 100~150ms，默认 300ms 留足余量，避免负载下超时导致抓禁时不显示指引。
        "catch_depth": 16,
        "catch_nodes": 20000,
        "catch_ms": 300,
        # 是否启用双活三逼禁检测
        "catch_double_three": True,
        # 是否启用多步 VCT 威胁搜索（活三接冲四等，VCF 与双活三覆盖不到的多手杀）
        "catch_vct": True,
        "vct_depth": 4,
        "vct_nodes": 400,
        "vct_ms": 40,
        "threads": 12,
        # 禁手规则：0=无禁手(freestyle) / 1=标准禁手。连珠(2)已并入标准禁手，
        # 旧配置存量的 2 会在 load() 时迁移为 1（两者行为本就完全一致）。
        # 默认标准禁手：多数对局为禁手局，默认即检测三三/四四/长连并排除禁手点，
        # 避免"玩禁手局却忘了切规则、程序按无禁手给出禁手点"。玩无禁手局请手动切回 0。
        "rule": 1,
        # 黑3 开局策略（三手交换前）：strong=确定性固定应对（白2 关于天元的
        # 中心对称点，2026-12-02 改——引擎短时限求解在多个等价点间抖动导致
        # "第3步指引乱跳"，固定开局彻底消除抖动、折中稳健不被换边），
        # balanced=旧的引擎两阶段平衡均势评估（可选对照）。
        "black3_strategy": "strong",
        # 三手交换：前三手须落在开局区域内。默认 -1=标准连珠开局（按手数 天元/3×3/5×5）。
        "opening_area": -1,
        # 三手交换换边建议：默认开启（对手摆完黑1-白2-黑3后评估换/不换边，
        # 按引擎两侧期望分给结论）。评估用短时限，不拖慢本手求解。
        "swap_advice": True,
        # 跟随落子方：始终按盘面实际落子方给建议（换边后仍出建议）
        "follow_turn": False,
        # 我方执子颜色自动识别：默认开启（按左侧栏棋子图标自动判定我方执黑/执白）。
        "color_probe": True,
        # 我方棋子图标采样框（帧内物理像素 x, y, w, h），空表示未标定
        "color_probe_rect": [],
        # 我方所在栏位：bottom=下方 / top=上方
        "color_probe_side": "bottom",
        # 防抖：连续多少帧判定一致才切换我方颜色
        "color_probe_need": 3,
        # 自动定位棋子图标：在 ROI 内自动找实心圆图标，免手工框选（失败回退手工框选）
        "color_auto_locate": True,
        # 自动定位搜索区域 ROI（帧内物理像素 x, y, w, h）；空表示按左侧栏默认区域
        "color_roi": [],
        # 落子一致性校验：新增子颜色与识别结果不符且连续冲突时告警并强制重判
        "color_validate": True,
        "monitor_index": 1,
        "window_name": "",
        "self_color": "auto",
        "show_overlay": True,
        "show_label": True,
        "show_pulse": True,
        "show_hud": True,
        "hud_corner": "bottom-right",
        "hud_opacity": 0.94,
        # font_scale：界面基础字号（pt），界面字号滑块拖动即时生效、松手写盘
        "font_scale": 11,
        "keepalive_ms": 1000,
        "sound_alert": False,
        "auto_solve": True,
        # 完全形态：关闭渐进式浅搜即时点，引擎用满思考时限全力搜索（响应慢、棋力最强）
        "full_power": False,
        "board": {},
        "preview_fps": 10,
        # 热键与定格（全局热键按下即抓整屏一帧定格，标定/校对都基于这一帧）
        "hotkey": "F8",
        # 全屏独占游戏内浮窗收不到点击，用全局热键直接操作：换色 / 启停
        "hotkey_color": "F9",
        "hotkey_run": "F10",
        "hotkey_rule": "F11",
        # 一键刷新：作废识别证据与缓存，重新检测局面并重新思考
        "hotkey_refresh": "F12",
        "freeze_auto_detect": True,
        "detect_min_confidence": 0.30,
        "detect_on_start": True,
        # 标定模式：主窗置顶并缩为小窗，避免遮挡游戏画面
        "calibration_mode": False,
        "compact_width": 860,
        "compact_height": 620,
        # 高级参数折叠区展开状态：默认收起，只留核心操作 + 比赛模式 + 最少必要项
        "advanced_open": False,
        # 当前参数档位：match=比赛模式（最强）/ custom=自定义
        "preset": "custom",
    }

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or default_config_path()
        self.data: dict = dict(self.DEFAULTS)
        self.load()

    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except Exception:
            pass
        # 一次性迁移：连珠(2)已并入标准禁手(1)——两者下发同一引擎规则、同一套
        # 本地禁手内核，行为完全一致；旧配置存量的 2 统一迁移，避免界面索引越界。
        if self.data.get("rule") == 2:
            self.data["rule"] = 1
            self.save()
        # 一次性迁移：旧版本把换边建议功能移除后，每次保存都机械写入
        # swap_advice=false，用户并无"关闭"的真实意图。首个新版启动时纠正为
        # 开启并写入迁移标记；之后用户手动改回 false 会被尊重，不再纠正。
        if not self.data.get("swap_advice_migrated"):
            self.data["swap_advice"] = bool(self.DEFAULTS.get("swap_advice", True))
            self.data["swap_advice_migrated"] = True
            self.save()

    def save(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, ensure_ascii=False, indent=2)
            return True
        except Exception:
            return False

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, self.DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    # ------------------------------------------------------------ 比赛模式预设
    def apply_match_preset(self) -> dict:
        """套用「比赛模式（最强）」：把 PRESET_MATCH 逐项写入并标记档位为 match。

        返回真正写入的键值对，供界面与自测逐项比对（预设与 config 必须完全一致）。
        """
        for key, value in PRESET_MATCH.items():
            self.set(key, value)
        self.set("preset", "match")
        return dict(PRESET_MATCH)

    def mark_custom(self) -> None:
        """任一参数被手动改动即回落「自定义」档位。"""
        self.set("preset", "custom")

    def preset_mismatch(self) -> list:
        """返回与比赛模式预设不一致的键列表（空列表表示当前就是比赛模式）。"""
        return [k for k, v in PRESET_MATCH.items()
                if self.get(k) != v]


def find_engine() -> tuple:
    """定位引擎可执行文件与工作目录。返回 (exe, workdir)。"""
    names = ("pbrain-rapfi-windows-avx2.exe",
             "pbrain-rapfi-windows-avxvnni.exe",
             "pbrain-rapfi-windows-sse.exe")
    candidates = []
    env = os.environ.get("GOMOKU_ENGINE")
    if env:
        candidates.append(env)

    roots = [resource_dir(), base_dir()]
    # 源码运行时向上多探两级，兼容 engine 放在项目根目录的情况
    cur = base_dir()
    for _ in range(2):
        cur = os.path.dirname(cur)
        if cur and cur not in roots:
            roots.append(cur)

    for root in roots:
        for sub in ("engine", os.path.join("src", "engine"), ""):
            for name in names:
                candidates.append(os.path.join(root, sub, name) if sub else os.path.join(root, name))
    for path in candidates:
        if path and os.path.isfile(path):
            return path, os.path.dirname(path)
    return "", ""
