# GomokuAssist

Windows 上的实时五子棋辅助程序：全屏游戏画面 → 棋盘识别 → Rapfi 求解 → 浮窗标注落点。

程序**不自动落子**，只把建议落点、胜率、禁手点等标注在游戏画面上，由使用者自行操作。

> **许可：可自由使用、修改与分发，唯一限制是不得用于商业用途。** 详见 [LICENSE](LICENSE)。
> 版权所有 (c) 2026 None-wu。本项目为"公开源码、非商业使用"项目，不是 OSI 认证的开源项目。

## 功能

- 全屏画面采集（Windows Graphics Capture / DXGI），实时识别棋盘与黑白子
- 调用 Rapfi 引擎求解，浮窗透明置顶显示建议落点、胜率与 HUD
- 全局热键操作，无需把主面板切到前台（适配全屏独占游戏）
- 定格抓帧 + 自动棋盘检测标定，检测失败可手动点四角
- 支持标准禁手 / 无禁手规则，三手交换换边建议，禁手点与多步抓禁检测
- 终局（五连、和局、棋盘消失）自动清除落点

主要热键（默认）：`F8` 定格 / 恢复实时，`F9` 换色，`F10` 启停，`F11` 规则，`F12` 一键刷新。均可在主界面修改。

## 环境要求

- Windows 10/11
- Python 3.11（推荐，依赖版本据此环境锁定）
- 仅支持 Windows（依赖 winpty / windows_capture / Win32 API）

## 从源码运行

```bat
:: 1. 创建虚拟环境
python -m venv venv

:: 2. 安装依赖
venv\Scripts\pip install -r requirements.txt

:: 3. 准备引擎（见下方"引擎"一节），放到 engine\ 目录

:: 4. 运行
venv\Scripts\python.exe app\launcher.py
```

源码运行入口是 `app\launcher.py`。命令行诊断模式：

```bat
venv\Scripts\python.exe app\launcher.py --selftest    :: 离线自检（合成棋盘 → 识别 → Rapfi 求解）
```

> 注：`--livetest` 模式引用的 `test_live` 模块未包含在本仓库，该模式会记录日志但不影响主程序。

## 引擎

`engine/` 与 `src/` **未纳入本仓库**（体积大且为 GPL-3.0 授权）。需自行从
[Rapfi](https://github.com/dhbloo/rapfi) 获取 Windows 构建可执行文件与 `Networks` 网络权重，
解压后放到项目根目录的 `engine\` 下，保持 exe 与 `config.toml`、`*.bin.lz4` 同目录。

程序会自动在 `engine\`、`src\engine\` 等位置探测引擎（见 `app/gomoku_assist/config.py` 的
`find_engine()`），也可通过环境变量 `GOMOKU_ENGINE` 指定引擎可执行文件路径。

Rapfi 为 GPL-3.0 授权，其二次分发须遵守 GPL-3.0；本仓库不包含 Rapfi 的任何代码或权重。

## 构建 exe

```bat
build_fix.bat
```

脚本基于自身所在目录定位路径，产物在 `dist\GomokuAssist\`，构建日志写入 `temp\build2.log`。
打包后引擎目录会被复制到产物目录。

自检：`dist\GomokuAssist\GomokuAssist.exe --selftest`，退出码 0 为通过。

## 目录结构

```
app/
  launcher.py              入口（GUI + 命令行诊断，崩溃兜底）
  runner.py                源码直跑工具（输出重定向到日志）
  selftest.py              端到端自检
  selfplay.py              引擎自对弈测试
  diag_engine.py           引擎评分视角诊断
  config.json              默认配置模板（首次运行会迁移到用户目录）
  gomoku_assist/
    capture.py             WGC / DXGI 屏幕采集
    board.py               棋盘检测 + 交叉点采样识别
    controller.py          状态机：识别 → 求解 → 终局判定 → 重置
    engine.py              Rapfi 管道协议封装
    overlay.py             透明置顶浮窗（落点环、HUD、获胜连线）
    panel.py               主界面
    hotkey.py              全局热键（RegisterHotKey）
    renju.py               禁手判定内核
    verify.py              着法校验 / 有界 VCT
    winlayer.py            Win32 置顶与窗口层级
    screenmap.py           物理像素 ↔ Qt 逻辑像素换算
    selfcolor.py           执子颜色识别
    theme.py               配色主题
    feedback.py            提示音
    crashguard.py          excepthook / faulthandler
    config.py              配置持久化与引擎定位
build_fix.bat              PyInstaller 打包脚本
requirements.txt           Python 依赖
LICENSE                    非商业使用许可
```

## 许可与致谢

- 本程序源码：**可自由使用/修改/分发，禁止商用**，版权所有 (c) 2026 None-wu，详见 [LICENSE](LICENSE)。
- [Rapfi](https://github.com/dhbloo/rapfi)：GPL-3.0，由 dhbloo 开发。
- 依赖的 Python 库见 `requirements.txt`，各自遵循其原许可证。
