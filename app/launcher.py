"""打包入口：GUI 主程序 + 命令行诊断模式。

用法：
    GomokuAssist.exe              正常启动界面
    GomokuAssist.exe --selftest   离线自检（合成棋盘 → 识别 → Rapfi 求解）
    GomokuAssist.exe --livetest   全屏采集联调（会短暂全屏遮挡桌面）
诊断结果写入 exe 同目录 diagnostic.log，致命错误写入 fatal.log。
"""

import contextlib
import io
import os
import sys
import traceback

if getattr(sys, "frozen", False):
    HERE = os.path.dirname(os.path.abspath(sys.executable))
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _write(name: str, text: str) -> None:
    try:
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
            fh.write(text)
    except Exception:
        pass


def _run_diagnostic(mode: str) -> int:
    buf = io.StringIO()
    code = 0
    try:
        if mode == "selftest":
            import selftest as mod
        else:
            import test_live as mod
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            code = int(mod.main() or 0)
    except SystemExit as exc:
        code = int(exc.code or 0)
    except BaseException:
        buf.write(traceback.format_exc())
        code = 1
    _write("diagnostic.log", buf.getvalue())
    return code


def main() -> int:
    argv = sys.argv[1:]
    _write("startup.log", "argv=%r\nfrozen=%r\nHERE=%s\n" % (argv, getattr(sys, "frozen", False), HERE))
    if "--selftest" in argv:
        return _run_diagnostic("selftest")
    if "--livetest" in argv:
        return _run_diagnostic("livetest")

    try:
        from gomoku_assist.crashguard import install as install_crash_guard

        install_crash_guard(HERE)
    except Exception:
        pass

    from gomoku_assist.main import main as gui_main
    return gui_main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        _write("fatal.log", traceback.format_exc())
        sys.exit(1)
