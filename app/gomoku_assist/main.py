"""程序入口。"""

from __future__ import annotations

import ctypes
import os
import sys
import traceback


def _setup_dpi() -> None:
    """保持进程 DPI 感知，确保截图物理像素与窗口坐标可换算。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _report_fatal(exc_text: str) -> None:
    """打包为无控制台程序时，异常不能只打印，需要弹窗并落日志。"""
    log_path = os.path.join(os.path.dirname(sys.argv[0]), "startup_error.log")
    try:
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write(exc_text)
    except Exception:
        log_path = "(无法写入日志)"
    try:
        from PyQt5.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(None, "启动失败", f"{exc_text}\n\n日志：{log_path}")
    except Exception:
        try:
            input("启动失败，按回车退出…")
        except Exception:
            pass


def main() -> int:
    _setup_dpi()

    from gomoku_assist.crashguard import install as install_crash_guard

    install_crash_guard()

    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from gomoku_assist.config import Settings
    from gomoku_assist.panel import MainWindow

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("GomokuAssist")
    app.setApplicationDisplayName("Gomoku Assist")
    # 黑白主控主题：Fusion 风格 + 深色调色板，保证消息框/下拉弹出层同样黑底白字
    from gomoku_assist import theme as ui_theme

    app.setStyle("Fusion")
    app.setPalette(ui_theme.build_palette())

    settings = Settings()
    window = MainWindow(settings)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        _report_fatal(traceback.format_exc())
        sys.exit(1)
