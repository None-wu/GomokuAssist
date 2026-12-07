"""运行指定脚本并把完整输出写入日志（规避终端输出被干扰）。"""

import os
import runpy
import sys
import traceback

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp", "live.log")


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def write(self, s):
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.f.flush()


def main() -> int:
    target = sys.argv[1]
    tee = Tee(LOG)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = tee
    code = 0
    try:
        runpy.run_path(target, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        tee.f.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
