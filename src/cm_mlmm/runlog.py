"""実行ログの設定と進捗ファイル (長い GPU 計算を別の端末から見張るため).

* setup_logging(out): 画面 (stderr) と <out>/run.log の両方に書く。最初に実行環境 (コマンド, GPU,
  パッケージの版, git のコミット) を記録し, 捕まえなかった例外も run.log に残す。
* Progress: <out>/<env>/progress.json を段階ごと・窓ごとに上書きする (scripts/monitor.py が読む)。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(out: str | Path, level: int = logging.INFO, filename: str = "run.log") -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):  # 2 回呼ばれても二重に書かない
        if getattr(h, "_cm_mlmm", False):
            root.removeHandler(h)
    fmt = logging.Formatter(FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(path, mode="a", encoding="utf-8")):
        h.setFormatter(fmt)
        h.setLevel(level)
        h._cm_mlmm = True
        root.addHandler(h)
    logging.captureWarnings(True)
    for noisy in ("matplotlib", "PIL", "urllib3", "httpx", "huggingface_hub", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("pint").setLevel(logging.ERROR)  # "Redefining '[electric_potential]'" (openff.units; 無害)

    prev = sys.excepthook

    def hook(tp, val, tb):
        if not issubclass(tp, KeyboardInterrupt):
            logging.getLogger("run").critical("uncaught exception", exc_info=(tp, val, tb))
        else:
            logging.getLogger("run").warning("interrupted (Ctrl-C)")
        prev(tp, val, tb)

    sys.excepthook = hook
    log_environment()
    return path


def log_environment() -> None:
    lg = logging.getLogger("run")
    lg.info("=" * 70)
    lg.info("command: %s", " ".join([sys.executable, *sys.argv]))
    lg.info("host %s  pid %d  python %s  cwd %s", platform.node(), os.getpid(), platform.python_version(), os.getcwd())
    lg.info("git: %s", _git())
    from importlib.metadata import PackageNotFoundError, version

    vers = {}
    for dist in ("openmm", "openmmml", "torch", "fairchem-core", "warp-lang", "openff-toolkit", "openff-nagl"):
        try:
            vers[dist] = version(dist)
        except PackageNotFoundError:
            vers[dist] = "-"
    lg.info("versions: %s", ", ".join(f"{k} {v}" for k, v in vers.items()))
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            lg.info("GPU: %s (sm_%d%d, %.1f GB), CUDA %s", p.name, p.major, p.minor, p.total_memory / 2**30,
                    torch.version.cuda)
        else:
            lg.info("GPU: none visible to torch")
    except Exception as e:  # noqa: BLE001
        lg.info("GPU: unknown (%s)", e)


def _git() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return f"{rev}{' (uncommitted changes)' if dirty else ''}" if rev else "not a git checkout"
    except Exception:  # noqa: BLE001
        return "unknown"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Progress:
    """<outdir>/progress.json: 今どの段階か, 何窓終わったか, 窓ごとの統計, 残り時間の見積もり。

    書き込みは一時ファイル経由の置き換えなので, 読む側が書きかけのファイルを見ることはない。
    """

    def __init__(self, outdir: str | Path, env: str, n_windows: int = 0, **meta):
        self.path = Path(outdir) / "progress.json"
        self._t0 = time.time()
        self.data = {"env": env, "stage": "start", "started": _now(), "updated": _now(), "pid": os.getpid(),
                     "host": platform.node(),
                     "n_windows": n_windows, "windows_done": 0, "windows": [], "stages": [], **meta}
        self.write()

    def stage(self, name: str, **info) -> None:
        self.data["stage"] = name
        self.data["stages"].append({"stage": name, "at": _now(), "elapsed_min": self._elapsed_min(), **info})
        self.write()

    def update(self, **info) -> None:
        self.data.update(info)
        self.write()

    def window(self, entry: dict) -> None:
        w = self.data["windows"]
        w.append(entry)
        self.data["windows_done"] = len(w)
        walls = [x["wall_s"] for x in w if x.get("wall_s")]
        left = self.data["n_windows"] - len(w)
        if walls and left >= 0:
            recent = walls[-5:]
            self.data["eta_min"] = round(sum(recent) / len(recent) * left / 60, 1)
            self.data["eta_at"] = datetime.fromtimestamp(time.time() + sum(recent) / len(recent) * left).astimezone(
            ).isoformat(timespec="minutes")
        self.write()

    def fail(self, err: BaseException) -> None:
        self.data["stage"] = "failed"
        self.data["error"] = f"{type(err).__name__}: {err}"[:2000]
        self.write()

    def _elapsed_min(self) -> float:
        return round((time.time() - self._t0) / 60, 2)

    def write(self) -> None:
        self.data["updated"] = _now()
        self.data["elapsed_min"] = self._elapsed_min()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=float))
        tmp.replace(self.path)
