"""事後解析の図の共通の体裁 (cm/analyze.py, cm/media.py)。

色の役割:
  CAT        区別 (R / P / 3 本目) — 順番を固定して使う (色覚の違いで隣り合う色が区別できる順)
  BLUE_RAMP  量 (時間の経過, 窓の順, 自由エネルギー) — 1 色の濃淡 (薄い = 小さい / 早い)
  GAP        警告 (窓が重ならない区間など) — 必ず文字のラベルと一緒に使う
文字は INK / INK2 (系列の色は使わない)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
CAT = ["#257de0", "#f47230", "#00b894"]  # 青 (R, 1 本目), 橙 (P, 2 本目), 青緑 (3 本目)
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
             "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]  # 100 .. 700
GAP = "#dc3c3d"
NEUTRAL = "#bdbdbd"
BASIN_COLORS = {"R": CAT[0], "P": CAT[1]}

# 原子の色 (構造の図; CPK に近く, 炭素だけ灰色を濃くする)
ELEMENT_COLORS = {"H": "#f2f2f2", "C": "#7d7d7d", "N": "#3f6fd8", "O": "#e0453a", "S": "#e2c23b", "P": "#f08a24"}
ELEMENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07}  # 共有結合半径 (Å)


def setup(font_cjk: bool = True) -> None:
    """matplotlib の既定 (Agg, 細い線, 控えめな軸と格子, 日本語フォントがあれば使う)。"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager

    rc = matplotlib.rcParams
    rc.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.constrained_layout.use": True, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5,
        "lines.markersize": 4, "axes.unicode_minus": False, "image.cmap": "cm_blue",
    })
    if font_cjk:
        names = {f.name for f in font_manager.fontManager.ttflist}
        for name in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "Hiragino Sans", "Yu Gothic"):
            if name in names:
                rc["font.family"] = name
                break
    try:
        matplotlib.colormaps.register(seq_cmap(), name="cm_blue")
        matplotlib.colormaps.register(seq_cmap(reverse=True), name="cm_blue_r")
    except ValueError:
        pass  # 登録済み


def seq_cmap(reverse: bool = False, lo: int = 0):
    """BLUE_RAMP の連続カラーマップ (lo: 使い始める段; 線の色に使うときは薄すぎる段を飛ばす)。"""
    from matplotlib.colors import LinearSegmentedColormap

    ramp = ["#f4f9ff"] + BLUE_RAMP if lo == 0 else BLUE_RAMP[lo:]
    return LinearSegmentedColormap.from_list("cm_blue" + ("_r" if reverse else ""), ramp[::-1] if reverse else ramp)


def ramp_colors(n: int, lo: int = 3) -> list:
    """順序のある n 本の線の色 (早い / 小さい = 薄い)。lo=3 で背景と 2:1 以上のコントラストを保つ。"""
    cm = seq_cmap(lo=lo)
    return [cm(x) for x in (np.linspace(0, 1, n) if n > 1 else [1.0])]


def _wrap_titles(fig) -> None:
    """軸の幅に収まらないタイトルを折り返す (constrained layout が長いタイトルのために列を広げないように)。"""
    import textwrap

    w_fig = fig.get_size_inches()[0]
    for ax in fig.axes:
        if not ax.get_visible() or ax.get_label() == "<colorbar>":
            continue
        t = ax.get_title(loc="left")
        if not t or "\n" in t:
            continue
        width_in = ax.get_position().width * w_fig
        n = max(12, int(width_in * 72 / (ax.title.get_fontsize() * 0.95)))  # 全角 1 字 ≈ フォントの大きさ
        cost = sum(1.0 if ord(c) > 0x2E80 else 0.55 for c in t)
        if cost > n:
            chars_per_line = int(len(t) * n / cost)
            ax.set_title("\n".join(textwrap.wrap(t, chars_per_line)), loc="left")


def save(fig, path: Path, formats: tuple[str, ...] = ("png",)) -> list[Path]:
    import matplotlib.pyplot as plt

    _wrap_titles(fig)
    out = []
    for fmt in formats:
        p = Path(path).with_suffix("." + fmt)
        fig.savefig(p)
        out.append(p)
    plt.close(fig)
    return out


def caption(ax, text: str, y: float | None = None) -> None:
    """図の下の注記 (グレーの小さい字)。図の下端の外に置く (constrained layout に影響させず, 保存では切れない)。
    y は使わない (以前の呼び出しとの互換のため)。"""
    import textwrap

    fig = ax.figure
    w = fig.get_size_inches()[0]
    fig.text(0.01, 0.0, textwrap.fill(text, max(60, int(w * 72 / 7 * 1.05))), fontsize=7, color=INK2, va="top",
             ha="left")


def label_end(ax, x, y, text: str, dx: float = 4) -> None:
    """線の右端に名前を書く (凡例の代わり)。"""
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(y)
    if ok.any():
        i = np.where(ok)[0][-1]
        ax.annotate(text, (x[i], y[i]), textcoords="offset points", xytext=(dx, 0), va="center", fontsize=8, color=INK)
