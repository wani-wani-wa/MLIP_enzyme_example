"""matplotlib だけで ML 領域を球と棒で描く (動画のフレーム用; PyMOL などが無くても動く).

奥行きの順に描く (画家のアルゴリズム): 原子は円, 結合は両端の原子の色の半分ずつの線。遠い物ほど白に寄せる (霧)。
反応で切れる結合 / できる結合 (reaction_pairs) は距離に応じて実線 (結合) / 点線 (切れかけ・できかけ) /
なし で描き, 距離を書く。

  view = View.from_atoms(xyz, focus_idx)   # focus の原子の主軸で向きを決める (平面の分子なら面を正面に)
  draw(ax, xyz, atoms, styles, view, reaction_pairs=[(i, j, "forming"), ...])
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .figstyle import CAT, ELEMENT_COLORS, ELEMENT_RADII, INK, INK2

# 表示の種類ごとの原子の半径 (Å) と結合の太さ (pt / Å の比; 図の大きさで調整)
STYLE = {
    "ball": {"r": 0.32, "rH": 0.2, "bond": 0.13},  # 基質
    "stick": {"r": 0.14, "rH": 0.09, "bond": 0.11},  # ポケットの残基
    "water": {"r": 0.2, "rH": 0.12, "bond": 0.08},  # 水
    "hidden": None,
}
PAIR_COLORS = {"forming": CAT[1], "breaking": CAT[0]}
SUBSTRATE_C = "#3d3d3d"


@dataclass
class View:
    R: np.ndarray  # (3, 3): 行が画面の x, y, 奥行き (手前が +)
    center: np.ndarray
    half_width: float  # Å (画面の半分の幅)

    @classmethod
    def from_atoms(cls, xyz: np.ndarray, focus: np.ndarray, pad: float = 2.0, all_idx: np.ndarray | None = None,
                   tilt_deg: float = 20.0):
        """focus の原子の主軸: 最大 → x, 2 番目 → y, 最小 (面の法線) → 奥行き。少し傾けて立体感を出す。"""
        P = xyz[focus]
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c)
        R = Vt.copy()
        if np.linalg.det(R) < 0:
            R[2] *= -1
        a = np.deg2rad(tilt_deg)
        tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        R = tilt @ R
        pts = (xyz[all_idx if all_idx is not None else focus] - c) @ R.T
        hw = float(np.max(np.abs(pts[:, :2]))) + pad
        return cls(R, c, hw)


def project(xyz: np.ndarray, view: View) -> np.ndarray:
    return (xyz - view.center) @ view.R.T


def _color(element: str, style: str):
    if element == "C" and style == "ball":
        return SUBSTRATE_C  # 基質の炭素はポケットの残基 (灰色) と区別する
    return ELEMENT_COLORS.get(element, "#b07cc6")


def _fog(color, f: float):
    from matplotlib.colors import to_rgb

    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def draw(ax, xyz: np.ndarray, elements: list[str], styles: list[str], view: View,
         bonds: list[tuple[int, int]], reaction_pairs: list[tuple[int, int, str]] = (),
         partial: tuple[float, float] = (1.7, 3.0), labels: dict[int, str] | None = None,
         fog: float = 0.55, pt_per_A: float | None = None) -> None:
    """1 フレームを描く。bonds は reaction_pairs を含まないこと (反応の結合は距離で描き分ける)。"""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    p = project(xyz, view)
    zmin, zmax = p[:, 2].min(), p[:, 2].max()
    depth = (zmax - p[:, 2]) / max(zmax - zmin, 1e-6)  # 0 = 手前, 1 = 奥
    if pt_per_A is None:
        bb = ax.get_window_extent()
        pt_per_A = bb.width * 72 / ax.figure.dpi / (2 * view.half_width)
    items = []  # (z, kind, data)

    def radius(i):
        st = STYLE.get(styles[i])
        if st is None:
            return 0.0
        return st["rH"] if elements[i] == "H" else st["r"] * (ELEMENT_RADII.get(elements[i], 0.76) / 0.76) ** 0.5

    for i in range(len(xyz)):
        if STYLE.get(styles[i]) is not None:
            items.append((p[i, 2], "atom", i))
    for i, j in bonds:
        if STYLE.get(styles[i]) is None or STYLE.get(styles[j]) is None:
            continue
        m = 0.5 * (p[i] + p[j])
        items.append((0.5 * (p[i, 2] + m[2]) - 0.01, "half", (i, j, m)))
        items.append((0.5 * (p[j, 2] + m[2]) - 0.01, "half", (j, i, m)))
    for i, j, kind in reaction_pairs:
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        items.append((0.5 * (p[i, 2] + p[j, 2]) - 0.005, "rx", (i, j, kind, d)))
    items.sort(key=lambda x: x[0])
    for z, kind, data in items:
        zo = 2 + (z - zmin) / max(zmax - zmin, 1e-6)
        if kind == "atom":
            i = data
            r = radius(i)
            col = _fog(_color(elements[i], styles[i]), fog * depth[i])
            ax.add_patch(Circle((p[i, 0], p[i, 1]), r, facecolor=col, edgecolor=_fog("#444444", fog * depth[i]),
                                lw=0.5, zorder=zo))
            if r > 0.15:  # 光沢
                ax.add_patch(Circle((p[i, 0] - 0.3 * r, p[i, 1] + 0.3 * r), 0.3 * r, facecolor="white",
                                    edgecolor="none", alpha=0.45, zorder=zo + 1e-4))
        elif kind == "half":
            i, j, m = data
            st = STYLE[styles[i]] if STYLE[styles[i]]["bond"] <= STYLE[styles[j]]["bond"] else STYLE[styles[j]]
            col = _fog(_color(elements[i], styles[i]), fog * depth[i])
            lw = st["bond"] * 2 * pt_per_A
            ax.add_line(Line2D([p[i, 0], m[0]], [p[i, 1], m[1]], color=_fog("#444444", fog * depth[i]),
                               lw=lw + 1.0, solid_capstyle="butt", zorder=zo - 2e-4))
            ax.add_line(Line2D([p[i, 0], m[0]], [p[i, 1], m[1]], color=col, lw=lw, solid_capstyle="butt",
                               zorder=zo - 1e-4))
        else:
            i, j, rk, d = data
            if d > partial[1]:
                continue
            col = PAIR_COLORS.get(rk, INK2)
            lw = STYLE["ball"]["bond"] * 2 * pt_per_A
            if d < partial[0]:
                ax.add_line(Line2D([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=col, lw=lw * 0.8,
                                   solid_capstyle="round", zorder=zo))
            else:
                ax.add_line(Line2D([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], color=col, lw=max(1.5, lw * 0.45),
                                   ls=(0, (2, 1.5)), dash_capstyle="round", zorder=zo))
            m = 0.5 * (p[i] + p[j])
            ax.annotate(f"{d:.2f} Å", (m[0], m[1]), textcoords="offset points", xytext=(6, -10), fontsize=8,
                        color=INK, zorder=50,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": col, "lw": 0.8, "alpha": 0.9})
    for i, text in (labels or {}).items():
        ax.annotate(text, (p[i, 0], p[i, 1]), textcoords="offset points", xytext=(5, 5), fontsize=7, color=INK2,
                    zorder=49)
    ax.set_xlim(-view.half_width, view.half_width)
    ax.set_ylim(-view.half_width, view.half_width)
    ax.set_aspect("equal")
    ax.set_axis_off()


__all__ = ["PAIR_COLORS", "STYLE", "View", "draw", "project"]
