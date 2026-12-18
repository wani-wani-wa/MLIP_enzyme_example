#!/usr/bin/env python
"""記事用の動画と静止画, PyMOL / ChimeraX のレンダリング用のファイルを作る (事後; 計算はしない, GPU 不要).

  uv run python cm/media.py results/cm_explore                       # 全部
  uv run python cm/media.py results/cm_explore --env enzyme --only opes-movie path-movie
  uv run python cm/media.py results/cm_explore --pymol "pymol"       # PyMOL で高画質の画像と動画も作る

動画は ffmpeg があれば MP4, 無ければ GIF。分子は matplotlib で描く (PyMOL などが無くても作れる)。
高画質の図は render/ の PyMOL / ChimeraX のスクリプトで (--pymol で PyMOL をその場で走らせる)。

出力 (<out>/<env>/media/):
  opes_bias.mp4        OPES のバイアス ΔV(s, t) が積み上がっていく様子 (CV の地図 + 軌跡, 経路に沿った ΔV)
  reaction_opes.mp4    OPES で R → P へ移った瞬間の ML 領域 (ML の XTC, 0.01 ps ごと) と反応の結合の距離
  reaction_path.mp4    経路 US の窓ごとの代表構造を s の順に (間は線形補間) + PMF の上を動く点
  path_states.png      R・TS・P の代表構造 (経路 US) を並べた図 (反応の結合の距離つき)
  render/
    overview.pdb       平衡化後の全体 (タンパク質 + 基質 + ML の水 + 近くの MM の水; B 因子 = 領域:
                       0 MM のタンパク質, 1 ML の残基, 2 基質, 3 ML の水, 4 MM の水)
    state_R/TS/P.pdb   R・TS・P の ML 領域 (link H を除く; CONECT つき, 反応の結合は除いて距離で描く)
    path_morph.pdb     経路に沿った代表構造 (複数モデル)
    reactive.pdb       OPES の反応の瞬間 (複数モデル)
    render_pymol.pml   PyMOL 用 (overview.png, state_*.png, frames/ → morph / reactive の動画)
    render_chimerax.cxc ChimeraX 用 (同じ内容; chimerax --nogui --offscreen で)
    render.sh          PyMOL を走らせて ffmpeg で動画にする
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cm_mlmm import enhanced as enh  # noqa: E402
from cm_mlmm import figstyle as fs  # noqa: E402
from cm_mlmm import molrender as mr  # noqa: E402
from cm_mlmm import opes_bias as ob  # noqa: E402
from cm_mlmm import rxpath  # noqa: E402
from cm_mlmm import trajio as tj  # noqa: E402

log = logging.getLogger("media")
REACTION_PAIRS = [("C3", "O7", "breaking"), ("C1", "C9", "forming")]  # Claisen 転位 (analyze.py と同じ)
SUB_CHAIN = "Z"


# =========================================================================== 共通
def writer(path: Path, fps: int):
    """(writer, 実際のパス)。ffmpeg があれば MP4, 無ければ GIF。"""
    import matplotlib.animation as anim

    if anim.writers.is_available("ffmpeg"):
        return anim.FFMpegWriter(fps=fps, bitrate=4000, extra_args=["-pix_fmt", "yuv420p"]), path.with_suffix(".mp4")
    return anim.PillowWriter(fps=fps), path.with_suffix(".gif")


class MLScene:
    """ML 領域 (ml_region.pdb の並び = ML の XTC / extxyz の並び) の描き方。"""

    def __init__(self, top: tj.Atoms, ref_xyz: np.ndarray, water_A: float = 6.0):
        self.top = top
        n = len(top)
        self.sub = np.array([i for i in range(n) if top.chain[i] == SUB_CHAIN])
        self.sub_heavy = np.array([i for i in self.sub if top.element[i] != "H"])
        by = {top.name[i]: int(i) for i in self.sub}
        self.pairs = [(by[a], by[b], k) for a, b, k in REACTION_PAIRS if a in by and b in by]
        ex = {(i, j) for i, j, _ in self.pairs}
        self.bonds = tj.bonds_by_distance(ref_xyz, top.element, exclude=ex)
        nb: dict[int, list[int]] = {}
        for i, j in self.bonds:
            nb.setdefault(i, []).append(j)
            nb.setdefault(j, []).append(i)
        d_sub = np.min(np.linalg.norm(ref_xyz[:, None] - ref_xyz[self.sub_heavy][None], axis=2), axis=1) \
            if len(self.sub_heavy) else np.zeros(n)
        styles = []
        for i in range(n):
            r = top.resname[i]
            if r == tj.LINK:
                styles.append("hidden")
            elif top.chain[i] == SUB_CHAIN:
                styles.append("ball")
            elif r in tj.WATER:
                styles.append("water" if d_sub[i] <= water_A or top.element[i] == "H" else "hidden")
            elif top.element[i] == "H" and any(top.element[j] == "C" for j in nb.get(i, [])):
                styles.append("hidden")  # ポケットの残基の C–H は描かない
            else:
                styles.append("stick")
        for i in range(n):  # 水の H は O に合わせる
            if top.resname[i] in tj.WATER and top.element[i] == "H":
                o = [j for j in nb.get(i, []) if top.element[j] == "O"]
                styles[i] = styles[o[0]] if o else "hidden"
        self.styles = styles
        self.labels = {}
        seen = {}
        for i in range(n):
            if styles[i] == "stick" and top.element[i] != "H":
                key = (top.chain[i], int(top.resseq[i]))
                seen[key] = i  # 残基の最後の重原子 (側鎖の先) にラベル
        for (_, _), i in seen.items():
            self.labels[i] = top.res_label(i)
        self.shown = np.array([i for i in range(n) if styles[i] != "hidden"])

    def view(self, frames: np.ndarray) -> mr.View:
        v = mr.View.from_atoms(frames[0], self.sub_heavy, all_idx=self.shown)
        step = max(1, len(frames) // 20)
        hw = max(float(np.max(np.abs(mr.project(f[self.shown], v)[:, :2]))) for f in frames[::step])
        v.half_width = hw + 1.0
        return v

    def draw(self, ax, xyz, view, labels: bool = True):
        mr.draw(ax, xyz, self.top.element, self.styles, view, self.bonds, self.pairs,
                labels=self.labels if labels else None)

    def align(self, frames: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
        """基質の重原子で重ねる (基質が動かず, 結合の組み替えが見やすい)。"""
        ref = frames[0] if ref is None else ref
        return tj.align(frames, ref, self.sub_heavy)

    def pair_dist(self, frames: np.ndarray) -> list[np.ndarray]:
        return [np.linalg.norm(frames[:, i] - frames[:, j], axis=1) for i, j, _ in self.pairs]


def pair_label(scene: MLScene, k: int) -> str:
    i, j, kind = scene.pairs[k]
    return f"{scene.top.name[i]}–{scene.top.name[j]} ({'切れる' if kind == 'breaking' else 'できる'})"


# =========================================================================== 1. OPES のバイアスの動画
def opes_movie(env_dir: Path, mdir: Path, args) -> Path | None:
    import matplotlib.pyplot as plt

    run_dir = next((p.parent for p in sorted(env_dir.glob("explore_opes/run.json"))), None)
    if run_dir is None or not (run_dir / "KERNELS").exists():
        log.info("[%s] no OPES KERNELS; skipping opes-movie", env_dir.name)
        return None
    meta, s, cds = enh.load_run(run_dir)
    if len(cds) != 2:
        log.info("[%s] opes-movie draws 2 CVs (this run has %d)", env_dir.name, len(cds))
        return None
    names = [cd.name for cd in cds]
    t, X, _ = enh.colvar_cvs(run_dir)
    klog = ob.read_kernels(run_dir / "KERNELS")
    if len(t) < 3 or not len(klog.t):
        return None
    T = float(t[-1])
    t0 = float(klog.t[min(2, len(klog.t) - 1)])
    # 最初は積み重なりが速いので, 時刻は等比と等差を混ぜる
    n = args.frames
    times = np.unique(np.r_[np.geomspace(max(t0, T / 500), T, n // 2), np.linspace(t0, T, n - n // 2)])
    axes = [np.linspace(cd.lo, cd.hi, 90) for cd in cds]
    pinfo = json.loads((env_dir / "path.json").read_text()) if (env_dir / "path.json").exists() else None
    nodes = np.asarray(pinfo["nodes"], float) if pinfo and pinfo.get("names") == names else None
    path_fine = rxpath.resample(nodes, n=200) if nodes is not None else None
    h = ob.bias_history(run_dir, times, axes=axes, extra_points=path_fine)
    V0 = h["prefactor"] * h["kT_kcal"] * np.log(float(klog.consts["epsilon"]))
    dV = h["V"] - V0
    vmax = float(np.nanmax(dV))
    from matplotlib.ticker import MaxNLocator

    levels = MaxNLocator(20).tick_values(0, vmax)
    basins = meta.get("basins") or {}
    fig = plt.figure(figsize=(11, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    sp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_fine, axis=0), axis=1))] if path_fine is not None else None
    w, out = writer(mdir / "opes_bias", args.fps)
    trail_ps = max(T / 50, 1.0)
    from matplotlib.patches import Rectangle

    cbar = None
    with w.saving(fig, str(out), dpi=args.dpi):
        for k, tk in enumerate(h["t"]):
            ax.cla()
            cf = ax.contourf(axes[0], axes[1], dV[k].T, levels=levels, cmap="cm_blue")
            if cbar is None:
                cbar = fig.colorbar(cf, ax=ax, pad=0.01, shrink=0.9)
                cbar.set_label("ΔV (kcal/mol)")
            m = (t <= tk) & (t >= tk - trail_ps)
            ax.plot(X[m, 0], X[m, 1], color=fs.INK, lw=0.6, alpha=0.7)
            kc = klog.centers[klog.t <= tk + 1e-9] * h["scale"]
            ax.plot(kc[:, 0], kc[:, 1], ".", color=fs.CAT[1], ms=2, mew=0)
            j = int(np.searchsorted(t, tk, side="right")) - 1
            if j >= 0:
                ax.plot(X[j, 0], X[j, 1], "o", ms=7, mfc="white", mec=fs.INK, mew=1.5)
            if nodes is not None:
                ax.plot(nodes[:, 0], nodes[:, 1], "--", color=fs.INK, lw=0.8)
            for bn, box in basins.items():
                if names[0] in box and names[1] in box:
                    (x0, x1), (y0, y1) = box[names[0]], box[names[1]]
                    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ls="--",
                                           ec=fs.BASIN_COLORS.get(bn, fs.INK2)))
                    ax.text(x0, y1, f" {bn}", va="top", fontsize=9, color=fs.INK)
            ax.set_xlabel(f"{names[0]} ({cds[0].unit_label})")
            ax.set_ylabel(f"{names[1]} ({cds[1].unit_label})")
            ax.set_title(f"t = {tk:7.1f} ps   カーネル {h['n_deposited'][k]} 個 (圧縮後 {h['n_kernels'][k]})")
            ax.grid(False)
            ax2.cla()
            if sp is not None:
                for kk in range(0, k, max(1, k // 12)):
                    ax2.plot(sp, h["V_extra"][kk] - V0, color=fs.BLUE_RAMP[3], lw=0.8)
                ax2.plot(sp, h["V_extra"][k] - V0, color=fs.CAT[0], lw=2.2)
                ax2.set_ylim(-0.5, vmax * 1.05)
                ax2.set_xlabel("経路に沿った s (R = 0)")
                ax2.set_ylabel("ΔV (kcal/mol)")
                ax2.set_title("経路に沿ったバイアス (薄い線: それまでの時刻)")
            else:
                ax2.plot(t[t <= tk], X[t <= tk, 0], color=fs.CAT[0], lw=0.6)
                ax2.set_xlim(0, T)
                ax2.set_xlabel("時間 (ps)")
                ax2.set_ylabel(names[0])
            fig.suptitle(f"{env_dir.name}: OPES のバイアスの積み重なり", x=0.02, ha="left", fontsize=11)
            w.grab_frame()
    plt.close(fig)
    log.info("[%s] %s (%d frames)", env_dir.name, out, len(h["t"]))
    return out


# =========================================================================== ML の XTC を読む
def ml_frames(env_dir: Path, prefix: str) -> tuple[tj.Atoms, np.ndarray, np.ndarray] | None:
    """段階 (tag が prefix で始まる) の ML の XTC を時間順につないで返す: (topology, xyz Å, 時刻 ps)。"""
    xs, ts, top = [], [], None
    for st in tj.find_stages(env_dir):
        if not st.tag.startswith(prefix) or st.xtc_ml is None or st.top_ml is None:
            continue
        t_ = tj.read_pdb_atoms(st.top_ml)
        try:
            xyz, _, tx = tj.read_xtc(st.xtc_ml)
        except Exception as e:  # noqa: BLE001
            log.warning("[%s] %s: %s", env_dir.name, st.xtc_ml, e)
            continue
        if xyz.shape[1] != len(t_):
            continue
        top = t_
        xs.append(xyz)
        ts.append(tx)
    if not xs:
        return None
    t = np.concatenate(ts)
    o = np.argsort(t, kind="stable")
    return top, np.concatenate(xs)[o], t[o]


def reactive_window(env_dir: Path, t: np.ndarray, scene: MLScene, xyz: np.ndarray, pre: float, post: float):
    """R から出て P に入るまで (path.json の t_exit_R / t_enter_P) の前後。無ければ最も反応に近づいた所。"""
    p = env_dir / "path.json"
    info = json.loads(p.read_text()) if p.exists() else {}
    a, b = info.get("t_exit_R_ps"), info.get("t_enter_P_ps")
    if a is not None and b is not None and b >= a:
        return a - pre, b + post, "OPES で R から P へ移った区間"
    d = scene.pair_dist(xyz)
    if len(d) == 2:
        prog = d[0] - d[1]  # 切れる − できる: 大きいほど P 側
        k = int(np.argmax(prog))
        return t[k] - (pre + post), t[k] + (pre + post) / 2, "P に入っていない: 最も反応に近づいた区間"
    return t[0], min(t[-1], t[0] + pre + post), "反応の結合が見つからない: 最初の区間"


# =========================================================================== 2. 反応の瞬間 (OPES)
def reaction_movie(env_dir: Path, mdir: Path, args) -> dict | None:
    import matplotlib.pyplot as plt

    got = ml_frames(env_dir, "explore")
    if got is None:
        log.info("[%s] no OPES ML trajectory; skipping reaction movie", env_dir.name)
        return None
    top, xyz, t = got
    scene = MLScene(top, xyz[0])
    t0, t1, why = reactive_window(env_dir, t, scene, xyz, args.pre_ps, args.post_ps)
    m = (t >= t0) & (t <= t1)
    if m.sum() < 2:
        log.warning("[%s] reactive window %.2f–%.2f ps has %d ML frames (ML trajectory every %.3g ps)", env_dir.name,
                    t0, t1, m.sum(), float(np.median(np.diff(t))) if len(t) > 1 else float("nan"))
        return None
    idx = np.where(m)[0]
    if len(idx) > args.max_movie_frames:
        idx = idx[:: int(np.ceil(len(idx) / args.max_movie_frames))]
    F = scene.align(xyz[idx])
    tt = t[idx]
    view = scene.view(F)
    ctx = (t >= t0 - 2 * (t1 - t0)) & (t <= t1 + 2 * (t1 - t0))
    dctx = scene.pair_dist(xyz[ctx])
    fig = plt.figure(figsize=(11, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for k, d in enumerate(dctx):
        ax2.plot(t[ctx], d, color=fs.CAT[0] if scene.pairs[k][2] == "breaking" else fs.CAT[1], lw=1.0,
                 label=pair_label(scene, k))
    ax2.axvspan(t0, t1, color="#f4f4f4", lw=0, zorder=0)
    ax2.set_xlabel("OPES の時間 (ps)")
    ax2.set_ylabel("距離 (Å)")
    ax2.legend(loc="upper left")
    ax2.set_title(why)
    cur = ax2.axvline(tt[0], color=fs.INK, lw=1)
    w, out = writer(mdir / "reaction_opes", args.fps)
    with w.saving(fig, str(out), dpi=args.dpi):
        for k in range(len(F)):
            ax.cla()
            scene.draw(ax, F[k], view)
            ax.set_title(f"t = {tt[k]:.3f} ps", loc="left")
            cur.set_xdata([tt[k], tt[k]])
            fig.suptitle(f"{env_dir.name}: ML 領域 (球: 基質, 棒: ポケットの残基, 小さい球: ML の水; "
                         "橙: できる結合, 青: 切れる結合)", x=0.02, ha="left", fontsize=10)
            w.grab_frame()
    plt.close(fig)
    log.info("[%s] %s (%d frames, %.2f–%.2f ps)", env_dir.name, out, len(F), tt[0], tt[-1])
    return {"top": top, "frames": F, "t": tt, "scene": scene}


# =========================================================================== 3. 経路 US の代表構造
def path_representatives(env_dir: Path, args) -> dict | None:
    from ase.io import read

    us = env_dir / "path_us"
    if not (us / "path_windows.json").exists() or not (us / "ml_region.pdb").exists():
        return None
    js = [m for m in json.loads((us / "path_windows.json").read_text()) if (us / m["file"]).exists()]
    top = tj.read_pdb_atoms(us / "ml_region.pdb")
    reps = []
    for m in js:
        xyzf = us / m["file"].replace(".npy", ".xyz")
        if not xyzf.exists():
            continue
        samples = np.load(us / m["file"])
        snaps = read(xyzf, ":")
        s_snap = np.array([a.info.get("path_s", np.nan) for a in snaps], float)
        if len(snaps[0]) != len(top):
            continue
        target = float(samples.mean())
        k = int(np.nanargmin(np.abs(s_snap - target))) if np.isfinite(s_snap).any() else len(snaps) // 2
        reps.append((target, snaps[k].get_positions().astype(float)))
    if len(reps) < 2:
        return None
    reps.sort(key=lambda r: r[0])
    s = np.array([r[0] for r in reps])
    X = np.array([r[1] for r in reps])
    scene = MLScene(top, X[0])
    # 前の窓に順に重ねる (基質の重原子)
    for k in range(1, len(X)):
        R, tr, _ = tj.kabsch(X[k][scene.sub_heavy], X[k - 1][scene.sub_heavy])
        X[k] = X[k] @ R.T + tr
    pmf = np.genfromtxt(us / "path_pmf.csv", delimiter=",", names=True) if (us / "path_pmf.csv").exists() else None
    summ = json.loads((us / "summary.json").read_text()) if (us / "summary.json").exists() else {}
    return {"top": top, "s": s, "X": X, "scene": scene, "pmf": pmf, "summary": summ}


def state_indices(rep: dict) -> dict[str, int]:
    s, summ = rep["s"], rep["summary"]
    out = {}
    for key, lab in (("s_reactant", "R"), ("s_ts", "TS"), ("s_product", "P")):
        if summ.get(key) is not None:
            out[lab] = int(np.argmin(np.abs(s - summ[key])))
    out.setdefault("R", 0)
    out.setdefault("P", len(s) - 1)
    return {k: out[k] for k in ("R", "TS", "P") if k in out}


def path_movie(env_dir: Path, mdir: Path, rep: dict, args) -> Path:
    import matplotlib.pyplot as plt

    s, X, scene, pmf = rep["s"], rep["X"], rep["scene"], rep["pmf"]
    ni = max(0, args.interp)
    frames, sf = [], []
    for k in range(len(X) - 1):
        for f in np.linspace(0, 1, ni + 2)[:-1]:
            frames.append((1 - f) * X[k] + f * X[k + 1])
            sf.append((1 - f) * s[k] + f * s[k + 1])
    frames.append(X[-1])
    sf.append(s[-1])
    frames = np.array(frames)
    view = scene.view(frames)
    fig = plt.figure(figsize=(11, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    if pmf is not None:
        ax2.plot(pmf["s"], pmf["pmf_kcal"], color=fs.CAT[0], lw=2)
        ax2.set_ylabel("PMF (kcal/mol)")
        yv = lambda x: float(np.interp(x, pmf["s"][np.isfinite(pmf["pmf_kcal"])],  # noqa: E731
                                       pmf["pmf_kcal"][np.isfinite(pmf["pmf_kcal"])]))
    else:
        yv = lambda x: 0.0  # noqa: E731
    ax2.set_xlabel("経路に沿った s (R = 0)")
    ax2.set_title("umbrella sampling + WHAM の PMF")
    (dot,) = ax2.plot([sf[0]], [yv(sf[0])], "o", ms=10, mfc="white", mec=fs.INK, mew=2, zorder=5)
    w, out = writer(mdir / "reaction_path", args.fps)
    d = scene.pair_dist(frames)
    with w.saving(fig, str(out), dpi=args.dpi):
        for k in range(len(frames)):
            ax.cla()
            scene.draw(ax, frames[k], view)
            ax.set_title(f"s = {sf[k]:.2f}   " + "   ".join(f"{scene.top.name[i]}–{scene.top.name[j]} {d[n][k]:.2f} Å"
                                                         for n, (i, j, _) in enumerate(scene.pairs)), loc="left")
            dot.set_data([sf[k]], [yv(sf[k])])
            fig.suptitle(f"{env_dir.name}: 経路に沿った代表構造 (窓ごとに 1 つ; 間は線形補間で, 実際の動きではない)",
                         x=0.02, ha="left", fontsize=10)
            w.grab_frame()
    plt.close(fig)
    log.info("[%s] %s (%d frames from %d windows)", env_dir.name, out, len(frames), len(X))
    return out


def states_figure(env_dir: Path, mdir: Path, rep: dict, args) -> Path:
    import matplotlib.pyplot as plt

    idx = state_indices(rep)
    scene = rep["scene"]
    X = rep["X"][list(idx.values())]
    view = scene.view(X)
    fig, axs = plt.subplots(1, len(idx), figsize=(4.6 * len(idx), 4.8), squeeze=False)
    for ax, (lab, k), xyz in zip(axs[0], idx.items(), X):
        scene.draw(ax, xyz, view, labels=lab == "R")
        y = ""
        if rep["pmf"] is not None:
            p = rep["pmf"]
            ok = np.isfinite(p["pmf_kcal"])
            y = f",  PMF {np.interp(rep['s'][k], p['s'][ok], p['pmf_kcal'][ok]):+.1f} kcal/mol"
        ax.set_title(f"{lab}  (s = {rep['s'][k]:.2f}{y})", loc="left")
    fig.suptitle(f"{env_dir.name}: 経路 US の代表構造 (青: 切れる C3–O7, 橙: できる C1–C9; 点線は 1.7–3.0 Å)", x=0.02,
                 ha="left", fontsize=10)
    out = fs.save(fig, mdir / "path_states", tuple(args.fmt))[0]
    log.info("[%s] %s", env_dir.name, out)
    return out


# =========================================================================== 4. PyMOL / ChimeraX
def _keep_ml(top: tj.Atoms) -> np.ndarray:
    return np.array([i for i in range(len(top)) if top.resname[i] != tj.LINK])


def write_render(env_dir: Path, rdir: Path, rep: dict | None, rx: dict | None, args) -> list[Path]:
    rdir.mkdir(parents=True, exist_ok=True)
    written = []
    # ---------------- overview
    ov_src = next((env_dir / n for n in ("equilibrated.pdb", "explore_end.pdb", "system.pdb")
                   if (env_dir / n).exists()), None)
    ml_json = env_dir / "ml_region.json"
    sub_res = None
    if ov_src is not None and ml_json.exists():
        top = tj.read_pdb_atoms(ov_src)
        ml = set(json.loads(ml_json.read_text())["ml_atoms"])
        sub = np.array([i for i in range(len(top)) if top.chain[i] == SUB_CHAIN])
        if len(sub):
            sub_res = top.resname[sub[0]]
            region = np.zeros(len(top))
            near = np.zeros(len(top), bool)
            from scipy.spatial import cKDTree

            tree = cKDTree(top.xyz[sub])
            for i in range(len(top)):
                if top.chain[i] == SUB_CHAIN:
                    region[i] = 2
                elif top.resname[i] in tj.WATER:
                    region[i] = 3 if i in ml else 4
                elif top.resname[i] in tj.IONS:
                    region[i] = -1
                else:
                    region[i] = 1 if i in ml else 0
            wat_res: dict[tuple, list[int]] = {}
            for i in range(len(top)):
                if top.resname[i] in tj.WATER:
                    wat_res.setdefault((top.chain[i], int(top.resseq[i]), top.resname[i]), []).append(i)
            for atoms in wat_res.values():
                if region[atoms[0]] == 3 or tree.query(top.xyz[atoms])[0].min() <= args.mm_water_A:
                    near[atoms] = True
            keep = np.array([i for i in range(len(top)) if region[i] in (0, 1, 2) or near[i]])
            # 基質だけ CONECT を書く (タンパク質と水は PyMOL / ChimeraX がテンプレートで結ぶ)
            sb = tj.bonds_by_distance(top.xyz[sub], [top.element[i] for i in sub])
            bonds = [(int(sub[a]), int(sub[b])) for a, b in sb]
            tj.write_pdb_models(rdir / "overview.pdb", top, [top.xyz], keep=keep, bfactor=region, bonds=bonds)
            written.append(rdir / "overview.pdb")
    # ---------------- ML の構造
    ids, n_models = {}, {}

    def write_ml(name, top_, models, ref):
        keep = _keep_ml(top_)
        scene = MLScene(top_, ref)
        tj.write_pdb_models(rdir / name, top_, list(models), keep=keep, bonds=scene.bonds)
        new = {int(o): k + 1 for k, o in enumerate(keep)}
        ids[name] = [(new[i], new[j], kind) for i, j, kind in scene.pairs]
        n_models[name] = len(models)
        written.append(rdir / name)

    states = {}
    if rep is not None:
        for lab, k in state_indices(rep).items():
            states[lab] = rep["X"][k]
        top_ml = rep["top"]
        step = max(1, len(rep["X"]) // args.max_models)
        write_ml("path_morph.pdb", top_ml, rep["X"][::step], rep["X"][0])
    elif rx is not None:
        top_ml = rx["top"]
        d = rx["scene"].pair_dist(rx["frames"])
        states = {"R": rx["frames"][0], "P": rx["frames"][-1]}
        if len(d) == 2:
            states["TS"] = rx["frames"][int(np.argmin(np.abs(d[0] - d[1])))]
        states = {k: states[k] for k in ("R", "TS", "P") if k in states}
    if states:
        ref = states["R"]
        for lab, xyz in states.items():
            write_ml(f"state_{lab}.pdb", top_ml, [xyz], ref)
    if rx is not None:
        step = max(1, len(rx["frames"]) // args.max_models)
        write_ml("reactive.pdb", rx["top"], rx["frames"][::step], rx["frames"][0])
    if not written:
        return written
    (rdir / "render_pymol.pml").write_text(pymol_script(rdir, ids, sub_res))
    (rdir / "render_chimerax.cxc").write_text(chimerax_script(rdir, ids, sub_res, n_models))
    sh = rdir / "render.sh"
    sh.write_text(RENDER_SH)
    sh.chmod(0o755)
    written += [rdir / "render_pymol.pml", rdir / "render_chimerax.cxc", sh]
    return written


PML_HEAD = """\
# 生成: cm/media.py。このディレクトリで:  pymol -cq render_pymol.pml   (PyMOL 2.x; 画像は ray tracing)
# 出力: overview.png, overview_full.png, state_R/TS/P.png, frames/morph_####.png, frames/reactive_####.png
reinitialize
set bg_rgb, white
set ray_opaque_background, 1
set antialias, 2
set ray_trace_mode, 1
set ray_trace_gain, 0.05
set ray_shadows, 0
set ambient, 0.45
set specular, 0.2
set depth_cue, 1
set fog_start, 0.55
set cartoon_transparency, 0.1
set cartoon_color, grey80
set stick_radius, 0.14
set sphere_scale, 0.22
set dash_radius, 0.06
set dash_gap, 0.25
set dash_length, 0.25
set label_size, -0.8
set label_distance_digits, 2
set label_color, black
set label_font_id, 7
set float_labels, 1
set_color cm_blue, [0.145, 0.490, 0.878]
set_color cm_orange, [0.957, 0.447, 0.188]
set_color cm_aqua, [0.000, 0.722, 0.580]
set_color cm_carbon, [0.55, 0.55, 0.55]
python
from pymol import cmd

def cm_style(obj):
    cmd.hide("everything", obj)
    cmd.show("sticks", f"{obj} and not resn HOH+WAT")
    cmd.hide("everything", f"{obj} and hydro and (neighbor elem C) and not chain Z")
    cmd.show("spheres", f"{obj} and chain Z")
    cmd.set("sphere_scale", 0.25, f"{obj} and chain Z")
    cmd.set("sphere_scale", 0.15, f"{obj} and chain Z and hydro")
    cmd.show("spheres", f"{obj} and resn HOH+WAT")
    cmd.set("sphere_scale", 0.18, f"{obj} and resn HOH+WAT")
    cmd.set("sphere_scale", 0.10, f"{obj} and resn HOH+WAT and hydro")
    cmd.color("cm_carbon", f"{obj} and elem C")
    cmd.color("cm_orange", f"{obj} and chain Z and elem C")
    cmd.color("red", f"{obj} and elem O")
    cmd.color("blue", f"{obj} and elem N")
    cmd.color("white", f"{obj} and elem H")

def cm_pairs(obj, pairs, all_states=False):
    n = cmd.count_states(obj) if all_states else 1
    for name, i, j, col in pairs:
        for st in range(1, n + 1):
            cmd.distance(name, f"{obj} and id {i}", f"{obj} and id {j}", state=st if all_states else 0)
        cmd.color(col, name)
python end
"""

RENDER_SH = """\
#!/bin/sh
# 生成: cm/media.py。PyMOL で画像と動画のフレームを作り, ffmpeg で MP4 にする (このディレクトリで実行)。
#   PYMOL="python3 -m pymol" ./render.sh      (pymol コマンドが無いとき)
#   ChimeraX があれば:  chimerax --nogui --offscreen render_chimerax.cxc
set -e
cd "$(dirname "$0")"
PYMOL=${PYMOL:-pymol}
mkdir -p frames
$PYMOL -cq render_pymol.pml
for p in morph reactive; do
  if ls frames/${p}_*.png >/dev/null 2>&1; then
    ffmpeg -loglevel error -y -framerate 12 -i frames/${p}_%04d.png \\
      -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -pix_fmt yuv420p ${p}_pymol.mp4
    echo "${p}_pymol.mp4"
  fi
done
"""


def pymol_script(rdir: Path, ids: dict, sub_res: str | None) -> str:
    L = [PML_HEAD]
    if (rdir / "overview.pdb").exists():
        L += ["", "### 1. 全体: タンパク質 (cartoon), ML の残基 (青緑), 基質 (橙), ML の水 (赤い球),"
                  " 近くの MM の水 (灰色の点)",
              "set connect_mode, 0", "load overview.pdb, overview", "hide everything, overview",
              "show cartoon, overview and polymer.protein",
              "select ml_res, overview and b > 0.5 and b < 1.5",
              "select sub, overview and b > 1.5 and b < 2.5",
              "select ml_wat, overview and b > 2.5 and b < 3.5",
              "select mm_wat, overview and b > 3.5 and b < 4.5",
              "show sticks, ml_res or sub", "hide everything, ml_res and hydro and (neighbor elem C)",
              "color cm_aqua, ml_res and elem C", "color cm_orange, sub and elem C",
              "show spheres, sub", "set sphere_scale, 0.25, sub", "set sphere_scale, 0.15, sub and hydro",
              "show spheres, ml_wat", "set sphere_scale, 0.2, ml_wat and elem O",
              "set sphere_scale, 0.16, ml_wat and hydro", "show spheres, mm_wat and elem O",
              "set sphere_scale, 0.18, mm_wat", "set sphere_transparency, 0.5, mm_wat",
              "color grey60, mm_wat and elem O",
              "color red, (ml_res or sub or ml_wat) and elem O", "color blue, (ml_res or sub) and elem N",
              "color white, (ml_res or sub or ml_wat) and elem H",
              "orient sub", "zoom sub or ml_wat, 2", "ray 2400, 1800", "png overview.png, dpi=300",
              "zoom overview and polymer.protein, 2", "ray 2400, 1800", "png overview_full.png, dpi=300",
              "disable overview", "deselect"]
    states = [n for n in ("state_R.pdb", "state_TS.pdb", "state_P.pdb") if n in ids]
    if states:
        L += ["", "### 2. R・TS・P (同じ向き; 青: 切れる結合, 橙: できる結合)", "set connect_mode, 1"]
        for n in states:
            o = n[:-4]
            L += [f"load {n}, {o}", "python", f"cm_style('{o}')",
                  f"cm_pairs('{o}', [" + ", ".join(f"('{o}_{'brk' if k == 'breaking' else 'frm'}', {i}, {j}, "
                                                   f"'{'cm_blue' if k == 'breaking' else 'cm_orange'}')"
                                                   for i, j, k in ids[n]) + "])", "python end"]
        first = states[0][:-4]
        L += [f"orient {first} and chain Z", f"zoom {first}, 1", "turn x, -15", "view v_state, store"]
        for n in states:
            o = n[:-4]
            L += ["disable all", f"enable {o}", f"enable {o}_*", "view v_state, recall", "ray 1800, 1400",
                  f"png {o}.png, dpi=300"]
    for n, tag in (("path_morph.pdb", "morph"), ("reactive.pdb", "reactive")):
        if n not in ids:
            continue
        o = n[:-4]
        L += ["", f"### 3. 動画のフレーム ({n}; 状態ごとに 1 枚 → render.sh が ffmpeg で MP4 に)",
              "set connect_mode, 1",
              f"load {n}, {o}", "python", f"cm_style('{o}')",
              f"cm_pairs('{o}', [" + ", ".join(f"('{o}_{'brk' if k == 'breaking' else 'frm'}', {i}, {j}, "
                                               f"'{'cm_blue' if k == 'breaking' else 'cm_orange'}')"
                                               for i, j, k in ids[n]) + "], all_states=True)",
              "python end", "disable all", f"enable {o}", f"enable {o}_*", f"orient {o} and chain Z", f"zoom {o}, 1",
              "turn x, -15", "python", f"cmd.mset('1 -%d' % cmd.count_states('{o}'))", "python end",
              "set ray_trace_frames, 1", "set cache_frames, 0", "viewport 1280, 960",
              f"mpng frames/{tag}_, width=1280, height=960"]
    return "\n".join(L) + "\n"


def chimerax_script(rdir: Path, ids: dict, sub_res: str | None, n_models: dict) -> str:
    sub = f":{sub_res}" if sub_res else "/Z"
    L = ["# 生成: cm/media.py。このディレクトリで:  chimerax --nogui --offscreen render_chimerax.cxc",
         "# 出力: overview_chimerax.png, state_*_chimerax.png, morph_chimerax.mp4, reactive_chimerax.mp4",
         "set bgColor white", "lighting soft", "graphics silhouettes true width 1.5", "windowsize 1280 960"]
    m = 0
    if (rdir / "overview.pdb").exists():
        m += 1
        L += ["", "# 1. 全体 (B 因子 = 領域: 1 ML の残基, 2 基質, 3 ML の水, 4 MM の水)", "open overview.pdb",
              f"hide #{m} atoms", f"cartoon #{m}", f"color #{m} lightgray target c",
              f"show #{m} & @@bfactor>0.5 & @@bfactor<3.5", f"hide #{m} & H & @@bfactor<1.5",
              f"style #{m} stick", f"style #{m} & @@bfactor>1.5 & @@bfactor<2.5 ball",
              f"style #{m} & @@bfactor>2.5 sphere", f"size #{m} & @@bfactor>2.5 atomRadius 0.6",
              f"show #{m} & @@bfactor>3.5 & O", f"transparency #{m} & @@bfactor>3.5 60 target a",
              f"color #{m} & C & @@bfactor>0.5 & @@bfactor<1.5 #00b894",
              f"color #{m} & C & @@bfactor>1.5 & @@bfactor<2.5 #f47230", f"color #{m} & @@bfactor>3.5 gray",
              f"color byhetero #{m} & @@bfactor<3.5", f"view #{m} & @@bfactor>1.5 & @@bfactor<3.5",
              "save overview_chimerax.png width 2400 height 1800 supersample 3", f"close #{m}"]
        m = 0
    for n in ("state_R.pdb", "state_TS.pdb", "state_P.pdb", "path_morph.pdb", "reactive.pdb"):
        if n not in ids:
            continue
        m += 1
        o = n[:-4]
        multi = n in ("path_morph.pdb", "reactive.pdb")
        L += ["", f"# {n}", f"open {n}" + (" coordsets true" if multi else ""), f"hide #{m} & H & ~{sub} & ~:HOH",
              f"style #{m} stick", f"style #{m} & {sub} ball", f"style #{m} & :HOH ball",
              f"color #{m} & C gray", f"color #{m} & {sub} & C #f47230", f"color byhetero #{m}"]
        for i, j, k in ids[n]:
            col = "#257de0" if k == "breaking" else "#f47230"
            L.append(f"distance #{m}@@serial_number={i} #{m}@@serial_number={j} color {col} radius 0.06 dashes 9")
        L.append(f"view #{m} & {sub}")
        if multi:
            tag = "morph" if n == "path_morph.pdb" else "reactive"
            nm = n_models.get(n, 1)
            L += ["movie record supersample 3", f"coordset #{m} 1,{nm}", f"wait {nm}",
                  f"movie encode {tag}_chimerax.mp4 framerate 12"]
        else:
            L.append(f"save {o}_chimerax.png width 1800 height 1400 supersample 3")
        L.append(f"close #{m}")
        m = 0
    return "\n".join(L) + "\n"


def run_pymol(rdir: Path, cmd: str) -> bool:
    exe = shlex.split(cmd)
    if not exe or shutil.which(exe[0]) is None:
        log.warning("PyMOL command %r not found; run %s yourself", cmd, rdir / "render.sh")
        return False
    (rdir / "frames").mkdir(exist_ok=True)
    try:
        r = subprocess.run([*exe, "-cq", "render_pymol.pml"], cwd=rdir, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired:
        log.warning("PyMOL timed out")
        return False
    if r.returncode != 0:
        log.warning("PyMOL failed (%d): %s", r.returncode, (r.stderr or r.stdout)[-800:])
        return False
    if shutil.which("ffmpeg"):
        for p in ("morph", "reactive"):
            if list((rdir / "frames").glob(f"{p}_*.png")):
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "12", "-i", f"frames/{p}_%04d.png",
                                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", f"{p}_pymol.mp4"],
                               cwd=rdir, check=False)
    log.info("PyMOL renders in %s: %s", rdir, ", ".join(sorted(p.name for p in rdir.glob("*.png"))
                                                         + sorted(p.name for p in rdir.glob("*.mp4"))))
    return True


# =========================================================================== main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="結果のディレクトリ (例: results/cm_explore)")
    p.add_argument("--env", nargs="+", default=None)
    p.add_argument("--only", nargs="+", default=["opes-movie", "reaction", "path-movie", "render"],
                   choices=["opes-movie", "reaction", "path-movie", "render"])
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--dpi", type=int, default=120, help="動画の解像度 (図の大きさは 11 × 5 インチ程度)")
    p.add_argument("--frames", type=int, default=150, help="OPES の動画のフレーム数")
    p.add_argument("--pre-ps", type=float, default=0.3, help="反応の動画: R を出る前に含める時間 (ps)")
    p.add_argument("--post-ps", type=float, default=0.3, help="反応の動画: P に入った後に含める時間 (ps)")
    p.add_argument("--max-movie-frames", type=int, default=400)
    p.add_argument("--interp", type=int, default=3, help="経路の動画: 窓の代表構造の間に挟む補間のフレーム数")
    p.add_argument("--max-models", type=int, default=200, help="render/ の複数モデルの PDB のモデル数の上限")
    p.add_argument("--mm-water-A", type=float, default=6.0, help="overview.pdb に入れる MM の水 (基質からの距離 Å)")
    p.add_argument("--fmt", nargs="+", default=["png"])
    p.add_argument("--pymol", default=None, help='PyMOL のコマンド (例: "pymol", "python3 -m pymol"); 与えると '
                                                 "render/ の画像と動画も作る")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    root = Path(args.out)
    fs.setup()
    import analyze  # noqa: E402  (cm/ の analyze.py: 環境のディレクトリの見つけ方を共有)

    for env_dir in analyze.env_dirs(root, args.env):
        mdir = env_dir / "media"
        mdir.mkdir(exist_ok=True)
        if "opes-movie" in args.only:
            try:
                opes_movie(env_dir, mdir, args)
            except Exception:  # noqa: BLE001
                log.exception("[%s] opes-movie failed", env_dir.name)
        rx = rep = None
        if "reaction" in args.only or "render" in args.only:
            try:
                rx = reaction_movie(env_dir, mdir, args) if "reaction" in args.only else None
            except Exception:  # noqa: BLE001
                log.exception("[%s] reaction movie failed", env_dir.name)
        if "path-movie" in args.only or "render" in args.only:
            try:
                rep = path_representatives(env_dir, args)
                if rep is not None and "path-movie" in args.only:
                    path_movie(env_dir, mdir, rep, args)
                    states_figure(env_dir, mdir, rep, args)
            except Exception:  # noqa: BLE001
                log.exception("[%s] path movie failed", env_dir.name)
        if "render" in args.only:
            try:
                files = write_render(env_dir, mdir / "render", rep, rx, args)
                log.info("[%s] render files: %s", env_dir.name, ", ".join(p.name for p in files))
                if args.pymol and files:
                    run_pymol(mdir / "render", args.pymol)
            except Exception:  # noqa: BLE001
                log.exception("[%s] render files failed", env_dir.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
