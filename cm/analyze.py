#!/usr/bin/env python
"""事後解析の図をまとめて描く (OPES / umbrella sampling / トラジェクトリ). 計算はしない (GPU 不要).

結果のディレクトリ (explore_cm.py / path_us.py / run_cm.py の --out) を読むだけ。実行中でも途中まで描ける。

  uv run python cm/analyze.py results/cm_explore                     # 全部 (opes, us, traj)
  uv run python cm/analyze.py results/cm_explore --env enzyme --only opes us
  uv run python cm/analyze.py results/cm_explore --fmt png pdf      # 記事用にベクター形式も

出力 (<out>/<env>/figures/):
  OPES (explore_<method>/)
    opes_timeseries.png      CV・バイアス V(t)・c(t)・カーネル数・basin の時系列
    opes_bias_buildup.png    積み上がったバイアス ΔV(s, t) = V − V(初期) の時間ごとの地図 (軌跡とカーネルの中心)
    opes_bias_profiles.png   経路に沿った ΔV の積み重なり / R・TS・P での ΔV の時間変化
    opes_fes_convergence.png ΔG‡・ΔG の時間変化 (再重み付け / バイアスからの推定) と R↔P の往復回数
    opes_fes_final.png       最後の FES (再重み付け と −V/(1−1/γ)) と経路・鞍点・basin
    opes_analysis.json       上の数値と, KERNELS から作り直したバイアスの検算 (COLVAR との差)
  umbrella sampling (path_us/ の経路 US, run_cm.py の us)
    <label>_us_overview.png  窓のヒストグラム・隣の窓との重なり・PMF (ブートストラップの帯, umbrella
                             integration)・平均力
    <label>_us_overlap.png   窓どうしの重なりの行列
    <label>_us_timeseries.png 窓ごとの s(t) (つないだ時間軸) と経路からのずれ z
    <label>_us_convergence.png データの前から 25/50/75/100 % と後ろ半分での PMF, ΔG‡・ΔG
    <label>_us_cvs.png       (経路 US) CV 空間のサンプル, s に沿った CV (結合の長さ) と z
    <label>_us_analysis.json 誤差 (ブートストラップ), 自己相関時間, 重なり, 窓の隙間
  トラジェクトリ
    md_timeseries.png        全段階をつないだ温度・密度・ポテンシャル・CV・FIRES の隙間・速度
    structure_timeseries.png Cα の RMSD, 基質の RMSD (タンパク質で重ねて), 基質のまわりの ML / MM の水の数
    rmsf.png                 段階ごとの Cα の RMSF (ML 領域の残基に印)
    contacts.png             ML の XTC (0.01 ps ごと) から: 反応の結合の距離と, 基質とポケットの水素結合の距離
    traj_analysis.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cm_mlmm import enhanced as enh  # noqa: E402
from cm_mlmm import figstyle as fs  # noqa: E402
from cm_mlmm import opes_bias as ob  # noqa: E402
from cm_mlmm import rxpath  # noqa: E402
from cm_mlmm import trajio as tj  # noqa: E402
from cm_mlmm import us_diag  # noqa: E402

log = logging.getLogger("analyze")
KJ_TO_KCAL = 1 / 4.184


# =========================================================================== 共通
def env_dirs(root: Path, envs: list[str] | None) -> list[Path]:
    if envs:
        return [root / e for e in envs if (root / e).is_dir()]
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if any(d.glob("*_md.csv")) or any(d.glob("explore_*/run.json")) or (d / "path_us").is_dir() \
                or any(d.glob("*_windows.json")):
            out.append(d)
    return out


def load_config(root: Path) -> dict:
    f = root / "config_used.toml"
    if not f.exists():
        return {}
    try:
        d = tomllib.loads(f.read_text())
    except tomllib.TOMLDecodeError:
        return {}
    flat = {}
    for k, v in d.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    return flat


def _json(path: Path, data) -> None:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    path.write_text(json.dumps(data, indent=1, default=conv))


def _basin_boxes(ax, basins: dict, names: list[str]) -> None:
    from matplotlib.patches import Rectangle

    for k, box in basins.items():
        if names[0] in box and names[1] in box:
            (x0, x1), (y0, y1) = box[names[0]], box[names[1]]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8, ls="--",
                                   ec=fs.BASIN_COLORS.get(k, fs.INK2), zorder=4))
            ax.annotate(k, (x0, y1), textcoords="offset points", xytext=(3, -10), fontsize=8, color=fs.INK, zorder=5)


def _project2(F: np.ndarray, kT: float) -> np.ndarray:
    """3 次元以上の FES を最初の 2 つの CV に射影 (ボルツマン和)。"""
    while F.ndim > 2:
        m = np.where(np.isfinite(F), F, np.inf).min(axis=-1, keepdims=True)
        with np.errstate(invalid="ignore"):
            F = (m - kT * np.log(np.exp(-(np.where(np.isfinite(F), F, np.inf) - m) / kT).sum(axis=-1, keepdims=True)))
        F = F[..., 0]
    return F


def _dg(F, axes, names, basins, a, b, kT):
    if a not in basins or b not in basins:
        return np.nan, np.nan
    ma, mb = enh.basin_mask(axes, basins[a], names), enh.basin_mask(axes, basins[b], names)
    if not (np.isfinite(F) & ma).any():
        return np.nan, np.nan
    ts, _ = enh.lowest_saddle(F, ma, mb)
    fa = float(np.min(np.where(ma & np.isfinite(F), F, np.inf)))
    ga, gb = enh.basin_free_energy(F, ma, kT), enh.basin_free_energy(F, mb, kT)
    return ts - fa, gb - ga


# =========================================================================== OPES
def opes(env_dir: Path, run_dir: Path, figdir: Path, args) -> dict:
    import matplotlib.pyplot as plt

    meta, s, cds = enh.load_run(run_dir)
    names = [cd.name for cd in cds]
    d = len(cds)
    basins = meta.get("basins") or {}
    a, b = (meta.get("path") or ["R", "P"])[:2]
    t, X, cols = enh.colvar_cvs(run_dir)
    if len(t) < 3:
        log.warning("[%s] %s: COLVAR has %d rows; skipping", env_dir.name, run_dir.name, len(t))
        return {}
    kT_kj = ob.KB_KJ * s.temperature
    kT = kT_kj * KJ_TO_KCAL
    pinfo = json.loads((env_dir / "path.json").read_text()) if (env_dir / "path.json").exists() else None
    nodes = np.asarray(pinfo["nodes"], float) if pinfo and pinfo.get("names") == names else None
    summ_env = json.loads((env_dir / "summary.json").read_text()) if (env_dir / "summary.json").exists() else {}
    exp = summ_env.get("experiment_dG_barrier_kcal")
    lab = [enh.which_basin(dict(zip(names, x)), basins) for x in X]
    out = {"run_dir": str(run_dir), "method": s.method, "names": names, "t_end_ps": float(t[-1])}
    first_b = next((float(ti) for ti, l_ in zip(t, lab) if l_ == b), None)
    out["first_product_ps"] = first_b
    # R↔P の往復 (間の点は無視)
    trans_t, last = [], None
    for ti, l_ in zip(t, lab):
        if l_ in (a, b):
            if last is not None and l_ != last:
                trans_t.append(float(ti))
            last = l_
    out["transitions_ps"] = trans_t

    # ------------------------------------------------ 1. 時系列
    bcol = next((f for f in cols if f.endswith(".bias")), None)
    rcol = next((f for f in cols if f.endswith(".rct")), None)
    wall = enh.wall_energy(cds, X)
    ncol = next((f for f in cols if f.endswith(".nker")), None)
    zcol = next((f for f in cols if f.endswith(".zed")), None)
    panels = d + 1 + (ncol is not None) + (zcol is not None)
    fig, axs = plt.subplots(panels, 1, figsize=(7.5, 1.35 * panels + 0.8), sharex=True)
    axs = np.atleast_1d(axs)
    for k in range(d):
        ax = axs[k]
        ax.plot(t, X[:, k], color=fs.CAT[0], lw=0.6)
        for bn, box in basins.items():
            if names[k] in box:
                lo, hi = box[names[k]]
                ax.axhspan(lo, hi, color=fs.BASIN_COLORS.get(bn, fs.NEUTRAL), alpha=0.08, lw=0)
                ax.annotate(bn, (1.0, min(hi, ax.get_ylim()[1])), xycoords=("axes fraction", "data"),
                            xytext=(3, -8), textcoords="offset points", fontsize=7, color=fs.INK2)
        ax.set_ylabel(f"{names[k]}\n({cds[k].unit_label})" if cds[k].unit_label else names[k])
    ax = axs[d]
    if bcol:
        ax.plot(t, cols[bcol] * KJ_TO_KCAL, color=fs.CAT[0], lw=0.8, label="V (その位置のバイアス)")
    if rcol:
        ax.plot(t, cols[rcol] * KJ_TO_KCAL, color=fs.CAT[1], lw=1.2, label="c(t)")
    if np.any(wall > 1e-6):
        ax.plot(t, wall * KJ_TO_KCAL, color=fs.CAT[2], lw=0.8, label="壁")
    ax.legend(loc="lower right", ncol=3)
    ax.set_ylabel("バイアス\n(kcal/mol)")
    k = d + 1
    if ncol:
        axs[k].step(t, cols[ncol], where="post", color=fs.CAT[0], lw=1)
        axs[k].set_ylabel("カーネル数\n(圧縮後)")
        k += 1
    if zcol:
        axs[k].plot(t, cols[zcol], color=fs.CAT[0], lw=1)
        axs[k].set_yscale("log")
        axs[k].set_ylabel("Z")
    for ax in axs:
        if first_b is not None:
            ax.axvline(first_b, color=fs.INK2, lw=0.8, ls=":")
    if first_b is not None:
        axs[0].annotate(f"{b} に初めて入る ({first_b:.2f} ps)", (first_b, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, 2), textcoords="offset points", fontsize=7, color=fs.INK2, va="bottom")
    axs[-1].set_xlabel("時間 (ps)")
    axs[0].set_title(f"{env_dir.name}: {s.method.upper()} の時系列 ({', '.join(names)}; 帯は basin の範囲)")
    fs.save(fig, figdir / "opes_timeseries", tuple(args.fmt))

    if s.method != "opes" or not (run_dir / "KERNELS").exists():
        _json(figdir / "opes_analysis.json", out)
        return out

    # ------------------------------------------------ KERNELS からバイアスを作り直す
    check = ob.check_against_colvar(run_dir)
    out["replay_check"] = check
    if check.get("n") and check.get("rms_kcal", 0) > 0.2:
        log.warning("[%s] bias rebuilt from KERNELS differs from COLVAR by %.2f kcal/mol (RMS)", env_dir.name,
                    check["rms_kcal"])
    klog = ob.read_kernels(run_dir / "KERNELS")
    if not len(klog.t):
        _json(figdir / "opes_analysis.json", out)
        return out
    edges = [np.linspace(cd.lo, cd.hi, args.bins + 1) for cd in cds]
    axes = [0.5 * (e[1:] + e[:-1]) for e in edges]
    T = float(t[-1])
    # 地図の時刻: 積み重なりは最初が速いので等比 (5 個目のカーネルの頃から最後まで)
    t_first = float(klog.t[min(4, len(klog.t) - 1)])
    t_snap = np.geomspace(max(t_first, T / 300), T, 6) if T > t_first else np.array([T])
    path_fine = rxpath.resample(nodes, n=200) if nodes is not None else None
    t_prof = np.geomspace(max(t_first, T / 300), T, args.n_times) if T > t_first else np.array([T])
    hist = ob.bias_history(run_dir, np.unique(np.r_[t_snap, t_prof]), axes=axes if d <= 2 else None,
                           extra_points=path_fine)
    V0 = hist["prefactor"] * hist["kT_kcal"] * np.log(float(klog.consts["epsilon"]))  # カーネルが無いときの値
    out["V0_kcal"] = V0
    out["bias_factor"] = hist["gamma"]

    # ------------------------------------------------ 2. 積み上がったバイアスの地図
    if d in (1, 2) and hist["V"] is not None:
        idx = [int(np.argmin(np.abs(hist["t"] - ts))) for ts in t_snap]
        dV = hist["V"] - V0
        vmax = float(np.nanmax(dV[idx]))
        if d == 2:
            nc = 3
            nr = int(np.ceil(len(idx) / nc))
            fig, axs = plt.subplots(nr, nc, figsize=(3.1 * nc + 0.8, 2.8 * nr + 0.6), sharex=True, sharey=True,
                                    squeeze=False)
            from matplotlib.ticker import MaxNLocator

            levels = MaxNLocator(14).tick_values(0, vmax)
            for n, i in enumerate(idx):
                ax = axs.flat[n]
                cf = ax.contourf(axes[0], axes[1], dV[i].T, levels=levels, cmap="cm_blue", extend="neither")
                m = t <= hist["t"][i] + 1e-9
                ax.plot(X[m, 0], X[m, 1], color=fs.INK, lw=0.3, alpha=0.35)
                kc = klog.centers[klog.t <= hist["t"][i] + 1e-9] * hist["scale"]
                ax.plot(kc[:, 0], kc[:, 1], ".", color=fs.CAT[1], ms=1.6, mew=0)
                if m.any():
                    ax.plot(X[m][-1, 0], X[m][-1, 1], "o", ms=5, mfc="white", mec=fs.INK, mew=1.2)
                if nodes is not None:
                    ax.plot(nodes[:, 0], nodes[:, 1], "--", color=fs.INK, lw=0.8)
                _basin_boxes(ax, basins, names)
                ax.set_title(f"t = {hist['t'][i]:.1f} ps  (カーネル {hist['n_deposited'][i]} 個)", fontsize=8)
                ax.grid(False)
            for ax in axs.flat[len(idx):]:
                ax.set_axis_off()
            for ax in axs[-1]:
                ax.set_xlabel(f"{names[0]} ({cds[0].unit_label})")
            for ax in axs[:, 0]:
                ax.set_ylabel(f"{names[1]} ({cds[1].unit_label})")
            cb = fig.colorbar(cf, ax=axs, shrink=0.8, pad=0.02)
            cb.set_label("積み上がったバイアス ΔV (kcal/mol)")
            fig.suptitle(f"{env_dir.name}: OPES バイアスの積み重なり  ΔV = V(s, t) − V(カーネル無し)"
                         "  (線: そこまでの軌跡, 橙: カーネルの中心, ○: その時刻の位置)", fontsize=9, x=0.02,
                         ha="left")
        else:
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            cols_ = fs.ramp_colors(len(idx))
            for c_, i in zip(cols_, idx):
                ax.plot(axes[0], dV[i], color=c_, lw=1.5)
                fs.label_end(ax, axes[0], dV[i], f"{hist['t'][i]:.0f} ps")
            ax.set_xlabel(f"{names[0]} ({cds[0].unit_label})")
            ax.set_ylabel("ΔV (kcal/mol)")
            ax.set_title(f"{env_dir.name}: OPES バイアスの積み重なり (薄い = 早い時刻)")
        fs.save(fig, figdir / "opes_bias_buildup", tuple(args.fmt))

    # ------------------------------------------------ 3. 経路に沿った ΔV, 点ごとの ΔV(t)
    keypts = {}
    prof = None
    if (env_dir / "path_profile.csv").exists() and nodes is not None:
        pp = np.genfromtxt(env_dir / "path_profile.csv", delimiter=",", names=True)
        summ_p = summ_env.get("path_projected") or {}
        sn = pp["s"]
        resolved = summ_p.get("dG_reaction_kcal") is not None  # P 側の谷が経路の上で見えている
        for key, lab_ in (("s_reactant", a), ("s_ts", "TS"), ("s_product", b)):
            if summ_p.get(key) is None or (lab_ != a and not resolved):
                continue
            pt = np.array([np.interp(summ_p[key], sn, nodes[:, j]) for j in range(d)])
            if lab_ in (a, b) and enh.which_basin(dict(zip(names, pt)), basins) != lab_:
                continue  # basin の外 (経路の読みが外れている): 下で basin から選び直す
            keypts[lab_] = pt
        prof = summ_p if resolved else None
    elif d == 2 and hist["V"] is not None:
        fsumm = enh.summarize_fes(enh.reweighted_fes(run_dir, bins=args.bins))
        if fsumm.get("saddle"):
            keypts["TS"] = np.array([fsumm["saddle"][n] for n in names])
    for bn in (a, b):
        if bn not in keypts and bn in basins and all(n in basins[bn] for n in names):
            # basin の中で最もよく訪れた点 (COLVAR) を代表に
            m = np.array([lb == bn for lb in lab])
            if m.any():
                keypts[bn] = np.median(X[m], axis=0)
            elif nodes is not None:  # 訪れていない basin: 経路の端 (その basin の中にあれば)
                end = nodes[-1] if bn == b else nodes[0]
                if enh.which_basin(dict(zip(names, end)), basins) == bn:
                    keypts[bn] = end
    keypts = {k: keypts[k] for k in (a, "TS", b) if k in keypts}
    t_dense = np.unique(np.r_[np.linspace(klog.t[0], T, 60), np.geomspace(max(t_first, T / 300), T, 40)]) \
        if T > t_first else np.array([T])
    hk = ob.bias_history(run_dir, t_dense, extra_points=np.array(list(keypts.values()))) if keypts else None
    if path_fine is not None or hk is not None:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
        if path_fine is not None:
            sp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_fine, axis=0), axis=1))]
            sel = [int(np.argmin(np.abs(hist["t"] - tp))) for tp in t_prof]
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import LogNorm

            norm = LogNorm(vmin=max(hist["t"][sel[0]], 1e-3), vmax=hist["t"][sel[-1]])
            cmap = fs.seq_cmap(lo=3)
            for i in sel:
                a1.plot(sp, hist["V_extra"][i] - V0, color=cmap(norm(max(hist["t"][i], 1e-3))), lw=1.3)
            cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=a1, pad=0.01)
            cb.set_label("時刻 (ps)")
            a1.set_xlabel("経路に沿った s (R = 0)")
            a1.set_ylabel("ΔV (kcal/mol)")
            a1.set_title(f"経路に沿ったバイアスの積み重なり ({len(sel)} 時刻)")
            if prof and prof.get("s_ts") is not None:
                a1.axvline(prof["s_ts"], color=fs.INK2, lw=0.8, ls=":")
                a1.annotate("TS", (prof["s_ts"], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10),
                            textcoords="offset points", fontsize=8, color=fs.INK2)
        else:
            a1.set_axis_off()
        if hk is not None:
            colmap = {a: fs.CAT[0], b: fs.CAT[1], "TS": fs.CAT[2]}
            for j, (kname, pt) in enumerate(keypts.items()):
                y = hk["V_extra"][:, j] - V0
                a2.plot(hk["t"], y, color=colmap.get(kname, fs.INK2), lw=1.5)
                fs.label_end(a2, hk["t"], y, f"{kname} ({', '.join(f'{v:.2f}' for v in pt)})")
            for tt in trans_t:
                a2.axvline(tt, color=fs.GRID, lw=0.8, zorder=0)
            a2.set_xlabel("時間 (ps)")
            a2.set_ylabel("ΔV (kcal/mol)")
            a2.set_title("R・TS・P でのバイアスの時間変化 (縦線: R↔P の往復)")
            out["dV_at_points_final"] = {kname: float(hk["V_extra"][-1, j] - V0) for j, kname in enumerate(keypts)}
        else:
            a2.set_axis_off()
        fs.caption(a1, "ΔV = V − V(カーネル無し) は OPES が CV 空間に積んだバイアス。谷 (R, P) が先に埋まり, "
                       "R と P の差が埋まると往復が始まる。")
        fs.save(fig, figdir / "opes_bias_profiles", tuple(args.fmt))

    # ------------------------------------------------ 4. ΔG‡ / ΔG の時間変化
    t_conv = np.linspace(max(klog.t[0], T * 0.05), T, args.n_times)
    hc = ob.bias_history(run_dir, t_conv, axes=axes) if d <= 3 else None
    rows = []
    for n, tc in enumerate(t_conv):
        m = np.where(t <= tc + 1e-9)[0]
        st = int(len(m) * s.transient)
        Xm, lw = X[m[st:]], cols[bcol][m[st:]] / kT_kj
        H, _ = np.histogramdd(Xm, bins=edges, weights=np.exp(lw - lw.max()))
        with np.errstate(divide="ignore"):
            Fr = -kT * np.log(H)
        Fr -= np.nanmin(np.where(np.isfinite(Fr), Fr, np.nan)) if np.isfinite(Fr).any() else 0
        w = np.exp(lw - lw.max())
        r_b, r_r = _dg(Fr, axes, names, basins, a, b, kT)
        if hc is not None and hc["V"] is not None:
            V = hc["V"][n]
            Fb = np.where(V - V0 > 1e-3, -V / hc["prefactor"], np.inf)
            Fb -= np.min(Fb[np.isfinite(Fb)]) if np.isfinite(Fb).any() else 0
            b_b, b_r = _dg(Fb, axes, names, basins, a, b, kT)
        else:
            b_b = b_r = np.nan
        rows.append([tc, r_b, r_r, b_b, b_r, float(w.sum() ** 2 / (w ** 2).sum())])
    rows = np.array(rows)
    out["convergence"] = {"t_ps": rows[:, 0], "dG_barrier_reweighted": rows[:, 1], "dG_reaction_reweighted": rows[:, 2],
                          "dG_barrier_bias": rows[:, 3], "dG_reaction_bias": rows[:, 4], "ess": rows[:, 5]}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (lab_, col, ls) in enumerate((("ΔG‡ 再重み付け", fs.CAT[0], "-"), ("ΔG 再重み付け", fs.CAT[1], "-"),
                                         ("ΔG‡ バイアスから", fs.CAT[0], "--"), ("ΔG バイアスから", fs.CAT[1], "--"))):
        y = rows[:, 1 + j]
        if np.isfinite(y).any():
            a1.plot(rows[:, 0], y, ls, color=col, lw=1.6, label=lab_)
    if exp is not None:
        a1.axhline(exp, color=fs.INK2, lw=0.8, ls=":")
        a1.annotate(f"実験 ΔG‡ {exp}", (1.0, exp), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                    textcoords="offset points", ha="right", fontsize=7, color=fs.INK2)
    a1.set_ylabel("kcal/mol")
    if a1.get_legend_handles_labels()[0]:
        a1.legend(ncol=2, loc="best")
    else:
        a1.text(0.5, 0.5, f"{b} に入っていないので求まらない", transform=a1.transAxes, ha="center", color=fs.INK2)
    a1.set_title(f"{env_dir.name}: 自由エネルギー差の時間変化 (basin {a} → {b}; ΔG‡ は格子上の最も低い鞍点)")
    tt = np.r_[t[0], trans_t, t[-1]]
    a2.step(tt, np.r_[0, np.arange(1, len(trans_t) + 1), len(trans_t)], where="post", color=fs.CAT[0], lw=1.4)
    from matplotlib.ticker import MaxNLocator

    a2.yaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_ylim(-0.3, max(1, len(trans_t)) + 0.3)
    a2.set_ylabel(f"{a}↔{b} の往復\n(累積)")
    a2.set_xlabel("時間 (ps)")
    fs.caption(a2, f"再重み付け: COLVAR を exp(βV) で重み付け (各時刻までのデータの最初の {s.transient:.0%} を捨てる)。"
                   "バイアスから: F = −V/(1−1/γ) (OPES の漸近式; 訪れていない所は除く)。"
                   f"最後の有効サンプル数 {rows[-1, 5]:.0f}。往復が少ないうちは どちらも当てにならない。", y=-0.45)
    fs.save(fig, figdir / "opes_fes_convergence", tuple(args.fmt))

    # ------------------------------------------------ 5. 最後の FES
    res = enh.reweighted_fes(run_dir, bins=args.bins)
    Fr = res["F"]
    Fb = None
    if hc is not None and hc["V"] is not None:
        V = hc["V"][-1]
        Fb = np.where(V - V0 > 1e-3, -V / hc["prefactor"], np.inf)
        Fb -= np.min(Fb[np.isfinite(Fb)]) if np.isfinite(Fb).any() else 0
    if d == 1:
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.plot(res["axes"][0], Fr, color=fs.CAT[0], lw=1.8)
        fs.label_end(ax, res["axes"][0], Fr, "再重み付け")
        if Fb is not None:
            ax.plot(axes[0], Fb, "--", color=fs.CAT[1], lw=1.5)
            fs.label_end(ax, axes[0], Fb, "−V/(1−1/γ)")
        ax.set_xlabel(f"{names[0]} ({cds[0].unit_label})")
        ax.set_ylabel("F (kcal/mol)")
        fs.save(fig, figdir / "opes_fes_final", tuple(args.fmt))
    else:
        Fr2 = _project2(Fr, kT)
        Fb2 = _project2(Fb, kT) if Fb is not None else None
        fsumm = enh.summarize_fes(res) if d == 2 else {}
        fig, axs = plt.subplots(1, 2 if Fb2 is not None else 1, figsize=(10.5 if Fb2 is not None else 5.5, 4.3),
                                squeeze=False, sharex=True, sharey=True)
        cap = args.fes_max
        levels = np.arange(0, cap + 0.1, 2.0)
        for ax, F_, ttl in zip(axs[0], (Fr2, Fb2), ("再重み付けした FES", "バイアスからの FES −V/(1−1/γ)")):
            if F_ is None:
                continue
            cf = ax.contourf(axes[0], axes[1], np.where(np.isfinite(F_), np.minimum(F_, cap), np.nan).T, levels=levels,
                             cmap="cm_blue_r")
            ax.contour(axes[0], axes[1], np.where(np.isfinite(F_), np.minimum(F_, cap), np.nan).T, levels=levels[::2],
                       colors="white", linewidths=0.3)
            if nodes is not None:
                ax.plot(nodes[:, 0], nodes[:, 1], "-", color=fs.INK, lw=1.2)
                fs.label_end(ax, nodes[:, 0], nodes[:, 1], "経路")
            if fsumm.get("saddle"):
                ax.plot(fsumm["saddle"][names[0]], fsumm["saddle"][names[1]], "x", color=fs.INK, ms=8, mew=2)
            _basin_boxes(ax, basins, names)
            ax.set_title(ttl)
            ax.set_xlabel(f"{names[0]} ({cds[0].unit_label})")
            ax.grid(False)
        if Fb2 is not None:
            kc = klog.centers * hist["scale"]
            axs[0, 1].plot(kc[:, 0], kc[:, 1], ".", color=fs.CAT[1], ms=2, mew=0)
        axs[0, 0].set_ylabel(f"{names[1]} ({cds[1].unit_label})")
        cb = fig.colorbar(cf, ax=axs, shrink=0.85, pad=0.02)
        cb.set_label(f"F (kcal/mol; {cap:.0f} で打ち切り)")
        fig.suptitle(f"{env_dir.name}: {s.method.upper()} の FES ({res['n_samples']} サンプル, 有効サンプル数 "
                     f"{res['ess']:.0f}; ×: 最も低い鞍点; 橙の点: カーネル)"
                     + ("" if d == 2 else "  [最初の 2 つの CV に射影]"),
                     fontsize=9, x=0.02, ha="left")
        fs.save(fig, figdir / "opes_fes_final", tuple(args.fmt))
    _json(figdir / "opes_analysis.json", out)
    log.info("[%s] OPES figures in %s (bias rebuilt from KERNELS: RMS %.3f kcal/mol vs COLVAR)", env_dir.name,
             figdir, check.get("rms_kcal", float("nan")))
    return out


# =========================================================================== umbrella sampling
def us(env_dir: Path, us_dir: Path, label: str, figdir: Path, args, cfg: dict) -> dict:
    import matplotlib.pyplot as plt

    D = us_diag.analyze(us_dir, label, temperature=args.temperature, bins=args.bins, n_boot=args.n_boot)
    wins, x, pmf = D["windows"], D["x"], D["pmf"]
    nW = len(wins)
    if nW < 2:
        log.warning("[%s] %s: %d window(s); skipping", env_dir.name, label, nW)
        return {}
    sample_ps = D["sample_ps"]
    if sample_ps is None and cfg.get("sample_every") and cfg.get("dt"):
        sample_ps = cfg["sample_every"] * cfg["dt"] / 1000
    unit_s = "s" if D["path"] else "ξ (Å)"
    xl = "経路に沿った s (R = 0)" if D["path"] else "ξ = d(C3–O7) − d(C1–C9) (Å)"
    colw = fs.ramp_colors(nW)
    tag = f"{label}_us"
    summ = D["summary"]

    # ------------------------------------------------ 1. 概観
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))
    a1, a2, a3, a4 = axs.flat
    for c_, w in zip(colw, wins):
        h, e = np.histogram(w.samples, D["edges"])
        a1.plot(0.5 * (e[1:] + e[:-1]), h, color=c_, lw=0.9)
    tot = np.histogram(np.concatenate([w.samples for w in wins]), D["edges"])[0]
    a1.plot(x, tot, color=fs.INK2, lw=1.0, ls=":")
    fs.label_end(a1, x, tot, "合計")
    for g0, g1 in D["gaps"]:
        for ax in (a1, a3):
            ax.axvspan(g0, g1, color=fs.GAP, alpha=0.15, lw=0)
        a1.annotate("重ならない", ((g0 + g1) / 2, 1.0), xycoords=("data", "axes fraction"), ha="center",
                    xytext=(0, -10), textcoords="offset points", fontsize=7, color=fs.GAP)
    a1.set_xlabel(xl)
    a1.set_ylabel("サンプル数")
    a1.set_title(f"窓ごとのヒストグラム ({nW} 窓; 薄い → 濃い = 中心の小さい → 大きい窓)")
    adj = D["overlap_adjacent"]
    mids = [0.5 * (wins[i].samples.mean() + wins[i + 1].samples.mean()) for i in range(nW - 1)]
    bar_c = [fs.GAP if o < args.min_overlap else fs.CAT[0] for o in adj]
    a2.bar(mids, adj, width=0.7 * float(np.median(np.diff(sorted(mids)))) if nW > 2 else 0.05, color=bar_c)
    low = adj < args.min_overlap
    if low.any():
        a2.plot(np.asarray(mids)[low], adj[low], "x", color=fs.GAP, ms=7, mew=1.8)
        for xm, o in zip(np.asarray(mids)[low], adj[low]):
            a2.annotate(f"{o:.2f}", (xm, o), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7,
                        color=fs.GAP)
    a2.axhline(args.min_overlap, color=fs.INK2, lw=0.8, ls=":")
    a2.annotate(f"目安 {args.min_overlap}", (0.0, args.min_overlap), xycoords=("axes fraction", "data"),
                xytext=(3, 3), textcoords="offset points", ha="left", fontsize=7, color=fs.INK2)
    a2.set_xlabel(xl)
    a2.set_ylim(bottom=0)
    a2.set_ylabel("隣の窓との重なり (OVL)")
    a2.set_title("隣り合う窓の分布の重なり (赤: 目安より小さい)")
    bt = D["boot"]
    if bt is not None:
        a3.fill_between(x, bt["lo"], bt["hi"], color=fs.CAT[0], alpha=0.2, lw=0)
    a3.plot(x, pmf, color=fs.CAT[0], lw=2, label="WHAM")
    a3.plot(D["ui_x"], D["ui"], "--", color=fs.CAT[1], lw=1.4, label="umbrella integration")
    proj = None
    if D["path"] and (env_dir / "path_profile.csv").exists():
        pp = np.genfromtxt(env_dir / "path_profile.csv", delimiter=",", names=True)
        if "F_projected_kcal" in pp.dtype.names:
            proj = (pp["s"], pp["F_projected_kcal"])
            ok = np.isfinite(proj[1])
            a3.plot(proj[0][ok], proj[1][ok], ":", color=fs.INK2, lw=1.2, label="OPES (経路に射影)")
    if summ.get("s_ts") is not None:
        a3.axvline(summ["s_ts"], color=fs.INK2, lw=0.8, ls=":")
    t3 = f"PMF: ΔG‡ {summ.get('dG_barrier_kcal', np.nan):.1f}"
    if bt is not None:
        t3 += f" ± {bt['dG_barrier'][1]:.1f}"
    if summ.get("dG_reaction_kcal") is not None:
        t3 += f", ΔG {summ['dG_reaction_kcal']:.1f}"
        if bt is not None and bt["dG_reaction"][1] is not None:
            t3 += f" ± {bt['dG_reaction'][1]:.1f}"
    a3.set_title(t3 + " kcal/mol (帯: ブートストラップ 68%)")
    a3.set_xlabel(xl)
    a3.set_ylabel("PMF (kcal/mol)")
    a3.legend(loc="best")
    mf = D["mean_force"]
    a4.axhline(0, color=fs.INK2, lw=0.8)
    a4.errorbar(mf["s"], mf["force"], yerr=mf["se"], fmt="o", ms=3.5, color=fs.CAT[0], ecolor=fs.CAT[0], elinewidth=0.8,
                capsize=0)
    a4.set_xlabel(f"窓の平均 <{unit_s.split()[0]}>")
    a4.set_ylabel("平均力 dA/ds ≈ −k(<s> − 中心)\n(kcal/mol/単位)")
    a4.set_title("窓ごとの平均力 (0 を下から上へ横切る所 = 極小, 上から下 = 極大)")
    fs.caption(a3, "WHAM: 全窓のヒストグラムを結合 (重ならない区間の両側は相対的な高さが決まらない)。"
                   "UI: umbrella integration (窓の分布をガウスで近似した平均力の積分; 重なりにあまり頼らない)。"
                   "誤差は窓の中の統計誤差だけで, 環境の遅い緩和は入らない (収束は us_convergence の図で見る)。")
    fig.suptitle(f"{env_dir.name}: umbrella sampling ({label}) の診断", fontsize=11, x=0.02, ha="left")
    fs.save(fig, figdir / f"{tag}_overview", tuple(args.fmt))

    # ------------------------------------------------ 2. 重なりの行列
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(D["overlap"], cmap="cm_blue", vmin=0, vmax=1, origin="lower")
    ax.set_xlabel("窓 (s の順)")
    ax.set_ylabel("窓 (s の順)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("分布の重なり OVL")
    ax.set_title(f"{env_dir.name}: 窓どうしの重なり (対角の隣が 0 に近いと WHAM がつながらない)", fontsize=9)
    fs.save(fig, figdir / f"{tag}_overlap", tuple(args.fmt))

    # ------------------------------------------------ 3. 窓ごとの時系列 (つないだ時間軸)
    order = np.argsort(D["run_index"])  # 実行した順
    has_z = D["path"] is not None and any(c is not None for c in D["cvs"])
    nodes = np.asarray(D["path"]["nodes"], float) if D["path"] else None
    fig, axs = plt.subplots(2 if has_z else 1, 1, figsize=(10, 4.8 if has_z else 3.2), sharex=True, squeeze=False)
    axs = axs[:, 0]
    off = 0.0
    dt = sample_ps or 1.0
    for n, i in enumerate(order):
        w = wins[i]
        tt = off + dt * np.arange(1, len(w.samples) + 1)
        axs[0].plot(tt, w.samples, color=colw[i], lw=0.5)
        axs[0].hlines(w.center, tt[0], tt[-1], color=fs.INK, lw=0.6, ls=":")
        if has_z and D["cvs"][i] is not None:
            _, z = rxpath.path_s_z(D["cvs"][i], nodes)
            axs[1].plot(tt, z, color=colw[i], lw=0.5)
        off = tt[-1]
    if has_z and D["path"].get("zmax") is not None:
        axs[1].axhline(D["path"]["zmax"], color=fs.GAP, lw=0.8, ls="--")
        axs[1].annotate("z の壁", (1.0, D["path"]["zmax"]), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                        textcoords="offset points", ha="right", fontsize=7, color=fs.GAP)
        axs[1].set_ylabel("経路からのずれ z\n(単位²)")
    axs[0].set_ylabel(unit_s)
    axs[-1].set_xlabel("本計算の時間 (窓を実行順につないだもの; ps)" if sample_ps
                       else "サンプル番号 (窓を実行順につないだもの)")
    axs[0].set_title(f"{env_dir.name}: 窓ごとの {unit_s.split()[0]}(t) (点線: 窓の中心; 平衡化の部分は含まない)")
    fs.save(fig, figdir / f"{tag}_timeseries", tuple(args.fmt))

    # ------------------------------------------------ 4. 収束
    cv_ = D["conv"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    cc = fs.ramp_colors(len(cv_["fractions"]))
    for c_, f, p in zip(cc, cv_["fractions"], cv_["curves"]):
        a1.plot(cv_["x"], p, color=c_, lw=1.4)
        fs.label_end(a1, cv_["x"], p, f"前 {f:.0%}")
    a1.plot(cv_["x"], cv_["second_half"], "--", color=fs.CAT[1], lw=1.4)
    fs.label_end(a1, cv_["x"], cv_["second_half"], "後ろ半分")
    a1.set_xlabel(xl)
    a1.set_ylabel("PMF (kcal/mol)")
    a1.set_title("各窓のデータの一部だけで WHAM")
    fr = cv_["fractions"]
    yb = [s_.get("dG_barrier_kcal", np.nan) for s_ in cv_["summary"]]
    yr = [np.nan if s_.get("dG_reaction_kcal") is None else s_["dG_reaction_kcal"] for s_ in cv_["summary"]]
    a2.plot(fr, yb, "o-", color=fs.CAT[0])
    fs.label_end(a2, fr, yb, "ΔG‡")
    if np.isfinite(yr).any():
        a2.plot(fr, yr, "o-", color=fs.CAT[1])
        fs.label_end(a2, fr, yr, "ΔG")
    sh = cv_["second_half_summary"]
    a2.plot([1.0], [sh.get("dG_barrier_kcal", np.nan)], "s", mfc="white", mec=fs.CAT[0], ms=6)
    if sh.get("dG_reaction_kcal") is not None:
        a2.plot([1.0], [sh["dG_reaction_kcal"]], "s", mfc="white", mec=fs.CAT[1], ms=6)
    a2.set_xlabel("使ったデータの割合 (前から; □ = 後ろ半分)")
    a2.set_ylabel("kcal/mol")
    a2.set_title("ΔG‡・ΔG の収束")
    fs.save(fig, figdir / f"{tag}_convergence", tuple(args.fmt))

    # ------------------------------------------------ 5. CV 空間と s に沿った CV (経路 US)
    if D["path"] and any(c is not None and c.ndim == 2 for c in D["cvs"]):
        names = D["path"]["names"]
        ncv = nodes.shape[1]
        fig, axs = plt.subplots(1, 3 if ncv >= 2 else 2, figsize=(14 if ncv >= 2 else 9.5, 4.0))
        k0 = 0
        if ncv >= 2:
            ax = axs[0]
            if (env_dir / "fes.npz").exists():
                fz = np.load(env_dir / "fes.npz")
                F = fz["F"]
                if F.ndim == 2:
                    Fc = np.where(np.isfinite(F), np.minimum(F, args.fes_max), np.nan).T
                    ax.contourf(fz["axis0"], fz["axis1"], Fc,
                                levels=np.arange(0, args.fes_max + 0.1, 2.0), cmap="cm_blue_r", alpha=0.75)
            for c_, cv in zip(colw, D["cvs"]):
                if cv is not None:
                    ax.plot(cv[:, 0], cv[:, 1], ".", color=c_, ms=1.2, alpha=0.5, mew=0)
            ax.plot(nodes[:, 0], nodes[:, 1], "-", color=fs.INK, lw=1.2)
            ax.set_xlabel(names[0])
            ax.set_ylabel(names[1])
            ax.set_title("CV 空間の窓のサンプル (背景: OPES の FES)")
            ax.grid(False)
            k0 = 1
        ax = axs[k0]
        mu_s = np.array([w.samples.mean() for w in wins])
        for j, nm in enumerate(names):
            m = np.array([cv[:, j].mean() if cv is not None else np.nan for cv in D["cvs"]])
            sd = np.array([cv[:, j].std() if cv is not None else np.nan for cv in D["cvs"]])
            col = fs.CAT[j % 3]
            ax.fill_between(mu_s, m - sd, m + sd, color=col, alpha=0.18, lw=0)
            ax.plot(mu_s, m, "o-", color=col, ms=2.5, lw=1.4)
            fs.label_end(ax, mu_s, m, nm)
        if summ.get("s_ts") is not None:
            ax.axvline(summ["s_ts"], color=fs.INK2, lw=0.8, ls=":")
            ax.annotate("TS", (summ["s_ts"], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10),
                        textcoords="offset points", fontsize=8, color=fs.INK2)
        ax.set_xlabel("窓の平均 <s>")
        ax.set_ylabel("CV (Å)")
        ax.set_title("s に沿った CV (結合の長さ; 帯は窓の中の標準偏差)")
        ax = axs[k0 + 1]
        zs = [rxpath.path_s_z(cv, nodes)[1] if cv is not None else np.array([np.nan]) for cv in D["cvs"]]
        ax.plot(mu_s, [np.mean(z) for z in zs], "o-", color=fs.CAT[0], ms=2.5)
        ax.fill_between(mu_s, [np.percentile(z, 5) for z in zs], [np.percentile(z, 95) for z in zs], color=fs.CAT[0],
                        alpha=0.18, lw=0)
        if D["path"].get("zmax") is not None:
            ax.axhline(D["path"]["zmax"], color=fs.GAP, lw=0.8, ls="--")
            ax.annotate("z の壁", (1.0, D["path"]["zmax"]), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                        textcoords="offset points", ha="right", fontsize=7, color=fs.GAP)
        ax.set_xlabel("窓の平均 <s>")
        ax.set_ylabel("経路からのずれ z (単位²)")
        ax.set_title("経路からのずれ (平均と 5–95%)")
        fs.save(fig, figdir / f"{tag}_cvs", tuple(args.fmt))

    out = {"label": label, "dir": str(us_dir), "n_windows": nW, "summary": summ, "ui_summary": D["ui_summary"],
           "bootstrap": None if bt is None else {"dG_barrier_kcal": bt["dG_barrier"],
                                                 "dG_reaction_kcal": bt["dG_reaction"], "n_boot": args.n_boot},
           "gaps": D["gaps"], "overlap_adjacent_min": float(adj.min()),
           "windows": [{"center": w.center, "k": w.k, "mean": float(w.samples.mean()), "sd": float(w.samples.std()),
                        "n": len(w.samples), "tau_samples": float(tau), "n_eff": float(ne),
                        "tau_ps": None if sample_ps is None else float(tau * sample_ps)}
                       for w, tau, ne in zip(wins, D["tau"], D["n_eff"])],
           "convergence": {"fractions": cv_["fractions"], "summary": cv_["summary"],
                           "second_half": cv_["second_half_summary"]}}
    _json(figdir / f"{tag}_analysis.json", out)
    log.info("[%s] US %s: ΔG‡ %.1f ± %s, gaps %s -> %s", env_dir.name, label, summ.get("dG_barrier_kcal", np.nan),
             "n/a" if bt is None else f"{bt['dG_barrier'][1]:.1f}", D["gaps"] or "none", figdir)
    return out


# =========================================================================== トラジェクトリ
MD_PANELS = [("T_K", "温度 (K)"), ("density_g_cm3", "密度 (g/cm³)"), ("Epot_kJ", "ΔEpot\n(10³ kJ/mol)")]


def _stage_times(stages):
    """段階ごとの md.csv と, つないだ時間軸の始まり (ps)。"""
    from cm_mlmm.mdout import read_md_log

    out, off = [], 0.0
    for st in stages:
        try:
            md = read_md_log(st.md_csv)
        except (IndexError, ValueError):
            continue
        if not len(md.get("time_ps", [])):
            continue
        tl = md["time_ps"]
        dtl = float(np.median(np.diff(tl))) if len(tl) > 1 else 0.0
        local = tl - tl[0] + dtl
        out.append((st, md, off, local))
        off += float(local[-1])
    return out


def _shade_stages(ax, spans, label: bool = False):
    """段階を灰色の帯で交互に塗る。上に名前 (短い段階は番号; 番号の意味は _stage_key)。"""
    total = spans[-1][2] - spans[0][1] if spans else 1.0
    for n, (name, t0, t1) in enumerate(spans):
        if n % 2:
            ax.axvspan(t0, t1, color="#f4f4f4", lw=0, zorder=0)
        if label:
            text = name if (t1 - t0) >= 0.15 * total else str(n + 1)
            ax.annotate(text, ((t0 + t1) / 2, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        xytext=(0, 2), textcoords="offset points", fontsize=7, color=fs.INK2)


def _stage_key(spans) -> str:
    return "段階: " + ", ".join(f"{n + 1} {name} ({t0:.0f}–{t1:.0f} ps)" for n, (name, t0, t1) in enumerate(spans))


def traj(env_dir: Path, figdir: Path, args) -> dict:
    import matplotlib.pyplot as plt

    stages = tj.find_stages(env_dir)
    data = _stage_times(stages)
    if not data:
        log.warning("[%s] no *_md.csv", env_dir.name)
        return {}
    spans = [(st.name, off, off + loc[-1]) for st, _, off, loc in data]
    out = {"stages": [{"name": n, "start_ps": a, "end_ps": b} for n, a, b in spans]}

    # ------------------------------------------------ 1. md.csv の時系列
    cvcols = []
    for _, md, _, _ in data:
        for c in md:
            if (c.startswith("cv_") or c in ("xi_A", "path_s")) and c not in cvcols and np.isfinite(md[c]).any():
                cvcols.append(c)
    panels = [p for p in MD_PANELS if any(p[0] in md and np.isfinite(md[p[0]]).any() for _, md, _, _ in data)]
    panels += [(c, c.replace("cv_", "").replace("_A", " (Å)")) for c in cvcols]
    if any("fires_gap_A" in md and np.isfinite(md["fires_gap_A"]).any() for _, md, _, _ in data):
        panels.append(("fires_gap_A", "FIRES の隙間\n(Å)"))
    if any("speed_ns_day" in md and np.isfinite(md["speed_ns_day"]).any() for _, md, _, _ in data):
        panels.append(("speed_ns_day", "速度\n(ns/day)"))
    e0 = None
    fig, axs = plt.subplots(len(panels), 1, figsize=(10, 1.2 * len(panels) + 0.8), sharex=True, squeeze=False)
    axs = axs[:, 0]
    for k, (col, lab) in enumerate(panels):
        ax = axs[k]
        _shade_stages(ax, spans, label=k == 0)
        for st, md, off, loc in data:
            if col not in md:
                continue
            y = md[col].copy()
            if col == "Epot_kJ":
                e0 = np.nanmedian(y) if e0 is None else e0
                y = (y - e0) / 1000
            ok = np.isfinite(y)
            ax.plot(off + loc[ok], y[ok], color=fs.CAT[0], lw=0.6)
        if col == "fires_gap_A":
            ax.axhline(0, color=fs.GAP, lw=0.8, ls="--")
            ax.annotate("< 0: MM の水が ML の水の殻の内側", (0.0, 0.0), xycoords=("axes fraction", "data"),
                        xytext=(3, -9), textcoords="offset points", fontsize=7, color=fs.GAP)
        ax.set_ylabel(lab, fontsize=8)
    axs[-1].set_xlabel("時間 (段階をつないだもの; ps)")
    fs.caption(axs[-1], _stage_key(spans), y=-0.55)
    fig.suptitle(f"{env_dir.name}: MD の状態の時系列 (灰色の帯で段階を区切る)", fontsize=10, x=0.02, ha="left")
    fs.save(fig, figdir / "md_timeseries", tuple(args.fmt))

    # ------------------------------------------------ 2. 全体の XTC: RMSD, 基質のまわりの水
    ml_json = env_dir / "ml_region.json"
    ml_atoms = set(json.loads(ml_json.read_text())["ml_atoms"]) if ml_json.exists() else set()
    ref = None
    series = []  # (stage name, t, rmsd_ca, rmsd_sub, n_ml_water, n_mm_water, xyz aligned (for RMSF))
    for st, md, off, loc in data:
        if st.xtc is None or st.top is None:
            continue
        top = tj.read_pdb_atoms(st.top)
        try:
            xyz, box, tx = tj.read_xtc(st.xtc, stride=args.stride, max_frames=args.max_frames)
        except Exception as e:  # noqa: BLE001  書きかけの XTC
            log.warning("[%s] %s: %s", env_dir.name, st.xtc, e)
            continue
        if xyz.shape[1] != len(top):
            log.warning("[%s] %s: %d atoms but topology %s has %d; skipping", env_dir.name, st.xtc.name, xyz.shape[1],
                        st.top.name, len(top))
            continue
        full = st.top.name == "system.pdb"
        ca = top.select(lambda a, i: a.name[i] == "CA" and a.resname[i] not in tj.WATER and a.chain[i] != "Z")
        sub = top.select(lambda a, i: a.chain[i] == "Z" and a.element[i] != "H")
        if ref is None:
            ref = (top, xyz[0].copy())
        dtx = float(np.median(np.diff(tx))) if len(tx) > 1 else 1.0
        tt = off + (tx - tx[0]) + dtx
        r_ca = tj.rmsd_series(xyz, ref[1], ca) if len(ca) >= 3 and len(ref[0]) == len(top) else None
        r_sub = None
        if len(ca) >= 3 and len(sub) and len(ref[0]) == len(top):
            r_sub = tj.rmsd_series(xyz, ref[1], ca, sub)
        elif len(sub) >= 3 and len(ref[0]) == len(top):
            r_sub = tj.rmsd_series(xyz, ref[1], sub)
        n_ml = n_mm = None
        sub_pol = top.select(lambda a, i: a.chain[i] == "Z" and a.element[i] in ("O", "N"))
        wat_o = top.select(lambda a, i: a.resname[i] in tj.WATER and a.element[i] == "O")
        if len(sub_pol) and len(wat_o) and full:
            is_ml = np.array([int(i) in ml_atoms for i in wat_o])
            n_ml, n_mm = [], []
            for f in range(len(xyz)):
                bx = box[f] if box is not None else None
                dv = tj.min_image(xyz[f, wat_o][:, None, :] - xyz[f, sub_pol][None], bx)
                near = (np.linalg.norm(dv, axis=2) < args.water_cut).any(axis=1)
                n_ml.append(int((near & is_ml).sum()))
                n_mm.append(int((near & ~is_ml).sum()))
        al = tj.align(xyz, ref[1], ca) if len(ca) >= 3 and len(ref[0]) == len(top) else None
        series.append((st.name, tt, r_ca, r_sub, n_ml, n_mm, al, top, ca))
    if series:
        rows = [("r_ca", "Cα の RMSD\n(Å)"), ("r_sub", "基質の RMSD\n(Cα で重ねる; Å)"),
                ("water", f"基質の O から\n{args.water_cut} Å 以内の水")]
        fig, axs = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
        for ax in axs:
            _shade_stages(ax, spans, label=ax is axs[0])
        for name, tt, r_ca, r_sub, n_ml, n_mm, *_ in series:
            if r_ca is not None:
                axs[0].plot(tt, r_ca, color=fs.CAT[0], lw=0.8)
            if r_sub is not None:
                axs[1].plot(tt, r_sub, color=fs.CAT[0], lw=0.8)
            if n_ml is not None:
                axs[2].plot(tt, n_ml, color=fs.CAT[0], lw=0.8)
                axs[2].plot(tt, n_mm, color=fs.CAT[1], lw=0.8)
        last = series[-1]
        if last[4] is not None:
            fs.label_end(axs[2], last[1], np.asarray(last[4], float), "ML の水")
            fs.label_end(axs[2], last[1], np.asarray(last[5], float), "MM の水")
        for ax, (_, lab) in zip(axs, rows):
            ax.set_ylabel(lab, fontsize=8)
        axs[-1].set_xlabel("時間 (段階をつないだもの; ps)")
        fig.suptitle(f"{env_dir.name}: 構造の時系列 (全体の XTC; 基準 = 最初の段階の最初のフレーム)", fontsize=10,
                     x=0.02,
                     ha="left")
        fs.save(fig, figdir / "structure_timeseries", tuple(args.fmt))
        out["structure"] = {name: {"rmsd_ca_mean": None if r is None else float(np.mean(r)),
                                   "rmsd_sub_mean": None if rs is None else float(np.mean(rs)),
                                   "ml_water_mean": None if nm is None else float(np.mean(nm)),
                                   "mm_water_mean": None if nn is None else float(np.mean(nn))}
                            for name, _, r, rs, nm, nn, *_ in series}
        # RMSF
        rm = [(name, al, top, ca) for name, _, _, _, _, _, al, top, ca in series if al is not None and len(al) > 2]
        if rm:
            fig, ax = plt.subplots(figsize=(10, 3.2))
            show = rm[:3] if len(rm) <= 3 else [rm[0]] + sorted(rm[1:], key=lambda r: -len(r[1]))[:2]
            for c_, (name, al, top, ca) in zip(fs.CAT, show):
                rf = tj.rmsf(al, ca)
                ax.plot(np.arange(len(ca)), rf, color=c_, lw=1.0)
                fs.label_end(ax, np.arange(len(ca)), rf, f"{name} ({len(al)} フレーム)")
            top, ca = show[0][2], show[0][3]
            ml_res = [k for k, i in enumerate(ca) if any(int(j) in ml_atoms for j in
                                                         np.where((top.resseq == top.resseq[i]) &
                                                                  (np.array(top.chain) == top.chain[i]))[0])]
            ymax = ax.get_ylim()[1]
            ax.plot(ml_res, [ymax * 0.97] * len(ml_res), "v", color=fs.INK, ms=4)
            ticks = list(range(0, len(ca), max(1, len(ca) // 15)))
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{top.chain[ca[k]]}{top.resseq[ca[k]]}" for k in ticks], fontsize=7)
            ax.set_xlabel("残基 (鎖 + 番号)")
            ax.set_ylabel("Cα の RMSF (Å)")
            ax.set_title(f"{env_dir.name}: 段階ごとの Cα の揺らぎ (▼: ML 領域に入っている残基)")
            fs.save(fig, figdir / "rmsf", tuple(args.fmt))

    # ------------------------------------------------ 3. ML の XTC: 反応の結合と水素結合
    cont = contacts(env_dir, data, spans, figdir, args)
    if cont:
        out["contacts"] = cont
    _json(figdir / "traj_analysis.json", out)
    log.info("[%s] trajectory figures in %s (%d stages)", env_dir.name, figdir, len(data))
    return out


REACTION_PAIRS = [("C3", "O7", "breaking"), ("C1", "C9", "forming")]  # Claisen 転位 (path_energy.py と同じ)


def contacts(env_dir: Path, data, spans, figdir: Path, args) -> dict:
    import matplotlib.pyplot as plt

    frames, times, top = [], [], None
    for st, md, off, loc in data:
        if st.xtc_ml is None or st.top_ml is None:
            continue
        t_ = tj.read_pdb_atoms(st.top_ml)
        try:
            xyz, box, tx = tj.read_xtc(st.xtc_ml, stride=args.ml_stride)
        except Exception as e:  # noqa: BLE001
            log.warning("[%s] %s: %s", env_dir.name, st.xtc_ml, e)
            continue
        if xyz.shape[1] != len(t_) or (top is not None and len(top) != len(t_)):
            continue
        top = t_
        dtx = float(np.median(np.diff(tx))) if len(tx) > 1 else 0.01
        frames.append(xyz)
        times.append(off + (tx - tx[0]) + dtx)
    if not frames:
        return {}
    xyz, tt = np.concatenate(frames), np.concatenate(times)
    sub = [i for i in range(len(top)) if top.chain[i] == "Z"]
    by_name = {top.name[i]: i for i in sub}
    rx = [(by_name[a], by_name[b], kind, f"{a}–{b}") for a, b, kind in REACTION_PAIRS if a in by_name and b in by_name]
    sub_pol = [i for i in sub if top.element[i] in ("O", "N")]
    pocket = [i for i in range(len(top)) if top.chain[i] != "Z" and top.resname[i] != tj.LINK
              and top.element[i] in ("O", "N") and top.resname[i] not in tj.WATER]
    wat = [i for i in range(len(top)) if top.resname[i] in tj.WATER and top.element[i] == "O"]
    pairs = []
    for i in sub_pol:
        for j in pocket:
            d = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1)
            occ = float((d < args.hb_cut).mean())
            if occ > 0.05:
                pairs.append((occ, i, j, d))
    pairs.sort(key=lambda p: -p[0])
    pairs = pairs[:args.n_contacts]
    nwat = None
    if wat and sub_pol:
        dw = np.linalg.norm(xyz[:, wat][:, :, None] - xyz[:, sub_pol][:, None], axis=3)
        nwat = (dw.min(axis=2) < args.hb_cut).sum(axis=1)
    nrow = (1 if rx else 0) + len(pairs) + (1 if nwat is not None else 0)
    if nrow == 0:
        return {}
    fig, axs = plt.subplots(nrow, 1, figsize=(10, 1.05 * nrow + 1.0), sharex=True, squeeze=False)
    axs = axs[:, 0]
    k = 0
    if rx:
        ax = axs[0]
        _shade_stages(ax, spans, label=True)
        for i, j, kind, lab in rx:
            d = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1)
            ax.plot(tt, d, color=fs.CAT[0] if kind == "breaking" else fs.CAT[1], lw=0.5)
            fs.label_end(ax, tt, d, f"{lab} ({'切れる' if kind == 'breaking' else 'できる'})")
        ax.set_ylabel("反応の結合\n(Å)", fontsize=8)
        k = 1
    for occ, i, j, d in pairs:
        ax = axs[k]
        _shade_stages(ax, spans, label=k == 0)
        ax.plot(tt, d, color=fs.CAT[0], lw=0.4)
        ax.axhline(args.hb_cut, color=fs.INK2, lw=0.6, ls=":")
        ax.set_ylabel(f"{top.name[i]}…\n{top.res_label(j)} {top.name[j]}", fontsize=7)
        ax.annotate(f"{occ:.0%} の時間 < {args.hb_cut} Å", (1.0, 1.0), xycoords="axes fraction", xytext=(-3, -9),
                    textcoords="offset points", ha="right", fontsize=7, color=fs.INK2)
        ax.set_ylim(2.3, min(8.0, float(np.percentile(d, 99)) + 0.3))
        k += 1
    if nwat is not None:
        ax = axs[k]
        _shade_stages(ax, spans, label=k == 0)
        ax.plot(tt, nwat, color=fs.CAT[0], lw=0.5)
        ax.set_ylabel(f"基質の O/N に\n{args.hb_cut} Å 以内の\nML の水", fontsize=7)
    axs[-1].set_xlabel("時間 (段階をつないだもの; ps)")
    fig.suptitle(f"{env_dir.name}: ML 領域の距離 (ML の XTC; 基質の O/N とポケットの N/O で {args.hb_cut} Å "
                 "以内の時間が "
                 f"長い {len(pairs)} 組)", fontsize=10, x=0.02, ha="left")
    fs.save(fig, figdir / "contacts", tuple(args.fmt))
    return {"n_frames": int(len(xyz)),
            "pairs": [{"substrate": top.name[i], "partner": f"{top.res_label(j)} {top.name[j]}", "occupancy": occ,
                       "mean_A": float(d.mean())} for occ, i, j, d in pairs]}


# =========================================================================== main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="結果のディレクトリ (例: results/cm_explore)")
    p.add_argument("--env", nargs="+", default=None, help="環境 (既定: 結果のあるディレクトリすべて)")
    p.add_argument("--only", nargs="+", default=["opes", "us", "traj"], choices=["opes", "us", "traj"])
    p.add_argument("--fmt", nargs="+", default=["png"], help="図の形式 (png pdf svg)")
    p.add_argument("--bins", type=int, default=60, help="FES / PMF のビンの数")
    p.add_argument("--n-times", type=int, default=12, help="OPES: バイアスの推移を見る時刻の数")
    p.add_argument("--fes-max", type=float, default=30.0, help="FES の色の上限 (kcal/mol)")
    p.add_argument("--n-boot", type=int, default=100, help="US: ブートストラップの回数 (0 で省く)")
    p.add_argument("--min-overlap", type=float, default=0.05, help="US: 隣の窓との重なりの目安")
    p.add_argument("--temperature", type=float, default=None, help="既定: 設定ファイル (なければ 300 K)")
    p.add_argument("--stride", type=int, default=1, help="全体の XTC のフレームの間引き")
    p.add_argument("--max-frames", type=int, default=2000, help="全体の XTC の段階ごとのフレームの上限")
    p.add_argument("--ml-stride", type=int, default=1, help="ML の XTC のフレームの間引き")
    p.add_argument("--water-cut", type=float, default=3.5, help="基質のまわりの水を数える距離 (Å)")
    p.add_argument("--hb-cut", type=float, default=3.2, help="水素結合 (重原子どうし) の距離 (Å)")
    p.add_argument("--n-contacts", type=int, default=6, help="描く水素結合の組の数")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    root = Path(args.out)
    cfg = load_config(root)
    if args.temperature is None:
        args.temperature = float(cfg.get("temperature", 300.0))
    fs.setup()
    res = {}
    for env_dir in env_dirs(root, args.env):
        figdir = env_dir / "figures"
        figdir.mkdir(exist_ok=True)
        r = res.setdefault(env_dir.name, {})
        if "opes" in args.only:
            for run_dir in sorted(p.parent for p in env_dir.glob("explore_*/run.json")):
                if run_dir.name.split(".")[0] != run_dir.name:  # .bak-...
                    continue
                try:
                    r["opes"] = opes(env_dir, run_dir, figdir, args)
                except Exception:  # noqa: BLE001  1 つの図の失敗で全体を止めない
                    log.exception("[%s] OPES analysis failed", env_dir.name)
        if "us" in args.only:
            for d, label in [(env_dir / "path_us", "path"), (env_dir, "us")]:
                if (d / f"{label}_windows.json").exists():
                    try:
                        r[f"us_{label}"] = us(env_dir, d, label, figdir, args, cfg)
                    except Exception:  # noqa: BLE001
                        log.exception("[%s] US analysis (%s) failed", env_dir.name, label)
        if "traj" in args.only:
            try:
                r["traj"] = traj(env_dir, figdir, args)
            except Exception:  # noqa: BLE001
                log.exception("[%s] trajectory analysis failed", env_dir.name)
        log.info("[%s] figures: %s", env_dir.name, ", ".join(sorted(p.name for p in figdir.glob("*.png"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
