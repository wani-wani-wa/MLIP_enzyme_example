#!/usr/bin/env python
"""cm/run_cm.py の実行中 (または終了後) に, 反応が正しく進んでいるかを確かめる.

GPU は使わず, 出力ディレクトリのファイルだけを読む (計算と同時に別の端末で動かしてよい)。

  uv run python scripts/monitor.py results/cm_explore               # explore_cm.py (OPES / MetaD + 経路 (+ 経路 US))
  uv run python scripts/monitor.py results/cm_fires                 # run_cm.py (xi の US); 一回だけ
  uv run python scripts/monitor.py results/cm_fires --watch 300     # 5 分ごとに見直す (全環境が終わると止まる)
  uv run python scripts/monitor.py results/cm_fires --plot          # <env>/monitor.png も書く

見ること (環境 enzyme / water ごと):
  進捗     段階 (build → steer → equilibrate → umbrella → wham → done), 何窓終わったか, 残り時間,
           プロセスが生きているか, ファイルが更新されているか
  MD       温度・ポテンシャルエネルギー・密度に NaN や暴走がないか, 速度 (ns/day), FIRES の隙間
  OPES     basin の訪問 (生成物に届いたか, 往復の回数), opes.zed / neff, 経路と F(s) の ΔG‡, 再重み付けの有効サンプル数
  窓       (xi の US と経路の US) <cv> が窓の中心に乗っているか, 窓の中で流れていないか (前半と後半),
           となりの窓とヒストグラムが重なっているか, <xi> が窓の順に増えているか
  化学     ML 領域のスナップショット (us_w###.xyz, path_us/path_w###.xyz, explore_*/ml_snapshots.xyz) で
           * xi を座標から計算し直して記録と合うか (原子の対応の確認)
           * 反応する 2 本 (C3-O7 が切れ C1-C9 ができる) 以外の結合が切れていないか, 新しい結合がないか
           * H が別の原子へ移っていないか (水の O-H, Arg/Lys/Glu と基質のカルボキシ基の間など)
           * C3-O7 が切れたのに C1-C9 ができていない (解離的な経路) ことがないか
  PMF      終わった窓だけで WHAM (反応物から今の端までの上り幅; TS を越えていれば ΔG‡ と ΔG)

結果は画面と <out>/monitor.txt に書く。終了コード: 0 = 問題なし, 1 = WARN あり, 2 = FAIL あり。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import tomllib
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cm_mlmm.mdout import read_md_log  # noqa: E402
from cm_mlmm.mlmm import Window, pmf_summary, wham  # noqa: E402

LIG_CHAIN = "Z"  # cm/cm_system.py の LIG_CHAIN
BREAKING, FORMING = ("C3", "O7"), ("C1", "C9")  # xi = d(C3-O7) - d(C1-C9)
EXPERIMENT = {"water": 24.5, "enzyme": 15.4}

# しきい値 (Å, K, kcal/mol)
SHIFT_WARN, SHIFT_FAIL = 0.35, 0.7  # |<xi> - 中心|
DRIFT_WARN = 0.15  # 窓の前半と後半の <xi> の差
OVERLAP_WARN = 0.05  # となりの窓のヒストグラムの重なり (0-1)
T_WARN, T_FAIL = 10.0, 30.0  # 直近の平均温度と設定温度の差
GAP_WARN, GAP_FAIL = -0.5, -1.5  # FIRES の隙間
BOND_BREAK = 1.45  # 共有結合半径の和の何倍で「切れた」とみなすか
BOND_NEW = 1.10  # 結合していなかった対が共有結合半径の和の何倍まで近づいたら「新しい結合」か
XI_MISMATCH = 0.02
BARRIER_HIGH = 40.0

LEVEL = {"OK": 0, "INFO": 0, "WARN": 1, "FAIL": 2}


class Report:
    def __init__(self, color: bool):
        self.lines: list[str] = []
        self.worst = 0
        self.color = color
        self.counts = Counter()

    def add(self, level: str, msg: str) -> None:
        self.worst = max(self.worst, LEVEL[level])
        self.counts[level] += 1
        tag = f"[{level:^4s}]"
        if self.color:
            c = {"OK": "32", "INFO": "36", "WARN": "33", "FAIL": "31;1"}[level]
            tag = f"\033[{c}m{tag}\033[0m"
        self.lines.append(f"  {tag} {msg}")

    def text(self, msg: str = "") -> None:
        self.lines.append(msg)

    def head(self, msg: str) -> None:
        self.lines.append(f"\033[1m{msg}\033[0m" if self.color else msg)


# =========================================================================== 進捗
def _age_min(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 60


def _pid_alive(pid: int) -> bool | None:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:  # noqa: BLE001
        return None
    return True


def check_progress(d: Path, rep: Report, stall_min: float) -> dict:
    p = d / "progress.json"
    if not p.exists():
        rep.add("INFO", "progress.json がない (古い版の出力か, まだ始まっていない)")
        return {}
    pr = json.loads(p.read_text())
    st = pr.get("stage", "?")
    n, k = pr.get("n_windows", 0), pr.get("windows_done", 0)
    msg = f"stage {st}" + (f"  windows {k}/{n}" if n else "") + f"  elapsed {pr.get('elapsed_min', 0):.0f} min"
    if pr.get("ml_atoms"):
        msg += f"  (ML {pr['ml_atoms']} + {pr.get('link_atoms', 0)} link H, charge {pr.get('ml_charge', 0):+d})"
    if st not in ("done", "failed", "wham") and pr.get("eta_min") is not None:
        msg += f"  ETA {pr['eta_min']:.0f} min ({pr.get('eta_at', '')[11:16]})"
    rep.add("FAIL" if st == "failed" else "OK", msg)
    if st == "failed":
        rep.add("FAIL", f"error: {pr.get('error', '?')}  (詳細は run.log)")
    if pr.get("nitro") is False:
        rep.add("WARN", "UMA Nitro が無効 (速度が大きく落ちる; check_env.py を確認)")
    if st not in ("done", "failed"):
        newest = max((x for x in d.iterdir() if x.is_file()), key=lambda x: x.stat().st_mtime)
        age = _age_min(newest)
        alive = _pid_alive(pr["pid"]) if pr.get("pid") and pr.get("host") == platform.node() else None
        if alive is False:
            rep.add("FAIL", f"プロセス (pid {pr['pid']}) がもういない: 途中で落ちた (OOM / kill?)。run.log を確認")
        elif age > stall_min:
            rep.add("WARN", f"{age:.0f} 分間どのファイルも更新されていない (最新: {newest.name})")
        else:
            rep.add("OK", f"更新中 (最新 {newest.name}, {age * 60:.0f} 秒前)"
                    + (f", pid {pr['pid']} alive" if alive else ""))
    return pr


# =========================================================================== MD ログ
def check_md(d: Path, rep: Report, target_T: float) -> dict:
    csvs = sorted(d.glob("*_md.csv")) + sorted(d.glob("*/*_md.csv"))
    if not csvs:
        rep.add("INFO", "MD ログ (*_md.csv) はまだない")
        return {}
    csv = max(csvs, key=lambda x: x.stat().st_mtime)  # 今書いているもの
    try:
        m = read_md_log(csv)
    except Exception as e:  # noqa: BLE001
        rep.add("WARN", f"{csv.relative_to(d)} が読めない ({e})")
        return {}
    n = len(m["step"])
    if n == 0:
        rep.add("INFO", f"{csv.name}: まだ行がない")
        return m
    recent = slice(max(0, n - max(20, n // 5)), n)
    for col in ("T_K", "Epot_kJ", "xi_A"):
        if col in m and not np.all(np.isfinite(m[col])):
            i = int(np.argmax(~np.isfinite(m[col])))
            rep.add("FAIL", f"{csv.name}: {col} に NaN/inf (t = {m['time_ps'][i]:.1f} ps)")
    T = m["T_K"][recent]
    dT = float(np.nanmean(T) - target_T)
    lvl = "FAIL" if abs(dT) > T_FAIL or np.nanmax(T) > target_T + 100 else "WARN" if abs(dT) > T_WARN else "OK"
    sp = m.get("speed_ns_day", np.array([]))
    sp = sp[np.isfinite(sp)][-20:]
    rep.add(lvl, f"{csv.relative_to(d)}: t = {m['time_ps'][-1]:.1f} ps, T = {np.nanmean(T):.1f} K (設定 {target_T:.0f}; "
            f"直近 {len(T)} 点, 最大 {np.nanmax(T):.0f}), xi = {m['xi_A'][-1]:+.3f} Å"
            + (f", {np.median(sp):.2f} ns/day" if len(sp) else ""))
    E = m["Epot_kJ"]
    if n > 5:
        dE = np.abs(np.diff(E))
        med = float(np.nanmedian(dE)) or 1.0
        jumps = np.where((dE > 1000) & (dE > 15 * med))[0]
        if len(jumps):
            j = int(jumps[-1])
            rep.add("WARN", f"Epot が飛んだ: {E[j]:.0f} → {E[j + 1]:.0f} kJ/mol (t = {m['time_ps'][j + 1]:.1f} ps; "
                    f"{len(jumps)} 回)")
    rho = m.get("density_g_cm3")
    if rho is not None and np.isfinite(rho[-1]) and not 0.9 < rho[-1] < 1.15:
        rep.add("WARN", f"密度 {rho[-1]:.3f} g/cm³ (箱が膨らむ / 縮む)")
    gap = m.get("fires_gap_A")
    if gap is not None and np.any(np.isfinite(gap)):
        g_all, g_rec = np.nanmin(gap), np.nanmin(gap[recent])
        neg = float(np.mean(gap < 0) * 100)
        lvl = "FAIL" if g_rec < GAP_FAIL else "WARN" if g_rec < GAP_WARN else "OK"
        rep.add(lvl, f"FIRES 隙間 (滑らか): 今 {gap[-1]:+.2f} Å, 直近の最小 {g_rec:+.2f}, 全体の最小 {g_all:+.2f}, "
                f"負の割合 {neg:.0f}%  (負 = ML の水より近い MM の水がある)")
    return m


# =========================================================================== OPES / MetaD
def check_explore(d: Path, rep: Report) -> dict:
    """explore_cm.py の OPES / MetaD: 反応したか (basin の訪問), 経路と経路に沿った自由エネルギー。"""
    runs = sorted(p.parent for p in d.glob("explore_*/run.json"))
    if not runs:
        return {}
    from cm_mlmm.enhanced import basin_visits

    run = max(runs, key=lambda x: x.stat().st_mtime)
    meta = json.loads((run / "run.json").read_text())
    try:
        v = basin_visits(run)
    except Exception as e:  # noqa: BLE001
        rep.add("INFO", f"{run.name}/COLVAR がまだ読めない ({e})")
        return {}
    sim_ps = meta["settings"]["sim_ps"]
    now = " ".join(f"{k} {x:.2f}" for k, x in (v.get("now_cv") or {}).items())
    msg = (f"{run.name}: {v['time_ps']:.1f} / {sim_ps:g} ps, 今 {v['now']} ({now}), R⇄P の遷移 {v['n_transitions_RP']} 回"
           + (f", opes.zed {v['opes.zed']:.3g}, neff {v.get('opes.neff', float('nan')):.0f}" if "opes.zed" in v else ""))
    rep.add("OK", msg)
    if v["first_product_ps"] is not None:
        rep.add("OK", f"生成物 (P) に初めて入った: {v['first_product_ps']:.1f} ps"
                + (f" (停止 {meta['stopped_ps']:.1f} ps)" if meta.get("stopped_ps") else ""))
    elif v["time_ps"] > 0.5 * sim_ps:
        rep.add("WARN", f"{v['time_ps']:.0f} ps たっても P に届いていない (barrier を上げる / CV と basin の箱を見直す)")
    else:
        rep.add("INFO", "まだ P に届いていない")
    if meta.get("stopped_ps") is None and meta.get("ran_ps") and v["first_product_ps"] is None:
        rep.add("WARN", f"{meta['ran_ps']:.0f} ps 走って P に届かなかった: 経路は R と P を結ぶ直線から作った (信頼できない)")
    seq = v.get("sequence") or []
    if seq:
        rep.text("    basin の訪問: " + " → ".join(seq[-12:]))
    if (d / "summary.json").exists() and (d / "path.json").exists():
        sm = json.loads((d / "summary.json").read_text())
        info = json.loads((d / "path.json").read_text())
        pp = sm.get("path_projected") or {}
        if pp.get("dG_barrier_kcal") is not None:
            t = (f"経路 ({info.get('source')}, {len(info['nodes'])} 点): ΔG‡ {pp['dG_barrier_kcal']:.1f} kcal/mol"
                 + (f", ΔG {pp['dG_reaction_kcal']:.1f}" if pp.get("dG_reaction_kcal") is not None else "")
                 + f"  (FES の鞍点から {sm.get('saddle_dG_barrier_kcal', float('nan')):.1f}; "
                 + f"実験 ΔG‡ {sm.get('experiment_dG_barrier_kcal')})")
            rep.add("OK" if info.get("product_sampled") else "WARN", t)
            if pp.get("note"):
                rep.add("INFO", pp["note"])
        if info.get("string_failed"):
            rep.add("WARN", f"string 法がうまくいかず {info.get('source')} の経路を使った")
        if sm.get("ess") is not None and sm.get("n_samples"):
            r = sm["ess"] / sm["n_samples"]
            if r < 0.05:
                rep.add("WARN", f"OPES の再重み付けの有効サンプル数が {sm['ess']:.0f} / {sm['n_samples']} と少ない "
                        "(FES がまだ荒い)")
    return {"run": run, "visits": v}


# =========================================================================== 窓
def load_windows(d: Path, pr: dict, label: str = "us") -> list[Window]:
    meta = d / f"{label}_windows.json"
    wins = []
    if meta.exists():
        for x in json.loads(meta.read_text()):
            f = d / x["file"]
            if f.exists():
                wins.append(Window(x["center_A"], x["k_kj_per_A2"], np.load(f)))
        return wins
    centers = pr.get("centers_A") or []
    for i, f in enumerate(sorted(d.glob(f"{label}_w[0-9][0-9][0-9].npy"))):
        if i < len(centers):
            wins.append(Window(centers[i], pr.get("k_kj_per_A2", 0.0), np.load(f)))
    return wins


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    edges = np.linspace(lo, hi + 1e-9, max(10, int((hi - lo) / 0.02) + 1))
    pa, _ = np.histogram(a, edges)
    pb, _ = np.histogram(b, edges)
    return float(np.minimum(pa / pa.sum(), pb / pb.sum()).sum())


def check_windows(wins: list[Window], chem: dict, rep: Report) -> None:
    if not wins:
        rep.add("INFO", "終わった窓はまだない")
        return
    rows, worst = [], Counter()
    for i, w in enumerate(wins):
        s = w.samples
        mean, std = float(s.mean()), float(s.std())
        h = len(s) // 2
        drift = float(s[h:].mean() - s[:h].mean()) if h > 2 else 0.0
        ovl = _overlap(s, wins[i + 1].samples) if i + 1 < len(wins) else None
        flags = []
        shift = mean - w.center
        if abs(shift) > SHIFT_FAIL:
            flags.append("SHIFT!")
            worst["shift_fail"] += 1
        elif abs(shift) > SHIFT_WARN:
            flags.append("shift")
            worst["shift"] += 1
        if abs(drift) > DRIFT_WARN:
            flags.append("drift")
            worst["drift"] += 1
        if ovl is not None and ovl < OVERLAP_WARN:
            flags.append("gap→")
            worst["overlap"] += 1
        if i > 0 and mean < float(wins[i - 1].samples.mean()) - 0.05:
            flags.append("back")
            worst["back"] += 1
        c = chem.get(i, {})
        flags += c.get("flags", [])
        rows.append(
            f"    {i + 1:3d} {w.center:+6.2f} {mean:+7.3f} {std:6.3f} {shift:+6.2f} {drift:+6.2f} "
            + (f"{ovl:5.2f}" if ovl is not None else "    -")
            + (f" {c['d_CO']:6.2f} {c['d_CC']:6.2f}" if "d_CO" in c else "      -      -")
            + (f"  {' '.join(flags)}" if flags else "")
        )
    rep.text("    win center   <cv>    std  shift  drift  ovl→  C3-O7  C1-C9  (Å; 距離は ML スナップショットの平均)")
    rep.lines += rows
    if worst["shift_fail"]:
        rep.add("FAIL", f"{worst['shift_fail']} 窓で <cv> が中心から {SHIFT_FAIL} 以上ずれた (バイアスが支えきれない; "
                "構造が崩れた可能性)")
    if worst["shift"]:
        rep.add("WARN", f"{worst['shift']} 窓で |<cv> - 中心| > {SHIFT_WARN} (急な斜面; --k を上げるか窓を足す)")
    if worst["drift"]:
        rep.add("WARN", f"{worst['drift']} 窓で前半と後半の <cv> が {DRIFT_WARN} 以上違う (窓の平衡化が足りない)")
    if worst["overlap"]:
        rep.add("WARN", f"{worst['overlap']} か所でとなりの窓との重なりが {OVERLAP_WARN} 未満 (WHAM が切れる; "
                "--dxi を小さく / --k を下げる)")
    if worst["back"]:
        rep.add("WARN", f"{worst['back']} 窓で <cv> が前の窓より小さい (逆戻り / ヒステリシス)")
    if not any(worst.values()):
        rep.add("OK", f"{len(wins)} 窓: <cv> は中心に乗っていて, となりの窓と重なっている")


# =========================================================================== 化学 (ML スナップショット)
def _cov():
    from ase.data import covalent_radii

    return covalent_radii


def _where(w: int) -> str:
    return "OPES / MetaD 中" if w < 0 else f"窓 {w + 1}"


def check_chemistry(files: list[tuple[int, Path]], ref_file: Path, rep: Report, dissoc_level: str = "FAIL") -> dict:
    """files: [(窓の番号 (探索は -1), ML 領域のスナップショット extxyz)]。ref_file: 反応物の ML 領域 (結合の基準)。"""
    from ase.io import read

    files = [(w, f) for w, f in files if f.exists()]
    if not files:
        rep.add("INFO", "ML 領域のスナップショットはまだない")
        return {}
    first = read(files[0][1], index=0)
    names = [str(x) for x in first.arrays["atomname"]]
    resn = [str(x) for x in first.arrays["resname"]]
    resi = [str(x) for x in first.arrays["resseq"]]
    chain = [str(x) for x in first.arrays["chain"]]
    lab = [f"{resn[k]}{resi[k]}:{names[k]}" for k in range(len(names))]
    lig = {names[k]: k for k in range(len(names)) if chain[k] == LIG_CHAIN}
    try:
        iC3, iO7, iC1, iC9 = (lig[x] for x in (*BREAKING, *FORMING))
    except KeyError:
        rep.add("WARN", f"ML 領域に基質 (鎖 {LIG_CHAIN}) の C1/C3/O7/C9 が見つからない; 化学のチェックを省略")
        return {}
    reaction = {frozenset((iC3, iO7)), frozenset((iC1, iC9))}

    ref_pos = _read_pdb_xyz(ref_file) if ref_file.exists() else None
    if ref_pos is None or len(ref_pos) != len(first):
        ref_pos = first.positions
    Z = first.numbers
    r = _cov()[Z]
    rsum = r[:, None] + r[None, :]
    heavy = Z > 1
    is_h = (Z == 1) & np.array([rn != "LNK" for rn in resn])
    D0 = _dist(ref_pos)
    bonded = (D0 < 1.15 * rsum) & ~np.eye(len(Z), dtype=bool) & ~((Z == 1)[:, None] & (Z == 1)[None, :])
    for p in reaction:
        a, b = tuple(p)
        bonded[a, b] = bonded[b, a] = False
    pairs = np.argwhere(np.triu(bonded))
    h_idx = np.where(is_h)[0]
    hv = np.where(heavy)[0]
    h_home = {int(h): int(hv[np.argmin(D0[h, hv])]) for h in h_idx}

    out: dict[int, dict] = {}
    broken, newb, moved, xi_bad, dissoc = Counter(), Counter(), Counter(), [], []
    first_seen: dict = {}
    for w, f in files:
        try:
            frames = read(f, index=":")
        except Exception as e:  # noqa: BLE001 (書きかけ)
            rep.add("INFO", f"{f.name} が読めない ({e}); 次回に回す")
            continue
        dco, dcc, fl = [], [], set()
        for t, at in enumerate(frames):
            D = _dist(at.positions)
            a, b = D[iC3, iO7], D[iC1, iC9]
            dco.append(a)
            dcc.append(b)
            if "xi" in at.info and abs((a - b) - float(at.info["xi"])) > XI_MISMATCH:
                xi_bad.append((w, t, a - b, float(at.info["xi"])))
            if a > 3.0 and b > 2.6:
                dissoc.append((w, t, a, b))
                fl.add("dissoc")
            hopped = set()  # 別の重原子へ移った H (その X-H が切れたのは H の移動として数える)
            for h in h_idx:
                j = int(hv[np.argmin(D[h, hv])])
                if j != h_home[int(h)] and D[h, j] < 1.25:
                    key = (int(h), h_home[int(h)], j)
                    hopped.add(int(h))
                    moved[key] += 1
                    first_seen.setdefault(("h", key), (w, t, float(D[h, j])))
                    fl.add("H-move")
            dd = D[pairs[:, 0], pairs[:, 1]]
            for k in np.where(dd > BOND_BREAK * rsum[pairs[:, 0], pairs[:, 1]])[0]:
                key = (int(pairs[k, 0]), int(pairs[k, 1]))
                if key[0] in hopped or key[1] in hopped:
                    continue
                broken[key] += 1
                first_seen.setdefault(("b", key), (w, t, float(dd[k])))
                fl.add("bond")
            close = (D < BOND_NEW * rsum) & ~bonded & np.triu(np.ones_like(bonded), 1).astype(bool)
            close &= ~((Z == 1)[:, None] & (Z == 1)[None, :])
            for i, j in np.argwhere(close):
                if frozenset((int(i), int(j))) in reaction or (Z[i] == 1 and h_home.get(int(i)) == j) or (
                        Z[j] == 1 and h_home.get(int(j)) == i):
                    continue
                if Z[i] == 1 or Z[j] == 1:
                    continue  # H の移動は下でまとめて数える
                key = (int(i), int(j))
                newb[key] += 1
                first_seen.setdefault(("n", key), (w, t, float(D[i, j])))
                fl.add("newbond")
        out[w] = {"d_CO": float(np.mean(dco)), "d_CC": float(np.mean(dcc)), "flags": sorted(fl)}

    if xi_bad:
        w, t, a, b = xi_bad[0]
        rep.add("WARN", f"座標から計算した xi と記録が合わない ({len(xi_bad)} 構造; 例 {_where(w)}: {a:+.3f} vs {b:+.3f})")
    else:
        rep.add("OK", "座標から計算した xi = d(C3-O7) - d(C1-C9) は記録と一致 (原子の対応は正しい)")
    if dissoc:
        w, t, a, b = dissoc[0]
        rep.add(dissoc_level, f"C3-O7 が切れたのに C1-C9 ができていない構造が {len(dissoc)} 個 (例 {_where(w)}: "
                f"C3-O7 {a:.2f}, C1-C9 {b:.2f} Å): 協奏的な Claisen 転位ではなく解離的に進んでいる")
    for key, c in broken.most_common(6):
        w, t, dist = first_seen[("b", key)]
        rep.add("FAIL", f"結合が切れた: {lab[key[0]]} - {lab[key[1]]} ({dist:.2f} Å, {_where(w)} から, {c} 構造)")
    for key, c in newb.most_common(6):
        w, t, dist = first_seen[("n", key)]
        rep.add("FAIL", f"新しい結合: {lab[key[0]]} - {lab[key[1]]} ({dist:.2f} Å, {_where(w)} から, {c} 構造)")
    for key, c in moved.most_common(8):
        h, a, b = key
        w, t, dist = first_seen[("h", key)]
        rep.add("WARN", f"H の移動: {lab[h]} が {lab[a]} → {lab[b]} ({dist:.2f} Å, {_where(w)} から, {c} 構造)")
    if not (broken or newb or moved or dissoc):
        rep.add("OK", f"スナップショット ({len(files)} ファイル): 反応する 2 本以外の結合の切断・生成, H の移動なし")
    if len(broken) > 6:
        rep.add("FAIL", f"ほかにも切れた結合が {len(broken) - 6} 種類")
    return out


def _dist(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)


def _read_pdb_xyz(path: Path) -> np.ndarray | None:
    try:
        xyz = [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in path.read_text().splitlines()
               if ln.startswith(("ATOM", "HETATM"))]
        return np.array(xyz)
    except Exception:  # noqa: BLE001
        return None


# =========================================================================== PMF
def check_pmf(env: str, wins: list[Window], T: float, rep: Report, done: bool) -> tuple | None:
    if len(wins) < 3:
        rep.add("INFO", "PMF: 窓が 3 つ以上たまったら WHAM する")
        return None
    try:
        x, pmf = wham(wins, temperature=T, n_bins=max(20, min(80, 8 * len(wins))))
    except Exception as e:  # noqa: BLE001
        rep.add("WARN", f"WHAM が失敗 ({e})")
        return None
    ok = np.isfinite(pmf)
    x, pmf = x[ok], pmf[ok]
    i_r = int(np.argmin(pmf[: max(1, len(pmf) // 3)]))
    rise = float(pmf[i_r:].max() - pmf[i_r])
    i_top = i_r + int(np.argmax(pmf[i_r:]))
    exp = EXPERIMENT.get(env)
    passed = i_top < len(pmf) - 3 and pmf[-1] < pmf[i_top] - 2.0
    if passed or done:
        s = pmf_summary(x, pmf)
        rep.add("OK", f"PMF ({len(wins)} 窓): ΔG‡ = {s['dG_barrier_kcal']:.1f} kcal/mol at {s['x_ts_A']:+.2f}, "
                f"ΔG_rxn = {s['dG_reaction_kcal']:+.1f}  (実験 ΔG‡ {exp})")
    else:
        rep.add("OK", f"PMF ({len(wins)} 窓, ≤ {x[-1]:+.2f}): 反応物の極小 ({x[i_r]:+.2f}) からの上り "
                f"{rise:.1f} kcal/mol  (まだ TS を越えていない; 実験 ΔG‡ {exp})")
    if rise > BARRIER_HIGH:
        rep.add("WARN", f"PMF の上りが {rise:.0f} kcal/mol: 実験より桁違いに高い (経路・CV・ML 領域を疑う)")
    rep.text("    PMF " + _spark(pmf) + f"  ({x[0]:+.1f} … {x[-1]:+.1f} Å, 0 … {pmf.max():.0f} kcal/mol)")
    return x, pmf


def _spark(y: np.ndarray, width: int = 50) -> str:
    bars = "▁▂▃▄▅▆▇█"
    idx = np.linspace(0, len(y) - 1, min(width, len(y))).astype(int)
    v = y[idx]
    v = (v - v.min()) / (np.ptp(v) or 1.0)
    return "".join(bars[min(7, int(t * 7.999))] for t in v)


# =========================================================================== 図
def plot(d: Path, env: str, wins, m: dict, chem: dict, pmf, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(11, 6), dpi=120)
    ax = ax.ravel()
    for w in wins:
        ax[0].hist(w.samples, bins=30, histtype="step", lw=1)
    ax[0].set(title="Window histograms", xlabel="xi (Å)", ylabel="count")
    if pmf is not None:
        ax[1].plot(pmf[0], pmf[1], lw=2, color="#2a6fdb")
        if env in EXPERIMENT:
            ax[1].axhline(EXPERIMENT[env], ls=":", lw=1, color="0.4")
            ax[1].text(pmf[0][0], EXPERIMENT[env], " exp. ΔG‡", va="bottom", fontsize=8, color="0.3")
    ax[1].set(title="PMF so far", xlabel="xi (Å)", ylabel="kcal/mol")
    if chem:
        ws = sorted(chem)
        cx = [wins[i].center for i in ws if i < len(wins)]
        ax[2].plot(cx, [chem[i]["d_CO"] for i in ws][: len(cx)], "o-", ms=3, lw=1.5, label="C3–O7 (breaks)")
        ax[2].plot(cx, [chem[i]["d_CC"] for i in ws][: len(cx)], "s-", ms=3, lw=1.5, label="C1–C9 (forms)")
        ax[2].legend(fontsize=8, frameon=False)
    ax[2].set(title="Reacting distances", xlabel="window center (Å)", ylabel="Å")
    if m:
        t = m["time_ps"]
        ax[3].plot(t, m["T_K"], lw=0.8, color="#c0392b")
        ax[3].set(title="Temperature", xlabel="t (ps)", ylabel="K")
        ax[4].plot(t, m["Epot_kJ"], lw=0.8, color="#555")
        ax[4].set(title="Potential energy", xlabel="t (ps)", ylabel="kJ/mol")
        if "fires_gap_A" in m:
            ax[5].plot(t, m["fires_gap_A"], lw=0.8, color="#16a085")
            ax[5].axhline(0, lw=0.8, color="0.6")
            ax[5].axhline(GAP_WARN, lw=0.8, ls=":", color="#e67e22")
        ax[5].set(title="FIRES gap (>0: order kept)", xlabel="t (ps)", ylabel="Å")
    fig.suptitle(f"{d.parent.name}/{env}  {datetime.now():%Y-%m-%d %H:%M}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# =========================================================================== 全体
def _target_T(out: Path, pr: dict) -> float:
    if pr.get("temperature_K"):
        return float(pr["temperature_K"])
    cfg = out / "config_used.toml"
    if cfg.exists():
        for sec in tomllib.loads(cfg.read_text()).values():
            if isinstance(sec, dict) and "temperature" in sec:
                return float(sec["temperature"])
    return 300.0


def env_dirs(out: Path, envs: list[str] | None) -> list[Path]:
    if (out / "progress.json").exists() or (out / "us_md.csv").exists() or (out / "equil_md.csv").exists():
        return [out]
    names = envs or ["enzyme", "water"]
    return [out / e for e in names if (out / e).is_dir()]


def scan_runlog(out: Path, rep: Report) -> None:
    log = out / "run.log"
    if not log.exists():
        return
    lines = log.read_text(errors="replace").splitlines()
    start = max((i for i, ln in enumerate(lines) if ln.rstrip().endswith("=" * 70)), default=0)  # 最後の実行
    lines = lines[start:]
    bad = [ln for ln in lines if " WARNING " in ln or " ERROR " in ln or " CRITICAL " in ln]
    err = [ln for ln in bad if " WARNING " not in ln]
    if err:
        rep.add("FAIL", f"run.log に ERROR/CRITICAL が {len(err)} 行: {err[-1][:160]}")
    elif bad:
        rep.add("WARN", f"run.log に WARNING が {len(bad)} 行 (最後: {bad[-1][20:180]})")
    else:
        rep.add("OK", f"run.log: WARNING/ERROR なし ({len(lines)} 行)")


def run_once(args) -> tuple[str, int, bool]:
    out = Path(args.out)
    rep = Report(color=sys.stdout.isatty() and not args.no_color)
    rep.head(f"== {out}  ({datetime.now():%Y-%m-%d %H:%M:%S})")
    if out.parent.joinpath("run.log").exists() and not (out / "run.log").exists():
        scan_runlog(out.parent, rep)
    scan_runlog(out, rep)
    dirs = env_dirs(out, args.env)
    if not dirs:
        rep.add("INFO", f"{out} に環境のディレクトリ (enzyme / water) がまだない")
    all_done = bool(dirs)
    for d in dirs:
        env = d.name
        rep.text()
        rep.head(f"-- {env}")
        pr = check_progress(d, rep, args.stall_min)
        done = pr.get("stage") in ("done", "failed", "wham") or (d / "summary.json").exists()
        all_done &= done
        T = _target_T(out, pr)
        m = check_md(d, rep, T)
        ex = check_explore(d, rep)
        if ex:
            check_chemistry([(-1, ex["run"] / "ml_snapshots.xyz")], d / "ml_region.pdb", rep, dissoc_level="WARN")
        wins, chem, pmf = [], {}, None
        for wd, label, title in ((d, "us", "umbrella sampling (xi)"), (d / "path_us", "path", "経路に沿った US (s)")):
            if not ((wd / f"{label}_windows.json").exists() or (wd / f"{label}_w000.npy").exists()):
                continue
            rep.head(f"   {title}")
            if wd != d:
                prw = check_progress(wd, rep, args.stall_min)
                all_done &= prw.get("stage") in ("done", "failed", "wham")
            else:
                prw = pr
            wins = load_windows(wd, prw, label)
            files = [(i, wd / f"{label}_w{i:03d}.xyz") for i in range(len(wins))]
            chem = check_chemistry(files, d / "ml_region.pdb", rep) if wins else {}
            check_windows(wins, chem, rep)
            pmf = check_pmf(env, wins, T, rep, prw.get("stage") == "done")
        if args.plot:
            try:
                plot(d, env, wins, m, chem, pmf, d / "monitor.png")
                rep.add("INFO", f"図: {d / 'monitor.png'}")
            except Exception as e:  # noqa: BLE001
                rep.add("WARN", f"図が書けない ({e})")
    rep.text()
    verdict = ["OK", "WARN", "FAIL"][rep.worst]
    rep.head(f"== 判定: {verdict}  (FAIL {rep.counts['FAIL']}, WARN {rep.counts['WARN']})")
    text = "\n".join(rep.lines)
    if out.is_dir():
        plain = Report(color=False)
        plain.lines = [_strip(x) for x in rep.lines]
        (out / "monitor.txt").write_text("\n".join(plain.lines) + "\n")
    return text, rep.worst, all_done


def _strip(s: str) -> str:
    import re

    return re.sub(r"\033\[[0-9;]*m", "", s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", nargs="?", default="results/cm_explore", help="explore_cm.py / run_cm.py の --out (または <out>/<env>)")
    p.add_argument("--env", nargs="+", help="見る環境 (既定: enzyme water のうちあるもの)")
    p.add_argument("--watch", type=float, default=0, help="この秒数ごとに見直す (0 = 一回だけ)")
    p.add_argument("--plot", action="store_true", help="<env>/monitor.png も書く")
    p.add_argument("--stall-min", type=float, default=20, help="何分ファイルが更新されなければ止まったとみなすか")
    p.add_argument("--no-color", action="store_true")
    args = p.parse_args()
    while True:
        text, worst, done = run_once(args)
        if args.watch and sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(text, flush=True)
        if not args.watch or done:
            sys.exit(worst)
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
