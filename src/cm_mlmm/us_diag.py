"""umbrella sampling の事後診断 (cm/analyze.py us).

  overlap_matrix        窓どうしのヒストグラムの重なり (OVL = Σ min(p_i, p_j); 1 = 同じ分布, 0 = 重ならない)
  autocorr_time         積分自己相関時間 τ (サンプル数; Sokal の窓) と統計的非効率 g = 1 + 2τ
  bootstrap_pmf         窓ごとにブロック (長さ g) で復元抽出して WHAM をやり直す → PMF の誤差帯, ΔG‡ / ΔG の分布
  umbrella_integration  Kästner–Thiel の umbrella integration (窓の分布をガウスで近似した平均力を積分)。
                        WHAM と違って窓の重なりにあまり頼らないので, 重なりの悪い区間の確かめに使える
  convergence           各窓の前から f の割合 (と後ろ半分) だけで WHAM した PMF と ΔG‡ / ΔG

s の単位は窓の中心と同じ (経路 US は CV の単位, run_cm.py の xi は Å)。PMF は kcal/mol で, R 側 (s の小さい端の
1/3) の極小を 0 にそろえる (rxpath.profile_summary と同じ読み方)。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import mlmm
from .rxpath import _zero_at_reactant, profile_summary, window_gaps

KB_KJ = 0.0083144626
KJ_TO_KCAL = 1 / 4.184


def load(outdir, label: str) -> dict:
    """窓 (中心の順), 窓ごとの付随 CV, サンプルの時間間隔 (ps; 分からなければ None)。"""
    outdir = Path(outdir)
    js = [m for m in json.loads((outdir / f"{label}_windows.json").read_text()) if (outdir / m["file"]).exists()]
    wins = [mlmm.Window(m["center_A"], m["k_kj_per_A2"], np.load(outdir / m["file"])) for m in js]  # 書きかけは除く
    order = np.argsort([w.center for w in wins], kind="stable")
    cvs = []
    for m in js:
        f = outdir / m["file"].replace(".npy", "_cvs.npy")
        cvs.append(np.load(f) if f.exists() else None)
    sample_ps = js[0].get("sample_ps") if js else None
    path_info = None
    if (outdir / f"{label}_path.json").exists():
        path_info = json.loads((outdir / f"{label}_path.json").read_text())
    return {"windows": [wins[i] for i in order], "meta": [js[i] for i in order], "cvs": [cvs[i] for i in order],
            "run_index": [int(i) for i in order], "sample_ps": sample_ps, "path": path_info, "label": label,
            "dir": outdir}


def common_edges(windows, n_bins: int) -> np.ndarray:
    allx = np.concatenate([w.samples for w in windows])
    return np.linspace(allx.min(), allx.max(), n_bins + 1)


def overlap_matrix(windows, edges: np.ndarray) -> np.ndarray:
    P = np.array([np.histogram(w.samples, edges)[0] for w in windows], dtype=float)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1)
    return np.minimum(P[:, None, :], P[None, :, :]).sum(axis=2)


def autocorr_time(x: np.ndarray, min_blocks: int = 8) -> float:
    """積分自己相関時間 τ (サンプル数) をブロック平均で見積もる: g(B) = B var(ブロック平均) / var(x) の
    最大 (B はブロック数が min_blocks 以上になる範囲), τ = (g − 1) / 2。

    サンプル間隔 (経路 US は 15 fs) が結合の振動と同じ程度なので, 自己相関関数を足し上げる方法 (Sokal の窓)
    は速い振動の負の相関で打ち切られて遅い揺らぎを見落とす。ブロック平均はその影響を受けにくい (控えめ)。
    """
    x = np.asarray(x, float)
    n = len(x)
    v = np.var(x)
    if n < 2 * min_blocks or v == 0:
        return 0.5
    g = 1.0
    B = 2
    while n // B >= min_blocks:
        m = x[: (n // B) * B].reshape(-1, B).mean(axis=1)
        g = max(g, B * np.var(m) / v)
        B = int(np.ceil(B * 1.5))
    return float(max(0.5, (g - 1) / 2))


def _block_resample(x: np.ndarray, block: int, rng) -> np.ndarray:
    n = len(x)
    if block <= 1:
        return x[rng.integers(0, n, n)]
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), nb)
    return np.concatenate([x[s:s + block] for s in starts])[:n]


def _pmf(windows, edges, temperature):
    x, pmf = mlmm.wham(windows, temperature=temperature, edges=edges)
    return x, _zero_at_reactant(pmf)


def bootstrap_pmf(windows, edges, temperature: float, g: list[float], n_boot: int = 100, seed: int = 0) -> dict:
    """ブロック ブートストラップの PMF (n_boot, B) と ΔG‡ / ΔG の平均・標準偏差。"""
    rng = np.random.default_rng(seed)
    curves, barrier, reaction = [], [], []
    for _ in range(n_boot):
        ws = [mlmm.Window(w.center, w.k, _block_resample(w.samples, int(np.ceil(gi)), rng))
              for w, gi in zip(windows, g)]
        x, p = _pmf(ws, edges, temperature)
        curves.append(p)
        s = profile_summary(x, p)
        barrier.append(s.get("dG_barrier_kcal", np.nan))
        r = s.get("dG_reaction_kcal")
        reaction.append(np.nan if r is None else r)
    C = np.array(curves)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # どのブートストラップでもサンプルの無いビン
        lo, hi = np.nanpercentile(C, [16, 84], axis=0)
        sd = np.nanstd(C, axis=0)
    return {"x": x, "curves": C, "lo": lo, "hi": hi, "sd": sd,
            "dG_barrier": (float(np.nanmean(barrier)), float(np.nanstd(barrier))),
            "dG_reaction": (float(np.nanmean(reaction)), float(np.nanstd(reaction)))
            if np.isfinite(reaction).any() else (None, None)}


def umbrella_integration(windows, x: np.ndarray, temperature: float) -> np.ndarray:
    """Kästner & Thiel, J. Chem. Phys. 123, 144104 (2005)。A(x) (kcal/mol; R 側を 0)。

    dA/dx = Σ_i p_i(x) [ kT (x − μ_i)/σ_i² − k_i (x − c_i) ],  p_i ∝ N_i × (窓 i のガウス分布)
    """
    kT = KB_KJ * temperature
    mu = np.array([w.samples.mean() for w in windows])
    var = np.array([max(w.samples.var(), 1e-12) for w in windows])
    N = np.array([len(w.samples) for w in windows], float)
    k = np.array([w.k for w in windows])
    c = np.array([w.center for w in windows])
    logp = (np.log(N)[:, None] - 0.5 * np.log(2 * np.pi * var)[:, None]
            - (x[None] - mu[:, None]) ** 2 / (2 * var[:, None]))
    logp -= logp.max(axis=0, keepdims=True)
    p = np.exp(logp)
    p /= p.sum(axis=0, keepdims=True)
    dA = (p * (kT * (x[None] - mu[:, None]) / var[:, None] - k[:, None] * (x[None] - c[:, None]))).sum(axis=0)
    A = np.concatenate([[0.0], np.cumsum(0.5 * (dA[1:] + dA[:-1]) * np.diff(x))]) * KJ_TO_KCAL
    return _zero_at_reactant(A)


def mean_force(windows, g: list[float]) -> dict:
    """窓ごとの平均力 −k(<s> − c) (= その位置での dA/ds の近似; kcal/mol/単位) と標準誤差。"""
    mu = np.array([w.samples.mean() for w in windows])
    k = np.array([w.k for w in windows])
    c = np.array([w.center for w in windows])
    se = np.array([w.samples.std() * np.sqrt(gi / max(len(w.samples), 1)) for w, gi in zip(windows, g)])
    return {"s": mu, "force": -k * (mu - c) * KJ_TO_KCAL, "se": k * se * KJ_TO_KCAL, "shift": mu - c}


def convergence(windows, edges, temperature: float, fractions=(0.25, 0.5, 0.75, 1.0)) -> dict:
    """前から f の割合だけ使った PMF と, 後ろ半分だけの PMF (平衡化が足りているかの目安)。"""
    out = {"fractions": list(fractions), "curves": [], "summary": []}
    for f in fractions:
        ws = [mlmm.Window(w.center, w.k, w.samples[:max(2, int(round(len(w.samples) * f)))]) for w in windows]
        x, p = _pmf(ws, edges, temperature)
        out["curves"].append(p)
        out["summary"].append(profile_summary(x, p))
    ws = [mlmm.Window(w.center, w.k, w.samples[len(w.samples) // 2:]) for w in windows]
    x, p = _pmf(ws, edges, temperature)
    out.update(x=x, second_half=p, second_half_summary=profile_summary(x, p))
    return out


def analyze(outdir, label: str, temperature: float = 300.0, bins: int = 60, n_boot: int = 100) -> dict:
    """全部まとめて (図は cm/analyze.py が描く)。"""
    d = load(outdir, label)
    wins = d["windows"]
    edges = common_edges(wins, bins)
    x, pmf = _pmf(wins, edges, temperature)
    tau = [autocorr_time(w.samples) for w in wins]
    g = [1 + 2 * t for t in tau]
    O = overlap_matrix(wins, edges)
    adj = np.array([O[i, i + 1] for i in range(len(wins) - 1)])
    boot = bootstrap_pmf(wins, edges, temperature, g, n_boot=n_boot) if n_boot > 0 else None
    xf = np.linspace(edges[0], edges[-1], 400)
    ui = umbrella_integration(wins, xf, temperature)
    d.update(edges=edges, x=x, pmf=pmf, summary=profile_summary(x, pmf), tau=np.array(tau), g=np.array(g),
             n_eff=np.array([len(w.samples) / gi for w, gi in zip(wins, g)]), overlap=O, overlap_adjacent=adj,
             boot=boot, ui_x=xf, ui=ui, ui_summary=profile_summary(xf, ui), mean_force=mean_force(wins, g),
             conv=convergence(wins, edges, temperature), gaps=window_gaps(wins), temperature=temperature)
    return d


__all__ = ["analyze", "autocorr_time", "bootstrap_pmf", "convergence", "load", "mean_force", "overlap_matrix",
           "umbrella_integration"]
