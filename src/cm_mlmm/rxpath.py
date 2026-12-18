"""OPES / MetaD の結果から反応経路を決め, 経路に沿った自由エネルギーを出す (+ オプションで経路に沿った US + WHAM).

経路の決め方 (determine_path):
  reactive : COLVAR から「最後に R を出てから最初に P に入るまで」の軌跡を取り出し, 平滑化して等間隔の点にする。
  string   : reactive (無ければ R と P の極小を結ぶ直線) を初期値にして, FES 上で zero-temperature string 法
             (E, Ren, Vanden-Eijnden, J. Chem. Phys. 126, 164103 (2007)) で最小自由エネルギー経路 (MFEP) にする。
             FES のサンプルされていない所には入らないように罰を置く。うまくいかなければ reactive に戻す。
  CV が 1 本なら経路はその軸 (R の極小 -> P の極小)。

経路に沿った自由エネルギー (profile_along_path):
  path CV (Branduardi et al., J. Chem. Phys. 126, 054103 (2007))
    s(x) = Δ Σ_i i e_i / Σ_i e_i,  z(x) = −(1/λ) ln Σ_i e_i,  e_i = exp(−λ |x − x_i|^2),  λ = 2.3 / Δ^2
  s は経路に沿った長さ (0 = R, L = P; CV の単位), z は経路からのずれ (単位^2)。
  F(s) = −kT ln Σ_{x: z(x) < z_tube, s(x) ∈ bin} exp(−F(x)/kT)   (FES を経路の周りの管に射影)
  経路上の点での FES の値 (補間) も出す。

経路に沿った umbrella sampling (オプション; path_umbrella / analyze_path_us):
  s に調和バイアス, z に上限の壁をかけた窓を s = 0 .. L に並べ, OPES の全原子スナップショットから始めて WHAM。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .enhanced import CVDef, basin_mask, colvar_cvs, in_box, load_run, which_basin

log = logging.getLogger(__name__)


# =========================================================================== 経路の点
def resample(pts: np.ndarray, spacing: float | None = None, n: int | None = None) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.r_[True, seg > 1e-12]]
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if len(pts) < 2 or cum[-1] <= 0:
        raise ValueError("path has zero length")
    if n is None:
        n = max(3, int(np.ceil(cum[-1] / spacing)) + 1)
    t = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(t, cum, pts[:, k]) for k in range(pts.shape[1])], axis=1)


def _smooth(pts: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or len(pts) < 3:
        return pts
    out = pts.copy()
    h = w // 2
    for i in range(1, len(pts) - 1):
        lo, hi = max(0, i - h), min(len(pts), i + h + 1)
        out[i] = pts[lo:hi].mean(axis=0)
    return out


def _trim_ends(raw: np.ndarray, head: np.ndarray, tail: np.ndarray) -> np.ndarray:
    """軌跡の両端の「行き過ぎ」を切る: head (R の平均) に最も近い点より前と, tail (P の平均) に最も近い点より後。

    P に入った瞬間に basin の奥まで行き過ぎた軌跡に P の平均を足すと, 経路が折り返して (ヘアピン)
    s が経路の両側で同じ値になる (2026-12-13 の水の経路 US が壊れた原因の一つ)。
    """
    raw = np.asarray(raw, dtype=float)
    if len(raw) < 2:
        return raw
    (i0, p0), (i1, p1) = _nearest_on_polyline(raw, head), _nearest_on_polyline(raw, tail)
    if (i1, np.linalg.norm(p1 - raw[i1])) <= (i0, np.linalg.norm(p0 - raw[i0])):
        return raw
    # 折れ線上で head / tail に最も近い点 (線分の途中もありうる: COLVAR の 1 フレームで TS を越えた場合など)
    return np.vstack([p0, raw[i0 + 1:i1 + 1], p1])


def _nearest_on_polyline(pts: np.ndarray, x: np.ndarray) -> tuple[int, np.ndarray]:
    """折れ線 pts 上で x に最も近い点: (線分の始点の番号 i, 点) (点は pts[i] と pts[i+1] の間)。"""
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t = np.clip(((x - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    q = a + t[:, None] * ab
    i = int(np.argmin(np.linalg.norm(q - x, axis=1)))
    return i, q[i]


def erase_loops(pts: np.ndarray, spacing: float, r_factor: float = 2.5, max_iter: int = 10) -> np.ndarray:
    """等間隔にした経路から輪 (ループ) と後戻りを消す (loop-erased walk)。

    経路の番号が離れた (|i − j| > r/spacing + 1) 2 点が r = r_factor × spacing より近ければ, その間を捨てて
    前の点につなぐ。最初と最後の点 (R と P の代表点) は残す。輪が残っていると経路の点が狭い所に
    固まり, s が少し動くだけで大きく変わる (バイアスの力が非常に大きくなる)。
    """
    r = r_factor * spacing
    P = resample(pts, spacing)
    for _ in range(max_iter):
        m = int(np.ceil(r / spacing)) + 1
        K = [P[0]]
        for p in P[1:-1]:
            if len(K) > m:
                d = np.linalg.norm(np.asarray(K[:len(K) - m]) - p, axis=1)
                hit = np.where(d < r)[0]
                if len(hit):
                    K = K[:hit[0] + 1]
                    continue
            K.append(p)
        tail = P[-1]
        d = np.linalg.norm(np.asarray(K) - tail, axis=1)
        hit = np.where(d < r)[0]
        if len(hit) and hit[0] > 0:
            K = K[:hit[0]]
        K.append(tail)
        P = resample(np.asarray(K), spacing)
        if not close_pairs(P, spacing, r_factor):
            break
    return P


def close_pairs(nodes: np.ndarray, spacing: float, r_factor: float = 2.5) -> list[tuple[int, int, float]]:
    """番号が離れているのに近い経路の点の組 (i, j, 距離)。"""
    r = r_factor * spacing
    m = int(np.ceil(r / spacing)) + 1
    D = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
    i, j = np.where(np.triu(D < r, k=m + 1))
    return [(int(a), int(b), float(D[a, b])) for a, b in zip(i, j)]


def path_grad_s(x: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """path CV s の CV 空間での勾配 ∂s/∂x (M, ncv)。∂s/∂x = −2λ Σ_i w_i (iΔ − s)(x − x_i), w_i = e_i / Σ e_j。"""
    lam, delta = path_lambda(nodes)
    x = np.atleast_2d(x)
    diff = x[:, None, :] - nodes[None, :, :]
    d2 = (diff ** 2).sum(axis=2)
    e = np.exp(-lam * d2 - (-lam * d2).max(axis=1, keepdims=True))
    w = e / e.sum(axis=1, keepdims=True)
    idx = np.arange(len(nodes)) * delta
    s = (w * idx).sum(axis=1)
    return -2.0 * lam * ((w * (idx[None, :] - s[:, None]))[:, :, None] * diff).sum(axis=1)


def check_path(nodes: np.ndarray, z_tube: float, max_grad: float = 10.0, n_per_node: int = 400,
               seed: int = 0) -> dict:
    """経路に沿った US に使えるかを調べる。

    z < z_tube の管の中で path CV s の勾配 |∂s/∂x| を調べる (経路上では ~1)。経路が輪や折り返しを含むと,
    管の中に s が急に変わる所 (崖) ができ, s の調和バイアス k (s − s0) ∂s/∂x の力が非常に大きくなる
    (2026-12-13 の水の経路 US では |∂s/∂x| ~ 70, 力 ~ 2 万 kJ/mol/Å で ML 領域が壊れた)。
    Returns: {"ok", "max_grad", "p99_grad", "at", "close_pairs", ...}
    """
    nodes = np.asarray(nodes, dtype=float)
    lam, delta = path_lambda(nodes)
    rng = np.random.default_rng(seed)
    n_dim = nodes.shape[1]
    rad = 1.2 * np.sqrt(z_tube)
    v = rng.normal(size=(len(nodes), n_per_node, n_dim))
    v *= (rad * rng.random((len(nodes), n_per_node, 1)) ** (1.0 / n_dim)) / np.linalg.norm(v, axis=2, keepdims=True)
    pts = (nodes[:, None, :] + v).reshape(-1, n_dim)
    _, z = path_s_z(pts, nodes)
    pts = pts[z <= z_tube]
    g = np.linalg.norm(path_grad_s(pts, nodes), axis=1) if len(pts) else np.zeros(1)
    k = int(np.argmax(g))
    cp = close_pairs(nodes, delta)
    out = {"max_grad": float(g.max()), "p99_grad": float(np.percentile(g, 99)), "at": pts[k].tolist() if len(pts)
           else None, "z_tube": z_tube, "max_grad_allowed": max_grad, "close_pairs": cp[:10],
           "n_close_pairs": len(cp)}
    out["ok"] = bool((max_grad <= 0 or out["max_grad"] <= max_grad) and not cp)
    return out


def sanitize_path(nodes: np.ndarray, spacing: float, z_tube: float, max_grad: float = 10.0,
                  smooth_steps: tuple[int, ...] = (1, 3, 5, 7, 9, 11)) -> tuple[np.ndarray, dict]:
    """輪と後戻りを消し (erase_loops), 管の中の s の勾配が max_grad 以下になるまで平滑化を強める。

    平滑化は等間隔の点の移動平均 (両端は固定; 窓の点の数を smooth_steps の順に増やす)。
    Returns: (nodes, report) report = check_path(...) + {"smooth", "changed"}。
    """
    nodes = np.asarray(nodes, dtype=float)
    base = erase_loops(nodes, spacing)
    rep, Q = {}, base
    for w in smooth_steps:
        Q = resample(_smooth(base, w), spacing) if w > 1 else base
        rep = check_path(Q, z_tube, max_grad)
        rep["smooth"] = w
        if rep["ok"]:
            break
    rep["changed"] = bool(len(Q) != len(nodes) or not np.allclose(Q, nodes, atol=1e-6))
    return Q, rep


def reactive_path(run_dir, spacing: float = 0.1, smooth: int = 5, n_avg: int = 20) -> dict | None:
    """COLVAR から反応した軌跡 (最後に R を出てから最初に P に入るまで) を取り出す。P に届いていなければ None。"""
    meta, _, cds = load_run(run_dir)
    names = [cd.name for cd in cds]
    a, b = (meta.get("path") or ["R", "P"])[:2]
    basins = meta.get("basins") or {}
    t, X, _ = colvar_cvs(run_dir)
    if not len(X) or a not in basins or b not in basins:
        return None
    inA = np.array([in_box(dict(zip(names, x)), basins[a]) for x in X])
    inB = np.array([in_box(dict(zip(names, x)), basins[b]) for x in X])
    if not inB.any():
        return None
    ip = int(np.argmax(inB))
    ra = np.where(inA[:ip])[0]
    ir = int(ra[-1]) if len(ra) else 0
    head = X[ra[-n_avg:]].mean(axis=0) if len(ra) else X[0]
    tail = X[np.where(inB)[0][:n_avg]].mean(axis=0)
    mid = _trim_ends(_smooth(X[ir:ip + 1], smooth), head, tail)
    pts = np.vstack([head, mid, tail])
    if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 2 * spacing:
        log.warning("reactive path is too short (R and P overlap?)")
        return None
    return {"nodes": resample(pts, spacing), "names": names, "source": "reactive",
            "t_exit_R_ps": float(t[ir]), "t_enter_P_ps": float(t[ip]), "raw": X[ir:ip + 1]}


def _basin_min(F, axes, mask) -> np.ndarray | None:
    ok = mask & np.isfinite(F)
    if not ok.any():
        return None
    idx = np.unravel_index(np.argmin(np.where(ok, F, np.inf)), F.shape)
    return np.array([ax[i] for ax, i in zip(axes, idx)])


def _box_center(box: dict, names: list[str], axes) -> np.ndarray:
    return np.array([np.mean(box[n]) if n in box else 0.5 * (ax[0] + ax[-1]) for n, ax in zip(names, axes)])


# =========================================================================== string 法 (MFEP)
def string_mfep(F, axes, init: np.ndarray, n_iter: int = 5000, tol: float = 1e-4, smooth_sigma: float = 1.0,
                penalty: float = 5.0, kappa: float = 0.02) -> tuple[np.ndarray, dict]:
    """FES (kcal/mol, 配列は CV の順) 上の zero-temperature string 法。両端も動かす (極小に落ちる)。

    サンプルされていない格子点 (F = inf) は「サンプルされた最大値 + penalty」にして入らないようにする。
    kappa: 1 回に動かす量 (経路の点の間隔に対する割合) の上限。
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(F)
    Fw = np.where(ok, F, np.nanmax(np.where(ok, F, np.nan)) + penalty)
    if smooth_sigma > 0:
        Fw = gaussian_filter(Fw, smooth_sigma, mode="nearest")
    grads = np.gradient(Fw, *axes)
    grads = grads if isinstance(grads, (list, tuple)) else [grads]
    gi = [RegularGridInterpolator(tuple(axes), g, bounds_error=False, fill_value=0.0) for g in grads]
    lo = np.array([ax[0] for ax in axes])
    hi = np.array([ax[-1] for ax in axes])
    x = np.clip(np.asarray(init, dtype=float), lo, hi)
    n = len(x)
    seg0 = np.linalg.norm(np.diff(x, axis=0), axis=1).mean()
    it, move = 0, np.inf
    for it in range(1, n_iter + 1):
        g = np.stack([f(x) for f in gi], axis=1)
        gmax = float(np.abs(g).max()) or 1.0
        dt = kappa * seg0 / gmax
        x_new = resample(np.clip(x - dt * g, lo, hi), n=n)
        move = float(np.abs(x_new - x).max())
        x = x_new
        seg0 = np.linalg.norm(np.diff(x, axis=0), axis=1).mean()
        if it > 50 and move < tol * max(seg0, 1e-9):
            break
    interp = RegularGridInterpolator(tuple(axes), np.where(ok, F, np.inf), bounds_error=False, fill_value=np.inf,
                                     method="nearest")
    f_nodes = interp(x)
    return x, {"iterations": it, "last_move": move, "n_unsampled_nodes": int((~np.isfinite(f_nodes)).sum())}


# =========================================================================== path CV
def path_lambda(nodes: np.ndarray) -> tuple[float, float]:
    delta = float(np.mean(np.linalg.norm(np.diff(nodes, axis=0), axis=1)))
    return 2.3 / delta ** 2, delta


def path_s_z(x: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """点 x (M, ncv) の path CV (s, z) (OpenMM の式と同じ定義)。"""
    lam, delta = path_lambda(nodes)
    x = np.atleast_2d(x)
    d2 = ((x[:, None, :] - nodes[None, :, :]) ** 2).sum(axis=2)
    m = (-lam * d2).max(axis=1, keepdims=True)
    e = np.exp(-lam * d2 - m)
    se = e.sum(axis=1)
    s = delta * (e * np.arange(len(nodes))[None, :]).sum(axis=1) / se
    z = -(np.log(se) + m[:, 0]) / lam
    return s, z


def fes_at(F, axes, pts: np.ndarray) -> np.ndarray:
    """FES を点で補間 (線形; サンプルされていない所に掛かれば inf)。"""
    from scipy.interpolate import RegularGridInterpolator

    ok = np.isfinite(F)
    f = RegularGridInterpolator(tuple(axes), np.where(ok, F, 1e6), bounds_error=False, fill_value=1e6)(pts)
    return np.where(f > 1e5, np.inf, f)


def profile_along_path(F, axes, nodes: np.ndarray, kT_kcal: float, z_tube: float) -> dict:
    """FES を経路の周りの管 (z < z_tube) に射影した F(s) と, 経路の点での FES の値。"""
    grids = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=1)
    f = F.ravel()
    ok = np.isfinite(f)
    s, z = path_s_z(pts[ok], nodes)
    f = f[ok]
    lam, delta = path_lambda(nodes)
    L = delta * (len(nodes) - 1)
    edges = np.arange(-0.5 * delta, L + delta, delta)
    centers = 0.5 * (edges[1:] + edges[:-1])
    tube = z < z_tube
    Ft = np.full(len(centers), np.inf)
    for k in range(len(centers)):
        m = tube & (s >= edges[k]) & (s < edges[k + 1])
        if m.any():
            fm = f[m].min()
            Ft[k] = fm - kT_kcal * np.log(np.exp(-(f[m] - fm) / kT_kcal).sum())
    Fn = fes_at(F, axes, nodes)
    return {"s": centers, "F_tube": _zero_at_reactant(Ft), "s_nodes": delta * np.arange(len(nodes)),
            "F_nodes": _zero_at_reactant(Fn), "z_tube": z_tube}


def _zero_at_reactant(F: np.ndarray) -> np.ndarray:
    """R 側 (前から 1/3) の極小を 0 にする (ΔG‡ を図から直接読めるように)。"""
    fin = np.isfinite(F)
    if not fin.any():
        return F
    head = F[: max(1, len(F) // 3)]
    ref = np.min(head[np.isfinite(head)]) if np.isfinite(head).any() else F[fin].min()
    return F - ref


def profile_summary(s: np.ndarray, F: np.ndarray) -> dict:
    """R (s の小さい端の極小) から TS (最大) と P (大きい端の極小) を読む。P 側が無ければ TS までだけ。"""
    ok = np.isfinite(F)
    if ok.sum() < 3:
        return {}
    s, F = s[ok], F[ok]
    third = max(1, len(F) // 3)
    i_r = int(np.argmin(F[:third]))
    i_p = len(F) - third + int(np.argmin(F[-third:]))
    i_ts = i_r + int(np.argmax(F[i_r:i_p + 1]))
    out = {"s_reactant": float(s[i_r]), "s_ts": float(s[i_ts]), "s_product": float(s[i_p]),
           "dG_barrier_kcal": float(F[i_ts] - F[i_r]), "dG_reaction_kcal": float(F[i_p] - F[i_r])}
    if i_ts >= i_p - 1:  # 最大が端 = P 側の谷が見えていない
        out["dG_reaction_kcal"] = None
        out["note"] = "product basin not resolved along the path (barrier is a lower bound)"
    return out


# =========================================================================== 経路を決める
def determine_path(res: dict, method: str = "string", spacing: float = 0.1, smooth: int = 5, z_check: float = 0.15,
                   max_grad: float = 10.0) -> dict:
    """res = enhanced.reweighted_fes(...)。Returns: {"nodes", "names", "source", "path_check", ...}

    2 次元以上の経路は最後に sanitize_path で輪・後戻りを消し, 経路の周りの管 (z < z_check) の中の
    |∂s/∂x| が max_grad 以下になるまで平滑化する (結果は "path_check")。
    """
    meta, F, axes, cds = res["meta"], res["F"], res["axes"], res["cvdefs"]
    names = [cd.name for cd in cds]
    basins = meta.get("basins") or {}
    a, b = (meta.get("path") or ["R", "P"])[:2]
    ma, mb = (basin_mask(axes, basins[k], names) if k in basins else np.zeros(F.shape, bool) for k in (a, b))
    xa, xb = _basin_min(F, axes, ma), _basin_min(F, axes, mb)
    reached = xb is not None
    if len(cds) == 1:
        x0 = xa if xa is not None else _box_center(basins.get(a, {}), names, axes)
        x1 = xb if xb is not None else _box_center(basins.get(b, {}), names, axes)
        return {"nodes": resample(np.vstack([x0, x1]), spacing), "names": names, "source": "axis",
                "product_sampled": reached}
    rp = reactive_path(res["run_dir"], spacing=spacing, smooth=smooth)
    if rp is not None:
        init, src = rp["nodes"], "reactive"
    else:
        x0 = xa if xa is not None else _box_center(basins.get(a, {}), names, axes)
        x1 = xb if xb is not None else _box_center(basins.get(b, {}), names, axes)
        init, src = resample(np.vstack([x0, x1]), spacing), "straight"
        log.warning("no reactive trajectory (P %s): starting from a straight line R -> P",
                    "never reached" if not reached else "reached only in the FES")
    out = {"names": names, "product_sampled": reached, "init_source": src}
    if rp is not None:
        out.update({k: rp[k] for k in ("t_exit_R_ps", "t_enter_P_ps")}, raw=rp["raw"].tolist())
    if method == "string" and xa is not None and reached:
        nodes, info = string_mfep(F, axes, init)
        nodes = resample(nodes, spacing)
        sa = in_box(dict(zip(names, nodes[0])), basins[a])
        sb = in_box(dict(zip(names, nodes[-1])), basins[b])
        if info["n_unsampled_nodes"] == 0 and sa and sb:
            out.update(nodes=nodes, source=f"string (from {src})", string=info)
            return _finish_path(out, spacing, z_check, max_grad)
        log.warning("string method did not give a usable path (%s; ends in R/P: %s/%s): using the %s path",
                    info, sa, sb, src)
        out["string_failed"] = info
    elif method == "string":
        log.warning("string method needs both basins sampled in the FES: using the %s path", src)
    out.update(nodes=init, source=src)
    return _finish_path(out, spacing, z_check, max_grad)


def _finish_path(out: dict, spacing: float, z_check: float, max_grad: float) -> dict:
    nodes, rep = sanitize_path(np.asarray(out["nodes"]), spacing, z_check, max_grad)
    out["path_check"] = rep
    if rep["changed"]:
        out["nodes_unsanitized"] = np.asarray(out["nodes"]).tolist()
        out["nodes"] = nodes
    msg = ("path check: max |ds/dx| %.1f in the tube z < %.2f (allowed %.1f), %d close non-adjacent nodes, "
           "smoothing %d point(s)%s")
    args = (rep["max_grad"], z_check, max_grad, rep["n_close_pairs"], rep["smooth"],
            "; loops/overshoots removed" if rep["changed"] else "")
    if rep["ok"]:
        log.info(msg, *args)
    else:
        log.warning(msg + ": NOT usable for path US (the bias force would be huge where s jumps)", *args)
    return out


# =========================================================================== 図
def plot_path(res: dict, path: dict, prof: dict, summ: dict, out, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cds, F, axes = res["cvdefs"], res["F"], res["axes"]
    nodes = np.asarray(path["nodes"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    lab = lambda cd: f"{cd.name} ({cd.unit_label})" if cd.unit_label else cd.name  # noqa: E731
    if F.ndim == 2:
        fin = np.isfinite(F)
        top = float(min(40.0, max(4.0, 2 * np.ceil(np.nanmax(np.where(fin, F, np.nan)) / 2)))) if fin.any() else 40
        Fp = np.where(fin, np.minimum(F, top), np.nan).T
        cf = a1.contourf(axes[0], axes[1], Fp, levels=np.arange(0, top + 1e-9, 1.0 if top <= 12 else 2.0),
                         cmap="Blues_r")
        fig.colorbar(cf, ax=a1, label="ΔG (kcal/mol)")
        for k, box in (res["meta"].get("basins") or {}).items():
            (x0, x1), (y0, y1) = (box.get(cds[0].name, (axes[0][0], axes[0][-1])),
                                  box.get(cds[1].name, (axes[1][0], axes[1][-1])))
            a1.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="0.2", lw=0.8, ls="--")
            a1.text(x0, y1, f" {k}", va="top", fontsize=9)
        if path.get("raw"):
            raw = np.asarray(path["raw"])
            a1.plot(raw[:, 0], raw[:, 1], color="#e67e22", lw=0.8, alpha=0.7, label="reactive trajectory")
        a1.plot(nodes[:, 0], nodes[:, 1], "-o", color="#111", ms=2.5, lw=1.5, label=f"path ({path['source']})")
        if summ.get("s_ts") is not None:
            k = int(np.argmin(np.abs(prof["s_nodes"] - summ["s_ts"])))
            a1.plot(*nodes[k, :2], "x", color="#c0392b", ms=10, mew=2)
        a1.set_xlabel(lab(cds[0]))
        a1.set_ylabel(lab(cds[1]))
        a1.legend(frameon=False, fontsize=8, loc="best")
    else:
        a1.plot(axes[0], F.ravel() if F.ndim == 1 else np.nanmin(F, axis=tuple(range(1, F.ndim))), lw=2)
        a1.set_xlabel(lab(cds[0]))
        a1.set_ylabel("ΔG (kcal/mol)")
    a1.set_title(f"FES ({res['method'].upper()})", loc="left")
    a2.plot(prof["s"], prof["F_tube"], lw=2, color="#2a6fdb", label=f"FES projected on the path (z < {prof['z_tube']:g})")
    a2.plot(prof["s_nodes"], prof["F_nodes"], lw=1.2, ls="--", color="0.35", label="FES at the path nodes")
    if summ.get("dG_barrier_kcal") is not None:
        a2.axvline(summ["s_ts"], color="0.6", lw=0.8, ls=":")
        t = f"ΔG‡ {summ['dG_barrier_kcal']:.1f}"
        if summ.get("dG_reaction_kcal") is not None:
            t += f", ΔG {summ['dG_reaction_kcal']:.1f}"
        a2.set_title(t + " kcal/mol", loc="left")
    a2.set_xlabel("s along the path (R = 0)")
    a2.set_ylabel("ΔG (kcal/mol)")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# =========================================================================== 全原子の開始構造
def pick_seeds(frames, nodes: np.ndarray, z_max: float, ds_max: float) -> dict:
    """OPES 中に取っておいた全原子の座標 (frames) から, 経路の各点に最も近いものを選ぶ。"""
    if not frames:
        return {}
    fx = np.array([f[1] for f in frames])
    fs, fz = path_s_z(fx, nodes)
    lam, delta = path_lambda(nodes)
    out = {}
    for i in range(len(nodes)):
        ok = np.where(fz <= z_max)[0]
        if not len(ok):
            continue
        j = ok[np.argmin(np.abs(fs[ok] - i * delta))]
        if abs(fs[j] - i * delta) <= ds_max:
            out[i] = j
    return out


def save_seeds(path: Path, frames, picks: dict, signature: str) -> None:
    if not picks:
        return
    idx = sorted(picks)
    pos = np.stack([frames[picks[i]][2] for i in idx]).astype(np.float32)
    boxes = [frames[picks[i]][3] for i in idx]
    np.savez_compressed(path, node=np.array(idx), positions=pos, t_ps=np.array([frames[picks[i]][0] for i in idx]),
                        cvs=np.stack([frames[picks[i]][1] for i in idx]),
                        box=np.stack(boxes) if boxes[0] is not None else np.zeros((0, 3, 3)),
                        signature=np.array(signature))


def load_seeds(path: Path, signature: str, nodes: np.ndarray | None = None, z_max: float = 0.2,
               ds_max: float = 0.2) -> dict:
    """{経路の点の番号: (座標 nm, box nm or None)}。系 (原子の並び) が違えば空。

    nodes を渡すと, 保存した CV の値からその経路の点に割り当て直す (経路を作り直したとき: 保存時の点の
    番号は古い経路のもの)。各点に s が最も近く, z <= z_max, |s − 点の s| <= ds_max のスナップショット。
    """
    if not Path(path).exists():
        return {}
    z = np.load(path)
    if str(z["signature"]) != signature:
        log.warning("%s was saved for a different system (atom order differs): not used", path)
        return {}
    box = z["box"] if len(z["box"]) else None
    state = [(z["positions"][k], None if box is None else box[k]) for k in range(len(z["node"]))]
    if nodes is None:
        return {int(n): state[k] for k, n in enumerate(z["node"])}
    frames = [(0.0, cv, None, None) for cv in z["cvs"]]
    picks = pick_seeds(frames, np.asarray(nodes, dtype=float), z_max=z_max, ds_max=ds_max)
    return {i: state[j] for i, j in picks.items()}


def system_signature(sysobj) -> str:
    import hashlib

    els = "".join((a.element.symbol if a.element is not None else "X") for a in sysobj.topology.atoms())
    return f"{sysobj.topology.getNumAtoms()}:{hashlib.sha1(els.encode()).hexdigest()[:12]}"


# =========================================================================== 経路に沿った US (オプション)
def _tables(cvdefs: list[CVDef], nodes: np.ndarray, spacing: float = 0.02, margin: float = 0.3,
            max_points: float = 4e6) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """s(x), z(x) を CV 空間の格子で計算する (numpy; 経路から遠くても数値的に安定)。配列は CV0 が最速の順。"""
    n_dim = len(cvdefs)
    per = int(max_points ** (1.0 / n_dim))
    axes = []
    for cd in cvdefs:
        lo, hi = cd.lo - margin, cd.hi + margin
        axes.append(np.linspace(lo, hi, max(8, min(per, int(np.ceil((hi - lo) / spacing)) + 1))))
    grids = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=1)
    S, Z = np.empty(len(pts)), np.empty(len(pts))
    for k in range(0, len(pts), 20000):
        S[k:k + 20000], Z[k:k + 20000] = path_s_z(pts[k:k + 20000], nodes)
    shape = [len(a) for a in axes]
    # OpenMM の表は x が最速: (i, j, k) -> i + nx*j + nx*ny*k  = Fortran 順
    return axes, S.reshape(shape).ravel(order="F"), Z.reshape(shape).ravel(order="F")


def _table_function(axes, values):
    import openmm as mm

    lim = [(float(a[0]), float(a[-1])) for a in axes]
    n = [len(a) for a in axes]
    v = [float(x) for x in values]
    if len(axes) == 1:
        return mm.Continuous1DFunction(v, *lim[0])
    if len(axes) == 2:
        return mm.Continuous2DFunction(n[0], n[1], v, *lim[0], *lim[1])
    return mm.Continuous3DFunction(n[0], n[1], n[2], v, *lim[0], *lim[1], *lim[2])


def _path_cv_force(cvdefs: list[CVDef], periodic: bool, axes, values, expr: str, fname: str):
    """CustomCVForce: CV (c0, c1, ...) の表の関数 fname(表示単位の CV) を使う式 expr。"""
    import openmm as mm

    f = mm.CustomCVForce(expr)
    for k, cd in enumerate(cvdefs):
        f.addCollectiveVariable(f"c{k}", cd.openmm_force(periodic))
    f.addTabulatedFunction(fname, _table_function(axes, values))
    return f


def add_path_cv(sysobj, name: str, cvdefs: list[CVDef], nodes: np.ndarray, zmax: float, kz: float) -> None:
    """path CV s の調和バイアス (名前 name; sysobj.set_bias で中心と k を変える) と z の上限の壁を足す。

    s(x), z(x) は numpy で CV 空間の格子に計算し, スプラインの表 (Continuous1D/2D/3DFunction) にする。
    式 (Σ exp(−λ d_i^2)) をそのまま OpenMM に書くと, 経路から離れた構造で exp が 0 になって力が消え,
    数値的に安定な形 (最小値を引く) にすると Lepton の式が点の数の 2 乗で膨らむため。
    Simulation を作った後でも呼べる (Context を作り直す)。壁: 0.5 kz (z − zmax)^2 (z > zmax)。
    """
    lam, delta = path_lambda(nodes)
    axes, S, Z = _tables(cvdefs, nodes)
    args = ",".join(f"{cd.scale:g}*c{k}" for k, cd in enumerate(cvdefs))
    fs = _path_cv_force(cvdefs, sysobj.periodic, axes, S, f"S_{name}({args})", f"S_{name}")
    sysobj.add_cv_bias(name, cv_force=fs, k_kj_per_A2=0.0, scale=1.0)
    w = _path_cv_force(cvdefs, sysobj.periodic, axes, Z,
                       f"0.5*kz_{name}*step(z-{zmax:.6g})*(z-{zmax:.6g})^2; z=Z_{name}({args})", f"Z_{name}")
    w.addGlobalParameter(f"kz_{name}", kz)
    sysobj.system.addForce(w)
    if sysobj._sim is not None:
        sysobj._sim.context.reinitialize(preserveState=True)
    log.info("[%s] path CV: %d nodes, Δ %.3f, λ %.1f, length %.2f; z wall at %.3f (kz %.0f); table %s",
             name, len(nodes), delta, lam, delta * (len(nodes) - 1), zmax, kz, "x".join(str(len(a)) for a in axes))


def path_umbrella(sysobj, cvdefs: list[CVDef], bias_names: list[str], nodes: np.ndarray, outdir, seeds: dict,
                  k: float, ds: float, equil_ps: float, prod_ps: float, dt_fs: float, sample_every: int,
                  snapshot_every: int, zmax: float, kz: float, label: str = "path", on_window=None,
                  source: str = "", min_iters: int = 300, basins: dict | None = None, end_windows: int = 0,
                  end_force: float = 12.0, fill_k_factor: float = 0.0, fill_max: int = 6,
                  max_grad: float = 10.0, guard=None) -> Path:
    """経路に沿った umbrella sampling (窓は s = 0 .. L を ds 間隔)。seeds があれば各窓をそれに最も近い
    経路の点の全原子座標から始める (無ければ前の窓の最終構造から)。

    計算量を抑える仕組み:
      end_windows: 窓の平均 (元の CV) が経路の終点の basin に入っていて, しかも進む向きの下り坂の平均力
        k (<s> − 中心) が end_force (kJ/mol/単位) 未満 (= 谷の底に着いた) の窓がこの数だけ続いたら, 残りの窓を
        飛ばす (谷の底より奥は ΔG‡ にも ΔG にも効かない; 0 で最後まで)。
      fill_k_factor: 窓を並べ終えたあと, 隣り合う窓のサンプルが重ならない区間 (TS 付近で窓が坂を落ちたとき)
        にだけ k × fill_k_factor の窓を足す (近い方の窓の最終構造から; 最大 fill_max 個; 0 で足さない)。

    安全のため:
      max_grad: 始める前に check_path で経路を調べ, 管 (z < 1.5 zmax) の中の |∂s/∂x| が max_grad を超えるか,
        番号の離れた点が近ければ (輪・折り返し) ValueError で止める (0 で調べない)。
      guard: mlmm.WindowGuard の設定 (壊れた窓をやり直す / 捨てる; mlmm.umbrella_sampling を参照)。
    """
    from . import mlmm

    outdir = Path(outdir)
    nodes = np.asarray(nodes, dtype=float)
    if max_grad > 0:
        rep = check_path(nodes, 1.5 * zmax, max_grad)
        if not rep["ok"]:
            raise ValueError(
                f"[{label}] the path is not usable for path US: max |ds/dx| {rep['max_grad']:.1f} in the tube "
                f"z < {1.5 * zmax:.2f} (allowed {max_grad:.1f}) at {np.round(rep['at'], 2).tolist()}, "
                f"{rep['n_close_pairs']} close non-adjacent nodes. Rebuild the path (cm/explore_cm.py "
                f"--analyze-only with this version) or pass --path-max-grad 0 to run anyway")
        log.info("[%s] path check: max |ds/dx| %.1f in the tube (allowed %.1f)", label, rep["max_grad"], max_grad)
    name = f"{label}_s"
    add_path_cv(sysobj, name, cvdefs, nodes, zmax=zmax, kz=kz)
    for b in bias_names:
        sysobj.set_bias(b, sysobj.cv_value(b), 0.0)
    lam, delta = path_lambda(nodes)
    L = delta * (len(nodes) - 1)
    centers = list(np.round(np.arange(0.0, L + 1e-9, ds), 4))
    if centers[-1] < L - 1e-6:
        centers.append(round(L, 4))
    starts = [None] * len(centers)
    if seeds:
        have = np.array(sorted(seeds))
        for w, c in enumerate(centers):
            i = int(have[np.argmin(np.abs(have * delta - c))])
            if abs(i * delta - c) <= max(2 * ds, 0.15):
                starts[w] = seeds[i]
    order = list(range(len(centers)))
    if starts[0] is None and sysobj.cv_value(name) > L / 2:  # 開始構造が無く今 P 側: P から R へ
        order = order[::-1]
    info = {"label": label, "names": [cd.name for cd in cvdefs], "nodes": nodes.tolist(), "lambda": lam,
            "delta": delta, "length": L, "source": source, "zmax": zmax, "kz": kz, "k": k, "ds": ds,
            "n_seeded": int(sum(x is not None for x in starts)), "order": "P->R" if order[0] else "R->P",
            "bias_names": bias_names, "cvdefs": [cd.spec for cd in cvdefs]}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{label}_path.json").write_text(json.dumps(info, indent=1))
    if starts[order[0]] is None:
        _steer_onto_path(sysobj, name, cvdefs, bias_names, nodes, centers[order[0]], k, kz, zmax, min_iters)
    log.info("[%s] umbrella sampling along the path: %d windows (s 0 -> %.2f), %d from OPES snapshots, %s",
             label, len(centers), L, info["n_seeded"], info["order"])
    names = info["names"]
    stop, target = None, ""
    if basins and end_windows > 0:
        target = which_basin(dict(zip(names, nodes[-1] if order[0] == 0 else nodes[0])), basins)
    if target:
        run_in, sign = [0], (1.0 if order[0] == 0 else -1.0)

        def stop(w, win, extra):
            inside = extra is not None and len(extra) and in_box(dict(zip(names, extra.mean(axis=0))), basins[target])
            downhill = sign * win.k * (float(win.samples.mean()) - win.center)  # > 0: まだ進む向きに下っている
            run_in[0] = run_in[0] + 1 if inside and downhill < end_force else 0
            if run_in[0] >= end_windows:
                log.info("[%s] %d windows in a row at the bottom of basin %s (mean force < %.0f): skipping the "
                         "remaining windows", label, end_windows, target, end_force)
                return True
            return False

    kw = dict(equil_ps=equil_ps, prod_ps=prod_ps, dt_fs=dt_fs, sample_every=sample_every,
              snapshot_every=snapshot_every, outdir=outdir, label=label, extra_cvs=list(bias_names),
              on_window=on_window, keep_states=fill_k_factor > 0, guard=guard)
    done = mlmm.umbrella_sampling(sysobj, name, [centers[i] for i in order], k_kj_per_A2=k,
                                  seeds=[starts[i] for i in order], stop=stop, **kw)
    if fill_k_factor > 0 and fill_max > 0:
        fill = fill_centers(done, ds, fill_max)
        if fill:
            log.info("[%s] samples of neighbouring windows do not overlap: %d more windows at s %s with k %.0f",
                     label, len(fill), ", ".join(f"{c:.3f}" for c, _ in fill), k * fill_k_factor)
            more = mlmm.umbrella_sampling(sysobj, name, [c for c, _ in fill], k_kj_per_A2=k * fill_k_factor,
                                          seeds=[st for _, st in fill], prior=done, out_tag=f"{label}_fill", **kw)
            done = done + more
        left = window_gaps(done)
        if left:
            log.warning("[%s] still no overlap between windows at s %s: the PMF is not connected there", label,
                        ", ".join(f"{a:.2f}–{b:.2f}" for a, b in left))
    info["n_windows_run"] = len(done)
    (outdir / f"{label}_path.json").write_text(json.dumps(info, indent=1))
    sysobj.set_bias(name, sysobj.cv_value(name), 0.0)
    sysobj._sim.context.setParameter(f"kz_{name}", 0.0)
    return outdir / f"{label}_path.json"


def window_gaps(windows, q: float = 0.01, min_width: float = 0.005) -> list[tuple[float, float]]:
    """どの窓のサンプルにも覆われていない s の区間 (窓ごとの [q, 1 − q] 分位の区間の和の穴)。

    窓の中心ではなくサンプルで見るので, 坂を落ちて中心からずれた窓があっても正しく判定する。
    穴の両側は WHAM でつながらない (相対的な高さが決まらない)。
    """
    iv = sorted((float(np.quantile(w.samples, q)), float(np.quantile(w.samples, 1 - q)))
                for w in windows if len(w.samples) >= 5)
    out = []
    if not iv:
        return out
    hi = iv[0][1]
    for lo, h in iv[1:]:
        if lo - hi > min_width:
            out.append((hi, lo))
        hi = max(hi, h)
    return out


def fill_centers(windows, ds: float, max_n: int) -> list[tuple[float, object]]:
    """重ならない区間に置く窓の中心と開始構造 (サンプルの平均が中心に最も近い窓の最終構造)。広い区間から。"""
    gaps = sorted(window_gaps(windows), key=lambda g: g[0] - g[1])
    out = []
    for lo, hi in gaps:
        n = max(1, int(np.ceil((hi - lo) / (0.5 * ds))))
        for c in np.linspace(lo, hi, n + 2)[1:-1]:
            if len(out) >= max_n:
                break
            near = min((w for w in windows if w.state is not None), key=lambda w: abs(w.samples.mean() - c),
                       default=None)
            out.append((round(float(c), 4), near.state if near is not None else None))
    return sorted(out, key=lambda x: x[0])


def _path_z_now(sysobj, bias_names, nodes) -> float:
    x = np.array([[sysobj.cv_value(b) for b in bias_names]])
    return float(path_s_z(x, nodes)[1][0])


def _steer_onto_path(sysobj, name, cvdefs, bias_names, nodes, s_target, k, kz, zmax, min_iters) -> None:
    """開始構造が無いとき: 経路から離れた構造にいきなり強いバイアスをかけると壊れるので,
    z の壁を切った状態で s を少しずつ最初の窓の中心へ運び (最小化), それから z の壁を段階的に強める。"""
    from . import mlmm

    ctx = sysobj._sim.context
    log.info("[%s] no snapshot for the first window: steering onto the path (s %.2f -> %.2f, z %.3f)", name,
             sysobj.cv_value(name), s_target, _path_z_now(sysobj, bias_names, nodes))
    ctx.setParameter(f"kz_{name}", 0.0)
    mlmm.steer(sysobj, name, s_target, step_A=0.1, k_kj_per_A2=k, min_iters=min_iters)
    for f in (0.01, 0.1, 1.0):
        ctx.setParameter(f"kz_{name}", kz * f)
        mlmm.minimize_energy(sysobj, min_iters)
    log.info("[%s] on the path: s %.3f, z %.3f (z wall at %.3f)", name, sysobj.cv_value(name),
             _path_z_now(sysobj, bias_names, nodes), zmax)


def analyze_path_us(outdir, label: str, title: str, temperature: float = 300.0, bins: int = 60,
                    fes: dict | None = None) -> dict:
    """経路 US の WHAM (s に沿った PMF) と図 (左: CV 空間の経路と窓のサンプル, 右: PMF と OPES の F(s))。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import mlmm

    outdir = Path(outdir)
    info = json.loads((outdir / f"{label}_path.json").read_text())
    windows = mlmm.load_windows(outdir, label)
    js = json.loads((outdir / f"{label}_windows.json").read_text())
    order = np.argsort([w.center for w in windows])
    windows = [windows[i] for i in order]
    js = [js[i] for i in order]
    x, pmf = mlmm.wham(windows, temperature=temperature, n_bins=bins)
    pmf = _zero_at_reactant(pmf)
    summ = profile_summary(x, pmf)
    summ.update(sampling="path_us", path_source=info.get("source"), path_length=info["length"],
                n_windows=len(windows), n_seeded=info.get("n_seeded"))
    gaps = window_gaps(windows)
    if gaps:  # 窓が重ならない区間の両側は WHAM でつながらない (相対的な高さが決まらない)
        summ["gaps_s"] = [[round(x, 3), round(y, 3)] for x, y in gaps]
        note = ("windows do not overlap at s " + ", ".join(f"{x:.2f}-{y:.2f}" for x, y in gaps)
                + ": free energies across these gaps are not determined")
        summ["note"] = f"{summ['note']}; {note}" if summ.get("note") else note
        log.warning("[%s] %s", label, summ["note"])
    cvs = []
    for m in js:
        f = outdir / m["file"].replace(".npy", "_cvs.npy")
        cvs.append(np.load(f) if f.exists() else None)
    if summ.get("s_ts") is not None:
        k = int(np.argmin(np.abs(np.array([w.center for w in windows]) - summ["s_ts"])))
        if cvs[k] is not None:
            summ["ts_cvs"] = dict(zip(info["names"], cvs[k].mean(axis=0).tolist()))
    np.savetxt(outdir / f"{label}_pmf.csv", np.c_[x, pmf], delimiter=",", header="s,pmf_kcal", comments="")
    nodes = np.array(info["nodes"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    if nodes.shape[1] >= 2:
        if fes is not None and fes["F"].ndim == 2 and np.isfinite(fes["F"]).any():
            F = fes["F"]
            a1.contourf(fes["axes"][0], fes["axes"][1], np.where(np.isfinite(F), np.minimum(F, 30), np.nan).T,
                        levels=np.arange(0, 30.1, 2.0), cmap="Blues_r", alpha=0.8)
        for c in cvs:
            if c is not None and c.ndim == 2 and c.shape[1] >= 2:
                a1.plot(c[:, 0], c[:, 1], ".", ms=1.5, color="#e67e22", alpha=0.25)
        a1.plot(nodes[:, 0], nodes[:, 1], "-o", color="#111", ms=2.5, lw=1.5, label=f"path ({info.get('source')})")
        if summ.get("ts_cvs"):
            t = list(summ["ts_cvs"].values())
            a1.plot(t[0], t[1], "x", color="#c0392b", ms=10, mew=2)
        a1.set_xlabel(info["names"][0])
        a1.set_ylabel(info["names"][1])
        a1.legend(frameon=False, fontsize=8)
    a1.set_title("path in CV space (orange: US samples)", loc="left")
    a2.plot(x, pmf, color="#2a6fdb", lw=2, label="umbrella sampling + WHAM")
    if fes is not None and fes.get("profile") is not None:
        pr = fes["profile"]
        a2.plot(pr["s"], pr["F_tube"], color="0.4", lw=1.2, ls="--", label=f"{fes['method'].upper()} (projected)")
    if summ.get("dG_barrier_kcal") is not None:
        a2.axvline(summ["s_ts"], color="0.6", lw=0.8, ls=":")
        t = f"ΔG‡ {summ['dG_barrier_kcal']:.1f}"
        if summ.get("dG_reaction_kcal") is not None:
            t += f", ΔG {summ['dG_reaction_kcal']:.1f}"
        a2.set_title(t + " kcal/mol", loc="left")
    a2.set_xlabel("s along the path (R = 0)")
    a2.set_ylabel("PMF (kcal/mol)")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / f"{label}_pmf.png", dpi=150)
    plt.close(fig)
    (outdir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    log.info("[%s] path US: ΔG‡ = %s, ΔG = %s kcal/mol", label, summ.get("dG_barrier_kcal"), summ.get("dG_reaction_kcal"))
    return summ
