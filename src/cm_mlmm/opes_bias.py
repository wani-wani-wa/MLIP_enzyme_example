"""OPES のバイアス V(s, t) を KERNELS から作り直す (事後解析; バイアスの積み重なりの図と動画に使う).

PLUMM (= PLUMED OPES_METAD) と同じ手順でカーネルを足していく:
  - 新しいカーネルの中心から既存のカーネルまでの距離 (既存カーネルの幅で測る) が compression_threshold 未満なら
    いちばん近いものに併合し (高さを足し, 中心と幅は高さで重み付けした平均・2 次モーメント), 併合したものが
    さらに別のカーネルに近ければ続けて併合する
  - 確率密度 P(s) ∝ Σ_k h_k [exp(−|s − c_k|²_σk / 2) − exp(−cutoff²/2)]  (cutoff の外は 0)
  - Z = カーネルの中心での P の平均,  V(s) = (1 − 1/γ) kT log(P(s)/Z + ε)
P と Z の規格化 (重みの和) は打ち消すので, KERNELS の height (= 重み × Π σ0/σ) だけで決まる。
COLVAR の opes.bias (その時刻の CV でのバイアス) と比べて作り直しを確かめる (check_against_colvar)。

単位: KERNELS / COLVAR は OpenMM の内部単位 (距離は nm)。ここでは CVDef.scale を掛けて表示単位 (Å) に直す。
エネルギーは kJ/mol で計算し, 返すときに kcal/mol にする。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KB_KJ = 0.0083144626
KJ_TO_KCAL = 1 / 4.184


@dataclass
class KernelLog:
    names: list[str]
    t: np.ndarray  # (N,) ps
    centers: np.ndarray  # (N, d) 内部単位
    sigmas: np.ndarray  # (N, d)
    heights: np.ndarray  # (N,)
    logweight: np.ndarray  # (N,)
    consts: dict  # biasfactor, epsilon, kernel_cutoff, compression_threshold


def read_kernels(path) -> KernelLog:
    fields, consts, rows = None, {}, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#! FIELDS"):
            fields = line.split()[2:]
        elif line.startswith("#! SET"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    consts[parts[2]] = float(parts[3])
                except ValueError:
                    consts[parts[2]] = parts[3]
        elif line and not line.startswith("#") and fields and len(line.split()) == len(fields):
            try:
                rows.append([float(v) for v in line.split()])
            except ValueError:
                continue
    if fields is None:
        raise ValueError(f"{path}: no '#! FIELDS' line")
    a = np.array(rows, dtype=float).reshape(-1, len(fields))
    d = (len(fields) - 3) // 2
    names = fields[1:1 + d]
    return KernelLog(names=names, t=a[:, 0], centers=a[:, 1:1 + d], sigmas=a[:, 1 + d:1 + 2 * d],
                     heights=a[:, 1 + 2 * d], logweight=a[:, 2 + 2 * d], consts=consts)


class OpesReplay:
    """カーネルを 1 つずつ足し, その時点のバイアスを格子や任意の点で評価する。"""

    def __init__(self, consts: dict, kT: float, explore: bool = False):
        self.gamma = float(consts["biasfactor"])
        self.eps = float(consts["epsilon"])
        cutoff = float(consts["kernel_cutoff"])
        self.cut2 = cutoff ** 2
        self.val_cut = math.exp(-0.5 * self.cut2)
        self.thr2 = float(consts.get("compression_threshold", 1.0)) ** 2
        self.kT = kT
        self.explore = explore
        self.prefactor = (self.gamma - 1) if explore else (1 - 1 / self.gamma)
        self.c = np.zeros((0, 0))
        self.s = np.zeros((0, 0))
        self.h = np.zeros(0)
        self.n_added = 0

    # ------------------------------------------------------------- 足す
    def add(self, center, sigma, height) -> None:
        center, sigma = np.asarray(center, float), np.asarray(sigma, float)
        self.n_added += 1
        if self.h.size == 0:
            self.c, self.s, self.h = center[None].copy(), sigma[None].copy(), np.array([float(height)])
            return
        k = self._mergeable(center, exclude=-1)
        if k is None:
            self.c = np.vstack([self.c, center])
            self.s = np.vstack([self.s, sigma])
            self.h = np.append(self.h, float(height))
            return
        self._merge_into(k, center, sigma, float(height))
        giver = k
        while True:
            k2 = self._mergeable(self.c[giver], exclude=giver)
            if k2 is None:
                break
            taker, giver = (k2, giver) if k2 < giver else (giver, k2)
            self._merge_into(taker, self.c[giver].copy(), self.s[giver].copy(), float(self.h[giver]))
            self.c = np.delete(self.c, giver, axis=0)
            self.s = np.delete(self.s, giver, axis=0)
            self.h = np.delete(self.h, giver)
            giver = taker

    def _mergeable(self, center, exclude: int):
        if self.thr2 <= 0 or self.h.size == 0:
            return None
        n2 = np.sum(((center[None] - self.c) / self.s) ** 2, axis=1)
        if 0 <= exclude < n2.size:
            n2[exclude] = np.inf
        k = int(np.argmin(n2))
        return k if n2[k] < self.thr2 else None

    def _merge_into(self, k, c2, s2, h2) -> None:
        h1, c1, s1 = float(self.h[k]), self.c[k].copy(), self.s[k].copy()
        h = h1 + h2
        w1, w2 = h1 / h, h2 / h
        self.c[k] = (h1 * c1 + h2 * c2) / h
        self.s[k] = np.sqrt(np.maximum(w1 * s1 ** 2 + w2 * s2 ** 2 + w1 * w2 * (c2 - c1) ** 2, 1e-16))
        self.h[k] = h

    # ------------------------------------------------------------- 評価
    def _uprob(self, pts: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Σ_k h_k G_k(pts)  (pts: (P, d) 内部単位)。"""
        pts = np.atleast_2d(pts)
        out = np.zeros(len(pts))
        if self.h.size == 0:
            return out
        for a in range(0, len(pts), chunk):
            d = (pts[a:a + chunk, None, :] - self.c[None]) / self.s[None]
            n2 = np.sum(d * d, axis=2)
            g = np.where(n2 < self.cut2, np.exp(-0.5 * n2) - self.val_cut, 0.0)
            out[a:a + chunk] = g @ self.h
        return out

    def zed_unnorm(self) -> float:
        """Z × (重みの和): カーネルの中心での Σ h G の平均。"""
        if self.h.size == 0:
            return 1.0
        return float(self._uprob(self.c).mean())

    def bias(self, pts: np.ndarray) -> np.ndarray:
        """V(pts) (kJ/mol)。カーネルが無いときは prefactor kT log ε (PLUMM の初期値)。"""
        pts = np.atleast_2d(pts)
        if self.h.size == 0:
            return np.full(len(pts), self.prefactor * self.kT * math.log(self.eps))
        return self.prefactor * self.kT * np.log(self._uprob(pts) / self.zed_unnorm() + self.eps)


def grid_points(axes: list[np.ndarray]) -> np.ndarray:
    g = np.meshgrid(*axes, indexing="ij")
    return np.stack([x.ravel() for x in g], axis=1)


def bias_history(run_dir, times: list[float] | np.ndarray, axes: list[np.ndarray] | None = None,
                 extra_points: np.ndarray | None = None, bins: int = 80) -> dict:
    """times (ps) の各時刻までのカーネルで作ったバイアス (kcal/mol)。

    axes: 格子 (表示単位; CV の順)。None なら run.json の lo..hi を bins 等分。3 次元以上は格子を作らない。
    extra_points: 格子とは別に評価する点 (表示単位; (P, d); 例: 経路の点)。
    返り値: {"t": (T,), "axes", "V": (T, *grid) or None, "V_extra": (T, P) or None, "n_kernels": (T,),
             "n_deposited": (T,), "prefactor", "gamma", "kT_kcal", "scale": (d,)}
    """
    from . import enhanced as enh

    run_dir = Path(run_dir)
    meta, s, cds = enh.load_run(run_dir)
    if s.method != "opes":
        raise ValueError(f"{run_dir}: method {s.method} (KERNELS replay is for OPES)")
    klog = read_kernels(run_dir / "KERNELS")
    scale = np.array([cd.scale for cd in cds])
    kT = KB_KJ * s.temperature
    rep = OpesReplay(klog.consts, kT)
    d = len(cds)
    if axes is None and d <= 2:
        axes = [np.linspace(cd.lo, cd.hi, bins) for cd in cds]
    pts = grid_points(axes) / scale if axes is not None and d <= 2 else None
    xpts = None if extra_points is None else np.atleast_2d(extra_points) / scale
    times = np.sort(np.asarray(times, dtype=float))
    V, Vx, nk, nd = [], [], [], []
    i = 0
    for t in times:
        while i < len(klog.t) and klog.t[i] < t + 1e-9:
            rep.add(klog.centers[i], klog.sigmas[i], klog.heights[i])
            i += 1
        if pts is not None:
            V.append((rep.bias(pts) * KJ_TO_KCAL).reshape([len(a) for a in axes]))
        if xpts is not None:
            Vx.append(rep.bias(xpts) * KJ_TO_KCAL)
        nk.append(rep.h.size)
        nd.append(rep.n_added)
    return {"t": times, "axes": axes, "V": np.array(V) if V else None, "V_extra": np.array(Vx) if Vx else None,
            "n_kernels": np.array(nk), "n_deposited": np.array(nd), "prefactor": rep.prefactor, "gamma": rep.gamma,
            "kT_kcal": kT * KJ_TO_KCAL, "scale": scale, "names": [cd.name for cd in cds], "kernels": klog}


def check_against_colvar(run_dir, n_check: int = 200) -> dict:
    """作り直したバイアスを COLVAR の opes.bias (その時刻の CV の位置) と比べる (kcal/mol)。

    COLVAR のバイアスはその時刻のカーネルを足す前の値なので, 時刻 t には t より前のカーネルだけを使う。
    PLUMM は格子 + スプライン補間で評価するので, 一致は格子の細かさの程度 (~0.1 kcal/mol) まで。
    """
    from . import enhanced as enh

    run_dir = Path(run_dir)
    meta, s, cds = enh.load_run(run_dir)
    t, X, cols = enh.colvar_cvs(run_dir)
    bcol = next((f for f in cols if f.endswith(".bias")), None)
    if bcol is None or not len(t):
        return {"n": 0}
    klog = read_kernels(run_dir / "KERNELS")
    if not len(klog.t):
        return {"n": 0}
    kT = KB_KJ * s.temperature
    rep = OpesReplay(klog.consts, kT)
    scale = np.array([cd.scale for cd in cds])
    idx = np.unique(np.linspace(0, len(t) - 1, min(n_check, len(t))).astype(int))
    diff, i = [], 0
    for j in idx:
        while i < len(klog.t) and klog.t[i] < t[j] - 1e-9:
            rep.add(klog.centers[i], klog.sigmas[i], klog.heights[i])
            i += 1
        v = float(rep.bias(X[j] / scale)[0])
        diff.append((v - cols[bcol][j]) * KJ_TO_KCAL)
    diff = np.array(diff)
    return {"n": int(len(diff)), "rms_kcal": float(np.sqrt(np.mean(diff ** 2))),
            "max_abs_kcal": float(np.max(np.abs(diff))), "n_kernels_final": int(rep.h.size),
            "n_deposited": int(len(klog.t))}


__all__ = ["KernelLog", "OpesReplay", "bias_history", "check_against_colvar", "grid_points", "read_kernels"]
