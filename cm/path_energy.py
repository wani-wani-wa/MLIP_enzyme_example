#!/usr/bin/env python
"""反応経路に沿ったポテンシャルエネルギー ΔE と, 状態 (反応物・遷移状態・生成物) の構造式 (事後解析).

cm/explore_cm.py が書いた <out>/<env>/path.json (経路) と explore_<method>/ml_snapshots.xyz (ML 領域の構造) だけを
読む。MM の系は作らない (OPES をやり直さずに, 後から何度でも流せる)。ML 領域 (基質 + ポケット + 水 + link H) を
UMA で計算する:

  adiabatic (既定)  経路の点ごとに CV を調和拘束して ML 領域を最小化し, 前の点の構造から次の点へ順に進む
                    (adiabatic mapping)。--pe-sweep both なら P から R へも戻り, 点ごとに低い方を使う
                    (行きと帰りの差 = 履歴; 大きければ途中で別の極小に落ちている)
  snapshots         OPES のスナップショットのうち経路の管 (z < --pe-tube) に入るものの UMA のエネルギーを,
                    経路の進度のビンごとに平均 (OPES のバイアスで再重み付けした熱平均 <E>(s); 最小化しない)

ΔE は ML 領域 (真空中のクラスター) のエネルギー差で, ML/MM の MM 側 (溶媒・タンパク質の残りとの相互作用) は
入らない。自由エネルギー ΔG (エントロピー・環境の揺らぎを含む) とは別物 (explore_cm.py の path_profile.png)。

反応の進度は経路の弧長 s を 0 (R) から 1 (P) に直したもの。構造式は基質だけを描き (RDKit), 結合次数は R 型
(C3–O7 あり) / P 型 (C1–C9 あり) の結合から決め, 切れかけ・できかけの結合 (--pe-partial の範囲) は点線で描く。

  uv run python cm/path_energy.py --config results/cm_explore/config_used.toml
  uv run python cm/path_energy.py --config results/cm_explore/config_used.toml --env enzyme --pe-method snapshots
  uv run python cm/path_energy.py --config results/cm_explore/config_used.toml --pe-relax substrate   # 環境を固定

出力 (<out>/<env>/path_energy/):
  path_energy.png     上: 反応の進度に沿った ΔE (状態に印), 中: CV, 下: 状態の構造式
  path_energy.csv     点ごとの s, 進度, CV, ΔE (行き / 帰り)
  path_energy.json    ΔE‡, ΔE, 状態の一覧, 設定
  path_nodes.xyz      最小化した ML 領域 (adiabatic; 経路の点ごと) / 状態の構造 (snapshots)
  state_<名前>.svg    状態の構造式
"""

from __future__ import annotations

import json
import logging
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

import explore_cm  # noqa: E402  (cm/ がスクリプトの場所; src/ は run_cm が sys.path に足す)
import cm_system as cs  # noqa: E402
from cm_mlmm import EV_TO_KCAL  # noqa: E402
from cm_mlmm import enhanced as enh  # noqa: E402
from cm_mlmm import rxpath  # noqa: E402
from cm_mlmm.calc import make_calculator, release_gpu_memory  # noqa: E402
from cm_mlmm.config import parse_with_config  # noqa: E402
from cm_mlmm.runlog import setup_logging  # noqa: E402

log = logging.getLogger("path_energy")

LINK = "LNK"  # link H の resname (MLMMSystem.ml_snapshot)
KJ_PER_EV = 96.485332
BREAKS, FORMS = ("C3", "O7"), ("C1", "C9")  # Claisen 転位で切れる結合 / できる結合


def build_parser():
    p = explore_cm.build_parser()
    p.description = __doc__
    g = p.add_argument_group("path energy", "経路に沿った ΔE と構造式 (cm/path_energy.py)")
    g.add_argument("--pe-method", default="adiabatic", choices=["adiabatic", "snapshots"])
    g.add_argument("--pe-relax", default="cluster", choices=["cluster", "substrate"],
                   help="adiabatic で動かす原子: cluster = link H とそれにつながる原子以外すべて, "
                        "substrate = 基質だけ (ポケットと水は最初の構造に固定)")
    g.add_argument("--pe-k", type=float, default=2000.0, help="CV の調和拘束 (kJ/mol/Å^2)")
    g.add_argument("--pe-fmax", type=float, default=0.05, help="最小化の収束 (eV/Å)")
    g.add_argument("--pe-steps", type=int, default=500, help="経路の点ごとの最小化の最大ステップ")
    g.add_argument("--pe-sweep", default="both", choices=["forward", "both"],
                   help="both = R→P の後 P→R にも戻り, 点ごとに低い方")
    g.add_argument("--pe-tube", type=float, default=0.1, help="経路の管 (z, CV 単位^2): 開始構造と snapshots に使う")
    g.add_argument("--pe-bins", type=int, default=20, help="snapshots: 進度のビンの数")
    g.add_argument("--pe-max-frames", type=int, default=3000, help="snapshots: 計算するスナップショットの上限")
    g.add_argument("--pe-prominence", type=float, default=1.0,
                   help="途中の極大 (TS) / 極小 (中間体) と見なす高さ (kcal/mol)")
    g.add_argument("--pe-partial", type=float, nargs=2, default=[1.75, 2.6], metavar=("LO", "HI"),
                   help="切れかけ・できかけの結合として点線で描く距離の範囲 (Å)")
    return p


# =========================================================================== 入力
def load_inputs(out: Path) -> dict:
    from ase.io import read

    info = json.loads((out / "path.json").read_text())
    run_dir = out / info.get("explore_dir", "explore_opes")
    snaps = run_dir / "ml_snapshots.xyz"
    if not snaps.exists():
        raise SystemExit(f"{snaps} がない (explore_cm.py の OPES / MetaD の出力)")
    frames = read(snaps, ":")
    ml = json.loads((out / "ml_region.json").read_text())["ml_atoms"]
    if len(frames[0]) < len(ml):
        raise SystemExit(f"{snaps} の原子数 {len(frames[0])} が ML 領域 {len(ml)} より少ない")
    where = {int(g): k for k, g in enumerate(ml)}
    cvs = []
    for cd in info["cvdefs"]:
        if cd["kind"] == "distance":
            terms = [(where[cd["atoms"][0]], where[cd["atoms"][1]], 1.0)]
        elif cd["kind"] == "combo":
            terms = [(where[cd["atoms"][2 * k]], where[cd["atoms"][2 * k + 1]], float(c))
                     for k, c in enumerate(cd["coefs"])]
        else:
            terms = None  # coordination / pt: adiabatic の拘束には使えない
        cvs.append({"name": cd["name"], "kind": cd["kind"], "terms": terms})
    return {"info": info, "run_dir": run_dir, "frames": frames, "cvs": cvs, "nodes": np.asarray(info["nodes"], float)}


def cv_values(pos: np.ndarray, cvs: list[dict]) -> np.ndarray:
    return np.array([sum(c * np.linalg.norm(pos[j] - pos[i]) for i, j, c in cv["terms"]) for cv in cvs])


def frame_cvs(frames, names: list[str]) -> np.ndarray:
    return np.array([[float(a.info[n]) for n in names] for a in frames])


def substrate_index(atoms) -> list[int]:
    chain = atoms.arrays["chain"]
    res = atoms.arrays["resname"]
    return [k for k in range(len(atoms)) if str(chain[k]).strip() == cs.LIG_CHAIN and res[k] != LINK]


def atom_by_name(atoms, sub: list[int], name: str) -> int:
    names = atoms.arrays["atomname"]
    return next(k for k in sub if names[k] == name)


# =========================================================================== 計算機 (UMA + CV の拘束)
def restrained(base, cvs: list[dict], k_ev: float):
    """base のエネルギー + Σ 0.5 k (cv − 目標)^2。results["e_base"] に拘束なしのエネルギー (eV)。"""
    from ase.calculators.calculator import Calculator, all_changes

    class Restrained(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self):
            super().__init__()
            self.targets = None

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            a = self.atoms.copy()
            a.calc = base
            e0 = a.get_potential_energy()
            f = a.get_forces().copy()
            pos = a.positions
            e = e0
            for cv, t in zip(cvs, self.targets):
                val = 0.0
                grads = []
                for i, j, c in cv["terms"]:
                    v = pos[j] - pos[i]
                    r = np.linalg.norm(v)
                    val += c * r
                    grads.append((i, j, c * v / r))
                dv = val - t
                e += 0.5 * k_ev * dv * dv
                for i, j, g in grads:  # dE/dpos_j = k dv g, F = −dE/dpos
                    f[j] -= k_ev * dv * g
                    f[i] += k_ev * dv * g
            self.results = {"energy": e, "forces": f, "e_base": e0}

    return Restrained()


def frozen_atoms(atoms, relax: str) -> list[int]:
    """cluster: link H と, それに最も近い ML の原子 (切った結合の相手) を固定。substrate: 基質以外を固定。"""
    if relax == "substrate":
        sub = set(substrate_index(atoms))
        return [k for k in range(len(atoms)) if k not in sub]
    res = atoms.arrays["resname"]
    caps = [k for k in range(len(atoms)) if res[k] == LINK]
    heavy = [k for k in range(len(atoms)) if res[k] != LINK and atoms.numbers[k] > 1]
    out = set(caps)
    for c in caps:
        d = np.linalg.norm(atoms.positions[heavy] - atoms.positions[c], axis=1)
        out.add(heavy[int(np.argmin(d))])
    return sorted(out)


def start_frame(X: np.ndarray, nodes: np.ndarray, end: int, tube: float) -> int:
    """経路の端 (end = 0 か −1) に CV 空間で最も近いスナップショット (経路の管の中を優先)。"""
    _, z = rxpath.path_s_z(X, nodes)
    d = np.linalg.norm(X - nodes[end], axis=1)
    pool = np.where(z < tube)[0] if (z < tube).any() else np.arange(len(X))
    return int(pool[np.argmin(d[pool])])


def adiabatic(frames, cvs, nodes, args) -> dict:
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS

    if any(cv["terms"] is None for cv in cvs):
        raise SystemExit("adiabatic は distance / combo の CV だけ (coordination / pt があるなら --pe-method snapshots)")
    names = [cv["name"] for cv in cvs]
    X = frame_cvs(frames, names)
    i0 = start_frame(X, nodes, 0, args.pe_tube)
    base = make_calculator(args.backend, model=args.model, inference=args.inference, device=args.device)
    calc = restrained(base, cvs, args.pe_k / KJ_PER_EV)
    atoms = frames[i0].copy()
    fixed = frozen_atoms(atoms, args.pe_relax)
    atoms.set_constraint(FixAtoms(indices=fixed))
    atoms.calc = calc
    log.info("adiabatic mapping: %d path points, start = snapshot at %.2f ps %s, relax %s (%d of %d atoms fixed), "
             "k %.0f kJ/mol/Å^2", len(nodes), frames[i0].info.get("time_ps", float("nan")),
             {n: round(float(v), 3) for n, v in zip(names, X[i0])}, args.pe_relax, len(fixed), len(atoms), args.pe_k)

    def sweep(order, label):
        E, cv, geo, steps = np.full(len(nodes), np.nan), np.full(nodes.shape, np.nan), [None] * len(nodes), []
        t0 = time.perf_counter()
        for n, k in enumerate(order):
            calc.targets = nodes[k]
            calc.reset()  # 原子が同じでも拘束の目標が変わったので計算し直させる
            opt = LBFGS(atoms, logfile=None)
            ok = opt.run(fmax=args.pe_fmax, steps=args.pe_steps)
            atoms.get_potential_energy()
            E[k] = calc.results["e_base"] * EV_TO_KCAL
            cv[k] = cv_values(atoms.positions, cvs)
            geo[k] = atoms.copy()
            geo[k].set_constraint()
            steps.append(opt.nsteps)
            if not ok:
                log.warning("[%s] point %d: not converged in %d steps (fmax %.3f eV/Å)", label, k, args.pe_steps,
                            np.abs(atoms.get_forces()).max())
            if n % 5 == 0 or n == len(order) - 1:
                log.info("[%s] point %d / %d  %s  E %.2f kcal/mol  (%d steps, %.0f s)", label, n + 1, len(order),
                         " ".join(f"{a} {b:.3f}" for a, b in zip(names, cv[k])), E[k] - E[order[0]], opt.nsteps,
                         time.perf_counter() - t0)
        return E, cv, geo, steps

    fwd = sweep(range(len(nodes)), "R→P")
    out = {"E_fwd": fwd[0], "cv_fwd": fwd[1], "geo_fwd": fwd[2], "start_ps": frames[i0].info.get("time_ps")}
    if args.pe_sweep == "both":
        bwd = sweep(range(len(nodes) - 1, -1, -1), "P→R")
        out.update(E_bwd=bwd[0], cv_bwd=bwd[1], geo_bwd=bwd[2])
        use_b = bwd[0] < fwd[0]
        out["E"] = np.where(use_b, bwd[0], fwd[0])
        out["cv"] = np.where(use_b[:, None], bwd[1], fwd[1])
        out["geo"] = [b if u else f for f, b, u in zip(fwd[2], bwd[2], use_b)]
        out["from_bwd"] = use_b
        h = np.nanmax(np.abs(fwd[0] - bwd[0]))
        (log.warning if h > 3 else log.info)("hysteresis (max |forward − backward|) %.1f kcal/mol", h)
        out["hysteresis_kcal"] = float(h)
    else:
        out.update(E=fwd[0], cv=fwd[1], geo=fwd[2], from_bwd=np.zeros(len(nodes), bool))
    e0 = out["E"][0]  # 反応物 (経路の最初の点) を 0 に
    for key in ("E", "E_fwd", "E_bwd"):
        if key in out:
            out[key] = out[key] - e0
    del base
    release_gpu_memory()
    return out


def snapshots(frames, cvs, nodes, run_dir: Path, args) -> dict:
    """スナップショットの UMA エネルギーを進度のビンで平均 (OPES / MetaD のバイアスで再重み付け)。"""
    names = [cv["name"] for cv in cvs]
    X = frame_cvs(frames, names)
    s, z = rxpath.path_s_z(X, nodes)
    L = rxpath.path_lambda(nodes)[1] * (len(nodes) - 1)
    keep = np.where((z < args.pe_tube) & (s >= -1e-9) & (s <= L + 1e-9))[0]
    if len(keep) > args.pe_max_frames:
        keep = keep[np.linspace(0, len(keep) - 1, args.pe_max_frames).astype(int)]
    if len(keep) < 3:
        raise SystemExit(f"経路の管 (z < {args.pe_tube}) に入るスナップショットが {len(keep)} 個しかない (--pe-tube を広げる)")
    base = make_calculator(args.backend, model=args.model, inference=args.inference, device=args.device)
    E = np.empty(len(keep))
    t0 = time.perf_counter()
    for n, k in enumerate(keep):
        a = frames[k].copy()
        a.calc = base
        E[n] = a.get_potential_energy() * EV_TO_KCAL
        if n % 200 == 0:
            log.info("snapshots %d / %d (%.0f s)", n + 1, len(keep), time.perf_counter() - t0)
    del base
    release_gpu_memory()
    # バイアス: COLVAR の同じ時刻の行
    fields, col = enh.read_colvar(run_dir / "COLVAR")
    bcol = next((i for i, f in enumerate(fields) if f.endswith(".bias")), None)
    kT = 0.0083144626 * args.temperature  # kJ/mol
    if bcol is not None and len(col):
        t = np.array([float(frames[k].info.get("time_ps", np.nan)) for k in keep])
        j = np.clip(np.searchsorted(col[:, 0], t), 0, len(col) - 1)
        logw = col[j, bcol] / kT
    else:
        log.warning("COLVAR にバイアスがない: 重みなしの平均")
        logw = np.zeros(len(keep))
    w = np.exp(logw - logw.max())
    edges = np.linspace(0, L, args.pe_bins + 1)
    b = np.clip(np.digitize(s[keep], edges) - 1, 0, args.pe_bins - 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    mean, sem, nb = (np.full(args.pe_bins, np.nan) for _ in range(3))
    best = [None] * args.pe_bins
    for i in range(args.pe_bins):
        m = b == i
        if not m.any():
            continue
        wi = w[m] / w[m].sum()
        mu = float((wi * E[m]).sum())
        var = float((wi * (E[m] - mu) ** 2).sum())
        neff = 1.0 / float((wi ** 2).sum())
        mean[i], sem[i], nb[i] = mu, np.sqrt(var / max(neff, 1.0)), m.sum()
        best[i] = int(keep[m][np.argmin(E[m])])  # 構造式に使う: そのビンで最もエネルギーの低い構造
    ok = np.isfinite(mean)
    e0 = mean[ok][0]
    geo = [frames[k] if k is not None else None for k in best]
    cv = np.array([X[k] if k is not None else np.full(len(names), np.nan) for k in best])
    log.info("snapshots: %d frames in the tube, %d of %d bins filled", len(keep), ok.sum(), args.pe_bins)
    return {"s": mid, "E": mean - e0, "sem": sem, "n": nb, "cv": cv, "geo": geo,
            "s_frames": s[keep], "E_frames": E - e0}


# =========================================================================== 状態 (R, TS, 中間体, P)
def find_states(x: np.ndarray, E: np.ndarray, prominence: float) -> list[dict]:
    from scipy.signal import find_peaks

    ok = np.where(np.isfinite(E))[0]
    e = E[ok]
    out = [{"label": "R", "k": int(ok[0])}]
    mx, _ = find_peaks(e, prominence=prominence)
    mn, _ = find_peaks(-e, prominence=prominence)
    if len(mx) == 0 and len(e) > 2:  # 単調: 最大を TS とする (端なら TS なし)
        k = int(np.argmax(e))
        mx = np.array([k]) if 0 < k < len(e) - 1 else np.array([], int)
    ext = sorted([(int(k), "TS") for k in mx] + [(int(k), "INT") for k in mn])
    n_ts = sum(1 for _, t in ext if t == "TS")
    i_ts = i_int = 0
    for k, t in ext:
        if t == "TS":
            i_ts += 1
            out.append({"label": "TS" if n_ts == 1 else f"TS{i_ts}", "k": int(ok[k])})
        else:
            i_int += 1
            out.append({"label": f"INT{i_int}", "k": int(ok[k])})
    out.append({"label": "P", "k": int(ok[-1])})
    for st in out:
        st["x"], st["dE_kcal"] = float(x[st["k"]]), float(E[st["k"]])
    # 端がサンプルされていない (snapshots) なら R / P とは呼ばない
    if out[0]["x"] > 0.15:
        out[0]["label"] = "first"
    if out[-1]["x"] < 0.85:
        out[-1]["label"] = "last"
    return out


# =========================================================================== 構造式 (RDKit)
def substrate_mols(atoms, partial: tuple[float, float]):
    """基質の RDKit 分子: (描く分子, 反応する 2 本の結合の距離)。結合次数は R 型 / P 型の結合から決める。"""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from ase.data import covalent_radii

    sub = substrate_index(atoms)
    pos = atoms.positions[sub]
    names = [str(atoms.arrays["atomname"][k]) for k in sub]
    nums = atoms.numbers[sub]
    ix = {n: i for i, n in enumerate(names)}
    br, fo = (ix[BREAKS[0]], ix[BREAKS[1]]), (ix[FORMS[0]], ix[FORMS[1]])
    d_br = float(np.linalg.norm(pos[br[0]] - pos[br[1]]))
    d_fo = float(np.linalg.norm(pos[fo[0]] - pos[fo[1]]))
    rc = covalent_radii[nums]
    D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    base_bonds = [(i, j) for i in range(len(sub)) for j in range(i + 1, len(sub))
                  if D[i, j] < 1.2 * (rc[i] + rc[j]) and {i, j} not in ({*br}, {*fo})]
    charge = -2  # chorismate / prephenate

    def graph(extra):
        m = Chem.RWMol()
        for z in nums:
            m.AddAtom(Chem.Atom(int(z)))
        for i, j in base_bonds + [extra]:
            m.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        conf = Chem.Conformer(len(sub))
        for i, p in enumerate(pos):
            conf.SetAtomPosition(i, p.tolist())
        m = m.GetMol()
        m.AddConformer(conf, assignId=True)
        rdDetermineBonds.DetermineBondOrders(m, charge=charge)
        return m

    mR, mP = graph(br), graph(fo)
    lo, hi = partial
    # 描く分子: 近い側の型の結合次数。切れかけ・できかけ (lo <= d < hi) は点線 (RDKit の HYDROGEN 結合として描く),
    # 両型で次数の違う結合 (2 つのアリル断片) は TS では 1.5 (実線 + 破線; aromatic として描く)
    tsish = (lo <= d_br < hi) or (lo <= d_fo < hi)
    ref = mR if (d_br - lo) < (d_fo - lo) else mP
    m = Chem.RWMol(ref)
    for (i, j), d in ((br, d_br), (fo, d_fo)):
        b = m.GetBondBetweenAtoms(int(i), int(j))
        if d < lo:
            if b is None:
                m.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        elif d < hi:
            if b is None:
                m.AddBond(int(i), int(j), Chem.BondType.HYDROGEN)
            else:
                b.SetBondType(Chem.BondType.HYDROGEN)
        elif b is not None:
            m.RemoveBond(int(i), int(j))
    if tsish:
        for b in m.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bR, bP = mR.GetBondBetweenAtoms(i, j), mP.GetBondBetweenAtoms(i, j)
            if bR is not None and bP is not None and bR.GetBondType() != bP.GetBondType():
                b.SetBondType(Chem.BondType.AROMATIC)
                b.SetIsAromatic(True)
                m.GetAtomWithIdx(i).SetIsAromatic(True)
                m.GetAtomWithIdx(j).SetIsAromatic(True)
        for a in m.GetAtoms():
            a.SetFormalCharge(min(mR.GetAtomWithIdx(a.GetIdx()).GetFormalCharge(),
                                  mP.GetAtomWithIdx(a.GetIdx()).GetFormalCharge(), key=abs))
    m = m.GetMol()
    for a in m.GetAtoms():
        a.SetNoImplicit(True)
    m.UpdatePropertyCache(strict=False)
    return m, {"–".join(BREAKS): d_br, "–".join(FORMS): d_fo}, names


def layout_2d(atoms):
    """R と P の結合をどちらも持つグラフで 2D 座標を決め, すべての状態で同じ配置で描く (原子の位置がそろう)。"""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from ase.data import covalent_radii

    sub = substrate_index(atoms)
    pos = atoms.positions[sub]
    nums = atoms.numbers[sub]
    names = [str(atoms.arrays["atomname"][k]) for k in sub]
    ix = {n: i for i, n in enumerate(names)}
    rc = covalent_radii[nums]
    D = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    m = Chem.RWMol()
    for z in nums:
        m.AddAtom(Chem.Atom(int(z)))
    pairs = {(min(ix[a], ix[b]), max(ix[a], ix[b])) for a, b in (BREAKS, FORMS)}
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            if (i, j) in pairs or D[i, j] < 1.2 * (rc[i] + rc[j]):
                m.AddBond(i, j, Chem.BondType.SINGLE)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    mh = Chem.RWMol(m)
    for k in sorted((a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 1), reverse=True):
        mh.RemoveAtom(k)
    mh = mh.GetMol()
    for a in mh.GetAtoms():
        a.SetNoImplicit(True)
    mh.UpdatePropertyCache(strict=False)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mh)
    xy = mh.GetConformer().GetPositions()[:, :2]
    return {h: xy[n] for n, h in enumerate(heavy)}


def draw_state(atoms, xy: dict, partial, path: Path, size=(420, 340)) -> tuple[bytes, dict]:
    """基質の構造式 (H は OH などの数としてだけ; 立体は描かない)。Returns: (PNG, 反応する結合の距離)"""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D

    m, dist, names = substrate_mols(atoms, partial)
    heavy = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
    mh = Chem.RemoveHs(m, sanitize=False)  # 重原子の順は保たれ, 外した H は原子の H の数になる
    mh.UpdatePropertyCache(strict=False)
    for a in mh.GetAtoms():  # 立体 (くさび) は描かない: 点線の部分結合と紛らわしい
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in mh.GetBonds():
        b.SetBondDir(Chem.BondDir.NONE)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    conf = Chem.Conformer(mh.GetNumAtoms())
    for n, k in enumerate(heavy):
        conf.SetAtomPosition(n, (float(xy[k][0]), float(xy[k][1]), 0.0))
    mh.RemoveAllConformers()
    mh.AddConformer(conf, assignId=True)
    label = {BREAKS[0], BREAKS[1], FORMS[0], FORMS[1]}
    for n, k in enumerate(heavy):
        if names[k] in label:
            mh.GetAtomWithIdx(n).SetProp("atomNote", names[k])
    mh = rdMolDraw2D.PrepareMolForDrawing(mh, kekulize=False, wedgeBonds=False)
    png = b""
    for ext, d in (("png", rdMolDraw2D.MolDraw2DCairo(*size)), ("svg", rdMolDraw2D.MolDraw2DSVG(*size))):
        op = d.drawOptions()
        op.annotationFontScale = 0.75
        op.bondLineWidth = 2
        op.padding = 0.08
        d.DrawMolecule(mh)
        d.FinishDrawing()
        if ext == "svg":
            path.with_suffix(".svg").write_text(d.GetDrawingText())
        else:
            png = d.GetDrawingText()
    return png, dist


# =========================================================================== 図
def plot(out_png: Path, x, E, cv, names, states, images, title, note, extra=None):
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.image import imread

    n = max(1, len(images))
    fig = plt.figure(figsize=(max(8.0, 2.8 * n), 10.0))
    gs = fig.add_gridspec(3, n, height_ratios=[2.2, 1.0, 2.0], hspace=0.6)
    ax = fig.add_subplot(gs[0, :])
    ink, grid, c_main, c_sub = "#333333", "#e5e5e5", "#2f6db5", "#c4612c"
    if extra is not None:
        for key, lab, ls in (("E_fwd", "R→P", ":"), ("E_bwd", "P→R", "--")):
            if key in extra:
                ax.plot(x, extra[key], ls, color="#9a9a9a", lw=1.2, label=lab)
        if "E_frames" in extra:
            ax.plot(extra["x_frames"], extra["E_frames"], ".", color="#bdbdbd", ms=3, label="snapshots", zorder=1)
        if "sem" in extra:
            ax.fill_between(x, E - extra["sem"], E + extra["sem"], color=c_main, alpha=0.15, lw=0)
    ax.plot(x, E, "-", color=c_main, lw=2, marker="o", ms=4, label="ΔE", zorder=3)
    for st in states:
        ax.plot(st["x"], st["dE_kcal"], "o", ms=9, mfc="white", mec=ink, mew=1.5, zorder=4)
        ax.annotate(f"{st['label']}\n{st['dE_kcal']:+.1f}", (st["x"], st["dE_kcal"]), textcoords="offset points",
                    xytext=(0, 10), ha="center", va="bottom", fontsize=10, color=ink)
    ax.set_ylabel("ΔE (kcal/mol)")
    ax.set_xlim(-0.03, 1.03)
    lo, hi = np.nanmin(E), np.nanmax(E)
    ax.set_ylim(lo - 0.1 * (hi - lo + 1), hi + 0.3 * (hi - lo + 1))
    ax.grid(color=grid, lw=0.8)
    ax.set_title(title, fontsize=11, loc="left", pad=22)
    ax.text(0.0, -0.12, textwrap.fill(note, 75), transform=ax.transAxes, fontsize=8, color="#666666", va="top")
    if extra is not None and len(ax.get_legend_handles_labels()[0]) > 1:
        ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4)
    ax2 = fig.add_subplot(gs[1, :], sharex=ax)
    for k, (nm, col) in enumerate(zip(names, (c_main, c_sub, "#5b8c3a"))):
        ax2.plot(x, cv[:, k], "-", color=col, lw=2, label=nm)
        good = np.isfinite(cv[:, k])
        if good.any():
            last = np.where(good)[0][-1]
            ax2.annotate(nm, (x[last], cv[last, k]), textcoords="offset points", xytext=(4, 0), va="center",
                         fontsize=9, color=ink)
    for st in states:
        ax2.axvline(st["x"], color=grid, lw=1, zorder=0)
    ax2.set_ylabel("CV (Å)")
    ax2.set_xlabel("反応の進度 (経路の弧長 s / L;  0 = R, 1 = P)")
    ax2.grid(color=grid, lw=0.8)
    if len(names) > 1:
        ax2.legend(frameon=False, fontsize=9, loc="upper left")
    for k, (st, png) in enumerate(zip([st for st in states if st.get("image")], images)):
        a = fig.add_subplot(gs[2, k])
        a.imshow(imread(io.BytesIO(png), format="png"))
        a.set_axis_off()
        bonds = "\n".join(f"{b} {v:.2f} Å" for b, v in st.get("bonds_A", {}).items())
        a.set_title(f"{st['label']}   ΔE {st['dE_kcal']:+.1f} kcal/mol\n{bonds}", fontsize=10, color=ink)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _font():
    """日本語のラベル用のフォント (あれば)。"""
    import matplotlib
    from matplotlib import font_manager

    for name in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic", "Hiragino Sans", "Yu Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = name
            return
    matplotlib.rcParams["axes.unicode_minus"] = False


# =========================================================================== 1 環境
def run_env(env: str, args) -> dict:
    from ase.io import write

    out = Path(args.out) / env
    if not (out / "path.json").exists():
        log.warning("[%s] no %s (run cm/explore_cm.py first)", env, out / "path.json")
        return {}
    d = load_inputs(out)
    info, frames, cvs, nodes = d["info"], d["frames"], d["cvs"], d["nodes"]
    names = [cv["name"] for cv in cvs]
    pe = out / "path_energy"
    pe.mkdir(exist_ok=True)
    L = rxpath.path_lambda(nodes)[1] * (len(nodes) - 1)
    log.info("[%s] path: %s, %d points, length %.2f; %d snapshots", env, info.get("source"), len(nodes), L,
             len(frames))
    if args.pe_method == "adiabatic":
        r = adiabatic(frames, cvs, nodes, args)
        s = np.arange(len(nodes)) * rxpath.path_lambda(nodes)[1]
        x, E, cv, geo = s / L, r["E"], r["cv"], r["geo"]
        extra = {k: r[k] for k in ("E_fwd", "E_bwd") if k in r and args.pe_sweep == "both"}
        cols = {"s": s, "progress": x, **{f"{n}_target": nodes[:, k] for k, n in enumerate(names)},
                **{n: cv[:, k] for k, n in enumerate(names)}, "dE_kcal": E,
                **{f"dE_{k[2:]}_kcal": v for k, v in extra.items()}}
        write(pe / "path_nodes.xyz", [g for g in geo if g is not None], format="extxyz")
        note = (f"adiabatic mapping: ML 領域 (真空中のクラスター, {args.backend}) を CV の調和拘束で経路の点ごとに最小化 "
                f"(relax {args.pe_relax}). MM の環境は入らない. ΔG ではない")
    else:
        r = snapshots(frames, cvs, nodes, d["run_dir"], args)
        x, E, cv, geo = r["s"] / L, r["E"], r["cv"], r["geo"]
        extra = {"sem": r["sem"], "E_frames": r["E_frames"], "x_frames": r["s_frames"] / L}
        cols = {"s": r["s"], "progress": x, **{n: cv[:, k] for k, n in enumerate(names)}, "dE_kcal": E,
                "sem_kcal": r["sem"], "n_frames": r["n"]}
        write(pe / "path_nodes.xyz", [g for g in geo if g is not None], format="extxyz")
        note = (f"snapshots: OPES の ML 領域のスナップショット (z < {args.pe_tube}) の {args.backend} のエネルギーを"
                "進度のビンで再重み付け平均 <E>(s). 真空中のクラスター, MM の環境は入らない. ΔG ではない")
    states = find_states(x, E, args.pe_prominence)
    images = []
    xy = None
    for st in states:
        st["cv"] = dict(zip(names, map(float, cv[st["k"]])))
        g = geo[st["k"]]
        if g is None:
            continue
        if xy is None:
            xy = layout_2d(g)
        try:
            png, dist = draw_state(g, xy, tuple(args.pe_partial), pe / f"state_{st['label']}")
        except Exception as e:  # noqa: BLE001  構造式が描けなくてもエネルギーは出す
            log.warning("[%s] %s: structure drawing failed (%s: %s)", env, st["label"], type(e).__name__, e)
            continue
        st["bonds_A"] = dist
        st["image"] = True
        images.append(png)
    import csv

    with open(pe / "path_energy.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(cols))
        for row in zip(*cols.values()):
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in row])
    ts = [st for st in states if st["label"].startswith("TS")]
    summ = {"env": env, "method": args.pe_method, "relax": args.pe_relax if args.pe_method == "adiabatic" else None,
            "calculator": f"{args.backend}:{args.model}", "path_source": info.get("source"),
            "dE_barrier_kcal": max((st["dE_kcal"] for st in ts), default=None),
            "dE_reaction_kcal": states[-1]["dE_kcal"] if states[-1]["label"] == "P" and states[0]["label"] == "R"
            else None, "states": states,
            "hysteresis_kcal": r.get("hysteresis_kcal"), "start_snapshot_ps": r.get("start_ps"),
            "product_sampled": info.get("product_sampled"),
            "settings": {k: getattr(args, k) for k in vars(args) if k.startswith("pe_")}}
    (pe / "path_energy.json").write_text(json.dumps(summ, indent=1, default=float))
    _font()
    title = (f"{env}: ΔE along the path ({args.pe_method}, {', '.join(names)})"
             + ("" if info.get("product_sampled", True) else "  [P は OPES で未到達: 経路は仮]"))
    plot(pe / "path_energy.png", x, E, cv, names, states, images, title, note, extra if extra else None)
    for st in states:
        st.pop("image", None)
    log.info("[%s] ΔE‡ %s, ΔE %s kcal/mol; states %s -> %s", env, _f(summ["dE_barrier_kcal"]),
             _f(summ["dE_reaction_kcal"]), [f"{st['label']}@{st['x']:.2f}" for st in states], pe / "path_energy.png")
    return summ


def _f(v) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:+.1f}"


def main():
    args = parse_with_config(build_parser())
    setup_logging(args.out, filename="path_energy.log")
    res = {env: run_env(env, args) for env in args.env}
    print(json.dumps({e: {k: r.get(k) for k in ("method", "dE_barrier_kcal", "dE_reaction_kcal")}
                      for e, r in res.items() if r}, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
