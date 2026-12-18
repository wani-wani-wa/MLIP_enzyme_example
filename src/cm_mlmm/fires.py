"""FIRES (Flexible Inner Region Ensemble Separator; Rowley & Roux, JCTC 8, 3526 (2012)).

ML 領域に入れた水 (内側) が, ML でない水やイオン (外側) よりも常に中心原子に近い, という順序だけを保つ。
境界の半径は固定しないので, 内側の水の分布は自由に揺らげる (球の壁のように密度を歪めない)。
順序が守られている間は力がかからない (平底)。元の論文と同じく, 内側 × 外側のすべての組にかける:

    U = Σ_i Σ_j ½ k max(0, r_i − r_j)²     r_i = |x_i − x_c| (内側の水の O), r_j = |x_j − x_c| (外側の水の O とイオン)

OpenMM の CustomCompoundBondForce (3 粒子: 中心, 内側, 外側) で GPU 上で評価する。外側の水は動いて入れ替わるが,
外側の溶媒をすべて組に入れておくので一覧の作り直しは要らない (酵素の系で 6 × 7,000 ≈ 4 万組; GPU では軽い)。
力は 1 組あたり k × (はみ出し) で頭打ち。

以前の版は max / min を log-sum-exp (Σ exp(±β(r − r0))) で滑らかにして CustomCVForce で評価していたが,
外側の分子が r0 より ~1.7 Å 内側に入ると CV の微分が 2^31 kJ/mol/nm を超え, CUDA の CustomCVForce が力を足す
固定小数点 (×2^32) からあふれて力が実質 0 になっていた (エネルギーは浮動小数点なのでログの隙間は正しかった;
CPU / Reference は浮動小数点で足すので toy では出ない)。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .pocket import IONS, WATER

log = logging.getLogger(__name__)


@dataclass
class FiresInfo:
    center: int
    inner: list[int]  # 内側 (ML) の水の O
    outer: list[int]  # 外側 (MM) の水の O とイオン
    k: float  # kJ/mol/Å^2
    force_index: int = -1


def fires_atoms(sysobj, center: int) -> tuple[list[int], list[int]]:
    """内側 = ML 領域の水の O, 外側 = それ以外の水の O と単原子イオン。"""
    ml = set(sysobj.ml_atoms)
    inner, outer = [], []
    for res in sysobj.topology.residues():
        if res.name in WATER:
            o = [a.index for a in res.atoms() if a.element is not None and a.element.symbol == "O"][0]
            (inner if o in ml else outer).append(o)
        elif res.name in IONS:
            outer += [a.index for a in res.atoms()]
    if center in inner or center in outer:
        raise ValueError("the FIRES center must not be a solvent atom")
    return inner, outer


def _r_A(sysobj, center: int, idx: list[int]) -> np.ndarray:
    from openmm import unit

    if sysobj._sim is not None:
        st = sysobj._sim.context.getState(getPositions=True)
        pos = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) if sysobj.periodic else None
    else:
        pos = np.array(sysobj.positions.value_in_unit(unit.nanometer))
        bv = sysobj.topology.getPeriodicBoxVectors()
        box = np.array(bv.value_in_unit(unit.nanometer)) if bv is not None else None
    d = pos[idx] - pos[center]
    if box is not None:  # 三斜晶の箱 (OpenMM の reduced form) の最小像
        for k in (2, 1, 0):
            d = d - np.outer(np.round(d[:, k] / box[k][k]), box[k])
    return np.linalg.norm(d, axis=1) * 10.0


def add_fires(sysobj, center: int, k_kj_per_A2: float = 100.0, beta_per_A: float | None = None) -> FiresInfo:
    """FIRES の拘束を足す (Simulation 作成前に呼ぶ)。強さは大域パラメータ k_fires (kJ/mol/nm^2) で変えられる。

    beta_per_A: 使わない (以前の滑らかな版の設定; 古い設定ファイルを読めるように残している)。
    """
    import openmm as mm

    inner, outer = fires_atoms(sysobj, center)
    if not inner:
        raise ValueError("FIRES: no water in the ML region")
    r_in, r_out = _r_A(sysobj, center, inner), _r_A(sysobj, center, outer)
    if r_in.max() >= r_out.min():
        log.warning("FIRES: the order is already violated at the start (max inner %.2f Å >= min outer %.2f Å)",
                    r_in.max(), r_out.min())
    f = mm.CustomCompoundBondForce(3, "0.5*k_fires*step(g)*g^2; g=distance(p1,p2)-distance(p1,p3)")
    f.addGlobalParameter("k_fires", k_kj_per_A2 * 100.0)
    c = int(center)
    for i in inner:
        for j in outer:
            f.addBond([c, int(i), int(j)], [])
    f.setUsesPeriodicBoundaryConditions(sysobj.periodic)
    f.setName("FIRES")
    idx = sysobj.system.addForce(f)
    info = FiresInfo(center=c, inner=inner, outer=outer, k=k_kj_per_A2, force_index=idx)
    sysobj.fires = info
    log.info("FIRES: center atom %d, %d inner waters (max %.2f Å) vs %d outer solvent (min %.2f Å); k %.1f kJ/mol/Å², "
             "%d pairs", c, len(inner), r_in.max(), len(outer), r_out.min(), k_kj_per_A2, f.getNumBonds())
    return info


def fires_status(sysobj) -> dict:
    """今の構造の 最も遠い内側の水 / 最も近い外側の溶媒 (Å) と隙間 (正なら順序が守られている)。"""
    info: FiresInfo = sysobj.fires
    r_in, r_out = _r_A(sysobj, info.center, info.inner), _r_A(sysobj, info.center, info.outer)
    return {"r_inner_max_A": round(float(r_in.max()), 3), "r_outer_min_A": round(float(r_out.min()), 3),
            "gap_A": round(float(r_out.min() - r_in.max()), 3)}


def write_fires(sysobj, path: str | Path, **extra) -> None:
    info = asdict(sysobj.fires)
    info["n_inner"], info["n_outer"] = len(info.pop("inner")), len(info.pop("outer"))
    Path(path).write_text(json.dumps({**info, **extra}, indent=1))
