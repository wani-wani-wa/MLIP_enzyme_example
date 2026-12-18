"""ML 領域の自動選択: 基質 + ポケットのアミノ酸側鎖 + 水, 全電荷 0.

1. 側鎖 (CA-CB で切って link-atom H を置く; Gly / Pro は除く) のうち, どれかの原子が基質のどれかの原子から
   ``cutoff`` Å 以内のもの。中性の残基は ``neutral_cutoff`` Å 以内だけ (ML 領域を小さく保つ)。
2. 全電荷 (基質 + 荷電側鎖) が 0 でなければ, 0 になるまで次のどちらかを 1 つずつ行う:
   * 余っている符号の荷電残基のうち基質から最も遠いものを外す
   * 逆符号の荷電残基のうち ``cutoff + extend`` Å 以内で最も近いものを足す
   どちらも候補があるときは境界 (cutoff) からのずれが小さい方 (ポケットの形を変えない方) を選ぶ。
3. 水: 基準原子 (FIRES の中心) に酸素が近い順に ``n_waters`` 個。FIRES は「この水が, ML でない水 (とイオン)
   よりも常に中心に近い」ことを保証するので, ML の水が入れ替わらず, 組成が固定のまま (UMA Nitro の CUDA graph が
   作り直されない) 溶媒和を ML で扱える。

水は中性なので全電荷は側鎖の選び方で決まる。水中 (タンパク質なし) の系では基質の電荷がそのまま残る。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .structure import residue_charge

log = logging.getLogger(__name__)

BACKBONE = {"N", "H", "CA", "HA", "HA2", "HA3", "C", "O", "OXT", "H2", "H3"}
WATER = {"HOH", "WAT"}
IONS = {"NA", "CL", "K"}
SKIP = {"GLY", "PRO"} | WATER | IONS


@dataclass
class PocketChoice:
    residues: list[dict] = field(default_factory=list)  # {"res": "ARG7:A", "charge": +1, "d": 1.99, "n": 18}
    dropped: list[dict] = field(default_factory=list)  # 電荷を 0 にするために外した荷電残基
    waters: list[dict] = field(default_factory=list)  # {"res": "HOH210:A", "d": 2.9} (中心からの距離)
    atoms: list[int] = field(default_factory=list)
    charge: int = 0  # 基質 + 選んだ側鎖

    def summary(self) -> dict:
        return {"residues": self.residues, "dropped_for_neutrality": self.dropped, "waters": self.waters,
                "n_atoms_added": len(self.atoms), "charge_with_substrate": self.charge}


def _label(res) -> str:
    return f"{res.name}{res.id}:{res.chain.id}"


def select_pocket(top, xyz_A: np.ndarray, core: list[int], core_charge: int, center: int | None = None,
                  cutoff: float = 3.0, neutral_cutoff: float = 2.5, extend: float = 2.0, n_waters: int = 6,
                  neutral: bool = True) -> PocketChoice:
    """ポケットの側鎖と水を選ぶ (原子番号は top の番号)。

    Args:
        core: 基質の原子 (ML 領域の芯)。
        core_charge: 基質の形式電荷。
        center: 水を選ぶ基準原子 (FIRES の中心)。None なら芯の重心に最も近い芯の原子。
        cutoff / neutral_cutoff: 荷電 / 中性の側鎖を入れる距離 (側鎖の原子と基質の原子の最短距離, H 込み, Å)。
        extend: 電荷を 0 にするために足してよい荷電残基の距離の延長 (Å)。
        n_waters: ML 領域に入れる水の数 (FIRES の内側)。
        neutral: False なら電荷の調整をしない。
    """
    core = list(core)
    cxyz = xyz_A[core]
    if center is None:
        heavy = [i for i in core if list(top.atoms())[i].element.symbol != "H"]
        c = xyz_A[heavy].mean(0)
        center = core[int(np.argmin(np.linalg.norm(cxyz - c, axis=1)))]
    core_set = set(core)

    charged, neutral_res = [], []
    for res in top.residues():
        if res.name in SKIP:
            continue
        sc = [a for a in res.atoms() if a.name not in BACKBONE and a.index not in core_set]
        if not sc or any(a.index in core_set for a in res.atoms()):
            continue
        d = float(min(np.min(np.linalg.norm(cxyz - xyz_A[a.index], axis=1)) for a in sc))
        if d > cutoff + extend:
            continue
        q = residue_charge(res.name, {a.name for a in sc})
        item = {"res": _label(res), "charge": int(q), "d": round(d, 2), "n": len(sc), "_atoms": [a.index for a in sc]}
        (charged if q else neutral_res).append(item)

    chosen = [r for r in charged if r["d"] <= cutoff] + [r for r in neutral_res if r["d"] <= neutral_cutoff]
    q = core_charge + sum(r["charge"] for r in chosen)
    dropped = []
    while neutral and q != 0:
        sign = 1 if q > 0 else -1
        inside = sorted((r for r in chosen if r["charge"] == sign), key=lambda r: -r["d"])
        outside = sorted((r for r in charged if r["charge"] == -sign and r not in chosen), key=lambda r: r["d"])
        cost_rm = cutoff - inside[0]["d"] if inside else np.inf
        cost_add = outside[0]["d"] - cutoff if outside else np.inf
        if not np.isfinite(min(cost_rm, cost_add)):
            log.warning("pocket: cannot make the ML region neutral (charge %+d)", q)
            break
        if cost_add < cost_rm:
            chosen.append(outside[0])
            q -= sign
            log.info("pocket: added %s (%+d, %.2f Å) for neutrality", outside[0]["res"], -sign, outside[0]["d"])
        else:
            chosen.remove(inside[0])
            dropped.append({k: v for k, v in inside[0].items() if not k.startswith("_")})
            q -= sign
            log.info("pocket: dropped %s (%+d, %.2f Å) for neutrality", inside[0]["res"], sign, inside[0]["d"])

    atoms = sorted({i for r in chosen for i in r["_atoms"]})
    # 水: 中心に酸素が近い順に n_waters 個
    wat = []
    for res in top.residues():
        if res.name not in WATER:
            continue
        o = [a for a in res.atoms() if a.element is not None and a.element.symbol == "O"][0]
        wat.append((float(np.linalg.norm(xyz_A[o.index] - xyz_A[center])), res))
    wat.sort(key=lambda t: t[0])
    waters = []
    for d, res in wat[:n_waters]:
        atoms += [a.index for a in res.atoms()]
        waters.append({"res": _label(res), "d": round(d, 2)})
    out = PocketChoice(
        residues=sorted(({k: v for k, v in r.items() if not k.startswith("_")} for r in chosen), key=lambda r: r["d"]),
        dropped=dropped, waters=waters, atoms=sorted(atoms), charge=int(q))
    log.info("pocket: %d side chains %s, %d waters (<= %.2f Å from the center), charge with substrate %+d, "
             "+%d ML atoms", len(out.residues), [r["res"] for r in out.residues], len(waters),
             waters[-1]["d"] if waters else 0.0, q, len(out.atoms))
    return out
