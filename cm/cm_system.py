"""コリスミ酸ムターゼ (Bacillus subtilis CM, PDB 2CHT) の系の準備.

反応: コリスミ酸 → プレフェン酸 ([3,3]-Claisen 転位, 分子内・非共有結合触媒)

    C9H2=C8(COO-)-O7-C3H     ...     C9H2-C1 (新しい C-C 結合)
                    |          →      O7=C8 (ケトン), C3=C2 (二重結合が移動)
          C2H=C1(COO-)                 C3-O7 は切れる

2CHT の遷移状態アナログ TSA (Bartlett の oxabicyclic diacid) は, 切れる C3-O7 と
できる C1-C9 の両方を単結合で持つ二環性分子。ここから
  * C8 上の H (TSA では sp3) と
  * C2 (TSA では 2 つの橋頭位の間の CH2) の H 1 つ
を取り除くと, 原子組成がコリスミ酸ジアニオン (C10H8O6 2-) と一致する「遷移状態近傍の推定構造」
になる。反応座標は

    xi = d(C3-O7) - d(C1-C9)     (反応物 ~ -1.7 Å, TS ~ 0, 生成物 ~ +1.5 Å)

原子名 (コリスミ酸の番号付け):
  環 C1..C6, エーテル O7, エノール C8, メチレン C9, C1 のカルボキシ CX1(O11,O12),
  C8 のカルボキシ CX8(O81,O82), C4 の水酸基 O4/HO4, 水素 H2..H6, H91, H92
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cm_mlmm.ligand_ff import ligand_charges_openff  # noqa: E402
from cm_mlmm.structure import (  # noqa: E402
    Ligand, ProteinModel, Rec, fetch_pdb, ligand_from_pdb_block, protonate_protein, split_pdb,
)

log = logging.getLogger(__name__)

PDB_ID = "2CHT"
TSA_SMILES = "C1C2C(C=CC1(CC(O2)C(=O)[O-])C(=O)[O-])O"  # 2 つのカルボキシラートは脱プロトン
# 原子マップ番号 -> 原子名 の対応付き chorismate ジアニオン (OpenFF で型付けする結合グラフ)
CHORISMATE_SMILES = (
    "[CH2:9]=[C:8]([O:7][CH:3]1[CH:2]=[C:1]([C:10](=[O:11])[O-:12])[CH:6]=[CH:5][CH:4]1[OH:13])"
    "[C:14](=[O:15])[O-:16]"
)
MAPNAME = {1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5", 6: "C6", 7: "O7", 8: "C8", 9: "C9",
           10: "CX1", 11: "O11", 12: "O12", 13: "O4", 14: "CX8", 15: "O81", 16: "O82"}
LIG_RESNAME = "CHM"
LIG_CHAIN = "Z"  # 2CHT は A-L 鎖を使うので重ならない ID


def _h_names(names_by_idx: dict[int, str], parent_of_h: dict[int, int]) -> dict[int, str]:
    """水素に親原子に基づく名前 (H2, H91, H92, HO4 ...) を付ける."""
    out, count = {}, {}
    for h, p in sorted(parent_of_h.items()):
        pname = names_by_idx[p]
        base = "HO4" if pname == "O4" else "H" + pname[1:]
        count[base] = count.get(base, 0) + 1
        out[h] = base
    # 同じ親に 2 個ある場合 (C9) は H91, H92
    for base in [b for b, n in count.items() if n > 1]:
        hs = sorted(h for h, b in out.items() if b == base)
        for k, h in enumerate(hs, 1):
            out[h] = f"{base}{k}"
    return out


def ts_guess_from_tsa(lig: Ligand) -> tuple[Ligand, dict[str, str]]:
    """TSA (水素付き) から chorismate の遷移状態近傍構造を作り, 原子名を付け替える."""

    mol = lig.mol
    el = lambda i: mol.GetAtomWithIdx(i).GetSymbol()  # noqa: E731
    nbrs = lambda i: [a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()]  # noqa: E731
    heavy = lambda i: [j for j in nbrs(i) if el(j) != "H"]  # noqa: E731
    hyd = lambda i: [j for j in nbrs(i) if el(j) == "H"]  # noqa: E731

    def is_carboxyl_c(i):
        return el(i) == "C" and sum(el(j) == "O" for j in heavy(i)) == 2

    o7 = next(i for i in range(mol.GetNumAtoms()) if el(i) == "O" and len(heavy(i)) == 2)
    c_a, c_b = heavy(o7)
    c8 = c_a if any(is_carboxyl_c(j) for j in heavy(c_a)) else c_b
    c3 = c_b if c8 == c_a else c_a
    cx8 = next(j for j in heavy(c8) if is_carboxyl_c(j))
    c9 = next(j for j in heavy(c8) if j not in (o7, cx8))
    c1 = next(j for j in heavy(c9) if j != c8)
    cx1 = next(j for j in heavy(c1) if is_carboxyl_c(j))
    c2 = next(j for j in heavy(c1) if j in heavy(c3))
    c4 = next(j for j in heavy(c3) if j not in (o7, c2))
    o4 = next(j for j in heavy(c4) if el(j) == "O")
    c5 = next(j for j in heavy(c4) if j not in (c3, o4))
    c6 = next(j for j in heavy(c5) if j != c4)
    names = {c1: "C1", c2: "C2", c3: "C3", c4: "C4", c5: "C5", c6: "C6", o7: "O7", c8: "C8",
             c9: "C9", cx1: "CX1", cx8: "CX8", o4: "O4"}
    o11, o12 = [j for j in heavy(cx1) if el(j) == "O"]
    o81, o82 = [j for j in heavy(cx8) if el(j) == "O"]
    names.update({o11: "O11", o12: "O12", o81: "O81", o82: "O82"})

    # 取り除く H: C8 上の H と, C2 上の H のうち C9 に近い方
    pos = mol.GetConformer().GetPositions()
    drop = set(hyd(c8))
    h_c2 = hyd(c2)
    drop.add(min(h_c2, key=lambda h: np.linalg.norm(pos[h] - pos[c9])))
    parent = {h: nbrs(h)[0] for h in range(mol.GetNumAtoms()) if el(h) == "H" and h not in drop}
    names.update(_h_names(names, parent))

    keep = [i for i in range(mol.GetNumAtoms()) if i not in drop]
    recs = [
        Rec(names[i], LIG_RESNAME, LIG_CHAIN, lig.recs[0].resseq, el(i), pos[i].copy(), True) for i in keep
    ]
    formula = "".join(sorted(r.element for r in recs))
    assert formula.count("C") == 10 and formula.count("H") == 8 and formula.count("O") == 6, formula
    # MM 力場 (OpenFF) で型付けするための結合グラフは TSA ではなくコリスミ酸のものを使う
    # (C1-C9 は未結合, C3-O7 は結合)。座標は遷移状態近傍のまま。
    cmol = chorismate_mol(recs)
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in cmol.GetBonds()]
    ts = Ligand(recs, bonds, charge=-2, mol=cmol)
    return ts, {v: v for v in names.values()}


def chorismate_mol(recs: list[Rec]):
    """原子名付きの chorismate ジアニオン (RDKit, 水素付き) を recs の原子順・座標で作る."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    m = Chem.AddHs(Chem.MolFromSmiles(CHORISMATE_SMILES))
    names = {a.GetIdx(): MAPNAME[a.GetAtomMapNum()] for a in m.GetAtoms() if a.GetAtomMapNum()}
    parent = {a.GetIdx(): a.GetNeighbors()[0].GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "H"}
    names.update(_h_names(names, parent))
    by_name = {n: i for i, n in names.items()}
    if set(by_name) != {r.name for r in recs}:
        raise RuntimeError(f"atom naming mismatch: {set(by_name) ^ {r.name for r in recs}}")
    m = Chem.RenumberAtoms(m, [by_name[r.name] for r in recs])
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, r in enumerate(recs):
        conf.SetAtomPosition(i, Point3D(*map(float, r.xyz)))
    m.RemoveAllConformers()
    m.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(m)
    return m


def prepare(workdir: str | Path, chain: str = "A", resseq: str = "203", chain_cutoff: float = 12.0,
            ph: float = 7.0) -> tuple[ProteinModel, Ligand, dict[str, float]]:
    """2CHT を取得し, 水素付きタンパク質・遷移状態近傍の基質・基質の MM 部分電荷 (OpenFF/NAGL) を返す."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pdb = fetch_pdb(PDB_ID, workdir)
    block, chains = split_pdb(pdb, ("TSA", chain, resseq), workdir / "protein_in.pdb", chain_cutoff=chain_cutoff)
    protein = protonate_protein(workdir / "protein_in.pdb", ph=ph, cache=workdir / f"protein_H_ph{ph:g}.pdb")
    tsa = ligand_from_pdb_block(block, TSA_SMILES)
    ts, _ = ts_guess_from_tsa(tsa)
    q = ligand_charges_openff(ts)  # NAGL (AM1-BCC 近似) の部分電荷; 力場は OpenFF Sage
    log.info("TS guess: d(C3-O7)=%.2f Å, d(C1-C9)=%.2f Å", *(
        np.linalg.norm(_xyz(ts, a) - _xyz(ts, b)) for a, b in (("C3", "O7"), ("C1", "C9"))
    ))
    return protein, ts, q


def _xyz(lig: Ligand, name: str) -> np.ndarray:
    return next(r.xyz for r in lig.recs if r.name == name)


# 反応座標 xi = d(C3-O7) - d(C1-C9) の (原子名, 係数)
XI_TERMS = [("C3", "O7", 1.0), ("C1", "C9", -1.0)]
XI_REACTANT, XI_PRODUCT = -1.8, 1.5
