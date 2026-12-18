"""配位子の古典力場パラメータ: OpenFF (SMIRNOFF "Sage") + NAGL 部分電荷.

タンパク質・水・イオンは Amber14 / TIP3P-FB, 配位子は OpenFF を
``openmmforcefields.generators.SMIRNOFFTemplateGenerator`` で OpenMM の ``ForceField`` に登録する
(Amber 系のタンパク質力場と OpenFF の配位子を組み合わせる標準的なやり方)。

部分電荷は既定で NAGL の GNN (``openff-gnn-am1bcc-1.0.0.pt``, AM1-BCC を再現するよう学習) を使う。
AmberTools (sqm) が不要で, PyPI だけで環境が閉じる。AmberTools を入れた環境なら
``charge_method="am1bcc"`` で本来の AM1-BCC も選べる。

ML/MM と全原子 ML のどちらでも配位子は ML 領域に入れるので, 配位子内部の結合・角・二面角項は
使われない (openmm-ml が ML 原子間の項を削除する)。効いてくるのは

* ML–MM 間の静電 (配位子の部分電荷 × 周囲の MM 電荷)
* ML–MM 間の LJ (Sage の vdW パラメータ)
* 溶媒和や前処理など, 配位子を MM で扱う場面

である。そのため, 反応の途中構造 (遷移状態近傍など) を扱う場合でも, 力場の型付けには
**化学的に正しい安定分子の結合グラフ** (例: コリスミ酸) を ``Ligand.mol`` に持たせておく。
"""

from __future__ import annotations

import logging

import numpy as np

from .structure import Ligand

log = logging.getLogger(__name__)

SAGE = "openff-2.3.0"  # openff-forcefields に同梱 (openff-2.3.0.offxml)
NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"  # openff-nagl-models に同梱


def openff_molecule(ligand: Ligand, charges: dict[str, float] | None = None, charge_method: str = "nagl"):
    """Ligand (RDKit Mol, 原子順 = recs) を OpenFF Molecule に変換し, 部分電荷を付ける.

    Args:
        charges: 原子名 -> 部分電荷。与えればそれをそのまま使う (合計は形式電荷に補正)。
        charge_method: "nagl" (既定, AmberTools 不要) / "am1bcc" (AmberTools か OpenEye が必要)
            / "gasteiger" (動作確認用)。
    """
    from openff.toolkit import Molecule
    from openff.units import unit
    from rdkit import Chem

    mol = Chem.Mol(ligand.mol)
    if mol.GetNumConformers():
        Chem.AssignStereochemistryFrom3D(mol)
    off = Molecule.from_rdkit(mol, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    if off.n_atoms != len(ligand.recs):
        raise ValueError(f"Ligand.mol has {off.n_atoms} atoms but recs has {len(ligand.recs)}")
    for a, r in zip(off.atoms, ligand.recs):
        if a.symbol != r.element:
            raise ValueError(f"atom order mismatch: {a.symbol} vs {r.name}/{r.element}")
        a.name = r.name
    off.name = ligand.recs[0].resname
    formal = round(off.total_charge.m_as(unit.elementary_charge))
    if formal != ligand.charge:
        raise ValueError(f"formal charge of Ligand.mol ({formal}) != Ligand.charge ({ligand.charge})")

    if charges is not None:
        q = np.array([charges[r.name] for r in ligand.recs], dtype=float)
        q += (ligand.charge - q.sum()) / len(q)
        off.partial_charges = unit.Quantity(q, unit.elementary_charge)
    elif charge_method == "nagl":
        off.assign_partial_charges(NAGL_MODEL)
    else:
        off.assign_partial_charges(charge_method)
    return off


def ligand_charges_openff(ligand: Ligand, charge_method: str = "nagl") -> dict[str, float]:
    """原子名 -> 部分電荷 (既定は NAGL の AM1-BCC 近似)。"""
    from openff.units import unit

    off = openff_molecule(ligand, charge_method=charge_method)
    q = off.partial_charges.m_as(unit.elementary_charge)
    return {r.name: float(x) for r, x in zip(ligand.recs, q)}


def register_ligand(forcefield, ligand: Ligand, charges: dict[str, float] | None = None,
                    small_molecule_ff: str = SAGE, charge_method: str = "nagl"):
    """OpenMM の ForceField に配位子の OpenFF テンプレート生成器を登録する.

    Topology 中の配位子残基は Ligand.bonds の結合グラフで照合されるので,
    ``ligand_topology(ligand)`` で作った残基をそのまま使うこと。
    """
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

    off = openff_molecule(ligand, charges, charge_method)
    gen = SMIRNOFFTemplateGenerator(molecules=[off], forcefield=small_molecule_ff)
    forcefield.registerTemplateGenerator(gen.generator)
    log.info("ligand %s: OpenFF %s, charges=%s (sum %.3f)", off.name, small_molecule_ff,
             "given" if charges is not None else charge_method, float(off.partial_charges.m.sum()))
    return gen


__all__ = ["NAGL_MODEL", "SAGE", "ligand_charges_openff", "openff_molecule", "register_ligand"]
