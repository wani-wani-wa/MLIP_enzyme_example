"""PDB からクラスター (活性部位) モデルを切り出す.

流れ
----
1. `fetch_pdb`            : RCSB から PDB を取得
2. `split_pdb`            : リガンド (HETATM) を取り出し, 近傍鎖 + 結晶水だけのタンパク質 PDB を作る
3. `protonate_protein`    : PDBFixer で欠損原子・水素を付加 (必要なら変異も戻す)
4. `ligand_from_pdb_block`: RDKit でリガンドに結合次数・電荷・水素を付ける
5. `build_cluster`        : 中心から半径 R 以内の残基を丸ごと切り出し, 切断した共有結合を
                            水素でキャップ。Cα とキャップ H を固定原子にする。
                            残基ごとの形式電荷を数えて全電荷を決める。

各原子には chain / resseq / resname / atomname を ASE の per-atom array として持たせ,
`Cluster.index("A:65:C")` のように原子を指定できる。
"""

from __future__ import annotations

import json
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

log = logging.getLogger(__name__)

WATER_NAMES = {"HOH", "WAT", "H2O", "DOD", "TIP3", "SOL"}
LINK_BOND = {"C": 1.09, "N": 1.01, "O": 0.97, "S": 1.34}  # X-H 結合長 (Å)


# --------------------------------------------------------------------------- PDB I/O
@dataclass
class Rec:
    """1 原子分のレコード."""

    name: str
    resname: str
    chain: str
    resseq: str  # 挿入コード込みの文字列 ("65", "52A")
    element: str
    xyz: np.ndarray
    hetero: bool = False

    @property
    def is_h(self) -> bool:
        return self.element == "H"


def fetch_pdb(pdb_id: str, outdir: str | Path) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{pdb_id.upper()}.pdb"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        log.info("downloading %s", url)
        urllib.request.urlretrieve(url, path)
    return path


def _element_of(line: str) -> str:
    el = line[76:78].strip()
    if not el:  # 古い PDB 用: 原子名から推定
        el = "".join(c for c in line[12:16] if c.isalpha())[:1]
    return el.capitalize()


def read_pdb(path: str | Path) -> list[Rec]:
    """最初の MODEL の ATOM/HETATM を読む。altloc は ' ' と 'A' のみ採用。"""
    recs = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if line[16] not in (" ", "A"):
            continue
        recs.append(
            Rec(
                name=line[12:16].strip(),
                resname=line[17:20].strip(),
                chain=line[21],
                resseq=line[22:27].strip(),
                element=_element_of(line),
                xyz=np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
                hetero=line.startswith("HETATM"),
            )
        )
    return recs


def split_pdb(
    pdb_path: str | Path,
    ligand: tuple[str, str, str] | None,
    out_protein: str | Path,
    center: np.ndarray | None = None,
    chain_cutoff: float = 12.0,
) -> tuple[str | None, list[str]]:
    """リガンドの PDB ブロックと, 近傍鎖だけを残したタンパク質 PDB を作る.

    Args:
        ligand: (resname, chain, resseq)。None ならリガンド無し。
        center: 鎖を選ぶ基準座標 (N, 3)。None ならリガンド座標。
        chain_cutoff: この距離以内に原子を持つ鎖を丸ごと残す (鎖を途中で切ると
            PDBFixer が末端を誤認するため, 鎖単位で残す)。
    Returns:
        (リガンドの PDB ブロック (重原子のみ), 残した鎖 ID のリスト)
    """
    lines = Path(pdb_path).read_text().splitlines()
    lig_lines = []
    keep = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")) and line[16] in (" ", "A"):
            if ligand and (line[17:20].strip(), line[21], line[22:27].strip()) == ligand:
                if _element_of(line) != "H":
                    lig_lines.append(line[:16] + " " + line[17:])
                continue
            keep.append(line)
    if ligand and not lig_lines:
        raise ValueError(f"ligand {ligand} not found in {pdb_path}")
    lig_block = "\n".join(lig_lines + ["END"]) if ligand else None

    if center is None:
        if not ligand:
            raise ValueError("center or ligand is required")
        center = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lig_lines])
    center = np.atleast_2d(center)

    chains = set()
    for line in keep:
        if line.startswith("ATOM"):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            if np.min(np.linalg.norm(center - xyz, axis=1)) < chain_cutoff:
                chains.add(line[21])
    out = []
    for line in keep:
        if line[21] not in chains:
            continue
        if line.startswith("HETATM") and line[17:20].strip() not in WATER_NAMES:
            continue  # 他のリガンド・イオンは除く
        out.append(line)
    Path(out_protein).write_text("\n".join(out + ["END"]) + "\n")
    log.info("kept chains %s for protonation", sorted(chains))
    return lig_block, sorted(chains)


def _kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P を Q に重ねる回転 R と並進 t (x' = R x + t)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def graft_residue(
    pdb_in: str | Path,
    pdb_out: str | Path,
    template_pdb: str | Path,
    chain: str,
    resseq: int,
    template_chain: str | None = None,
    template_resseq: int | None = None,
    window: int = 1,
) -> float:
    """別の結晶構造から残基を移植する (変異体を野生型に戻す用途).

    PDBFixer の applyMutations は側鎖をテンプレート配座で置くだけで衝突を避けないため,
    野生型の結晶構造があればそちらから側鎖ごと持ってくる方がよい。
    resseq±window の主鎖 N/CA/C で重ね合わせ, 残基 resseq の重原子を置き換える。

    Returns:
        重ね合わせに使った主鎖原子の RMSD (Å)
    """
    template_chain = template_chain or chain
    template_resseq = template_resseq if template_resseq is not None else resseq
    tgt = read_pdb(pdb_in)
    tpl = read_pdb(template_pdb)

    def bb(recs, ch, center):
        out = {}
        for r in recs:
            if r.chain == ch and r.name in ("N", "CA", "C") and r.resseq.lstrip("-").isdigit():
                k = int(r.resseq) - center
                if abs(k) <= window:
                    out[(k, r.name)] = r.xyz
        return out

    a, b = bb(tpl, template_chain, template_resseq), bb(tgt, chain, resseq)
    keys = sorted(set(a) & set(b))
    P = np.array([a[k] for k in keys])
    Q = np.array([b[k] for k in keys])
    R, t = _kabsch(P, Q)
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))

    new_res = [
        r for r in tpl
        if r.chain == template_chain and r.resseq == str(template_resseq) and not r.is_h
    ]
    lines = Path(pdb_in).read_text().splitlines()
    out, inserted = [], False
    for line in lines:
        if line.startswith(("ATOM", "HETATM")) and line[21] == chain and line[22:27].strip() == str(resseq):
            if not inserted:
                for r in new_res:
                    x = R @ r.xyz + t
                    out.append(
                        f"ATOM  {0:5d} {_pdb_atom_name(r.name, r.element)} {r.resname:>3s} {chain}{resseq:4d}    "
                        f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {r.element:>2s}"
                    )
                inserted = True
            continue
        out.append(line)
    if not inserted:
        raise ValueError(f"residue {chain}:{resseq} not found in {pdb_in}")
    Path(pdb_out).write_text("\n".join(out) + "\n")
    log.info(
        "grafted %s%d from %s (backbone RMSD %.2f Å over %d atoms)",
        new_res[0].resname, resseq, Path(template_pdb).name, rmsd, len(keys),
    )
    return rmsd


@dataclass
class ProteinModel:
    """水素付加済みタンパク質 (+ 結晶水)。recs/bonds は topology の原子順と一致."""

    recs: list[Rec]
    bonds: list[tuple[int, int]]
    topology: object  # openmm.app.Topology
    positions: object  # openmm Quantity (nm)

    def save_pdb(self, path: str | Path) -> None:
        from openmm.app import PDBFile

        with open(path, "w") as fh:
            PDBFile.writeFile(self.topology, self.positions, fh, keepIds=True)


def _model_from_openmm(topology, positions) -> ProteinModel:
    from openmm import unit

    pos = np.array(positions.value_in_unit(unit.angstrom))
    recs = []
    for atom in topology.atoms():
        res = atom.residue
        recs.append(
            Rec(
                name=atom.name,
                resname=res.name,
                chain=res.chain.id,
                resseq=f"{res.id}{res.insertionCode.strip()}",
                element=atom.element.symbol if atom.element else "X",
                xyz=pos[atom.index],
                hetero=res.name in WATER_NAMES,
            )
        )
    bonds = [(b[0].index, b[1].index) for b in topology.bonds()]
    return ProteinModel(recs, bonds, topology, positions)


def protonate_protein(
    pdb_path: str | Path,
    ph: float = 7.0,
    mutations: dict[str, list[str]] | None = None,
    cache: str | Path | None = None,
) -> ProteinModel:
    """PDBFixer で重原子の欠損補完と水素付加を行う.

    Args:
        mutations: {"A": ["MET-96-ARG"]} のような PDBFixer 形式の変異指定
            (側鎖が衝突しやすいので, 可能なら graft_residue を使う)。
        cache: 結果を保存する PDB。入力 PDB・pH・変異が同じならそれを読み直す。
            PDBFixer の水素の向き (メチル基・OH の回転など) は実行ごとに変わるので,
            NEB・US・ONIOM の各ジョブで同じ水素配置を使うために使う。
    """
    import hashlib

    from openmm.app import PDBFile
    from pdbfixer import PDBFixer

    key = None
    if cache is not None:
        cache = Path(cache)
        meta = cache.with_suffix(".json")
        key = {"input_sha256": hashlib.sha256(Path(pdb_path).read_bytes()).hexdigest(), "ph": float(ph),
               "mutations": mutations or {}}
        if cache.exists() and meta.exists() and json.loads(meta.read_text()) == key:
            pdb = PDBFile(str(cache))
            log.info("protonated structure reused from %s (delete it to redo PDBFixer)", cache)
            return _model_from_openmm(pdb.topology, pdb.positions)

    fixer = PDBFixer(filename=str(pdb_path))
    for chain, muts in (mutations or {}).items():
        log.info("applying mutations %s on chain %s", muts, chain)
        fixer.applyMutations(muts, chain)
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # 欠損ループは作らない
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=True)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    model = _model_from_openmm(fixer.topology, fixer.positions)
    if cache is not None:
        model.save_pdb(cache)
        cache.with_suffix(".json").write_text(json.dumps(key, indent=1))
        # 保存した PDB を読み直したものを返す (初回と 2 回目以降で座標の丸めまで同じにする)
        pdb = PDBFile(str(cache))
        return _model_from_openmm(pdb.topology, pdb.positions)
    return model


# --------------------------------------------------------------------------- ligand
@dataclass
class Ligand:
    recs: list[Rec]
    bonds: list[tuple[int, int]]
    charge: int
    mol: object  # RDKit Mol (水素付き, 座標付き)


def ligand_from_pdb_block(block: str, smiles: str) -> Ligand:
    """PDB の重原子座標に, SMILES テンプレートから結合次数・形式電荷を与えて水素を付ける.

    SMILES には目的のプロトン化状態をそのまま書く (例: カルボン酸は C(=O)[O-])。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    raw = Chem.MolFromPDBBlock(block, removeHs=True, proximityBonding=True)
    if raw is None:
        raise ValueError("RDKit could not parse the ligand block")
    tmpl = Chem.MolFromSmiles(smiles)
    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, raw)
    molh = Chem.AddHs(mol, addCoords=True)

    info0 = raw.GetAtomWithIdx(0).GetPDBResidueInfo()
    resname, chain, resseq = info0.GetResidueName().strip(), info0.GetChainId(), str(info0.GetResidueNumber())
    conf = molh.GetConformer()
    recs = []
    nh = 0
    for a in molh.GetAtoms():
        ri = a.GetPDBResidueInfo()
        if a.GetSymbol() == "H" and (ri is None or a.GetIdx() >= mol.GetNumAtoms()):
            nh += 1
            name = f"H{nh}"
        else:
            name = ri.GetName().strip()
        p = conf.GetAtomPosition(a.GetIdx())
        recs.append(Rec(name, resname, chain, resseq, a.GetSymbol(), np.array([p.x, p.y, p.z]), True))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molh.GetBonds()]
    charge = Chem.GetFormalCharge(molh)
    return Ligand(recs, bonds, charge, molh)


# --------------------------------------------------------------------------- charges
def residue_charge(resname: str, names: set[str], disulfide: bool = False) -> int:
    """PDBFixer/OpenMM の水素名から残基の形式電荷を数える (標準残基のみ)."""
    q = 0
    if resname == "ARG":
        q += 1
    elif resname == "LYS" and "HZ3" in names:
        q += 1
    elif resname == "HIS" and {"HD1", "HE2"} <= names:
        q += 1
    elif resname == "ASP" and "HD2" not in names:
        q -= 1
    elif resname == "GLU" and "HE2" not in names:
        q -= 1
    elif resname == "CYS" and "HG" not in names and not disulfide:
        q -= 1
    elif resname == "TYR" and "HH" not in names:
        q -= 1
    if "N" in names and {"H2", "H3"} <= names:  # N 末端 NH3+ (OpenMM の命名: H, H2, H3)
        q += 1
    if "OXT" in names:  # C 末端 COO-
        q -= 1
    return q


# --------------------------------------------------------------------------- cluster
@dataclass
class Cluster:
    atoms: Atoms
    frozen: list[int]
    charge_table: dict[str, int] = field(default_factory=dict)

    def index(self, spec: str) -> int:
        """"A:65:C" (chain:resseq:atomname) で原子インデックスを返す."""
        chain, resseq, name = spec.split(":")
        a = self.atoms.arrays
        hit = np.nonzero((a["chain"] == chain) & (a["resseq"] == resseq) & (a["atomname"] == name))[0]
        if len(hit) != 1:
            raise KeyError(f"{spec}: {len(hit)} matches")
        return int(hit[0])

    def residue_indices(self, chain: str, resseq: str) -> list[int]:
        a = self.atoms.arrays
        return np.nonzero((a["chain"] == chain) & (a["resseq"] == resseq))[0].tolist()

    def save(self, outdir: str | Path, stem: str = "cluster") -> None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        from ase.io import write

        write(outdir / f"{stem}.xyz", self.atoms, format="extxyz")
        write_pdb(outdir / f"{stem}.pdb", self.atoms)
        meta = {
            "natoms": len(self.atoms),
            "charge": int(self.atoms.info["charge"]),
            "spin": int(self.atoms.info["spin"]),
            "frozen": self.frozen,
            "charge_table": self.charge_table,
        }
        (outdir / f"{stem}.json").write_text(json.dumps(meta, indent=1))


def build_cluster(
    protein: ProteinModel,
    center: np.ndarray,
    radius: float = 4.5,
    ligand: Ligand | None = None,
    include: list[tuple[str, str]] = (),
    exclude: list[tuple[str, str]] = (),
    include_waters: bool = True,
    fill_gaps: bool = True,
    spin: int = 1,
    residue_charges: dict[str, int] | None = None,
) -> Cluster:
    """中心座標から radius 以内に重原子を持つ残基を丸ごと切り出す.

    * 切れた共有結合は境界原子側に H を置いてキャップする (C-H 1.09 Å, N-H 1.01 Å)。
    * 固定原子: 全アミノ酸残基の CA とキャップ H (結晶構造の骨格を保つ Himo 流の近似)。
    * fill_gaps: i と i+2 が選ばれていれば i+1 も入れる (短い切れ端を作らない)。
    * residue_charges: {残基名: 形式電荷} で非標準残基 (配位子, NA, CL など) の電荷を与える。
    """
    residue_charges = {"NA": 1, "K": 1, "CL": -1, "MG": 2, "CA2": 2, **(residue_charges or {})}
    recs, bonds = protein.recs, protein.bonds
    center = np.atleast_2d(center)
    resid_of = [(r.chain, r.resseq) for r in recs]
    by_res: dict[tuple[str, str], list[int]] = {}
    for i, key in enumerate(resid_of):
        by_res.setdefault(key, []).append(i)

    selected = set(map(tuple, include))
    for key, idx in by_res.items():
        heavy = [i for i in idx if not recs[i].is_h]
        if not heavy:
            continue
        is_water = recs[idx[0]].resname in WATER_NAMES
        if is_water and not include_waters:
            continue
        xyz = np.array([recs[i].xyz for i in heavy])
        dmin = np.min(np.linalg.norm(xyz[:, None] - center[None], axis=-1))
        if dmin <= radius:
            selected.add(key)
    selected -= set(map(tuple, exclude))

    if fill_gaps:
        def _num(s):
            return int("".join(c for c in s if c.isdigit() or c == "-"))

        aa_keys = [k for k in by_res if recs[by_res[k][0]].resname not in WATER_NAMES]
        sel_num = {(c, _num(s)) for c, s in selected if (c, s) in aa_keys}
        for c, s in aa_keys:
            n = _num(s)
            if (c, s) not in selected and (c, n - 1) in sel_num and (c, n + 1) in sel_num:
                selected.add((c, s))

    keep = sorted(i for key in selected for i in by_res.get(key, []))
    keep_set = set(keep)

    # 共有結合の切断箇所をキャップ
    links = []  # (inside index, outside index)
    for a, b in bonds:
        if (a in keep_set) != (b in keep_set):
            ins, out = (a, b) if a in keep_set else (b, a)
            links.append((ins, out))

    symbols, pos, chain, resseq, resname, atomname = [], [], [], [], [], []
    frozen = []
    old2new = {}
    for i in keep:
        r = recs[i]
        old2new[i] = len(symbols)
        if r.name == "CA" and r.resname not in WATER_NAMES:
            frozen.append(len(symbols))
        symbols.append(r.element)
        pos.append(r.xyz)
        chain.append(r.chain)
        resseq.append(r.resseq)
        resname.append(r.resname)
        atomname.append(r.name)
    for k, (ins, out) in enumerate(links):
        r = recs[ins]
        v = recs[out].xyz - r.xyz
        frozen.append(len(symbols))
        symbols.append("H")
        pos.append(r.xyz + v / np.linalg.norm(v) * LINK_BOND.get(r.element, 1.09))
        chain.append(r.chain)
        resseq.append(r.resseq)
        resname.append(r.resname)
        atomname.append(f"HL{k}")

    # 残基ごとの電荷
    charge_table = {}
    total = 0
    disulf = {i for a, b in bonds for i in (a, b) if recs[a].name == "SG" and recs[b].name == "SG"}
    for key in sorted(selected, key=lambda k: (k[0], k[1])):
        idx = by_res[key]
        rn = recs[idx[0]].resname
        if rn in WATER_NAMES:
            continue
        if residue_charges and rn in residue_charges:  # 配位子・イオンなど非標準残基
            q = residue_charges[rn]
        else:
            q = residue_charge(rn, {recs[i].name for i in idx}, any(i in disulf for i in idx))
        if q:
            charge_table[f"{rn}{key[1]}:{key[0]}"] = q
        total += q

    if ligand is not None:
        for r in ligand.recs:
            symbols.append(r.element)
            pos.append(r.xyz)
            chain.append(r.chain)
            resseq.append(r.resseq)
            resname.append(r.resname)
            atomname.append(r.name)
        charge_table[f"{ligand.recs[0].resname}{ligand.recs[0].resseq}:{ligand.recs[0].chain} (ligand)"] = ligand.charge
        total += ligand.charge

    atoms = Atoms(symbols=symbols, positions=np.array(pos))
    atoms.set_array("chain", np.array(chain, dtype="U2"))
    atoms.set_array("resseq", np.array(resseq, dtype="U6"))
    atoms.set_array("resname", np.array(resname, dtype="U4"))
    atoms.set_array("atomname", np.array(atomname, dtype="U5"))
    atoms.info["charge"] = int(total)
    atoms.info["spin"] = int(spin)
    check_electron_parity(atoms)

    n_res = sum(1 for k in selected if recs[by_res[k][0]].resname not in WATER_NAMES)
    n_wat = len(selected) - n_res
    log.info(
        "cluster: %d atoms (%d residues, %d waters, %d caps), charge %+d, %d frozen",
        len(atoms), n_res, n_wat, len(links), total, len(frozen),
    )
    return Cluster(atoms, frozen, charge_table)


def check_electron_parity(atoms: Atoms) -> None:
    """電子数とスピン多重度の偶奇が合うか確認する (電荷の数え間違いの検出用)."""
    n_elec = int(atoms.numbers.sum()) - int(atoms.info.get("charge", 0))
    unpaired = int(atoms.info.get("spin", 1)) - 1
    if (n_elec - unpaired) % 2:
        raise ValueError(
            f"electron count {n_elec} is inconsistent with spin multiplicity "
            f"{atoms.info.get('spin', 1)}: check protonation states / charge"
        )


def write_pdb(path: str | Path, atoms: Atoms) -> None:
    """残基情報付きで PDB を書く (PyMOL / CueMol で見る用)."""
    a = atoms.arrays
    lines = []
    for i, (sym, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions)):
        name = a["atomname"][i] if "atomname" in a else sym
        resn = a["resname"][i] if "resname" in a else "UNK"
        ch = a["chain"][i] if "chain" in a else "A"
        rs = a["resseq"][i] if "resseq" in a else "1"
        num = "".join(c for c in rs if c.isdigit() or c == "-") or "1"
        icode = "".join(c for c in rs if c.isalpha())[:1]
        rec = "HETATM" if resn not in _AA else "ATOM  "
        nm = _pdb_atom_name(name, sym)
        lines.append(
            f"{rec}{(i + 1) % 100000:5d} {nm} {resn:>3s} {ch[:1]}{int(num) % 10000:4d}{icode:1s}   "
            f"{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {sym:>2s}"
        )
    Path(path).write_text("\n".join(lines + ["END"]) + "\n")


def _pdb_atom_name(name: str, element: str) -> str:
    """PDB の原子名欄 (13-16 桁) の書式: 1 文字元素で 4 文字未満なら 14 桁目から."""
    return f" {name:<3s}" if len(name) < 4 and len(element) == 1 else f"{name:<4s}"


_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}


def atoms_from_recs(recs: list[Rec], charge: int = 0, spin: int = 1) -> Atoms:
    atoms = Atoms(symbols=[r.element for r in recs], positions=np.array([r.xyz for r in recs]))
    atoms.set_array("chain", np.array([r.chain for r in recs], dtype="U2"))
    atoms.set_array("resseq", np.array([r.resseq for r in recs], dtype="U6"))
    atoms.set_array("resname", np.array([r.resname for r in recs], dtype="U4"))
    atoms.set_array("atomname", np.array([r.name for r in recs], dtype="U5"))
    atoms.info.update(charge=int(charge), spin=int(spin))
    check_electron_parity(atoms)
    return atoms


__all__ = [
    "Cluster", "Ligand", "ProteinModel", "Rec", "atomic_numbers", "atoms_from_recs", "build_cluster",
    "check_electron_parity", "fetch_pdb", "graft_residue", "ligand_from_pdb_block", "protonate_protein",
    "read_pdb", "residue_charge", "split_pdb", "write_pdb",
]
