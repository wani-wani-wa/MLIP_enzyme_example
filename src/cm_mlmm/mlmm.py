"""OpenMM による ML/MM 分子動力学 (MD エンジン = OpenMM, ML ポテンシャル = UMA).

構成
----
* MM 部分: タンパク質 Amber14, 水 TIP3P-FB, 配位子 OpenFF Sage (NAGL 電荷) を OpenMM の CUDA プラットフォームで計算。
* ML 部分 (反応する原子群): UMA (fairchem) を openmm-ml の ``MLPotential("ase")`` 経由で
  ``openmm.PythonForce`` として結合 (mechanical embedding)。
  - ML 領域内の相互作用 (結合・非結合・静電) はすべて UMA が担う。
  - ML–MM 間は MM 力場の LJ と点電荷で計算する (ML 原子の MM 電荷は固定)。
  - 共有結合を切る場合は openmm-ml が link-atom (仮想サイトの H) を自動で置く。
  - embedding="emle" では ML–MM の静電を EMLE (openmm-ml 1.9 の emle-1.0; ML 電荷の予測と分極) で計算する。
    ML 原子の MM 電荷は 0 になり, ML–MM の静電は EMLE のカットオフ (MM と同じ) の内側だけになる。
    openmm-ml 1.9 の EMLE は link-atom に対応していないので, 側鎖を ML に入れない (基質 (+ 水) だけ)。
* 反応座標は ``CustomCVForce`` で調和バイアスをかけ, umbrella sampling + WHAM で
  自由エネルギー (PMF) を得る。

UMA Nitro は「組成・電荷・スピン固定」の 1 系に CUDA graph を作るので,
ML 領域の原子集合を固定する ML/MM MD とは相性がよい。
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from . import EV_TO_KCAL
from .ligand_ff import ligand_charges_openff, register_ligand
from .mdout import md_output
from .structure import Ligand, ProteinModel, check_electron_parity, residue_charge

log = logging.getLogger(__name__)

KJ_TO_KCAL = 1 / 4.184
KB_KJ = 0.0083144626  # kJ/mol/K

AMBER_FILES = ("amber14-all.xml", "amber14/tip3pfb.xml")
SOLVATE_SEED = 20261213  # イオンの置き場所 (solvate)
BACKBONE = {"N", "H", "CA", "HA", "HA2", "HA3", "C", "O", "OXT", "H2", "H3"}

# =========================================================================== 配位子 (OpenFF; ligand_ff.py)
def ligand_topology(lig: Ligand):
    from openmm import Vec3, app, unit

    top = app.Topology()
    ch = top.addChain(lig.recs[0].chain)
    res = top.addResidue(lig.recs[0].resname, ch, id=lig.recs[0].resseq)
    atoms = [top.addAtom(r.name, app.Element.getBySymbol(r.element), res) for r in lig.recs]
    for a, b in lig.bonds:
        top.addBond(atoms[a], atoms[b])
    pos = [Vec3(*(r.xyz / 10.0)) for r in lig.recs] * unit.nanometer
    return top, pos


# =========================================================================== ML 領域の選択
def select_atoms(topology, selections: list[str]) -> list[int]:
    """ML 領域を文字列で指定する.

    * ``"A:66"``        残基 A66 の全原子
    * ``"A:96:sc"``     側鎖のみ (CA-CB 結合で切断し link-atom を置く)
    * ``"A:64:C,O"``    指定した原子のみ
    * ``"L:203"``       配位子 (鎖 L, 残基番号 203)
    """
    out = set()
    for sel in selections:
        parts = sel.split(":")
        chain, resseq = parts[0], parts[1]
        mode = parts[2] if len(parts) > 2 else "all"
        found = False
        for res in topology.residues():
            if res.chain.id != chain or str(res.id).strip() != resseq:
                continue
            found = True
            for atom in res.atoms():
                if mode == "all":
                    out.add(atom.index)
                elif mode == "sc":
                    if atom.name not in BACKBONE:
                        out.add(atom.index)
                elif atom.name in mode.split(","):
                    out.add(atom.index)
        if not found:
            raise KeyError(f"residue {chain}:{resseq} not found")
    return sorted(out)


def ml_region_charge(topology, ml_atoms: list[int], ligand_charges: dict[str, int] | None = None) -> tuple[int, dict]:
    """ML 領域の全電荷を残基ごとの形式電荷の和として数える.

    標準残基は (ML に入っている原子名の集合で) residue_charge を使う。
    ligand_charges: {残基名: 形式電荷}。
    """
    ligand_charges = ligand_charges or {}
    sel = set(ml_atoms)
    table, total = {}, 0
    for res in topology.residues():
        names = {a.name for a in res.atoms() if a.index in sel}
        if not names:
            continue
        if res.name in ligand_charges:
            if len(names) != len(list(res.atoms())):
                raise ValueError(f"ligand {res.name} must be entirely in the ML region")
            q = ligand_charges[res.name]
        elif res.name in ("HOH", "WAT", "NA", "CL", "K"):
            q = {"NA": 1, "K": 1, "CL": -1}.get(res.name, 0)
        else:
            q = residue_charge(res.name, names)
        if q:
            table[f"{res.name}{res.id}:{res.chain.id}"] = q
        total += q
    return total, table


# =========================================================================== ML/MM 系の構築
@dataclass
class MLMMSystem:
    topology: object
    positions: object  # Quantity (nm), 仮想サイト込み
    system: object
    ml_atoms: list[int]  # ML 原子 (link-atom を含まない)
    ml_charge: int
    ml_spin: int
    charge_table: dict = field(default_factory=dict)
    n_caps: int = 0
    cap_atoms: list[int] = field(default_factory=list)  # link-atom (仮想サイトの H) の原子番号
    embedding: str = "mechanical"  # ML–MM の静電: mechanical / emle
    _sim: object = None
    _bias: dict = field(default_factory=dict)
    _scale: dict = field(default_factory=dict)  # CV の内部単位 -> 表示単位 (nm -> Å は 10, 無次元は 1)
    outputs: object = None  # mdout.OutputSettings (トラジェクトリとログ; None なら書かない)

    @property
    def periodic(self) -> bool:
        """周期境界の系か (全原子 ML の droplet/whole は非周期)。"""
        return self.topology.getPeriodicBoxVectors() is not None

    # ------------------------------------------------------------------ 原子指定
    def index(self, spec: str) -> int:
        """"A:65:C" のように chain:resseq:atomname で原子番号を返す."""
        chain, resseq, name = spec.split(":")
        hits = [
            a.index for a in self.topology.atoms()
            if a.residue.chain.id == chain and str(a.residue.id).strip() == resseq and a.name == name
        ]
        if len(hits) != 1:
            raise KeyError(f"{spec}: {len(hits)} matches")
        return hits[0]

    # ------------------------------------------------------------------ バイアス
    def add_cv_bias(self, name: str, terms: list[tuple[int, int, float]] | None = None, k_kj_per_A2: float = 1500.0,
                    cv_force=None, scale: float = 10.0) -> None:
        """CV に 0.5 k (CV - CV0)^2 をかける (Simulation 作成前に呼ぶ).

        terms: CV = Σ c d(i,j) (Å で扱う)。cv_force: 任意の CV の OpenMM Force (例: 配位数, 無次元)。
        scale: CV の内部単位から表示単位への倍率 (距離 nm -> Å は 10, 無次元は 1)。
        k と中心は表示単位で与える (k は kJ/mol / 表示単位^2)。
        """
        import openmm as mm

        if cv_force is None:
            expr = " + ".join(f"({c})*distance(p{2 * n + 1},p{2 * n + 2})" for n, (_, _, c) in enumerate(terms))
            cv_force = mm.CustomCompoundBondForce(2 * len(terms), expr)
            cv_force.addBond([int(x) for i, j, _ in terms for x in (i, j)], [])
            cv_force.setUsesPeriodicBoundaryConditions(self.periodic)
            scale = 10.0
        bias = mm.CustomCVForce(f"0.5*k_{name}*({name}-{name}0)^2")
        bias.addGlobalParameter(f"k_{name}", k_kj_per_A2 * scale ** 2)
        bias.addGlobalParameter(f"{name}0", 0.0)
        bias.addCollectiveVariable(name, cv_force)
        self.system.addForce(bias)
        self._bias[name] = bias
        self._scale[name] = scale

    def add_position_restraints(self, atoms: list[int], k_kj_per_nm2: float = 1000.0) -> None:
        """重原子の位置拘束 (平衡化用, 大域パラメータ k_pos で強さを変える)."""
        import openmm as mm

        d2 = "periodicdistance(x,y,z,x0,y0,z0)^2" if self.periodic else "((x-x0)^2+(y-y0)^2+(z-z0)^2)"
        f = mm.CustomExternalForce(f"0.5*k_pos*{d2}")
        f.addGlobalParameter("k_pos", k_kj_per_nm2)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
        pos = self.positions
        for i in atoms:
            f.addParticle(i, list(pos[i].value_in_unit(_nm())))
        self.system.addForce(f)

    # ------------------------------------------------------------------ シミュレーション
    def simulation(
        self,
        temperature: float = 300.0,
        dt_fs: float = 1.0,
        friction_ps: float = 1.0,
        pressure_bar: float | None = 1.0,
        platform: str = "CUDA",
        precision: str = "mixed",
        barostat_interval: int = 25,
    ):
        """OpenMM の Simulation を作る. pressure_bar=None で NVT (非周期の系は常に NVT)."""
        import openmm as mm
        from openmm import app, unit

        if self._sim is not None:
            return self._sim
        if pressure_bar and not self.periodic:
            log.warning("non-periodic system: running NVT (pressure %.1f bar ignored)", pressure_bar)
        if pressure_bar and self.periodic:
            self.system.addForce(mm.MonteCarloBarostat(
                pressure_bar * unit.bar, temperature * unit.kelvin, int(barostat_interval)))
        log.info("ensemble: %s, T = %.1f K, dt = %.2f fs, friction = %.2f /ps, platform %s (%s)",
                 "NPT %.2f bar" % pressure_bar if pressure_bar and self.periodic else "NVT",
                 temperature, dt_fs, friction_ps, platform, precision)
        integ = mm.LangevinMiddleIntegrator(
            temperature * unit.kelvin, friction_ps / unit.picosecond, dt_fs * unit.femtosecond
        )
        plat = mm.Platform.getPlatformByName(platform)
        props = {"Precision": precision} if platform in ("CUDA", "OpenCL", "HIP") else {}
        sim = app.Simulation(self.topology, self.system, integ, plat, props)
        sim.context.setPositions(self.positions)
        sim.context.computeVirtualSites()
        self._sim = sim
        self.temperature = temperature
        log.info("OpenMM platform: %s", sim.context.getPlatform().getName())
        return sim

    def cv_value(self, name: str) -> float:
        """現在の CV の値 (表示単位: 距離は Å)."""
        return self._bias[name].getCollectiveVariableValues(self._sim.context)[0] * self._scale.get(name, 10.0)

    def set_bias(self, name: str, center_A: float, k_kj_per_A2: float | None = None) -> None:
        """中心と力の定数を表示単位で変える (距離の CV なら Å と kJ/mol/Å^2)。"""
        ctx = self._sim.context
        sc = self._scale.get(name, 10.0)
        ctx.setParameter(f"{name}0", center_A / sc)
        if k_kj_per_A2 is not None:
            ctx.setParameter(f"k_{name}", k_kj_per_A2 * sc ** 2)

    def save_pdb(self, path: str | Path) -> None:
        from openmm.app import PDBFile

        st = self._sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        with open(path, "w") as fh:
            PDBFile.writeFile(self.topology, st.getPositions(), fh, keepIds=True)

    def ml_snapshot(self) -> Atoms:
        """ML 領域を ASE Atoms で返す (UMA が見ているのと同じ: link-atom の H を含む).

        各原子に chain / resseq / resname / atomname を付ける (link H は resname "LNK")。
        これは真空中の「切り出した ML 領域」なので, 他の MLIP や DFT との比較にそのまま使える。
        """
        st = self._sim.context.getState(getPositions=True)
        pos = st.getPositions(asNumpy=True).value_in_unit(_nm()) * 10.0
        atoms = list(self.topology.atoms())
        idx = list(self.ml_atoms) + list(self.cap_atoms)
        a = Atoms(symbols=[atoms[i].element.symbol for i in idx], positions=pos[idx])
        meta = {"chain": [], "resseq": [], "resname": [], "atomname": []}
        for k, i in enumerate(idx):
            at = atoms[i]
            is_cap = k >= len(self.ml_atoms)
            meta["chain"].append(at.residue.chain.id[:2])
            meta["resseq"].append(str(at.residue.id).strip())
            meta["resname"].append("LNK" if is_cap else at.residue.name)
            meta["atomname"].append(f"HL{k - len(self.ml_atoms)}" if is_cap else at.name)
        for key, dt in (("chain", "U2"), ("resseq", "U6"), ("resname", "U4"), ("atomname", "U5")):
            a.set_array(key, np.array(meta[key], dtype=dt))
        a.info.update(charge=self.ml_charge, spin=self.ml_spin)
        return a


def _nm():
    from openmm import unit

    return unit.nanometer


def solvate(
    protein: ProteinModel | None,
    ligand: Ligand | None,
    ligand_charges: dict[str, float] | None = None,
    padding_nm: float = 1.0,
    ionic_strength_M: float = 0.15,
    box_shape: str = "dodecahedron",
):
    """タンパク質 (+配位子) を水とイオンで溶媒和する. Returns: (Modeller, ForceField, {配位子名: 形式電荷}).

    力場: タンパク質 Amber14, 水 TIP3P-FB, 配位子 OpenFF Sage (部分電荷は ligand_charges か NAGL)。
    """
    from openmm import app, unit

    ff = app.ForceField(*AMBER_FILES)
    lig_formal = {}
    if ligand is not None:
        register_ligand(ff, ligand, ligand_charges)  # OpenFF Sage + NAGL 電荷
        lig_formal[ligand.recs[0].resname] = ligand.charge
        ltop, lpos = ligand_topology(ligand)
    if protein is not None:
        modeller = app.Modeller(protein.topology, protein.positions)
        if ligand is not None:
            modeller.add(ltop, lpos)
    else:
        modeller = app.Modeller(ltop, lpos)
    t0 = time.perf_counter()
    # Modeller はイオンに置き換える水を random.choice で選ぶ: 乱数を固定して, 作り直した系が同じになるようにする
    # (--resume でチェックポイントを読むには System が元と同じでなければならない)
    rng_state = random.getstate()
    random.seed(SOLVATE_SEED)
    try:
        modeller.addSolvent(
            ff, model="tip3p", padding=padding_nm * unit.nanometer,
            ionicStrength=ionic_strength_M * unit.molar, boxShape=box_shape,
        )
    finally:
        random.setstate(rng_state)
    log.info("solvated: %d atoms (%.1f s)", modeller.topology.getNumAtoms(), time.perf_counter() - t0)
    return modeller, ff, lig_formal


def minimize_energy(sysobj: "MLMMSystem", max_iters: int) -> None:
    """エネルギー最小化。EMLE では 10 反復ずつ区切る。

    EMLE の ML–MM 静電は, 負の MM 電荷が ML 原子に近づくと (LJ の反発の無い H など) 際限なく下がる。
    L-BFGS が一度に大きく進むとそこへ踏み込んで NaN になることがあった (toy 計算機の水中で数回に 1 回)。
    区切って L-BFGS の履歴を捨てると一歩が小さくなり, 起きなくなった。maxIterations=0 (収束まで) はそのまま。
    """
    sim = sysobj._sim
    if sysobj.embedding != "emle" or max_iters <= 0:
        sim.minimizeEnergy(maxIterations=max_iters)
        return
    done = 0
    while done < max_iters:
        n = min(10, max_iters - done)
        sim.minimizeEnergy(maxIterations=n)
        done += n


def _compute_emle(state, atomicNumbers, mlCharge, mmCharges, mlIndices, mmIndices, periodic, device, dtype, model,
                  energyScale):
    """openmm-ml 1.9 の ``emleembedding._computeEMLE`` と同じ計算で, 力の単位だけを直したもの。

    元の関数は座標を Å で EMLE に渡し, 勾配 (kJ/mol/Å) をそのまま返すが, PythonForce が期待するのは
    kJ/mol/nm なので力が 1/10 になる (数値微分と比べて確認; openmm-ml main ea8dacd でも同じ)。ここでは × 10 する。
    """
    import torch
    from openmm import unit

    positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    pos = torch.tensor(positions, dtype=dtype, device=device, requires_grad=True)
    cell = None
    if periodic:
        cell = torch.tensor(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom), dtype=dtype,
                            device=device)
    energy = energyScale * model(atomicNumbers, mmCharges, pos[mlIndices], pos[mmIndices], cell, mlCharge,
                                 preprocess=True, use_switching_function=True)
    energy = energy.sum()
    energy.backward(retain_graph=True)  # openmm-ml と同じ (retain_graph が要る)
    return energy.item(), (-10.0 * pos.grad).numpy(force=True)  # kJ/mol/Å -> kJ/mol/nm


def build_mlmm_system(
    calc,
    ml_selection: list[str],
    protein: ProteinModel | None = None,
    ligand: Ligand | None = None,
    ligand_charges: dict[str, float] | None = None,
    spin: int = 1,
    padding_nm: float = 1.0,
    ionic_strength_M: float = 0.15,
    box_shape: str = "dodecahedron",
    outdir: str | Path | None = None,
    cutoff_nm: float = 1.0,
    constraints: str | None = "HBonds",
    extra_ml_fn=None,
    embedding: str = "mechanical",
    emle_method: str = "electrostatic",
    device: str = "cuda",
) -> MLMMSystem:
    """溶媒和した ML/MM 系を作る.

    Args:
        calc: UMA の ASE 計算機 (make_calculator で作ったもの)。
        ml_selection: select_atoms の書式で ML 領域を指定。
        protein: None なら配位子だけを水に溶かす (酵素なしの参照計算)。
        ligand_charges: 配位子の MM 部分電荷 (原子名 -> 電荷; ML–MM 静電に使う)。None なら NAGL (AM1-BCC 近似)。
        cutoff_nm: MM の実空間カットオフ (PME)。
        constraints: MM 部分の結合拘束 "HBonds" / "AllBonds" / "HAngles" / None
            (ML 領域内の拘束は openmm-ml が外すので, ML 原子の H は拘束されない)。
        extra_ml_fn: 溶媒和した後に ML 領域へ足す原子を決める関数 f(topology, 座標 [Å], ml_selection の原子) -> 原子番号。
            ポケットの側鎖・水を距離で選ぶ (pocket.select_pocket) のに使う。
        embedding: "mechanical" (ML 原子の固定 MM 電荷) / "emle" (openmm-ml の EMLE, モデル emle-1.0)。
        emle_method: EMLE の方法 "electrostatic" (静的 + 誘起) / "nonpol" (静的だけ)。
        device: EMLE の torch デバイス。
    """
    import openmm as mm
    from openmm import app, unit
    from openmmml import MLPotential
    from openmmml.embeddings.utilities import findLinkBonds

    modeller, ff, lig_formal = solvate(protein, ligand, ligand_charges, padding_nm, ionic_strength_M, box_shape)
    top = modeller.topology

    mm_system = ff.createSystem(
        top, nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * unit.nanometer,
        constraints=None if constraints in (None, "None", "none") else getattr(app, constraints), rigidWater=True,
    )

    ml_atoms = select_atoms(top, ml_selection)
    if extra_ml_fn is not None:
        xyz = np.array(modeller.positions.value_in_unit(unit.angstrom))
        ml_atoms = sorted(set(ml_atoms) | set(extra_ml_fn(top, xyz, list(ml_atoms))))
    q, table = ml_region_charge(top, ml_atoms, lig_formal)
    links = findLinkBonds(top, ml_atoms)
    all_atoms = list(top.atoms())
    ase_atoms = Atoms(
        numbers=[all_atoms[i].element.atomic_number for i in ml_atoms] + [1] * len(links),
        pbc=False,  # UMA omol は非周期で学習されている。ML 領域は箱の中で連続した座標のまま渡される
    )
    ase_atoms.info.update(charge=int(q), spin=int(spin))
    check_electron_parity(ase_atoms)
    ase_atoms.calc = calc
    log.info(
        "ML region: %d atoms + %d link H, charge %+d, spin %d  %s",
        len(ml_atoms), len(links), q, spin, table,
    )

    if embedding == "mechanical":
        # UMA は非周期 (pbc=False) で使うので "long-range ではない" 扱い。ML-ML 間の MM 静電は
        # 電荷積 0 の exception になり, PME の逆空間側も OpenMM が除外補正する。
        # ML 領域と「自分自身の周期像」との静電だけは MM 電荷で残る (通常の MM と同じ扱い)。
        # 注: mlLongRange=True (像との項も差し引く) は link-atom があると openmm-ml 1.9 で
        #     粒子数不一致のエラーになるため使わない。
        embed_args = {"mlLongRange": False}
    elif embedding == "emle":
        if links:
            raise ValueError(
                f"--embedding emle: the ML region has {len(links)} bonds to MM atoms (side chains), but openmm-ml 1.9 "
                "EMLE does not support link atoms. Keep side chains out of the ML region (e.g. pocket_cutoff = 0, "
                "neutral_cutoff = 0, charge_extend = 0, no_neutral = true; see configs/emle.toml)")
        try:
            import emle  # noqa: F401
        except ImportError as e:
            raise ImportError("--embedding emle needs emle-engine: uv sync --group emle") from e
        # ML–MM の LJ は MM のまま, 静電は EMLE (ML 原子の MM 電荷は 0 になる)。カットオフは NonbondedForce と同じ
        embed_args = {"embedding": "emle-1.0", "method": emle_method, "device": device}
        log.info("ML/MM embedding: EMLE (emle-1.0, %s, %s)", emle_method, device)
        # EMLE は MM 原子を最小像で探すので, 箱の幅の半分が カットオフ + ML 領域の半径 より狭いと取りこぼす
        box = np.array(top.getPeriodicBoxVectors().value_in_unit(unit.angstrom))
        vol = abs(np.dot(box[0], np.cross(box[1], box[2])))
        half = min(vol / np.linalg.norm(np.cross(box[(k + 1) % 3], box[(k + 2) % 3])) for k in range(3)) / 2
        mlx = np.array(modeller.positions.value_in_unit(unit.angstrom))[ml_atoms]
        need = 10 * cutoff_nm + np.linalg.norm(mlx - mlx.mean(0), axis=1).max() + 1.0  # 1 Å の余裕
        if half < need:
            log.warning("EMLE: half the box width %.1f Å < cutoff + ML radius + 1 Å = %.1f Å: MM atoms within the "
                        "cutoff can be missed (energy jumps). Use a thicker water layer (padding / water_padding)",
                        half, need)
    else:
        raise ValueError(f"unknown embedding {embedding!r} (mechanical / emle)")
    if embedding == "emle":
        # 力の単位の誤り (1/10) を直した計算関数を使う (_compute_emle)。createMixedSystem はモジュールの
        # _computeEMLE を partial で包むので, その間だけ差し替える
        from openmmml.embeddings import emleembedding

        orig, emleembedding._computeEMLE = emleembedding._computeEMLE, _compute_emle
        try:
            info = MLPotential("ase").createMixedSystem(top, mm_system, ml_atoms, returnInfo=True,
                                                        aseAtoms=ase_atoms, **embed_args)
        finally:
            emleembedding._computeEMLE = orig
    else:
        info = MLPotential("ase").createMixedSystem(top, mm_system, ml_atoms, returnInfo=True, aseAtoms=ase_atoms,
                                                    **embed_args)
    new_top, old2new = info["topology"], info["oldToNew"]
    pos = modeller.positions.value_in_unit(unit.nanometer)
    new_pos = [mm.Vec3(0, 0, 0)] * new_top.getNumAtoms()
    for old, new in enumerate(old2new):
        new_pos[new] = mm.Vec3(*pos[old])
    ml_new = [old2new[i] for i in ml_atoms]

    sysobj = MLMMSystem(
        topology=new_top, positions=new_pos * unit.nanometer, system=info["system"],
        ml_atoms=ml_new, ml_charge=int(q), ml_spin=int(spin), charge_table=table, n_caps=len(links),
        cap_atoms=list(range(top.getNumAtoms(), new_top.getNumAtoms())), embedding=embedding,
    )
    if len(sysobj.cap_atoms) != len(links):
        raise RuntimeError("unexpected link-atom bookkeeping in openmm-ml")
    if outdir:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        with open(outdir / "solvated.pdb", "w") as fh:
            app.PDBFile.writeFile(top, modeller.positions, fh, keepIds=True)
        (outdir / "ml_region.json").write_text(json.dumps({
            "ml_atoms": ml_new, "charge": int(q), "spin": int(spin), "n_link_atoms": len(links),
            "charge_table": table, "natoms_total": new_top.getNumAtoms(),
            "embedding": embedding if embedding == "mechanical" else f"emle-1.0 ({emle_method})",
        }, indent=1))
    return sysobj


def repartition_hydrogen_mass(sysobj: MLMMSystem, h_mass: float = 3.0, atoms: list[int] | None = None) -> int:
    """水素質量の再分配 (HMR): H の質量を h_mass (amu) にし, 増えた分を結合相手の重原子から引く (Simulation 作成前)。

    既定は ML 領域の H だけ (ML 領域の H は拘束されないので, 時間刻みを決めるのはこの H の振動)。
    ML の水も対象 (O 16 -> 12, H 1 -> 3)。平衡分布 (自由エネルギー) は質量によらないので PMF は変わらない。
    Returns: 変更した H の数。
    """
    from openmm import unit

    targets = set(sysobj.ml_atoms if atoms is None else atoms)
    amu = unit.dalton
    n = 0
    for b in sysobj.topology.bonds():
        a1, a2 = b[0], b[1]
        for h, x in ((a1, a2), (a2, a1)):
            if h.index not in targets or h.element is None or h.element.symbol != "H":
                continue
            if x.element is None or x.element.symbol == "H":
                continue
            mh = sysobj.system.getParticleMass(h.index).value_in_unit(amu)
            mx = sysobj.system.getParticleMass(x.index).value_in_unit(amu)
            dm = h_mass - mh
            if dm <= 0 or mx - dm < 1.0:
                continue
            sysobj.system.setParticleMass(h.index, h_mass * amu)
            sysobj.system.setParticleMass(x.index, (mx - dm) * amu)
            n += 1
    log.info("HMR: %d hydrogens -> %.2f amu", n, h_mass)
    return n


def heavy_protein_atoms(sysobj: MLMMSystem) -> list[int]:
    """位置拘束用: ML 領域を除くタンパク質重原子."""
    ml = set(sysobj.ml_atoms)
    skip = {"HOH", "WAT", "NA", "CL", "K"}
    return [
        a.index for a in sysobj.topology.atoms()
        if a.element is not None and a.element.symbol != "H" and a.residue.name not in skip
        and a.index not in ml and not a.residue.name.startswith("V")
    ]


# =========================================================================== MD プロトコル
def equilibrate(
    sysobj: MLMMSystem,
    cv: str | None,
    cv_center_A: float | None,
    restrained_ps: float = 10.0,
    free_ps: float = 10.0,
    dt_fs: float = 1.0,
    outdir: str | Path | None = None,
    min_iters: int = 1000,
) -> None:
    """最小化 → 位置拘束付き MD → 拘束なし MD (アンサンブルは simulation() の設定)。反応座標は cv_center に保持する."""
    sim = sysobj._sim
    ctx = sim.context
    if cv:
        sysobj.set_bias(cv, cv_center_A if cv_center_A is not None else sysobj.cv_value(cv))
    t0 = time.perf_counter()
    minimize_energy(sysobj, min_iters)
    log.info("minimized in %.1f s", time.perf_counter() - t0)
    ctx.setVelocitiesToTemperature(sysobj.temperature)
    n1, n2 = int(restrained_ps * 1000 / dt_fs), int(free_ps * 1000 / dt_fs)
    t0 = time.perf_counter()
    with md_output(sysobj, outdir, "equil", dt_fs):
        if n1:
            sim.step(n1)
        _try_set(ctx, "k_pos", 0.0)
        if n2:
            sim.step(n2)
    el = time.perf_counter() - t0
    if n1 + n2:
        ns_day = (n1 + n2) * dt_fs * 1e-6 / el * 86400
        log.info("equilibration %.1f ps in %.0f s (%.2f ns/day)", (n1 + n2) * dt_fs / 1000, el, ns_day)
    if outdir:
        sysobj.save_pdb(Path(outdir) / "equilibrated.pdb")


def steer(
    sysobj: MLMMSystem,
    cv: str,
    target_A: float,
    step_A: float = 0.1,
    k_kj_per_A2: float = 1500.0,
    min_iters: int = 300,
    md_steps: int = 0,
) -> float:
    """バイアス中心を現在値から target まで少しずつ動かし, 各点で最小化 (+短い MD) する.

    結晶構造 (例: 遷移状態アナログ) から反応物側など目的の領域へ系を運ぶのに使う。
    Returns: 最終的な CV 値 (Å)
    """
    sim = sysobj._sim
    start = sysobj.cv_value(cv)
    n = max(1, int(np.ceil(abs(target_A - start) / step_A)))
    for i in range(1, n + 1):
        c = start + (target_A - start) * i / n
        sysobj.set_bias(cv, c, k_kj_per_A2)
        minimize_energy(sysobj, min_iters)
        if md_steps:
            sim.step(md_steps)
        log.info("[steer %s] center %+.2f Å -> cv %+.3f Å", cv, c, sysobj.cv_value(cv))
    return sysobj.cv_value(cv)


def _try_set(ctx, name, value):
    try:
        ctx.setParameter(name, value)
    except Exception:  # noqa: BLE001
        pass


@dataclass
class Window:
    center: float  # Å
    k: float  # kJ/mol/Å^2
    samples: np.ndarray  # Å
    state: object = field(default=None, repr=False)  # keep_states=True のとき窓の最後の (positions nm, box nm)


@dataclass
class WindowGuard:
    """壊れた窓の扱い (umbrella_sampling)。

    窓の途中で次のどれかが起きたら「壊れた」とみなす:
      * OpenMM の例外 (座標が NaN など) / CV の値が NaN
      * ML 領域の原子が結合相手をすべて失った (はじめに結合していた原子で, H–H 以外の相手との距離が
        bond_factor × 共有結合半径の和 をすべて超えた: H が飛び去る, H2 ができる など)
      * 2 原子が min_dist Å より近づいた
    壊れたら窓の開始状態 (座標・箱) に戻し, 速度を引き直し, 時間刻みを dt_factor 倍 (ステップ数は 1/dt_factor 倍)
    にしてやり直す (retries 回まで)。それでも壊れたら窓を捨て (<label>_failed.json に記録), 開始状態から
    次の窓へ進む。max_failed_in_row 窓続けて捨てたら, そこで umbrella sampling を終える (それまでの窓は残る)。
    構造の検査は check_ps ごと (0 なら NaN と例外だけ)。
    """
    check_ps: float = 0.15
    bond_factor: float = 1.6
    min_dist: float = 0.5
    retries: int = 2
    dt_factor: float = 0.5
    max_failed_in_row: int = 2


class BrokenWindow(RuntimeError):
    pass


class GeometryCheck:
    """ML 領域 (link H を含む) の構造が壊れていないか (WindowGuard を参照)。"""

    def __init__(self, sysobj, bond_factor: float = 1.6, min_dist: float = 0.5):
        from ase.data import covalent_radii

        atoms = list(sysobj.topology.atoms())
        self.idx = np.array(list(sysobj.ml_atoms) + list(sysobj.cap_atoms), dtype=int)
        z = np.array([atoms[i].element.atomic_number for i in self.idx])
        self.names = [f"{atoms[i].residue.name}{atoms[i].residue.id}:{atoms[i].name}" for i in self.idx]
        r = covalent_radii[z]
        self.cut = bond_factor * (r[:, None] + r[None, :])
        self.cut[(z[:, None] == 1) & (z[None, :] == 1)] = 0.0  # H–H は結合とみなさない (H2 ができたら壊れた)
        np.fill_diagonal(self.cut, 0.0)
        self.min_dist = min_dist
        self.need = None  # はじめに結合相手がいた原子

    def __call__(self, pos_A: np.ndarray) -> str | None:
        p = np.asarray(pos_A)[self.idx]
        if not np.isfinite(p).all():
            return "ML coordinates are NaN"
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
        bonded = (d < self.cut).any(axis=1)
        if self.need is None:
            self.need = bonded
        lost = np.where(self.need & ~bonded)[0]
        if len(lost):
            i = int(lost[0])
            ratio = np.where(self.cut[i] > 0, d[i] / np.where(self.cut[i] > 0, self.cut[i], 1.0), np.inf)
            j = int(np.argmin(ratio))
            return (f"{self.names[i]} lost all its bonds (nearest partner {self.names[j]} at {d[i, j]:.2f} Å; "
                    f"{len(lost)} atom(s) without bonds)")
        np.fill_diagonal(d, np.inf)
        if d.min() < self.min_dist:
            i, j = np.unravel_index(int(np.argmin(d)), d.shape)
            return f"{self.names[i]} and {self.names[j]} are {d[i, j]:.2f} Å apart"
        return None


def umbrella_sampling(
    sysobj: MLMMSystem,
    cv: str,
    centers_A: list[float],
    k_kj_per_A2: float = 1500.0,
    equil_ps: float = 1.0,
    prod_ps: float = 4.0,
    dt_fs: float = 1.0,
    sample_every: int = 10,
    snapshot_every: int = 500,
    outdir: str | Path | None = None,
    label: str = "us",
    seeds: list | None = None,
    extra_cvs: list[str] | None = None,
    on_window=None,
    stop=None,
    keep_states: bool = False,
    prior: list[Window] | None = None,
    out_tag: str | None = None,
    guard: WindowGuard | None = None,
) -> list[Window]:
    """centers の順に窓を移動しながら umbrella sampling を行う (前の窓の最終構造から開始).

    seeds: 窓ごとの開始構造 ((positions [nm, (N, 3)], box vectors [nm, (3, 3)] or None) か None)。
        None の窓は前の窓の最終構造から始める (OPES の反応経路のスナップショットから始めるのに使う)。
    extra_cvs: 一緒に記録する他の CV (sysobj のバイアス名)。<label>_w###_cvs.npy に (サンプル数, len) で保存。

    ML 領域の構造 (CV の値付き) は snapshot_every ステップごとに extxyz に書き出す (代表構造の抽出用)。
    sysobj.outputs があれば, 全窓を通したトラジェクトリ (<label>.xtc, <label>_ml.xtc) と状態ログ
    (<label>_md.csv) も書く (mdout.md_output)。やり直した窓は, 壊れた試行もトラジェクトリに残る。
    <label>_windows.json は窓が終わるたびに書き直すので, 途中でも load_windows / WHAM ができる。
    on_window(i, window, stats): 窓が終わるたびに呼ぶ (stats: wall_s, ns_day, n_samples, attempts)。進捗ファイル用。
    stop(i, window, extra): True を返したらその窓で終える (extra: extra_cvs の (サンプル数, len) の配列)。
    keep_states: 窓の最後の座標と箱を Window.state に取っておく (後で窓を足すときの開始構造)。
    prior: すでに終わった窓 (同じ label)。番号はその続きから振り, <label>_windows.json にはまとめて書く。
    out_tag: トラジェクトリと状態ログの名前 (既定は label; 窓を足すときに前のファイルを上書きしないように)。
    guard: 壊れた窓の扱い (WindowGuard; None なら既定値)。捨てた窓は <label>_failed.json に書く。
    """
    outdir = Path(outdir) if outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    n_eq = int(equil_ps * 1000 / dt_fs)
    n_pr = int(prod_ps * 1000 / dt_fs)
    with md_output(sysobj, outdir, out_tag or label, dt_fs):
        windows = _us_windows(sysobj, cv, centers_A, k_kj_per_A2, n_eq, n_pr, dt_fs, sample_every, snapshot_every,
                              outdir, label, seeds, extra_cvs or [], on_window, stop, keep_states, prior or [],
                              guard or WindowGuard())
    return windows


def _write_windows_json(outdir: Path, label: str, windows: list[Window], run: dict | None = None) -> None:
    """窓の一覧。run (sample_ps, equil_ps, prod_ps) は事後解析 (cm/analyze.py の自己相関時間) 用。"""
    meta = [{"center_A": float(x.center), "k_kj_per_A2": float(x.k), "file": f"{label}_w{i:03d}.npy",
             "n_samples": int(len(x.samples)), **(run or {})} for i, x in enumerate(windows)]
    tmp = outdir / f"{label}_windows.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(outdir / f"{label}_windows.json")


def _get_state(sim, sysobj) -> dict:
    from openmm import unit

    st = sim.context.getState(getPositions=True, getVelocities=True)
    return {"pos": st.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            "vel": st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            "box": st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) if sysobj.periodic else None,
            "t_ps": st.getTime().value_in_unit(unit.picosecond)}


def _set_state(sim, state: dict) -> None:
    if state["box"] is not None:
        sim.context.setPeriodicBoxVectors(*[_vec(v) for v in state["box"]])
    sim.context.setPositions(state["pos"])
    sim.context.setVelocities(state["vel"])


def _check_now(sim, sysobj, check: GeometryCheck | None, cv: str) -> None:
    v = sysobj.cv_value(cv)
    if not np.isfinite(v):
        raise BrokenWindow(f"{cv} is {v}")
    if check is not None:
        from openmm import unit

        pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        why = check(pos * 10.0)
        if why:
            raise BrokenWindow(why)


def _run_window(sim, sysobj, cv, n_eq, n_pr, sample_every, snapshot_every, extra_cvs, snapshots, check, check_every):
    """1 つの窓 (平衡化 + サンプリング)。壊れたら BrokenWindow / OpenMMException。"""
    done = 0
    while done < n_eq:
        k = min(check_every or n_eq, n_eq - done)
        sim.step(k)
        done += k
        _check_now(sim, sysobj, check, cv)
    samples, snaps, extra = [], [], []
    every = max(1, check_every // sample_every) if check_every else 0
    for i, step in enumerate(range(0, n_pr, sample_every)):
        sim.step(sample_every)
        v = sysobj.cv_value(cv)
        if not np.isfinite(v):
            raise BrokenWindow(f"{cv} is {v}")
        samples.append(v)
        if extra_cvs:
            extra.append([sysobj.cv_value(e) for e in extra_cvs])
        if snapshots and (step + sample_every) % snapshot_every == 0:
            snap = sysobj.ml_snapshot()
            snap.info[cv] = v
            snaps.append(snap)
        if every and (i + 1) % every == 0:
            _check_now(sim, sysobj, check, cv)
    _check_now(sim, sysobj, check, cv)
    return np.array(samples), extra, snaps


def _us_windows(sysobj, cv, centers_A, k_kj_per_A2, n_eq, n_pr, dt_fs, sample_every, snapshot_every, outdir, label,
                seeds=None, extra_cvs=(), on_window=None, stop=None, keep_states=False, prior=(), guard=None):
    import openmm as mm
    from ase.io import write

    guard = guard or WindowGuard()
    sim = sysobj._sim
    windows = list(prior)
    run = {"sample_ps": sample_every * dt_fs / 1000, "equil_ps": n_eq * dt_fs / 1000, "prod_ps": n_pr * dt_fs / 1000}
    check = GeometryCheck(sysobj, guard.bond_factor, guard.min_dist) if guard.check_ps > 0 else None
    check_every = int(round(guard.check_ps * 1000 / dt_fs)) if check is not None else 0
    if check_every:
        check_every = max(sample_every, check_every // sample_every * sample_every)
    dt0 = sim.integrator.getStepSize()
    failed, n_bad, last_ok = [], 0, None
    for n, c in enumerate(centers_A):
        w = len(windows)  # 保存する窓の番号 (捨てた窓は番号を使わない)
        shown = (len(prior) + n + 1, len(prior) + len(centers_A))
        if seeds is not None and seeds[n] is not None:
            pos, box = seeds[n]
            if box is not None:
                sim.context.setPeriodicBoxVectors(*[_vec(v) for v in box])
            sim.context.setPositions(np.asarray(pos, dtype=float))  # nm
            sim.context.setVelocitiesToTemperature(sysobj.temperature)
        sysobj.set_bias(cv, c, k_kj_per_A2)
        start = _get_state(sim, sysobj)
        if check is not None:
            why = check(start["pos"] * 10.0)  # 最初の呼び出しで「結合相手がいる原子」を決める
            if why and last_ok is not None:
                log.warning("[%s] window %d/%d: the starting structure is broken (%s): starting from the end of "
                            "the last good window instead", label, *shown, why)
                _set_state(sim, last_ok)
                start = _get_state(sim, sysobj)
        t0 = time.perf_counter()
        result, reasons = None, []
        for attempt in range(guard.retries + 1):
            f = 1 if attempt == 0 else max(1, int(round(1.0 / guard.dt_factor)))
            if attempt:
                _set_state(sim, start)
                sim.context.setVelocitiesToTemperature(sysobj.temperature)
                sim.integrator.setStepSize(dt0 / f)
            try:
                result = _run_window(sim, sysobj, cv, n_eq * f, n_pr * f, sample_every * f, snapshot_every * f,
                                     extra_cvs, bool(outdir), check, check_every * f)
                break
            except (BrokenWindow, mm.OpenMMException) as e:
                t_now = sim.context.getState().getTime().value_in_unit(_ps())
                reasons.append({"attempt": attempt, "dt_fs": dt_fs / f, "t_ps": t_now, "reason": str(e)})
                log.warning("[%s] window %d/%d (center %+.3f): broken at t = %.2f ps (attempt %d, dt %.2f fs): %s",
                            label, *shown, c, t_now, attempt + 1, dt_fs / f, e)
            finally:
                sim.integrator.setStepSize(dt0)
        if result is None:
            _set_state(sim, start)
            failed.append({"center_A": float(c), "k_kj_per_A2": float(k_kj_per_A2), "t_start_ps": start["t_ps"],
                           "attempts": reasons})
            n_bad += 1
            log.error("[%s] window %d/%d (center %+.3f) dropped after %d attempts; next window starts from this "
                      "window's start", label, *shown, c, len(reasons))
            if outdir:
                (outdir / f"{label}_failed.json").write_text(json.dumps(failed, indent=1))
            if n_bad >= guard.max_failed_in_row:
                log.error("[%s] %d windows in a row broke: stopping umbrella sampling here (%d windows kept). "
                          "The bias along this CV is probably ill-defined around center %+.3f", label, n_bad,
                          len(windows), c)
                break
            continue
        n_bad = 0
        samples, extra, snaps = result
        last_ok = _get_state(sim, sysobj)
        state = (last_ok["pos"], last_ok["box"]) if keep_states else None
        windows.append(Window(c, k_kj_per_A2, samples, state))
        el = time.perf_counter() - t0
        ns_day = (n_eq + n_pr) * dt_fs * 1e-6 / el * 86400
        log.info(
            "[%s] window %2d/%d  center %+.2f Å  k %.0f  <cv> %+.3f ± %.3f Å  (%.0f s, %.2f ns/day)%s",
            label, *shown, c, k_kj_per_A2, samples.mean(), samples.std(), el, ns_day,
            f"  [after {len(reasons)} broken attempt(s)]" if reasons else "",
        )
        if outdir:
            np.save(outdir / f"{label}_w{w:03d}.npy", samples)
            if extra_cvs:
                np.save(outdir / f"{label}_w{w:03d}_cvs.npy", np.array(extra))
            if snaps:
                write(outdir / f"{label}_w{w:03d}.xyz", snaps, format="extxyz")
            _write_windows_json(outdir, label, windows, run)
        if on_window is not None:
            on_window(w, windows[-1], {"wall_s": el, "ns_day": ns_day, "n_samples": len(samples),
                                       "attempts": len(reasons) + 1})
        if stop is not None and stop(w, windows[-1], np.array(extra) if extra_cvs else None):
            break
    return windows[len(prior):]


def _ps():
    from openmm import unit

    return unit.picosecond


def _vec(x):
    import openmm as mm
    from openmm import unit

    return mm.Vec3(*(float(v) for v in x)) * unit.nanometer


def load_windows(outdir: str | Path, label: str) -> list[Window]:
    outdir = Path(outdir)
    meta = json.loads((outdir / f"{label}_windows.json").read_text())
    return [Window(m["center_A"], m["k_kj_per_A2"], np.load(outdir / m["file"])) for m in meta]


# =========================================================================== WHAM
def wham(
    windows: list[Window],
    temperature: float = 300.0,
    n_bins: int = 100,
    tol: float = 1e-8,
    max_iter: int = 2000,
    edges: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """1 次元 WHAM。返り値: (ビン中心 Å, PMF kcal/mol; 最小値 = 0).

    自己無撞着反復の代わりに, 窓の自由エネルギー f_i について WHAM の負の対数尤度を
    L-BFGS で直接最小化する (Zhu & Hummer, J. Comput. Chem. 33, 453 (2012))。
    窓の重なりが悪いときも反復法より桁違いに速く収束する。
    edges を与えるとそのビンを使う (ブートストラップで曲線をそろえるため)。
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    beta = 1.0 / (KB_KJ * temperature)
    if edges is None:
        allx = np.concatenate([w.samples for w in windows])
        edges = np.linspace(allx.min(), allx.max(), n_bins + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    H = np.array([np.histogram(w.samples, edges)[0] for w in windows], dtype=float)  # (W, B)
    N = H.sum(axis=1)
    num = H.sum(axis=0)
    occ = num > 0
    bU = beta * np.array([0.5 * w.k * (x[occ] - w.center) ** 2 for w in windows])  # (W, B'), 無次元
    logN = np.log(np.maximum(N, 1e-300))[:, None]
    n_occ = num[occ]

    def nll(g):  # g = beta * f (f_0 = 0 に固定)
        bf = np.concatenate([[0.0], g])
        a = logN + bf[:, None] - bU  # (W, B')
        lden = logsumexp(a, axis=0)
        val = -np.dot(N, bf) + np.dot(n_occ, lden)
        w = np.exp(a - lden[None]) * n_occ[None]
        grad = -N + w.sum(axis=1)
        return val, grad[1:]

    res = minimize(nll, np.zeros(len(windows) - 1), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "gtol": tol, "ftol": 1e-14})
    if not res.success:
        log.debug("WHAM optimizer: %s", res.message)
    bf = np.concatenate([[0.0], res.x])
    lden = logsumexp(logN + bf[:, None] - bU, axis=0)
    pmf = np.full(len(x), np.nan)
    pmf[occ] = -(np.log(n_occ) - lden) / beta * KJ_TO_KCAL
    pmf -= np.nanmin(pmf)
    return x, pmf


def pmf_summary(x: np.ndarray, pmf: np.ndarray, reactant_side: str = "left") -> dict:
    """PMF から活性化自由エネルギー・反応自由エネルギーを読む (kcal/mol).

    反応物 = 端側の極小, TS = 反応物と生成物の間の最大値, 生成物 = 反対側の極小。
    """
    ok = np.isfinite(pmf)
    x, y = x[ok], pmf[ok]
    if reactant_side == "right":
        x, y = x[::-1], y[::-1]
    third = max(1, len(y) // 3)
    i_r = int(np.argmin(y[:third]))
    i_p = len(y) - third + int(np.argmin(y[-third:]))
    i_ts = i_r + int(np.argmax(y[i_r : i_p + 1]))
    return {
        "x_reactant_A": float(x[i_r]), "x_ts_A": float(x[i_ts]), "x_product_A": float(x[i_p]),
        "dG_barrier_kcal": float(y[i_ts] - y[i_r]),
        "dG_reaction_kcal": float(y[i_p] - y[i_r]),
    }


__all__ = [
    "EV_TO_KCAL", "MLMMSystem", "Window", "build_mlmm_system", "equilibrate", "heavy_protein_atoms",
    "ligand_charges_openff", "load_windows", "ml_region_charge", "pmf_summary",
    "select_atoms", "solvate", "steer", "umbrella_sampling", "wham",
]
