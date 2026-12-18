"""MD の出力: 全体のトラジェクトリ, ML 領域のトラジェクトリ, 状態のログ (温度・圧力・速度など).

容量の目安 (XTC は座標を 0.001 nm に丸めて圧縮するので DCD の 1/3〜1/4; 2026-12-13 の実測から):

    | 出力 | 既定 | 1 フレーム | 1 ns あたり |
    |---|---|---|---|
    | 全体 (traj_atoms = all; 酵素 2.5 万原子 / 水 1,800 原子) | XTC, 1 ps ごと | ~96 kB / ~7 kB | ~96 MB / ~7 MB |
    | 全体 (traj_atoms = solute: 溶質 + 反応中心から 10 Å の水) | XTC, 1 ps ごと | ~20–40 kB | ~20–40 MB |
    | ML 領域 + link H (酵素 141 原子 / 水 42 原子) | XTC, 0.01 ps ごと | ~0.6 kB / ~0.25 kB | ~63 MB / ~25 MB |
    | ログ (CSV) | 1 ps ごと | — | ~0.1 MB |

間隔はステップ数に丸める (dt 1.5 fs で 0.01 ps は 7 ステップ = 10.5 fs)。
DCD は 1 原子 12 B (単精度そのまま) なので, 2.5 万原子・1 ps ごとで ~300 MB/ns。
トポロジーは同じディレクトリの system.pdb (全体) / ml_region.pdb (ML 領域) を使う
(VMD: ``vmd ml_region.pdb us_ml.xtc``, MDTraj: ``md.load("us_ml.xtc", top="ml_region.pdb")``)。

ログ (<tag>_md.csv) の列:
    step, time_ps, T_K, P_bar (周期系 + バロスタットのときの瞬間圧力), V_nm3, density_g_cm3,
    Epot_kJ, Ekin_kJ, 各 CV (Å), speed_ns_day (前の行からの区間), elapsed_s
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SOLVENT_NAMES = {"HOH", "WAT", "NA", "CL", "K"}


@dataclass
class OutputSettings:
    traj_every_ps: float = 1.0  # 全体のトラジェクトリの間隔 (0 で書かない)
    traj_format: str = "xtc"  # "xtc" | "dcd"
    traj_atoms: str = "all"  # "all" | "solute" (溶質 + ML 領域から solute_water_A 以内の水)
    solute_water_A: float = 10.0
    ml_every_ps: float = 0.01  # ML 領域 (+ link H) のトラジェクトリの間隔 (0 で書かない)
    ml_format: str = "xtc"
    log_every_ps: float = 1.0  # 状態ログの間隔 (0 で書かない)
    pressure: bool = True  # NPT のとき瞬間圧力も計算する (ML/MM では 1 行ごとに UMA を数回余分に呼ぶ)


def add_output_args(p) -> None:
    g = p.add_argument_group("output", "MD のトラジェクトリとログ (形式と間隔で容量を調整)")
    g.add_argument("--traj-every-ps", type=float, default=1.0, help="系全体のトラジェクトリの間隔 (ps, 0 で書かない)")
    g.add_argument("--traj-format", default="xtc", choices=["xtc", "dcd"],
                   help="xtc = 圧縮 (0.001 nm 精度, DCD の約 1/3) / dcd = 単精度そのまま")
    g.add_argument("--traj-atoms", default="all", choices=["all", "solute"],
                   help="all = 全原子 / solute = 溶質 + ML 領域から --solute-water Å 以内の水 (容量 1/5〜1/10)")
    g.add_argument("--solute-water", type=float, default=10.0, help="traj-atoms solute で残す水の範囲 (Å)")
    g.add_argument("--ml-every-ps", type=float, default=0.01, help="ML 領域 (+ link H) のトラジェクトリの間隔 (ps, 0 で書かない)")
    g.add_argument("--ml-format", default="xtc", choices=["xtc", "dcd"], help="ML 領域のトラジェクトリの形式")
    g.add_argument("--log-every-ps", type=float, default=1.0,
                   help="状態ログ (温度・圧力・体積・エネルギー・CV・速度) の間隔 (ps)")
    g.add_argument("--no-pressure", action="store_true",
                   help="ログに瞬間圧力を出さない (圧力の計算で 1 行ごとに UMA を数回余分に呼ぶため)")


def settings_from_args(args) -> OutputSettings:
    return OutputSettings(
        traj_every_ps=args.traj_every_ps, traj_format=args.traj_format, traj_atoms=args.traj_atoms,
        solute_water_A=args.solute_water, ml_every_ps=args.ml_every_ps, ml_format=args.ml_format,
        log_every_ps=args.log_every_ps, pressure=not args.no_pressure,
    )


def quick_output(args) -> None:
    """--quick 用: 短い MD でも何フレームか出るように間隔を詰める。"""
    args.traj_every_ps, args.ml_every_ps, args.log_every_ps = 0.01, 0.005, 0.005


# =========================================================================== ログ
def _dof(system) -> int:
    """運動の自由度 (質量 0 の固定原子・仮想サイト・拘束・重心運動の除去を引く; StateDataReporter と同じ数え方)。"""
    import openmm as mm
    from openmm import unit

    mass = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    dof = sum(3 for i, m in enumerate(mass) if m > 0 and not system.isVirtualSite(i))
    for k in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(k)
        if mass[a] > 0 or mass[b] > 0:
            dof -= 1
    if any(isinstance(f, mm.CMMotionRemover) for f in system.getForces()):
        dof -= 3
    return dof


class MDLogReporter:
    """温度・圧力・体積・密度・エネルギー・CV・速度を CSV に書く OpenMM の reporter。"""

    def __init__(self, path, interval: int, sysobj, dt_fs: float, pressure: bool = True):
        import openmm as mm
        from openmm import unit

        self.path, self.interval, self.sysobj, self.dt_fs = Path(path), int(interval), sysobj, dt_fs
        system = sysobj.system
        self._dof = max(_dof(system), 1)
        self._mass_g = sum(system.getParticleMass(i).value_in_unit(unit.dalton)
                           for i in range(system.getNumParticles())) / 6.02214076e23
        self._barostat = next((f for f in system.getForces() if isinstance(f, mm.MonteCarloBarostat)), None)
        self._pressure = pressure and self._barostat is not None and sysobj.periodic
        self._cvs = list(sysobj._bias)
        # FIRES: 最も外の内側の水と最も内の外側の溶媒の隙間 (Å; 座標から計算。正なら順序が守られている)
        self._fires = getattr(sysobj, "fires", None) is not None
        self._fh = None
        self._last = None

    def describeNextReport(self, simulation):
        steps = self.interval - simulation.currentStep % self.interval
        return {"steps": steps, "periodic": None, "include": ["energy"]}

    def report(self, simulation, state):
        from openmm import unit

        now = time.perf_counter()
        step = simulation.currentStep
        if self._fh is None:
            new = not self.path.exists()
            self._fh = open(self.path, "a")
            if new:
                self._fh.write(f"# dt_fs={self.dt_fs} dof={self._dof} periodic={self.sysobj.periodic}\n")
                self._fh.write(",".join(["step", "time_ps", "T_K", "P_bar", "V_nm3", "density_g_cm3", "Epot_kJ",
                                         "Ekin_kJ", *[self._cv_col(c) for c in self._cvs],
                                         *(["fires_gap_A"] if self._fires else []), "speed_ns_day",
                                         "elapsed_s"]) + "\n")
            self._t0 = now
        ekin = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        epot = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        T = 2 * ekin / (self._dof * 0.00831446261815324)
        V = rho = P = ""
        if self.sysobj.periodic:
            vol = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)
            V, rho = f"{vol:.3f}", f"{self._mass_g / (vol * 1e-21):.4f}"
        if self._pressure:
            try:
                P = f"{self._barostat.computeCurrentPressure(simulation.context).value_in_unit(unit.bar):.1f}"
            except Exception as e:  # noqa: BLE001
                log.warning("pressure not available (%s); disabled", e)
                self._pressure = False
        sc = getattr(self.sysobj, "_scale", {})
        cvs = [f"{b.getCollectiveVariableValues(simulation.context)[0] * sc.get(n, 10.0):.4f}"
               for n, b in self.sysobj._bias.items()]
        if self._fires:
            from .fires import fires_status

            cvs.append(f"{fires_status(self.sysobj)['gap_A']:.3f}")
        speed = ""
        if self._last is not None and step > self._last[0]:
            dt_wall = now - self._last[1]
            speed = f"{(step - self._last[0]) * self.dt_fs * 1e-6 / dt_wall * 86400:.3f}" if dt_wall > 0 else ""
        self._last = (step, now)
        t_ps = state.getTime().value_in_unit(unit.picosecond)
        self._fh.write(",".join([str(step), f"{t_ps:.3f}", f"{T:.2f}", P, V, rho, f"{epot:.2f}", f"{ekin:.2f}",
                                 *cvs, speed, f"{now - self._t0:.1f}"]) + "\n")
        self._fh.flush()

    def _cv_col(self, name: str) -> str:
        """距離の CV は Å (列名に _A), 無次元の CV (配位数など) はそのまま。"""
        return f"{name}_A" if getattr(self.sysobj, "_scale", {}).get(name, 10.0) == 10.0 else name

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_md_log(path) -> dict[str, np.ndarray]:
    """<tag>_md.csv を列ごとの配列で返す (空欄は NaN)。"""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln and not ln.startswith("#")]
    head = lines[0].split(",")
    rows = [[float(x) if x else np.nan for x in ln.split(",")] for ln in lines[1:]]
    arr = np.array(rows, dtype=float).reshape(-1, len(head))
    return {h: arr[:, k] for k, h in enumerate(head)}


# =========================================================================== トラジェクトリ
def _solute_subset(sysobj, water_A: float) -> list[int]:
    """溶質 (タンパク質・配位子・link H) + ML 領域から water_A 以内に原子がある水・イオン。"""
    from openmm import unit
    from scipy.spatial import cKDTree

    top = sysobj.topology
    pos = np.array(sysobj._sim.context.getState(getPositions=True).getPositions().value_in_unit(unit.angstrom))
    ml = list(sysobj.ml_atoms) + list(sysobj.cap_atoms)
    tree = cKDTree(pos[ml]) if ml else None
    keep = []
    for res in top.residues():
        idx = [a.index for a in res.atoms()]
        if res.name not in SOLVENT_NAMES:
            keep += idx
        elif tree is not None and np.min(tree.query(pos[idx])[0]) <= water_A:
            keep += idx
    return sorted(keep)


def _write_subset_pdb(sysobj, atoms: list[int] | None, path: Path) -> None:
    from openmm import app

    top = sysobj.topology
    pos = sysobj._sim.context.getState(getPositions=True).getPositions()
    if atoms is not None and len(atoms) < top.getNumAtoms():
        keep = set(atoms)
        mod = app.Modeller(top, pos)
        mod.delete([a for a in mod.topology.atoms() if a.index not in keep])
        top, pos = mod.topology, mod.positions
    with open(path, "w") as fh:
        app.PDBFile.writeFile(top, pos, fh, keepIds=True)


def _traj_reporter(path: Path, interval: int, fmt: str, subset):
    from openmm import app

    cls = app.XTCReporter if fmt == "xtc" else app.DCDReporter
    return cls(str(path), interval, enforcePeriodicBox=False, atomSubset=subset)


@contextlib.contextmanager
def md_output(sysobj, outdir, tag: str, dt_fs: float, settings: OutputSettings | None = None):
    """with の間だけ, 全体と ML 領域のトラジェクトリと状態ログを outdir/<tag>*.{xtc,dcd,csv} に書く。

    settings が None なら sysobj.outputs (run_us.py が設定) を使い, それも None なら何もしない。
    """
    s = settings or getattr(sysobj, "outputs", None)
    if s is None or outdir is None or sysobj._sim is None:
        yield
        return
    from .structure import write_pdb

    sim = sysobj._sim
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    every = lambda ps: max(1, int(round(ps * 1000 / dt_fs)))  # noqa: E731
    added = []
    if s.traj_every_ps > 0:
        subset = None if s.traj_atoms == "all" else _solute_subset(sysobj, s.solute_water_A)
        top_pdb = outdir / ("system.pdb" if subset is None else "system_solute.pdb")
        if not top_pdb.exists():
            _write_subset_pdb(sysobj, subset, top_pdb)
        added.append(_traj_reporter(outdir / f"{tag}.{s.traj_format}", every(s.traj_every_ps), s.traj_format, subset))
    ml = list(sysobj.ml_atoms) + list(sysobj.cap_atoms)
    if s.ml_every_ps > 0 and ml and len(ml) < sysobj.topology.getNumAtoms():
        if not (outdir / "ml_region.pdb").exists():
            write_pdb(outdir / "ml_region.pdb", sysobj.ml_snapshot())  # 原子の順は ml_atoms + link H
        added.append(_traj_reporter(outdir / f"{tag}_ml.{s.ml_format}", every(s.ml_every_ps), s.ml_format, ml))
    logrep = None
    if s.log_every_ps > 0:
        logrep = MDLogReporter(outdir / f"{tag}_md.csv", every(s.log_every_ps), sysobj, dt_fs, s.pressure)
        added.append(logrep)
    sim.reporters.extend(added)
    if s.traj_every_ps > 0 or s.ml_every_ps > 0:
        # XTC / DCD は作った時点では空で, 最初のフレームは 1 間隔後 (全体の既定 1 ps) に書かれる
        t_all, t_ml = every(s.traj_every_ps) * dt_fs / 1000, every(s.ml_every_ps) * dt_fs / 1000  # ステップに丸めた間隔
        log.info("[%s] trajectories in %s: %s every %g ps (first frame after %g ps), %s every %g ps", tag, outdir,
                 f"{tag}.{s.traj_format}" if s.traj_every_ps > 0 else "-", t_all, t_all,
                 f"{tag}_ml.{s.ml_format} (ML region + link H; topology ml_region.pdb)" if s.ml_every_ps > 0 else "-",
                 t_ml)
    try:
        yield
    finally:
        for r in added:
            if r in sim.reporters:
                sim.reporters.remove(r)
        if logrep is not None:
            logrep.close()
        for r in added:  # DCDReporter はファイルを開いたままなので閉じる
            fh = getattr(r, "_out", None)
            if fh is not None and not fh.closed:
                fh.close()


__all__ = ["MDLogReporter", "OutputSettings", "add_output_args", "md_output", "quick_output", "read_md_log",
           "settings_from_args"]
