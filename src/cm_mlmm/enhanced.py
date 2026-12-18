"""指定した CV (1–3 本) に PLUMM の OPES / WT-MetaD をかける (MLIP_trial の enhanced / enhanced_nd から移植).

PLUMM (https://github.com/ensemblic-labs/plumm) は PLUMED を使わずに OpenMM の中で OPES_METAD /
well-tempered metadynamics を行う。バイアスは OpenMM の Force として GPU 上で評価され, Python に戻るのは
pace ステップごとのカーネル (ヒル) の追加だけ。CV は cvpack で作る。

CV の書き方 (cm/explore_cm.py の --cv; 1 本ずつ文字列で):

    名前=種類:原子[;キー=値 ...]

    d_CO=distance:C3,O7                       距離 (Å)
    xi=combo:C3-O7*1,C1-C9*-1                 距離の線形結合 Σ c d (Å)
    nH=coordination:O7;pool_A=5               原子の H 配位数 (無次元; ML 領域の極性 H について)
    pt=pt:A:78:OE1>O7;pool_A=6                プロトン移動 Σ n_H(受け手) - n_H(供与体) (無次元)

  原子は "C3" のように名前だけなら基質 (鎖 Z), "A:78:OE1" なら 鎖:残基番号:原子名。
  キー: sigma (カーネルの初期幅), sigma_min, lo / hi (格子の範囲), wall_lo / wall_hi (壁の位置), wall_k (kJ/mol/単位^2),
        r0 / p (配位数の切り替え関数), pool_A (H を集める半径)。

basin (反応物 R / 生成物 P) は CV の範囲の箱で書く (--basin):  R=d_CO:1.0,1.8;d_CC:2.5,6.0

自由エネルギー:
  OPES  : COLVAR の OPES のバイアス V で再重み付け (最初の transient を捨てる)
  MetaD : bias.free_energy() = −γ/(γ−1) V (well-tempered の漸近式)
  壁 (wall_lo / wall_hi) は系の一部として扱い, OPES のカーネルの重みにも再重み付けにも入れない: 得られるのは
  壁がある系の自由エネルギーで, 壁の内側では壁の無いときと定数の差だけ。重み exp((V + 壁)/kT) にすると, 壁に深く
  当たった 1 フレームが重みのほとんどを占めてバイアスが育たなくなる (2026-12-16 の 1D の EMLE で 99 %)。
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .mdout import md_output

log = logging.getLogger(__name__)

KB_KJ = 0.0083144626  # kJ/mol/K
KJ_TO_KCAL = 1 / 4.184

KIND_DEFAULTS = {  # sigma, lo, hi (表示単位)
    "distance": (0.1, 0.8, 5.0),
    "combo": (0.1, -3.0, 3.0),
    "coordination": (0.05, 0.0, 3.0),
    "pt": (0.05, -1.5, 1.5),
}


@dataclass
class EnhancedSettings:
    method: str = "opes"  # "opes" | "metad"
    temperature: float = 300.0
    sim_ps: float = 1000.0
    pace: int = 500  # steps
    grid_points: int | None = None  # CV ごとの格子点数 (None なら PLUMM の既定: 間隔 sigma/5)
    height: float = 1.2  # kJ/mol (MetaD)
    bias_factor: float | None = None  # MetaD 既定 15 / OPES 既定 barrier/kT
    barrier: float = 120.0  # kJ/mol (OPES; 越えたい障壁より少し大きく)
    backend: str = "auto"  # "auto" | "device" | "customcv"
    report_every: int = 50  # steps (COLVAR; 反応経路の解像度になる)
    snapshot_every: int = 500  # steps (ML 領域の構造, 全原子の座標)
    fes_every_ps: float = 50.0
    transient: float = 0.2
    extra: dict = field(default_factory=dict)

    def resolved_bias_factor(self) -> float | None:
        if self.bias_factor is not None:
            return self.bias_factor
        return 15.0 if self.method == "metad" else None


def import_plumm():
    try:
        import cvpack
        import plumm
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "PLUMM / cvpack が見つかりません。`uv sync` (dependency group 'enhanced' は既定で入る) を実行してください。"
            " PLUMM は git から C++ 拡張ごとビルドされるので C++17 コンパイラが要ります") from e
    return plumm, cvpack


# =========================================================================== CV
@dataclass
class CVDef:
    name: str
    kind: str  # distance | combo | coordination | pt
    atoms: list[int]  # distance: [i, j] / combo: [i1, j1, i2, j2, ...] / coordination: [中心, h...] / pt: [供与体, 受け手..., h...]
    sigma: float
    lo: float
    hi: float
    wall_lo: float | None = None
    wall_hi: float | None = None
    wall_k: float = 500.0
    sigma_min: float | None = None
    coefs: list[float] | None = None  # combo
    r0: float = 1.3
    p: int = 8
    n_acc: int = 0
    spec: str = ""  # 元の文字列 (記録用)

    @property
    def scale(self) -> float:
        """内部単位 (nm / 無次元) -> 表示単位 (Å / 無次元)。"""
        return 10.0 if self.kind in ("distance", "combo") else 1.0

    @property
    def unit_label(self) -> str:
        return "Å" if self.kind in ("distance", "combo") else ""

    def lepton(self, pname, angstrom: bool = False) -> str:
        f, r0 = ("10*", self.r0) if angstrom else ("", self.r0 / 10.0)

        def coord(c: int, hs) -> str:
            return "+".join(f"1/(1+({f}distance({pname(c)},{pname(h)})/{r0:.6g})^{self.p})" for h in hs)

        if self.kind == "distance":
            return f"{f}distance({pname(self.atoms[0])},{pname(self.atoms[1])})"
        if self.kind == "combo":
            return "+".join(f"({c:.6g})*{f}distance({pname(self.atoms[2 * k])},{pname(self.atoms[2 * k + 1])})"
                            for k, c in enumerate(self.coefs))
        if self.kind == "coordination":
            return coord(self.atoms[0], self.atoms[1:])
        if self.kind == "pt":
            acc, hs = self.atoms[1:1 + self.n_acc], self.atoms[1 + self.n_acc:]
            return "(" + ")+(".join(coord(a, hs) for a in acc) + f")-({coord(self.atoms[0], hs)})"
        raise ValueError(f"unknown CV kind {self.kind}")

    def _uniq(self) -> list[int]:
        return list(dict.fromkeys(int(a) for a in self.atoms))

    def expression(self) -> str:
        u = self._uniq()
        return self.lepton(lambda a: f"p{u.index(int(a)) + 1}")

    def openmm_force(self, periodic: bool):
        """調和バイアス (MLMMSystem.add_cv_bias) 用の CV。"""
        import openmm as mm

        u = self._uniq()
        f = mm.CustomCompoundBondForce(len(u), self.expression())
        f.addBond(u, [])
        f.setUsesPeriodicBoundaryConditions(periodic)
        return f

    def cvpack_cv(self, periodic: bool):
        _, cvpack = import_plumm()
        from openmm import unit

        if self.kind == "distance":
            return cvpack.Distance(int(self.atoms[0]), int(self.atoms[1]), pbc=periodic, name=self.name)
        u = unit.nanometer if self.kind == "combo" else unit.dimensionless
        return cvpack.AtomicFunction(self.expression(), u, [self._uniq()], pbc=periodic, name=self.name)


def parse_cv_spec(text: str) -> dict:
    """'name=kind:args;key=val;...' を辞書に。"""
    head, *opts = [x.strip() for x in text.split(";") if x.strip()]
    name, rest = head.split("=", 1)
    kind, args = rest.split(":", 1)
    out = {"name": name.strip(), "kind": kind.strip(), "args": args.strip(), "spec": text}
    for o in opts:
        k, v = o.split("=", 1)
        out[k.strip()] = float(v) if k.strip() not in ("p",) else int(v)
    if out["kind"] not in KIND_DEFAULTS:
        raise ValueError(f"{text}: kind must be one of {list(KIND_DEFAULTS)}")
    return out


def parse_basins(texts: list[str]) -> dict:
    """['R=d_CO:1.0,1.8;d_CC:2.5,6'] -> {'R': {'d_CO': [1.0, 1.8], 'd_CC': [2.5, 6.0]}}"""
    out = {}
    for t in texts:
        name, rest = t.split("=", 1)
        box = {}
        for part in [x for x in rest.split(";") if x.strip()]:
            cv, rng = part.split(":", 1)
            lo, hi = (float(v) for v in rng.split(","))
            box[cv.strip()] = [min(lo, hi), max(lo, hi)]
        out[name.strip()] = box
    return out


def polar_hydrogens_near(sysobj, center: int, pool_A: float = 6.0) -> list[int]:
    """ML 領域の極性 H (1.2 Å 以内の最も近い重原子が N / O) のうち, center から pool_A Å 以内のもの。"""
    from openmm import unit

    pos = np.array(sysobj.positions.value_in_unit(unit.nanometer)) * 10.0
    atoms = list(sysobj.topology.atoms())
    ml = sorted(set(sysobj.ml_atoms))
    el = {i: atoms[i].element.symbol if atoms[i].element is not None else "" for i in ml}
    heavy = [i for i in ml if el[i] not in ("H", "")]
    hs = [i for i in ml if el[i] == "H" and np.linalg.norm(pos[i] - pos[center]) <= pool_A]
    out = []
    for h in hs:
        d = np.linalg.norm(pos[heavy] - pos[h], axis=1)
        k = int(np.argmin(d))
        if d[k] <= 1.2 and el[heavy[k]] in ("N", "O"):
            out.append(h)
    return out


def cvdefs_from_specs(sysobj, specs: list[str], resolve) -> list[CVDef]:
    """--cv の文字列から CVDef を作る。resolve(原子の書き方) -> "鎖:残基:原子名" (sysobj.index に渡す)。"""
    idx = lambda a: sysobj.index(resolve(a))  # noqa: E731
    out = []
    for text in specs:
        sp = parse_cv_spec(text)
        kind, args = sp.pop("kind"), sp.pop("args")
        sig0, lo0, hi0 = KIND_DEFAULTS[kind]
        pool = sp.pop("pool_A", 6.0)
        kw = {"sigma": sig0, "lo": lo0, "hi": hi0}
        if kind == "distance":
            a, b = args.split(",")
            atoms = [idx(a), idx(b)]
        elif kind == "combo":
            atoms, coefs = [], []
            for term in args.split(","):
                pair, c = term.split("*", 1) if "*" in term else (term, "1")
                a, b = pair.split("-")
                atoms += [idx(a), idx(b)]
                coefs.append(float(c))
            kw["coefs"] = coefs
        elif kind == "coordination":
            c = idx(args)
            hs = polar_hydrogens_near(sysobj, c, pool)
            if not hs:
                raise ValueError(f"{text}: no polar H of the ML region within {pool} Å")
            atoms = [c] + hs
        else:  # pt
            don, accs = args.split(">")
            d, acc = idx(don), [idx(a) for a in accs.split(",")]
            hs = sorted(set().union(*(polar_hydrogens_near(sysobj, x, pool) for x in [d] + acc)))
            if not hs:
                raise ValueError(f"{text}: no polar H of the ML region within {pool} Å")
            atoms, kw["n_acc"] = [d] + acc + hs, len(acc)
        kw.update({k: v for k, v in sp.items() if k != "name" and k != "spec"})
        out.append(CVDef(name=sp["name"], kind=kind, atoms=atoms, spec=text, **kw))
    return out


def add_cv_biases(sysobj, cvdefs: list[CVDef], prefix: str = "cv_") -> list[str]:
    """各 CV に力の定数 0 の調和バイアスを足す (CV の値を読むため; Simulation を作る前)。Returns: バイアス名。"""
    names = []
    for cd in cvdefs:
        n = f"{prefix}{cd.name}"
        sysobj.add_cv_bias(n, cv_force=cd.openmm_force(sysobj.periodic), k_kj_per_A2=0.0, scale=cd.scale)
        names.append(n)
    return names


def choose_backend(variables, s: EnhancedSettings, platform: str) -> str:
    if s.backend != "auto":
        return s.backend
    try:
        from plumm import native

        native.load()
        if any(native.unsupported_reason(v) for v in variables):
            return "customcv"
        if platform in native.platform_errors():
            log.warning("PLUMM device kernels are not built for %s (%s): using CustomCVForce",
                        platform, native.platform_errors()[platform])
            return "customcv"
        return "device"
    except Exception as e:  # noqa: BLE001
        log.warning("PLUMM native backend unavailable (%s): using CustomCVForce", e)
        return "customcv"


def in_box(vals: dict, box: dict) -> bool:
    return all(box[n][0] <= v <= box[n][1] for n, v in vals.items() if n in box)


def which_basin(vals: dict, basins: dict) -> str:
    return next((k for k, b in basins.items() if in_box(vals, b)), "")


# =========================================================================== 実行
RESUME_JSON = "resume.json"


def read_resume(run_dir) -> dict | None:
    """run_dir のチェックポイント (resume.json と, それが指す checkpoint_*.zip) を返す。なければ None。"""
    p = Path(run_dir) / RESUME_JSON
    if not p.exists():
        return None
    info = json.loads(p.read_text())
    return info if (Path(run_dir) / info["checkpoint"]).exists() else None


def run_finished(run_dir) -> bool:
    p = Path(run_dir) / "run.json"
    return p.exists() and bool(json.loads(p.read_text()).get("finished"))


def _write_json_atomic(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float))
    tmp.replace(path)


class MultiCVRun:
    """cvdefs の各 CV に OPES / MetaD をかけて走らせる (1–3 次元).

    Simulation を作った後 (平衡化の後) に start() で力を System に足して Context を作り直し, stop() で取り除く。
    stop_at: この basin に hold_ps 続けて入ったら止める (反応したところで終える; None なら最後まで)。
    keep_frames: 直近のこの数のスナップショット (全原子の座標, snapshot_every ごと) をメモリに持つ (経路の開始構造)。
    checkpoint_ps: この間隔で PLUMM のチェックポイント (Context + バイアス + ログのハッシュ) を書く (0 で書かない)。
    resume: dir にチェックポイントがあればそこから続ける。System は書いたときと同じでなければならない
        (同じ設定で系を作り直す; PLUMM が System のハッシュで確かめる)。CUDA のエラー (例: 702) の後は Context が
        使えないので, 続きは新しいプロセスで resume=True にして走らせる。
    """

    def __init__(self, sysobj, label: str, cvdefs: list[CVDef], bias_names: list[str], s: EnhancedSettings,
                 outdir, basins: dict | None = None, path: tuple[str, str] = ("R", "P"),
                 stop_at: str | None = None, hold_ps: float = 2.0, keep_frames: int = 0, on_chunk=None,
                 checkpoint_ps: float = 0.0, resume: bool = False):
        self.sysobj, self.label, self.s = sysobj, label, s
        self.cvdefs, self.bias_names, self.basins, self.path = list(cvdefs), list(bias_names), basins or {}, path
        self.stop_at, self.hold_ps, self.keep_frames, self.on_chunk = stop_at, hold_ps, keep_frames, on_chunk
        self.checkpoint_ps, self.resume = checkpoint_ps, resume
        self.dir = Path(outdir) / f"{label}_{s.method}"
        self.frames: list[tuple[float, np.ndarray, np.ndarray, np.ndarray | None]] = []  # (t_ps, CV, pos nm, box nm)
        self.stopped_ps: float | None = None
        self.bias = None
        self._n_forces = None
        self.attempt = 0  # 何度目の再開か (0 = 最初から)
        self.resumed_from_ps: float | None = None
        self.last_checkpoint_ps: float | None = None
        self._start_step, self._history0, self._in_since0 = 0, [], None

    def start(self) -> None:
        plumm, _ = import_plumm()
        from openmm import unit

        sim, system, s = self.sysobj._sim, self.sysobj.system, self.s
        info = read_resume(self.dir) if self.resume else None
        if self.resume and info is None:
            log.warning("[%s] --resume: no checkpoint in %s; starting %s from the beginning", self.label, self.dir,
                        s.method)
        if info is None and self.dir.exists() and any(self.dir.iterdir()):
            backup = self.dir.with_name(self.dir.name + time.strftime(".bak-%Y%m%d-%H%M%S"))
            self.dir.rename(backup)
            log.warning("previous output moved to %s (PLUMM refuses to overwrite)", backup)
        self.dir.mkdir(parents=True, exist_ok=True)
        periodic = self.sysobj.periodic
        variables = [plumm.Variable(cd.cvpack_cv(periodic), sigma=cd.sigma / cd.scale, minimum=cd.lo / cd.scale,
                                    maximum=cd.hi / cd.scale, grid_points=s.grid_points) for cd in self.cvdefs]
        platform = sim.context.getPlatform().getName()
        backend = choose_backend(variables, s, platform)
        self._n_forces = system.getNumForces()
        # 壁は System に足すだけで, OPES の extra_biases には渡さない (理由はモジュールの説明)
        for cd, v in zip(self.cvdefs, variables):
            kappa = cd.wall_k * cd.scale ** 2
            if cd.wall_lo is not None:
                plumm.LowerWall(system, v, at=cd.wall_lo / cd.scale, kappa=kappa, label=f"lw_{cd.name}")
            if cd.wall_hi is not None:
                plumm.UpperWall(system, v, at=cd.wall_hi / cd.scale, kappa=kappa, label=f"uw_{cd.name}")
        common = dict(temperature=s.temperature * unit.kelvin, pace=s.pace, report_interval=s.report_every,
                      output_dir=str(self.dir), bias_backend=backend)
        if s.method == "opes":
            smin = []
            for cd, v in zip(self.cvdefs, variables):
                # PLUMM はカーネルを固定の格子に置くので, 幅が格子間隔の 2 倍を下回ると止まる
                spacing = (v.maximum - v.minimum) / (v.grid_points - 1)
                smin.append(max((cd.sigma_min if cd.sigma_min is not None else cd.sigma / 2) / cd.scale, 2.05 * spacing))
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="OPES CustomCVForce", category=RuntimeWarning)
                self.bias = plumm.OPES(system, variables, barrier=s.barrier * unit.kilojoule_per_mole,
                                       bias_factor=s.resolved_bias_factor(), sigma_min=smin, **common)
        elif s.method == "metad":
            self.bias = plumm.Metadynamics(system, variables, height=s.height * unit.kilojoule_per_mole,
                                           bias_factor=s.resolved_bias_factor(), **common)
        else:
            raise ValueError(f"unknown method {s.method}")
        sim.context.reinitialize(preserveState=True)
        self.variables = variables
        if info is not None:
            self._restore(info)
        else:
            sim.currentStep = 0  # PLUMM はステップ 0 から数える (COLVAR の time = この段階の経過時間)
            sim.context.setTime(0.0)
            meta = {"label": self.label, "cvdefs": [asdict(cd) for cd in self.cvdefs], "bias_names": self.bias_names,
                    "basins": self.basins, "path": list(self.path), "settings": asdict(s), "backend": backend,
                    "platform": platform, "cv_names": [v.name for v in variables],
                    "bias_factor": getattr(self.bias, "bias_factor", None), "stop_at": self.stop_at,
                    "hold_ps": self.hold_ps, "checkpoint_ps": self.checkpoint_ps}
            _write_json_atomic(self.dir / "run.json", meta)
        log.info("[%s] PLUMM %s on %s (backend %s, %s), pace %d; %s %s", self.label, s.method.upper(),
                 [f"{cd.name} ({cd.kind}, sigma {cd.sigma})" for cd in self.cvdefs], backend, platform, s.pace,
                 "start" if info is None else f"resumed at {self.resumed_from_ps:.1f} ps",
                 {cd.name: round(self.sysobj.cv_value(b), 3) for cd, b in zip(self.cvdefs, self.bias_names)})

    def _restore(self, info: dict) -> None:
        """チェックポイント を読む: ログをチェックポイントの時点の長さに切り詰めてから PLUMM に読ませる。"""
        for name, size in info["sizes"].items():
            f = self.dir / name
            if f.exists() and f.stat().st_size > size:
                with open(f, "r+b") as fh:
                    fh.truncate(size)
        try:
            self.bias.load_checkpoint(self.sysobj._sim, self.dir / info["checkpoint"])
        except ValueError as e:
            raise RuntimeError(f"[{self.label}] cannot resume from {self.dir / info['checkpoint']}: {e}. The rebuilt "
                               "system or the settings differ from the run that wrote it; start again without "
                               "--resume (the old output is moved aside)") from e
        self._start_step = int(info["step"])
        self.resumed_from_ps = float(info["t_ps"])
        self.attempt = int(info.get("attempt", 0)) + 1
        self._in_since0 = info.get("in_since")
        h = self.dir / info.get("fes_history", "")
        if h.is_file():
            d = np.load(h)
            self._history0 = [(float(t), F) for t, F in zip(d["t_ps"], d["F"]) if t <= self.resumed_from_ps + 1e-9]
        meta = json.loads((self.dir / "run.json").read_text())
        meta.setdefault("resumes", []).append({"from_ps": self.resumed_from_ps, "attempt": self.attempt,
                                               "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        _write_json_atomic(self.dir / "run.json", meta)
        log.warning("[%s] resumed %s from the checkpoint at %.1f ps (restart #%d); all-atom frames from before it "
                    "are not kept (path seeds come from the frames after it)", self.label, self.s.method,
                    self.resumed_from_ps, self.attempt)

    def _checkpoint(self, done: int, t_ps: float, history, in_since) -> None:
        import zipfile

        name = f"checkpoint_{done:012d}.zip"
        self.bias.save_checkpoint(self.sysobj._sim, self.dir / name)
        with zipfile.ZipFile(self.dir / name) as z:
            outputs = json.loads(z.read("metadata.json"))["outputs"]
        sizes = {n: (self.dir / n).stat().st_size for n in outputs}
        snaps = self.dir / "ml_snapshots.xyz"
        if snaps.exists():
            sizes[snaps.name] = snaps.stat().st_size
        hist = self.dir / "fes_history_ckpt.npz"
        tmp = hist.with_name(hist.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, t_ps=np.array([h[0] for h in history]), F=np.array([h[1] for h in history]))
        tmp.replace(hist)
        _write_json_atomic(self.dir / RESUME_JSON, {
            "checkpoint": name, "step": done, "t_ps": t_ps, "sizes": sizes, "in_since": in_since,
            "fes_history": hist.name, "attempt": self.attempt, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")})
        for old in self.dir.glob("checkpoint_*.zip"):
            if old.name != name:
                old.unlink()
        self.last_checkpoint_ps = t_ps

    def stop(self) -> None:
        """PLUMM の力 (バイアスと壁) を System から外して Context を作り直す。

        CUDA のエラーの後は Context が使えず作り直しも失敗する: そのときは例外を投げる (run_multi が最初の
        エラーを優先して記録する)。
        """
        if self.bias is not None:
            try:
                self.bias.close()
            except Exception as e:  # noqa: BLE001
                log.warning("[%s] closing the PLUMM bias failed: %s: %s", self.label, type(e).__name__, e)
        system = self.sysobj.system
        while self._n_forces is not None and system.getNumForces() > self._n_forces:
            system.removeForce(system.getNumForces() - 1)
        self.sysobj._sim.context.reinitialize(preserveState=True)

    def run(self, dt_fs: float) -> None:
        s = self.s
        n_total = int(round(s.sim_ps * 1000 / dt_fs))
        chunk = max(s.pace, (s.snapshot_every // s.pace) * s.pace)
        fes_every = max(chunk, int(round(s.fes_every_ps * 1000 / dt_fs)) // chunk * chunk)
        ck_every = max(chunk, int(round(self.checkpoint_ps * 1000 / dt_fs)) // chunk * chunk) \
            if self.checkpoint_ps > 0 else 0
        t0 = time.perf_counter()
        tag = self.label if self.attempt == 0 else f"{self.label}_r{self.attempt}"  # 再開後の軌跡は別のファイル
        with md_output(self.sysobj, self.dir, tag, dt_fs):
            hist = self._loop(n_total, chunk, fes_every, ck_every, self.dir / "ml_snapshots.xyz", dt_fs, t0)
        axes = self._axes()
        np.savez(self.dir / "fes_history.npz", t_ps=np.array([h[0] for h in hist]),
                 F=np.array([h[1] for h in hist]), **{f"axis{k}": a for k, a in enumerate(axes)})

    def _loop(self, n_total, chunk, fes_every, ck_every, traj, dt_fs, t0):
        from ase.io import write
        from openmm import unit

        sim, history, last_log = self.sysobj._sim, list(self._history0), 0.0
        done = done0 = self._start_step
        frames = deque(maxlen=max(1, self.keep_frames))
        box_stop = self.basins.get(self.stop_at) if self.stop_at else None
        in_since = self._in_since0
        while done < n_total:
            n = min(chunk, n_total - done)
            self.bias.step(sim, n)
            done += n
            t_ps = done * dt_fs / 1000
            snap = self.sysobj.ml_snapshot()
            vals = {cd.name: self.sysobj.cv_value(b) for cd, b in zip(self.cvdefs, self.bias_names)}
            snap.info.update(vals)
            snap.info["time_ps"] = t_ps
            write(traj, snap, format="extxyz", append=True)
            if self.keep_frames:
                st = sim.context.getState(getPositions=True)
                pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float32)
                bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) if self.sysobj.periodic \
                    else None
                frames.append((t_ps, np.array(list(vals.values())), pos, None if bv is None else np.array(bv)))
            if done % fes_every == 0 or done == n_total:
                history.append((t_ps, self._fes_grid()))
            if self.on_chunk is not None:
                self.on_chunk(t_ps, vals, which_basin(vals, self.basins))
            if box_stop is not None:
                if in_box(vals, box_stop):
                    in_since = t_ps if in_since is None else in_since
                    if t_ps - in_since >= self.hold_ps - 1e-9:
                        self.stopped_ps = t_ps
                        if not history or history[-1][0] != t_ps:
                            history.append((t_ps, self._fes_grid()))
                        log.info("[%s] reached %s at %.1f ps (stayed %.1f ps): stopping %s", self.label, self.stop_at,
                                 in_since, t_ps - in_since, self.s.method)
                        break
                else:
                    in_since = None
            el = time.perf_counter() - t0
            if el - last_log > 60 or done == n_total:
                last_log = el
                log.info("[%s] %s %.1f / %.1f ps  %s  [%s]  (%.2f ns/day)", self.label, self.s.method, t_ps,
                         self.s.sim_ps, " ".join(f"{k} {v:+.3f}" for k, v in vals.items()),
                         which_basin(vals, self.basins) or "-", (done - done0) * dt_fs * 1e-6 / el * 86400)
            if ck_every and done % ck_every == 0 and done < n_total:
                self._checkpoint(done, t_ps, history, in_since)
        self.frames = list(frames) if self.keep_frames else []
        meta = json.loads((self.dir / "run.json").read_text())
        meta.update(stopped_ps=self.stopped_ps, ran_ps=done * dt_fs / 1000, finished=True)
        _write_json_atomic(self.dir / "run.json", meta)
        return history

    def _axes(self) -> list[np.ndarray]:
        return [np.asarray(v.axis) * cd.scale for v, cd in zip(self.variables, self.cvdefs)]

    def _fes_grid(self) -> np.ndarray:
        """bias.free_energy() を (CV0, CV1, ...) の順の配列にして kcal/mol (最小 0) で返す。"""
        F = np.asarray(self.bias.free_energy(), dtype=float)
        F = np.transpose(F, axes=list(range(F.ndim))[::-1])  # PLUMM の格子は CV0 が最速 (軸が逆順)
        if self.s.method == "metad":
            F = np.where(F >= np.nanmax(F) - 1e-9, np.inf, F)  # ヒルが届いていない点
        F = F * KJ_TO_KCAL
        ok = np.isfinite(F)
        return F - F[ok].min() if ok.any() else F


def run_multi(sysobj, label: str, cvdefs: list[CVDef], bias_names: list[str], s: EnhancedSettings, outdir,
              dt_fs: float, **kw) -> MultiCVRun:
    """調和バイアスを切って OPES / MetaD を走らせ, 終わったら PLUMM の力を外す。Returns: MultiCVRun (.dir, .frames)

    途中で失敗したときは後片付け (stop) の失敗で最初のエラーを隠さない。
    """
    for b in bias_names:
        sysobj.set_bias(b, sysobj.cv_value(b), 0.0)
    run = MultiCVRun(sysobj, label, cvdefs, bias_names, s, outdir, **kw)
    t0 = time.perf_counter()
    run.start()
    try:
        run.run(dt_fs)
    except BaseException as e:
        where = f"the last checkpoint is at {run.last_checkpoint_ps:.1f} ps" if run.last_checkpoint_ps is not None \
            else ("no checkpoint written in this attempt" + (f" (resumed from {run.resumed_from_ps:.1f} ps)"
                                                             if run.resumed_from_ps is not None else ""))
        log.error("[%s] %s stopped by %s: %s; %s", label, s.method, type(e).__name__, str(e).splitlines()[0] if str(e)
                  else "", where)
        try:
            run.stop()
        except Exception as e2:  # noqa: BLE001  CUDA のエラーの後は Context が使えない: 最初のエラーを投げ直す
            log.error("[%s] cleanup after the failure also failed (%s: %s): the OpenMM Context is not usable any "
                      "more; restart the process (--resume continues from the checkpoint)", label,
                      type(e2).__name__, str(e2).splitlines()[0] if str(e2) else "")
        raise
    run.stop()
    log.info("[%s] %s finished in %.1f min", label, s.method, (time.perf_counter() - t0) / 60)
    return run


# =========================================================================== 解析
def read_colvar(path) -> tuple[list[str], np.ndarray]:
    """COLVAR を読む (実行中でも読めるように, 書きかけの行は捨てる)。"""
    fields, rows = None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#! FIELDS"):
            fields = line.split()[2:]
        elif line and not line.startswith("#") and fields and len(line.split()) == len(fields):
            try:
                rows.append([float(v) for v in line.split()])
            except ValueError:
                continue
    return fields or [], np.array(rows, dtype=float).reshape(-1, len(fields or []))


def load_run(run_dir) -> tuple[dict, EnhancedSettings, list[CVDef]]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    s = EnhancedSettings(**{k: v for k, v in meta["settings"].items() if k in EnhancedSettings.__dataclass_fields__})
    return meta, s, [CVDef(**c) for c in meta["cvdefs"]]


def colvar_cvs(run_dir) -> tuple[np.ndarray, np.ndarray, dict]:
    """(時刻 ps, CV の値 (N, ncv; 表示単位), 全列)。"""
    meta, s, cds = load_run(run_dir)
    fields, data = read_colvar(Path(run_dir) / "COLVAR")
    if not len(data):
        return np.zeros(0), np.zeros((0, len(cds))), {}
    cols = {f: data[:, k] for k, f in enumerate(fields)}
    X = np.stack([cols[cd.name] * cd.scale for cd in cds], axis=1)
    t = cols.get("time", np.arange(len(X), dtype=float))
    return t, X, cols


def bias_column(cols) -> str | None:
    """再重み付けに使う列 = OPES のバイアス V だけ (opes.bias)。古い COLVAR にある opes.total_bias (V + 壁) は使わない。"""
    return next((f for f in cols if f.endswith(".bias")), None)


def wall_energy(cds: list[CVDef], X: np.ndarray) -> np.ndarray:
    """壁のエネルギー (kJ/mol) を CV の値 X (N, ncv; 表示単位) から計算する (k Δ^2: PLUMED の UPPER_WALLS と同じ)。"""
    U = np.zeros(len(X))
    for k, cd in enumerate(cds):
        if cd.wall_lo is not None:
            U += cd.wall_k * np.maximum(0.0, cd.wall_lo - X[:, k]) ** 2
        if cd.wall_hi is not None:
            U += cd.wall_k * np.maximum(0.0, X[:, k] - cd.wall_hi) ** 2
    return U


def reweighted_fes(run_dir, bins: int = 60, transient: float | None = None) -> dict:
    """FES (kcal/mol, 最小 0; 配列は CV の順)。OPES は COLVAR を再重み付け, MetaD はバイアスの FES の最後。"""
    run_dir = Path(run_dir)
    meta, s, cds = load_run(run_dir)
    kT = KB_KJ * s.temperature
    hist = np.load(run_dir / "fes_history.npz") if (run_dir / "fes_history.npz").exists() else None
    out = {"method": s.method, "cvdefs": cds, "meta": meta, "kT_kcal": kT * KJ_TO_KCAL, "run_dir": run_dir}
    if hist is not None:
        out["history"] = {"t_ps": hist["t_ps"], "F": hist["F"], "axes": [hist[f"axis{k}"] for k in range(len(cds))]}
    if s.method == "opes":
        t, X, cols = colvar_cvs(run_dir)
        bias_col = bias_column(cols)
        start = int(len(X) * (s.transient if transient is None else transient))
        X, logw = X[start:], cols[bias_col][start:] / kT
        edges = [np.linspace(cd.lo, cd.hi, bins + 1) for cd in cds]
        H, _ = np.histogramdd(X, bins=edges, weights=np.exp(logw - logw.max()))
        with np.errstate(divide="ignore"):
            F = -kT * np.log(H) * KJ_TO_KCAL
        ok = np.isfinite(F)
        F = F - F[ok].min() if ok.any() else F
        w = np.exp(logw - logw.max())
        out.update(axes=[0.5 * (e[1:] + e[:-1]) for e in edges], F=F, n_samples=int(len(logw)),
                   ess=float(w.sum() ** 2 / (w ** 2).sum()))
    else:
        if hist is None:
            raise FileNotFoundError(run_dir / "fes_history.npz")
        out.update(axes=out["history"]["axes"], F=hist["F"][-1])
    return out


def basin_mask(axes, box: dict, names: list[str]) -> np.ndarray:
    grids = np.meshgrid(*axes, indexing="ij")
    m = np.ones(grids[0].shape, dtype=bool)
    for g, n in zip(grids, names):
        if n in box:
            lo, hi = box[n]
            m &= (g >= lo) & (g <= hi)
    return m


def basin_free_energy(F, mask, kT_kcal) -> float:
    f = F[mask & np.isfinite(F)]
    if f.size == 0:
        return float("nan")
    m = f.min()
    return float(m - kT_kcal * np.log(np.exp(-(f - m) / kT_kcal).sum()))


def lowest_saddle(F, mask_a, mask_b) -> tuple[float, tuple | None]:
    """basin a の極小と b の極小を結ぶ格子上の経路のうち, 最大値が最も低いもの (minimax) の鞍点。"""
    ok = np.isfinite(F)
    if not (ok & mask_a).any() or not (ok & mask_b).any():
        return float("nan"), None
    ia = np.unravel_index(np.argmin(np.where(mask_a & ok, F, np.inf)), F.shape)
    ib = np.unravel_index(np.argmin(np.where(mask_b & ok, F, np.inf)), F.shape)
    flat = F.ravel()
    order = np.argsort(np.where(np.isfinite(flat), flat, np.inf), kind="stable")
    parent = -np.ones(flat.size, dtype=np.int64)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    shape = F.shape
    a, b = np.ravel_multi_index(ia, shape), np.ravel_multi_index(ib, shape)
    for idx in order:
        if not np.isfinite(flat[idx]):
            break
        parent[idx] = idx
        coord = np.unravel_index(idx, shape)
        for d in range(len(shape)):
            for step in (-1, 1):
                nb = list(coord)
                nb[d] += step
                if 0 <= nb[d] < shape[d]:
                    j = np.ravel_multi_index(tuple(nb), shape)
                    if parent[j] >= 0:
                        parent[find(j)] = find(idx)
        if parent[a] >= 0 and parent[b] >= 0 and find(a) == find(b):
            return float(flat[idx]), coord
    return float("nan"), None


def basin_visits(run_dir) -> dict:
    """COLVAR から basin の訪問の順番を数える (実行中でも読める)。"""
    run_dir = Path(run_dir)
    meta, s, cds = load_run(run_dir)
    names = [cd.name for cd in cds]
    basins = meta.get("basins") or {}
    a, b = (meta.get("path") or ["R", "P"])[:2]
    t, X, cols = colvar_cvs(run_dir)
    out = {"time_ps": 0.0, "now": None, "sequence": [], "n_transitions_RP": 0, "first_product_ps": None}
    if not len(X):
        return out
    lab = [which_basin(dict(zip(names, x)), basins) for x in X]
    seq, first_p = [], None
    for ti, x in zip(t, lab):
        if x and (not seq or seq[-1] != x):
            seq.append(x)
        if x == b and first_p is None:
            first_p = float(ti)
    rp = [x for x in seq if x in (a, b)]
    out.update(time_ps=float(t[-1]), now=lab[-1] or "between", sequence=seq,
               n_transitions_RP=int(sum(1 for u, v in zip(rp, rp[1:]) if u != v)), first_product_ps=first_p,
               now_cv={n: float(X[-1, k]) for k, n in enumerate(names)})
    for f in ("opes.zed", "opes.neff"):
        if f in cols:
            out[f] = float(cols[f][-1])
    return out


def summarize_fes(res: dict) -> dict:
    """basin の自由エネルギー, 格子上の最も低い鞍点からの ΔG‡ (経路によらない目安), バイアスの FES での推移。"""
    meta, F, axes, kT = res["meta"], res["F"], res["axes"], res["kT_kcal"]
    names = [cd.name for cd in res["cvdefs"]]
    basins = meta.get("basins") or {}
    masks = {k: basin_mask(axes, box, names) for k, box in basins.items()}
    G = {k: basin_free_energy(F, m, kT) for k, m in masks.items()}
    summ = {"sampling": res["method"], "basin_G_kcal": G}
    a, b = meta.get("path", ["R", "P"])
    if a in masks and b in masks:
        ts, coord = lowest_saddle(F, masks[a], masks[b])
        fa = float(np.min(np.where(masks[a] & np.isfinite(F), F, np.inf)))
        summ["saddle_dG_barrier_kcal"] = ts - fa
        summ["basin_dG_reaction_kcal"] = G[b] - G[a]
        summ["saddle"] = {n: float(ax[c]) for n, ax, c in zip(names, axes, coord)} if coord is not None else None
    summ.update(n_samples=res.get("n_samples"), ess=res.get("ess"), backend=meta.get("backend"),
                sim_ps=meta["settings"]["sim_ps"], ran_ps=meta.get("ran_ps"), stopped_ps=meta.get("stopped_ps"))
    if (Path(res["run_dir"]) / "COLVAR").exists():
        v = basin_visits(res["run_dir"])
        summ["visits"] = {k: v.get(k) for k in ("n_transitions_RP", "first_product_ps", "sequence", "now")}
    hist = res.get("history")
    if hist is not None and a in masks and b in masks and len(hist["t_ps"]):
        hm = {k: basin_mask(hist["axes"], box, names) for k, box in basins.items()}
        dg = []
        for f in hist["F"]:
            ts, _ = lowest_saddle(f, hm[a], hm[b])
            dg.append(ts - float(np.min(np.where(hm[a] & np.isfinite(f), f, np.inf))))
        summ["saddle_dG_barrier_history_kcal"] = [float(v) for v in dg]
        summ["history_t_ps"] = [float(t) for t in hist["t_ps"]]
    return summ
