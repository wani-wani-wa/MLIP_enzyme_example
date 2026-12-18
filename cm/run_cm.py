#!/usr/bin/env python
"""コリスミ酸ムターゼ (B. subtilis CM, PDB 2CHT): ML/MM MD + umbrella sampling で Claisen 転位の PMF を出す.

ML 領域 (UMA uma-s-1p2p1, Nitro):
  基質 (コリスミ酸ジアニオン, 24 原子) + ポケットの側鎖 (CA-CB で切断, link-atom H) + 水 n_waters 個。
  側鎖は全電荷が 0 になるように選ぶ (cm_mlmm.pocket)。水は FIRES (cm_mlmm.fires) で
  「ML の水は ML でない水・イオンより常に基質の中心に近い」順序を保ち, 入れ替わらないようにする。
  → ML 領域の組成が固定のまま溶媒和を ML で扱える (UMA Nitro の CUDA graph を作り直さない)。
MM 領域: タンパク質 Amber14, 水 TIP3P-FB (剛体), イオン。基質の MM パラメータ (ML-MM 間の LJ と電荷) は OpenFF Sage + NAGL。
高速化 (RTX 5060 Ti):
  * ML 領域を ~150 原子以下に抑える (UMA の 1 回の呼び出しは原子数が少ないほど速い)
  * ML 領域の H に水素質量の再分配 (HMR, 3 amu) をかけて dt 1.5 fs (HMR なしの 1 fs と同じ程度の安全側)。
    平衡分布は質量によらないので PMF は変わらない
  * MM 部分 (~3 万原子) は OpenMM CUDA (mixed precision) で, UMA の呼び出しに比べて無視できる

反応座標  xi = d(C3-O7) - d(C1-C9)  (反応物 -1.8 Å, TS ~0, 生成物 +1.5 Å)
--env enzyme (酵素中; ML 全電荷 0) / water (水中の非触媒反応; ML = 基質 + 水, 全電荷 -2)
実験値 (25 °C): 水中 ΔG‡ ≈ 24.5 kcal/mol, B. subtilis CM 中 ΔG‡ ≈ 15.4 kcal/mol

例:
  uv run python cm/run_cm.py --config configs/cm_fires.toml
  uv run python cm/run_cm.py --config configs/cm_fires.toml --env enzyme --prod-ps 10
  uv run python cm/run_cm.py --config configs/cm_fires.toml --analyze-only
  uv run python cm/run_cm.py --config configs/cm_fires.toml --config configs/toy.toml   # GPU なしで流れの確認
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cm"))

import cm_system as cs  # noqa: E402
from cm_mlmm import mlmm  # noqa: E402
from cm_mlmm.calc import make_calculator, nitro_active, release_gpu_memory  # noqa: E402
from cm_mlmm.config import parse_with_config, save_config  # noqa: E402
from cm_mlmm.fires import add_fires, fires_status, write_fires  # noqa: E402
from cm_mlmm.mdout import add_output_args, quick_output  # noqa: E402
from cm_mlmm.mdout import settings_from_args as output_settings  # noqa: E402
from cm_mlmm.pocket import select_pocket  # noqa: E402
from cm_mlmm.runlog import Progress, setup_logging  # noqa: E402

XI_LABEL = "xi = d(C3-O7) - d(C1-C9) (Å)"
EXPERIMENT = {"water": 24.5, "enzyme": 15.4}
# 窓ごとの簡易チェック (run.log に WARNING; 詳しい確認は scripts/monitor.py)
WARN_SHIFT_A = 0.35  # |<xi> - 窓の中心| がこれより大きい: バイアスが構造を支えきれていない
WARN_FIRES_GAP_A = -0.5  # FIRES の隙間がこれより負: ML の水と MM の水が入れ替わりかけている


def build_system(env: str, args, protein, ligand, charges, out: Path):
    calc = make_calculator(args.backend, model=args.model, inference=args.inference, device=args.device)
    lig_sel = [f"{cs.LIG_CHAIN}:{args.resseq}"]
    choice = {}

    def pocket_fn(top, xyz, core):
        center = None
        if args.fires_center:
            center = [a.index for a in top.atoms() if a.residue.chain.id == cs.LIG_CHAIN
                      and str(a.residue.id).strip() == args.resseq and a.name == args.fires_center][0]
        pc = select_pocket(top, xyz, core, ligand.charge, center=center, cutoff=args.pocket_cutoff,
                           neutral_cutoff=args.neutral_cutoff, extend=args.charge_extend, n_waters=args.n_waters,
                           neutral=env == "enzyme" and not args.no_neutral)
        choice["pocket"] = pc
        return pc.atoms

    padding = args.padding if env == "enzyme" else max(args.padding, args.water_padding)
    sysobj = mlmm.build_mlmm_system(
        calc, lig_sel, protein=protein if env == "enzyme" else None, ligand=ligand, ligand_charges=charges,
        padding_nm=padding, ionic_strength_M=args.ionic_strength, box_shape=args.box_shape, cutoff_nm=args.cutoff,
        constraints=args.constraints, outdir=out, extra_ml_fn=pocket_fn,
        embedding=args.embedding, emle_method=args.emle_method, device=args.device,
    )
    pc = choice["pocket"]
    (out / "pocket.json").write_text(json.dumps({**pc.summary(), "ml_atoms_total": len(sysobj.ml_atoms),
                                                 "link_atoms": sysobj.n_caps, "ml_charge": sysobj.ml_charge},
                                                indent=1))
    if env == "enzyme" and not args.no_neutral and sysobj.ml_charge != 0:
        logging.warning("ML region charge is %+d (not neutral)", sysobj.ml_charge)
    logging.info("[%s] ML region: %d atoms + %d link H, charge %+d", env, len(sysobj.ml_atoms), sysobj.n_caps,
                 sysobj.ml_charge)
    if len(sysobj.ml_atoms) > args.max_ml_atoms:
        raise SystemExit(f"ML region has {len(sysobj.ml_atoms)} atoms (> --max-ml-atoms {args.max_ml_atoms}); "
                         "lower --neutral-cutoff / --n-waters, or raise --max-ml-atoms")

    center = sysobj.index(f"{cs.LIG_CHAIN}:{args.resseq}:{args.fires_center}") if args.fires_center else None
    if center is None:  # pocket と同じ規則 (芯の重心に最も近い基質の原子)
        lig = [a for a in sysobj.topology.atoms() if a.residue.chain.id == cs.LIG_CHAIN]
        from openmm import unit

        pos = np.array(sysobj.positions.value_in_unit(unit.angstrom))
        heavy = [a.index for a in lig if a.element.symbol != "H"]
        c = pos[heavy].mean(0)
        center = min((a.index for a in lig), key=lambda i: np.linalg.norm(pos[i] - c))
    if args.n_waters > 0:
        add_fires(sysobj, center, k_kj_per_A2=args.fires_k, beta_per_A=args.fires_beta)
    if args.hmr > 0:
        mlmm.repartition_hydrogen_mass(sysobj, args.hmr)
    return sysobj, calc


def run_env(env: str, args, protein, ligand, charges) -> dict:
    out = Path(args.out) / env
    out.mkdir(parents=True, exist_ok=True)
    centers = list(np.round(np.arange(args.xi_start, args.xi_end + 1e-6, args.dxi), 4))

    if not args.analyze_only:
        prog = Progress(out, env, n_windows=len(centers), centers_A=[float(c) for c in centers],
                        temperature_K=args.temperature, k_kj_per_A2=args.k)
        try:
            _sample(env, args, protein, ligand, charges, out, centers, prog)
        except BaseException as e:
            stage = prog.data["stage"]
            prog.fail(e)
            logging.exception("[%s] failed in stage %s", env, stage)
            raise
        prog.stage("wham")

    windows = mlmm.load_windows(out, "us")
    x, pmf = mlmm.wham(windows, temperature=args.temperature, n_bins=args.bins)
    summ = mlmm.pmf_summary(x, pmf, reactant_side="left")
    summ["experiment_dG_barrier_kcal"] = EXPERIMENT[env]
    np.savetxt(out / "pmf.csv", np.c_[x, pmf], delimiter=",", header="xi_A,pmf_kcal", comments="")
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    logging.info("[%s] %s", env, summ)
    if not args.analyze_only:
        prog.stage("done", **summ)
    return {"x": x, "pmf": pmf, **summ}


def prepare_reactant(env, args, protein, ligand, charges, out: Path, prog: Progress, add_cvs=None,
                     restore: str | Path | bool | None = None):
    """系を作り, TS 近傍構造から反応物 (xi = --xi-start) へ運んで平衡化する。

    add_cvs(sysobj): Simulation を作る前に CV (バイアス) を足す口 (explore_cm.py が使う)。
    restore: 再開用。State の XML (save_state で書いたもの) ならそれを読み, True なら何も読まずに (後で
        チェックポイントを読む), どちらも運搬と平衡化を飛ばす。
    Returns: (sysobj, calc, fires_log)
    """
    prog.stage("build")
    sysobj, calc = build_system(env, args, protein, ligand, charges, out)
    prog.update(ml_atoms=len(sysobj.ml_atoms), link_atoms=sysobj.n_caps, ml_charge=sysobj.ml_charge,
                n_atoms=sysobj.topology.getNumAtoms())
    sysobj.outputs = output_settings(args)
    ix = {n: sysobj.index(f"{cs.LIG_CHAIN}:{args.resseq}:{n}") for n in ("C1", "C3", "O7", "C9")}
    sysobj.add_cv_bias("xi", [(ix[a], ix[b], c) for a, b, c in cs.XI_TERMS], args.k)
    if add_cvs is not None:
        add_cvs(sysobj)
    if env == "enzyme":
        sysobj.add_position_restraints(mlmm.heavy_protein_atoms(sysobj), k_kj_per_nm2=args.restraint_k)
    sysobj.simulation(
        temperature=args.temperature, dt_fs=args.dt, friction_ps=args.friction,
        pressure_bar=args.pressure if args.ensemble == "NPT" else None, barostat_interval=args.barostat_interval,
        platform=args.platform, precision=args.precision,
    )
    fires_log = {}
    if restore:
        # 最初の構造で一度エネルギーを計算しておく (最初の構造を覚える計算機 (toy) が元の実行と同じになるように;
        # UMA ではただのウォームアップ)
        sysobj._sim.context.getState(getEnergy=True)
        if restore is not True:
            load_state(sysobj, restore)
            logging.info("[%s] restored the prepared state from %s (steering and equilibration skipped)", env, restore)
        if getattr(sysobj, "fires", None) is not None:
            old = out / "fires.json"
            fires_log = json.loads(old.read_text()).get("status", {}) if old.exists() else {}
            fires_log["restored"] = fires_status(sysobj)
        return sysobj, calc, fires_log
    if getattr(sysobj, "fires", None) is not None:
        fires_log["start"] = fires_status(sysobj)
        write_fires(sysobj, out / "fires.json", status=fires_log)
    # TSA 由来の構造 (xi ~ 0) から反応物側へ運び, 平衡化
    prog.stage("steer", xi_A=sysobj.cv_value("xi"))
    mlmm.steer(sysobj, "xi", args.xi_start, k_kj_per_A2=args.k, min_iters=args.steer_min_iters)
    prog.stage("equilibrate", xi_A=sysobj.cv_value("xi"))
    mlmm.equilibrate(sysobj, "xi", args.xi_start, restrained_ps=args.eq_restrained_ps, free_ps=args.eq_free_ps,
                     dt_fs=args.dt, outdir=out, min_iters=args.min_iters)
    prog.update(nitro=nitro_active(calc))
    logging.info("Nitro active: %s", prog.data["nitro"])
    if fires_log:
        fires_log["equilibrated"] = fires_status(sysobj)
        write_fires(sysobj, out / "fires.json", status=fires_log)
        logging.info("[%s] FIRES after equilibration: %s", env, fires_log["equilibrated"])
    return sysobj, calc, fires_log


def save_state(sysobj, path: Path) -> None:
    """Context の状態 (座標・速度・箱・パラメータ) を XML に書く (原子の数と順は同じ系でしか読めない)。"""
    import openmm as mm

    st = sysobj._sim.context.getState(getPositions=True, getVelocities=True, getParameters=True,
                                      enforcePeriodicBox=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(mm.XmlSerializer.serialize(st))
    tmp.replace(path)


def load_state(sysobj, path: Path) -> None:
    import openmm as mm

    st = mm.XmlSerializer.deserialize(Path(path).read_text())
    n = len(st.getPositions())
    if n != sysobj.topology.getNumAtoms():
        raise SystemExit(f"{path} has {n} atoms but the rebuilt system has {sysobj.topology.getNumAtoms()}")
    sysobj._sim.context.setState(st)


def window_callback(env: str, sysobj, prog: Progress, shift_warn: float = WARN_SHIFT_A):
    """umbrella_sampling(on_window=...) 用: 窓ごとに progress.json を更新し, おかしければ WARNING。"""
    has_fires = getattr(sysobj, "fires", None) is not None

    def on_window(i, win, stats):
        mean, std = float(win.samples.mean()), float(win.samples.std())
        entry = {"i": i, "center_A": float(win.center), "mean_A": round(mean, 4), "std_A": round(std, 4),
                 "wall_s": round(stats["wall_s"], 1), "ns_day": round(stats["ns_day"], 3),
                 "n_samples": stats["n_samples"], "flags": []}
        if abs(mean - win.center) > shift_warn:
            entry["flags"].append(f"<cv> is {mean - win.center:+.2f} away from the center")
        if has_fires:
            st = fires_status(sysobj)
            entry["fires"] = st
            if st["gap_A"] < WARN_FIRES_GAP_A:
                entry["flags"].append(f"FIRES gap {st['gap_A']:+.2f} Å (ML/MM waters swapping)")
        for f in entry["flags"]:
            logging.warning("[%s] window %d (center %+.2f): %s", env, i + 1, win.center, f)
        prog.window(entry)

    return on_window


def finish_fires(env, sysobj, fires_log: dict, out: Path) -> None:
    if fires_log:
        fires_log["end"] = fires_status(sysobj)
        write_fires(sysobj, out / "fires.json", status=fires_log)
        logging.info("[%s] FIRES at the end: %s", env, fires_log["end"])


def window_guard(args) -> mlmm.WindowGuard:
    """壊れた窓の扱い (mlmm.WindowGuard) を引数から。"""
    return mlmm.WindowGuard(check_ps=getattr(args, "win_check_ps", 0.15), retries=getattr(args, "win_retries", 2),
                            max_failed_in_row=getattr(args, "win_max_failed", 2))


def _sample(env, args, protein, ligand, charges, out: Path, centers: list[float], prog: Progress) -> None:
    t0 = time.perf_counter()
    sysobj, calc, fires_log = prepare_reactant(env, args, protein, ligand, charges, out, prog)
    prog.stage("umbrella", xi_A=sysobj.cv_value("xi"), fires=fires_log.get("equilibrated"))
    mlmm.umbrella_sampling(
        sysobj, "xi", centers, k_kj_per_A2=args.k, equil_ps=args.win_equil_ps, prod_ps=args.prod_ps,
        dt_fs=args.dt, sample_every=args.sample_every, snapshot_every=args.snapshot_every, outdir=out, label="us",
        on_window=window_callback(env, sysobj, prog), guard=window_guard(args),
    )
    finish_fires(env, sysobj, fires_log, out)
    sysobj.save_pdb(out / "final.pdb")
    logging.info("[%s] sampling finished in %.1f min", env, (time.perf_counter() - t0) / 60)
    del sysobj
    release_gpu_memory()


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    for env, r in res.items():
        ax.plot(r["x"], r["pmf"], lw=2, label=f"{env} (ΔG‡ {r['dG_barrier_kcal']:.1f}; exp. {EXPERIMENT[env]})")
    ax.set_xlabel(XI_LABEL)
    ax.set_ylabel("PMF (kcal/mol)")
    ax.set_title("Chorismate → prephenate (ML/MM, FIRES)", fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("run")
    g.add_argument("--out", default="results/cm_fires", help="出力先")
    g.add_argument("--analyze-only", action="store_true", help="サンプリングせず WHAM だけやり直す")
    g.add_argument("--quick", action="store_true", help="動作確認用の極短設定 (他の設定を上書きする)")

    g = p.add_argument_group("system")
    g.add_argument("--env", nargs="+", default=["enzyme", "water"], choices=["enzyme", "water"],
                   help="酵素中 / 水中 (非触媒反応)")
    g.add_argument("--workdir", default="data/2CHT", help="PDB と前処理結果の置き場所")
    g.add_argument("--chain", default="A", help="TSA の鎖 ID")
    g.add_argument("--resseq", default="203", help="TSA の残基番号")
    g.add_argument("--ph", type=float, default=7.0, help="プロトン化状態を決める pH (PDBFixer)")
    g.add_argument("--padding", type=float, default=1.0, help="溶質から箱の端までの水の厚さ (nm; 水中は 1.5 以上)")
    g.add_argument("--water-padding", type=float, default=1.5,
                   help="水中 (env water) の水の厚さの最小値 (nm)。EMLE では箱の幅の半分が カットオフ + ML 領域の半径 "
                        "(~1.7 nm) を超える必要があるので 2.5 にする (configs/emle.toml)")
    g.add_argument("--box-shape", default="dodecahedron", choices=["dodecahedron", "octahedron", "cube"])
    g.add_argument("--ionic-strength", type=float, default=0.15, help="NaCl のイオン強度 (M)")
    g.add_argument("--cutoff", type=float, default=1.0, help="MM の実空間カットオフ (nm, PME)")
    g.add_argument("--constraints", default="HBonds", choices=["HBonds", "AllBonds", "HAngles", "None"],
                   help="MM 部分の結合拘束 (ML 領域の H は常に拘束しない)")

    g = p.add_argument_group("ml region")
    g.add_argument("--pocket-cutoff", type=float, default=3.0,
                   help="荷電側鎖を ML に入れる距離 (側鎖の原子と基質の原子の最短距離, H 込み, Å)")
    g.add_argument("--neutral-cutoff", type=float, default=2.5, help="中性の側鎖を ML に入れる距離 (Å)")
    g.add_argument("--charge-extend", type=float, default=2.0,
                   help="全電荷を 0 にするために足してよい荷電側鎖の距離の延長 (Å)")
    g.add_argument("--no-neutral", action="store_true", help="全電荷を 0 に合わせない")
    g.add_argument("--n-waters", type=int, default=6, help="ML 領域に入れる水の数 (FIRES の内側; 0 で水なし)")
    g.add_argument("--max-ml-atoms", type=int, default=200, help="ML 領域の原子数の上限 (超えたら止める; 速度の目安)")
    g.add_argument("--embedding", default="mechanical", choices=["mechanical", "emle"],
                   help="ML–MM の静電: mechanical = ML 原子の固定 MM 電荷 / emle = EMLE (openmm-ml 1.9; ML 電荷の"
                        "予測と分極。uv sync --group emle が必要。link-atom 不可なので側鎖を ML に入れない設定で使う)")
    g.add_argument("--emle-method", default="electrostatic", choices=["electrostatic", "nonpol"],
                   help="EMLE の方法: electrostatic = 静的 + 誘起 (分極) / nonpol = 静的だけ (分極なし)")

    g = p.add_argument_group("fires")
    g.add_argument("--fires-center", default="", help="FIRES の中心にする基質の原子名 (空なら重心に最も近い原子)")
    g.add_argument("--fires-k", type=float, default=100.0,
                   help="FIRES の強さ (kJ/mol/Å^2; 順序が逆になった内側 × 外側の組ごとに ½k (r_in − r_out)^2)")
    g.add_argument("--fires-beta", type=float, default=None,
                   help="使わない (以前の滑らかな FIRES の設定; 古い設定ファイルを読めるように残している)")

    g = p.add_argument_group("calculator")
    g.add_argument("--backend", default="uma", choices=["uma", "toy"], help="toy = 流れの確認用 (化学的に無意味)")
    g.add_argument("--model", default="uma-s-1p2p1", help="fairchem のチェックポイント")
    g.add_argument("--inference", default="default", help="default (= Nitro) / high-precision")
    g.add_argument("--device", default="cuda", help="UMA のデバイス")

    g = p.add_argument_group("md")
    g.add_argument("--temperature", type=float, default=300.0, help="温度 (K)")
    g.add_argument("--dt", type=float, default=1.5, help="時間刻み (fs)。--hmr 0 なら 1.0 に")
    g.add_argument("--hmr", type=float, default=3.0, help="ML 領域の H の質量 (amu; 0 で HMR なし)")
    g.add_argument("--friction", type=float, default=1.0, help="Langevin の摩擦係数 (1/ps)")
    g.add_argument("--ensemble", default="NPT", choices=["NPT", "NVT"])
    g.add_argument("--pressure", type=float, default=1.0, help="NPT の圧力 (bar)")
    g.add_argument("--barostat-interval", type=int, default=25, help="MC バロスタットの試行間隔 (steps)")
    g.add_argument("--platform", default="CUDA", help="OpenMM platform: CUDA / OpenCL / CPU")
    g.add_argument("--precision", default="mixed", choices=["mixed", "single", "double"])

    g = p.add_argument_group("equilibration")
    g.add_argument("--min-iters", type=int, default=1000, help="平衡化前のエネルギー最小化の反復数")
    g.add_argument("--steer-min-iters", type=int, default=300, help="TS 近傍から反応物側へ運ぶ各点の最小化の反復数")
    g.add_argument("--eq-restrained-ps", type=float, default=20.0, help="タンパク質重原子 (ML 以外) を位置拘束した MD (ps)")
    g.add_argument("--eq-free-ps", type=float, default=20.0, help="拘束なしの MD (ps)")
    g.add_argument("--restraint-k", type=float, default=1000.0, help="位置拘束の強さ (kJ/mol/nm^2)")

    g = p.add_argument_group("umbrella")
    g.add_argument("--xi-start", type=float, default=cs.XI_REACTANT, help="最初の窓の中心 (Å, 反応物側)")
    g.add_argument("--xi-end", type=float, default=cs.XI_PRODUCT, help="最後の窓の中心 (Å, 生成物側)")
    g.add_argument("--dxi", type=float, default=0.1, help="窓の間隔 (Å)")
    g.add_argument("--k", type=float, default=700.0, help="バイアスの力の定数 (kJ/mol/Å^2)")
    g.add_argument("--win-equil-ps", type=float, default=1.0, help="各窓の平衡化 (ps)")
    g.add_argument("--prod-ps", type=float, default=5.0, help="各窓のサンプリング (ps)")
    g.add_argument("--sample-every", type=int, default=10, help="反応座標を記録する間隔 (steps)")
    g.add_argument("--snapshot-every", type=int, default=500, help="ML 領域の構造を書き出す間隔 (steps)")
    g.add_argument("--win-check-ps", type=float, default=0.15,
                   help="窓の途中で ML 領域の構造 (結合が切れて原子が飛んでいないか) を調べる間隔 (ps; 0 で NaN だけ)")
    g.add_argument("--win-retries", type=int, default=2,
                   help="壊れた窓を開始状態から時間刻み 1/2 でやり直す回数 (それでも壊れたら窓を捨てる)")
    g.add_argument("--win-max-failed", type=int, default=2,
                   help="この数の窓が続けて壊れたら umbrella sampling をそこで終える (それまでの窓で WHAM)")

    add_output_args(p)
    g = p.add_argument_group("analysis")
    g.add_argument("--bins", type=int, default=80, help="WHAM のビン数")
    return p


def apply_quick(args) -> None:
    """--quick: 流れの確認用の極短設定 (toy 計算機と組み合わせる)。"""
    quick_output(args)
    args.eq_restrained_ps = args.eq_free_ps = 0.02
    args.win_equil_ps, args.prod_ps, args.dxi, args.padding = 0.005, 0.02, 0.5, 0.6
    args.snapshot_every = args.sample_every
    args.steer_min_iters = 20


def main():
    args = parse_with_config(build_parser())
    if args.quick:
        apply_quick(args)
    save_config(args, Path(args.out) / "config_used.toml")
    logpath = setup_logging(args.out)
    logging.info("log: %s  (progress: %s/<env>/progress.json; check with scripts/monitor.py %s)", logpath, args.out,
                 args.out)
    protein, ligand, charges = cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)

    res = {env: run_env(env, args, protein, ligand, charges) for env in args.env}
    out = Path(args.out)
    plot(res, out / "pmf.png")
    summary = {env: {k: v for k, v in r.items() if k not in ("x", "pmf", "err")} for env, r in res.items()}
    if {"enzyme", "water"} <= set(res):
        summary["ddG_barrier_enzyme_minus_water_kcal"] = res["enzyme"]["dG_barrier_kcal"] - res["water"]["dG_barrier_kcal"]
        summary["ddG_barrier_experiment_kcal"] = EXPERIMENT["enzyme"] - EXPERIMENT["water"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
