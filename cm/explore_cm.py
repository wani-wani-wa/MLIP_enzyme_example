#!/usr/bin/env python
"""コリスミ酸ムターゼ: 指定した CV に OPES / WT-MetaD (PLUMM) をかけて反応経路を決め, 経路に沿った自由エネルギーを出す.

系 (ML 領域 = 基質 + 全電荷 0 のポケット + FIRES の水, HMR, NPT) と反応物までの準備は cm/run_cm.py と同じ。

  1. TS 近傍構造 → 反応物 (xi = --xi-start) へ運んで平衡化
  2. --cv の CV (既定: d(C3-O7), d(C1-C9)) に OPES (または WT-MetaD) をかける。
     --stop-at P なら生成物の basin に --hold-ps 続けて入ったところで止める
  3. FES (OPES: 再重み付け / MetaD: −γ/(γ−1) V) から反応経路を決める (--path-method)
       string   : 反応した軌跡を初期値に, FES 上の string 法で最小自由エネルギー経路 (MFEP)
       reactive : 反応した軌跡 (最後に R を出てから最初に P に入るまで) を平滑化したもの
  4. 経路に沿った自由エネルギー F(s) (FES を経路の周りの管に射影) と ΔG‡ / ΔG
  5. (オプション --path-us) 経路に沿った umbrella sampling + WHAM (cm/path_us.py と同じ; 後から別に流してもよい)

出力 (<out>/<env>/):
  explore_<method>/          PLUMM の出力 (COLVAR, KERNELS / HILLS, run.json), explore_md.csv, ML 領域の構造
  fes.npz                    FES (kcal/mol) と軸
  path.json                  経路 (CV 空間の点, CV の定義, 経路の作り方)
  path_profile.csv / .png    経路に沿った自由エネルギー
  path_seeds.npz             経路の各点に近い全原子の座標 (経路 US の開始構造)
  summary.json               ΔG‡, ΔG (経路), 鞍点からの ΔG‡ (経路によらない目安), basin の自由エネルギー, 実験値

例:
  uv run python cm/explore_cm.py --config configs/cm_opes.toml
  uv run python cm/explore_cm.py --config configs/cm_opes.toml --method metad --env water
  uv run python cm/explore_cm.py --config configs/cm_opes.toml --cv "xi=combo:C3-O7*1,C1-C9*-1;lo=-2.5;hi=2.5" \\
      --basin "R=xi:-2.5,-1.0" "P=xi:1.0,2.5"
  uv run python cm/explore_cm.py --config configs/cm_opes.toml --analyze-only --path-method reactive
  uv run python cm/explore_cm.py --config configs/cm_opes.toml --config configs/toy.toml   # GPU なしで流れの確認

途中で止まったとき (例: CUDA_ERROR_LAUNCH_TIMEOUT (702)):
  OPES / MetaD は --checkpoint-ps ごとにチェックポイント (explore_<method>/checkpoint_*.zip, resume.json) を書き,
  平衡化した状態は prepared_state.xml に残す。CUDA のエラーの後はプロセス内では続けられないので,
  --retries 回まで新しいプロセスで --resume を付けて自動で続ける (終わった環境は飛ばし, OPES はチェックポイントから,
  なければ平衡化した状態から)。手で続けるなら同じコマンドに --resume を付ける。
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import run_cm  # noqa: E402  (cm/ がスクリプトの場所なので import できる; src/ も run_cm が sys.path に足す)
import cm_system as cs  # noqa: E402
from cm_mlmm import enhanced as enh  # noqa: E402
from cm_mlmm import rxpath  # noqa: E402
from cm_mlmm.calc import release_gpu_memory  # noqa: E402
from cm_mlmm.config import parse_with_config, save_config  # noqa: E402
from cm_mlmm.runlog import Progress, setup_logging  # noqa: E402

DEFAULT_CVS = [
    "d_CO=distance:C3,O7;lo=1.0;hi=4.5;wall_hi=4.0",  # 切れる結合
    "d_CC=distance:C1,C9;lo=1.0;hi=5.5;wall_hi=5.0",  # できる結合 (水中の pseudo-diequatorial 配座は ~4.5 Å)
]
DEFAULT_BASINS = ["R=d_CO:1.0,1.8;d_CC:2.4,5.5", "P=d_CO:2.4,4.5;d_CC:1.0,1.8"]


def build_parser():
    p = run_cm.build_parser()
    p.description = __doc__
    p.set_defaults(out="results/cm_explore")
    g = p.add_argument_group("cv", "バイアスをかける CV と反応物 / 生成物の basin")
    g.add_argument("--cv", nargs="+", default=DEFAULT_CVS,
                   help="CV (1–3 本)。'名前=種類:原子[;キー=値]'。種類 distance / combo / coordination / pt "
                        "(書式は src/cm_mlmm/enhanced.py)。原子は C3 (基質) または A:78:OE1")
    g.add_argument("--basin", nargs="+", default=DEFAULT_BASINS,
                   help="basin の箱 'R=cv:lo,hi;cv:lo,hi' (R = 反応物, P = 生成物)")
    g = p.add_argument_group("explore", "OPES / WT-MetaD (PLUMM)")
    g.add_argument("--method", default="opes", choices=["opes", "metad"])
    g.add_argument("--enh-ps", type=float, default=1000.0, help="OPES / MetaD の最長の長さ (ps)")
    g.add_argument("--stop-at", default="P", help="この basin に --hold-ps 続けて入ったら止める ('none' で最後まで)")
    g.add_argument("--hold-ps", type=float, default=2.0)
    g.add_argument("--pace", type=int, default=500, help="カーネル (ヒル) を置く間隔 (steps)")
    g.add_argument("--barrier", type=float, default=120.0,
                   help="OPES の BARRIER (kJ/mol)。越えたい障壁より少し大きく (120 kJ/mol ≈ 29 kcal/mol)")
    g.add_argument("--bias-factor", type=float, default=None, help="γ。既定 OPES = barrier/kT, MetaD = 15")
    g.add_argument("--height", type=float, default=1.2, help="MetaD のヒルの初期の高さ (kJ/mol)")
    g.add_argument("--grid-points", type=int, default=None, help="CV ごとの格子点数 (既定: 間隔 sigma/5)")
    g.add_argument("--bias-backend", default="auto", choices=["auto", "device", "customcv"],
                   help="PLUMM のバイアスの評価: device = PLUMM の CUDA カーネル, customcv = OpenMM の CustomCVForce")
    g.add_argument("--colvar-every", type=int, default=50, help="COLVAR を書く間隔 (steps; 反応した軌跡の解像度)")
    g.add_argument("--enh-snapshot-every", type=int, default=500,
                   help="ML 領域の構造と全原子の座標 (経路 US の開始構造) を取る間隔 (steps; pace の倍数に丸める)")
    g.add_argument("--keep-frames", type=int, default=400, help="メモリに持つ全原子の座標の数 (直近のもの)")
    g.add_argument("--fes-every-ps", type=float, default=50.0, help="バイアスの FES を記録する間隔 (ps)")
    g.add_argument("--transient", type=float, default=0.2, help="OPES の再重み付けで捨てる最初の割合")
    g = p.add_argument_group("restart", "チェックポイントと自動の再開")
    g.add_argument("--checkpoint-ps", type=float, default=5.0,
                   help="OPES / MetaD のチェックポイントを書く間隔 (ps; 0 で書かない)")
    g.add_argument("--resume", action="store_true",
                   help="前の実行の続きから: 終わった環境は飛ばし, OPES はチェックポイント (なければ平衡化した状態) から")
    g.add_argument("--retries", type=int, default=3,
                   help="GPU のエラー (CUDA, NaN など) で落ちたとき, 新しいプロセスで --resume して続ける回数 (0 で しない)")
    g.add_argument("--retry-wait", type=float, default=30.0, help="再開までに待つ秒数 (GPU が落ち着くまで)")
    g = p.add_argument_group("path", "反応経路と経路に沿った自由エネルギー")
    g.add_argument("--path-method", default="string", choices=["string", "reactive"])
    g.add_argument("--path-spacing", type=float, default=0.1, help="経路の点の間隔 (CV の単位)")
    g.add_argument("--path-smooth", type=int, default=5, help="反応した軌跡を平滑化する窓 (点の数)")
    g.add_argument("--fes-bins", type=int, default=60, help="FES の格子 (CV ごと)")
    g.add_argument("--tube-z", type=float, default=0.05, help="F(s) に入れる経路の周りの管の太さ (z, CV 単位^2)")
    g = p.add_argument_group("path us", "(オプション) 経路に沿った umbrella sampling + WHAM")
    g.add_argument("--path-us", action="store_true", help="経路が決まったら続けて経路に沿った US + WHAM をする")
    g.add_argument("--path-k", type=float, default=700.0, help="s のバイアスの力の定数 (kJ/mol/単位^2)")
    g.add_argument("--path-ds", type=float, default=0.1, help="窓の間隔 (s)")
    g.add_argument("--path-zmax", type=float, default=0.1, help="経路からのずれ z の壁の位置 (単位^2)")
    g.add_argument("--path-kz", type=float, default=5000.0, help="z の壁の強さ")
    g.add_argument("--path-end-windows", type=int, default=2,
                   help="経路の終点の basin の底 (窓の平均が basin 内で, 下り坂の平均力 < --path-end-force) の窓が"
                        "この数だけ続いたら残りの窓を飛ばす (0 で最後まで)")
    g.add_argument("--path-end-force", type=float, default=12.0,
                   help="basin の底とみなす下り坂の平均力 k(<s> − 中心) の上限 (kJ/mol/単位; 0.1 Å で ~0.3 kcal/mol)")
    g.add_argument("--path-fill-k", type=float, default=3.0,
                   help="隣の窓とサンプルが重ならない区間に足す窓の力の定数 (path-k の倍数; 0 で足さない)")
    g.add_argument("--path-fill-max", type=int, default=6, help="足す窓の数の上限")
    g.add_argument("--path-max-grad", type=float, default=10.0,
                   help="経路の周りの管 (z < 1.5 path-zmax) の中で許す |ds/dx| の最大値。経路を決めるときはこれ以下に"
                        "なるまで平滑化し, 経路 US はこれを超える経路では始めない (0 で調べない)")
    return p


def apply_quick(args) -> None:
    run_cm.apply_quick(args)
    args.enh_ps, args.pace, args.colvar_every, args.fes_every_ps, args.enh_snapshot_every = 0.6, 20, 10, 0.1, 20
    args.hold_ps, args.fes_bins = 0.02, 30
    args.checkpoint_ps = 0.1


def settings(args) -> enh.EnhancedSettings:
    return enh.EnhancedSettings(
        method=args.method, temperature=args.temperature, sim_ps=args.enh_ps, pace=args.pace,
        grid_points=args.grid_points, height=args.height, bias_factor=args.bias_factor, barrier=args.barrier,
        backend=args.bias_backend, report_every=args.colvar_every, snapshot_every=args.enh_snapshot_every,
        fes_every_ps=args.fes_every_ps, transient=args.transient,
    )


def resolver(args):
    return lambda a: a if ":" in a else f"{cs.LIG_CHAIN}:{args.resseq}:{a}"


def check_basins(cv_specs: list[str], basins: dict) -> None:
    names = {enh.parse_cv_spec(c)["name"] for c in cv_specs}
    for k, box in basins.items():
        bad = set(box) - names
        if bad:
            raise SystemExit(f"--basin {k} uses {sorted(bad)}, which are not CVs ({sorted(names)}); give --basin for "
                             "your CVs, e.g. --basin 'R=xi:-2.5,-1.0' 'P=xi:1.0,2.5'")
    for k in ("R", "P"):
        if k not in basins:
            raise SystemExit(f"--basin must define {k}")


# =========================================================================== 1 環境
def explore(env, args, protein, ligand, charges, out: Path, prog: Progress, restore=None, resume: bool = False):
    """反応物まで準備して OPES / MetaD を走らせる。Returns: (sysobj, cvdefs, bias_names, run)

    restore: prepared_state.xml (平衡化を飛ばしてそこから) か True (チェックポイントを読むので何も読まない)。
    resume: OPES / MetaD をチェックポイントから続ける。
    """
    basins = enh.parse_basins(args.basin)
    holder = {}

    def add_cvs(sysobj):
        holder["cvdefs"] = enh.cvdefs_from_specs(sysobj, args.cv, resolver(args))
        holder["names"] = enh.add_cv_biases(sysobj, holder["cvdefs"])
        for cd in holder["cvdefs"]:
            logging.info("[%s] CV %s: %s, atoms %s", env, cd.name, cd.kind, cd.atoms[:8])

    sysobj, calc, fires_log = run_cm.prepare_reactant(env, args, protein, ligand, charges, out, prog, add_cvs,
                                                      restore=restore)
    cvdefs, names = holder["cvdefs"], holder["names"]
    sig, sig_file = rxpath.system_signature(sysobj), out / "signature.json"
    if restore:
        old = json.loads(sig_file.read_text()).get("signature") if sig_file.exists() else None
        if old and old != sig:
            raise SystemExit(f"[{env}] --resume: the rebuilt system ({sig}) differs from the previous run ({old}); "
                             "run again without --resume")
    else:
        sig_file.write_text(json.dumps({"signature": sig}))
        run_cm.save_state(sysobj, out / "prepared_state.xml")  # --resume で平衡化を飛ばす
    sysobj.set_bias("xi", sysobj.cv_value("xi"), 0.0)  # 反応物に保っていたバイアスを切る
    start = {cd.name: round(sysobj.cv_value(b), 3) for cd, b in zip(cvdefs, names)}
    if restore is not True and not enh.in_box(start, basins["R"]):
        logging.warning("[%s] the equilibrated structure %s is not in basin R %s", env, start, basins["R"])
    prog.stage(args.method, start=start, enh_ps=args.enh_ps, stop_at=args.stop_at)
    last = [0.0]

    def on_chunk(t_ps, vals, basin):
        if time.time() - last[0] > 30:
            last[0] = time.time()
            prog.update(explore={"t_ps": round(t_ps, 2), "cv": {k: round(v, 3) for k, v in vals.items()},
                                 "basin": basin or "-"})

    stop_at = None if str(args.stop_at).lower() in ("none", "", "0") else args.stop_at
    run = enh.run_multi(sysobj, "explore", cvdefs, names, settings(args), out, args.dt, basins=basins,
                        stop_at=stop_at, hold_ps=args.hold_ps, keep_frames=args.keep_frames, on_chunk=on_chunk,
                        checkpoint_ps=args.checkpoint_ps, resume=resume)
    run_cm.finish_fires(env, sysobj, fires_log, out)
    sysobj.save_pdb(out / "explore_end.pdb")
    prog.update(explore={"t_ps": run.stopped_ps or args.enh_ps, "stopped_at_P": run.stopped_ps is not None})
    return sysobj, cvdefs, names, run


def analyze(env, args, out: Path, frames=None, signature: str | None = None) -> dict:
    """FES → 経路 → 経路に沿った自由エネルギー。"""
    run_dir = out / f"explore_{args.method}"
    res = enh.reweighted_fes(run_dir, bins=args.fes_bins, transient=args.transient)
    summ = enh.summarize_fes(res)
    np.savez(out / "fes.npz", F=res["F"], **{f"axis{k}": a for k, a in enumerate(res["axes"])})
    path = rxpath.determine_path(res, args.path_method, spacing=args.path_spacing, smooth=args.path_smooth,
                                 z_check=1.5 * args.path_zmax, max_grad=args.path_max_grad)
    nodes = np.asarray(path["nodes"])
    prof = rxpath.profile_along_path(res["F"], res["axes"], nodes, res["kT_kcal"], args.tube_z)
    ps = rxpath.profile_summary(prof["s"], prof["F_tube"])
    ps_nodes = rxpath.profile_summary(prof["s_nodes"], prof["F_nodes"])
    lam, delta = rxpath.path_lambda(nodes)
    meta = json.loads((run_dir / "run.json").read_text())
    info = {"env": env, "method": args.method, "source": path["source"], "names": path["names"],
            "nodes": nodes.tolist(), "lambda": lam, "delta": delta, "length": delta * (len(nodes) - 1),
            "product_sampled": path.get("product_sampled"), "cv_specs": [c["spec"] for c in meta["cvdefs"]],
            "cvdefs": meta["cvdefs"], "basins": meta["basins"], "explore_dir": run_dir.name,
            **{k: path[k] for k in ("t_exit_R_ps", "t_enter_P_ps", "string", "string_failed", "init_source",
                                    "path_check", "nodes_unsanitized") if k in path}}
    old = json.loads((out / "path.json").read_text()) if (out / "path.json").exists() else {}
    sig_file = out / "signature.json"
    info["signature"] = signature or old.get("signature") or \
        (json.loads(sig_file.read_text()).get("signature") if sig_file.exists() else None)
    (out / "path.json").write_text(json.dumps(info, indent=1, default=float))
    np.savetxt(out / "path_profile.csv",
               np.c_[prof["s_nodes"], nodes, prof["F_nodes"], np.interp(prof["s_nodes"], prof["s"], prof["F_tube"])],
               delimiter=",", comments="",
               header=",".join(["s", *path["names"], "F_at_node_kcal", "F_projected_kcal"]))
    if frames:
        picks = rxpath.pick_seeds(frames, nodes, z_max=2 * args.path_zmax, ds_max=max(2 * args.path_ds, 0.15))
        rxpath.save_seeds(out / "path_seeds.npz", frames, picks, signature)
        info["n_seeds"] = len(picks)
        logging.info("[%s] %d of %d path nodes have an all-atom snapshot nearby (path_seeds.npz)", env, len(picks),
                     len(nodes))
    exp = run_cm.EXPERIMENT[env]
    out_summ = {"env": env, "method": args.method, "path_source": path["source"], "path_projected": ps,
                "path_nodes": ps_nodes, **summ, "experiment_dG_barrier_kcal": exp,
                "dG_barrier_kcal": ps.get("dG_barrier_kcal"), "dG_reaction_kcal": ps.get("dG_reaction_kcal")}
    (out / "summary.json").write_text(json.dumps(out_summ, indent=1, default=float))
    title = f"{env}: {args.method.upper()} on {', '.join(path['names'])}  (path: {path['source']})"
    rxpath.plot_path(res, path, prof, ps, out / "path_profile.png", title)
    logging.info("[%s] path (%s, %d nodes): ΔG‡ %s, ΔG %s kcal/mol (experiment ΔG‡ %.1f); saddle on the FES %.1f",
                 env, path["source"], len(nodes), _f(ps.get("dG_barrier_kcal")), _f(ps.get("dG_reaction_kcal")),
                 exp, summ.get("saddle_dG_barrier_kcal", float("nan")))
    return {"res": res, "path": path, "profile": prof, "summary": out_summ, "info": info}


def _f(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.1f}"


def run_env(env, args, protein, ligand, charges) -> dict:
    import path_us

    out = Path(args.out) / env
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        a = analyze(env, args, out)
        if args.path_us and (out / "path_us" / "path_windows.json").exists():
            path_us.analyze(env, args, out, a)
        return a["summary"]
    restore = resume = None
    if args.resume:
        pj = out / "progress.json"
        if (out / "summary.json").exists() and pj.exists() and json.loads(pj.read_text()).get("stage") == "done":
            logging.info("[%s] --resume: already done; skipped (%s)", env, out / "summary.json")
            return json.loads((out / "summary.json").read_text())
        run_dir = out / f"explore_{args.method}"
        if enh.run_finished(run_dir):
            return resume_after_explore(env, args, protein, ligand, charges, out)
        resume = enh.read_resume(run_dir) is not None
        state = out / "prepared_state.xml"
        restore = True if resume else (state if state.exists() else None)
        logging.info("[%s] --resume: %s", env, f"{args.method} from its checkpoint" if resume else
                     "from the prepared (equilibrated) state" if restore else "nothing to resume: from the beginning")
    prog = Progress(out, env, n_windows=0, mode="explore", method=args.method, resumed=bool(restore))
    try:
        sysobj, cvdefs, names, run = explore(env, args, protein, ligand, charges, out, prog, restore=restore,
                                             resume=bool(resume))
        prog.stage("analyze")
        sig = rxpath.system_signature(sysobj)
        a = analyze(env, args, out, frames=run.frames, signature=sig)
        prog.update(path=a["summary"]["path_projected"], path_source=a["path"]["source"])
        if args.path_us:
            seeds = rxpath.load_seeds(out / "path_seeds.npz", sig, nodes=np.asarray(a["info"]["nodes"]),
                                      z_max=2 * args.path_zmax, ds_max=max(2 * args.path_ds, 0.15))
            path_us.run(env, args, sysobj, cvdefs, names, a["info"], seeds, out, prog)
            path_us.analyze(env, args, out, a)
        del sysobj, run
        release_gpu_memory()
    except BaseException as e:
        stage = prog.data["stage"]
        prog.fail(e)
        logging.exception("[%s] failed in stage %s", env, stage)
        raise
    prog.stage("done", **{k: a["summary"].get(k) for k in ("dG_barrier_kcal", "dG_reaction_kcal")})
    return a["summary"]


def resume_after_explore(env, args, protein, ligand, charges, out: Path) -> dict:
    """--resume で OPES / MetaD が終わっていたとき: 解析 (と --path-us) だけをやり直す。"""
    import path_us

    prog = Progress(out, env, n_windows=0, mode="explore", method=args.method, resumed=True)
    try:
        prog.stage("analyze")
        logging.info("[%s] --resume: %s already finished; analysing it", env, args.method)
        a = analyze(env, args, out)
        prog.update(path=a["summary"]["path_projected"], path_source=a["path"]["source"])
        if args.path_us:  # 経路 US は系を作り直して最初から (path_us/)
            prog.stage("path_us")
            path_us.run_standalone(env, args, protein, ligand, charges)
    except BaseException as e:
        stage = prog.data["stage"]
        prog.fail(e)
        logging.exception("[%s] failed in stage %s", env, stage)
        raise
    prog.stage("done", **{k: a["summary"].get(k) for k in ("dG_barrier_kcal", "dG_reaction_kcal")})
    return a["summary"]


# =========================================================================== 自動の再開
# 新しいプロセスでやり直せば通りうるエラー (GPU / OpenMM / 数値の破綻)。設定の誤りなどは繰り返さない。
RETRYABLE = re.compile(r"CUDA|cuda|OpenMMException|launch timed out|NaN|nan|out of memory|illegal|device-side|"
                       r"cuBLAS|CUBLAS|cuDNN|CUDNN|NCCL|Triton|warp|Segmentation", re.I)
SUPERVISED = "CM_EXPLORE_SUPERVISED"


def _failures(args) -> list[str]:
    errs = []
    for env in args.env:
        pj = Path(args.out) / env / "progress.json"
        if pj.exists():
            d = json.loads(pj.read_text())
            if d.get("stage") == "failed":
                errs.append(f"{env}: {d.get('error', '?')}")
    return errs


def supervise(args) -> int:
    """このスクリプトを子プロセスで走らせ, GPU のエラーで落ちたら --resume を付けて --retries 回までやり直す。

    CUDA のエラー (702 など) の後はそのプロセスの CUDA context が使えないので, 新しいプロセスで続けるしかない。
    """
    cmd = [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]
    env = {**os.environ, SUPERVISED: "1"}
    rc = 0
    for attempt in range(args.retries + 1):
        c = cmd + (["--resume"] if attempt > 0 and "--resume" not in cmd else [])
        if attempt:
            logging.warning("retry %d / %d: %s", attempt, args.retries, " ".join(c[1:]))
        try:
            rc = subprocess.call(c, env=env)
        except KeyboardInterrupt:
            return 130
        if rc == 0:
            return 0
        if rc in (130, -signal.SIGINT, -signal.SIGTERM, 128 + signal.SIGTERM, -signal.SIGKILL, 128 + signal.SIGKILL):
            logging.warning("interrupted or killed (exit %d): not retrying", rc)
            return rc
        errs = _failures(args)
        retryable = rc < 0 or any(RETRYABLE.search(e) for e in errs)
        logging.error("attempt %d failed (exit %d)%s", attempt + 1, rc, "".join(f"\n  {e[:300]}" for e in errs))
        if not retryable:
            logging.error("not a GPU / numerical error: not retrying (fix the cause, then rerun with --resume)")
            return rc
        if attempt < args.retries:
            logging.warning("restarting in a new process in %.0f s with --resume (completed environments are skipped; "
                            "%s continues from its last checkpoint)", args.retry_wait, args.method)
            time.sleep(args.retry_wait)
    logging.error("gave up after %d retries (exit %d); rerun with --resume to continue from the last checkpoint",
                  args.retries, rc)
    return rc


def main():
    args = parse_with_config(build_parser())
    if args.quick:
        apply_quick(args)
    check_basins(args.cv, enh.parse_basins(args.basin))
    if not 1 <= len(args.cv) <= 3:
        raise SystemExit("--cv: give 1-3 CVs")
    if args.retries > 0 and not args.analyze_only and os.environ.get(SUPERVISED) != "1":
        setup_logging(args.out)
        logging.info("supervisor (pid %d): up to %d automatic restarts with --resume", os.getpid(), args.retries)
        return supervise(args)
    if not args.resume:  # 再開のときは最初の設定を残す
        save_config(args, Path(args.out) / "config_used.toml")
    setup_logging(args.out)
    logging.info("CVs: %s; basins: %s", args.cv, args.basin)
    protein, ligand, charges = (None, None, None) if args.analyze_only else \
        cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
    res = {env: run_env(env, args, protein, ligand, charges) for env in args.env}
    summary = {env: {k: r.get(k) for k in ("method", "path_source", "dG_barrier_kcal", "dG_reaction_kcal",
                                            "saddle_dG_barrier_kcal", "experiment_dG_barrier_kcal")}
               for env, r in res.items()}
    if {"enzyme", "water"} <= set(res) and all(res[e].get("dG_barrier_kcal") is not None for e in ("enzyme", "water")):
        summary["ddG_barrier_enzyme_minus_water_kcal"] = res["enzyme"]["dG_barrier_kcal"] - res["water"]["dG_barrier_kcal"]
        summary["ddG_barrier_experiment_kcal"] = run_cm.EXPERIMENT["enzyme"] - run_cm.EXPERIMENT["water"]
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
