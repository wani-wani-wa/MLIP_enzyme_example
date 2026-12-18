#!/usr/bin/env python
"""(オプション) cm/explore_cm.py が決めた反応経路に沿った umbrella sampling + WHAM.

経路 (<out>/<env>/path.json) の path CV s に調和バイアス, 経路からのずれ z に上限の壁をかけた窓を
s = 0 .. L に並べ, 各窓を OPES / MetaD 中に取っておいた全原子の座標 (path_seeds.npz) から始める
(無い窓は前の窓の最終構造から)。WHAM で s に沿った PMF を出し, OPES / MetaD の F(s) と並べる。

explore_cm.py と同じ設定ファイルで動かす (系を同じ手順で作り直し, 原子の並びが同じことを確かめてから座標を使う):

  uv run python cm/path_us.py --config results/cm_explore/config_used.toml
  uv run python cm/path_us.py --config results/cm_explore/config_used.toml --env enzyme --path-k 1000 --prod-ps 10
  uv run python cm/path_us.py --config results/cm_explore/config_used.toml --analyze-only

explore_cm.py --path-us なら, OPES / MetaD に続けて同じプロセスで (系を作り直さずに) これを行う。

出力 (<out>/<env>/path_us/): path_w###.npy (s), path_w###_cvs.npy (元の CV), path_w###.xyz (ML 領域),
  path_path.json (経路と設定), path_windows.json, path_md.csv, path_pmf.csv / .png, summary.json, progress.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

import explore_cm  # noqa: E402
import run_cm  # noqa: E402
import cm_system as cs  # noqa: E402
from cm_mlmm import enhanced as enh  # noqa: E402
from cm_mlmm import rxpath  # noqa: E402
from cm_mlmm.calc import release_gpu_memory  # noqa: E402
from cm_mlmm.config import parse_with_config  # noqa: E402
from cm_mlmm.runlog import Progress, setup_logging  # noqa: E402


def n_windows(info: dict, ds: float) -> int:
    L = float(info["length"])
    n = len(np.arange(0.0, L + 1e-9, ds))
    return n + (1 if (n - 1) * ds < L - 1e-6 else 0)


def run(env, args, sysobj, cvdefs, bias_names, info: dict, seeds: dict, out: Path, prog: Progress | None = None):
    """経路に沿った US (sysobj は反応物か OPES の後の状態; CV のバイアス bias_names を持っていること)。"""
    usdir = out / "path_us"
    usdir.mkdir(parents=True, exist_ok=True)
    wprog = Progress(usdir, env, n_windows=n_windows(info, args.path_ds), mode="path_us",
                     temperature_K=args.temperature, k_kj_per_A2=args.path_k, path_source=info.get("source"),
                     n_seeds=len(seeds))
    if prog is not None:
        prog.stage("path_us", n_windows=wprog.data["n_windows"], n_seeds=len(seeds))
    wprog.stage("umbrella")
    try:
        rxpath.path_umbrella(
            sysobj, cvdefs, bias_names, np.asarray(info["nodes"]), usdir, seeds, k=args.path_k, ds=args.path_ds,
            equil_ps=args.win_equil_ps, prod_ps=args.prod_ps, dt_fs=args.dt, sample_every=args.sample_every,
            snapshot_every=args.snapshot_every, zmax=args.path_zmax, kz=args.path_kz, label="path",
            on_window=run_cm.window_callback(env, sysobj, wprog), source=info.get("source", ""),
            min_iters=args.steer_min_iters, basins=enh.parse_basins(args.basin), end_windows=args.path_end_windows,
            end_force=args.path_end_force,
            fill_k_factor=args.path_fill_k, fill_max=args.path_fill_max,
            max_grad=getattr(args, "path_max_grad", 10.0), guard=run_cm.window_guard(args),
        )
    except BaseException as e:
        wprog.fail(e)
        logging.exception("[%s] path US failed", env)
        raise
    wprog.stage("wham")
    return wprog


def analyze(env, args, out: Path, a: dict | None = None) -> dict:
    """WHAM (s に沿った PMF) と図。a = explore_cm.analyze の返り値 (無ければ fes.npz と path_profile.csv から)。"""
    usdir = out / "path_us"
    fes = None
    if a is not None:
        fes = {"F": a["res"]["F"], "axes": a["res"]["axes"], "method": a["res"]["method"], "profile": a["profile"]}
    elif (out / "fes.npz").exists():
        z = np.load(out / "fes.npz")
        axes = [z[k] for k in sorted(k for k in z.files if k.startswith("axis"))]
        prof = None
        if (out / "path_profile.csv").exists():
            d = np.genfromtxt(out / "path_profile.csv", delimiter=",", names=True)
            prof = {"s": d["s"], "F_tube": d["F_projected_kcal"]}
        fes = {"F": z["F"], "axes": axes, "method": json.loads((out / "path.json").read_text()).get("method", "fes"),
               "profile": prof}
    title = f"{env}: umbrella sampling along the path + WHAM"
    summ = rxpath.analyze_path_us(usdir, "path", title, temperature=args.temperature, bins=args.bins, fes=fes)
    summ["experiment_dG_barrier_kcal"] = run_cm.EXPERIMENT[env]
    if (usdir / "path_failed.json").exists():  # 壊れて捨てた窓 (mlmm.WindowGuard)
        failed = json.loads((usdir / "path_failed.json").read_text())
        summ["failed_windows"] = [{"center": f["center_A"], "reason": f["attempts"][-1]["reason"]} for f in failed]
        logging.warning("[%s] %d window(s) were dropped because the structure broke (s = %s): see %s", env,
                        len(failed), ", ".join(f"{f['center_A']:.2f}" for f in failed), usdir / "path_failed.json")
    (usdir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    if (out / "summary.json").exists():  # 環境の summary にも載せる
        s = json.loads((out / "summary.json").read_text())
        s["path_us"] = {k: summ.get(k) for k in ("dG_barrier_kcal", "dG_reaction_kcal", "s_ts", "n_windows")}
        (out / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    if (usdir / "progress.json").exists():
        p = json.loads((usdir / "progress.json").read_text())
        if p.get("stage") == "wham":
            p["stage"] = "done"
            p.update({k: summ.get(k) for k in ("dG_barrier_kcal", "dG_reaction_kcal")})
            (usdir / "progress.json").write_text(json.dumps(p, indent=1, default=float))
    return summ


def run_standalone(env, args, protein, ligand, charges) -> dict:
    out = Path(args.out) / env
    info = json.loads((out / "path.json").read_text())
    if args.analyze_only:
        return analyze(env, args, out)
    max_grad = getattr(args, "path_max_grad", 10.0)
    if max_grad > 0 and len(info["names"]) > 1:
        rep = rxpath.check_path(np.asarray(info["nodes"]), 1.5 * args.path_zmax, max_grad)
        if not rep["ok"]:  # 古い版で作った経路 (輪・折り返し): OPES の結果から経路を作り直す
            logging.warning("[%s] path.json is not usable for path US (max |ds/dx| %.1f, %d close non-adjacent nodes):"
                            " rebuilding the path from %s", env, rep["max_grad"], rep["n_close_pairs"],
                            info.get("explore_dir"))
            explore_cm.analyze(env, args, out)
            info = json.loads((out / "path.json").read_text())
    usdir = out / "path_us"
    usdir.mkdir(parents=True, exist_ok=True)
    prog = Progress(usdir, env, mode="path_us (build)")
    holder = {}

    def add_cvs(sysobj):
        holder["cvdefs"] = enh.cvdefs_from_specs(sysobj, info["cv_specs"], explore_cm.resolver(args))
        holder["names"] = enh.add_cv_biases(sysobj, holder["cvdefs"])
        for cd, old in zip(holder["cvdefs"], info["cvdefs"]):
            if list(cd.atoms) != list(old["atoms"]):
                logging.warning("[%s] CV %s: atoms differ from the exploration run (%s vs %s)", env, cd.name,
                                cd.atoms[:6], old["atoms"][:6])

    # 系の構築・平衡化の出力は path_us/ に書く (explore の出力を上書きしない)
    sysobj, calc, fires_log = run_cm.prepare_reactant(env, args, protein, ligand, charges, usdir, prog, add_cvs)
    sig = rxpath.system_signature(sysobj)
    if getattr(args, "reference_topology", None):
        from openmm.app import PDBFile

        def atom_keys(topology):
            return [(a.name, a.residue.name, a.residue.id, a.residue.chain.id,
                     a.element.symbol if a.element is not None else None) for a in topology.atoms()]

        if atom_keys(sysobj.topology) != atom_keys(PDBFile(args.reference_topology).topology):
            raise ValueError("rebuilt system atom identities/order differ from the reference topology")
        if not info.get("signature") or sig != info["signature"]:
            raise ValueError("rebuilt system signature differs from the transferred path")
    if info.get("signature") and sig != info["signature"]:
        logging.warning("[%s] the rebuilt system differs from the exploration run (%s vs %s): OPES snapshots not used",
                        env, sig, info["signature"])
    # 保存したスナップショットを (作り直したかもしれない) 経路の点に割り当て直す
    seeds = rxpath.load_seeds(out / "path_seeds.npz", sig, nodes=np.asarray(info["nodes"]), z_max=2 * args.path_zmax,
                              ds_max=max(2 * args.path_ds, 0.15))
    logging.info("[%s] %d all-atom snapshots along the path", env, len(seeds))
    sysobj.set_bias("xi", sysobj.cv_value("xi"), 0.0)
    run(env, args, sysobj, holder["cvdefs"], holder["names"], info, seeds, out)
    run_cm.finish_fires(env, sysobj, fires_log, usdir)
    del sysobj
    release_gpu_memory()
    return analyze(env, args, out)


def main():
    p = explore_cm.build_parser()
    p.description = __doc__
    p.add_argument("--reference-topology", default=None,
                   help="Require rebuilt atom identities/order to match this PDB before using transferred seeds")
    args = parse_with_config(p)
    if args.quick:
        explore_cm.apply_quick(args)
    setup_logging(args.out)
    logging.info("path US from %s/<env>/path.json", args.out)
    protein, ligand, charges = (None, None, None) if args.analyze_only else \
        cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
    res = {}
    for env in args.env:
        if not (Path(args.out) / env / "path.json").exists():
            logging.warning("[%s] no path.json in %s (run cm/explore_cm.py first)", env, Path(args.out) / env)
            continue
        res[env] = run_standalone(env, args, protein, ligand, charges)
    print(json.dumps({e: {k: r.get(k) for k in ("dG_barrier_kcal", "dG_reaction_kcal", "experiment_dG_barrier_kcal")}
                      for e, r in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
