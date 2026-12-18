#!/usr/bin/env python
"""Continue an interrupted path-US run in a new directory without changing its inputs."""
from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np

import cm_system as cs
import explore_cm
import path_us
import run_cm
from cm_mlmm import enhanced as enh, mlmm, rxpath
from cm_mlmm.config import parse_with_config, save_config
from cm_mlmm.runlog import Progress, setup_logging
from cm_mlmm.trajio import read_xtc


def main():
    parser = explore_cm.build_parser()
    parser.add_argument("--resume-source", required=True, help="Original environment directory containing path_us")
    args = parse_with_config(parser)
    if args.env != ["enzyme"] or args.quick or args.analyze_only:
        parser.error("resume requires --env enzyme, without --quick or --analyze-only")
    source = Path(args.resume_source).resolve()
    source_us = source / "path_us"
    target = Path(args.out).resolve()
    if target.exists() or target == source or source in target.parents:
        parser.error("--out must be a new directory outside the source directory")
    info = json.loads((source / "path.json").read_text())
    path_info = json.loads((source_us / "path_path.json").read_text())
    meta = json.loads((source_us / "path_windows.json").read_text())
    nodes = np.asarray(info["nodes"], float)
    if not np.allclose(nodes, path_info["nodes"]) or not meta:
        raise ValueError("path mismatch or no completed windows")
    if not np.isclose(args.path_k, path_info["k"]) or not np.isclose(args.path_ds, path_info["ds"]):
        raise ValueError("path bias parameters must match the original run")
    if not np.isclose(args.path_zmax, path_info["zmax"]) or not np.isclose(args.path_kz, path_info["kz"]):
        raise ValueError("path wall parameters must match the original run")
    delta = rxpath.path_lambda(nodes)[1]
    length = delta * (len(nodes) - 1)
    centers = list(np.round(np.arange(0.0, length + 1e-9, args.path_ds), 4))
    if centers[-1] < length - 1e-6:
        centers.append(round(length, 4))
    if len(meta) >= len(centers) or any(not np.isclose(m["center_A"], centers[i]) or
                                        not np.isclose(m["k_kj_per_A2"], args.path_k)
                                        for i, m in enumerate(meta)):
        raise ValueError("completed windows are not a contiguous prefix of the requested path")
    # XTC time is relative to the beginning of path US; exclude frames from the failed window.
    if any(not np.isclose(m["equil_ps"], meta[0]["equil_ps"]) or
           not np.isclose(m["prod_ps"], meta[0]["prod_ps"]) or
           not np.isclose(m["sample_ps"], meta[0]["sample_ps"]) for m in meta):
        raise ValueError("varying window durations require an explicit checkpoint")
    if not np.isclose(meta[0]["sample_ps"], args.sample_every * args.dt / 1000):
        raise ValueError("sampling interval differs from completed windows")
    actual_prod = math.ceil((meta[0]["prod_ps"] * 1000 / args.dt - 1e-7) / args.sample_every) * meta[0]["sample_ps"]
    elapsed = len(meta) * (meta[0]["equil_ps"] + actual_prod)
    xyz, boxes, times = read_xtc(source_us / "path.xtc")
    valid = np.flatnonzero(times <= elapsed + 1e-5)
    if not len(valid) or elapsed - times[valid[-1]] > args.traj_every_ps * 1.1 + 0.01:
        raise ValueError("no recent saved trajectory frame in the last completed window")
    frame = int(valid[-1])
    position, box = xyz[frame] / 10.0, boxes[frame] / 10.0

    target.mkdir(parents=True, exist_ok=False)
    out = target / "enzyme"
    usdir = out / "path_us"
    usdir.mkdir(parents=True)
    for name in ("path.json", "path_seeds.npz", "fes.npz", "path_profile.csv"):
        f = source / name
        if f.exists():
            shutil.copy2(f, out / name)
    for name in ("path_path.json", "path_windows.json"):
        shutil.copy2(source_us / name, usdir / name)
    for m in meta:
        for suffix in (".npy", "_cvs.npy", ".xyz"):
            name = Path(m["file"]).stem + suffix
            if (source_us / name).exists():
                shutil.copy2(source_us / name, usdir / name)
    save_config(args, target / "config_used.toml")
    setup_logging(str(target))
    logging.info("Continuing %d completed windows from %s; XTC frame %.4f ps (completed at %.4f ps)",
                 len(meta), source_us, times[frame], elapsed)
    (target / "resume_provenance.json").write_text(json.dumps({
        "source": str(source), "source_windows": len(meta), "resume_center": centers[len(meta)],
        "source_xtc": str(source_us / "path.xtc"), "source_xtc_time_ps": float(times[frame]),
        "completed_windows_end_ps": elapsed, "velocities": "redrawn at target temperature",
    }, indent=2))
    prior = mlmm.load_windows(usdir, "path")
    prog = Progress(usdir, "enzyme", n_windows=len(centers), mode="path_us_resume", prior_windows=len(prior))
    try:
        protein, ligand, charges = cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
        holder = {}

        def add_cvs(sysobj):
            holder["cvdefs"] = enh.cvdefs_from_specs(sysobj, info["cv_specs"], explore_cm.resolver(args))
            holder["names"] = enh.add_cv_biases(sysobj, holder["cvdefs"])
            if any(list(cd.atoms) != list(old["atoms"]) for cd, old in zip(holder["cvdefs"], info["cvdefs"])):
                raise ValueError("rebuilt CV atom indices do not match the original")

        sysobj, calc, fires_log = run_cm.prepare_reactant("enzyme", args, protein, ligand, charges,
                                                          usdir, prog, add_cvs, restore=True)
        sig = rxpath.system_signature(sysobj)
        if sig != info.get("signature") or len(position) != sysobj.topology.getNumAtoms():
            raise ValueError("rebuilt system signature differs from original; refusing to restore coordinates")
        if not rxpath.check_path(nodes, 1.5 * args.path_zmax, args.path_max_grad)["ok"]:
            raise ValueError("original path fails the path gradient check")
        seeds = rxpath.load_seeds(out / "path_seeds.npz", sig, nodes=nodes,
                                  z_max=2 * args.path_zmax, ds_max=max(2 * args.path_ds, 0.15))
        have = np.array(sorted(seeds))
        starts = []
        for c in centers[len(prior):]:
            if len(have):
                i = int(have[np.argmin(np.abs(have * delta - c))])
                starts.append(seeds[i] if abs(i * delta - c) <= max(2 * args.path_ds, 0.15) else None)
            else:
                starts.append(None)
        # The first resumed window starts from the last saved frame of the previous window.
        starts[0] = (position, box)
        name = "path_s"
        rxpath.add_path_cv(sysobj, name, holder["cvdefs"], nodes, zmax=args.path_zmax, kz=args.path_kz)
        sysobj.set_bias("xi", sysobj.cv_value("xi"), 0.0)
        for b in holder["names"]:
            sysobj.set_bias(b, sysobj.cv_value(b), 0.0)
        prog.stage("umbrella", resume_center=centers[len(prior)])
        done = mlmm.umbrella_sampling(
            sysobj, name, centers[len(prior):], k_kj_per_A2=args.path_k, equil_ps=args.win_equil_ps,
            prod_ps=args.prod_ps, dt_fs=args.dt, sample_every=args.sample_every,
            snapshot_every=args.snapshot_every, outdir=usdir, label="path", seeds=starts,
            extra_cvs=holder["names"], on_window=run_cm.window_callback("enzyme", sysobj, prog),
            keep_states=True, prior=prior, out_tag="path_resume", guard=run_cm.window_guard(args))
        all_windows = prior + done
        if len(all_windows) != len(centers):
            raise RuntimeError(f"only {len(all_windows)} of {len(centers)} windows completed")
        path_info["n_windows_run"] = len(all_windows)
        path_info["resume_source"] = str(source)
        (usdir / "path_path.json").write_text(json.dumps(path_info, indent=1))
        prog.stage("wham")
        summ = path_us.analyze("enzyme", args, out)
        logging.info("Completed resumed path US: %s", summ)
    except BaseException as exc:
        prog.fail(exc)
        logging.exception("resumed path US failed")
        raise


if __name__ == "__main__":
    main()