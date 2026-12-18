#!/usr/bin/env python
"""Re-evaluate unbiased EMLE energies on saved full-system path-US frames.

This analysis is deliberately specific to the completed 31-window enzyme run
in cm_explore_emle_barrier80. It does not interpret energies as free energies.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "cm"), str(ROOT / "src")]

import cm_system as cs
import explore_cm
import run_cm
from cm_mlmm.config import parse_with_config
from cm_mlmm.rxpath import path_s_z
from cm_mlmm.trajio import min_image, read_xtc
from openmm import Vec3, unit
from openmm.app import PDBFile


def atom_keys(top):
    return [(a.name, a.residue.name, a.residue.id, a.residue.chain.id,
             a.element.symbol if a.element is not None else None) for a in top.atoms()]


def main():
    source = ROOT / "results/cm_explore_emle_barrier80"
    env = source / "enzyme"
    us = env / "path_us"
    out = ROOT / "results/emle_path_singlepoint_20261216"
    out.mkdir(parents=True, exist_ok=False)
    work = out / "input_copy"
    work.mkdir()
    for name in ("2CHT.pdb", "protein_H_ph7.pdb", "protein_H_ph7.json"):
        src = ROOT / "data/2CHT" / name
        if src.exists():
            shutil.copy2(src, work / name)

    args = parse_with_config(explore_cm.build_parser(), ["--config", str(source / "config_used.toml")])
    args.workdir = str(work)
    info = json.loads((env / "path.json").read_text())
    path_info = json.loads((us / "path_path.json").read_text())
    windows = json.loads((us / "path_windows.json").read_text())[:31]
    xyz, boxes, times = read_xtc(us / "path.xtc")
    if (args.embedding != "emle" or len(windows) != 31 or len(times) != 186
            or any(abs(w["equil_ps"] - .999) > 1e-6 or abs(w["prod_ps"] - 4.9995) > 1e-6
                   for w in windows)
            or not np.allclose(np.diff(times), 1.0005, atol=1e-3)):
        raise ValueError("Unexpected source trajectory or window settings; refusing assumed frame mapping")
    nodes = np.asarray(path_info["nodes"], float)
    cvdefs = info["cvdefs"]
    if len(cvdefs) != 2 or any(c["kind"] != "distance" for c in cvdefs):
        raise ValueError("Expected two distance CVs")

    protein, ligand, charges = cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
    sysobj, calc = run_cm.build_system("enzyme", args, protein, ligand, charges, out)
    ref_top = PDBFile(str(env / "system.pdb")).topology
    if atom_keys(sysobj.topology) != atom_keys(ref_top) or xyz.shape[1] != sysobj.system.getNumParticles():
        raise ValueError("Rebuilt system does not match the saved full-system topology")
    ref_ml = json.loads((env / "ml_region.json").read_text())
    if sysobj.ml_atoms != ref_ml["ml_atoms"] or sysobj.ml_charge != ref_ml["charge"] or sysobj.n_caps:
        raise ValueError("Rebuilt ML region differs from the original EMLE system")
    # build_system adds no umbrella, wall, steering or protein restraint here.
    sim = sysobj.simulation(temperature=args.temperature, dt_fs=args.dt, pressure_bar=None,
                            platform=args.platform, precision=args.precision)
    rows = []
    for wi, window in enumerate(windows):
        # 6 frames per window. Skip the first and last to avoid equilibration
        # and boundary ambiguity; these are four production frames per window.
        for frame in range(6 * wi + 1, 6 * wi + 5):
            x = xyz[frame]
            box = boxes[frame]
            sim.context.setPeriodicBoxVectors(*(Vec3(*map(float, v / 10)) for v in box))
            sim.context.setPositions(np.asarray(x, dtype=float) / 10)
            sim.context.computeVirtualSites()
            energy = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            cv = [float(np.linalg.norm(min_image(x[c["atoms"][0]] - x[c["atoms"][1]], box))) for c in cvdefs]
            s, z = path_s_z(np.asarray([cv]), nodes)
            if not np.isfinite(energy):
                raise ValueError(f"Non-finite energy at trajectory frame {frame}")
            rows.append({"window": wi + 1, "center_A": window["center_A"], "frame": frame,
                         "xtc_time_ps": float(times[frame]), "s_A": float(s[0]), "z_A2": float(z[0]),
                         "d_CO_A": cv[0], "d_CC_A": cv[1], "energy_kJ_mol": float(energy),
                         "energy_kcal_mol": float(energy / 4.184)})
        print(f"window {wi + 1}/31 evaluated", flush=True)
    e0 = np.mean([r["energy_kcal_mol"] for r in rows if r["window"] == 1])
    for r in rows:
        r["relative_to_window1_mean_kcal_mol"] = r["energy_kcal_mol"] - e0
    with (out / "frames.csv").open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    means = []
    for wi in range(1, 32):
        group = [r for r in rows if r["window"] == wi]
        means.append({"window": wi, "center_A": group[0]["center_A"], "n_frames": len(group),
                      **{f"mean_{k}": float(np.mean([r[k] for r in group])) for k in
                         ("s_A", "z_A2", "d_CO_A", "d_CC_A", "relative_to_window1_mean_kcal_mol")},
                      "std_energy_kcal_mol": float(np.std([r["energy_kcal_mol"] for r in group], ddof=1))})
    with (out / "window_means.csv").open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(means[0]))
        writer.writeheader()
        writer.writerows(means)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    ax.scatter([r["s_A"] for r in rows], [r["relative_to_window1_mean_kcal_mol"] for r in rows],
               s=15, alpha=.35, label="individual frames")
    ax.plot([m["mean_s_A"] for m in means], [m["mean_relative_to_window1_mean_kcal_mol"] for m in means],
            "o-", ms=3, label="window mean (4 frames)")
    ax.set(xlabel="path coordinate s (Å)", ylabel="potential energy relative to first window (kcal/mol)",
           title="EMLE: unbiased single-point energies (not a free-energy profile)")
    ax.legend()
    fig.savefig(out / "profile.png", dpi=160)
    plt.close(fig)
    summary = {"source": str(source.relative_to(ROOT)), "trajectory": str((us / "path.xtc").relative_to(ROOT)),
               "path_source": path_info["source"], "n_windows": len(means), "frames_per_window": 4,
               "reference_window1_mean_kcal_mol": float(e0),
               "note": "EMLE full-system potential energy; no US bias, wall or positional restraints. "
                       "Four correlated configurations per window, XTC quantization, no relaxation; not a free energy, "
                       "activation barrier or stationary-point energy. Energy fluctuations include all solvent/protein. "
                       "Original EMLE straight path, not the transferred mechanical path. XTC times are file-local.",
               "window_means": means}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {len(rows)} single-point energies to {out}", flush=True)


if __name__ == "__main__":
    main()