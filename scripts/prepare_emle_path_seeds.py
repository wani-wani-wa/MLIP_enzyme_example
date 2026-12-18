#!/usr/bin/env python
"""Prepare EMLE path-US inputs from full-system mechanical path-US trajectories.

This never changes the source results. Coordinates come from XTC (lossy, no
velocities), and the transferred path is not an EMLE-optimized reaction path.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cm_mlmm import rxpath
from cm_mlmm.trajio import min_image, read_xtc


def atoms(path: Path) -> list[tuple[str, ...]]:
    return [(line[12:16], line[16:17], line[17:20], line[21:27], line[76:78])
            for line in path.read_text().splitlines() if line.startswith(("ATOM  ", "HETATM"))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mechanical", type=Path, required=True, help="Mechanical exploration enzyme directory")
    p.add_argument("--emle-reference", type=Path, required=True, help="Existing EMLE enzyme directory")
    p.add_argument("--trajectory", type=Path, required=True, action="append", help="Full-system mechanical XTC")
    p.add_argument("--out", type=Path, required=True, help="New output root; must not exist")
    args = p.parse_args()
    source = args.mechanical.resolve()
    reference = args.emle_reference.resolve()
    out = args.out.resolve()
    if out.exists() or any(out == x or x in out.parents for x in (source, reference)):
        p.error("out must be a new directory outside the source and reference directories")
    source_atoms, target_atoms = atoms(source / "system.pdb"), atoms(reference / "system.pdb")
    src_region = json.loads((source / "ml_region.json").read_text())
    tgt_region = json.loads((reference / "ml_region.json").read_text())
    n = len(target_atoms)
    if (src_region["n_link_atoms"] != len(source_atoms) - n or tgt_region["n_link_atoms"] != 0
            or source_atoms[:n] != target_atoms or src_region["natoms_total"] != len(source_atoms)
            or tgt_region["natoms_total"] != n):
        raise ValueError("topology mismatch or link atoms are not a trailing block")
    if any(a[2].strip() != f"V{i}" for i, a in enumerate(source_atoms[n:])):
        raise ValueError("unexpected link-atom residue names")
    info = json.loads((source / "path.json").read_text())
    ref_info = json.loads((reference / "path.json").read_text())
    nodes = np.asarray(info["nodes"], float)
    if info["names"] != ref_info["names"] or any(
        list(a["atoms"]) != list(b["atoms"]) for a, b in zip(info["cvdefs"], ref_info["cvdefs"])
    ) or not all(c["kind"] == "distance" and len(c["atoms"]) == 2 for c in info["cvdefs"]):
        raise ValueError("CV definitions or atom indices differ")
    report = rxpath.check_path(nodes, 0.15, 10.0)
    if not report["ok"]:
        raise ValueError(f"transferred path failed geometry check: {report}")
    frames, provenance, min_half = [], [], np.inf
    lig_idx = np.asarray(tgt_region["ml_atoms"], dtype=int)
    radii = []
    for path in args.trajectory:
        xyz, boxes, times = read_xtc(path)
        if xyz.shape[1] != len(source_atoms):
            raise ValueError(f"{path} has incompatible atom count")
        for i, (x, box, t) in enumerate(zip(xyz, boxes, times)):
            if not np.isfinite(x).all() or not np.isfinite(box).all() or abs(np.linalg.det(box)) < 1:
                raise ValueError(f"invalid coordinates or periodic box in {path} frame {i}")
            cvs = [float(np.linalg.norm(min_image(x[a] - x[b], box))) for a, b in
                   (cd["atoms"] for cd in info["cvdefs"])]
            width = min(abs(np.linalg.det(box)) / np.linalg.norm(np.cross(box[(k + 1) % 3], box[(k + 2) % 3]))
                        for k in range(3)) / 2
            lig = min_image(x[lig_idx] - x[lig_idx[0]], box)
            radius = float(np.linalg.norm(lig - lig.mean(axis=0), axis=1).max())
            min_half = min(min_half, float(width))
            radii.append(radius)
            frames.append((float(t), cvs, x[:n] / 10.0, box / 10.0))
            provenance.append({"trajectory": str(path.resolve()), "frame": i, "time_ps": float(t),
                               "half_box_A": float(width), "ml_radius_A": radius})
    picks = rxpath.pick_seeds(frames, nodes, z_max=0.2, ds_max=0.2)
    if not picks:
        raise ValueError("no trajectory frames near the mechanical path")
    unsafe = [provenance[picks[i]] for i in picks
              if provenance[picks[i]]["half_box_A"] < 10.0 + provenance[picks[i]]["ml_radius_A"] + 1.0]
    if unsafe:
        raise ValueError("at least one selected frame has insufficient EMLE cutoff/ML-region box clearance")
    info["signature"] = json.loads((reference / "signature.json").read_text())["signature"]
    info["source"] = "mechanical trajectory (transferred path; not EMLE optimized)"
    info["product_sampled"] = False
    info["transferred_from"] = str(source)
    args.out.mkdir(parents=True, exist_ok=False)
    env_out = args.out / "enzyme"
    env_out.mkdir()
    (env_out / "path.json").write_text(json.dumps(info, indent=1))
    rxpath.save_seeds(env_out / "path_seeds.npz", frames, picks, info["signature"])
    details = {"source_system": str(source), "reference_system": str(reference), "physical_atoms": n,
               "removed_trailing_link_atoms": len(source_atoms) - n, "target_signature": info["signature"],
               "frame_count": len(frames), "seed_nodes": len(picks), "min_half_box_A": min_half,
               "max_ml_radius_A": max(radii), "selected_frames": {str(i): provenance[j] for i, j in picks.items()},
               "coordinate_source": "mechanical XTC; velocities not available", "path_check": report}
    (args.out / "transfer_provenance.json").write_text(json.dumps(details, indent=2))
    print(f"Prepared {len(picks)} path-node seeds from {len(frames)} full-system frames in {args.out}")


if __name__ == "__main__":
    main()