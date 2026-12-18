#!/usr/bin/env python
"""RTX 5060 Ti での速度と, 時間刻み (HMR) の安定性を確かめる.

本番 (cm/run_cm.py) と同じ ML/MM 系 (基質 + ポケットの側鎖 + 水, FIRES) を作り, 平衡化の後に
  1. UMA だけの 1 回の呼び出し時間 (ML 領域, Nitro)
  2. ML/MM MD の速度 (ns/日) を dt ごとに (Langevin)
  3. NVE (摩擦 0) での全エネルギーのずれ (kJ/mol/ps; 1 自由度あたり) を dt ごとに
を測る。NVE のずれが dt 1.0 fs (HMR なし) と同じ程度なら, その dt (HMR あり) を使ってよい。

  uv run python scripts/benchmark.py --config configs/cm_fires.toml
  uv run python scripts/benchmark.py --config configs/cm_fires.toml --dts 1.0 1.5 2.0 --steps 2000
  uv run python scripts/benchmark.py --config configs/cm_fires.toml --n-waters 0 --neutral-cutoff 0   # 基質だけ ML
"""

from __future__ import annotations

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
import run_cm  # noqa: E402
from cm_mlmm import mlmm  # noqa: E402
from cm_mlmm.config import parse_with_config  # noqa: E402


def main():
    p = run_cm.build_parser()
    g = p.add_argument_group("benchmark")
    g.add_argument("--dts", nargs="+", type=float, default=[1.0, 1.5, 2.0], help="試す時間刻み (fs)")
    g.add_argument("--steps", type=int, default=1000, help="dt ごとのステップ数")
    g.add_argument("--uma-calls", type=int, default=50, help="UMA の呼び出し時間を測る回数")
    args = parse_with_config(p)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out) / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    protein, ligand, charges = cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
    env = args.env[0]
    result = {"env": env}

    from openmm import unit

    for dt in args.dts:
        hmr = args.hmr if dt > 1.0 else 0.0
        a = type(args)(**{**vars(args), "hmr": hmr})
        sysobj, calc = run_cm.build_system(env, a, protein, ligand, charges, out)
        ix = {n: sysobj.index(f"{cs.LIG_CHAIN}:{args.resseq}:{n}") for n in ("C1", "C3", "O7", "C9")}
        sysobj.add_cv_bias("xi", [(ix[x], ix[y], c) for x, y, c in cs.XI_TERMS], args.k)
        sysobj.simulation(temperature=args.temperature, dt_fs=dt, friction_ps=args.friction, pressure_bar=None,
                          platform=args.platform, precision=args.precision)
        mlmm.steer(sysobj, "xi", args.xi_start, k_kj_per_A2=args.k, min_iters=args.steer_min_iters)
        sim = sysobj._sim
        sim.minimizeEnergy(maxIterations=args.min_iters)
        sim.context.setVelocitiesToTemperature(args.temperature * unit.kelvin)
        sim.step(200)
        row = {"dt_fs": dt, "hmr_amu": hmr, "ml_atoms": len(sysobj.ml_atoms), "link_atoms": sysobj.n_caps,
               "ml_charge": sysobj.ml_charge}
        if dt == args.dts[0]:  # UMA だけ
            at = sysobj.ml_snapshot()
            at.calc = calc
            at.get_forces()
            t0 = time.perf_counter()
            for _ in range(args.uma_calls):
                at.positions += 1e-4
                at.get_forces()
            result["uma_ms_per_call"] = (time.perf_counter() - t0) / args.uma_calls * 1000
            result["uma_atoms"] = len(at)
        # Langevin
        t0 = time.perf_counter()
        sim.step(args.steps)
        sim.context.getState(getEnergy=True)
        el = time.perf_counter() - t0
        row["ms_per_step"] = el / args.steps * 1000
        row["ns_per_day"] = args.steps * dt * 1e-6 / el * 86400
        # NVE: 摩擦 0 の Langevin (= velocity Verlet) で全エネルギーのずれ
        integ = sim.integrator
        integ.setFriction(0.0)
        e = []
        for _ in range(10):
            sim.step(max(1, args.steps // 10))
            st = sim.context.getState(getEnergy=True)
            e.append((st.getTime().value_in_unit(unit.picosecond),
                      (st.getPotentialEnergy() + st.getKineticEnergy()).value_in_unit(unit.kilojoule_per_mole)))
        t, E = np.array(e).T
        slope = float(np.polyfit(t, E, 1)[0])
        ndof = 3 * sysobj.system.getNumParticles()
        row["nve_drift_kJ_per_ps"] = slope
        row["nve_drift_per_dof_kJ_per_ps"] = slope / ndof
        row["nve_E_std_kJ"] = float(np.std(E - np.polyval(np.polyfit(t, E, 1), t)))
        logging.info("dt %.2f fs (HMR %.1f): %.2f ms/step, %.2f ns/day, NVE drift %.3g kJ/mol/ps", dt, hmr,
                     row["ms_per_step"], row["ns_per_day"], slope)
        result.setdefault("runs", []).append(row)
        del sysobj, sim, integ
    (out / f"benchmark_{env}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
