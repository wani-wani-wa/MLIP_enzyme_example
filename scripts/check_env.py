#!/usr/bin/env python
"""RTX 5060 Ti (sm_120) + CUDA 12.8 ドライバ環境の動作確認.

下から順に確認し, どこで壊れているかを切り分ける:
  1. NVIDIA ドライバ / GPU
  2. PyTorch (cu129 ビルド, sm_120 カーネル)
  3. Triton (JIT コンパイル -> UMA Nitro のカーネル)
  4. cuda-python / CUTLASS CuTe DSL (Blackwell 用の Nitro カーネル)
  5. NVIDIA Warp (nvalchemi-toolkit-ops)
  6. OpenMM CUDA プラットフォーム (MD エンジン)
  7. UMA uma-s-1p2p1 (Nitro が有効か, 速度)        ※ HuggingFace のアクセス権が必要
  8. OpenMM + UMA (openmm-ml の PythonForce による ML/MM, CUDA 上)

使い方:
  uv run python scripts/check_env.py
  uv run python scripts/check_env.py --skip-uma     # モデルのダウンロード前
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback

RESULTS = []


def step(title):
    def deco(fn):
        def run(*a, **k):
            print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))
            t0 = time.perf_counter()
            try:
                msg = fn(*a, **k)
                RESULTS.append((title, "OK", msg or ""))
                print(f"[OK] {msg or ''} ({time.perf_counter() - t0:.1f} s)")
                return True
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                RESULTS.append((title, "FAIL", f"{type(e).__name__}: {e}"))
                print(f"[FAIL] {type(e).__name__}: {e}")
                return False

        return run

    return deco


@step("1. NVIDIA driver")
def check_driver():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(out)
    drv = out.split(",")[1].strip()
    major = int(drv.split(".")[0])
    if major < 570:
        raise RuntimeError(f"driver {drv}: RTX 50 series (sm_120) needs R570 or newer")
    return f"driver {drv}" + ("  (R580+: CUDA 13 系も使える)" if major >= 580 else "  (CUDA 12.8 世代)")


@step("2. PyTorch")
def check_torch():
    import torch

    print("torch", torch.__version__, "| built with CUDA", torch.version.cuda)
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    print(name, "capability", cap, "| arch list", archs)
    if f"sm_{cap[0]}{cap[1]}" not in archs:
        raise RuntimeError(f"this torch build has no kernels for sm_{cap[0]}{cap[1]}")
    a = torch.randn(2048, 2048, device="cuda")
    (a @ a).sum().item()
    return f"{name} sm_{cap[0]}{cap[1]}"


@step("3. Triton JIT")
def check_triton():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)

    n = 10000
    x, y = torch.rand(n, device="cuda"), torch.rand(n, device="cuda")
    out = torch.empty_like(x)
    add[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
    assert torch.allclose(out, x + y)
    return f"triton {triton.__version__}"


@step("4. cuda-python / CUTLASS CuTe DSL")
def check_cute():
    from cuda.bindings import driver

    err, ver = driver.cuDriverGetVersion()
    print("cuDriverGetVersion:", err, ver)
    import cutlass  # noqa: F401
    import cutlass.cute  # noqa: F401

    return f"driver API {ver // 1000}.{(ver % 1000) // 10}, cutlass DSL import ok"


@step("5. NVIDIA Warp")
def check_warp():
    import numpy as np
    import warp as wp

    wp.config.quiet = True
    wp.init()
    assert wp.get_cuda_device_count() > 0, "warp sees no CUDA device"

    @wp.kernel
    def scale(a: wp.array(dtype=float)):
        i = wp.tid()
        a[i] = a[i] * 2.0

    arr = wp.array(np.ones(16, dtype=np.float32), device="cuda:0")
    wp.launch(scale, dim=16, inputs=[arr], device="cuda:0")
    assert float(arr.numpy().sum()) == 32.0
    return f"warp {wp.config.version}"


@step("6. OpenMM CUDA platform")
def check_openmm():
    import openmm as mm
    from openmm import app, unit

    plats = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    print("platforms:", plats, "| plugin load failures:", mm.Platform.getPluginLoadFailures())
    ff = app.ForceField("amber14/tip3pfb.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(4, 4, 4) * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, constraints=app.HBonds)
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 2 * unit.femtosecond)
    sim = app.Simulation(mod.topology, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(maxIterations=100)
    sim.step(100)
    t0 = time.perf_counter()
    sim.step(2000)
    sim.context.getState(getEnergy=True)
    dt = time.perf_counter() - t0
    return f"{mod.topology.getNumAtoms()} atoms water box: {2000 * 2e-6 / dt * 86400:.0f} ns/day"


@step("6b. PLUMM (OPES / MetaD の GPU カーネル)")
def check_plumm():
    import cvpack
    import openmm as mm
    import plumm
    from openmm import app, unit
    from plumm import native

    native.load()
    errs = native.platform_errors()
    print("plumm", getattr(plumm, "__version__", "?"), "| cvpack", cvpack.__version__, "| platform errors:", errs)
    # 2 粒子のばね + 距離の OPES を CUDA の device カーネルで 1,000 ステップ
    system = mm.System()
    for _ in range(2):
        system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 1000.0)
    system.addForce(bond)
    top = app.Topology()
    ch = top.addChain()
    for k in range(2):
        top.addAtom(f"C{k}", app.element.carbon, top.addResidue("X", ch))
    backend = "customcv" if "CUDA" in errs else "device"
    v = plumm.Variable(cvpack.Distance(0, 1, name="d"), sigma=0.01, minimum=0.01, maximum=0.8)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        bias = plumm.OPES(system, [v], temperature=300 * unit.kelvin, barrier=20 * unit.kilojoule_per_mole,
                          pace=100, report_interval=100, output_dir=tmp, bias_backend=backend)
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtosecond)
        sim = app.Simulation(top, system, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
        sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.15, 0, 0)] * unit.nanometer)
        bias.step(sim, 1000)
        bias.close()
    if backend == "customcv":
        return ("OPES OK with CustomCVForce; PLUMM の CUDA カーネルは未ビルド "
                "(bash scripts/build_plumm_cuda.sh でビルド。距離などの CV のバイアスを GPU で評価するのに必要)")
    return "OPES OK on the CUDA device kernels"


def _water_cluster(n_side=5):
    import numpy as np
    from ase.build import molecule

    w = molecule("H2O")
    atoms = w.copy()
    atoms = atoms[:0]
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                x = w.copy()
                x.translate(np.array([i, j, k]) * 3.1)
                atoms += x
    atoms.info.update(charge=0, spin=1)
    return atoms


@step("7. UMA (uma-s-1p2p1, omol)")
def check_uma(model):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    predictor = pretrained_mlip.get_predict_unit(model, device="cuda")
    calc = FAIRChemCalculator(predictor, task_name="omol")
    atoms = _water_cluster(5)  # 375 atoms
    atoms.calc = calc
    atoms.get_forces()  # 初回: Nitro の構築 (CUDA graph)
    nitro = predictor.inference_settings.nitro
    n = 20
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        atoms.positions += 1e-4
        atoms.get_forces()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"Nitro active: {nitro} | {len(atoms)} atoms: {ms:.1f} ms / force call")
    if not nitro:
        print("  -> Nitro がフォールバックしている。上のログの 'UMA Nitro cannot serve this request' を確認")
    return f"nitro={nitro}, {ms:.1f} ms/call for {len(atoms)} atoms"


@step("8. OpenMM + UMA ML/MM (PythonForce on CUDA)")
def check_mlmm(model):
    import openmm as mm
    from ase import Atoms
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from openmm import app, unit
    from openmmml import MLPotential

    ff = app.ForceField("amber14/tip3pfb.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(3, 3, 3) * unit.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, constraints=app.HBonds, rigidWater=True)
    ml = [a.index for a in list(mod.topology.residues())[0].atoms()]  # 水 1 分子を ML に
    calc = FAIRChemCalculator(pretrained_mlip.get_predict_unit(model, device="cuda"), task_name="omol")
    ase_atoms = Atoms(numbers=[list(mod.topology.atoms())[i].element.atomic_number for i in ml], pbc=False)
    ase_atoms.info.update(charge=0, spin=1)
    ase_atoms.calc = calc
    mixed = MLPotential("ase").createMixedSystem(mod.topology, system, ml, aseAtoms=ase_atoms, mlLongRange=False)
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.5 * unit.femtosecond)
    sim = app.Simulation(mod.topology, mixed, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(maxIterations=50)
    sim.step(20)
    t0 = time.perf_counter()
    sim.step(200)
    sim.context.getState(getEnergy=True)
    dt = time.perf_counter() - t0
    return f"{200 / dt:.0f} steps/s ({200 * 1.0e-6 / dt * 86400:.2f} ns/day at 1 fs)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-uma", action="store_true")
    p.add_argument("--model", default="uma-s-1p2p1")
    args = p.parse_args()
    print(sys.version)
    check_driver()
    check_torch()
    check_triton()
    check_cute()
    check_warp()
    check_openmm()
    check_plumm()
    if not args.skip_uma:
        ok = check_uma(args.model)
        if ok:
            check_mlmm(args.model)
        else:
            print(
                "\nUMA の読み込みに失敗した場合: https://huggingface.co/facebook/UMA でアクセス申請し,\n"
                "  uv run hf auth login   (または export HF_TOKEN=...)\n"
                "でトークンを登録してから再実行してください。"
            )
    print("\n" + "=" * 70)
    for t, s, m in RESULTS:
        print(f"{s:4s}  {t:45s} {m}")
    sys.exit(0 if all(s == "OK" for _, s, _ in RESULTS) else 1)


if __name__ == "__main__":
    main()
