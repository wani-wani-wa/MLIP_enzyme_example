#!/usr/bin/env python
"""UMA の 1 回の呼び出しの中身を調べる (MD の 1 ステップのどこに時間がかかっているか).

本番 (cm/run_cm.py) と同じ ML/MM 系を作り, ML 領域 (link H 込み) について次を測る:

  1. 時間の内訳 (ms/回; 各回の前後で GPU を同期)
       md_step          ML/MM MD の 1 ステップ (ASE の PythonForce; 本番と同じ)
       ase_get_forces   ASE の Atoms.get_forces (MD の中で毎ステップ呼ばれるもの)
       validate / a2g   その中の入力の確認と AtomicData.from_ase (CPU)
       to_device        AtomicData を GPU へ
       predict          GPU に置いたデータで predictor.predict だけ (UMA の正味)
       d2h              エネルギーと力を CPU へ
  2. torch.profiler で predict と ase_get_forces を数回ずつ記録し,
       GPU が実際に計算している時間の割合 (GPU busy), 1 回あたりのカーネル起動数, CUDA graph の起動数,
       時間のかかっている演算の上位 (GPU / CPU)
     を出す。Chrome trace (chrome://tracing, https://ui.perfetto.dev で開ける) も書く。
  3. Nitro が本当に効いているか (設定, フォールバックの警告, CUDA graph)。
  4. (任意) --compare-inference で他の推論設定 (high-precision など) と比べる。

  uv run python scripts/profile_uma.py --config configs/cm_explore.toml --env enzyme
  uv run python scripts/profile_uma.py --config configs/cm_explore.toml --env enzyme --compare-inference high-precision
  uv run python scripts/profile_uma.py --config configs/cm_explore.toml --env water

結果: <out>/profile_uma/<env>/ に profile.json, ops_gpu.txt, ops_cpu.txt, trace.json。
最後に読み方の手がかり (どこが律速か) を表示する。
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "cm"))

import cm_system as cs  # noqa: E402
import run_cm  # noqa: E402

from cm_mlmm.calc import make_calculator  # noqa: E402
from cm_mlmm.config import parse_with_config  # noqa: E402

log = logging.getLogger("profile_uma")

FALLBACK_WORDS = ("nitro", "fall back", "falling back", "fast path", "cannot serve", "capacity")
LAUNCH_NAMES = {"cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx",
                "cudaLaunchCooperativeKernel"}
GRAPH_NAMES = {"cudaGraphLaunch", "cuGraphLaunch"}
SYNC_NAMES = {"cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaMemcpyAsync",
              "cuStreamSynchronize", "cudaEventSynchronize"}


class _Collect(logging.Handler):
    """fairchem の Nitro / フォールバックの警告を集める."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if any(w in msg.lower() for w in FALLBACK_WORDS):
            self.messages.append(f"{record.name}: {msg[:400]}")


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "p10_ms": float(np.percentile(a, 10)),
            "p90_ms": float(np.percentile(a, 90)), "n": int(len(a))}


def bench(fn, n: int, warmup: int, sync) -> dict:
    for _ in range(warmup):
        fn()
    sync()
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        ms.append((time.perf_counter() - t0) * 1000)
    return stats(ms)


def settings_desc(predictor) -> dict:
    s = getattr(predictor, "inference_settings", None)
    if s is None:
        return {}
    d = {k: getattr(s, k, None) for k in ("nitro", "merge_mole", "compile", "activation_checkpointing",
                                          "external_graph_gen", "internal_graph_gen_version", "wigner_cuda",
                                          "execution_mode", "base_precision_dtype", "tf32")}
    d = {k: str(v) for k, v in d.items() if v is not None}
    try:
        from fairchem.core.units.mlip_unit.api.inference import describe_inference_settings

        d["preset"] = describe_inference_settings(s)
    except Exception:  # noqa: BLE001 (fairchem の版によっては無い)
        pass
    return d


def gpu_info() -> dict:
    info = {}
    try:
        q = "name,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit,pstate,temperature.gpu"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
        if r.returncode == 0:
            info["nvidia_smi"] = dict(zip(q.split(","), [x.strip() for x in r.stdout.splitlines()[0].split(",")]))
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return info


def neighbor_stats(pos_A: np.ndarray, cutoff: float = 6.0) -> dict:
    d = np.linalg.norm(pos_A[:, None] - pos_A[None], axis=-1)
    n = ((d < cutoff).sum(1) - 1).astype(float)
    return {"cutoff_A": cutoff, "edges": int(n.sum()), "neighbors_mean": float(n.mean()),
            "neighbors_max": int(n.max())}


# ------------------------------------------------------------------------------------------- profiler
def _union_us(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, -np.inf
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def analyze_profile(prof, labels: list[str]) -> dict:
    """record_function の区間ごとに, 壁時計の時間, GPU が動いている時間, カーネル / graph の起動数を数える."""
    import torch

    events = list(prof.events())
    is_dev = getattr(torch.autograd, "DeviceType", None)
    kernels = [(e.time_range.start, e.time_range.end) for e in events
               if is_dev is not None and e.device_type == is_dev.CUDA]
    out = {}
    for label in labels:
        wins = [(e.time_range.start, e.time_range.end) for e in events if e.name == label
                and (is_dev is None or e.device_type == is_dev.CPU)]
        if not wins:
            continue
        wall = sum(e - s for s, e in wins)
        busy = 0.0
        for s, e in wins:
            busy += _union_us([(max(a, s), min(b, e)) for a, b in kernels if b > s and a < e])

        def count(names, wins=wins):
            return sum(1 for ev in events if ev.name in names and any(s <= ev.time_range.start < e for s, e in wins))

        n = len(wins)
        out[label] = {"calls": n, "wall_ms_per_call": wall / n / 1000, "gpu_busy_ms_per_call": busy / n / 1000,
                      "gpu_busy_fraction": busy / wall if wall > 0 else None,
                      "kernel_launches_per_call": count(LAUNCH_NAMES) / n,
                      "graph_launches_per_call": count(GRAPH_NAMES) / n,
                      "sync_or_copy_calls_per_call": count(SYNC_NAMES) / n}
    return out


def top_table(prof, device: bool, rows: int = 30) -> str:
    ka = prof.key_averages()
    keys = ["self_device_time_total", "self_cuda_time_total"] if device else ["self_cpu_time_total"]
    for k in keys:
        try:
            return ka.table(sort_by=k, row_limit=rows)
        except (KeyError, AttributeError, ValueError):
            continue
    return ka.table(row_limit=rows)


# ------------------------------------------------------------------------------------------- main
def main():
    p = run_cm.build_parser()
    g = p.add_argument_group("profile")
    g.add_argument("--calls", type=int, default=50, help="時間の内訳を測る回数")
    g.add_argument("--warmup", type=int, default=10, help="測る前に捨てる回数")
    g.add_argument("--md-steps", type=int, default=300, help="MD の ms/step を測るステップ数 (0 で測らない)")
    g.add_argument("--profile-calls", type=int, default=10, help="torch.profiler で記録する回数")
    g.add_argument("--compare-inference", nargs="*", default=[],
                   help="比べる他の推論設定 (high-precision, multigpu, batch など; UMA をもう一度読み込む)")
    args = parse_with_config(p)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    collect = _Collect()
    logging.getLogger().addHandler(collect)

    import torch
    from openmm import unit

    env = args.env[0]
    out = Path(args.out) / "profile_uma" / env
    out.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    result: dict = {"env": env, "model": args.model, "inference": args.inference, "backend": args.backend,
                    "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cuda_available": cuda,
                    "UMA_NITRO_NO_CUDAGRAPH": os.environ.get("UMA_NITRO_NO_CUDAGRAPH"),
                    "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), **gpu_info()}
    if cuda:
        result["gpu"] = torch.cuda.get_device_name()
    try:
        from importlib.metadata import version

        result["fairchem_core"] = version("fairchem-core")
    except Exception:  # noqa: BLE001
        pass

    # ---- 本番と同じ系
    protein, ligand, charges = cs.prepare(args.workdir, args.chain, args.resseq, ph=args.ph)
    sysobj, calc = run_cm.build_system(env, args, protein, ligand, charges, out)
    sysobj.simulation(temperature=args.temperature, dt_fs=args.dt, friction_ps=args.friction, pressure_bar=None,
                      platform=args.platform, precision=args.precision)
    sim = sysobj._sim
    sim.minimizeEnergy(maxIterations=args.min_iters)
    sim.context.setVelocitiesToTemperature(args.temperature * unit.kelvin, 20261214)
    sim.step(20)

    atoms = sysobj.ml_snapshot()
    atoms.calc = calc
    base = atoms.positions.copy()
    result.update(natoms_total=sysobj.topology.getNumAtoms(), ml_atoms=len(sysobj.ml_atoms),
                  link_atoms=sysobj.n_caps, uma_atoms=len(atoms), ml_charge=sysobj.ml_charge,
                  ml_spin=sysobj.ml_spin, graph=neighbor_stats(base))
    predictor = getattr(calc, "predictor", None)
    result["settings_requested"] = settings_desc(predictor)

    rng = np.random.default_rng(0)

    def ase_call():
        atoms.positions = base + rng.normal(0.0, 1e-3, base.shape)
        atoms.get_forces()

    # ---- 1. 時間の内訳
    t = {}
    if args.md_steps > 0:
        sim.step(args.warmup)
        sim.context.getState(getEnergy=True)
        t0 = time.perf_counter()
        sim.step(args.md_steps)
        sim.context.getState(getEnergy=True)
        el = time.perf_counter() - t0
        t["md_step"] = {"mean_ms": el / args.md_steps * 1000, "n": args.md_steps,
                        "ns_per_day": args.md_steps * args.dt * 1e-6 / el * 86400}
    t["ase_get_forces"] = bench(ase_call, args.calls, args.warmup, sync)
    data_gpu = None
    if predictor is not None and hasattr(calc, "a2g"):
        task = getattr(calc, "task_name", "omol")
        if hasattr(predictor, "validate_atoms_data"):
            t["validate"] = bench(lambda: predictor.validate_atoms_data(atoms, task), args.calls, 2, lambda: None)
        t["a2g"] = bench(lambda: calc.a2g(atoms), args.calls, 2, lambda: None)
        dev = getattr(predictor, "device", "cuda")
        t["to_device"] = bench(lambda: calc.a2g(atoms).to(dev), args.calls, 2, sync)
        t["to_device"] = {k: (v - t["a2g"][k] if k.endswith("_ms") else v) for k, v in t["to_device"].items()}
        data_gpu = calc.a2g(atoms).to(dev)
        t["predict"] = bench(lambda: predictor.predict(data_gpu), args.calls, args.warmup, sync)
        pred = predictor.predict(data_gpu)
        sync()
        t["d2h"] = bench(lambda: (pred["energy"].detach().cpu().numpy(), pred["forces"].detach().cpu().numpy()),
                         args.calls, 2, sync)
    result["timing"] = t
    result["settings_after"] = settings_desc(predictor)

    # ---- 2. torch.profiler
    from torch.profiler import ProfilerActivity, profile, record_function

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    labels = []
    with profile(activities=acts, record_shapes=False) as prof:
        if data_gpu is not None:
            labels.append("uma_predict")
            for _ in range(args.profile_calls):
                with record_function("uma_predict"):
                    predictor.predict(data_gpu)
                    sync()
        labels.append("ase_get_forces")
        for _ in range(args.profile_calls):
            with record_function("ase_get_forces"):
                ase_call()
                sync()
    result["profile"] = analyze_profile(prof, labels)
    (out / "ops_gpu.txt").write_text(top_table(prof, device=True) if cuda else "(no CUDA)\n")
    (out / "ops_cpu.txt").write_text(top_table(prof, device=False))
    try:
        prof.export_chrome_trace(str(out / "trace.json"))
    except Exception as e:  # noqa: BLE001
        log.warning("chrome trace not written: %s", e)

    # ---- 4. 他の推論設定
    if args.compare_inference and args.backend == "uma":
        result["compare_inference"] = {}
        for mode in args.compare_inference:
            c2 = make_calculator("uma", model=args.model, inference=mode, device=args.device)
            a2 = atoms.copy()
            a2.calc = c2
            row = {}

            def call2(a2=a2):
                a2.positions = base + rng.normal(0.0, 1e-3, base.shape)
                a2.get_forces()

            row["ase_get_forces"] = bench(call2, args.calls, args.warmup, sync)
            p2 = c2.predictor
            d2 = c2.a2g(a2).to(getattr(p2, "device", "cuda"))
            row["predict"] = bench(lambda p2=p2, d2=d2: p2.predict(d2), args.calls, args.warmup, sync)
            row["settings_after"] = settings_desc(p2)
            result["compare_inference"][mode] = row
            log.info("[%s] predict %.2f ms, ase_get_forces %.2f ms", mode, row["predict"]["median_ms"],
                     row["ase_get_forces"]["median_ms"])
            del c2, a2, p2, d2
            if cuda:
                torch.cuda.empty_cache()

    result["fallback_warnings"] = collect.messages
    if cuda:
        result["gpu_max_memory_allocated_MB"] = torch.cuda.max_memory_allocated() / 2**20
    (out / "profile.json").write_text(json.dumps(result, indent=1, default=str))
    report(result, out)


def report(r: dict, out: Path) -> None:
    t = r["timing"]

    def m(k):
        v = t.get(k)
        return None if v is None else v.get("median_ms", v.get("mean_ms"))

    lines = [f"== UMA profile: {r['env']}, {r.get('gpu', 'CPU')}, {r['model']} ({r['inference']}), "
             f"UMA {r['uma_atoms']} atoms ({r['ml_atoms']} ML + {r['link_atoms']} link H), "
             f"{r['graph']['edges']} edges within 6 Å"]
    for k in ("md_step", "ase_get_forces", "validate", "a2g", "to_device", "predict", "d2h"):
        if m(k) is not None:
            lines.append(f"   {k:15s} {m(k):8.3f} ms")
    if m("md_step") and m("ase_get_forces"):
        lines.append(f"   -> UMA 以外 (MM, 積分, 受け渡し)       {m('md_step') - m('ase_get_forces'):8.3f} ms")
    if m("ase_get_forces") and m("predict"):
        lines.append(f"   -> ASE を通す手間 (get_forces - predict) {m('ase_get_forces') - m('predict'):8.3f} ms")
    for label, pr in r.get("profile", {}).items():
        frac = pr["gpu_busy_fraction"]
        lines.append(f"   profiler {label}: {pr['wall_ms_per_call']:.2f} ms/call, GPU busy "
                     f"{pr['gpu_busy_ms_per_call']:.2f} ms ({(frac or 0) * 100:.0f} %), "
                     f"kernels {pr['kernel_launches_per_call']:.0f}/call, graphs {pr['graph_launches_per_call']:.0f}/call")
    lines.append(f"   settings after run: {r.get('settings_after')}")
    for mode, row in r.get("compare_inference", {}).items():
        lines.append(f"   [{mode}] predict {row['predict']['median_ms']:.2f} ms, "
                     f"ase_get_forces {row['ase_get_forces']['median_ms']:.2f} ms")

    hints = []
    sa = r.get("settings_after", {})
    if r["inference"] in ("default", "nitro") and sa and sa.get("nitro") != "True":
        hints.append("Nitro が切れている (設定が nitro=False)。fallback_warnings を見る")
    if r.get("fallback_warnings"):
        hints.append(f"フォールバック / Nitro の警告が {len(r['fallback_warnings'])} 件 (profile.json の fallback_warnings)")
    pp = r.get("profile", {}).get("uma_predict")
    if pp:
        if sa.get("nitro") == "True" and pp["graph_launches_per_call"] == 0:
            hints.append("Nitro なのに CUDA graph が起動していない (UMA_NITRO_NO_CUDAGRAPH や graph の作り直しを疑う)")
        frac = pp["gpu_busy_fraction"] or 0
        if frac < 0.5:
            hints.append(f"predict の間 GPU が計算しているのは {frac * 100:.0f} %: CPU 側 (Python, カーネル起動, 同期) が律速。"
                         " ops_cpu.txt と trace.json で CPU の時間を見る")
        else:
            hints.append(f"predict の間 GPU は {frac * 100:.0f} % 計算している: GPU の計算そのものが律速。"
                         " ops_gpu.txt で重い演算を見る (ML 領域を小さくする / 複数の系を同時に流すのが効く)")
    if m("md_step") and m("ase_get_forces") and m("predict"):
        share = m("predict") / m("md_step")
        hints.append(f"MD の 1 ステップのうち UMA の正味 (predict) は {share * 100:.0f} %")
    lines.append("== 手がかり")
    lines += [f"   * {h}" for h in hints] or ["   (なし)"]
    lines.append(f"== 出力: {out}/profile.json, ops_gpu.txt, ops_cpu.txt, trace.json")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
