"""計算機 (ASE Calculator) の生成.

UMA Nitro の注意点
------------------
* Nitro は「1 つの系 (組成・電荷・スピン・task が固定)」専用に CUDA graph を組む。
  途中で組成などが変わると警告を出して恒久的に非 Nitro 経路へフォールバックする。
  そのため **系ごとに predictor を作り直す** (`make_calculator` を系ごとに呼ぶ)。
* Nitro は TF32 (縮約精度) で動く。最終的なエネルギー比較は
  `inference="high-precision"` (FP32) の一点計算で確認するとよい。
* Hessian (2 階微分) は Nitro では非対応。振動解析は有限差分で行う。
"""

from __future__ import annotations

import gc
import logging
import time

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.data import covalent_radii

log = logging.getLogger(__name__)

DEFAULT_MODEL = "uma-s-1p2p1"

_LIVE: list[Calculator] = []  # 直前に作った UMA 計算機 (GPU メモリ解放用)


def release_gpu_memory() -> None:
    """直前に作った UMA 計算機への参照を落として GPU メモリを返す."""
    _LIVE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def make_calculator(
    backend: str = "uma",
    model: str = DEFAULT_MODEL,
    task: str = "omol",
    device: str = "cuda",
    inference: str = "default",
) -> Calculator:
    """計算機を作る.

    Args:
        backend: "uma" (fairchem: UMA / eSEN-OMol) または "toy" (GPU/モデル無しで
            処理の流れだけ確かめるための調和結合ポテンシャル。化学的な意味はない)。
        model: fairchem のチェックポイント名 (uma-s-1p2p1, uma-m-1p1, esen-sm-conserving-all-omol ...)。
            Nitro が使えるのは uma-s-1p2p1 系のみ。
        task: UMA の task。分子・タンパク質クラスターは "omol"。
        device: "cuda" or "cpu"。
        inference: "default"(=nitro) / "high-precision" / "batch" / "multigpu"。
    """
    if backend == "toy":
        return ToyBondCalculator()
    if backend != "uma":
        raise ValueError(f"unknown backend: {backend}")

    release_gpu_memory()
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    t0 = time.perf_counter()
    predictor = pretrained_mlip.get_predict_unit(
        model, inference_settings=inference, device=device
    )
    calc = FAIRChemCalculator(predictor, task_name=task)
    log.info("UMA %s (%s, %s) loaded in %.1f s", model, inference, device, time.perf_counter() - t0)
    _LIVE.append(calc)
    return calc


def nitro_active(calc: Calculator) -> bool | None:
    """1 回以上計算した後に呼ぶと, 実際に Nitro で走っているかを返す."""
    predictor = getattr(calc, "predictor", None)
    settings = getattr(predictor, "inference_settings", None)
    return None if settings is None else bool(getattr(settings, "nitro", False))


class ToyBondCalculator(Calculator):
    """パイプライン動作確認用のおもちゃポテンシャル (化学的に無意味).

    最初に呼ばれた構造の共有結合 (共有結合半径和 x 1.25 以内) を調和ばねで保持し,
    非結合原子対には短距離の反発だけを入れる。GPU も HF トークンも無い環境で,
    スキャン/NEB/出力のコードが最後まで流れるかを確かめるためだけに使う。
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, k: float = 10.0, rep: float = 2.0, rep_cut: float = 2.2, **kwargs):
        super().__init__(**kwargs)
        self.k, self.rep, self.rep_cut = k, rep, rep_cut
        self._bonds = None
        self._key = None

    def _setup(self, atoms):
        pos = atoms.positions
        rc = covalent_radii[atoms.numbers]
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        bonded = (d < 1.25 * (rc[:, None] + rc[None])) & ~np.eye(len(atoms), dtype=bool)
        i, j = np.nonzero(np.triu(bonded))
        self._bonds = (i, j, d[i, j])
        self._nonbond = ~bonded & ~np.eye(len(atoms), dtype=bool)
        self._key = tuple(atoms.numbers)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self._key != tuple(self.atoms.numbers):
            self._setup(self.atoms)
        pos = self.atoms.positions
        n = len(pos)
        f = np.zeros((n, 3))
        i, j, r0 = self._bonds
        v = pos[j] - pos[i]
        r = np.linalg.norm(v, axis=1)
        e = np.sum(self.k * (r - r0) ** 2)
        g = (2 * self.k * (r - r0) / r)[:, None] * v
        np.add.at(f, i, g)
        np.add.at(f, j, -g)
        # 非結合反発
        vv = pos[None] - pos[:, None]
        rr = np.linalg.norm(vv, axis=-1)
        mask = self._nonbond & (rr < self.rep_cut)
        mask = np.triu(mask)
        a, b = np.nonzero(mask)
        if len(a):
            rab = rr[a, b]
            e += np.sum(self.rep * (self.rep_cut - rab) ** 2)
            gab = (-2 * self.rep * (self.rep_cut - rab) / rab)[:, None] * vv[a, b]
            np.add.at(f, a, gab)
            np.add.at(f, b, -gab)
        self.results = {"energy": float(e), "forces": f}
