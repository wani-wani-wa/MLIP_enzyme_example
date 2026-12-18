"""コリスミ酸ムターゼの ML/MM MD (UMA + OpenMM, FIRES で ML 領域の水を保持)."""

import os as _os

# Jupyter / Colab から `!python ...` で呼ぶと MPLBACKEND=module://matplotlib_inline... が引き継がれ,
# この環境には matplotlib_inline が無いので matplotlib の import (openff-nagl -> torchmetrics 経由も) で落ちる。
if _os.environ.get("MPLBACKEND", "").startswith("module://"):
    _os.environ["MPLBACKEND"] = "Agg"

EV_TO_KCAL = 23.060548  # 1 eV = 23.06 kcal/mol

__all__ = ["EV_TO_KCAL"]
