#!/usr/bin/env bash
# PLUMM の CUDA カーネル (bias_backend = "device" を OpenMM の CUDA platform で使う) を入れ直す.
#
#   bash scripts/build_plumm_cuda.sh                              # CUDA toolkit は /usr/local/cuda
#   CUDA_HOME=/usr/local/cuda-12.8 bash scripts/build_plumm_cuda.sh
#
# なぜ要るか: `uv sync` は PLUMM を隔離したビルド環境でビルドする。そこには OpenMM 本体
# (extra-build-dependencies) はあるが OpenMM の CUDA プラグイン (openmm-cuda-12) が無く, CUDA toolkit の
# ヘッダーも探さないので, Reference / CPU のカーネルだけになる (距離の線形結合の CV は CustomCVForce なので影響なし;
# 距離などの CV の device バックエンドが CUDA で使えなくなり, CustomCVForce に自動で切り替わる)。
#
# 必要なもの: CUDA toolkit (cuda.h と nvcc。nvcc でコンパイルはしない: OpenMM が実行時に NVRTC でコンパイルする)
#   Ubuntu なら NVIDIA の apt リポジトリから  sudo apt install cuda-toolkit-12-8
#   (ドライバ 12.8 と同じかそれ以下の版。ドライバは入れ替えない)
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_ROOT="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
if [ ! -f "${CUDA_ROOT}/include/cuda.h" ] || [ ! -x "${CUDA_ROOT}/bin/nvcc" ]; then
  echo "!! ${CUDA_ROOT} に CUDA toolkit (include/cuda.h, bin/nvcc) がありません。CUDA_HOME で場所を指定してください" >&2
  exit 1
fi

echo "== uv sync (.venv に OpenMM と CUDA プラグインを入れる)"
uv sync
PLUGIN=$(uv run python -c "
import pathlib, openmm.version as v
p = pathlib.Path(v.openmm_library_path) / 'plugins' / 'libOpenMMCUDA.so'
print(p if p.exists() else '')")
if [ -z "${PLUGIN}" ]; then
  echo "!! OpenMM の CUDA プラグイン (libOpenMMCUDA.so) が .venv にありません (openmm[cuda12] が入っているか確認)" >&2
  exit 1
fi
echo "   CUDA toolkit: ${CUDA_ROOT}"
echo "   OpenMM CUDA plugin: ${PLUGIN}"

echo "== PLUMM を CUDA カーネル付きでビルドし直す"
# scikit-build-core は SKBUILD_CMAKE_DEFINE (KEY=VALUE を ; で区切る) を cmake -D に渡す。
# uv のキャッシュにある CPU 版の wheel を使わないように --no-cache
SKBUILD_CMAKE_DEFINE="CUDAToolkit_ROOT=${CUDA_ROOT};OPENMM_CUDA_LIB=${PLUGIN}" \
  uv sync --reinstall-package plumm --no-cache

echo "== 確認"
uv run python - <<'PY'
from plumm import native

native.load()
errs = native.platform_errors()
print("platform errors:", errs or "none")
if "CUDA" in errs:
    raise SystemExit("!! PLUMM の CUDA カーネルを読み込めませんでした: " + errs["CUDA"])
print("PLUMM CUDA kernels: OK")
PY
