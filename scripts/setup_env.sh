#!/usr/bin/env bash
# RTX 5060 Ti (Blackwell, sm_120) + NVIDIA ドライバ CUDA 12.8 (R570 系) 用の環境構築.
#
#   bash scripts/setup_env.sh            # uv を入れて .venv を作り, 動作確認まで
#   bash scripts/setup_env.sh --no-check
#   bash scripts/setup_env.sh --plumm-cuda     # PLUMM (OPES / MetaD) の CUDA カーネルもビルド (CUDA toolkit が必要)
#
# PLUMM (dependency group "enhanced") は git から C++ 拡張ごとビルドされるので C++17 コンパイラ
# (Ubuntu: sudo apt install build-essential) が要る。無ければ enhanced を外して入れる (OPES / MetaD は使えない)。
#
# 依存関係の固定方針は pyproject.toml のコメントを参照 (torch cu129 / cuda-python 12.x / warp cu12)。
set -euo pipefail
cd "$(dirname "$0")/.."
CHECK=1
PLUMM_CUDA=0
for a in "$@"; do
  case "$a" in
    --no-check) CHECK=0 ;;
    --plumm-cuda) PLUMM_CUDA=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

echo "== GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${drv}" -lt 570 ]; then
    echo "!! ドライバ R${drv}: RTX 50 シリーズには R570 以上が必要です" >&2
    exit 1
  fi
else
  echo "!! nvidia-smi が見つかりません (GPU マシンで実行してください)" >&2
fi

if ! command -v uv >/dev/null; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "== uv sync (Python 3.12 は uv が自動で用意します)"
if command -v c++ >/dev/null || command -v g++ >/dev/null; then
  uv sync
else
  echo "!! C++ コンパイラが無いので PLUMM (OPES / MetaD) を入れません (build-essential を入れて uv sync し直す)" >&2
  uv sync --no-group enhanced
fi
if [ "${PLUMM_CUDA}" = 1 ]; then
  bash scripts/build_plumm_cuda.sh
fi

echo "== HuggingFace"
if ! uv run hf auth whoami >/dev/null 2>&1; then
  cat <<'MSG'
UMA の重みは gated です。
  1. https://huggingface.co/facebook/UMA でアクセスを申請 (承認まで少し時間がかかることがある)
  2. https://huggingface.co/settings/tokens で Read トークンを作成
  3. uv run hf auth login     (または export HF_TOKEN=hf_xxx)
MSG
fi

if [ "${CHECK}" = 1 ]; then
  echo "== check"
  if uv run hf auth whoami >/dev/null 2>&1 || [ -n "${HF_TOKEN:-}" ]; then
    uv run python scripts/check_env.py
  else
    uv run python scripts/check_env.py --skip-uma
  fi
fi
