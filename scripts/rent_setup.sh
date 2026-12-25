#!/usr/bin/env bash
# One-shot setup + launch for Roost training on a rented GPU (or many-core)
# Linux machine. Idempotent: safe to re-run after a reboot to resume.
#
# Usage (from the repo root):
#   scripts/rent_setup.sh                 # build, start fresh Gen 0, train
#   scripts/rent_setup.sh --build-only    # build + tests, do not train
#   scripts/rent_setup.sh --cpu-only      # force a CPU LibTorch build
#   scripts/rent_setup.sh -- --games-scale 8 --selfplay-procs 3
#                                         # extra args go to train_loop.py
#
# Recommended image: a PyTorch *devel* image with the CUDA toolkit (nvcc),
# e.g. pytorch/pytorch:<ver>-cuda<ver>-cudnn9-devel or RunPod's PyTorch
# template. Building the C++ engine against CUDA LibTorch needs nvcc.
#
# Environment overrides:
#   SEED_GEN   Optional seed generation number (default: 0 = fresh random net).
#              When > 0, reads seeds/seed_genNNNN.pth (or downloads via SEED_URL).
#   SEED_URL   Optional base URL to download seed_genNNNN.pth from instead.
#   RUN_DIR    Run directory (default: runs/gpu).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

BUILD_ONLY=0
FORCE_CPU=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-only) BUILD_ONLY=1 ;;
    --cpu-only) FORCE_CPU=1 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
  shift
done

SEED_URL="${SEED_URL:-}"
SEED_GEN="${SEED_GEN:-0}"
RUN_DIR="${RUN_DIR:-runs/gpu}"
SEED_NAME="$(printf 'seed_gen%04d.pth' "${SEED_GEN}")"

log() { echo "[rent_setup] $*"; }

SUDO=()
if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
  SUDO=(sudo)
fi

# 1. System packages.
if command -v apt-get >/dev/null 2>&1; then
  log "Installing system packages (cmake, g++, gtest, tmux, curl)..."
  "${SUDO[@]}" apt-get update -y -qq
  "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential cmake git libgtest-dev tmux curl ca-certificates >/dev/null
fi

# 2. Python packages. Keep an existing CUDA-enabled torch if present.
PY="${PYTHON:-python3}"
if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
  if command -v nvidia-smi >/dev/null 2>&1 && [[ "${FORCE_CPU}" -eq 0 ]]; then
    log "Installing CUDA PyTorch (<2.16 for TorchScript)..."
    "${PY}" -m pip install -q "torch<2.16" --index-url https://download.pytorch.org/whl/cu124
  else
    log "Installing CPU PyTorch (<2.16 for TorchScript)..."
    "${PY}" -m pip install -q "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
  fi
fi
"${PY}" -m pip install -q numpy tensorboard
if ! "${PY}" -c 'import torch; assert hasattr(torch.jit, "script")' \
  >/dev/null 2>&1; then
  echo "ERROR: installed PyTorch lacks torch.jit.script (need torch<2.16)." >&2
  exit 1
fi

USE_CUDA="$("${PY}" -c 'import torch; print(int(torch.cuda.is_available()))')"
if [[ "${FORCE_CPU}" -eq 1 ]]; then
  USE_CUDA=0
fi
TORCH_INFO="$("${PY}" -c 'import torch; print(torch.__version__, torch.version.cuda)')"
log "PyTorch: ${TORCH_INFO} | CUDA available to engine: ${USE_CUDA}"

if [[ "${USE_CUDA}" -eq 1 ]] && ! command -v nvcc >/dev/null 2>&1; then
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  else
    echo "ERROR: CUDA GPU found but nvcc (CUDA toolkit) is missing." >&2
    echo "Use a *devel* PyTorch/CUDA image, install cuda-toolkit, or pass" >&2
    echo "--cpu-only to build a CPU engine." >&2
    exit 1
  fi
fi

# 3. Build the C++ engine against the Python wheel's LibTorch.
TORCH_CMAKE="$("${PY}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
CXX_FLAGS=""
if [[ "${USE_CUDA}" -eq 0 ]]; then
  CXX_FLAGS="-DUSE_CPU_ONLY"
fi
BUILD_DIR="${BUILD_DIR:-cpp/build-release}"
STAMP="${BUILD_DIR}/.roost_device"
if [[ -f "${STAMP}" ]] && [[ "$(cat "${STAMP}")" != "cuda=${USE_CUDA}" ]]; then
  log "Device mode changed; wiping ${BUILD_DIR}."
  rm -rf "${BUILD_DIR}"
fi
log "Configuring + building engine (cuda=${USE_CUDA})..."
cmake -S cpp -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${TORCH_CMAKE}" -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" >/dev/null
cmake --build "${BUILD_DIR}" -j"$(nproc)"
echo "cuda=${USE_CUDA}" > "${STAMP}"
(cd "${BUILD_DIR}" && ctest --output-on-failure)

if [[ "${BUILD_ONLY}" -eq 1 ]]; then
  log "Build complete (--build-only)."
  exit 0
fi

# 4. Optional seed checkpoint (default SEED_GEN=0 starts fresh from random Gen 0).
mkdir -p checkpoints
INIT_ARGS=()
if [[ ! -f "${RUN_DIR}/state.json" ]] && { [[ "${SEED_GEN}" -gt 0 ]] || [[ -n "${SEED_URL}" ]]; }; then
  SEED_PATH="seeds/${SEED_NAME}"
  if [[ -n "${SEED_URL}" ]]; then
    SEED_PATH="checkpoints/${SEED_NAME}"
    log "Downloading seed ${SEED_NAME} from ${SEED_URL}..."
    curl -fL --retry 3 -o "${SEED_PATH}" "${SEED_URL}/${SEED_NAME}"
  fi
  if [[ ! -f "${SEED_PATH}" ]]; then
    echo "ERROR: seed checkpoint ${SEED_PATH} not found." >&2
    exit 1
  fi
  INIT_ARGS=(--init-pth "${SEED_PATH}" --init-gen "${SEED_GEN}")
fi

# 5. Sensible defaults per machine; caller flags (after --) override.
NCPU="$(nproc)"
if [[ "${USE_CUDA}" -eq 1 ]]; then
  # Roughly one self-play process per 8 vCPUs, and at least one per GPU.
  NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
  (( NGPU < 1 )) && NGPU=1
  PROCS=$(( NCPU / 8 )); (( PROCS < NGPU )) && PROCS="${NGPU}"
  (( PROCS > 4 )) && PROCS=4
  DEFAULTS=(--games-scale 4 --selfplay-procs "${PROCS}" --gpus "${NGPU}")
else
  PROCS=$(( NCPU / 16 )); (( PROCS < 1 )) && PROCS=1
  DEFAULTS=(--games-scale 2 --selfplay-procs "${PROCS}")
fi

mkdir -p "${RUN_DIR}"
CMD=("${PY}" -u tools/train_loop.py --run-dir "${RUN_DIR}" \
  "${INIT_ARGS[@]}" "${DEFAULTS[@]}" "${EXTRA_ARGS[@]}")
log "Launching: ${CMD[*]}"
if command -v tmux >/dev/null 2>&1 && [[ -z "${ROOST_NO_TMUX:-}" ]]; then
  tmux kill-session -t roost 2>/dev/null || true
  CMD_Q="$(printf '%q ' "${CMD[@]}")"
  LOG_Q="$(printf '%q' "${RUN_DIR}/train.log")"
  tmux new-session -d -s roost "${CMD_Q}2>&1 | tee -a ${LOG_Q}"
  log "Training in tmux session 'roost'. Attach: tmux attach -t roost"
  log "Logs: ${RUN_DIR}/train.log | metrics: ${RUN_DIR}/metrics.jsonl"
else
  "${CMD[@]}" 2>&1 | tee -a "${RUN_DIR}/train.log"
fi
