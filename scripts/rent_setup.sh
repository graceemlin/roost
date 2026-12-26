#!/usr/bin/env bash
# One-shot setup + launch for Roost training on a rented GPU (or many-core)
# Linux machine. Idempotent: safe to re-run after a reboot to resume.
#
# Usage (from the repo root):
#   scripts/rent_setup.sh                 # build, start fresh Gen 0, train
#   scripts/rent_setup.sh --build-only    # build + tests, do not train
#   scripts/rent_setup.sh --cpu-only      # force a CPU LibTorch build
#   scripts/rent_setup.sh --onnxruntime --build-only
#                                         # build ONNX Runtime-only engine
#   scripts/rent_setup.sh -- --games-scale 8 --selfplay-procs 3
#                                         # extra args go to train_loop.py
#
# Recommended image: a PyTorch *devel* image with the CUDA toolkit (nvcc),
# e.g. pytorch/pytorch:<ver>-cuda<ver>-cudnn9-devel or RunPod's PyTorch
# template. Building the C++ engine against CUDA LibTorch needs nvcc.
# Pass --onnxruntime --build-only (or ROOST_ONNXRUNTIME=1 with --build-only)
# to build an ONNX Runtime-only engine with pinned ONNX Runtime 1.32.0 (no
# nvcc needed; CUDA builds require CUDA 12.x; requires --build-only because
# tools/train_loop.py uses .pt models).
#
# Environment overrides:
#   SEED_GEN   Optional seed generation number (default: 0 = fresh random net).
#              When > 0, reads seeds/seed_genNNNN.pth (or downloads via SEED_URL).
#   SEED_URL   Optional base URL to download seed_genNNNN.pth from instead.
#   RUN_DIR    Run directory (default: runs/gpu).
#   ROOST_ONNXRUNTIME
#              Set to 1 to build C++ with ONNX Runtime (default: 0).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

BUILD_ONLY=0
FORCE_CPU=0
ROOST_ONNXRUNTIME="${ROOST_ONNXRUNTIME:-0}"
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-only) BUILD_ONLY=1 ;;
    --cpu-only) FORCE_CPU=1 ;;
    --onnxruntime) ROOST_ONNXRUNTIME=1 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ "${ROOST_ONNXRUNTIME}" != "0" && "${ROOST_ONNXRUNTIME}" != "1" ]]; then
  echo "ERROR: ROOST_ONNXRUNTIME must be 0 or 1 (got '${ROOST_ONNXRUNTIME}')." >&2
  exit 2
fi
if [[ "${ROOST_ONNXRUNTIME}" -eq 1 && "${BUILD_ONLY}" -eq 0 ]]; then
  echo "ERROR: --onnxruntime builds an ONNX Runtime-only engine and requires --build-only." >&2
  echo "tools/train_loop.py passes .pt models, which need the default LibTorch build." >&2
  exit 2
fi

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
if [[ "${ROOST_ONNXRUNTIME}" -eq 1 ]]; then
  "${PY}" -m pip install -q numpy tensorboard onnx
else
  "${PY}" -m pip install -q numpy tensorboard
  if ! "${PY}" -c 'import torch; assert hasattr(torch.jit, "script")' \
    >/dev/null 2>&1; then
    echo "ERROR: installed PyTorch lacks torch.jit.script (need torch<2.16)." >&2
    exit 1
  fi
fi

USE_CUDA="$("${PY}" -c 'import torch; print(int(torch.cuda.is_available()))')"
if [[ "${FORCE_CPU}" -eq 1 ]]; then
  USE_CUDA=0
fi
TORCH_INFO="$("${PY}" -c 'import torch; print(torch.__version__, torch.version.cuda)')"
log "PyTorch: ${TORCH_INFO} | CUDA available to engine: ${USE_CUDA}"

if [[ "${USE_CUDA}" -eq 1 && "${ROOST_ONNXRUNTIME}" -eq 0 ]] && ! command -v nvcc >/dev/null 2>&1; then
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
  else
    echo "ERROR: CUDA GPU found but nvcc (CUDA toolkit) is missing." >&2
    echo "Use a *devel* PyTorch/CUDA image, install cuda-toolkit, or pass" >&2
    echo "--cpu-only to build a CPU engine." >&2
    exit 1
  fi
fi

# 3. Build the C++ engine (LibTorch by default, or opt-in ONNX Runtime).
CXX_FLAGS=""
if [[ "${USE_CUDA}" -eq 0 ]]; then
  CXX_FLAGS="-DUSE_CPU_ONLY"
fi
CMAKE_BACKEND_ARGS=()
if [[ "${ROOST_ONNXRUNTIME}" -eq 1 ]]; then
  ORT_VER="1.32.0"
  ORT_DIR="cpp/.deps/onnxruntime-${ORT_VER}"
  if [[ "${USE_CUDA}" -eq 1 ]]; then
    TORCH_CUDA_VER="$("${PY}" -c 'import torch; print(torch.version.cuda or "")')"
    if [[ "${TORCH_CUDA_VER}" != 12.* ]]; then
      echo "ERROR: ONNX Runtime GPU archive requires CUDA 12.x (found '${TORCH_CUDA_VER}')." >&2
      echo "Use a CUDA 12.x image or pass --cpu-only." >&2
      exit 1
    fi
    ORT_VARIANT="cuda12"
    ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu_cuda12-${ORT_VER}.tgz"
    ORT_SHA256="78d4893569fb3a9ed61cb860a89241133c33e09b08d25043a1b6e72bd918099b"
  else
    ORT_VARIANT="cpu"
    ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz"
    ORT_SHA256="bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"
  fi
  if [[ ! -f "${ORT_DIR}/include/onnxruntime_cxx_api.h" ]] ||
     [[ "$(cat "${ORT_DIR}/.ort_variant" 2>/dev/null || true)" != "${ORT_VARIANT}" ]]; then
    log "Downloading ONNX Runtime ${ORT_VER} (${ORT_VARIANT})..."
    mkdir -p cpp/.deps
    ORT_TGZ="cpp/.deps/onnxruntime-${ORT_VER}-${ORT_VARIANT}.tgz"
    rm -rf "${ORT_DIR}" "${ORT_DIR}.tmp" "${ORT_TGZ}"
    curl -fL --retry 3 -o "${ORT_TGZ}" "${ORT_URL}"
    echo "${ORT_SHA256}  ${ORT_TGZ}" | sha256sum -c -
    mkdir -p "${ORT_DIR}.tmp"
    tar -xzf "${ORT_TGZ}" -C "${ORT_DIR}.tmp" --strip-components=1
    echo "${ORT_VARIANT}" > "${ORT_DIR}.tmp/.ort_variant"
    rm -f "${ORT_TGZ}"
    mv "${ORT_DIR}.tmp" "${ORT_DIR}"
  fi
  CMAKE_BACKEND_ARGS=(
    -DROOST_ENABLE_ONNXRUNTIME=ON
    -DROOST_ONNXRUNTIME_ROOT="${REPO_DIR}/${ORT_DIR}"
  )
  STAMP_VAL="cuda=${USE_CUDA},ort=1,ort_ver=${ORT_VER},ort_root=${REPO_DIR}/${ORT_DIR}"
else
  TORCH_CMAKE="$("${PY}" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
  CMAKE_BACKEND_ARGS=(-DCMAKE_PREFIX_PATH="${TORCH_CMAKE}")
  STAMP_VAL="cuda=${USE_CUDA},ort=0"
fi

BUILD_DIR="${BUILD_DIR:-cpp/build-release}"
STAMP="${BUILD_DIR}/.roost_device"
if [[ -f "${STAMP}" ]] && [[ "$(cat "${STAMP}")" != "${STAMP_VAL}" ]]; then
  log "Device or backend mode changed; wiping ${BUILD_DIR}."
  rm -rf "${BUILD_DIR}"
fi
log "Configuring + building engine (${STAMP_VAL})..."
cmake -S cpp -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
  "${CMAKE_BACKEND_ARGS[@]}" -DCMAKE_CXX_FLAGS="${CXX_FLAGS}" >/dev/null
cmake --build "${BUILD_DIR}" -j"$(nproc)"
echo "${STAMP_VAL}" > "${STAMP}"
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
