#!/usr/bin/env bash
# Downloads, checks SHA-256 for, and extracts the pinned ONNX Runtime release.
#
# Usage:
#   scripts/install_onnxruntime.sh --print-version
#   scripts/install_onnxruntime.sh <cpu|cuda12> <dest_dir>
set -euo pipefail

ORT_VERSION="1.32.0"

if [[ "${1:-}" == "--print-version" && $# -eq 1 ]]; then
  printf '%s\n' "${ORT_VERSION}"
  exit 0
fi

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <cpu|cuda12> <dest_dir>" >&2
  echo "       $0 --print-version" >&2
  exit 2
fi

variant="$1"
dest_dir="${2%/}"
if [[ -z "${dest_dir}" ]]; then
  echo "ERROR: destination directory must not be empty or '/'." >&2
  exit 2
fi

case "${variant}" in
  cpu)
    archive_name="onnxruntime-linux-x64-${ORT_VERSION}.tgz"
    sha256="bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"
    ;;
  cuda12)
    archive_name="onnxruntime-linux-x64-gpu_cuda12-${ORT_VERSION}.tgz"
    sha256="78d4893569fb3a9ed61cb860a89241133c33e09b08d25043a1b6e72bd918099b"
    ;;
  *)
    echo "ERROR: unsupported variant '${variant}' (use cpu or cuda12)." >&2
    exit 2
    ;;
esac

variant_file="${dest_dir}/.ort_variant"
cached_variant=""
if [[ -f "${variant_file}" ]]; then
  read -r cached_variant < "${variant_file}" || cached_variant=""
fi
if [[ -f "${dest_dir}/include/onnxruntime_cxx_api.h" ]] &&
   [[ "${cached_variant}" == "${variant}" ]]; then
  exit 0
fi

parent_dir="$(dirname "${dest_dir}")"
mkdir -p "${parent_dir}"

tmp_dir="${dest_dir}.tmp"
archive="${dest_dir}.${variant}.tgz"
cleanup() {
  rm -rf "${tmp_dir}" "${archive}"
}
trap cleanup EXIT

url="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${archive_name}"
echo "[install_onnxruntime] Downloading ONNX Runtime ${ORT_VERSION} (${variant})..."
rm -rf "${dest_dir}" "${tmp_dir}" "${archive}"
curl -fL --retry 3 -o "${archive}" "${url}"
printf '%s  %s\n' "${sha256}" "${archive}" | sha256sum -c -
mkdir -p "${tmp_dir}"
tar -xzf "${archive}" -C "${tmp_dir}" --strip-components=1
printf '%s\n' "${variant}" > "${tmp_dir}/.ort_variant"
mv "${tmp_dir}" "${dest_dir}"
