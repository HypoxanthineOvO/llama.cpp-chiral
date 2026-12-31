#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="cuda"
CUDA_ARCH="80;86;89;90;120"
FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35"
BUILD_DIR="${REPO_ROOT}/build-release"
OUT_DIR="${REPO_ROOT}/dist"
VERSION=""
JOBS="$(nproc 2>/dev/null || echo 4)"
OFFLINE=0
SKIP_BUILD=0

usage() {
    cat <<'EOF'
Usage: tools/chiral/package-release.sh [options]

Build and package self-contained Chiral for llama.cpp release tarballs
with $ORIGIN RPATH so binaries run from any extracted directory without
LD_LIBRARY_PATH.

Options:
  --mode <cuda|cpu>        Build backend mode (default: cuda)
  --cuda-arch <list>       Semicolon-separated CUDA arch list
                           (default: 80;86;89;90;120)
  --build-dir <dir>        CMake build directory (default: <repo>/build-release)
  --out-dir <dir>          Output directory for tarball & SHA256SUMS.txt
                           (default: <repo>/dist)
  --version <tag>          Release version label (default: git describe)
  --jobs <n>               Parallel build jobs (default: nproc)
  --offline                Enable -DLLAMA_CHIRAL_OFFLINE=ON
  --skip-build             Package an existing build directory
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --cuda-arch)
            CUDA_ARCH="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --version)
            VERSION="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            shift 2
            ;;
        --offline)
            OFFLINE=1
            shift
            ;;
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" != "cuda" && "${MODE}" != "cpu" ]]; then
    echo "Invalid --mode '${MODE}': expected 'cuda' or 'cpu'" >&2
    exit 2
fi

if [[ -z "${VERSION}" ]]; then
    VERSION="$(git -C "${REPO_ROOT}" describe --tags --always --dirty 2>/dev/null || echo "dev")"
fi

UNAME_S="$(uname -s | tr '[:upper:]' '[:lower:]')"
UNAME_M="$(uname -m)"
PKG_NAME="chiral-llama.cpp-${VERSION}-${UNAME_S}-${UNAME_M}-${MODE}"
BINARIES=(
    llama-cli
    llama-server
    llama-quantize
    llama-imatrix
    llama-perplexity
    llama-bench
)

CMAKE_ARGS=(
    -S "${REPO_ROOT}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=ON
    -DGGML_NATIVE=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_CURL=OFF
    -DCMAKE_INSTALL_RPATH='$ORIGIN'
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
)

if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
fi

if [[ "${MODE}" == "cuda" ]]; then
    CMAKE_ARGS+=(
        -DGGML_CUDA=ON
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
        -DGGML_CUDA_FA_QUANTS="${FA_QUANTS}"
    )
else
    CMAKE_ARGS+=(-DGGML_CUDA=OFF)
fi

if [[ "${OFFLINE}" -eq 1 ]]; then
    CMAKE_ARGS+=(-DLLAMA_CHIRAL_OFFLINE=ON)
fi

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "Configuring (${MODE}) in ${BUILD_DIR}..."
    cmake "${CMAKE_ARGS[@]}"
    echo "Building targets: ${BINARIES[*]} (-j ${JOBS})..."
    cmake --build "${BUILD_DIR}" --target "${BINARIES[@]}" -j "${JOBS}"
fi

STAGE_PARENT="$(mktemp -d)"
trap 'rm -rf "${STAGE_PARENT}"' EXIT
STAGE_DIR="${STAGE_PARENT}/${PKG_NAME}"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

BIN_DIR="${BUILD_DIR}/bin"
if [[ ! -d "${BIN_DIR}" ]]; then
    echo "Expected binary directory not found: ${BIN_DIR}" >&2
    exit 1
fi

for bin in "${BINARIES[@]}"; do
    if [[ ! -x "${BIN_DIR}/${bin}" ]]; then
        echo "Missing built executable: ${BIN_DIR}/${bin}" >&2
        exit 1
    fi
    cp -a "${BIN_DIR}/${bin}" "${STAGE_DIR}/"
done

shopt -s nullglob
LIBS=("${BIN_DIR}"/libggml*.so* "${BIN_DIR}"/libllama*.so*)
shopt -u nullglob

if [[ "${#LIBS[@]}" -eq 0 ]]; then
    echo "No libggml*.so* or libllama*.so* found in ${BIN_DIR}" >&2
    exit 1
fi

for lib in "${LIBS[@]}"; do
    cp -a "${lib}" "${STAGE_DIR}/"
done

# Copy optional helper shared libs built alongside binaries (e.g., libmtmd.so* if present).
shopt -s nullglob
EXTRA_LIBS=("${BIN_DIR}"/libmtmd*.so*)
shopt -u nullglob
for lib in "${EXTRA_LIBS[@]}"; do
    cp -a "${lib}" "${STAGE_DIR}/"
done

for doc in LICENSE README.md README_ZH.md; do
    if [[ -f "${REPO_ROOT}/${doc}" ]]; then
        cp -a "${REPO_ROOT}/${doc}" "${STAGE_DIR}/"
    fi
done

# Verify $ORIGIN RPATH/RUNPATH is embedded so binaries work without LD_LIBRARY_PATH.
if command -v readelf >/dev/null 2>&1; then
    for bin in "${BINARIES[@]}"; do
        if ! readelf -d "${STAGE_DIR}/${bin}" | grep -qE '\(RPATH\)|\(RUNPATH\)' || \
           ! readelf -d "${STAGE_DIR}/${bin}" | grep -q '\$ORIGIN'; then
            echo "ERROR: ${bin} is missing \$ORIGIN in RPATH/RUNPATH" >&2
            readelf -d "${STAGE_DIR}/${bin}" | grep -E 'RPATH|RUNPATH' >&2 || true
            exit 1
        fi
    done
    echo "Verified \$ORIGIN RPATH/RUNPATH on all packaged executables."
fi

(
    cd "${STAGE_DIR}"
    sha256sum "${BINARIES[@]}" lib*.so* > SHA256SUMS.txt
)

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
tar -C "${STAGE_PARENT}" -czf "${TARBALL}" "${PKG_NAME}"

(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${TARBALL}")" > SHA256SUMS.txt
)

echo "Packaged tarball: ${TARBALL}"
echo "Checksum file:    ${OUT_DIR}/SHA256SUMS.txt"
