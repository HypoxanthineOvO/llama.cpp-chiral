#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODE="cuda"
CUDA_ARCH="80;86;89;90;120"
CUDA_TAG=""
BUNDLE_CUDA_RUNTIME=0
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

Build and package Chiral for llama.cpp Linux release tarballs.
All llama.cpp and ggml shared libraries are bundled with $ORIGIN RPATH so no
LD_LIBRARY_PATH is required for them. By default, CUDA builds do NOT bundle
proprietary NVIDIA runtime libraries (libcudart, libcublas, libcublasLt);
users must have the matching CUDA major runtime and NVIDIA driver installed,
or pass --bundle-cuda-runtime for an opt-in self-contained local bundle.

Options:
  --mode <cuda|cpu>        Build backend mode (default: cuda)
  --cuda-arch <list>       Semicolon-separated CUDA arch list
                           (default: 80;86;89;90;120)
  --cuda-tag <tag>         Override CUDA runtime suffix in tarball name
                           (default: auto-detected from libggml-cuda.so, e.g. cu12/cu13)
  --bundle-cuda-runtime    Opt-in: copy libcudart/libcublas/libcublasLt SONAMEs
                           into the tarball (adds ~450-600 MB proprietary NVIDIA libs)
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
        --cuda-tag)
            CUDA_TAG="$2"
            shift 2
            ;;
        --bundle-cuda-runtime)
            BUNDLE_CUDA_RUNTIME=1
            shift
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

if [[ "${MODE}" == "cpu" && "${BUNDLE_CUDA_RUNTIME}" -eq 1 ]]; then
    echo "Invalid option: --bundle-cuda-runtime requires --mode cuda" >&2
    exit 2
fi

if [[ -z "${VERSION}" ]]; then
    VERSION="$(git -C "${REPO_ROOT}" describe --tags --always --dirty 2>/dev/null || echo "dev")"
fi
COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"

UNAME_S="$(uname -s | tr '[:upper:]' '[:lower:]')"
UNAME_M="$(uname -m)"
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

BIN_DIR="${BUILD_DIR}/bin"
if [[ ! -d "${BIN_DIR}" ]]; then
    echo "Expected binary directory not found: ${BIN_DIR}" >&2
    exit 1
fi

# Detect CUDA runtime SONAMEs and major version tag from libggml-cuda.so*.
DETECTED_CUDA_MAJOR=""
CUDA_RUNTIME_SONAMES=()
CUDA_RUNTIME_PATHS=()
if [[ "${MODE}" == "cuda" ]]; then
    shopt -s nullglob
    CUDA_SO_LIST=("${BIN_DIR}"/libggml-cuda.so.*)
    shopt -u nullglob
    CUDA_SO=""
    for cand in "${CUDA_SO_LIST[@]}"; do
        if [[ ! -L "${cand}" && -f "${cand}" ]]; then
            CUDA_SO="${cand}"
            break
        fi
    done
    if [[ -z "${CUDA_SO}" ]]; then
        echo "No real libggml-cuda.so.* found in ${BIN_DIR}" >&2
        exit 1
    fi

    while IFS= read -r line; do
        soname="$(awk '{print $1}' <<< "${line}")"
        resolved="$(awk '{print $3}' <<< "${line}")"
        case "${soname}" in
            libcudart.so.*|libcublas.so.*|libcublasLt.so.*)
                CUDA_RUNTIME_SONAMES+=("${soname}")
                if [[ -n "${resolved}" && "${resolved}" != "not" && -e "${resolved}" ]]; then
                    CUDA_RUNTIME_PATHS+=("${soname}=${resolved}")
                fi
                if [[ "${soname}" == libcudart.so.* && -z "${DETECTED_CUDA_MAJOR}" ]]; then
                    DETECTED_CUDA_MAJOR="${soname#libcudart.so.}"
                    DETECTED_CUDA_MAJOR="${DETECTED_CUDA_MAJOR%%.*}"
                fi
                ;;
        esac
    done < <(ldd "${CUDA_SO}")

    if [[ -z "${CUDA_TAG}" ]]; then
        if [[ -n "${DETECTED_CUDA_MAJOR}" ]]; then
            CUDA_TAG="cu${DETECTED_CUDA_MAJOR}"
        else
            CUDA_TAG="cuunknown"
        fi
    fi

    # When packaging an existing build (--skip-build), prefer the configured archs from CMakeCache.txt.
    if [[ "${SKIP_BUILD}" -eq 1 && -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        CACHE_ARCH="$(grep -m1 '^CMAKE_CUDA_ARCHITECTURES:' "${BUILD_DIR}/CMakeCache.txt" | cut -d= -f2- || true)"
        if [[ -n "${CACHE_ARCH}" ]]; then
            CUDA_ARCH="${CACHE_ARCH}"
        fi
    fi

    PKG_NAME="chiral-llama.cpp-${VERSION}-${UNAME_S}-${UNAME_M}-cuda-${CUDA_TAG}"
else
    PKG_NAME="chiral-llama.cpp-${VERSION}-${UNAME_S}-${UNAME_M}-cpu"
fi

STAGE_PARENT="$(mktemp -d)"
trap 'rm -rf "${STAGE_PARENT}"' EXIT
STAGE_DIR="${STAGE_PARENT}/${PKG_NAME}"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

for bin in "${BINARIES[@]}"; do
    if [[ ! -x "${BIN_DIR}/${bin}" ]]; then
        echo "Missing built executable: ${BIN_DIR}/${bin}" >&2
        exit 1
    fi
    cp -a "${BIN_DIR}/${bin}" "${STAGE_DIR}/"
done

shopt -s nullglob
LIBS=("${BIN_DIR}"/libggml*.so* "${BIN_DIR}"/libllama*.so* "${BIN_DIR}"/libmtmd*.so*)
shopt -u nullglob

if [[ "${#LIBS[@]}" -eq 0 ]]; then
    echo "No libggml*.so* or libllama*.so* found in ${BIN_DIR}" >&2
    exit 1
fi

for lib in "${LIBS[@]}"; do
    cp -a "${lib}" "${STAGE_DIR}/"
done

# Opt-in: bundle proprietary NVIDIA user-space CUDA runtime libraries (never libcuda.so.1).
BUNDLED_CUDA_LIBS=()
if [[ "${MODE}" == "cuda" && "${BUNDLE_CUDA_RUNTIME}" -eq 1 ]]; then
    if [[ "${#CUDA_RUNTIME_PATHS[@]}" -eq 0 ]]; then
        echo "ERROR: --bundle-cuda-runtime requested, but no libcudart/libcublas/libcublasLt paths resolved via ldd" >&2
        exit 1
    fi
    for entry in "${CUDA_RUNTIME_PATHS[@]}"; do
        soname="${entry%%=*}"
        resolved="${entry#*=}"
        echo "Bundling NVIDIA runtime library: ${soname} <- ${resolved}"
        cp -L "${resolved}" "${STAGE_DIR}/${soname}"
        BUNDLED_CUDA_LIBS+=("${soname}")
    done
fi

for doc in LICENSE README.md README_ZH.md; do
    if [[ -f "${REPO_ROOT}/${doc}" ]]; then
        cp -a "${REPO_ROOT}/${doc}" "${STAGE_DIR}/"
    fi
done

# Verify $ORIGIN RPATH/RUNPATH is embedded on all packaged executables and llama.cpp/ggml shared libs.
if command -v readelf >/dev/null 2>&1; then
    RPATH_TARGETS=()
    for bin in "${BINARIES[@]}"; do
        RPATH_TARGETS+=("${STAGE_DIR}/${bin}")
    done
    shopt -s nullglob
    for lib in "${STAGE_DIR}"/libggml*.so* "${STAGE_DIR}"/libllama*.so* "${STAGE_DIR}"/libmtmd*.so*; do
        if [[ ! -L "${lib}" && -f "${lib}" ]]; then
            RPATH_TARGETS+=("${lib}")
        fi
    done
    shopt -u nullglob

    for target in "${RPATH_TARGETS[@]}"; do
        if ! readelf -d "${target}" | grep -qE '\(RPATH\)|\(RUNPATH\)' || \
           ! readelf -d "${target}" | grep -q '\$ORIGIN'; then
            echo "ERROR: $(basename "${target}") is missing \$ORIGIN in RPATH/RUNPATH" >&2
            readelf -d "${target}" | grep -E 'RPATH|RUNPATH' >&2 || true
            exit 1
        fi
    done
    echo "Verified \$ORIGIN RPATH/RUNPATH on ${#RPATH_TARGETS[@]} packaged executables and shared libraries."
fi

# Record exact build metadata and host runtime requirements.
{
    echo "package: ${PKG_NAME}"
    echo "version: ${VERSION}"
    echo "commit: ${COMMIT}"
    echo "os_arch: ${UNAME_S}-${UNAME_M}"
    echo "mode: ${MODE}"
    if [[ "${MODE}" == "cuda" ]]; then
        echo "cuda_tag: ${CUDA_TAG}"
        echo "cuda_architectures: ${CUDA_ARCH}"
        echo "fa_quants: ${FA_QUANTS}"
        echo "driver_library: libcuda.so.1 (always provided by the host NVIDIA display driver)"
        if [[ "${BUNDLE_CUDA_RUNTIME}" -eq 1 ]]; then
            echo "cuda_runtime_bundled: yes"
            echo "bundled_cuda_runtime_libs: ${BUNDLED_CUDA_LIBS[*]}"
            echo "note: This local bundle includes proprietary NVIDIA CUDA Toolkit redistributable runtime libraries (subject to NVIDIA CUDA Toolkit EULA). Host still needs a compatible NVIDIA GPU driver providing libcuda.so.1."
        else
            echo "cuda_runtime_bundled: no"
            echo "required_host_cuda_libs: ${CUDA_RUNTIME_SONAMES[*]:-unknown}"
            echo "note: llama.cpp and ggml shared libraries are bundled via \$ORIGIN (no LD_LIBRARY_PATH needed for them). Proprietary NVIDIA CUDA runtime libraries are NOT bundled; install a compatible NVIDIA GPU driver (libcuda.so.1) plus matching CUDA user-space runtime (${CUDA_RUNTIME_SONAMES[*]:-libcudart/libcublas/libcublasLt})."
            if [[ -n "${DETECTED_CUDA_MAJOR}" ]]; then
                echo "install_hint: CUDA Toolkit ${DETECTED_CUDA_MAJOR}.x, distro packages, or 'pip install nvidia-cuda-runtime-cu${DETECTED_CUDA_MAJOR} nvidia-cublas-cu${DETECTED_CUDA_MAJOR}' (and add the wheel lib dirs to LD_LIBRARY_PATH), or rebuild locally with --bundle-cuda-runtime."
            fi
        fi
    else
        echo "cuda_runtime_bundled: n/a"
        echo "note: CPU-only build. All llama.cpp and ggml shared libraries are bundled via \$ORIGIN."
    fi
} > "${STAGE_DIR}/BUILD_INFO.txt"

(
    cd "${STAGE_DIR}"
    sha256sum "${BINARIES[@]}" lib*.so* BUILD_INFO.txt > SHA256SUMS.txt
)

TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"
tar -C "${STAGE_PARENT}" -czf "${TARBALL}" "${PKG_NAME}"

(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${TARBALL}")" > SHA256SUMS.txt
)

echo "Packaged tarball: ${TARBALL}"
echo "Checksum file:    ${OUT_DIR}/SHA256SUMS.txt"
if [[ "${MODE}" == "cuda" ]]; then
    echo "CUDA tag:         ${CUDA_TAG} (runtime bundled: $( [[ ${BUNDLE_CUDA_RUNTIME} -eq 1 ]] && echo yes || echo no ))"
fi
