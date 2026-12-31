<div align="center">

# Chiral for llama.cpp

**Consumer-GPU Inference Engine for Chiral — Single-Card 24 GB & 32 GB Deployment of Modern MoE LLMs**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Upstream Base](https://img.shields.io/badge/llama.cpp-b13710-0D9488.svg)](docs/llama-cpp-upstream.md)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](#formats--system-optimizations)
[![CUDA](https://img.shields.io/badge/CUDA-Ampere%20%7C%20Ada%20%7C%20Blackwell-475569.svg)](#quick-start)
[![arXiv](https://img.shields.io/badge/arXiv-2612.42837-B31B1B.svg)](https://arxiv.org/abs/2612.42837)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Pre--Quantized%20GGUFs-F59E0B.svg)](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)

**English** · [简体中文](README_ZH.md) · [Quick Start](#quick-start) · [Single-GPU Presets](#recommended-single-gpu-presets) · [System Design](#formats--system-optimizations) · [Benchmarks](#benchmarks) · [Citation](#citation)

</div>

> **Looking for the Chiral format specification and standalone reference codec?** Visit the main **[Chiral](https://github.com/HypoxanthineOvO/Chiral)** repository for the self-contained C/Python reference implementation, mathematical specification, and paper overview. This repository (`llama.cpp-chiral`) is our dedicated **consumer-GPU inference engine** built on [llama.cpp](docs/llama-cpp-upstream.md).

<p align="center">
  <img src="docs/chiral/assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B capability, 1M+MTP throughput, and RTX 4090 VRAM breakdown" width="100%">
</p>

## About This Engine

**Chiral** analytically derives maximum-entropy, minimum-distortion discrete codebooks under mirrored-coset symmetry (`h_mirror = -rev(h)`), delivering 4-bit-class real-world accuracy at 3.5–4.5 bits per weight with branchless register-resident GPU decoding (`PRMT + __dp4a`).

**`llama.cpp-chiral`** is our dedicated **personal / consumer-GPU inference repository** built to run frontier open-weight models such as **`Qwen4-35B-A3B`** on single 24 GB and 32 GB cards — and serves as our active testbed for future mathematically driven quantization generations (such as upcoming 4.0-bit / `Chiral v2` formats and low-bit KV compression):

- **Single 24 GB GPU (RTX 4090 / 3090):** `Chiral-3.5` (`15.22 GiB`) + data-free `Chiral-KV-3.5` + CPU-mmap Engram + native MTP (`d=2`) runs **full 1M (`1,048,576`) context + MTP** in **`22.30 GiB`** net peak VRAM (`4/4` Needle hits, `0 OOM`, `0` graph reallocations) at **`192.6 tok/s`** (short-context coding), **`98.3 tok/s`** (512K), and **`58.9 tok/s`** (1M) — scoring **`342.5 / 800`** (Fair) / **`339.8 / 800`** (Release) on our internal 8-task coding & agent suite (`+37.6–40.3 pts` over apples-to-apples `IQ3_S Fair`, edging `Q4_K_M` `337.2` while saving `5.27 GiB`).
- **Single 32 GB GPU (RTX 5090):** `Chiral-4.5 M` (`20.42 GiB`, matching `Q4_K_M`'s 21-layer `Q6_K` policy while `68 MiB` smaller) scores **`354.7 / 800`** (**`+17.5 pts`** over `Q4_K_M`, `195.7 / 400` across 4 code reviews) and beats same-imatrix `Q4_K_M` on WT2 PPL (`6.6718` vs `6.6738`) at **`202.6 tok/s`** server decode; compact pure-expert `Chiral-4.5` (`19.07 GiB`, `6.6723`) saves `1.42 GiB` at **`211.3 tok/s`**.
- **Strict Fair vs. Release Separation:** Default `llama-quantize ... CHIRAL_35 / CHIRAL_45 / CHIRAL_45_M` stays a clean standard-imatrix baseline. Opt-in zero-inference-overhead offline refinement (`--chiral-gram-only` + `--chiral-refine`) lives behind `-DLLAMA_CHIRAL_OFFLINE=ON` and keeps exact file size, VRAM, and inference speed unchanged.

**Pre-Quantized GGUF Weights (Hugging Face):**
- **MoE (`24 GB` / `32 GB`):** [`Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF) (`Chiral-3.5` Fair/Release `15.22 GiB`, `Chiral-4.5 M` `20.42 GiB`, multi-domain imatrix)
- **Dense (`16 GB` / `24 GB`):** [`Hypoxanthine/Qwen3.8-27B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen3.8-27B-Chiral-GGUF) (`Chiral-3.5` `12.10 GiB`, `Chiral-4.5` `14.65 GiB`, `Chiral-4.5 M` `15.67 GiB`, multi-domain imatrix)

---

## Recommended Single-GPU Presets

For `Qwen4-35B-A3B` with CPU-mmap lazy `engram-Q8_0.gguf`:

| Target GPU | Recommended Weight | KV Cache | Context + MTP | Net Peak VRAM | Decode Speed |
|---|---|---|---|---:|---|
| **24 GB** (RTX 4090 / 3090) | `Chiral-3.5` (`15.22 GiB`) | `chiral_35` (data-free) | **Full 1M + MTP (`d=2`)** | **`22.30 GiB`** | `192.6 t/s` (2K) · `157.1 t/s` (32K) · `98.3 t/s` (512K) · `58.9 t/s` (1M) |
| **24 GB** (RTX 4090, short/mid ctx) | `Chiral-3.5` (`15.22 GiB`) | `q8_0` or `chiral_35` | `32K–128K` + MTP (`d=2`) | `~17–20 GiB` | `192.6–199.3 t/s` (coding) · `231–237 t/s` (Wiki) |
| **32 GB** (RTX 5090) | `Chiral-4.5 M` (`20.42 GiB`) / `Chiral-4.5` (`19.07 GiB`) | `q8_0` or `chiral_35` | `256K–1M` + MTP | `23.88 GiB` (256K `q8_0`) / `19.30 GiB` (4K) | `202.6 t/s` (`Chiral-4.5 M`, 256K mean) · `211.3 t/s` (`Chiral-4.5`, 4K) |

---

## Quick Start

### 1. Prebuilt Releases or Build from Source (CUDA)

Prebuilt Linux `x86_64` CUDA (`-cuda-cu12`) and CPU (`-cpu`) release tarballs (with `BUILD_INFO.txt` and `SHA256SUMS.txt`) are published on [GitHub Releases](https://github.com/HypoxanthineOvO/llama.cpp-chiral/releases). They bundle all `llama.cpp` and `ggml` shared libraries with `$ORIGIN` RPATH (no `LD_LIBRARY_PATH` needed for those libraries). The default CUDA tarball does **not** bundle proprietary NVIDIA runtime libraries — it requires an NVIDIA GPU driver (`libcuda.so.1`) plus the matching **CUDA 12 user-space runtime** (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, e.g. from CUDA Toolkit 12.x, system packages, or `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12`). To build a release tarball locally (or add `--bundle-cuda-runtime` for an opt-in offline bundle that copies NVIDIA redistributable runtime libraries), run:

```bash
bash tools/chiral/package-release.sh --mode cuda --cuda-arch "80;86;89;90;120"
# opt-in offline CUDA bundle (~450-600 MB extra proprietary NVIDIA runtime libs):
bash tools/chiral/package-release.sh --mode cuda --cuda-arch "80;86;89;90;120" --bundle-cuda-runtime
# or CPU-only:
bash tools/chiral/package-release.sh --mode cpu
```

> **Important:** When building manually with CMake, `chiral_35-chiral_35` is **not** in the default `GGML_CUDA_FA_QUANTS` list. Pass it explicitly to enable the native zero-F16-scratch quantized FlashAttention kernels.

```bash
git clone https://github.com/HypoxanthineOvO/llama.cpp-chiral.git
cd llama.cpp-chiral

# Example: RTX 4090 (89) and/or RTX 5090 (120). Adjust CMAKE_CUDA_ARCHITECTURES for your GPU (80/86/89/90/120).
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-server llama-cli llama-quantize llama-imatrix llama-perplexity -j
```

To also build the opt-in CPU offline second-order refinement tools (`--chiral-gram-only` and `--chiral-refine`, requiring BLAS/OpenBLAS and OpenMP):

```bash
cmake -B build-offline \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35" \
  -DLLAMA_CHIRAL_OFFLINE=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-offline --target llama-quantize llama-imatrix test-chiral-offline -j
```

### 2. Quantize a Model

**Fair baseline (standard `llama-imatrix` + `llama-quantize`):**

```bash
# 1) Collect standard importance matrix
./build/bin/llama-imatrix \
  -m Qwen4-35B-A3B-no-ple-bf16.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -f calib_multidomain.txt -c 2048 --chunks 100 -ngl 99 \
  -o Qwen4-35B-A3B-multidomain.imatrix

# 2) Quantize to Chiral-3.5 (15.22 GiB, 24 GB tier), Chiral-4.5 M (20.42 GiB, 32 GB tier, automatic proportional Q6_K promotion), or compact Chiral-4.5 (19.07 GiB)
./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_35-fair.gguf CHIRAL_35

./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_45_M.gguf CHIRAL_45_M

./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_45-fair.gguf CHIRAL_45
```

**Optional Release refinement (zero inference overhead, identical `15.22 GiB` footprint & speed):**

```bash
# 1) Collect hybrid activation Gram statistics (requires -DLLAMA_CHIRAL_OFFLINE=ON)
./build-offline/bin/llama-imatrix --chiral-gram-only hybrid Qwen4-35B-A3B-hybrid.cgram \
  -m Qwen4-35B-A3B-no-ple-bf16.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -f calib_multidomain.txt -c 2048 --chunks 100 -ngl 99

# 2) Refine the Fair Chiral-3.5 GGUF on CPU (Block-GPTQ + 32-dim CDQuant + pow2 up/down scaling)
./build-offline/bin/llama-quantize --chiral-refine \
  --source Qwen4-35B-A3B-no-ple-bf16.gguf \
  --template Qwen4-35B-A3B-CHIRAL_35-fair.gguf \
  --gram Qwen4-35B-A3B-hybrid.cgram \
  --mode hybrid --smooth pow2 --threads 32 \
  --out Qwen4-35B-A3B-CHIRAL_35-release.gguf
```

### 3. Serve `Qwen4-35B-A3B`

**24 GB RTX 4090 — Full 1M (`1,048,576`) Context + Native MTP (`d=2`):**

```bash
./build/bin/llama-server \
  -m Qwen4-35B-A3B-CHIRAL_35-release.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -ngl 99 -np 1 -c 1048576 -fa on --fit off -b 512 -ub 128 \
  -ctk chiral_35 -ctv chiral_35 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 \
  -ctkd chiral_35 -ctvd chiral_35 \
  --jinja --reasoning on --reasoning-format deepseek
```

**32 GB RTX 5090 — High-Accuracy `Chiral-4.5 M` (`256K` `q8_0` KV, or switch `-ctk/-ctv chiral_35` for 1M):**

```bash
./build/bin/llama-server \
  -m Qwen4-35B-A3B-CHIRAL_45_M.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -ngl 99 -np 1 -c 262144 -fa on -b 2048 -ub 512 \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 128 \
  -ctkd q8_0 -ctvd q8_0 \
  --jinja --reasoning on --reasoning-format deepseek
```

---

## Formats & System Optimizations

| Format | GGML Type | Block | Bytes | Nominal BPW | CUDA Unpack | Supported Use |
|---|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | `chiral_35` | 32 | 14 B | **3.50** | Branchless `2-PRMT + __dp4a` | Weights (CPU AVX2 + CUDA MMVQ/MMQ/Fused SwiGLU) |
| **Chiral-4.5** (`MC45_4x1`) | `chiral_45` | 32 | 18 B | **4.50** | Branchless `3-PRMT + __dp4a` | Weights (CPU AVX2 + CUDA MMVQ/MMQ/Fused SwiGLU) |
| **Chiral-KV-3.5** | `chiral_35` | 32 | 14 B | **3.50** | Zero-spill `fattn-vec` & tile-decoded `fattn-mma-f16` | Data-free K/V & QSA Indexer Cache (`-ctk/-ctv/-ctkd/-ctvd chiral_35`) |

Key systems optimizations implemented in this engine:

1. **Zero Full-Layer F16 KV Scratch in MMA FlashAttention (`fattn-mma-f16.cuh`):** Decodes `q4_0 / q8_0 / chiral_35` K/V directly into shared-memory `half2` tiles for standard and QSA indexed attention (`D=128/256`), removing `~2 GiB` of temporary scratch at 1M context and sharing one `733 MiB` compute buffer between main and MTP draft contexts.
2. **Fused Quantized Sparse Indexer + GPU-Resident Incremental Tables (`fusion.cu`, `lightning-indexer.cu`, `llama-memory-hybrid-idx.cpp`):** Fuses quantized `GET_ROWS` into `lightning_indexer` (eliminating `1.28–2.56 GiB/tok` of intermediate F32 traffic) and keeps QSA tables resident on GPU (`~11–18 MiB` at 1M, incremental append for `n_tokens <= 8`, `0 / 0` graph reallocations, `+24.4%` at 512K / `+15.0%` at 1M).
3. **Zero-Spill Vector Attention (`fattn-vec-quant.cuh`):** Single-word on-demand `Chiral-35` unpacking + `unroll=4` reduced `flash_attn_ext_vec<256, chiral_35>` from `255 regs + 24–64 B stack spill` to **`96 regs / 0 spill`** (`sm_89`) and **`99–105 regs / 0 spill`** (`sm_120a`), lifting 4090 short-context `chiral_35` KV decode by **`+11.2%`**.
4. **Multi-GPU Device Policy Table (`chiral-35-tuning.cuh`):** Structural wins apply across all `Ampere+` GPUs; SM/cache-sensitive knobs are selected via `(cc, nsm)` with calibrated entries for Ada (4090) & Blackwell (5090) and safe defaults for unmeasured GPUs.

<details>
<summary><b>Runtime Environment Overrides</b></summary>

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GGML_CUDA_CHIRAL_OPT_DISABLE` | `0` / `1` | `0` | Disable Chiral-35 device-specific MoE tuning |
| `GGML_CUDA_CHIRAL_GATE_2ROW` | `0` / `1` | `1` (Ada/Blackwell), `0` (other Ampere+) | Override 2-row MMVQ scheduling on `K=2048` gate/up projections |
| `GGML_CUDA_CHIRAL_J_SLACK` | `0..50` | `0` | Override MMQ `J`-tile slack percentage |
| `LLAMA_ATTN_ROT_DISABLE` | `0` / `1` | `0` | Disable built-in orthogonal FWHT rotation on K & V |
| `LLAMA_ATTN_ROT_V_DISABLE` | `0` / `1` | `0` | Disable orthogonal FWHT rotation on V-cache only |

</details>

---

## Benchmarks

### 1. Single RTX 4090 (24 GB, `sm_89`) — Full 1M + MTP & Short-Context Throughput

**Full 1M (`1,048,576`) Context + Native MTP (`d=2`), `-ctk/-ctv/-ctkd/-ctvd chiral_35`:**

| Context Length | Needle | Prefill (tok/s) | Decode (tok/s) | Gain | MTP Accept Rate | Graph Reallocs | Net Peak VRAM |
|---|:---:|---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | +16.3% | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | +3.9% | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | +24.4% | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | **+15.0%** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

- `f16` KV (`-c 16384 -b 2048 -ub 512`, `no_mtp`): `pp512` **`3,100.7 t/s`**, `pp2048` **`5,249.6 t/s`**, `pp8192` **`6,760.2 t/s`**, `tg2048` **`161.4 t/s`**, `graph reallocs = 0 / 0`.
- `chiral_35` vs `q8_0` KV (`2K`): real Chinese+Python coding **`160.0` vs `163.6 t/s`** (`no_mtp`, `-2.2%`), **`192.6` vs `199.3 t/s`** (`MTP d=2`, `-3.4%`); WikiText **`231.3 / 235.3 t/s`** (`MTP d=2 / d=3`) vs `237.1 / 233.2 t/s`.
- `Chiral-KV-3.5` PPL: 2K 10-chunk `chiral_35` **`5.9413`** (FWHT off: `5.9315`) beats `q4_0` (`5.9525`) and matches `q8_0` (`5.9426`) / `f16` (`5.9364`); 32K slices all lie within `6.930–6.940` (`±0.098` SE).

### 2. Single RTX 5090 (32 GB, `sm_120`) — `Chiral-4.5` vs. `Q4_K` / `Q4_K_M`

| Model | Size (GiB / BPW) | WT2 10c PPL | WT2 Full (145c) PPL | Decode (tok/s) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| **`Chiral-4.5 M`** *(21× `Q6_K`, 100c imatrix)* | **20.42 (4.88)** | 5.8484 | **6.6718** | **202.6** *(256K server)* | **24,453 MiB** *(256K ctx)* |
| **`Chiral-4.5`** *(pure experts, 100c imatrix)* | **19.07 (4.56)** | **5.8367** | **6.6723** | **211.3** *(4K CLI)* | **19,765 MiB** *(4K CLI)* |
| `Q4_K_M` *(100c same-imatrix / 20c wiki)* | 20.49 (4.90) | 5.8781 / 5.8421 | 6.6738 / 6.6635 | 218.5 *(4K CLI)* | 21,093 MiB *(4K CLI)* |
| `experts-Q4_K` *(same-byte control)* | 19.07 (4.56) | 5.8455 | 6.6732 | 223.3 *(4K CLI)* | 19,765 MiB *(4K CLI)* |
| `Chiral-3.5` *(Release, 100c imatrix)* | 15.22 (3.64) | 5.9144 | 6.7184 | 216.9 *(4K CLI)* | 15,925 MiB *(4K CLI)* |
| `IQ3_S` *(Fair, 430 protected, 100c imatrix)* | 14.98 (3.58) | 6.0546 | 6.8997 | 193.1 *(256K server)* | 19,050 MiB *(256K ctx)* |

### 3. `Qwen4-35B-A3B` Internal 8-Task Coding & Agent Suite

Tasks **A–D**: 4 repository & engineering code reviews, **E**: Python codebase overfit & boundary audit, **F–G**: 2 cross-file C++ GPU-simulator bugfixes, **H**: 12 MB long-context retrieval & synthesis (100 pts each):

| Precision | Size (GiB) | A | B | C | D | E | F | G | H | Total (/ 800) | 24 GB GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 | **37.0** | 48.3 | 56.0 | **62.0** | 55.0 | **85.0** | 2.5 | 89.7 | **435.5** | ✗ |
| `Q8_0` | 35.60 | 34.0 | 50.3 | 50.7 | 58.3 | 55.0 | **85.0** | 2.5 | **91.0** | **426.8** | ✗ |
| **`Chiral-4.5 M`** | **20.42** | 33.0 | **60.0** | 47.0 | 55.7 | **60.0** | 7.5 | 2.5 | 89.0 | **354.7** | △ (`~128K`) |
| **`Chiral-3.5` (Fair)** | **15.22** | 33.7 | 40.0 | 49.7 | 55.3 | **60.0** | 15.0 | 2.5 | 86.3 | **342.5** | ✓ (`1M+MTP`) |
| **`Chiral-3.5` (Release)** | **15.22** | 31.3 | 43.7 | **57.3** | 54.3 | **60.0** | 0.0 | 2.5 | 90.7 | **339.8** | ✓ (`1M+MTP`) |
| `Q4_K_M` | 20.49 | 33.7 | 51.7 | 46.7 | 49.3 | **60.0** | 15.0 | 2.5 | 78.3 | 337.2 | △ (`~128K`) |
| `IQ3_S` (Fair) | 14.98 | 34.3 | 29.0 | 41.7 | 56.3 | 55.0 | 0.0 | 2.5 | 83.3 | 302.2 | ✓ |

<sub>`✓` fits comfortably (`1M+MTP` verified for `Chiral-3.5`), `△` short/mid context only, `✗` exceeds 24 GB VRAM. `Chiral-3.5`, `Chiral-4.5 M`, and `IQ3_S (Fair)` use the identical 100-chunk multi-domain imatrix and identical protected non-expert tensors (default unprotected `IQ3_S` at `14.75 GiB` scored `268.2 / 800`).</sub>

### 4. Single RTX 5090 (32 GB, `sm_120`) — Dense Hybrid Model (`Qwen3.8-27B`, `v1.2.0` Kernels)

Apples-to-apples 100-chunk multi-domain imatrix across all quantized formats (`llama-perplexity -c 2048 -b 512 -ub 512 -fa on`, `llama-bench -p 512,2048 -n 128 -fa 1 -ngl 99 -r 3`), with `v1.2.0` 32-bit warp-coalesced MMQ tile loaders and `VDR=8` MMVQ decode:

| Model | File Size (GiB) | WT2 Full (145c) PPL | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Consumer GPU Fit (`Chiral-KV-3.5`) |
|---|---:|---:|---:|---:|---:|---|
| `Q8_0` *(single-5090 anchor)* | 27.05 | `6.3541 ± 0.0406` | 4,777.7 | — | 56.16 | 32 GB |
| **`Chiral-4.5 M`** *(builtin)* | **15.67** | **`6.3149 ± 0.0400`** | **4,277.0** | 4,083.3 | **87.93** | **24 GB** (`15.46 GiB` @ 32K) |
| **`Chiral-4.5`** *(compact)* | **14.65** | `6.3422 ± 0.0403` | **4,318.3** | **4,479.9** | **93.89** | **24 GB** |
| `Q4_K_M` *(same imatrix)* | 15.66 | `6.2980 ± 0.0399` | 4,378.2 | — | 88.64 | 24 GB |
| **`Chiral-3.5`** *(Fair)* | **12.10** | `6.5593 ± 0.0425` | **4,568.0** | **4,569.1** | **107.32** | **16 GB** (`13.52 GiB` @ 128K) |
| `IQ3_S` *(same imatrix)* | 11.74 | `6.5500 ± 0.0410` | 4,458.8 | — | 101.57 | 16 GB |

- **Dense & MoE Speedup (`v1.2.0`):** Compared to `v1.1.0`, `Chiral-3.5` dense prefill jumps **`+60.5%`** (`2,847 → 4,569 tok/s`) and decode **`+10.9%`** (`96.8 → 107.3 tok/s`, beating `IQ3_S` on both prefill and decode); `Chiral-4.5` dense prefill jumps **`+56.2%`** (`2,868 → 4,480 tok/s`) and decode **`+7.1%`** (`87.6 → 93.9 tok/s`, beating `Q4_K_M` on both). On MoE `Qwen4-35B-A3B`, `Chiral-3.5` prompt speed also improves **`+17%–23%`** (`2,624 → 3,076–3,231 tok/s`) with `+1%–2%` decode gain.

---

## Testing & Verification

```bash
cmake --build build --target test-quantize-fns test-chiral-45-m test-chiral-cuda test-chiral-45-cuda test-chiral-kv test-chiral-qsa -j

./build/bin/test-quantize-fns -v
./build/bin/test-chiral-45-m
GGML_CUDA_CHIRAL_REQUIRE_FUSION=1 ./build/bin/test-chiral-cuda
./build/bin/test-chiral-45-cuda
./build/bin/test-chiral-kv
./build/bin/test-chiral-qsa

# Offline refinement test (requires -DLLAMA_CHIRAL_OFFLINE=ON build)
./build-offline/bin/test-chiral-offline ./build-offline/bin/llama-quantize
```

---

## Upstream `llama.cpp` & License

- Built on upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`b13710`, `5090ef2`). Original upstream README and third-party acknowledgements are preserved in [docs/llama-cpp-upstream.md](docs/llama-cpp-upstream.md).
- Licensed under the [MIT License](LICENSE).

## Citation

```bibtex
@article{he2026chiral,
  title         = {Chiral: A 3.5-Bit Mirrored-Coset Format and Microarchitecture for Low-Bit LLM Inference},
  author        = {He, Yunxiang and Chen, Quanyu and Lou, Xin},
  journal       = {arXiv preprint arXiv:2612.42837},
  year          = {2026},
  eprint        = {2612.42837},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.42837},
  note          = {Equal contribution: Yunxiang He and Quanyu Chen; corresponding author: Xin Lou (ShanghaiTech University)}
}
```
