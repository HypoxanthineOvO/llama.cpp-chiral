<div align="center">

# Chiral for llama.cpp

**面向个人消费级单卡（24 GB / 32 GB）的 Chiral 端到端推理引擎**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Upstream Base](https://img.shields.io/badge/llama.cpp-b13710-0D9488.svg)](docs/llama-cpp-upstream.md)
[![Formats](https://img.shields.io/badge/Formats-Chiral--3.5%20%7C%20Chiral--4.5%20%7C%20Chiral--KV--3.5-E11D48.svg)](#格式与系统优化)
[![CUDA](https://img.shields.io/badge/CUDA-Ampere%20%7C%20Ada%20%7C%20Blackwell-475569.svg)](#快速上手)
[![arXiv](https://img.shields.io/badge/arXiv-2612.42837-B31B1B.svg)](https://arxiv.org/abs/2612.42837)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-预量化权重-F59E0B.svg)](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)

[English](README.md) · **简体中文** · [快速上手](#快速上手) · [单卡推荐配置](#单卡推荐配置) · [系统优化](#格式与系统优化) · [实测基准](#实测基准) · [引用](#引用)

</div>

> **想先看 Chiral 格式原理、字节规范与独立参考实现？** 请访问主仓库 **[Chiral](https://github.com/HypoxanthineOvO/Chiral)**（包含无依赖 C/Python 参考编解码器与算法文档）。本仓库（`llama.cpp-chiral`）是配套的**消费级单卡推理引擎**，基于 [llama.cpp](docs/llama-cpp-upstream.md) 实现。

<p align="center">
  <img src="docs/chiral/assets/chiral_overview.png" alt="Chiral Qwen4-35B-A3B 能力对比、1M+MTP 吞吐与 RTX 4090 显存账本" width="100%">
</p>

## 关于本推理引擎

**Chiral** 在镜像陪集对称约束（`h_mirror = -rev(h)`）下解析求解信息熵最高、失真最小的离散数值集合，在 3.5–4.5 bit 位宽下实现媲美常规 4-bit 的真实能力，并在 GPU 寄存器内完全无分支解包（`PRMT + __dp4a`）。

**`llama.cpp-chiral`** 是我们专门面向**个人消费级单卡部署**打造的端到端推理仓库，用来把 **`Qwen4-35B-A3B`** 这类新一代开源大模型在单张 24 GB / 32 GB 显卡上跑出主力级体验，同时作为后续数学驱动低比特格式（如 4.0-bit `Chiral v2` 与新 KV 压缩）的持续演进平台：

- **24 GB 单卡（RTX 4090 / 3090）：** `Chiral-3.5`（`15.22 GiB`）+ 无数据拟合 `Chiral-KV-3.5` + CPU mmap Engram + 原生 MTP（`d=2`），在 **`22.30 GiB`** 净峰值显存内跑通 **完整 1M（`1,048,576`）上下文 + MTP**（4 档大海捞针全命中、`0 OOM`、`0` 图重分配），短上下文代码生成 **`192.6 tok/s`**、512K **`98.3 tok/s`**、1M **`58.9 tok/s`**；内部 8 项代码与 Agent 评测总分 **`342.5 / 800`**（公平版）/ **`339.8 / 800`**（精炼版），领先同配方 `IQ3_S 公平版`（`302.2`）**+37.6 至 +40.3 分**，且略高于 `Q4_K_M`（`337.2`）并省下 **`5.27 GiB`**。
- **32 GB 单卡（RTX 5090）：** `Chiral-4.5 M`（`20.42 GiB`，对齐 `Q4_K_M` 21 层 `Q6_K` 且小 `68 MiB`）拿到 **`354.7 / 800`**（领先 `Q4_K_M` **+17.5 分**，4 项代码审查 `195.7 / 400`），同 imatrix 下 WT2 PPL 优于 `Q4_K_M`（`6.6718` vs `6.6738`），256K 服务端均速 **`202.6 tok/s`**；轻装版 `Chiral-4.5`（`19.07 GiB`，`6.6723`）再省 `1.42 GiB`、4K 生成 **`211.3 tok/s`**。
- **公平版与精炼版解耦：** 默认 `llama-quantize ... CHIRAL_35 / CHIRAL_45 / CHIRAL_45_M` 保持标准 imatrix 公平基线；可选的零推理开销离线精炼管线（`--chiral-gram-only` + `--chiral-refine`）隔离在 `-DLLAMA_CHIRAL_OFFLINE=ON` 后，成品字节数、显存与推理速度完全不变。

**现成预量化 GGUF 权重（Hugging Face）：**
- **MoE（24 GB / 32 GB 单卡）：** [`Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen4-35B-A3B-Chiral-GGUF)（`Chiral-3.5` 公平版/精炼版 `15.22 GiB`、`Chiral-4.5 M` `20.42 GiB` 与多域 imatrix）
- **Dense（16 GB / 24 GB 单卡）：** [`Hypoxanthine/Qwen3.8-27B-Chiral-GGUF`](https://huggingface.co/Hypoxanthine/Qwen3.8-27B-Chiral-GGUF)（`Chiral-3.5` `12.10 GiB`、`Chiral-4.5` `14.65 GiB`、`Chiral-4.5 M` `15.67 GiB` 与多域 imatrix）

---

## 单卡推荐配置

以 `Qwen4-35B-A3B`（搭配 CPU mmap 懒加载 `engram-Q8_0.gguf`）为例：

| 显存档位 | 推荐权重 | KV 缓存 | 上下文与 MTP | 净峰值显存 | 实测生成速度 |
|---|---|---|---|---:|---|
| **24 GB**（RTX 4090 / 3090） | `Chiral-3.5`（`15.22 GiB`） | `chiral_35`（无数据拟合） | **完整 1M + MTP（`d=2`）** | **`22.30 GiB`** | `192.6 t/s` (2K) · `157.1 t/s` (32K) · `98.3 t/s` (512K) · `58.9 t/s` (1M) |
| **24 GB**（RTX 4090 短/中上下文） | `Chiral-3.5`（`15.22 GiB`） | `q8_0` 或 `chiral_35` | `32K–128K` + MTP（`d=2`） | `~17–20 GiB` | `192.6–199.3 t/s`（代码）· `231–237 t/s`（Wiki） |
| **32 GB**（RTX 5090） | `Chiral-4.5 M`（`20.42 GiB`）/ `Chiral-4.5`（`19.07 GiB`） | `q8_0` 或 `chiral_35` | `256K–1M` + MTP | `23.88 GiB` (256K `q8_0`) / `19.30 GiB` (4K) | `202.6 t/s`（`Chiral-4.5 M`, 256K 均速）· `211.3 t/s`（`Chiral-4.5`, 4K） |

---

## 快速上手

### 1. 预编译发布包或从源码编译（CUDA）

[GitHub Releases](https://github.com/HypoxanthineOvO/llama.cpp-chiral/releases) 提供 Linux `x86_64` CUDA（`-cuda-cu12`）与 CPU（`-cpu`）预编译压缩包（附 `BUILD_INFO.txt` 与 `SHA256SUMS.txt`），内置全部 `llama.cpp` 与 `ggml` 动态库并写入 `$ORIGIN` RPATH（无需为这些库设置 `LD_LIBRARY_PATH`）。默认 CUDA 压缩包**不打包** NVIDIA 专有运行时库，运行前需主机已安装 NVIDIA 显卡驱动（`libcuda.so.1`）以及匹配的 **CUDA 12 用户态运行时**（`libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`，可通过 CUDA Toolkit 12.x、系统包或 `pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12` 提供）。如需本地打包（或加 `--bundle-cuda-runtime` 生成包含 NVIDIA 可再分发运行时库的离线包）：

```bash
bash tools/chiral/package-release.sh --mode cuda --cuda-arch "80;86;89;90;120"
# 可选离线 CUDA 包（额外打包约 450-600 MB NVIDIA 专有运行时库）：
bash tools/chiral/package-release.sh --mode cuda --cuda-arch "80;86;89;90;120" --bundle-cuda-runtime
# 或纯 CPU：
bash tools/chiral/package-release.sh --mode cpu
```

> **注意：** 手动用 CMake 编译时，`chiral_35-chiral_35` 不在默认的 `GGML_CUDA_FA_QUANTS` 列表里，务必显式传入以启用零整层 F16 副本的原生量化 FlashAttention 内核。

```bash
git clone https://github.com/HypoxanthineOvO/llama.cpp-chiral.git
cd llama.cpp-chiral

# 按显卡架构设置 CMAKE_CUDA_ARCHITECTURES（例：4090 为 89，5090 为 120，3090 为 86）
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-server llama-cli llama-quantize llama-imatrix llama-perplexity -j
```

如需同时编译零推理开销离线精炼工具（`--chiral-gram-only` 和 `--chiral-refine`，需要 BLAS/OpenBLAS 与 OpenMP）：

```bash
cmake -B build-offline \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;chiral_35-chiral_35" \
  -DLLAMA_CHIRAL_OFFLINE=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-offline --target llama-quantize llama-imatrix test-chiral-offline -j
```

### 2. 量化模型

**公平基线版（标准 `llama-imatrix` + `llama-quantize`）：**

```bash
# 1) 采集多域重要性矩阵
./build/bin/llama-imatrix \
  -m Qwen4-35B-A3B-no-ple-bf16.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -f calib_multidomain.txt -c 2048 --chunks 100 -ngl 99 \
  -o Qwen4-35B-A3B-multidomain.imatrix

# 2) 量化为 Chiral-3.5（15.22 GiB，24 GB 档）、Chiral-4.5 M（20.42 GiB，32 GB 档，按层数比例自动将关键层提升至 Q6_K）或轻装 Chiral-4.5（19.07 GiB）
./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_35-fair.gguf CHIRAL_35

./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_45_M.gguf CHIRAL_45_M

./build/bin/llama-quantize --imatrix Qwen4-35B-A3B-multidomain.imatrix \
  Qwen4-35B-A3B-no-ple-bf16.gguf Qwen4-35B-A3B-CHIRAL_45-fair.gguf CHIRAL_45
```

**可选精炼版（零推理开销，体积与速度完全不变）：**

```bash
# 1) 采集混合二阶激活 Gram 矩阵（需 -DLLAMA_CHIRAL_OFFLINE=ON 构建）
./build-offline/bin/llama-imatrix --chiral-gram-only hybrid Qwen4-35B-A3B-hybrid.cgram \
  -m Qwen4-35B-A3B-no-ple-bf16.gguf \
  --ple Qwen4-35B-A3B-engram-Q8_0.gguf --load-mode mmap --lazy-mode on \
  -f calib_multidomain.txt -c 2048 --chunks 100 -ngl 99

# 2) 在 CPU 上执行离线精炼（分块 GPTQ + 32 维 CDQuant + pow2 缩放）
./build-offline/bin/llama-quantize --chiral-refine \
  --source Qwen4-35B-A3B-no-ple-bf16.gguf \
  --template Qwen4-35B-A3B-CHIRAL_35-fair.gguf \
  --gram Qwen4-35B-A3B-hybrid.cgram \
  --mode hybrid --smooth pow2 --threads 32 \
  --out Qwen4-35B-A3B-CHIRAL_35-release.gguf
```

### 3. 启动 `Qwen4-35B-A3B` 服务

**24 GB RTX 4090 — 满血 1M（`1,048,576`）上下文 + 原生 MTP（`d=2`）：**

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

**32 GB RTX 5090 — 高精度 `Chiral-4.5 M`（256K `q8_0` KV；若需 1M 可切 `-ctk/-ctv chiral_35`）：**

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

## 格式与系统优化

| 格式 | GGML 类型名 | 块大小 | 字节/块 | 标称位宽 | CUDA 解包路径 | 用途 |
|---|---|---:|---:|---:|---|---|
| **Chiral-3.5** (`MC35_Z0`) | `chiral_35` | 32 | 14 B | **3.50 bpw** | 无分支 `2-PRMT + __dp4a` | 权重（CPU AVX2 + CUDA MMVQ/MMQ/融合 SwiGLU） |
| **Chiral-4.5** (`MC45_4x1`) | `chiral_45` | 32 | 18 B | **4.50 bpw** | 无分支 `3-PRMT + __dp4a` | 权重（CPU AVX2 + CUDA MMVQ/MMQ/融合 SwiGLU） |
| **Chiral-KV-3.5** | `chiral_35` | 32 | 14 B | **3.50 bpw** | 零溢出 `fattn-vec` 与分块解包 `fattn-mma-f16` | 无数据拟合 K/V 与 QSA 索引缓存 |

本引擎实现的四项核心系统优化：

1. **零整层 F16 副本的原生量化 MMA FlashAttention（`fattn-mma-f16.cuh`）：** 在共享内存分块内边读边解 `q4_0 / q8_0 / chiral_35` 的 K/V（覆盖普通注意力与 QSA 索引注意力，`D=128/256`），彻底消掉 1M 下约 `2 GiB` 的整层 F16 临时副本，主上下文与 MTP 草稿共享单一 `733 MiB` 计算缓冲。
2. **融合量化稀疏索引器 + 显存常驻增量表（`fusion.cu`、`lightning-indexer.cu`、`llama-memory-hybrid-idx.cpp`）：** 把量化 `GET_ROWS` 直接融进 `lightning_indexer`（消掉单步 `1.28–2.56 GiB` 的 F32 中间读写），QSA 索引表常驻显存增量追加（1M 总占 `11–18 MiB`，`n_tokens <= 8`，图重分配 `0 / 0`，512K / 1M 解码提速 **`+24.4%` / `+15.0%`**）。
3. **消除 `fattn-vec` 栈溢出（`fattn-vec-quant.cuh`）：** 单字按需解包 + `unroll=4` 将 `flash_attn_ext_vec<256, chiral_35>` 从 `255 寄存器 + 24–64 B 栈溢出` 压到 **`96 寄存器 / 0 溢出`**（RTX 4090）与 **`99–105 寄存器 / 0 溢出`**（RTX 5090），4090 短上下文 `chiral_35` KV 解码提速 **`+11.2%`**。
4. **跨卡 `(cc, nsm)` 设备策略表（`chiral-35-tuning.cuh`）：** 结构性优化对所有 `Ampere+` 通用；依赖 SM/缓存特性的超参按 `(cc, nsm)` 分发（Ada/Blackwell 实测标定，未实测卡走保守默认）。

<details>
<summary><b>运行时环境变量说明</b></summary>

| 环境变量 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `GGML_CUDA_CHIRAL_OPT_DISABLE` | `0` / `1` | `0` | 设为 `1` 关闭 Chiral-35 设备级 MoE 调优 |
| `GGML_CUDA_CHIRAL_GATE_2ROW` | `0` / `1` | Ada/Blackwell 为 `1`，其余 Ampere+ 为 `0` | 覆盖 `K=2048` gate/up 投影的双行 MMVQ 调度开关 |
| `GGML_CUDA_CHIRAL_J_SLACK` | `0..50` | `0` | 覆盖 MMQ `J` 维度分块松弛比例 |
| `LLAMA_ATTN_ROT_DISABLE` | `0` / `1` | `0` | 关闭内置正交 FWHT 旋转（K 与 V） |
| `LLAMA_ATTN_ROT_V_DISABLE` | `0` / `1` | `0` | 仅关闭 V 缓存的正交 FWHT 旋转 |

</details>

---

## 实测基准

### 1. 单卡 RTX 4090（24 GB，`sm_89`）1M + MTP 与短上下文速度

**完整 1M（`1,048,576`）上下文 + 原生 MTP（`d=2`），`-ctk/-ctv/-ctkd/-ctvd chiral_35`：**

| 上下文长度 | 大海捞针 | Prefill (tok/s) | Decode (tok/s) | 提升 | MTP 接收率 | 图重分配 | 净峰值显存 |
|---|:---:|---:|---:|---:|---:|:---:|---:|
| **32K** (32,764) | ✓ | 2,698.6 | **157.1** | +16.3% | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **128K** (131,068) | ✓ | 2,525.9 | **134.8** | +3.9% | 82.6% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **512K** (524,284) | ✓ | 1,761.7 | **98.3** | +24.4% | 79.2% (`2.58`) | `0 / 0` | `22.29 GiB` |
| **1M** (1,039,996) | **✓** | **1,106.4** | **58.9** | **+15.0%** | 57.1% (`2.14`) | **`0 / 0`** | **`22.30 GiB`** |

- `f16` KV（`-c 16384 -b 2048 -ub 512`, `no_mtp`）：`pp512` **`3,100.7 t/s`**、`pp2048` **`5,249.6 t/s`**、`pp8192` **`6,760.2 t/s`**、`tg2048` **`161.4 t/s`**，图重分配 `0 / 0`。
- `chiral_35` vs `q8_0` KV（2K）：中文+Python 编程 **`160.0` vs `163.6 t/s`**（`no_mtp`, `-2.2%`），**`192.6` vs `199.3 t/s`**（`MTP d=2`, `-3.4%`）；Wiki `MTP d=2 / d=3` 为 **`231.3 / 235.3 t/s`** vs `237.1 / 233.2 t/s`。
- `Chiral-KV-3.5` PPL：2K 10-chunk `chiral_35` **`5.9413`**（关闭 FWHT `5.9315`）优于 `q4_0`（`5.9525`），与 `q8_0`（`5.9426`）和 `f16`（`5.9364`）持平；32K 长切片各档均在 `6.930–6.940`（`±0.098` SE）内。

### 2. 单卡 RTX 5090（32 GB，`sm_120`）`Chiral-4.5` 对照

| 模型 | 体积 (GiB / BPW) | WT2 10c PPL | WT2 全量 (145c) PPL | Decode (tok/s) | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| **`Chiral-4.5 M`**（21 层 `Q6_K`, 100c imatrix） | **20.42 (4.88)** | 5.8484 | **6.6718** | **202.6**（256K 服务端） | **24,453 MiB**（256K） |
| **`Chiral-4.5`**（纯专家, 100c imatrix） | **19.07 (4.56)** | **5.8367** | **6.6723** | **211.3**（4K CLI） | **19,765 MiB**（4K CLI） |
| `Q4_K_M`（100c 同 imatrix / 20c Wiki） | 20.49 (4.90) | 5.8781 / 5.8421 | 6.6738 / 6.6635 | 218.5（4K CLI） | 21,093 MiB（4K CLI） |
| `experts-Q4_K`（同字节对照） | 19.07 (4.56) | 5.8455 | 6.6732 | 223.3（4K CLI） | 19,765 MiB（4K CLI） |
| `Chiral-3.5`（精炼版, 100c imatrix） | 15.22 (3.64) | 5.9144 | 6.7184 | 216.9（4K CLI） | 15,925 MiB（4K CLI） |
| `IQ3_S`（公平版, 430 保护, 100c imatrix） | 14.98 (3.58) | 6.0546 | 6.8997 | 193.1（256K 服务端） | 19,050 MiB（256K） |

### 3. `Qwen4-35B-A3B` 内部 8 项代码与 Agent 评测集

**A–D**：4 项代码仓库与工程审查，**E**：Python 代码核查与只读边界遵守，**F–G**：2 项跨文件 C++ GPU 模拟器排障，**H**：12 MB 长篇设定检索与整理（每题满分 100）：

| 精度档位 | 体积 (GiB) | A | B | C | D | E | F | G | H | 总分 (/ 800) | 24 GB 单卡 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `BF16` | 66.92 | **37.0** | 48.3 | 56.0 | **62.0** | 55.0 | **85.0** | 2.5 | 89.7 | **435.5** | ✗ |
| `Q8_0` | 35.60 | 34.0 | 50.3 | 50.7 | 58.3 | 55.0 | **85.0** | 2.5 | **91.0** | **426.8** | ✗ |
| **`Chiral-4.5 M`** | **20.42** | 33.0 | **60.0** | 47.0 | 55.7 | **60.0** | 7.5 | 2.5 | 89.0 | **354.7** | △ (`~128K`) |
| **`Chiral-3.5`（公平版）** | **15.22** | 33.7 | 40.0 | 49.7 | 55.3 | **60.0** | 15.0 | 2.5 | 86.3 | **342.5** | ✓ (`1M+MTP`) |
| **`Chiral-3.5`（精炼版）** | **15.22** | 31.3 | 43.7 | **57.3** | 54.3 | **60.0** | 0.0 | 2.5 | 90.7 | **339.8** | ✓ (`1M+MTP`) |
| `Q4_K_M` | 20.49 | 33.7 | 51.7 | 46.7 | 49.3 | **60.0** | 15.0 | 2.5 | 78.3 | 337.2 | △ (`~128K`) |
| `IQ3_S`（公平版） | 14.98 | 34.3 | 29.0 | 41.7 | 56.3 | 55.0 | 0.0 | 2.5 | 83.3 | 302.2 | ✓ |

<sub>`✓` 可流畅运行（`Chiral-3.5` 已实测满血 `1M+MTP`），`△` 仅适合短/中上下文，`✗` 超出 24 GB 显存。`Chiral-3.5`、`Chiral-4.5 M` 与 `IQ3_S（公平版）` 使用完全相同的 100 块多域 imatrix 与完全一致的非专家层保护（未保护的默认 `IQ3_S` 8 题总分为 `268.2 / 800`）。</sub>

### 4. 单卡 RTX 5090（32 GB，`sm_120`）Dense 混合架构实测（`Qwen3.8-27B`，`v1.2.0` 内核）

全档位使用同一份 100 块多域 imatrix（`llama-perplexity -c 2048 -b 512 -ub 512 -fa on`，`llama-bench -p 512,2048 -n 128 -fa 1 -ngl 99 -r 3`），搭载 `v1.2.0` 全 warp 32-bit 协同加载 MMQ 与 `VDR=8` MMVQ 内核：

| 模型 | 体积 (GiB) | WT2 全量 (145c) PPL | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | 显存档位（配 `Chiral-KV-3.5`） |
|---|---:|---:|---:|---:|---:|---|
| `Q8_0`（单卡参考） | 27.05 | `6.3541 ± 0.0406` | 4,777.7 | — | 56.16 | 32 GB |
| **`Chiral-4.5 M`**（内建档位） | **15.67** | **`6.3149 ± 0.0400`** | **4,277.0** | 4,083.3 | **87.93** | **24 GB**（32K `15.46 GiB`） |
| **`Chiral-4.5`**（轻装版） | **14.65** | `6.3422 ± 0.0403` | **4,318.3** | **4,479.9** | **93.89** | **24 GB** |
| `Q4_K_M`（同 imatrix） | 15.66 | `6.2980 ± 0.0399` | 4,378.2 | — | 88.64 | 24 GB |
| **`Chiral-3.5`**（公平版） | **12.10** | `6.5593 ± 0.0425` | **4,568.0** | **4,569.1** | **107.32** | **16 GB**（128K `13.52 GiB`） |
| `IQ3_S`（同 imatrix） | 11.74 | `6.5500 ± 0.0410` | 4,458.8 | — | 101.57 | 16 GB |

- **Dense 与 MoE 双收益（`v1.2.0`）：** 相比 `v1.1.0`，`Chiral-3.5` 的 Dense prefill 提速 **`+60.5%`**（`2,847 → 4,569 tok/s`）、decode 提速 **`+10.9%`**（`96.8 → 107.3 tok/s`），双项反超 `IQ3_S`；`Chiral-4.5` 的 Dense prefill 提速 **`+56.2%`**（`2,868 → 4,480 tok/s`）、decode 提速 **`+7.1%`**（`87.6 → 93.9 tok/s`），双项反超 `Q4_K_M`。在 MoE `Qwen4-35B-A3B` 上，`Chiral-3.5` prompt 速度同步提升 **`+17%–23%`**（`2,624 → 3,076–3,231 tok/s`），decode 再涨 `+1%–2%`。

---

## 测试与验证

```bash
cmake --build build --target test-quantize-fns test-chiral-45-m test-chiral-cuda test-chiral-45-cuda test-chiral-kv test-chiral-qsa -j

./build/bin/test-quantize-fns -v
./build/bin/test-chiral-45-m
GGML_CUDA_CHIRAL_REQUIRE_FUSION=1 ./build/bin/test-chiral-cuda
./build/bin/test-chiral-45-cuda
./build/bin/test-chiral-kv
./build/bin/test-chiral-qsa

# 离线精炼测试（需 -DLLAMA_CHIRAL_OFFLINE=ON 构建）
./build-offline/bin/test-chiral-offline ./build-offline/bin/llama-quantize
```

---

## 上游与许可证

- 基于上游 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（`b13710`，`5090ef2`），原版说明与第三方致谢完整保留于 [docs/llama-cpp-upstream.md](docs/llama-cpp-upstream.md)。
- 采用 [MIT License](LICENSE)。

## 引用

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
