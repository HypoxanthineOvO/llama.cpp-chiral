#pragma once

#include "chiral-35.cuh"

static __device__ __forceinline__ int chiral_35_scale_code(float d) {
    if (d < 0x1p-14f) {
        return max(1, __float2int_rn(d * 0x1p17f));
    }
    const uint32_t bits = __float_as_uint(d);
    const int rounded = (bits + 0x7ffff + ((bits >> 20) & 1)) >> 20;
    // Scale 208 is 2048. The next scale times 31 exceeds FP16 range.
    return min(208, rounded - (127 - 15)*8);
}

struct chiral_35_choice {
    float error;
    int selector;
    int index;
    int code;
};

static __device__ __forceinline__ chiral_35_choice chiral_35_candidate(float x, int code, float peak) {
    const float d = chiral_35_scale(code);
    const float normalized = __fmul_rn(x, __fdiv_rn(1.0f, d));
    chiral_35_choice best = {INFINITY, 0, 0, code};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        // Decode indices 0..7 in order to use the same frozen tables as the reader.
        int scale;
        const int2 levels = chiral_35_decode(code | (h << 8), 0xfac688, 0, scale);
        auto level = [&](int i) { return int(int8_t(__byte_perm(levels.x, levels.y, i))); };
        int idx = 0;
#pragma unroll
        for (int step = 4; step; step >>= 1) {
            const int mid = idx + step;
            idx += x > (level(mid - 1) + level(mid)) * (0.5f*d) ? step : 0;
        }
        const float r = normalized - level(idx);
        float error = __fmul_rn(r, r);
#pragma unroll
        for (int step = 1; step < 8; step *= 2) {
            error = __fadd_rn(error, __shfl_xor_sync(0xffffffff, error, step));
        }
        if (error < best.error) {
            best = {error, h, idx, code};
        }
    }
    best.error += __shfl_xor_sync(0xffffffff, best.error, 8);
    best.error += __shfl_xor_sync(0xffffffff, best.error, 16);
    const float ratio = __fdiv_rn(d, fmaxf(0x1p-17f, peak));
    best.error *= ratio*ratio;
    return best;
}

static __device__ __forceinline__ void quantize_row_chiral_35_cuda(float x, uint8_t * dst) {
    const int lane = threadIdx.x % 32;
    // Compare magnitudes as bits to preserve subnormals with CUDA fast math.
    uint32_t magnitude = __float_as_uint(x) & 0x7fffffff;
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        magnitude = max(magnitude, __shfl_xor_sync(0xffffffff, magnitude, step));
    }
    if (magnitude >= 0x7f800000 || magnitude == 0) {
        if (lane < sizeof(block_chiral_35)) {
            dst[lane] = 0;
        }
        return;
    }

    // Clip only outside the online range so both candidates score the same input.
    const float peak = fminf(__uint_as_float(magnitude), 63488.0f);
    x = fminf(63488.0f, fmaxf(-63488.0f, x));
    const int a = chiral_35_scale_code(__fdiv_rn(peak, 31.0f));
    const int b = chiral_35_scale_code(__fdiv_rn(peak, 26.0f));
    chiral_35_choice best = chiral_35_candidate(x, a, peak);
    if (a != b) {
        const auto alt = chiral_35_candidate(x, b, peak);
        if (alt.error < best.error) {
            best = alt;
        }
    }

    int bits = best.index << (3*(lane%8));
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
        bits |= __shfl_xor_sync(0xffffffff, bits, step);
    }
    int sel = best.selector << (2*(lane/8));
    sel |= __shfl_xor_sync(0xffffffff, sel, 8);
    sel |= __shfl_xor_sync(0xffffffff, sel, 16);
    if (lane == 0) {
        dst[0] = best.code;
        dst[1] = sel;
    }
    if (lane%8 < 3) {
        dst[2 + 3*(lane/8) + lane%8] = bits >> (8*(lane%8));
    }
}

struct chiral_35_layout {
    int64_t n0, n1, n2;
    size_t s1, s2, s3;

    explicit chiral_35_layout(const ggml_tensor * t) :
        n0(t->ne[0]/32), n1(t->ne[1]), n2(t->ne[2]), s1(t->nb[1]), s2(t->nb[2]), s3(t->nb[3]) {}

    __device__ size_t offset(int64_t block, size_t block_size) const {
        const int64_t row = block/n0;
        return block%n0*block_size + row%n1*s1 + row/n1%n2*s2 + row/n1/n2*s3;
    }
};
