#pragma once

#include "common.cuh"

static __device__ __forceinline__ float chiral_45_scale(int code) {
    const float normal = __uint_as_float((code + (127 - 15)*8) << 20);
    return code < 8 ? code * 0x1p-17f : (code < 248 ? normal : 0.0f);
}

static __device__ __forceinline__ int chiral_45_decode(uint32_t bits, int h) {
    const uint32_t p = (bits & 0xffffu) ^ (h ? 0xffffu : 0u);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    uint32_t result = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t k = (p >> (4*j)) & 15;
        const uint64_t lut = k < 8 ? 0xfdf9f4efeae3dbccull : 0x2b2019130e0a0501ull;
        const uint32_t v = (lut >> (8*(k & 7))) & 255;
        result |= ((h ? 0u - v : v) & 255) << (8*j);
    }
    return result;
#else
    const uint32_t s = p & 0x7777u;
    const uint32_t a = __byte_perm(0xeae3dbccu, 0xfdf9f4efu, s);
    const uint32_t b = __byte_perm(0x0e0a0501u, 0x2b201913u, s);
    const uint32_t v = __byte_perm(a, b, 0x3210u | ((p & 0x8888u) >> 1));
    return h ? __vsub4(0u, v) : v;
#endif
}

// Pair r spans groups 2*r and 2*r+1. The block base must be even.
static __device__ __forceinline__ int2 chiral_45_unpack_aligned(const block_chiral_45 & b, int r, int & scale) {
    const uint32_t hdr = *reinterpret_cast<const uint16_t *>(&b);
    const uint16_t * q = reinterpret_cast<const uint16_t *>(b.qs + 4*r);
    scale = hdr & 255;
    const int sel = hdr >> (8 + 2*r);
    const uint32_t mask = 0u - uint32_t(scale != 0 && scale < 248);
    return make_int2(chiral_45_decode(q[0], sel & 1) & mask, chiral_45_decode(q[1], (sel >> 1) & 1) & mask);
}

// Read one group, including at odd view offsets.
static __device__ __forceinline__ int chiral_45_unpack(const block_chiral_45 & b, int g, int & scale) {
    scale = b.scale_e5m3;
    const uint8_t * q = b.qs + 2*g;
    return scale == 0 || scale >= 248 ? 0 : chiral_45_decode(q[0] | (q[1] << 8), (b.sel >> g) & 1);
}
