#pragma once

#include "common.cuh"

static __device__ __forceinline__ float chiral_35_scale(int code) {
    const float normal = __uint_as_float((code + (127 - 15)*8) << 20);
    const float small = code * 0x1p-17f;
    return code < 8 ? small : (code < 248 ? normal : 0.0f);
}

static __device__ __forceinline__ int chiral_35_lookup(uint32_t lo, uint32_t hi, uint32_t bits) {
    // Spread four 3-bit indices into the low bits of four PRMT selectors.
    const uint32_t t = (bits & 0x003fu) | ((bits & 0x0fc0u) << 2);
    const uint32_t sel = (t & 0x0707u) | ((t & 0x3838u) << 1);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    const uint64_t lut = lo | (uint64_t(hi) << 32);
    uint32_t result = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        result |= ((lut >> (8*((sel >> (4*j)) & 7))) & 255) << (8*j);
    }
    return result;
#else
    return __byte_perm(lo, hi, sel);
#endif
}

static __device__ __forceinline__ int2 chiral_35_decode(uint32_t hdr, uint32_t payload, int g, int & scale) {
    scale = hdr & 255;
    const int h = (hdr >> (8 + 2*g)) & 3;
    const bool mirror = h >= 2;
    const bool odd = (h & 1) ^ mirror;
    const bool zero = (scale & 3) == 0;
    const uint32_t lo = zero ? (odd ? 0xfffcf6e6 : 0xfdf6eee1) : (odd ? 0xfdf7f1e6 : 0xfcf6efe1);
    const uint32_t hi = zero ? (odd ? 0x10070200 : 0x170d0600) : (odd ? 0x160d0702 : 0x130c0601);

    const uint32_t bits = payload ^ (mirror ? 0xffffff : 0);
    const int a = chiral_35_lookup(lo, hi, bits);
    const int c = chiral_35_lookup(lo, hi, bits >> 12);
    return make_int2(mirror ? __vsub4(0, a) : a, mirror ? __vsub4(0, c) : c);
}

// A pair of groups occupies six bytes. Both four-byte windows stay inside the pair.
static __device__ __forceinline__ int2 chiral_35_unpack_aligned(const block_chiral_35 & b, int g, int & scale) {
    const uint32_t hdr = *reinterpret_cast<const uint16_t *>(&b);
    const uint16_t * q = reinterpret_cast<const uint16_t *>(b.qs) + (3*g)/2;
    const uint32_t payload = (q[0] | (uint32_t(q[1]) << 16)) >> (8*(g & 1));
    return chiral_35_decode(hdr, payload, g, scale);
}

static __device__ __forceinline__ int2 chiral_35_unpack(const block_chiral_35 & b, int g, int & scale) {
    // For odd view offsets the aligned header starts at sel and includes qs[0].
    const uint8_t * base = reinterpret_cast<const uint8_t *>(&b);
    const int offset = uintptr_t(base) & 1;
    uint32_t hdr = *reinterpret_cast<const uint16_t *>(base + offset);
    if (offset) {
        hdr = (hdr << 8) | base[0];
    }

    // Read exactly three bytes, including for the last group at bytes 11..13.
    const uint8_t * q = b.qs + 3*g;
    const int parity = uintptr_t(q) & 1;
    const uint32_t pair = *reinterpret_cast<const uint16_t *>(q + parity);
    const uint32_t tail = q[2 - 2*parity];
    const uint32_t payload = parity ? (pair << 8) | tail : pair | (tail << 16);
    return chiral_35_decode(hdr, payload, g, scale);
}
