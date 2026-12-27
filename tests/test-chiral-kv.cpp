#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using bytes = std::vector<uint8_t>;
using floats = std::vector<float>;

static float scale(int code) {
    return code < 8 ? std::ldexp(float(code), -17) : std::ldexp(float(8 + code%8), code/8 - 18);
}

static int nearest_scale(float peak, int divisor) {
    const float d = peak/divisor;
    for (int c = 1; c < 208; ++c) {
        const float edge = 0.5f*(scale(c) + scale(c + 1));
        if (d < edge || (d == edge && c%2 == 0)) {
            return c;
        }
    }
    return 208;
}

// Use the CPU decoder to get the levels independently of the GPU lookup and bit packing.
static void encode(const float * x, uint8_t * out) {
    std::memset(out, 0, 14);
    float peak = 0;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(x[i])) {
            return;
        }
        peak = std::max(peak, std::abs(x[i]));
    }
    if (!peak) {
        return;
    }

    peak = std::min(peak, 63488.0f);
    float best = INFINITY;
    for (int divisor : {31, 26}) {
        const int code = nearest_scale(peak, divisor);
        const float d = scale(code);
        const float inv_d = 1.0f/d;
        uint8_t table[14] = {uint8_t(code), 0xe4};
        for (int i = 0; i < 32; ++i) {
            const int shift = 3*i;
            table[2 + shift/8] |= (i%8) << (shift%8);
            if (shift%8 > 5) {
                table[3 + shift/8] |= (i%8) >> (8 - shift%8);
            }
        }
        float levels[32];
        ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float(table, levels, 32);
        uint8_t block[14] = {uint8_t(code)};
        float errors[4];
        for (int g = 0; g < 4; ++g) {
            errors[g] = INFINITY;
            for (int h = 0; h < 4; ++h) {
                const float * v = levels + 8*h;
                float e[8];
                int bits = 0;
                for (int j = 0; j < 8; ++j) {
                    const float value = std::min(63488.0f, std::max(-63488.0f, x[8*g + j]));
                    int k = 0;
                    while (k < 7 && value > 0.5f*(v[k] + v[k + 1])) {
                        ++k;
                    }
                    const volatile float normalized = value*inv_d;
                    const float r = normalized - v[k]/d;
                    const volatile float square = r*r;
                    e[j] = square;
                    bits |= k << (3*j);
                }
                const float err = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
                if (err < errors[g]) {
                    errors[g] = err;
                    block[1] = (block[1] & ~(3 << (2*g))) | (h << (2*g));
                    for (int j = 0; j < 3; ++j) {
                        block[2 + 3*g + j] = bits >> (8*j);
                    }
                }
            }
        }
        const float ratio = d/std::max(scale(1), peak);
        const float total = ((errors[0] + errors[1]) + (errors[2] + errors[3]))*(ratio*ratio);
        if (total < best) {
            best = total;
            std::memcpy(out, block, 14);
        }
    }
}

static void compute(ggml_backend_t gpu, ggml_context * ctx, ggml_tensor * out) {
    GGML_ASSERT(ggml_backend_supports_op(gpu, out));
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
}

static void check_write(ggml_backend_t gpu, ggml_type type, ggml_type ids_type, size_t offset) {
    constexpr int n = 16;
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_CHIRAL_35, 256, n);
    auto * dst = ggml_view_2d(ctx.get(), storage, 128, n, 112, offset);
    auto * src = ggml_new_tensor_2d(ctx.get(), type, 128, n);
    auto * ids = ggml_new_tensor_1d(ctx.get(), ids_type, n);
    auto * out = ggml_set_rows(ctx.get(), dst, src, ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    GGML_ASSERT(buf);
    bytes ref(ggml_nbytes(storage), 0xa5), got(ref.size());
    ggml_backend_tensor_set(storage, ref.data(), 0, ref.size());
    floats x(n*128);
    std::mt19937 rng(35);
    for (size_t i = 32; i < x.size(); ++i) {
        x[i] = float(int(rng()%255) - 127)/128;
    }
    x[32] = NAN;
    x[65] = INFINITY;
    x[127] = -INFINITY;
    x[128] = std::numeric_limits<float>::max();
    x[159] = -1e36f;
    x[23*32] = 1e36f;
    x[23*32 + 8] = 4096.0f;
    x[24*32] = 65504.0f;
    for (int b = 5; b < 22; ++b) {
        std::fill_n(x.data() + 32*b, 32, 0.0f);
        x[32*b] = (b - 5 + 0.5f)*31*0x1p-17f;
    }
    std::fill_n(x.data() + 22*32, 32, std::numeric_limits<float>::denorm_min());
    if (type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> bf(x.size());
        ggml_fp32_to_bf16_row_ref(x.data(), bf.data(), x.size());
        ggml_bf16_to_fp32_row(bf.data(), x.data(), x.size());
        ggml_backend_tensor_set(src, bf.data(), 0, ggml_nbytes(src));
    } else {
        ggml_backend_tensor_set(src, x.data(), 0, ggml_nbytes(src));
    }
    for (int i = 0; i < n; ++i) {
        const int32_t row = n - 1 - i;
        if (ids_type == GGML_TYPE_I64) {
            const int64_t wide = row;
            ggml_backend_tensor_set(ids, &wide, i*sizeof(wide), sizeof(wide));
        } else {
            ggml_backend_tensor_set(ids, &row, i*sizeof(row), sizeof(row));
        }
        for (int b = 0; b < 4; ++b) {
            encode(x.data() + i*128 + b*32, ref.data() + offset + row*112 + b*14);
        }
    }
    compute(gpu, ctx.get(), out);
    ggml_backend_tensor_get(storage, got.data(), 0, got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) {
            GGML_ABORT("%s %s offset=%zu byte=%zu expected=%u got=%u", ggml_op_name(out->op), ggml_type_name(type), offset, i, ref[i], got[i]);
        }
    }
}

static void check_size(ggml_backend_t gpu, ggml_tensor * out) {
    GGML_ASSERT(ggml_backend_supports_op(gpu, out));
    auto * buft = ggml_backend_get_default_buffer_type(gpu);
    const size_t actual = ggml_backend_buft_get_alloc_size(buft, out);
    if (actual != ggml_nbytes(out)) {
        GGML_ABORT("%s D=%lld N=%lld FA allocated %zu bytes, expected %zu", ggml_type_name(out->src[1]->type),
                (long long) out->ne[0], (long long) out->src[1]->ne[1], actual, ggml_nbytes(out));
    }
}

static void check_alloc(ggml_backend_t gpu, ggml_type type, int d, int nq, bool indexed) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    for (int n : {8192, 524288, 1048576}) {
        auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, nq, 16);
        auto * k = ggml_permute(ctx.get(), ggml_new_tensor_3d(ctx.get(), type, d, 2, n), 0, 2, 1, 3);
        auto * v = ggml_permute(ctx.get(), ggml_new_tensor_3d(ctx.get(), type, d, 2, n), 0, 2, 1, 3);
        auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, indexed ? 512 : n, nq);
        auto * rows = indexed ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 512) : nullptr;
        check_size(gpu, ggml_flash_attn_ext_rows(ctx.get(), q, k, v, mask, rows, 1.0f, 0, 0));
    }
}

static bytes pack(ggml_type type, floats & values, bool reserved = false) {
    const auto * traits = ggml_get_type_traits(type);
    bytes data(ggml_row_size(type, values.size()));
    if (type == GGML_TYPE_CHIRAL_35) {
        for (size_t i = 0; i < values.size(); i += 32) {
            encode(values.data() + i, data.data() + i/32*14);
        }
        for (int i = 0; reserved && i < 8; ++i) {
            data[14*i] = 248 + i;
        }
    } else {
        traits->from_float_ref(values.data(), data.data(), values.size());
    }
    traits->to_float(data.data(), values.data(), values.size());
    return data;
}

static void compare(const char * name, const floats & actual, const floats & ref) {
    double err = 0, norm = 0;
    float max_abs = 0;
    int nonfinite = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float delta = actual[i] - ref[i];
        nonfinite += !std::isfinite(delta);
        max_abs = std::max(max_abs, std::abs(delta));
        err += delta*delta;
        norm += ref[i]*ref[i];
    }
    const double nmse = err/std::max(norm, 1e-30);
    printf(" %s max_abs=%g nmse=%g nonfinite=%d", name, max_abs, nmse, nonfinite);
    GGML_ASSERT(nonfinite == 0 && nmse <= 5e-4);
}

static void check_attention(ggml_backend_t gpu, ggml_type type, int d, int nq, int gqa, bool indexed, int n) {
    const int nh = 2;
    const int heads = gqa*nh;
    const int groups = indexed ? 3 : 1;
    const int length = indexed ? 256 : n;
    const float scale_q = 1/std::sqrt(float(d));
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, d, nq, heads, groups);
    auto * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, length, nq, 1, groups);
    auto * rows = indexed ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, length, groups) : nullptr;
    auto * k = ggml_new_tensor_3d(ctx.get(), type, d, nh, n);
    auto * v = ggml_new_tensor_3d(ctx.get(), type, d, nh, n);
    auto * kh = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, d, nh, n);
    auto * vh = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, d, nh, n);
    auto attention = [&](ggml_tensor * a, ggml_tensor * b) {
        a = ggml_permute(ctx.get(), a, 0, 2, 1, 3);
        b = ggml_permute(ctx.get(), b, 0, 2, 1, 3);
        return indexed ? ggml_flash_attn_ext_rows(ctx.get(), q, a, b, mask, rows, scale_q, 0, 0)
                       : ggml_flash_attn_ext(ctx.get(), q, a, b, mask, scale_q, 0, 0);
    };
    auto * out = attention(k, v);
    auto * old = attention(kh, vh);
    check_size(gpu, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    GGML_ASSERT(buf);
    check_size(gpu, out);
    floats query(ggml_nelements(q)), key(ggml_nelements(k)), value(key.size());
    std::mt19937 rng(42);
    for (auto * data : {&query, &key, &value}) {
        for (float & f : *data) {
            f = float(int(rng()%2049) - 1024)/1024;
        }
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    auto upload = [&](floats & data, ggml_tensor * quant, ggml_tensor * half) {
        auto packed = pack(type, data, true);
        ggml_backend_tensor_set(quant, packed.data(), 0, packed.size());
        std::vector<ggml_fp16_t> tmp(data.size());
        ggml_fp32_to_fp16_row(data.data(), tmp.data(), data.size());
        ggml_backend_tensor_set(half, tmp.data(), 0, ggml_nbytes(half));
    };
    upload(key, k, kh);
    upload(value, v, vh);

    std::vector<int32_t> ids(length*groups);
    std::vector<ggml_fp16_t> m(ggml_nelements(mask));
    for (int g = 0; g < groups; ++g) {
        for (int j = 0; j < length; ++j) {
            int row = indexed ? (j*37 + g*17)%n : j;
            if (indexed && (j == 0 || j == 29)) {
                row = n - 1;
            }
            if (indexed && j%11 == 7) {
                row = -1;
            }
            ids[g*length + j] = row;
            for (int t = 0; t < nq; ++t) {
                const bool hidden = row < 0 || g == 2 || (nq > 1 && t == nq - 1) || (j + t)%17 == 3;
                m[(g*nq + t)*length + j] = ggml_fp32_to_fp16(hidden ? -INFINITY : 0);
            }
        }
    }
    if (rows) {
        ggml_backend_tensor_set(rows, ids.data(), 0, ggml_nbytes(rows));
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    auto run = [&](ggml_tensor * node) {
        compute(gpu, ctx.get(), node);
        floats result(ggml_nelements(node));
        ggml_backend_tensor_get(node, result.data(), 0, ggml_nbytes(node));
        return result;
    };
    const auto actual = run(out);
    const auto expanded = run(old);
    floats ref(actual.size()), scores(length);
    for (int g = 0; g < groups; ++g) {
        for (int t = 0; t < nq; ++t) {
            for (int h = 0; h < heads; ++h) {
                const float * x = query.data() + ((g*heads + h)*nq + t)*d;
                const int base = ((g*nq + t)*heads + h)*d;
                auto offset = [&](int j) { return (ids[g*length + j]*nh + h/gqa)*d; };
                float max_score = -INFINITY;
                for (int j = 0; j < length; ++j) {
                    scores[j] = -INFINITY;
                    if (m[(g*nq + t)*length + j] != 0) {
                        continue;
                    }
                    float dot = 0;
                    for (int i = 0; i < d; ++i) {
                        dot += x[i]*key[offset(j) + i];
                    }
                    scores[j] = dot*scale_q;
                    max_score = std::max(max_score, scores[j]);
                }
                if (!std::isfinite(max_score)) {
                    for (int i = 0; i < d; ++i) {
                        GGML_ASSERT(actual[base + i] == 0);
                    }
                    continue;
                }
                float sum = 0;
                for (int j = 0; j < length; ++j) {
                    if (!std::isfinite(scores[j])) {
                        continue;
                    }
                    const float w = std::exp(scores[j] - max_score);
                    sum += w;
                    for (int i = 0; i < d; ++i) {
                        ref[base + i] += w*value[offset(j) + i];
                    }
                }
                for (int i = 0; i < d; ++i) {
                    ref[base + i] /= sum;
                }
            }
        }
    }
    printf("%s D=%d queries=%d GQA=%d rows=%d N=%d", ggml_type_name(type), d, nq, gqa, indexed, n);
    compare("F32", actual, ref);
    compare("F16", actual, expanded);
    printf("\n");
}

static void check_last_row(ggml_backend_t gpu, ggml_type type, int nq) {
    constexpr int n = 1048576;
    constexpr int d = 256;
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, nq, 8);
    auto * k = ggml_new_tensor_2d(ctx.get(), type, d, n);
    auto * v = ggml_new_tensor_2d(ctx.get(), type, d, n);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 256, nq);
    auto * rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 256);
    auto * out = ggml_flash_attn_ext_rows(ctx.get(), q, k, v, mask, rows, 1.0f/16, 0, 0);
    check_size(gpu, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    GGML_ASSERT(buf);
    floats query(ggml_nelements(q), 0.5f);
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    std::vector<int32_t> ids(256, -1);
    ids.front() = 0;
    ids.back() = n - 1;
    ggml_backend_tensor_set(rows, ids.data(), 0, ggml_nbytes(rows));
    std::vector<ggml_fp16_t> m(nq*256, ggml_fp32_to_fp16(-INFINITY));
    for (int t = 0; t < nq; ++t) {
        m[t*256] = m[t*256 + 255] = 0;
    }
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));

    auto upload = [&](ggml_tensor * dst, int row, float value) {
        floats data(d, value);
        const auto packed = pack(type, data);
        ggml_backend_tensor_set(dst, packed.data(), row*packed.size(), packed.size());
        return data;
    };
    const auto k0 = upload(k, 0, -0.125f);
    const auto k1 = upload(k, n - 1, 0.25f);
    const auto v0 = upload(v, 0, -0.75f);
    const auto v1 = upload(v, n - 1, 0.5f);
    float delta = 0;
    for (int i = 0; i < d; ++i) {
        delta += query[i]*(k1[i] - k0[i])/16;
    }
    const float w = 1.0f/(1.0f + std::exp(-delta));
    compute(gpu, ctx.get(), out);
    floats actual(query.size());
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float target = (1 - w)*v0[i%d] + w*v1[i%d];
        GGML_ASSERT(std::abs(actual[i] - target) < 0.002f);
    }
}

static void check_fp16_limit(ggml_backend_t gpu) {
    constexpr int d = 128;
    constexpr int n = 256;
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, d, 1);
    auto * id = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    auto cache = [&]() {
        return ggml_set_rows(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_CHIRAL_35, d, n), src, id);
    };
    auto * k = cache();
    auto * v = cache();
    auto attention = [&](int nq) {
        auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, nq, 8);
        auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n, nq);
        return ggml_flash_attn_ext_rows(ctx.get(), q, k, v, mask, rows, 1.0f, 0, 0);
    };
    auto * vec = attention(1);
    auto * mma = attention(8);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    GGML_ASSERT(buf);
    floats input(d, 65504.0f);
    ggml_backend_tensor_set(src, input.data(), 0, ggml_nbytes(src));
    std::vector<int32_t> ids(n, -1);
    ids[0] = 0;
    ggml_backend_tensor_set(id, ids.data(), 0, ggml_nbytes(id));
    ggml_backend_tensor_set(rows, ids.data(), 0, ggml_nbytes(rows));
    pack(GGML_TYPE_CHIRAL_35, input);
    floats result;
    for (auto * out : {vec, mma}) {
        auto * q = out->src[0];
        auto * mask = out->src[3];
        floats query(ggml_nelements(q), 0x1p-16f);
        std::vector<ggml_fp16_t> m(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
        for (int t = 0; t < q->ne[1]; ++t) {
            m[t*n] = 0;
        }
        ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
        compute(gpu, ctx.get(), out);
        floats actual(ggml_nelements(out)), ref(actual.size());
        ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
        for (size_t i = 0; i < actual.size(); ++i) {
            ref[i] = input[i%d];
            if (!result.empty()) {
                GGML_ASSERT(std::abs(actual[i] - result[i%result.size()]) <= 64.0f);
            }
        }
        compare(out == vec ? "65504 vec" : "65504 MMA", actual, ref);
        result = actual;
    }
    printf("\n");
}

int main() {
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0));
    GGML_ASSERT(gpu);
    check_fp16_limit(gpu.get());
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
        for (auto ids : {GGML_TYPE_I32, GGML_TYPE_I64}) {
            for (size_t offset : {0, 1, 56}) {
                check_write(gpu.get(), type, ids, offset);
            }
        }
    }
    for (auto type : {GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_CHIRAL_35}) {
        check_last_row(gpu.get(), type, 1);
        check_last_row(gpu.get(), type, 8);
        for (int d : {128, 256}) {
            for (bool indexed : {false, true}) {
                for (int nq : {1, 8}) {
                    check_alloc(gpu.get(), type, d, nq, indexed);
                    for (int gqa : {1, 8}) {
                        check_attention(gpu.get(), type, d, nq, gqa, indexed, 512);
                    }
                }
                check_attention(gpu.get(), type, d, 7, 4, indexed, 113);
            }
        }
    }
    printf("Chiral KV PASS\n");
}
