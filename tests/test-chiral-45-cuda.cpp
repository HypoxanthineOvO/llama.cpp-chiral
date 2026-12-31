#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct test_case {
    ggml_op op;
    int k;
    int rows;
    int n;
    ggml_type dst = GGML_TYPE_F32;
    bool strided = false;
    bool compute_view = false;
    bool grouped = false;
    bool swiglu = false;
    bool gate_offset2 = false;
    bool per_expert = false;
    bool mixed = false;
    bool odd = false;
    bool general = false;
};

static std::vector<uint8_t> weights(size_t blocks, bool all_scales, uint32_t rng = 42, size_t bs = 18) {
    std::vector<uint8_t> data(bs*blocks);
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t * b = data.data() + bs*i;
        b[0] = all_scales ? i % 256 : (i % 41 < 8 ? i % 41 : 80 + (i*13 % 32));
        for (size_t j = 1; j < bs; ++j) {
            rng = rng*1664525u + 1013904223u;
            b[j] = rng >> 24;
        }
    }
    return data;
}

static std::vector<uint8_t> run(ggml_backend_t backend, const test_case & t, const std::vector<uint8_t> & data, bool * fused = nullptr) {
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    const bool moe = t.op == GGML_OP_MUL_MAT_ID;
    const int experts = moe ? 256 : 1;
    const int top = moe ? 8 : 1;
    const size_t stride = ggml_row_size(GGML_TYPE_CHIRAL_45, t.k + (t.strided ? 32 : 0));

    // Place the last block at the allocation boundary, or start the view at an odd address.
    const size_t count = ((data.size()/18 + 15)/16 + int(t.odd)) * 512;
    ggml_tensor * storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_45, count);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_buffer(backend, ggml_nbytes(storage)));
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer.get(), storage, ggml_backend_buffer_get_base(buffer.get())) == GGML_STATUS_SUCCESS);
    const size_t offset = t.odd ? 1 : ggml_nbytes(storage) - data.size();
    ggml_backend_tensor_set(storage, data.data(), offset, data.size());
    ggml_tensor * a = ggml_view_3d(ctx.get(), storage, t.k, t.rows, experts, stride, t.rows*stride, offset);
    GGML_ASSERT(ggml_nbytes(a) == data.size());
    if (t.compute_view) {
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }

    ggml_tensor * ids = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * out = nullptr;
    if (t.op == GGML_OP_CPY) {
        if (ggml_backend_is_cpu(backend) && t.dst != GGML_TYPE_F32) {
            a = ggml_cast(ctx.get(), a, GGML_TYPE_F32);
        }
        out = ggml_cast(ctx.get(), a, t.dst);
    } else if (t.op == GGML_OP_GET_ROWS) {
        ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, t.rows);
        out = ggml_get_rows(ctx.get(), a, ids);
        GGML_ASSERT(ggml_backend_supports_op(backend, out));
        if (t.dst != GGML_TYPE_F32) {
            if (ggml_backend_is_cpu(backend)) {
                out = ggml_cast(ctx.get(), out, t.dst);
            } else {
                // ggml_get_rows creates F32 outputs, but CUDA can gather directly into F16 and BF16.
                ggml_tensor * typed = ggml_new_tensor(ctx.get(), t.dst, GGML_MAX_DIMS, out->ne);
                typed->op = out->op;
                typed->src[0] = a;
                typed->src[1] = ids;
                out = typed;
            }
        }
    } else if (moe) {
        ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, top, t.n);
        ggml_set_compute_type(ctx.get(), t.dst);
        x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, t.k, t.per_expert ? top : 1, t.n);
        out = ggml_mul_mat_id(ctx.get(), a, x, ids);
    } else {
        x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, t.k, t.n);
        out = ggml_mul_mat(ctx.get(), a, x);
        if (t.compute_view) {
            GGML_ASSERT(ggml_prec_set_acc(out, GGML_PREC_F32));
        }
    }

    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_tensor * gate_weights = nullptr;
    ggml_tensor * up = out;
    if (t.swiglu) {
        if (t.mixed) {
            gate_weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_CHIRAL_35, t.k, t.rows, experts);
        } else if (t.gate_offset2) {
            ggml_tensor * gate_storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_45, count + 512);
            gate_weights = ggml_view_3d(ctx.get(), gate_storage, t.k, t.rows, experts, stride, t.rows*stride, 2);
            ggml_build_forward_expand(graph, gate_weights);
        } else {
            gate_weights = ggml_dup_tensor(ctx.get(), a);
        }
        ggml_tensor * gate = moe ? ggml_mul_mat_id(ctx.get(), gate_weights, x, ids) : ggml_mul_mat(ctx.get(), gate_weights, x);
        out = ggml_swiglu_split(ctx.get(), gate, up);
        // Keep the view ahead of the two consecutive matmuls.
        ggml_build_forward_expand(graph, a);
        GGML_ASSERT(ggml_backend_supports_op(backend, gate) && ggml_backend_supports_op(backend, up));
    }
    ggml_tensor * second = nullptr;
    if (t.grouped) {
        ggml_tensor * b = ggml_view_2d(ctx.get(), storage, t.k, t.rows - 1, stride, offset + stride);
        second = ggml_mul_mat(ctx.get(), b, x);
        // Put both views before the consecutive matmuls on the same input.
        ggml_build_forward_expand(graph, b);
    }
    ggml_build_forward_expand(graph, out);
    if (second) {
        ggml_build_forward_expand(graph, second);
        GGML_ASSERT(ggml_backend_supports_op(backend, second));
    }
    ggml_backend_buffer_ptr work(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(work);
    GGML_ASSERT(ggml_backend_supports_op(backend, out));
    const uint32_t sentinel = 0x7fc00000;
    if (gate_weights) {
        if (t.gate_offset2) {
            GGML_ASSERT((uintptr_t(gate_weights->data) & 3) == 2 && (uintptr_t(a->data) & 3) == 0);
        }
        const auto gate_data = weights(data.size()/18, false, 137, ggml_type_size(gate_weights->type));
        GGML_ASSERT(gate_data.size() == ggml_nbytes(gate_weights));
        ggml_backend_tensor_set(gate_weights, gate_data.data(), 0, gate_data.size());
        ggml_backend_tensor_set(up, &sentinel, 0, sizeof(sentinel));
    }
    if (ids) {
        std::vector<int32_t> indices(ggml_nelements(ids));
        for (size_t i = 0; i < indices.size(); ++i) {
            indices[i] = moe ? (255 + 37*i) % experts : t.rows - 1 - i;
        }
        if (moe) {
            if (t.n > 1) {
                indices[top] = indices[0]; // Both tokens select the last expert.
            }
            indices[top - 1] = -1;
        }
        ggml_backend_tensor_set(ids, indices.data(), 0, ggml_nbytes(ids));
    }
    if (x) {
        // Use exact Q8 scales except when comparing with the explicit Q8_1 reference.
        std::vector<float> values(ggml_nelements(x));
        uint32_t rng = 1;
        for (size_t i = 0; i < values.size(); ++i) {
            rng = 1664525u*rng + 1013904223u;
            values[i] = t.general ? (int(rng >> 16) - 32768) / 131071.0f :
                (i % 32 == 0 ? 127 : int(rng % 255) - 127) * (1.0f / ((t.swiglu ? 2048 : 128) << ((i/32) % 3)));
        }
        if (t.general && ggml_backend_is_cpu(backend)) {
            // MMVQ stores the Q8_1 scale in FP16. MMQ uses FP32 in the D4 layout.
            GGML_ASSERT(t.op == GGML_OP_MUL_MAT && !t.strided && !t.swiglu);
            const bool mmvq = t.n <= 8;
            for (size_t i = 0; i < values.size(); i += 32) {
                float peak = 0;
                for (int j = 0; j < 32; ++j) {
                    peak = std::max(peak, fabsf(values[i+j]));
                }
                const float inv = 127.0f / peak;
                const float d = peak / 127.0f;
                const float scale = mmvq ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(d)) : 1.0f / inv;
                for (int j = 0; j < 32; ++j) {
                    values[i+j] = roundf(mmvq ? values[i+j] / d : values[i+j] * inv) * scale;
                }
            }
            std::vector<float> w(t.k*t.rows);
            ggml_get_type_traits(GGML_TYPE_CHIRAL_45)->to_float(data.data(), w.data(), w.size());
            std::vector<uint8_t> result(ggml_nbytes(out));
            for (int n = 0; n < t.n; ++n) {
                for (int r = 0; r < t.rows; ++r) {
                    double sum = 0;
                    for (int k = 0; k < t.k; ++k) {
                        sum += double(w[r*t.k+k])*values[n*t.k+k];
                    }
                    const float v = sum;
                    memcpy(result.data() + (n*t.rows+r)*sizeof(v), &v, sizeof(v));
                }
            }
            return result;
        }
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    }
    if (moe) {
        ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    if (t.swiglu && !ggml_backend_is_cpu(backend)) {
        // The fused kernel writes only the GLU output. Report when the device chose separate matmuls.
        uint32_t first;
        ggml_backend_tensor_get(up, &first, 0, sizeof(first));
        if (fused) {
            *fused = first == sentinel;
        }
        printf("SwiGLU (%s) ", first == sentinel ? "fused" : "unfused");
    }
    std::vector<uint8_t> result(ggml_nbytes(out));
    ggml_backend_tensor_get(out, result.data(), 0, result.size());
    if (second) {
        result.resize(result.size() + ggml_nbytes(second));
        ggml_backend_tensor_get(second, result.data() + ggml_nbytes(out), 0, ggml_nbytes(second));
    }
    return result;
}

static bool check(ggml_backend_t cpu, ggml_backend_t gpu, const test_case & t, bool * hit = nullptr) {
    const bool mat = t.op == GGML_OP_MUL_MAT || t.op == GGML_OP_MUL_MAT_ID;
    const bool moe = t.op == GGML_OP_MUL_MAT_ID;
    const size_t rows = size_t(t.rows)*(moe ? 256 : 1);
    const size_t blocks = size_t(t.k/32)*rows + (t.strided ? rows - 1 : 0);
    auto data = weights(blocks, !mat);
    if (!mat) {
        data[data.size() - 18] = 120; // Force the decoder to read both payload bytes at the end.
    }
    bool fused = false;
    const auto got = run(gpu, t, data, &fused);
    const auto ref = run(cpu, t, data);
    GGML_ASSERT(ref.size() == got.size());
    if (hit) {
        *hit |= fused;
    }
    if (t.mixed && fused) {
        puts("FAIL fused mixed Chiral weights");
        return false;
    }
    if (moe) {
        printf("%s input ", t.per_expert ? "per-expert" : "shared");
    }
    if (t.odd || t.mixed || t.general) {
        printf("%s ", t.odd ? "odd" : t.mixed ? "mixed" : "Q8_1 reference");
    }
    printf("%s K=%d rows=%d n=%d %s%s%s%s ", ggml_op_name(t.op), t.k, t.rows, t.n, ggml_type_name(t.dst),
           t.strided ? " strided" : "", t.compute_view ? " compute view" : "", t.grouped ? " grouped" : "");
    if (!mat) {
        for (size_t i = 0; i < ref.size(); ++i) {
            const size_t element = i / ggml_type_size(t.dst);
            const size_t row = t.op == GGML_OP_GET_ROWS ? t.rows - 1 - element/t.k : element/t.k;
            const uint8_t scale = data[18*(row*(t.k/32 + int(t.strided)) + (element%t.k)/32)];
            if ((scale == 0 || scale >= 248) && got[i] != 0) {
                printf("FAIL expected +0 at byte %zu for scale %u\n", i, unsigned(scale));
                return false;
            }
            if (ref[i] != got[i]) {
                printf("FAIL byte %zu CPU=%u CUDA=%u\n", i, unsigned(ref[i]), unsigned(got[i]));
                return false;
            }
        }
    } else {
        for (size_t i = 0; i < ref.size(); i += sizeof(float)) {
            float a, b;
            memcpy(&a, ref.data() + i, sizeof(a));
            memcpy(&b, got.data() + i, sizeof(b));
            const bool skipped = moe && i/sizeof(float)/t.rows == 7;
            if (!std::isfinite(a) || !std::isfinite(b) || fabsf(a - b) > 0.0005f + 0.00001f*fabsf(a) ||
                    (skipped && (a != 0 || b != 0))) {
                printf("FAIL at %zu CPU=%g CUDA=%g\n", i/sizeof(float), a, b);
                return false;
            }
        }
    }
    puts("PASS");
    return true;
}

static bool check_view(ggml_backend_t gpu, ggml_op op, int n, size_t stride, size_t offset) {
    ggml_context_ptr ctx(ggml_init({ 16*1024, nullptr, true }));
    const bool moe = op == GGML_OP_MUL_MAT_ID;
    const int experts = moe ? 2 : 1;
    const int rows = 131;
    ggml_tensor * storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_45, 2*32*rows*experts);
    ggml_tensor * a = ggml_view_3d(ctx.get(), storage, 32, rows, experts, stride, stride*rows, offset);
    ggml_tensor * out;
    if (moe) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 32, 1, n);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n);
        out = ggml_mul_mat_id(ctx.get(), a, x, ids);
    } else {
        ggml_tensor * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, n);
        out = ggml_mul_mat(ctx.get(), a, x);
    }
    const bool expected = stride == 18 && offset % 2 == 0;
    bool ok = ggml_backend_supports_op(gpu, out) == expected;
    ggml_backend_buffer_ptr work(ggml_backend_alloc_ctx_tensors(ctx.get(), gpu));
    GGML_ASSERT(work);
    ok &= ggml_backend_supports_op(gpu, out) == expected;
    if (expected) {
        void * aligned = a->data;
        a->data = static_cast<char *>(a->data) + 1;
        ok &= !ggml_backend_supports_op(gpu, out);
        a->data = aligned;
    }
    printf("%s K=32 rows=131 n=%d stride=%zu offset=%zu %s\n", ggml_op_name(op), n, stride, offset, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0));
    GGML_ASSERT(cpu && gpu);
    ggml_backend_cpu_set_n_threads(cpu.get(), 4);
    int failed = 0;
    for (ggml_op op : {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID}) {
        for (int n : {1, 8, 9}) {
            failed += !check_view(gpu.get(), op, n, 20, 0);
            failed += !check_view(gpu.get(), op, n, 18, 1);
            failed += !check_view(gpu.get(), op, n, 18, 0);
            failed += !check_view(gpu.get(), op, n, 18, 2);
        }
    }

    for (int scale = 248; scale <= 255; ++scale) {
        auto block = weights(1, false);
        block[0] = scale;
        if (ggml_validate_row_data(GGML_TYPE_CHIRAL_45, block.data(), block.size())) {
            printf("FAIL accepted reserved scale %d\n", scale);
            ++failed;
        }
    }
    for (int k : {32, 96, 512, 2048}) {
        for (bool strided : {false, true}) {
            for (bool odd : {false, true}) {
                for (ggml_op op : {GGML_OP_GET_ROWS, GGML_OP_CPY}) {
                    for (ggml_type dst : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
                        test_case t = {op, k, 259, 1, dst, strided};
                        t.odd = odd;
                        failed += !check(cpu.get(), gpu.get(), t);
                    }
                }
            }
        }
        for (int n : {1, 2, 3, 4}) {
            failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, k, 131, n, GGML_TYPE_F32, true, false, true});
        }
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64, 128, 512}) {
            failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, k, 131, n});
            test_case t = {GGML_OP_MUL_MAT_ID, k, k == 512 ? 2048 : k == 2048 ? 512 : 131, n};
            t.per_expert = k == 512 || k == 32;
            failed += !check(cpu.get(), gpu.get(), t);
        }
    }
    for (int n : {1, 8, 9, 32}) {
        test_case t = {GGML_OP_MUL_MAT, 96, 131, n};
        t.general = true;
        failed += !check(cpu.get(), gpu.get(), t);
        for (ggml_op op : {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID}) {
            failed += !check(cpu.get(), gpu.get(), {op, 96, 131, n, GGML_TYPE_F32, false, true});
            failed += !check(cpu.get(), gpu.get(), {op, 512, 131, n, GGML_TYPE_F32, true});
        }
    }

    for (ggml_op op : {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID}) {
        bool hit_mmvq = false;
        bool hit_mmq = false;
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 512}) {
            if (op == GGML_OP_MUL_MAT && n > 1 && n <= 8) {
                continue;
            }
            test_case t = {op, 96, 131, n};
            t.swiglu = true;
            failed += !check(cpu.get(), gpu.get(), t, n <= 8 ? &hit_mmvq : nullptr);
            t.per_expert = op == GGML_OP_MUL_MAT_ID;
            t.rows = 512;
            t.k = 512;
            t.gate_offset2 = true;
            failed += !check(cpu.get(), gpu.get(), t, n <= 8 ? &hit_mmvq : &hit_mmq);
            if (n == 1 || n == 32) {
                t.mixed = true;
                t.gate_offset2 = false;
                failed += !check(cpu.get(), gpu.get(), t);
            }
        }
        if (op == GGML_OP_MUL_MAT) {
            // 128 and 168 tiles cover the fusion threshold on 128 and 170 SMs.
            for (int rows : {8192, 10752}) {
                test_case t = {op, 96, rows, 32, GGML_TYPE_F32, false, true, false, true};
                failed += !check(cpu.get(), gpu.get(), t, &hit_mmq);
                t.mixed = true;
                failed += !check(cpu.get(), gpu.get(), t);
            }
        } else {
            test_case t = {op, 2048, 512, 32};
            t.swiglu = true;
            t.per_expert = true;
            failed += !check(cpu.get(), gpu.get(), t, &hit_mmq);
        }
        const bool expect_mmq = op == GGML_OP_MUL_MAT_ID;
        if (!hit_mmvq || hit_mmq != expect_mmq) {
            printf("FAIL %s unexpected SwiGLU fusion (MMVQ=%d MMQ=%d expected_MMQ=%d)\n", ggml_op_name(op), hit_mmvq, hit_mmq, expect_mmq);
            ++failed;
        }
    }
    printf("%d failed\n", failed);
    return failed != 0;
}
