#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    ggml_type activation = GGML_TYPE_F32;
    bool gate_offset2 = false;
    bool skewed = false;
};

static std::vector<uint8_t> weights(size_t blocks, bool all_scales, uint32_t rng = 42) {
    std::vector<uint8_t> data(14*blocks);
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t * b = data.data() + 14*i;
        b[0] = all_scales ? i % 248 : (i % 41 < 8 ? i % 41 : 80 + (i*13 % 32));
        b[1] = (0xe4e4 >> (2*(i % 4))) & 255;
        for (int j = 2; j < 14; ++j) {
            rng = rng*1664525u + 1013904223u;
            b[j] = rng >> 24;
        }
    }
    return data;
}

static std::vector<uint8_t> run(ggml_backend_t backend, const test_case & t, const std::vector<uint8_t> & data, bool offset2 = false, bool * fused = nullptr) {
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    const bool moe = t.op == GGML_OP_MUL_MAT_ID;
    const int experts = moe ? 256 : 1;
    const int top = moe ? 8 : 1;
    const size_t stride = ggml_row_size(GGML_TYPE_CHIRAL_35, t.k + (t.strided ? 32 : 0));

    // The default view ends at the allocation boundary. The second view forces 16-bit loads.
    const size_t count = ((data.size()/14 + 15)/16 + int(offset2)) * 512;
    ggml_tensor * storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_35, count);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_buffer(backend, ggml_nbytes(storage)));
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_tensor_alloc(buffer.get(), storage, ggml_backend_buffer_get_base(buffer.get())) == GGML_STATUS_SUCCESS);
    const size_t offset = offset2 ? 2 : ggml_nbytes(storage) - data.size();
    if (offset2) {
        GGML_ASSERT(((uintptr_t(storage->data) + offset) & 3) == 2);
    }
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
    } else if (moe) {
        ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, top, t.n);
        ggml_set_compute_type(ctx.get(), t.dst);
        x = ggml_new_tensor_3d(ctx.get(), t.activation, t.k, t.k == 512 ? top : 1, t.n);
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
        if (t.gate_offset2) {
            ggml_tensor * gate_storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_35, count + 512);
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
    const bool supported = ggml_backend_supports_op(backend, out);
    if (!supported && t.dst == GGML_TYPE_BF16 && !ggml_backend_is_cpu(backend)) {
        printf("SKIP %s K=%d rows=%d n=%d unsupported BF16 output\n", ggml_op_name(t.op), t.k, t.rows, t.n);
        return {};
    }
    GGML_ASSERT(supported);
    const uint32_t sentinel = 0x7fc00000;
    if (gate_weights) {
        if (t.gate_offset2) {
            GGML_ASSERT((uintptr_t(gate_weights->data) & 3) == 2 && (uintptr_t(a->data) & 3) == 0);
        }
        const auto gate_data = weights(data.size()/14, false, 137);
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
            if (t.skewed) {
                indices[1] = 0; // Give expert 0 a live column in the split tile.
            }
            indices[top - 1] = -1;
        }
        ggml_backend_tensor_set(ids, indices.data(), 0, ggml_nbytes(ids));
    }
    if (x) {
        // Each Q8 block has a power-of-two scale, so CPU and CUDA round the same activations.
        std::vector<float> values(ggml_nelements(x));
        uint32_t rng = 1;
        for (size_t i = 0; i < values.size(); ++i) {
            rng = 1664525u*rng + 1013904223u;
            values[i] = (i % 32 == 0 ? 127 : int(rng % 255) - 127) * (1.0f / ((t.swiglu ? 2048 : 128) << ((i/32) % 3)));
        }
        if (x->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> bf16(values.size());
            ggml_fp32_to_bf16_row(values.data(), bf16.data(), values.size());
            ggml_backend_tensor_set(x, bf16.data(), 0, ggml_nbytes(x));
        } else {
            ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        }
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

static bool check(ggml_backend_t cpu, ggml_backend_t gpu, const test_case & t) {
    const bool mat = t.op == GGML_OP_MUL_MAT || t.op == GGML_OP_MUL_MAT_ID;
    const bool moe = t.op == GGML_OP_MUL_MAT_ID;
    const size_t rows = size_t(t.rows)*(moe ? 256 : 1);
    const size_t blocks = size_t(t.k/32)*rows + (t.strided ? rows - 1 : 0);
    const auto data = weights(blocks, !mat);
    bool fused = false;
    const auto got = run(gpu, t, data, false, &fused);
    if (got.empty() && t.dst == GGML_TYPE_BF16) {
        return true;
    }
    const auto ref = run(cpu, t, data);
    const bool compare = moe && t.k % 256 == 0 && !t.strided;
    std::vector<uint8_t> baseline;
    if (compare) {
        bool baseline_fused = false;
        test_case scalar = t;
        scalar.gate_offset2 = false;
        baseline = run(gpu, scalar, data, true, &baseline_fused);
        GGML_ASSERT(fused == baseline_fused && baseline.size() == got.size());
    }
    GGML_ASSERT(ref.size() == got.size());
    if (moe && t.swiglu && !fused && std::getenv("GGML_CUDA_CHIRAL_REQUIRE_FUSION")) {
        printf("FAIL expected fused MoE SwiGLU K=%d n=%d\n", t.k, t.n);
        return false;
    }
    if (moe) {
        printf("%s input %s%s", ggml_type_name(t.activation), t.gate_offset2 ? "gate+2 " : "", t.skewed ? "skewed " : "");
    }
    printf("%s K=%d rows=%d n=%d %s%s%s%s ", ggml_op_name(t.op), t.k, t.rows, t.n, ggml_type_name(t.dst),
           t.strided ? " strided" : "", t.compute_view ? " compute view" : "", t.grouped ? " grouped" : "");
    if (!mat) {
        for (size_t i = 0; i < ref.size(); ++i) {
            if (ref[i] != got[i]) {
                printf("FAIL byte %zu CPU=%u CUDA=%u\n", i, unsigned(ref[i]), unsigned(got[i]));
                return false;
            }
        }
    } else {
        const size_t size = ggml_type_size(t.dst);
        const auto read = [&](const std::vector<uint8_t> & bytes, size_t i) {
            if (t.dst == GGML_TYPE_BF16) {
                ggml_bf16_t value;
                memcpy(&value, bytes.data() + i, size);
                return ggml_bf16_to_fp32(value);
            }
            float value;
            memcpy(&value, bytes.data() + i, size);
            return value;
        };
        for (size_t i = 0; i < ref.size(); i += size) {
            const float a = read(ref, i);
            const float b = read(got, i);
            const float old = compare ? read(baseline, i) : a;
            const bool bf16 = t.dst == GGML_TYPE_BF16;
            const float tol = 0.0005f + (bf16 ? 0.008f*fabsf(old) : 0.00001f*fabsf(a));
            // CPU Q8_0 rounding can move the BF16 result by two steps relative to the scalar CUDA path.
            const float cpu_tol = bf16 && compare ? 0.0005f + 0.016f*fabsf(old) : tol;
            const bool skipped = moe && i/size/t.rows == 7;
            if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(old) ||
                    (!bf16 && fabsf(a - b) > tol) || fabsf(a - old) > cpu_tol || fabsf(b - old) > tol ||
                    (skipped && (a != 0 || b != 0 || old != 0))) {
                printf("FAIL at %zu CPU=%g CUDA=%g reference=%g\n", i/size, a, b, old);
                return false;
            }
        }
    }
    puts("PASS");
    return true;
}

static bool check_invalid_view(ggml_backend_t gpu, ggml_op op, int n, size_t stride, size_t offset) {
    ggml_context_ptr ctx(ggml_init({ 16*1024, nullptr, true }));
    const bool moe = op == GGML_OP_MUL_MAT_ID;
    const int experts = moe ? 2 : 1;
    const int rows = 131;
    ggml_tensor * storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_CHIRAL_35, 2*32*rows*experts);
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
    const bool rejected = !ggml_backend_supports_op(gpu, out);
    printf("%s K=32 rows=131 n=%d stride=%zu offset=%zu %s\n", ggml_op_name(op), n, stride, offset, rejected ? "PASS" : "FAIL");
    return rejected;
}

static bool check_reserved_scales(ggml_backend_t gpu) {
    auto data = weights(8, false);
    bool ok = true;
    for (int i = 0; i < 8; ++i) {
        data[14*i] = 248 + i;
        ok &= !ggml_validate_row_data(GGML_TYPE_CHIRAL_35, data.data() + 14*i, 14);
    }
    const auto decoded = run(gpu, {GGML_OP_CPY, 32, 8, 1}, data);
    for (size_t i = 0; i < decoded.size(); i += sizeof(float)) {
        float value;
        memcpy(&value, decoded.data() + i, sizeof(value));
        ok &= value == 0.0f;
    }
    printf("Chiral-35 reserved scales %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0));
    GGML_ASSERT(cpu && gpu);
    ggml_backend_cpu_set_n_threads(cpu.get(), 4);
    int failed = !check_reserved_scales(gpu.get());
    for (int n : {1, 2, 3, 4}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, 512, 131, n, GGML_TYPE_F32, true, false, true});
    }
    for (int n : {1, 8, 9}) {
        for (ggml_op op : {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID}) {
            failed += !check_invalid_view(gpu.get(), op, n, 16, 0);
            failed += !check_invalid_view(gpu.get(), op, n, 14, 1);
        }
    }
    // 128 and 168 tiles cover the 90% fusion threshold on 128 and 170 SMs, respectively.
    failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, 96, 8192, 32, GGML_TYPE_F32, false, false, false, true});
    for (int n : {32, 128, 512}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, n == 32 ? 96 : 512, 10752, n, GGML_TYPE_F32, false, false, false, true});
    }
    for (int n : {1, 9}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 96, 131, n, GGML_TYPE_F32, false, true});
    }
    for (int k : {32, 96, 512, 2048}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_GET_ROWS, k, 249, 1});
        for (ggml_type dst : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16}) {
            for (bool strided : {false, true}) {
                failed += !check(cpu.get(), gpu.get(), {GGML_OP_CPY, k, 249, 1, dst, strided});
            }
        }
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64, 512}) {
            failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, k, k == 2048 ? 128 : 131, n});
        }
    }
    for (int n : {9, 16, 64, 512}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT, 96, 131, n, GGML_TYPE_F32, false, true});
    }
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 128, 512}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 96, 131, n});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 512, 2048, n});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 2048, 512, n});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 2048, 512, n, GGML_TYPE_F32, false, false, false, true});
    }
    for (int n : {1, 4, 9, 512}) {
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 512, 131, n});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 512, 128, n, GGML_TYPE_F32, true});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 288, 128, n});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 512, 128, n, GGML_TYPE_BF16});
        failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 2048, 512, n, GGML_TYPE_F32, false, false, false, true, GGML_TYPE_BF16});
    }
    test_case gate_offset = {GGML_OP_MUL_MAT_ID, 512, 128, 512};
    gate_offset.swiglu = true;
    gate_offset.gate_offset2 = true;
    failed += !check(cpu.get(), gpu.get(), gate_offset);
    test_case skewed = {GGML_OP_MUL_MAT_ID, 512, 128, 512, GGML_TYPE_BF16};
    skewed.skewed = true;
    failed += !check(cpu.get(), gpu.get(), skewed);
    failed += !check(cpu.get(), gpu.get(), {GGML_OP_MUL_MAT_ID, 512, 128, 1024});
    printf("%d failed\n", failed);
    return failed != 0;
}
