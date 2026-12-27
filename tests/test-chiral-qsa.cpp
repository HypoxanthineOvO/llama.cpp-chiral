#include "../src/llama-memory-hybrid-idx.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static void check_upload(ggml_backend_t backend, uint32_t tokens) {
    ggml_context_ptr ctx(ggml_init({ 4096, nullptr, true }));
    auto * cells = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
    auto * idxs  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 3);
    auto * mask  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 3, tokens);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    llama_memory_hybrid_idx_context::kpool_upload u;
    u.backend = backend;
    const auto drop = ggml_fp32_to_fp16(-INFINITY);
    u.reps = { 3, 0, 0 };
    u.members = { 0, 1, 2, 3, 12, 12, 12, 12, 12, 12, 12, 12 };

    auto check = [&](uint64_t rev, uint32_t length, uint32_t expected) {
        const uint32_t count = length/4;
        const uint32_t start = u.prefix(0, rev, count);
        GGML_ASSERT(start == expected);
        std::vector<ggml_fp16_t> ref(3*tokens, drop);
        for (uint32_t i = 0; i < tokens; ++i) {
            std::fill_n(ref.begin() + 3*i, (length - tokens + i + 1)/4, 0);
        }
        if (!start) {
            u.visible = ref;
        }
        u.write(cells, idxs, mask, start, start ? count : 3, length);
        u.seq = 0;
        u.revision = rev;
        u.count = count;
        for (auto * t : { cells, idxs, mask }) {
            std::vector<uint8_t> got(ggml_nbytes(t));
            ggml_backend_tensor_get(t, got.data(), 0, got.size());
            const void * want = t == mask ? (void *) ref.data() : (void *) (t == cells ? u.reps.data() : u.members.data());
            GGML_ASSERT(memcmp(got.data(), want, got.size()) == 0);
        }
    };
    check(1, 8 - tokens, 0);
    u.reps[1] = 7;
    for (int i = 4; i < 8; ++i) {
        u.members[i] = i;
    }
    check(1, 8, 1);
    // No new pool. Earlier draft rows now see the second pool.
    check(1, 8 + tokens, 2);
    GGML_ASSERT(u.prefix(1, 1, 2) == 0 && u.prefix(-1, 1, 2) == 0);
    if (tokens == 3) {
        check(2, 8, 0);
        // Reject two drafts and append three tokens. The pool count stays the same but its rep changes.
        u.reps[1] = 9;
        u.members[6] = 8;
        u.members[7] = 9;
        check(3, 9, 0);
    }
    u.reps[1] = 0;
    std::fill(u.members.begin() + 4, u.members.end(), 12);
    check(4, 6, 0);
    u.reps[0] = 0;
    std::fill(u.members.begin(), u.members.end(), 12);
    check(5, 3, 0);
}

enum class score_case { normal, overwrite_cells, overwrite_cache, shared_q, odd_offset };

static std::vector<float> scores(ggml_backend_t gpu, ggml_backend_t cpu, ggml_type type, int tokens, int live, bool extra_use, score_case scenario = score_case::normal) {
    const bool shared = scenario == score_case::shared_q;
    const size_t shift = scenario == score_case::odd_offset ? 1 : 0;
    const int pools = shared ? 4 : 67;
    GGML_ASSERT(!shared || (tokens == 1 && live <= pools));
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    auto * c = ctx.get();
    auto * storage = ggml_new_tensor_2d(c, type, 256, 11);
    auto * cache = ggml_view_2d(c, storage, 128, 11, storage->nb[1], ggml_row_size(type, 128) - shift);
    if (type == GGML_TYPE_CHIRAL_35) {
        GGML_ASSERT(cache->view_offs == 56 - shift && cache->nb[1] == 112);
    }
    auto * cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, pools);
    auto * mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, pools, tokens);
    auto * rows = ggml_get_rows(c, cache, cells);
    auto * q = shared ? rows : ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 4, tokens);
    auto * k = ggml_reshape_3d(c, rows, 128, 1, pools);
    auto * weights = ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, tokens), 0.125f);
    auto * dst = ggml_lightning_indexer(c, q, k, weights, mask);
    auto * graph = ggml_new_graph_custom(c, 64, false);
    ggml_build_forward_expand(graph, k);
    auto * replacement = ggml_dup_tensor(c, cells);
    if (scenario == score_case::overwrite_cells) {
        ggml_build_forward_expand(graph, ggml_cpy(c, replacement, cells));
    } else if (scenario == score_case::overwrite_cache) {
        auto * alias = ggml_view_2d(c, storage, 128, 11, cache->nb[1], cache->view_offs);
        auto * zero = ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, 1), 0.0f);
        ggml_build_forward_expand(graph, ggml_set_rows(c, alias, zero, ggml_view_1d(c, cells, 1, 0)));
    }
    ggml_build_forward_expand(graph, dst);
    if (extra_use) {
        ggml_build_forward_expand(graph, ggml_scale(c, rows, 2.0f));
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, gpu));
    GGML_ASSERT(buf);
    ggml_backend_t backends[] = { gpu, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 64, false, false));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    std::vector<float> x(ggml_nelements(storage));
    std::vector<float> query(ggml_nelements(q));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = sinf(0.13f*i);
    }
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = cosf(0.14f*i);
    }
    std::vector<uint8_t> packed(ggml_nbytes(storage));
    ggml_get_type_traits(type)->from_float_ref(x.data(), packed.data(), x.size());
    std::vector<int32_t> ids(pools);
    std::vector<ggml_fp16_t> m(pools*tokens);
    for (int i = 0; i < pools; ++i) {
        ids[i] = i < live ? (10 + 7*i)%11 : 0;
        for (int t = 0; t < tokens; ++t) {
            m[t*pools + i] = ggml_fp32_to_fp16(i < live - t ? 0.0f : -INFINITY);
        }
    }
    // Shift the data with the view so the aligned reference reads the same blocks.
    ggml_backend_tensor_set(storage, packed.data() + shift, 0, packed.size() - shift);
    if (!shared) {
        ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    }
    ggml_backend_tensor_set(cells, ids.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_memset(replacement, 0, 0, ggml_nbytes(replacement));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_memset(rows, 0xff, 0, ggml_nbytes(rows));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    float first;
    ggml_backend_tensor_get(rows, &first, 0, sizeof(first));
    const bool can_fuse = scenario == score_case::normal || scenario == score_case::odd_offset;
    GGML_ASSERT(std::isnan(first) == (!extra_use && can_fuse && tokens < 8));
    std::vector<float> out(m.size());
    ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
    for (size_t i = 0; i < m.size(); ++i) {
        GGML_ASSERT(m[i] ? out[i] == -INFINITY : std::isfinite(out[i]));
    }
    return out;
}

int main() {
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0));
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    GGML_ASSERT(gpu && cpu);
    check_upload(gpu.get(), 1);
    check_upload(gpu.get(), 3);
    for (auto type : { GGML_TYPE_CHIRAL_35, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const auto shared_ref = scores(gpu.get(), cpu.get(), type, 1, 4, true, score_case::shared_q);
        GGML_ASSERT(shared_ref == scores(gpu.get(), cpu.get(), type, 1, 4, false, score_case::shared_q));
        for (int t : { 1, 7, 8 }) {
            for (int live : { 0, 66 }) {
                const auto ref = scores(gpu.get(), cpu.get(), type, t, live, true);
                const auto got = scores(gpu.get(), cpu.get(), type, t, live, false);
                if (t == 1 && live) {
                    GGML_ASSERT(ref == scores(gpu.get(), cpu.get(), type, t, live, false, score_case::overwrite_cells));
                    GGML_ASSERT(ref == scores(gpu.get(), cpu.get(), type, t, live, false, score_case::overwrite_cache));
                    if (type == GGML_TYPE_CHIRAL_35) {
                        GGML_ASSERT(got == scores(gpu.get(), cpu.get(), type, t, live, false, score_case::odd_offset));
                    }
                }
                for (size_t i = 0; i < ref.size(); ++i) {
                    GGML_ASSERT(ref[i] == got[i] || fabsf(ref[i] - got[i]) < 1e-4f);
                }
            }
        }
    }
}
