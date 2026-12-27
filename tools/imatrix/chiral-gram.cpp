#include "chiral-gram.h"

#include "common.h"

namespace chiral {
void collector::init(const common_params & p, const char * kind, const char * out) {
    h.kind = parse_mode(kind);
    check(h.kind != diag && !p.prompt_file.empty() && !p.prompt.empty() && p.in_files.empty() && !p.dkl_probe &&
              !p.show_statistics && p.speculative.draft.mparams.path.empty() && p.i_chunk == 0 && p.n_chunks != 0 &&
              p.n_ctx > 0,
          "gram requires -f, positive context and nonzero chunks");
    auto random = getenv("LLAMA_MOE_RANDOM_ROUTING");
    check(!random || !atoi(random), "random routing is incompatible with gram collection");
    check(!p.load_mtp && p.kv_overrides.empty() && !p.moe_cache_size && !p.moe_cache_fit && p.lora_adapters.empty() &&
              p.control_vectors.empty(),
          "unsupported model transformation");
    mapping input(p.prompt_file);
    check(input.size >= p.prompt.size() &&
              (input.size == p.prompt.size() ||
               (input.size == p.prompt.size() + 1 && input.data[input.size - 1] == '\n')) &&
              !memcmp(input.data, p.prompt.data(), p.prompt.size()),
          "calibration input changed");
    path = out;
    check(!std::filesystem::exists(path), "gram output already exists");
    h.dims = model(p.model.path).dims;
    h.ctx = p.n_ctx;
    auto paths = p.model.get_paths();
    check(paths.size() <= UINT16_MAX, "too many model files");
    for (size_t i = 1; i < paths.size(); i++) {
        shards.push_back(mapping(paths[i]).sha());
    }
    h.shards = shards.size();
    h.dataset = input.sha();
    h.teacher = mapping(p.model.path).sha();
    h.special = p.parse_special;
    snprintf(h.build, sizeof(h.build), "%s", llama_commit());
    layers.resize(h.dims.layers);
    probe.resize(h.dims.layers);
    init_threads(std::max(1, p.cpuparams.n_threads));
    start = clock::now();
}

static const uint8_t * host(ggml_tensor * t, std::vector<uint8_t> & buf) {
    check(t->data, "missing graph data");
    if (!t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
        return (const uint8_t *) t->data;
    }
    buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    return buf.data();
}

void collector::collect(unsigned l, bool down, ggml_tensor * node, bool gate) {
    auto     w = node->src[0], x = node->src[1], ids = node->src[2];
    auto     s = h.dims;
    unsigned k = down ? s.f : s.k;
    check(w->ne[0] == k && w->ne[2] == s.experts && w->ne[3] == 1 &&
              w->ne[1] == (down                       ? s.k :
                           strstr(w->name, "gate_up") ? 2 * s.f :
                                                        s.f) &&
              !node->src[3] && !node->src[4],
          "unsupported expert shape or input scale");
    check(x->type == GGML_TYPE_F32 && x->nb[0] == 4 && x->ne[0] == k && x->ne[1] == (down ? s.top : 1) &&
              x->ne[2] == ids->ne[1] && x->ne[3] == 1,
          "invalid MoE input");
    check(ids->type == GGML_TYPE_I32 && ids->ne[0] == s.top && ids->ne[1] > 0 && ids->ne[2] == 1 && ids->ne[3] == 1,
          "invalid routing tensor");
    auto & a = layers.at(l)[down];
    if (a.bins.empty()) {
        a.bins.resize(layout(h, l, down, 0).matrices);
        a.counts.resize(s.experts);
        if (!down) {
            a.sums.resize(size_t(k) * s.experts);
        }
    }
    check(a.tokens + ids->ne[1] <= uint64_t(h.ctx) * h.chunks || gate, "excess samples");
    auto                 xp = host(x, xbuf), ip = host(ids, ibuf);
    size_t               isize = ggml_nbytes(ids), xsize = ggml_nbytes(x);
    std::vector<uint8_t> sample;
    bool                 test = !down && !strstr(w->name, "gate_up") && probe[l][gate] == digest{};
    std::vector<uint8_t> seen(s.experts);
    for (int64_t t = 0; t < ids->ne[1]; t++) {
        std::fill(seen.begin(), seen.end(), 0);
        for (unsigned i = 0; i < s.top; i++) {
            size_t io = t * ids->nb[1] + i * ids->nb[0], xo = t * x->nb[2] + (i % x->ne[1]) * x->nb[1];
            check(io + 4 <= isize && xo + 4 * k <= xsize && xo % 4 == 0, "MoE stride out of range");
            uint32_t e;
            memcpy(&e, ip + io, 4);
            check(e < s.experts && !seen[e], "invalid or duplicate expert id");
            seen[e] = true;
            if (test) {
                sample.insert(sample.end(), ip + io, ip + io + 4);
                if (!i) {
                    sample.insert(sample.end(), xp + xo, xp + xo + 4 * k);
                }
            }
            if (gate) {
                continue;
            }
            a.counts[e]++;
            auto row = (const float *) (xp + xo);
            if (!down) {
                auto sum = a.sums.data() + size_t(e) * k;
                for (unsigned j = 0; j < k; j++) {
                    sum[j] += double(row[j]) * row[j];
                }
            }
            if (a.bins.size() == 1 && !down && i) {
                continue;
            }
            auto & v = a.bins[a.bins.size() == 1 ? 0 : e].samples;
            v.insert(v.end(), row, row + k);
        }
    }
    if (test) {
        probe[l][gate] = hash(sample.data(), sample.size());
        if (probe[l][!gate] != digest{}) {
            check(probe[l][0] == probe[l][1], "gate and up samples differ");
        }
    }
    if (!gate) {
        a.tokens += ids->ne[1];
    }
    calls++;
}

void bucket::flush(unsigned k, unsigned b) {
    if (samples.empty()) {
        return;
    }
    for (unsigned j = 0; j < k; j += b) {
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, b, samples.size() / k, 1, samples.data() + j, k, 1,
                    gram.data() + j * b, b);
    }
    samples.clear();
}

void collector::flush(unsigned chunks) {
    check(!failed, "gram callback failed");
    size_t                                   hits = 0, total = 0;
    std::vector<std::pair<bucket *, record>> jobs;
    for (unsigned l = 0; l < h.dims.layers; l++) {
        for (int d = h.kind >= down_full; d < 2; d++) {
            auto & a = layers[l][d];
            check(a.tokens == chunks * h.ctx, "incomplete layer coverage");
            if (!d) {
                check(a.counts == layers[l][1].counts, "up/down routing differs");
                check(probe[l][0] == probe[l][1], "missing gate/up sample");
            }
            for (auto n : a.counts) {
                hits += n > 0;
                total++;
            }
            for (auto & b : a.bins) {
                jobs.emplace_back(&b, layout(h, l, d, 0));
            }
        }
    }
    for (auto & j : jobs) {
        if (j.first->gram.empty()) {
            j.first->gram.resize(size_t(j.second.width) * j.second.block);
        }
    }
    single_thread_blas();
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < jobs.size(); i++) {
        auto & j = jobs[i];
        j.first->flush(j.second.width, j.second.block);
    }
    fprintf(stderr, "gram %u/%u chunks, %zu calls, coverage %zu/%zu, %.1f tok/s\n", chunks, h.chunks, calls, hits,
            total, chunks * h.ctx / elapsed(start));
}

void collector::save() {
    output out(path);
    out.put(&h, sizeof(h));
    check(h.shards == shards.size(), "missing model digest");
    out.put(shards.data(), shards.size() * sizeof(digest));
    size_t pos = sizeof(h) + shards.size() * sizeof(digest);
    for (unsigned l = 0; l < h.dims.layers; l++) {
        for (int d = h.kind >= down_full; d < 2; d++) {
            auto   r = layout(h, l, d, pos);
            auto & a = layers[l][d];
            out.put(&r, sizeof(r));
            out.put(a.counts.data(), 8 * a.counts.size());
            std::vector<float> sums(a.sums.begin(), a.sums.end());
            out.put(sums.data(), sizeof(float) * sums.size());
            std::vector<float> packed(size_t(r.width) * (r.block + 1) / 2);
            for (auto & b : a.bins) {
                size_t idx = 0;
                for (unsigned j = 0; j < r.width; j++) {
                    auto row = b.gram.data() + j * r.block;
                    idx      = std::copy_n(row, j % r.block + 1, packed.data() + idx) - packed.data();
                }
                out.put(packed.data(), packed.size() * 4);
            }
            pos = r.offset + r.bytes;
        }
    }
    auto sum = mapping(out.tmp).sha();
    out.put(sum.data(), sum.size());
    sidecar verify(out.tmp, h.dims, h.kind);
    out.publish();
    fprintf(stderr, "gram saved %zu bytes, %.2fs\n", verify.file.size, elapsed(start));
}
}  // namespace chiral
