#include "chiral-sidecar.h"
#include "chiral-solver.h"
#include "imatrix-loader.h"
#include "llama.h"

#include <charconv>
#include <exception>
#include <map>
#include <nlohmann/json.hpp>
#include <set>

namespace chiral {
using json = nlohmann::json;

static int integer(const std::string & s) {
    int  n;
    auto x = std::from_chars(s.data(), s.data() + s.size(), n);
    check(x.ec == std::errc{} && x.ptr == s.data() + s.size() && n >= 0, "invalid integer");
    return n;
}

struct options {
    std::map<std::string, std::string> args;
    std::set<unsigned>                 pilot;
    bool                               smooth, protect, fast;
    mode                               kind;

    options(int argc, char ** argv) {
        std::set<std::string> valid = { "--source",  "--template", "--imatrix", "--gram",   "--mode",        "--out",
                                        "--threads", "--smooth",   "--solver",  "--metric", "--pilot-layers" };
        for (int i = 2; i < argc; i += 2) {
            check(i + 1 < argc && valid.erase(argv[i]) && *argv[i + 1],
                  "unknown, repeated or incomplete refine option");
            args[argv[i]] = argv[i + 1];
        }
        for (auto k : { "--source", "--template", "--mode", "--out" }) {
            check(args.count(k), k);
        }
        kind = parse_mode(args["--mode"]);
        check((kind != diag) == bool(args.count("--gram")), "--gram required except in diag mode");
        check(kind != diag || args.count("--imatrix"), "--imatrix required in diag mode");
        auto flag = [&](const char * k, const char * a, const char * b) {
            auto & s = args.emplace(k, a).first->second;
            check(s == a || s == b, k);
            return s == b;
        };
        smooth      = flag("--smooth", "off", "pow2");
        fast        = flag("--solver", "standard", "fast");
        protect     = !flag("--metric", "protected", "physical");
        int threads = integer(args.emplace("--threads", "32").first->second);
        check(threads > 0, "positive thread count required");
        init_threads(threads);
        if (args.count("--pilot-layers")) {
            auto s = args.at("--pilot-layers");
            while (true) {
                auto p = s.find(',');
                check(pilot.insert(integer(s.substr(0, p))).second, "duplicate pilot layer");
                if (p == std::string::npos) {
                    break;
                }
                s.erase(0, p + 1);
            }
        }
    }
};

struct weights : model {
    mapping file;

    explicit weights(const std::string & p) : model(p), file(p) {
        for (int i = 0; i < gguf_get_n_tensors(ctx.get()); ++i) {
            offset(i);
        }
    }

    size_t offset(int i) const {
        auto   c    = ctx.get();
        size_t base = gguf_get_data_offset(c), rel = gguf_get_tensor_offset(c, i);
        check(base <= file.size && rel <= file.size - base && gguf_get_tensor_size(c, i) <= file.size - base - rel,
              "truncated GGUF");
        return base + rel;
    }
};

struct tensor {
    int             k, rows;
    std::string     name;
    ggml_type       type;
    const uint8_t * source;
    const block *   base;
    block *         dest;
    size_t          span;

    tensor(const weights & src, const weights & tpl, mapping & out, const std::string & name, int k, int rows) :
        k(k),
        rows(rows),
        name(name) {
        auto a = src.ctx.get(), b = tpl.ctx.get();
        int  i = gguf_find_tensor(a, name.c_str()), j = gguf_find_tensor(b, name.c_str());
        check(i >= 0 && j >= 0, "missing expert tensor pair");
        auto ne = gguf_get_tensor_ne(a, i);
        check(ne[0] == k && ne[1] == rows && ne[2] == tpl.dims.experts && ne[3] == 1 &&
                  std::equal(ne, ne + 4, gguf_get_tensor_ne(b, j)),
              "expert shape mismatch");
        type = gguf_get_tensor_type(a, i);
        check(type == GGML_TYPE_BF16 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32, "expected floating source");
        check(gguf_get_tensor_type(b, j) == GGML_TYPE_CHIRAL_35, "expected CHIRAL_35 expert template");
        source = src.file.data + src.offset(i);
        base   = (const block *) (tpl.file.data + tpl.offset(j));
        dest   = (block *) (out.data + tpl.offset(j));
        span   = size_t(rows) * k / 32;
        check(ggml_validate_row_data(GGML_TYPE_CHIRAL_35, base, span * tpl.dims.experts * sizeof(block)),
              "invalid template scale");
    }

    void read(unsigned e, std::vector<float> & w) const {
        size_t n = size_t(k) * rows;
        w.resize(n);
        auto p = source + e * n * ggml_type_size(type);
        if (type == GGML_TYPE_F32) {
            memcpy(w.data(), p, n * 4);
        } else if (type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) p, w.data(), n);
        } else {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) p, w.data(), n);
        }
        for (float x : w) {
            check(std::isfinite(x), "nonfinite source weight");
        }
    }

    void validate(unsigned e) const {
        for (int i = 0; i < rows; i++) {
            check(ggml_validate_row_data(GGML_TYPE_CHIRAL_35, dest + e * span + size_t(i) * k / 32, k / 32 * sizeof(block)),
                  "invalid output row");
        }
    }
};

struct report {
    double   loss = 0, base = 0, physical = 0;
    uint64_t kept = 0, skipped = 0, retries = 0, fallback = 0, scaled = 0, low = 0;

    void add(const result & r) {
        loss += r.loss;
        base += r.base;
        physical += r.physical;
        kept += r.kept;
    }

    void count(const factor & f) {
        retries += f.retries;
        fallback += f.fallbacks;
    }
};

static result run(const options & o,
                  const tensor &  t,
                  unsigned        e,
                  const factor &  f,
                  const float *   v,
                  const float *   w,
                  block *         dst,
                  const float *   scale = nullptr,
                  group_score *   groups = nullptr) {
    result r;
    for (int start = 0; start < t.rows; start += 128) {
        size_t off = size_t(start) * t.k;
        auto batch = optimize(f, v, w + off, std::min(128, t.rows - start), t.base + t.span * e + off / 32,
                              dst + off / 32, scale, o.protect, o.fast, groups);
        r.loss += batch.loss;
        r.physical += batch.physical;
        r.base += batch.base;
        r.kept += batch.kept;
    }
    return r;
}

static bool propose(const tensor &       down,
                    const float *        w,
                    const float *        sums,
                    int64_t              n,
                    block *              up,
                    std::vector<float> & s) {
    if (n < 64) {
        return false;
    }
    int k = down.k, nb = down.rows / 32;
    s.assign(k, 1);
    std::vector<double> logs(k), active;
    for (int j = 0; j < k; j++) {
        double b = 0;
        for (int i = 0; i < down.rows; i++) {
            b = std::max(b, std::abs(double(w[i * k + j])));
        }
        if (sums[j] > 0 && b > 0) {
            logs[j] = .5 * log2(b / sqrt(double(sums[j]) / n));
            active.push_back(logs[j]);
        } else {
            logs[j] = NAN;
        }
    }
    if (active.empty()) {
        return false;
    }
    std::sort(active.begin(), active.end());
    double median  = .5 * (active[active.size() / 2] + active[(active.size() - 1) / 2]);
    bool   changed = false;
    for (int j = 0; j < k; j++) {
        if (std::isfinite(logs[j])) {
            int m = std::clamp(int(std::round(logs[j] - median)), -1, 1);
            if (m && shift(up + j * nb, nb, m, false)) {
                s[j]    = std::ldexp(1.f, m);
                changed = true;
            }
        }
    }
    return changed;
}

// Compare proposals in the original coordinates on the same evenly spaced rows.
static bool screen(const options &      o,
                   const tensor &       t,
                   unsigned             e,
                   const float *        w,
                   const float *        sums,
                   uint64_t             n,
                   std::vector<float> & s) {
    bool any = false;
    for (int j = 0; j < t.k; j += 32) {
        if (std::all_of(s.begin() + j, s.begin() + j + 32, [](float x) { return x == 1; })) {
            continue;
        }
        factor f(32, 1, nullptr, n, sums + j);
        double a = 0, b = 0;
        int    rows = std::min(64, t.rows);
        for (int i = 0; i < rows; i++) {
            int   off  = (i * t.rows / rows) * t.k + j;
            auto  seed = t.base + t.span * e + off / 32;
            block candidate;
            a += optimize(f, f.v.data(), w + off, 1, seed, &candidate, nullptr, o.protect, o.fast).physical;
            b += optimize(f, f.v.data(), w + off, 1, seed, &candidate, s.data() + j, o.protect, o.fast).physical;
        }
        if (b < a) {
            any = true;
        } else {
            std::fill_n(s.data() + j, 32, 1.f);
        }
    }
    return any;
}

static json process(const options &        o,
                    const weights &        src,
                    const weights &        tpl,
                    mapping &              out,
                    const common_imatrix & im,
                    const sidecar *        gram,
                    unsigned               l) {
    auto        start  = clock::now();
    auto        s      = src.dims;
    std::string prefix = "blk." + std::to_string(l) + ".ffn_";
    auto        name   = [&](const char * kind) {
        return prefix + kind + "_exps.weight";
    };
    bool                    merged = gguf_find_tensor(tpl.ctx.get(), name("gate_up").c_str()) >= 0;
    tensor                  up(src, tpl, out, name(merged ? "gate_up" : "up"), s.k, s.f * (merged ? 2 : 1));
    tensor                  down(src, tpl, out, name("down"), s.f, s.k);
    std::unique_ptr<tensor> gate;
    if (!merged) {
        gate = std::make_unique<tensor>(src, tpl, out, name("gate"), s.k, s.f);
    }
    const common_imatrix_entry * stats = nullptr;
    if (!gram) {
        auto & imdown = im.entries.at(down.name);
        stats = &imdown;
        check(imdown.counts.size() == s.experts && imdown.sums.size() == size_t(s.experts) * s.f, "bad down imatrix shape");
        for (auto v : imdown.sums) {
            check(std::isfinite(v) && v >= 0, "invalid imatrix sum");
        }
        int64_t samples = int64_t(im.chunk_count) * im.chunk_size;
        check(samples <= INT64_MAX / s.top, "imatrix sample count overflow");
        int64_t remaining = samples * s.top;
        for (auto n : imdown.counts) {
            check(n >= 0 && n <= samples && n <= remaining, "invalid imatrix count");
            remaining -= n;
        }
        check(remaining == 0, "incomplete imatrix coverage");
    }
    view gu, d;
    if (gram) {
        gu = gram->layers[l][0];
        d  = gram->layers[l][1];
    }
    std::unique_ptr<factor> shared;
    if (o.kind == hybrid) {
        shared = std::make_unique<factor>(s.k, s.k, gu.packed, uint64_t(gram->h.ctx) * gram->h.chunks, nullptr, true);
    }
    std::vector<report>             reports(s.experts);
    std::vector<std::exception_ptr> errors(s.experts);
    single_thread_blas();
#pragma omp parallel for schedule(static)
    for (unsigned e = 0; e < s.experts; e++) {
        try {
            auto & r = reports[e];
            auto   n = gram ? d.counts[e] : uint64_t(stats->counts[e]);
            if (n < 64) {
                r.skipped++;
                continue;
            }
            thread_local std::vector<float> w, v, scale;
            thread_local std::vector<block> trial;
            // Both GU projections use the same routing input, even when stored separately.
            if (gu.counts && (!shared || n >= 128)) {
                std::unique_ptr<factor> local;
                if (!shared) {
                    local = std::make_unique<factor>(s.k, 32, gu.matrix(e), n);
                }
                const factor & f = shared ? *shared : *local;
                if (local) {
                    r.count(f);
                }
                v.resize(s.k);
                for (unsigned j = 0; j < s.k; j++) {
                    v[j] = gu.sums[size_t(e) * s.k + j] / n;
                }
                for (auto t : { &up, gate.get() }) {
                    if (t) {
                        t->read(e, w);
                        r.add(run(o, *t, e, f, shared ? v.data() : f.v.data(), w.data(), t->dest + e * t->span));
                        t->validate(e);
                    }
                }
            } else if (gu.counts) {
                r.low++;
            }
            const float * sums = gram ? nullptr : stats->sums.data() + size_t(e) * s.f;
            factor f(s.f, gram ? d.r.block : 1, gram ? d.matrix(e) : nullptr, n, sums);
            if (gram && o.smooth) {
                v.resize(s.f);
                const float * packed = d.matrix(e);
                for (unsigned j = 0; j < s.f; j++) {
                    v[j] = packed[j % d.r.block];
                    packed += j % d.r.block + 1;
                }
                sums = v.data();
            }
            r.count(f);
            if (gram && unsigned(f.b) < d.r.block) {
                r.low++;
            }
            down.read(e, w);
            auto dst = down.dest + e * down.span;
            auto u = up.dest + e * up.span + (merged ? up.span / 2 : 0);
            auto apply_scale = [&](unsigned first, unsigned end) {
                for (unsigned j = first; j < end; j++) {
                    if (scale[j] != 1) {
                        check(shift(u + j * s.k / 32, s.k / 32, scale[j] > 1 ? 1 : -1, true), "unsafe up scale");
                    }
                }
            };
            bool proposed = o.smooth && propose(down, w.data(), sums, n, u, scale);
            if (!gram && o.smooth) {
                std::vector<group_score> groups(s.f / 32);
                trial.resize(down.span);
                run(o, down, e, f, f.v.data(), w.data(), trial.data(), scale.data(), groups.data());
                bool accepted = false;
                for (unsigned j = 0; j < s.f; j += 32) {
                    auto & g = groups[j / 32];
                    r.base += g.base;
                    bool changed = std::any_of(scale.begin() + j, scale.begin() + j + 32, [](float x) { return x != 1; });
                    if (!changed || g.physical >= g.original || g.loss > g.base) {
                        r.loss += g.base;
                        r.physical += g.original;
                        continue;
                    }
                    apply_scale(j, j + 32);
                    for (size_t i = j / 32; i < down.span; i += s.f / 32) {
                        dst[i] = trial[i];
                    }
                    accepted = true;
                    r.loss += g.loss;
                    r.physical += g.physical;
                }
                r.scaled += accepted;
                if (!accepted) {
                    r.kept += down.rows;
                }
                up.validate(e);
                down.validate(e);
                continue;
            }
            auto baseline = run(o, down, e, f, f.v.data(), w.data(), dst);
            if (proposed && screen(o, down, e, w.data(), sums, n, scale)) {
                trial.resize(down.span);
                auto candidate = run(o, down, e, f, f.v.data(), w.data(), trial.data(), scale.data());
                // Exact exponent shifts leave the physical up error unchanged. Accept the pair only as a unit.
                if (candidate.physical < baseline.physical && candidate.loss <= baseline.loss) {
                    apply_scale(0, s.f);
                    std::copy(trial.begin(), trial.end(), dst);
                    up.validate(e);
                    baseline = candidate;
                    r.scaled++;
                }
            }
            r.add(baseline);
            down.validate(e);
        } catch (...) {
            errors[e] = std::current_exception();
        }
    }
    report total;
    if (shared) {
        total.count(*shared);
    }
    for (unsigned e = 0; e < s.experts; e++) {
        if (errors[e]) {
            std::rethrow_exception(errors[e]);
        }
        auto & r = reports[e];
        total.loss += r.loss;
        total.base += r.base;
        total.physical += r.physical;
        total.kept += r.kept;
        total.skipped += r.skipped;
        total.retries += r.retries;
        total.fallback += r.fallback;
        total.scaled += r.scaled;
        total.low += r.low;
    }
    std::vector<std::string> names   = { down.name };
    uint64_t                 samples = 0, outputs = 0;
    for (unsigned e = 0; e < s.experts; e++) {
        uint64_t n = gram ? d.counts[e] : stats->counts[e];
        samples += n;
        if (n >= 64) {
            outputs += s.k;
        }
        if (gu.counts && n >= (shared ? 128 : 64)) {
            outputs += 2 * s.f;
        }
    }
    if (gu.counts || o.smooth) {
        names.push_back(up.name);
    }
    if (gu.counts && gate) {
        names.push_back(gate->name);
    }
    fprintf(stderr, "layer %u: %.2fs, loss %.8g -> %.8g, physical %.8g, kept %llu rows, scaled %llu experts\n", l,
            elapsed(start), total.base, total.loss, total.physical, (unsigned long long) total.kept,
            (unsigned long long) total.scaled);
    return {
        { "layer",           l                                      },
        { "tensors",         names                                  },
        { "seconds",         elapsed(start)                         },
        { "base",            total.base                             },
        { "loss",            total.loss                             },
        { "samples",         samples                                },
        { "physical_mse",    outputs ? total.physical / outputs : 0 },
        { "physical_sse",    total.physical                         },
        { "kept_rows",       total.kept                             },
        { "skipped_experts", total.skipped                          },
        { "low_count",       total.low                              },
        { "retries",         total.retries                          },
        { "fallbacks",       total.fallback                         },
        { "scaled_pairs",    total.scaled                           }
    };
}
int refine(int argc, char ** argv) try {
    auto    start = clock::now();
    options o(argc, argv);
    auto &  a = o.args;
    output  out(a["--out"]), manifest(a["--out"] + ".manifest.json");
    weights src(a["--source"]), tpl(a["--template"]);
    auto    s = tpl.dims;
    check(tpl.number("general.file_type") == LLAMA_FTYPE_MOSTLY_CHIRAL_35, "expected Chiral-3.5 template");
    check(s == src.dims, "template/source model mismatch");
    check(o.pilot.empty() || *o.pilot.rbegin() < s.layers, "pilot layer outside trunk");
    common_imatrix im;
    if (a.count("--imatrix")) {
        check(tpl.str("quantize.imatrix.file") == std::filesystem::path(a.at("--imatrix")).filename().string().substr(0, 127),
              "template imatrix provenance mismatch");
    }
    if (o.kind == diag) {
        gguf_context_ptr meta(gguf_init_from_file(a["--imatrix"].c_str(), { true, nullptr }));
        check(bool(meta), "expected GGUF imatrix");
        for (auto key : { LLM_KV_IMATRIX_CHUNK_COUNT, LLM_KV_IMATRIX_CHUNK_SIZE }) {
            int i = gguf_find_key(meta.get(), key);
            check(i >= 0 && gguf_get_kv_type(meta.get(), i) == GGUF_TYPE_UINT32, "missing calibration dimensions");
        }
        for (unsigned l = 0; l < s.layers; l++) {
            auto prefix = "blk." + std::to_string(l) + ".ffn_down_exps.weight.";
            for (auto suffix : { "in_sum2", "counts" }) {
                auto i = gguf_find_tensor(meta.get(), (prefix + suffix).c_str());
                check(i >= 0 && gguf_get_tensor_type(meta.get(), i) == GGML_TYPE_F32, "missing F32 down statistics");
                auto ne = gguf_get_tensor_ne(meta.get(), i);
                check(ne[0] == (suffix[0] == 'c' ? 1 : s.f) && ne[1] == s.experts && ne[2] == 1 && ne[3] == 1,
                      "bad down imatrix dimensions");
            }
        }
        check(common_imatrix_load(a["--imatrix"], im) && !im.is_legacy && im.has_metadata &&
                  !im.datasets.empty() && im.chunk_count > 0 && im.chunk_size > 0 &&
                  tpl.str("quantize.imatrix.dataset") == std::filesystem::path(im.datasets.front()).filename().string().substr(0, 127) &&
                  tpl.number("quantize.imatrix.chunks_count") == uint32_t(im.chunk_count),
              "expected matching calibration GGUF imatrix");
    }
    std::unique_ptr<sidecar> gram;
    json                     m = {
        { "kind",            o.pilot.empty() ? "Release" : "pilot" },
        { "build",           llama_commit()                        },
        { "options",         a                                     },
        { "template_sha256", hex(tpl.file.sha())                   },
        { "source_sha256",   hex(src.file.sha())                   },
        { "panel",           128                                   },
        { "lambda",          .01                                   },
        { "sparse_lambda",   .05                                   },
        { "min_count",       64                                    }
    };
    if (a.count("--imatrix")) {
        m["imatrix_sha256"] = hex(mapping(a.at("--imatrix")).sha());
    }
    if (o.kind == diag) {
        m["calibration"] = im.datasets;
        m["chunks"] = im.chunk_count;
        m["chunk_size"] = im.chunk_size;
    } else {
        gram     = std::make_unique<sidecar>(a.at("--gram"), s, o.kind);
        auto & h = gram->h;
        m["ple_sha256"] = json::array();
        for (const auto & shard : gram->shards) {
            m["ple_sha256"].push_back(hex(shard));
        }
        m["parse_special"] = bool(h.special);
        m["gram_sha256"]        = hex(gram->file.sha());
        m["teacher_sha256"]     = hex(h.teacher);
        m["calibration_sha256"] = hex(h.dataset);
        m["tokens_sha256"]      = hex(h.tokens);
        m["gram_build"]         = std::string(h.build, strnlen(h.build, sizeof(h.build)));
        m["chunks"]             = h.chunks;
        m["chunk_size"]         = h.ctx;
        m["bos"]                = h.bos;
        m["special"]            = h.special;
    }
    out.put(tpl.file.data, tpl.file.size);
    mapping data(dup(out.fd), tpl.file.size, true);
    for (unsigned l = 0; l < s.layers; l++) {
        if (o.pilot.empty() || o.pilot.count(l)) {
            m["layers"].push_back(process(o, src, tpl, data, im, gram.get(), l));
        }
    }
    m["output_sha256"] = hex(data.sha());
    m["seconds"]       = elapsed(start);
    auto text          = m.dump(2) + "\n";
    manifest.put(text.data(), text.size());
    publish_pair(out, manifest);
    return 0;
} catch (const std::exception & ex) {
    fprintf(stderr, "chiral-refine: %s\n", ex.what());
    return 1;
}
}  // namespace chiral
