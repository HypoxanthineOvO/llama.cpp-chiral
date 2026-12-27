#include "../imatrix/chiral-gram.h"
#include "chiral-solver.h"
#include "common.h"

#include <spawn.h>
#include <sys/wait.h>

#include <fstream>
#include <nlohmann/json.hpp>
#include <random>

#ifdef CHIRAL_OPENBLAS
extern "C" int openblas_get_num_threads();
#endif

namespace chiral {
namespace fs = std::filesystem;

static void invoke(std::vector<std::string> args, bool success = true) {
    std::vector<char *> argv;
    for (auto & s : args) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);
    pid_t pid;
    check(posix_spawn(&pid, argv[0], nullptr, nullptr, argv.data(), environ) == 0, "spawn failed");
    int status;
    check(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && (WEXITSTATUS(status) == 0) == success,
          "unexpected CLI result");
}

static ggml_tensor *
add(ggml_context * ctx, gguf_context * g, const std::string & name, int k, int rows, int e, float value) {
    auto t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, rows, e);
    ggml_set_name(t, name.c_str());
    std::fill_n((float *) t->data, ggml_nelements(t), value);
    gguf_add_tensor(g, t);
    return t;
}

static void fixture(bool merged) {
    ggml_context_ptr mem(ggml_init({ 8 << 20, nullptr, false }));
    gguf_context_ptr src(gguf_init_empty()), im(gguf_init_empty());
    auto             c = src.get();
    gguf_set_val_str(c, "general.architecture", "qwen4exp");
    gguf_set_val_str(c, "general.name", "synthetic");
    const char * tokens[] = { "a", "b" };
    gguf_set_arr_str(c, "tokenizer.ggml.tokens", tokens, 2);
    for (auto key : { "block_count", "context_length", "embedding_length", "expert_count", "expert_used_count",
                      "attention.head_count", "attention.head_count_kv", "expert_feed_forward_length",
                      "feed_forward_length", "ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
                      "ssm.time_step_rank", "ssm.group_count", "hyper_connection.count", "hyper_connection.low_rank",
                      "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k" }) {
        gguf_set_val_u32(c, ("qwen4exp." + std::string(key)).c_str(), 2);
    }
    gguf_set_val_u32(c, "qwen4exp.nextn_predict_layers", 1);
    gguf_set_val_u32(c, "qwen4exp.embedding_length", 160);
    gguf_set_val_u32(c, "qwen4exp.context_length", 2048);
    gguf_set_val_u32(c, "qwen4exp.expert_feed_forward_length", 64);
    gguf_set_val_f32(c, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    uint32_t sections[4] = { 8, 8, 8, 0 };
    gguf_set_arr_data(c, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, sections, 4);
    const char * dataset = "synthetic.txt";
    gguf_set_arr_str(im.get(), "imatrix.datasets", &dataset, 1);
    gguf_set_val_u32(im.get(), "imatrix.chunk_count", 8);
    gguf_set_val_u32(im.get(), "imatrix.chunk_size", 512);
    gguf_set_val_str(im.get(), "general.type", "imatrix");
    add(mem.get(), c, "output_norm.weight", 160, 1, 1, 1);
    std::mt19937 gen(35);
    for (int l = 1; l >= 0; l--) {
        for (std::string kind : { "down", "gate", "up", "gate_up" }) {
            if (kind != "down" && merged != (kind == "gate_up")) {
                continue;
            }
            auto      name = "blk." + std::to_string(l) + ".ffn_" + kind + "_exps.weight";
            int       k = kind == "down" ? 64 : 160, rows = kind == "down" ? 160 : merged ? 128 : 64;
            ggml_type type = kind == "down" ? GGML_TYPE_BF16 : kind == "gate" ? GGML_TYPE_F32 : GGML_TYPE_F16;
            auto      t    = ggml_new_tensor_3d(mem.get(), type, k, rows, 2);
            ggml_set_name(t, name.c_str());
            std::vector<float> values(ggml_nelements(t));
            for (int i = 0; i < ggml_nelements(t); i++) {
                values[i] = std::normal_distribution<float>(0, .03f)(gen) * (kind == "down" && i % k % 8 == 1 ? 6 : 1);
            }
            if (type == GGML_TYPE_BF16) {
                ggml_fp32_to_bf16_row(values.data(), (ggml_bf16_t *) t->data, values.size());
            } else if (type == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(values.data(), (ggml_fp16_t *) t->data, values.size());
            } else {
                memcpy(t->data, values.data(), 4 * values.size());
            }
            gguf_add_tensor(c, t);
            auto sums = add(mem.get(), im.get(), name + ".in_sum2", k, 2, 1, 4096);
            if (kind == "down") {
                for (int i = 0; i < 2 * k; i++) {
                    ((float *) sums->data)[i] *= i % 3 == 0 ? 16.f : 1.f;
                }
            }
            add(mem.get(), im.get(), name + ".counts", 1, 2, 1, 4096);
        }
    }
    check(gguf_write_to_file(c, "src.gguf", false) && gguf_write_to_file(im.get(), "im.gguf", false), "fixture write");
}

static void verify(const std::string & file) {
    mapping original("fair.gguf"), data(file);
    check(original.size == data.size, "layout size");
    model                tpl("fair.gguf");
    auto                 c = tpl.ctx.get();
    std::vector<uint8_t> expected(original.data, original.data + original.size);
    size_t               changed = 0;
    for (int i = 0; i < gguf_get_n_tensors(c); i++) {
        std::string name = gguf_get_tensor_name(c, i);
        if (name.find("blk.0.ffn_") != 0) {
            continue;
        }
        check(gguf_get_tensor_type(c, i) == GGML_TYPE_CHIRAL_35, "Fair expert type");
        auto   off = gguf_get_data_offset(c) + gguf_get_tensor_offset(c, i), size = gguf_get_tensor_size(c, i);
        size_t row = gguf_get_tensor_ne(c, i)[0] / 32 * sizeof(block);
        for (size_t j = 0; j < size; j += row) {
            check(ggml_validate_row_data(GGML_TYPE_CHIRAL_35, data.data + off + j, row), "illegal scale");
        }
        changed += memcmp(original.data + off, data.data + off, size) != 0;
        memcpy(expected.data() + off, data.data + off, size);
    }
    check(changed && !memcmp(expected.data(), data.data, data.size), "non-target bytes changed or empty refinement");
    auto manifest = nlohmann::json::parse(std::ifstream(file + ".manifest.json"));
    auto layer    = manifest.at("layers")[0];
    if (manifest.at("options").at("--mode") == "diag") {
        check(layer.at("scaled_pairs") == 2, "pair not exercised");
        for (int i = 0; i < gguf_get_n_tensors(c); i++) {
            std::string name = gguf_get_tensor_name(c, i);
            if (name.find("blk.0.ffn_") != 0 || name.find("down") != std::string::npos) {
                continue;
            }
            auto offset = gguf_get_data_offset(c) + gguf_get_tensor_offset(c, i);
            int  rows   = gguf_get_tensor_ne(c, i)[1];
            for (int j = 0; j < 2 * rows; j++) {
                auto a     = (const block *) (original.data + offset) + j * 5;
                auto b     = (const block *) (data.data + offset) + j * 5;
                int  delta = b->scale - a->scale;
                if (name.find("gate") != std::string::npos && j % rows < 64) {
                    check(!delta, "gate scaled");
                }
                check(delta == 0 || std::abs(delta) == 8, "unexpected exponent");
                for (int t = 0; t < 5; t++) {
                    check(b[t].scale - a[t].scale == delta && !memcmp(&b[t].sel, &a[t].sel, 13),
                          "illegal paired shift");
                }
            }
        }
    }
    check(manifest.at("output_sha256") == hex(data.sha()) &&
              layer.at("loss").get<double>() <= layer.at("base").get<double>() * 1.000001,
          "bad manifest or regression");
}

static void grams(const std::string & on, bool merged, const std::string & kind) {
    collector g;
    common_params params;
    params.model.path = "src.gguf";
    params.prompt_file = "synthetic.txt";
    params.prompt = "synthetic";
    params.n_ctx = 1024;
    params.n_chunks = 4;
    params.cpuparams.n_threads = 4;
    params.parse_special = true;
    std::ofstream(params.prompt_file) << params.prompt;
    if (merged) {
        params.model.shards = { "control.gguf", "control.gguf" };
    }
    g.init(params, kind.c_str(), (kind + ".cgram").c_str());
    g.h.chunks = params.n_chunks;
    g.h.tokens = hash("tokens", 6);
    ggml_context_ptr ctx(ggml_init({ 8 << 20, nullptr, false }));
    auto             c        = ctx.get();
    auto             ids_raw  = ggml_new_tensor_2d(c, GGML_TYPE_I32, 5, 1024);
    auto             ids      = ggml_view_2d(c, ids_raw, 2, 1024, 20, 4);
    auto             up       = ggml_new_tensor_3d(c, GGML_TYPE_F32, 160, 1, 1024);
    auto             down_raw = ggml_new_tensor_3d(c, GGML_TYPE_F32, 65, 2, 1024);
    auto             down     = ggml_view_3d(c, down_raw, 64, 2, 1024, 260, 520, 0);
    std::mt19937     gen(35);
    for (int t = 0; t < 1024; t++) {
        auto route = (int32_t *) ids_raw->data + 5 * t + 1;
        route[0]   = t % 2;
        route[1]   = 1 - route[0];
        for (int j = 0; j < 160; j++) {
            ((float *) up->data)[160 * t + j] = gen() % 2 ? 1 : -1;
        }
        for (int e = 0; e < 2; e++) {
            for (int j = 0; j < 64; j++) {
                ((float *) down_raw->data)[130 * t + 65 * e + j] = (gen() % 2 ? 1 : -1) * (j % 3 == 0 ? 4 : 1);
            }
        }
    }
    auto wu = ggml_new_tensor_3d(c, GGML_TYPE_F32, 160, merged ? 128 : 64, 2);
    ggml_set_name(wu, merged ? "blk.0.ffn_gate_up_exps.weight" : "blk.0.ffn_up_exps.weight");
    auto u        = ggml_mul_mat_id(c, wu, up, ids);
    auto d        = ggml_mul_mat_id(c, ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 160, 2), down, ids);
    auto route    = (int32_t *) ids->data;
    route[1]      = route[0];
    bool rejected = false;
    try {
        collector copy = g;
        copy.collect(0, true, d);
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected, "duplicate expert id");
    route[1] = 1 - route[0];
    for (int i = 1; i <= 4; i++) {
        if (g.h.kind < down_full) {
            if (!merged && i == 1) {
                g.collect(0, false, u, true);
            }
            g.collect(0, false, u);
        }
        g.collect(0, true, d);
        if (i % 4 == 0) {
#ifdef CHIRAL_OPENBLAS
            openblas_set_num_threads(2);
#endif
            g.flush(i);
#ifdef CHIRAL_OPENBLAS
            check(openblas_get_num_threads() == 1, "flush did not reset OpenBLAS threads");
#endif
        }
    }
    g.save();
    sidecar loaded(g.path, g.h.dims, g.h.kind);
    check(loaded.shards.size() == size_t(merged) && (!merged || loaded.shards.front() == mapping("control.gguf").sha()),
          "teacher shard mismatch");
    auto &  v = loaded.layers[0][1];
    for (int e = 0; e < 2; e++) {
        check(v.counts[e] == 4096, "routing count");
        for (int j = 0; j < 64; j++) {
            int b = v.r.block, off = j / b * b * (b + 1) / 2 + j % b * (j % b + 1) / 2;
            check(v.matrix(e)[off + j % b] == 4096 * (j % 3 == 0 ? 16 : 1), "imatrix diagonal mismatch");
            double sum = 0;
            for (int t = 0; t < 1024; t++) {
                auto x = (float *) down_raw->data + t * 130 + 65 * (e ^ (t % 2));
                sum += double(x[j]) * x[j / b * b];
            }
            check(v.matrix(e)[off] == 4 * sum, "strided Gram mismatch");
        }
    }
    if (g.h.kind < down_full) {
        auto & a = loaded.layers[0][0];
        check(a.sums[0] == 4096 && a.sums[160] == 4096 && a.packed[0] == 4096, "broadcast Gram mismatch");
    }
    for (auto threads : { "1", "32" }) {
        auto file = kind + threads + ".gguf";
        invoke({ on,           "--chiral-refine",
                 "--source",   "src.gguf",
                 "--template", "fair.gguf",
                 "--mode",     kind,
                 "--gram",     g.path,
                 "--threads",  threads,
                 "--metric",   "physical",
                 "--solver",   kind == "down32" ? "fast" : "standard",
                 "--out",      file });
        verify(file);
        auto manifest = nlohmann::json::parse(std::ifstream(file + ".manifest.json"));
        check(manifest.at("parse_special") && manifest.at("chunks") == 4 && manifest.at("chunk_size") == 1024 &&
                  manifest.at("ple_sha256").size() == size_t(merged) &&
                  (!merged || manifest.at("ple_sha256")[0] == hex(loaded.shards.front())), "gram provenance");
    }
    check(mapping(kind + "1.gguf").sha() == mapping(kind + "32.gguf").sha(), "full determinism");
    if (kind == "hybrid") {
        invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf",
                 "--mode", kind, "--gram", g.path, "--smooth", "pow2", "--pilot-layers", "0", "--out", "pilot.gguf" });
        verify("pilot.gguf");
        invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf",
                 "--mode", kind, "--gram", g.path, "--smooth", "pow2", "--pilot-layers", "0", "--out", "no-im.gguf" });
        check(mapping("pilot.gguf").sha() == mapping("no-im.gguf").sha(), "Gram smoothing depends on old imatrix");
        auto m = nlohmann::json::parse(std::ifstream("pilot.gguf.manifest.json"));
        invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf",
                 "--mode", kind, "--gram", g.path, "--pilot-layers", "0", "--out", "plain.gguf" });
        mapping smooth("pilot.gguf"), plain("plain.gguf");
        model   tpl("fair.gguf");
        auto    ctx      = tpl.ctx.get();
        int     accepted = 0;
        for (int e = 0; e < 2; e++) {
            auto changed = [&](const char * name) {
                int    i      = gguf_find_tensor(ctx, name);
                size_t bytes  = gguf_get_tensor_size(ctx, i) / 2;
                auto   offset = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i) + bytes * e;
                return memcmp(smooth.data + offset, plain.data + offset, bytes) != 0;
            };
            bool up = changed("blk.0.ffn_up_exps.weight");
            check(up == changed("blk.0.ffn_down_exps.weight") && !changed("blk.0.ffn_gate_exps.weight"),
                  "partial paired update");
            accepted += up;
        }
        check(m.at("kind") == "pilot" && m.at("layers")[0].at("scaled_pairs") == accepted && accepted > 0,
              "hybrid smoothing");
    }
    std::ofstream(g.path, std::ios::app).put('x');
    invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf", "--mode",
             kind, "--gram", g.path, "--out", "bad.gguf" },
           false);
    check(!fs::exists("bad.gguf") && !fs::exists("bad.gguf.manifest.json"), "published invalid gram");
}

static void rejected_pair(const std::string & on) {
    // An exactly represented down tensor cannot improve, even with nonuniform activation sums.
    block seed{ 80, 0, {} };
    float values[32];
    ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float(&seed, values, 32);
    for (const char * path : { "src.gguf", "fair.gguf" }) {
        model m(path);
        auto c = m.ctx.get();
        auto i = gguf_find_tensor(c, "blk.0.ffn_down_exps.weight");
        auto offset = gguf_get_data_offset(c) + gguf_get_tensor_offset(c, i);
        mapping data(open(path, O_RDWR), fs::file_size(path), true);
        if (gguf_get_tensor_type(c, i) == GGML_TYPE_BF16) {
            std::fill_n((ggml_bf16_t *) (data.data + offset), 2 * 160 * 64, ggml_fp32_to_bf16(values[0]));
        } else {
            std::fill_n((block *) (data.data + offset), 2 * 160 * 2, seed);
        }
    }
    invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf",
             "--mode", "diag", "--smooth", "pow2", "--out", "rejected.gguf" });
    mapping tpl("fair.gguf"), out("rejected.gguf");
    check(tpl.size == out.size && !memcmp(tpl.data, out.data, tpl.size), "rejected pair changed template bytes");
}

static void publication() {
    output model("conflict.gguf"), manifest("conflict.gguf.manifest.json");
    std::ofstream(manifest.path) << "existing";
    bool failed = false;
    try {
        publish_pair(model, manifest);
    } catch (const std::exception &) {
        failed = true;
    }
    check(failed && !fs::exists(model.path) && mapping(manifest.path).sha() == hash("existing", 8), "publication rollback");
}

static void frequent_expert() {
    constexpr int n = 68970;
    collector g;
    g.path = "frequent.cgram";
    g.h.kind = expert32;
    g.h.dims = { 1, 1, 1, 32, 32, {} };
    g.h.ctx = n;
    g.h.chunks = 1;
    g.h.teacher = g.h.dataset = g.h.tokens = hash("test", 4);
    g.layers.resize(1);
    g.probe.resize(1);
    ggml_context_ptr ctx(ggml_init({ 24 << 20, nullptr, false }));
    auto ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n);
    auto x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 32, 1, n);
    auto w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 32, 32, 1);
    std::fill_n((int *) ids->data, n, 0);
    std::fill_n((float *) x->data, 32 * n, .1f);
    auto node = ggml_mul_mat_id(ctx.get(), w, x, ids);
    g.collect(0, false, node, true);
    g.collect(0, false, node);
    g.collect(0, true, node);
    g.flush(1);
    g.save();
    sidecar loaded(g.path, g.h.dims, expert32);
    check(std::abs(loaded.layers[0][0].sums[0] - n * double(.1f) * .1f) < 1e-4, "inaccurate expert sum");
}

static void integration(const std::string & on, const std::string & off, bool merged) {
    fixture(merged);
    invoke({ (fs::path(on).parent_path() / "llama-imatrix").string(), "-m", "src.gguf", "--in-file", "im.gguf", "-o",
             "on.gguf" });
    invoke({ (fs::path(off).parent_path() / "llama-imatrix").string(), "-m", "src.gguf", "--in-file", "im.gguf", "-o",
             "off.gguf" });
    check(mapping("on.gguf").sha() == mapping("off.gguf").sha(), "default imatrix bytes differ");
    invoke({ on, "--imatrix", "im.gguf", "src.gguf", "fair.gguf", "CHIRAL_35", "1" });
    invoke({ off, "--imatrix", "im.gguf", "src.gguf", "control.gguf", "CHIRAL_35", "1" });
    check(mapping("fair.gguf").sha() == mapping("control.gguf").sha(), "Fair bytes differ");
    for (auto threads : { "1", "32" }) {
        std::string file = std::string(threads) + ".gguf";
        invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf",
                 "--mode", "diag", "--smooth", "pow2", "--threads", threads, "--out", file });
        verify(file);
    }
    check(mapping("1.gguf").sha() == mapping("32.gguf").sha(), "thread mismatch");
    auto original = mapping("fair.gguf").sha();
    invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf", "--mode",
             "diag", "--out", "fair.gguf" },
           false);
    check(mapping("fair.gguf").sha() == original, "overwrote template");
    invoke({ on, "--chiral-refine", "--source", "src.gguf", "--template", "fair.gguf", "--imatrix", "im.gguf", "--mode",
             "diag", "--pilot-layers", "1", "--out", "invalid.gguf" },
           false);
    check(!fs::exists("invalid.gguf"), "NextN selected as trunk");
    if (merged) {
        grams(on, true, "expert32");
        grams(on, true, "down32");
    } else {
        grams(on, false, "hybrid");
        grams(on, false, "down-full");
        publication();
        frequent_expert();
    }
    rejected_pair(on);
}

template <typename T> static void equivalence() {
    T y = 0, ys = 0, wrong = 0, clamped = 0, ref = 0;
    for (int i = 0; i < 64; i++) {
        T    g = .1 + i * .04, u = .8 + i * .03, d = .01 + .003 * i, s = i % 2 ? .5 : 2;
        auto silu = [](T x) {
            return x / (1 + std::exp(-x));
        };
        y += d * silu(g) * u;
        ys += (d / s) * silu(g) * (u * s);
        wrong += (d / s) * silu(g * s) * u;
        ref += d * silu(g) * std::min(T(2), u);
        clamped += (d / s) * silu(g) * std::min(T(2), u * s);
    }
    double tol = sizeof(T) == 8 ? 1e-12 : 1e-5;
    check(std::abs(y - ys) <= tol * y && std::abs(wrong - y) > .01 && std::abs(ref - clamped) > .01,
          "SwiGLU equivalence");
    T base = 0, actual = 0, bad = 0, ssm = 0, norm = 0;
    T scales[2] = { .5, 2 };
    for (int h = 0; h < 16; h++) {
        int p = h / 8;
        T   x = 1 + p, gate = 1 / (1 + std::exp(-.1 * h)), o = h + .2;
        base += o * x * gate;
        actual += (o / scales[p]) * (x * scales[p]) * gate;
        bad += (o / scales[h % 2]) * (x * scales[p]) * gate;
        T gamma = .7 + h * .01;
        ssm += (o / scales[p]) * (gamma * scales[p]) * x;
        norm += o * gamma * x;
    }
    check(std::abs(actual - base) <= tol * base && std::abs(base - bad) > .01 && std::abs(ssm - norm) <= tol * norm,
          "GQA or norm mapping");
}

static void sparse_score() {
    constexpr int k = 96;
    std::vector<float> gram(k * (k + 1) / 2), w(k), scale(k, 1);
    for (int i = 0; i < k; i++) {
        w[i] = .03f * std::cos(.19 * i);
        scale[i] = i % 5 == 0 ? 2 : 1;
    }
    block seed[3]{}, out[3];
    ggml_quantize_chunk(GGML_TYPE_CHIRAL_35, w.data(), seed, 0, 1, k, nullptr);
    for (int n : { 160, 96 }) {
        std::fill(gram.begin(), gram.end(), .95f * n);
        for (int i = 0; i < k; i++) {
            gram[i * (i + 1) / 2 + i] = n;
        }
        factor f(k, k, gram.data(), n);
        check(f.b == (n == 160 ? 32 : 1), "unexpected sparse solver");
        for (bool scaled : { false, true }) {
            auto r = optimize(f, f.v.data(), w.data(), 1, seed, out, scaled ? scale.data() : nullptr, false, false);
            float decoded[k];
            ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float(out, decoded, k);
            double sum = 0, energy = 0;
            for (int i = 0; i < k; i++) {
                double error = decoded[i] * (scaled ? scale[i] : 1) - w[i];
                sum += error;
                energy += error * error;
            }
            double expected = .95 * sum * sum + .05 * energy;
            check(std::abs(r.physical - expected) < 1e-5 * expected, "lost cross-block covariance");
        }
    }
}

static void factors() {
    block mixed[2] = {
        { 100, 0, {} },
        { 247, 0, {} }
    };
    check(!shift(mixed, 2, 1, true) && mixed[0].scale == 100, "partial channel update");
    constexpr int       n = 96;
    std::vector<double> a(n * n), r;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            a[i * n + j] = (i == j) + .01;
        }
    }
    r = a;
    check(reverse_cholesky(r.data(), n), "SPD rejected");
    double cost = 0, decomposed = 0;
    for (int i = 0; i < n; i++) {
        double projected = 0;
        for (int j = 0; j < n; j++) {
            cost += sin(i) * a[i * n + j] * sin(j);
            projected += sin(j) * r[j * n + i];
        }
        decomposed += projected * projected;
        for (int j = i / 32 * 32; j < i / 32 * 32 + 32; j++) {
            int    end   = i / 32 * 32 + 32;
            double schur = 0;
            for (int t = i / 32 * 32; t < end; t++) {
                schur += r[i * n + t] * r[j * n + t];
            }
            check(std::abs(schur - ((i == j) + .01 / (1 + .01 * (n - end)))) < 1e-10, "Schur complement");
        }
    }
    check(std::abs(cost - decomposed) < 1e-10, "energy decomposition");
    std::vector<float> packed(n * (n + 1) / 2);
    for (int i = 0; i < n; i++) {
        packed[i * (i + 1) / 2 + i] = 1;
    }
    check(factor(n, n, packed.data(), 0).fallbacks == 1 && factor(n, n, packed.data(), 64).b == 1 &&
              factor(n, n, packed.data(), 128).b == 32,
          "sparse buckets");
    packed[1] = 1.1f;
    factor retry(n, n, packed.data(), 4096);
    check(retry.retries == 1 && !retry.fallbacks, "damping retry");
    packed[1] = 100;
    factor bad(n, n, packed.data(), 512);
    check(bad.retries == 1 && bad.fallbacks == 1 && bad.r[1] == 0, "damping fallback");
    packed[1]   = NAN;
    bool caught = false;
    try {
        factor invalid(n, n, packed.data(), 256);
    } catch (const std::exception &) {
        caught = true;
    }
    check(caught, "nonfinite moment accepted");
}

static double objective(block b, const double * z, const double * a) {
    float x[32];
    ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float(&b, x, 32);
    double loss = 0;
    for (int i = 0; i < 32; i++) {
        for (int j = 0; j < 32; j++) {
            loss += (x[i] - z[i]) * a[i * 32 + j] * (x[j] - z[j]);
        }
    }
    return loss;
}

static void solver() {
    auto   decode = ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float;
    double z[32], a[1024];
    for (int i = 0; i < 32; i++) {
        z[i] = std::cos(i * .3);
        for (int j = 0; j < 32; j++) {
            a[i * 32 + j] = (i == j) + .03;
        }
    }
    block pair[2]{};
    for (int c = 0; c < 256; c++) {
        auto & b = pair[1];
        b.scale  = c;
        b.sel    = 228;
        for (int j = 0; j < 12; j++) {
            b.qs[j] = j * 17;
        }
        check(ggml_validate_row_data(GGML_TYPE_CHIRAL_35, &b, 14) == (c < 248), "scale validation");
        if (c >= 248) {
            continue;
        }
        for (int m : { -1, 1 }) {
            auto tmp = b;
            bool ok  = shift(&tmp, 1, m, true);
            check(ok == (c == 0 || (c >= 8 && c + 8 * m >= 8 && c + 8 * m <= 247)), "exponent guard");
            if (ok) {
                float x[32], y[32];
                decode(&b, x, 32);
                decode(&tmp, y, 32);
                for (int j = 0; j < 32; j++) {
                    check(y[j] == std::ldexp(x[j], m), "inexact exponent shift");
                }
            } else {
                check(tmp.scale == b.scale, "partial update");
            }
        }
        if (!c) {
            continue;
        }
        for (int h = 0; h < 4; h++) {
            double levels[8];
            for (int j = 0; j < 8; j++) {
                block tmp{};
                tmp.scale = c;
                tmp.sel   = h;
                tmp.qs[0] = j;
                float x[32];
                decode(&tmp, x, 32);
                levels[j] = x[0];
                check(nearest(c, h, x[0]) == j, "codebook decode mismatch");
            }
            for (double target : z) {
                int k = nearest(c, h, target);
                for (double value : levels) {
                    check(std::abs(levels[k] - target) <= std::abs(value - target) + 1e-10,
                          "coordinate exhaustive mismatch");
                }
            }
        }
        auto best    = b;
        best.scale   = best_scale(b, z, a, false);
        double value = objective(best, z, a);
        for (int j = 0; j <= 247; j++) {
            auto trial  = b;
            trial.scale = j;
            check(value <= objective(trial, z, a) + 1e-10, "exhaustive scale mismatch");
        }
        auto result = solve_chiral(b, z, a, false);
        check(objective(result, z, a) <= objective(b, z, a) + 1e-10, "solver regression");
    }
}

static void panels() {
    constexpr int      k = 2048, rows = 128;
    std::vector<float> gram(k * (k + 1) / 2), w(rows * k);
    std::mt19937       gen(35);
    for (int i = 0; i < k; i++) {
        for (int j = 0; j <= i; j++) {
            gram[i * (i + 1) / 2 + j] = i == j ? 6400 : 32;
        }
    }
    for (auto & x : w) {
        x = std::normal_distribution<float>(0, .03f)(gen);
    }
    std::vector<block> seed(rows * k / 32);
    ggml_quantize_chunk(GGML_TYPE_CHIRAL_35, w.data(), seed.data(), 0, rows, k, nullptr);
    factor   f(k, k, gram.data(), 6400);
    uint64_t count = 0;
    double   start = omp_get_wtime();
#pragma omp parallel for reduction(+ : count)
    for (int i = 0; i < 64; i++) {
        std::vector<block> out(seed.size());
        auto               r = optimize(f, f.v.data(), w.data(), rows, seed.data(), out.data(), nullptr, true, false);
        if (r.loss <= r.base && r.physical > 0) {
            count += out.size();
        }
    }
    check(count == 64 * seed.size(), "panel objective regression");
    double rate = count / (omp_get_wtime() - start);
    printf("%d-column protected panels, 32 threads %.0f blocks/s\n", k, rate);
}

static void benchmark(int threads) {
    init_threads(threads);
    constexpr int n = 256;
    double        a[n][1024], z[n][32];
    block         seeds[n];
    std::mt19937  gen(35);
    for (int i = 0; i < n; i++) {
        float w[32];
        for (int j = 0; j < 32; j++) {
            w[j] = z[i][j] = std::normal_distribution<double>(0, .03)(gen);
            for (int t = 0; t < 32; t++) {
                a[i][j * 32 + t] = (j == t) + .02;
            }
        }
        ggml_quantize_chunk(GGML_TYPE_CHIRAL_35, w, &seeds[i], 0, 1, 32, nullptr);
    }
    uint64_t sum   = 0;
    int      count = 131072 * threads;
    auto     start = clock::now();
#pragma omp parallel for reduction(+ : sum)
    for (int i = 0; i < count; i++) {
        int  j = i % n;
        auto b = solve_chiral(seeds[j], z[j], a[j], false);
        sum += b.scale + b.sel;
    }
    double rate = count / elapsed(start);
    printf("standard solver %d threads %.0f blocks/s, checksum %llu\n", threads, rate, (unsigned long long) sum);
}
}  // namespace chiral
int main(int argc, char ** argv) try {
    using namespace chiral;
    init_threads(4);
    equivalence<float>();
    equivalence<double>();
    factors();
    sparse_score();
    solver();
    auto on = fs::canonical(argv[0]).parent_path() / "llama-quantize";
    auto off =
        argc > 1 ? fs::canonical(argv[1]) : on.parent_path().parent_path().parent_path() / "off/bin/llama-quantize";
    for (bool merged : { false, true }) {
        char dir[] = "chiral-test-XXXXXX";
        check(mkdtemp(dir), "temp directory");
        fs::current_path(dir);
        integration(on, off, merged);
        fs::current_path("..");
        fs::remove_all(dir);
    }
    benchmark(1);
    benchmark(32);
    panels();
    puts("PASS");
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "test failed: %s\n", e.what());
    return 1;
}
