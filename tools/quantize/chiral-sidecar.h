#pragma once
#include "build-info.h"
#include "ggml-cpp.h"

#if defined(__APPLE__) && !defined(CHIRAL_OPENBLAS)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <fcntl.h>
#include <omp.h>
#include <hash/hash.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef CHIRAL_OPENBLAS
extern "C" void openblas_set_num_threads(int);
#endif

namespace chiral {
inline void single_thread_blas() {
#ifdef CHIRAL_OPENBLAS
    openblas_set_num_threads(1);
#endif
}

inline void init_threads(int n) {
    single_thread_blas();
    omp_set_num_threads(n);
}

inline void check(bool ok, const char * msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

using clock = std::chrono::steady_clock;

inline double elapsed(clock::time_point t) {
    return std::chrono::duration<double>(clock::now() - t).count();
}

using digest = std::array<unsigned char, 32>;

inline digest hash(const void * p, size_t n) {
    return hash_sha256(p, n);
}

inline std::string hex(const digest & d) {
    std::string s;
    for (auto b : d) {
        s += "0123456789abcdef"[b >> 4];
        s += "0123456789abcdef"[b & 15];
    }
    return s;
}

struct mapping {
    size_t    size;
    uint8_t * data;

    mapping(int fd, size_t n, bool write) : size(n) {
        data = (uint8_t *) mmap(nullptr, n, PROT_READ | (write ? PROT_WRITE : 0), MAP_SHARED, fd, 0);
        close(fd);
        check(data != MAP_FAILED, "mmap failed");
    }

    explicit mapping(const std::string & p) :
        mapping(open(p.c_str(), O_RDONLY), std::filesystem::file_size(p), false) {}

    mapping(const mapping &) = delete;

    ~mapping() { munmap(data, size); }

    digest sha() const { return hash(data, size); }
};

struct output {
    std::string path, tmp;
    int         fd;

    explicit output(std::string p) : path(p), tmp(p + ".XXXXXX") {
        check(!std::filesystem::exists(path), "output already exists");
        fd = mkstemp(tmp.data());
        check(fd >= 0, "cannot create temporary file");
    }

    output(const output &) = delete;

    ~output() {
        if (fd >= 0) {
            close(fd);
        }
        if (!tmp.empty()) {
            unlink(tmp.c_str());
        }
    }

    void put(const void * p, size_t n) {
        while (n) {
            auto k = write(fd, p, n);
            check(k > 0, "write failed");
            p = (const char *) p + k;
            n -= k;
        }
    }

    void publish() {
        check(fsync(fd) == 0, "fsync failed");
        check(link(tmp.c_str(), path.c_str()) == 0, "cannot publish output without replacing an existing file");
    }
};

inline void publish_pair(output & model, output & manifest) {
    model.publish();
    try {
        manifest.publish();
    } catch (...) {
        check(unlink(model.path.c_str()) == 0, "manifest publication and model rollback failed");
        throw;
    }
}

enum mode : uint32_t { hybrid, expert32, down_full, down32, diag };

inline mode parse_mode(const std::string & s) {
    if (s == "hybrid") {
        return hybrid;
    }
    if (s == "expert32") {
        return expert32;
    }
    if (s == "down-full") {
        return down_full;
    }
    if (s == "down32") {
        return down32;
    }
    if (s == "diag") {
        return diag;
    }
    throw std::runtime_error("expected hybrid, expert32, down-full, down32 or diag");
}

struct shape {
    uint32_t layers, experts, top, k, f;
    digest   identity;

    bool operator==(const shape & s) const {
        return layers == s.layers && experts == s.experts && top == s.top && k == s.k && f == s.f &&
               identity == s.identity;
    }
};

struct model {
    gguf_context_ptr ctx;
    shape            dims{};

    std::string str(const char * key) const {
        auto id = gguf_find_key(ctx.get(), key);
        check(id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_STRING, key);
        return gguf_get_val_str(ctx.get(), id);
    }

    uint32_t number(const char * key, bool optional = false) const {
        auto id = gguf_find_key(ctx.get(), key);
        if (optional && id < 0) {
            return 0;
        }
        check(id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_UINT32, key);
        return gguf_get_val_u32(ctx.get(), id);
    }

    explicit model(const std::string & p) : ctx(gguf_init_from_file(p.c_str(), { true, nullptr })) {
        auto c = ctx.get();
        check(c && gguf_find_key(c, "split.count") < 0 && str("general.architecture") == "qwen4exp",
              "expected single qwen4exp GGUF");
        check(gguf_find_key(c, "prism.hadamard.version") < 0, "unsupported online transform");
        auto blocks = number("qwen4exp.block_count");
        auto next   = number("qwen4exp.nextn_predict_layers", true);
        check(blocks > next && blocks - next <= gguf_get_n_tensors(c), "invalid trunk length");
        auto l = blocks - next;
        auto e = number("qwen4exp.expert_count");
        auto uniform = [&](const char * key) {
            auto i = gguf_find_key(c, key);
            if (i < 0 || gguf_get_kv_type(c, i) != GGUF_TYPE_ARRAY) {
                return number(key);
            }
            check(gguf_get_arr_type(c, i) == GGUF_TYPE_UINT32 && gguf_get_arr_n(c, i) >= l, key);
            auto values = (const uint32_t *) gguf_get_arr_data(c, i);
            for (unsigned j = 1; j < l; j++) {
                check(values[j] == values[0], "nonuniform MoE trunk");
            }
            return values[0];
        };
        auto t = uniform("qwen4exp.expert_used_count");
        auto i = gguf_find_tensor(c, "blk.0.ffn_down_exps.weight");
        check(i >= 0 && t > 0 && t <= e && e <= INT_MAX, "invalid routing metadata");
        auto ne = gguf_get_tensor_ne(c, i);
        check(ne[0] > 0 && ne[1] > 0 && ne[2] == e && ne[3] == 1 && ne[0] % 32 == 0 && ne[1] % 32 == 0 &&
                  ne[0] <= INT_MAX / ne[0] && ne[1] <= INT_MAX / ne[1],
              "invalid or unaddressable expert dimensions");
        check(number("qwen4exp.embedding_length") == ne[1], "embedding dimension mismatch");
        if (gguf_find_key(c, "qwen4exp.expert_feed_forward_length") >= 0) {
            check(uniform("qwen4exp.expert_feed_forward_length") == ne[0], "expert dimension mismatch");
        }
        std::string              id = str("general.name");
        std::vector<std::string> ple;
        for (int64_t t = 0; t < gguf_get_n_tensors(c); t++) {
            std::string name = gguf_get_tensor_name(c, t);
            if (name.find(".ple_") != std::string::npos) {
                name.append((const char *) gguf_get_tensor_ne(c, t), 4 * sizeof(int64_t));
                ple.push_back(name);
            }
        }
        std::sort(ple.begin(), ple.end());
        for (auto & item : ple) {
            id += item;
        }
        auto tok = gguf_find_key(c, "tokenizer.ggml.tokens");
        check(tok >= 0 && gguf_get_kv_type(c, tok) == GGUF_TYPE_ARRAY && gguf_get_arr_type(c, tok) == GGUF_TYPE_STRING,
              "missing tokenizer");
        for (size_t j = 0; j < gguf_get_arr_n(c, tok); j++) {
            id += '\0';
            id += gguf_get_arr_str(c, tok, j);
        }
        dims = { l, e, t, uint32_t(ne[1]), uint32_t(ne[0]), hash(id.data(), id.size()) };
    }
};

// Little-endian private format. The header is followed by one digest per extra model file.
// Each record precedes counts, optional GU sums and row-packed lower triangles.
// Records are in trunk order, GU before down. A SHA-256 of all prior bytes terminates the file.
struct header {
    uint32_t magic = 0x4d524743, version = 2, endian = 0x01020304;
    mode     kind = hybrid;
    shape    dims{};
    uint32_t chunks = 0, ctx = 0, bos = 0, special = 0;
    digest   teacher{}, dataset{}, tokens{};
    uint32_t shards = 0, reserved = 0;
    char     build[52] = {};
};

static_assert(sizeof(header) == 240);

struct record {
    uint32_t layer, down, width, block, matrices, reserved;
    uint64_t offset, bytes;
};

static_assert(sizeof(record) == 40);

inline record layout(const header & h, unsigned l, bool down, uint64_t pos) {
    auto     s = h.dims;
    unsigned k = down ? s.f : s.k, b = h.kind == expert32 || h.kind == down32 ? 32 : k,
             m      = !down && h.kind == hybrid ? 1 : s.experts;
    uint64_t values = uint64_t(k) * (b + 1) / 2 * m + (!down ? uint64_t(k) * s.experts : 0);
    return { l, down, k, b, m, 0, pos + sizeof(record), 8ull * s.experts + 4 * values };
}

struct view {
    record           r{};
    const uint64_t * counts = nullptr;
    const float *    sums   = nullptr;
    const float *    packed = nullptr;

    const float * matrix(unsigned e) const {
        return packed + (r.matrices == 1 ? 0 : size_t(e) * r.width * (r.block + 1) / 2);
    }
};

struct sidecar {
    mapping                          file;
    header                           h;
    std::vector<digest>              shards;
    std::vector<std::array<view, 2>> layers;

    sidecar(const std::string & p, const shape & s, mode expected) : file(p) {
        check(file.size >= sizeof(h) + 32, "short gram");
        memcpy(&h, file.data, sizeof(h));
        check(h.magic == header{}.magic && h.version == header{}.version && h.endian == 0x01020304 && h.kind == expected &&
                  expected < diag && h.dims == s && h.chunks > 0 && h.ctx > 0 &&
                  uint64_t(h.chunks) * h.ctx <= INT_MAX && h.bos <= 1 && h.special <= 1 &&
                  h.teacher != digest{} && h.dataset != digest{} && h.tokens != digest{},
              "gram metadata mismatch");
        auto sum = hash(file.data, file.size - 32);
        check(!memcmp(file.data + file.size - 32, sum.data(), 32), "gram checksum mismatch");
        check(h.shards < UINT16_MAX && h.shards <= (file.size - sizeof(h) - 32) / sizeof(digest), "bad shard list");
        shards.resize(h.shards);
        size_t pos = sizeof(h);
        for (auto & d : shards) {
            memcpy(d.data(), file.data + pos, d.size());
            check(d != digest{}, "missing shard digest");
            pos += d.size();
        }
        layers.resize(s.layers);
        for (unsigned l = 0; l < s.layers; l++) {
            for (int d = h.kind >= down_full; d < 2; d++) {
                auto r = layout(h, l, d, pos);
                check(r.offset <= file.size - 32 && r.bytes <= file.size - 32 - r.offset &&
                          !memcmp(&r, file.data + pos, sizeof(r)),
                      "gram index mismatch");
                auto     counts = (const uint64_t *) (file.data + r.offset);
                auto     data   = (const float *) (counts + s.experts);
                uint64_t n      = 0;
                for (unsigned e = 0; e < s.experts; e++) {
                    check(counts[e] <= h.chunks * h.ctx &&
                              (d == 0 || !layers[l][0].counts || layers[l][0].counts[e] == counts[e]),
                          "inconsistent gram counts");
                    n += counts[e];
                }
                check(n == uint64_t(h.ctx) * h.chunks * s.top, "incomplete gram coverage");
                pos         = r.offset + r.bytes;
                auto packed = data + (d ? 0 : size_t(s.experts) * r.width);
                for (auto v = data; v < (const float *) (file.data + pos); ++v) {
                    check(std::isfinite(*v) && (v >= packed || *v >= 0), "invalid gram value");
                }
                for (unsigned m = 0; m < r.matrices; m++) {
                    double diff = 0, norm = 0;
                    auto x = packed + size_t(m) * r.width * (r.block + 1) / 2;
                    for (unsigned j = 0; j < r.width; j++) {
                        auto diagonal = x[j % r.block];
                        check(diagonal >= 0, "negative Gram diagonal");
                        if (!d && h.kind == expert32) {
                            double sum = data[size_t(m) * r.width + j];
                            diff += (sum - diagonal) * (sum - diagonal);
                            norm += sum * sum;
                        }
                        x += j % r.block + 1;
                    }
                    check(diff <= 1e-6 * norm, "conditional variance relative L2 exceeds 1e-3");
                }
                layers[l][d] = { r, counts, data, packed };
            }
        }
        check(pos == file.size - 32, "unexpected gram data");
    }
};
}  // namespace chiral
