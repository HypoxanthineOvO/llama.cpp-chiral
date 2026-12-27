#pragma once
#include "../quantize/chiral-sidecar.h"
struct common_params;

namespace chiral {
struct bucket {
    std::vector<float> samples, gram;
    void               flush(unsigned width, unsigned block);
};

struct layer {
    std::vector<bucket>   bins;
    std::vector<uint64_t> counts;
    std::vector<double>   sums;
    uint64_t              tokens = 0;
};

struct collector {
    header                             h;
    std::vector<digest>                shards;
    std::string                        path;
    std::vector<std::array<layer, 2>>  layers;
    std::vector<uint8_t>               xbuf, ibuf;
    std::vector<std::array<digest, 2>> probe;
    clock::time_point                  start  = clock::now();
    size_t                             calls  = 0;
    bool                               failed = false;
    void                               init(const common_params & p, const char * kind, const char * out);
    void                               collect(unsigned l, bool down, ggml_tensor * node, bool gate = false);
    void                               flush(unsigned chunks);
    void                               save();
};
}  // namespace chiral
