#pragma once
#include <cstdint>
#include <vector>

namespace chiral {
struct block {
    uint8_t scale, sel, qs[12];
};

static_assert(sizeof(block) == 14);
bool  shift(block * row, int n, int m, bool apply);
int   nearest(int c, int h, double target);
int   best_scale(block seed, const double * z, const double * a, bool fast);
block solve_chiral(block seed, const double * z, const double * a, bool fast);
bool  reverse_cholesky(double * r, int n);

struct factor {
    int                k, b, raw_b, retries = 0, fallbacks = 0;
    std::vector<float> r, raw, schur, v;
    float diagonal(int i) const { return raw[i * raw_b + i % raw_b]; }
    factor(int k, int block, const float * packed, uint64_t n, const float * sums = nullptr, bool shared = false);
};

struct result {
    double   loss = 0, physical = 0, base = 0;
    uint64_t kept = 0;
};

struct group_score {
    double base = 0, loss = 0, original = 0, physical = 0;
};

result optimize(const factor & f,
                const float *  var,
                const float *  w,
                int            rows,
                const block *  base,
                block *        out,
                const float *  scale,
                bool           protect,
                bool           fast,
                group_score *  groups = nullptr);
int    refine(int argc, char ** argv);
}  // namespace chiral
