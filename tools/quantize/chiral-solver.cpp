#include "chiral-solver.h"

#include "chiral-sidecar.h"

#include <numeric>

namespace chiral {
static void decode(const block * src, float * dst, int n) {
    static const auto fn = ggml_get_type_traits(GGML_TYPE_CHIRAL_35)->to_float;
    fn(src, dst, n);
}

bool shift(block * row, int n, int m, bool apply) {
    for (int j = 0; j < n; j++) {
        int c = row[j].scale;
        if (c && (c < 8 || c + 8 * m < 8 || c + 8 * m > 247)) {
            return false;
        }
    }
    if (apply) {
        for (int j = 0; j < n; j++) {
            if (row[j].scale) {
                row[j].scale += 8 * m;
            }
        }
    }
    return true;
}

static int code(block b, int i) {
    auto q = b.qs + 3 * (i / 8);
    return ((q[0] | q[1] << 8 | q[2] << 16) >> (3 * (i % 8))) & 7;
}

static void pack(block & b, int group, int h, const int * codes) {
    b.sel    = (b.sel & ~(3 << (2 * group))) | (h << (2 * group));
    int bits = 0;
    for (int j = 0; j < 8; j++) {
        bits |= codes[j] << (3 * j);
    }
    for (int j = 0; j < 3; j++) {
        b.qs[3 * group + j] = bits >> (8 * j);
    }
}

struct tables {
    double           level[248][4][8]{}, mid[248][4][7]{}, d[248]{};
    std::vector<int> family[2];

    tables() {
        int codes[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        for (int c = 1; c <= 247; c++) {
            d[c] = std::ldexp(c < 8 ? c : 8 + (c & 7), c < 8 ? -17 : (c >> 3) - 18);
            family[c % 4 == 0].push_back(c);
            block b{};
            b.scale = c;
            for (int h = 0; h < 4; h++) {
                pack(b, h, h, codes);
            }
            float x[32];
            decode(&b, x, 32);
            for (int h = 0; h < 4; h++) {
                for (int j = 0; j < 8; j++) {
                    level[c][h][j] = x[h * 8 + j];
                }
                for (int j = 0; j < 7; j++) {
                    mid[c][h][j] = (x[h * 8 + j] + x[h * 8 + j + 1]) * 0.5;
                }
            }
        }
    }
};

static const tables & codebook() {
    static const tables lut;
    return lut;
}

int nearest(int c, int h, double t) {
    auto m = codebook().mid[c][h];
    int  k = t > m[3] ? 4 : 0;
    k += t > m[k + 1] ? 2 : 0;
    return k + (t > m[k]);
}

static double dot(const double * x, const double * y, int n = 32) {
    double sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int j = 0; j < n; j++) {
        sum += x[j] * y[j];
    }
    return sum;
}

static double evaluate(block b, const double * z, const double * a, double * q, double * g) {
    float x[32];
    decode(&b, x, 32);
    double u[32];
    for (int i = 0; i < 32; i++) {
        q[i] = x[i];
        u[i] = q[i] - z[i];
    }
    for (int i = 0; i < 32; i++) {
        g[i] = dot(a + 32 * i, u);
    }
    return dot(u, g);
}

int best_scale(block seed, const double * z, const double * a, bool fast) {
    const auto & lut   = codebook();
    int          best  = 0;
    double       score = 0;
    for (int f = 0; f < 2; f++) {
        if (fast && f != (seed.scale % 4 == 0)) {
            continue;
        }
        auto & list = lut.family[f];
        double l[32], al[32];
        int    c = list.front();
        for (int j = 0; j < 32; j++) {
            l[j] = lut.level[c][(seed.sel >> (2 * (j / 8))) & 3][code(seed, j)] / lut.d[c];
        }
        for (int j = 0; j < 32; j++) {
            al[j] = dot(a + j * 32, l);
        }
        double aa = dot(l, al), b = dot(z, al);
        if (!(aa > 0)) {
            continue;
        }
        auto it = std::lower_bound(list.begin(), list.end(), b / aa, [&lut](int i, double v) { return lut.d[i] < v; });
        auto consider = [&](int i) {
            double d = lut.d[i], loss = d * (aa * d - 2 * b);
            if (loss < score || (loss == score && (i == seed.scale || (best != seed.scale && i < best)))) {
                best  = i;
                score = loss;
            }
        };
        if (it != list.end()) {
            consider(*it);
        }
        if (it != list.begin()) {
            consider(*std::prev(it));
        }
    }
    return best;
}

block solve_chiral(block seed, const double * z, const double * a, bool fast) {
    const auto & lut = codebook();
    check(seed.scale < 248, "illegal Chiral scale");
    if (!seed.scale) {
        seed = {};
    }
    double q[32], g[32], q2[32], g2[32];
    double original = evaluate(seed, z, a, q, g);
    check(std::isfinite(original), "nonfinite block objective");
    block  best = seed, trial = seed;
    double loss = original;
    if (!trial.scale) {
        double peak = 0;
        for (int i = 0; i < 32; i++) {
            peak = std::max(peak, std::abs(z[i]));
        }
        if (!peak) {
            return seed;
        }
        trial.scale = std::min<int>(247, std::lower_bound(lut.d + 1, lut.d + 248, peak / 31) - lut.d);
    }
    for (int t = 0; t < 4; t++) {
        int h = (trial.sel >> (2 * t)) & 3, k[8];
        for (int j = 0; j < 8; j++) {
            k[j] = nearest(trial.scale, h, z[8 * t + j]);
        }
        pack(trial, t, h, k);
    }
    double alt = evaluate(trial, z, a, q2, g2);
    if (alt < loss) {
        loss = alt;
        best = trial;
    }
    trial       = best;
    trial.scale = best_scale(best, z, a, fast);
    if (!trial.scale) {
        trial = {};
    }
    double scaled = evaluate(trial, z, a, q, g);
    if (scaled > loss || (scaled == loss && trial.scale != best.scale)) {
        trial = best;
        evaluate(trial, z, a, q, g);
    }
    int c = trial.scale;
    if (!c) {
        return trial;
    }
    for (int t = 0; t < 4; t++) {
        int    start = t * 8, h0 = (trial.sel >> (2 * t)) & 3;
        double delta_best = 0, update[8]{}, target[8];
        int    win[8]{}, selector = h0;
        for (int j = 0; j < 8; j++) {
            int i     = start + j;
            target[j] = a[i * 33] > 0 ? q[i] - g[i] / a[i * 33] : q[i];
        }
        for (int h = 0; h < 4; h++) {
            if (h == h0) {
                continue;
            }
            for (int remap = fast; remap <= 1; remap++) {
                double delta[8];
                int    k[8];
                for (int j = 0; j < 8; j++) {
                    k[j]     = remap ? nearest(c, h, target[j]) : code(trial, start + j);
                    delta[j] = lut.level[c][h][k[j]] - q[start + j];
                }
                double diff = 2 * dot(delta, g + start, 8);
                for (int j = 0; j < 8; j++) {
                    diff += delta[j] * dot(a + (start + j) * 32 + start, delta, 8);
                }
                if (diff < delta_best) {
                    delta_best = diff;
                    selector   = h;
                    std::copy_n(k, 8, win);
                    std::copy_n(delta, 8, update);
                }
            }
        }
        if (delta_best < 0) {
            pack(trial, t, selector, win);
            for (int j = 0; j < 8; j++) {
                q[start + j] += update[j];
            }
            for (int j = 0; j < 32; j++) {
                g[j] += dot(a + j * 32 + start, update, 8);
            }
        }
    }
    for (int t = 0; t < 4; t++) {
        int h = (trial.sel >> (2 * t)) & 3, k[8];
        for (int j = 0; j < 8; j++) {
            int i = t * 8 + j;
            k[j]  = code(trial, i);
            if (a[33 * i] <= 0) {
                continue;
            }
            int    v = nearest(c, h, q[i] - g[i] / a[33 * i]);
            double d = lut.level[c][h][v] - q[i];
            if (d * (2 * g[i] + d * a[33 * i]) < 0) {
                k[j] = v;
                for (int p = 0; p < 32; p++) {
                    g[p] += d * a[i * 32 + p];
                }
            }
        }
        pack(trial, t, h, k);
    }
    if (evaluate(trial, z, a, q, g) < loss) {
        best = trial;
    }
    check(ggml_validate_row_data(GGML_TYPE_CHIRAL_35, &best, sizeof(best)), "invalid solved block");
    return best;
}

// Eliminate future columns first so C = R R^T in the original wire order.
bool reverse_cholesky(double * r, int n) {
    double lo = 1e100, hi = 0;
    for (int i = n - 1; i >= 0; i--) {
        for (int j = n - 1; j >= i; j--) {
            double x = r[i * n + j] - dot(r + i * n + j + 1, r + j * n + j + 1, n - j - 1);
            if (j == i) {
                if (!(x > 0 && std::isfinite(x))) {
                    return false;
                }
                double d     = sqrt(x);
                lo           = std::min(lo, d);
                hi           = std::max(hi, d);
                r[i * n + i] = d;
            } else {
                r[i * n + j] = x / r[j * n + j];
            }
        }
        std::fill_n(r + i * n, i, 0.);
    }
    return lo >= 1e-5 * hi;
}

factor::factor(int width, int block, const float * packed, uint64_t n, const float * sums, bool shared) :
    k(width),
    b(!packed || n < 128    ? 1 :
      !shared && n < 2u * k ? 32 :
                              block),
    raw_b(packed ? block : 1),
    r(k * b),
    raw(k * raw_b),
    schur(k * 32),
    v(k) {
    if (n < 64) {
        fallbacks++;
        return;
    }
    for (int i = 0; i < k; i++) {
        auto off = size_t(i / raw_b) * raw_b * (raw_b + 1) / 2 + (i % raw_b) * (i % raw_b + 1) / 2;
        for (int j = 0; j <= i % raw_b; j++) {
            float x = (packed ? packed[off + j] : sums[i]) / n;
            check(std::isfinite(x), "nonfinite moment");
            raw[i * raw_b + j] = raw[(i - i % raw_b + j) * raw_b + i % raw_b] = x;
        }
        v[i] = diagonal(i);
        check(v[i] >= 0, "negative variance");
    }
    double mu = std::accumulate(v.begin(), v.end(), 0.) / k;
    if (mu <= 0) {
        fallbacks++;
        return;
    }
    std::vector<double> tmp(b * b), sd(b);
    double              rho = std::min(.5, double(b) / (n + b));
    for (int t = 0; t < k; t += b) {
        bool   ok     = false;
        double lambda = n < 2u * k ? .05 : .01;
        for (int attempt = 0; attempt < 2; attempt++, lambda *= 10) {
            for (int i = 0; i < b; i++) {
                double val = v[t + i];
                sd[i]      = sqrt(val + lambda * std::max(val, .01 * mu) + 1e-6 * mu);
                for (int j = 0; j <= i; j++) {
                    tmp[j * b + i] = i == j ? 1 : (1 - rho) * raw[(t + i) * raw_b + t % raw_b + j] / (sd[i] * sd[j]);
                }
            }
            if (reverse_cholesky(tmp.data(), b)) {
                ok = true;
                break;
            }
            if (!attempt) {
                retries++;
            }
        }
        if (!ok) {
            fallbacks++;
            std::fill(tmp.begin(), tmp.end(), 0.);
            for (int j = 0; j < b; j++) {
                tmp[j * b + j] = 1;
            }
        }
        std::copy(tmp.begin(), tmp.end(), r.begin() + t * b);
        for (int i = 0; i < b; i++) {
            if (v[t + i] > 0) {
                v[t + i] = sd[i] * sd[i];
            }
            if (b == 1) {
                schur[(t + i) * 32 + t % 32] = 1;
                continue;
            }
            for (int j = i / 32 * 32; j < i / 32 * 32 + 32; j++) {
                int p                        = std::max(i, j);
                schur[(t + i) * 32 + j % 32] = dot(tmp.data() + i * b + p, tmp.data() + j * b + p, 32 - p % 32);
            }
        }
    }
}

struct scratch {
    std::vector<float> p, err, prefix, baseline, work;

    void reset(size_t n) {
        p.resize(n);
        err.resize(n);
        prefix.assign(n, 0);
        baseline.resize(n);
        work.resize(n);
    }
};

// The same factors score both complete rows, including all cross-panel terms.
static void transform(const factor & f, int rows, const float * e, float * dst, bool physical) {
    int k = f.k, b = physical ? f.raw_b : f.b;
    if (b == 1) {
        for (int i = 0; i < rows * k; i++) {
            dst[i] = e[i] * (physical ? f.raw[i % k] : 1);
        }
        return;
    }
    for (int j = 0; j < k; j += b) {
        auto matrix = (physical ? f.raw : f.r).data() + j * b;
        if (physical) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, b, b, 1, e + j, k, matrix, b, 0, dst + j, k);
        } else {
            for (int i = 0; i < rows; i++) {
                std::copy_n(e + i * k + j, b, dst + i * k + j);
            }
            cblas_strmm(CblasRowMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, rows, b, 1, matrix, b,
                        dst + j, k);
        }
    }
}

static double energy(const float * x, int k) {
    double v = 0;
    for (int i = 0; i < k; i++) {
        v += double(x[i]) * x[i];
    }
    return v;
}

result optimize(const factor & f,
                const float *  var,
                const float *  w,
                int            rows,
                const block *  base,
                block *        out,
                const float *  scale,
                bool           protect,
                bool           fast,
                group_score *  groups) {
    thread_local scratch s;
    int                  k = f.k, b = f.b;
    result               stats;
    s.reset(k * rows);
    auto p = s.p.data(), e = s.err.data(), prefix = s.prefix.data(), baseline = s.baseline.data(), work = s.work.data();
    double mean     = 0;
    int    positive = 0;
    for (int i = 0; i < k; i++) {
        if (var[i] > 0) {
            mean += var[i];
            positive++;
        }
    }
    if (!positive) {
        std::copy_n(base, rows * k / 32, out);
        stats.kept = rows;
        return stats;
    }
    mean /= positive;
    decode(base, baseline, rows * k);
    for (int row = 0; row < rows; row++) {
        int    off  = row * k;
        double maxp = 0;
        for (int j = 0; j < k; j += 256) {
            int    n     = std::min(k - j, 256);
            double sigma = 2 * energy(w + off + j, n) / n;
            for (int i = off + j; i < off + j + n; i++) {
                double v = var[i - off];
                double weight =
                    protect ? (v + .05 * mean) * sqrt(sigma + double(w[i]) * w[i]) : std::max(v, mean * 1e-6);
                double a = sqrt(std::max(weight, 1e-30));
                p[i]     = a;
                maxp     = std::max(maxp, a);
            }
        }
        check(std::isfinite(maxp) && maxp > 0, "nonfinite row weight");
        for (int j = 0; j < k; j++) {
            int i = off + j;
            p[i] /= maxp;
            baseline[i] = (baseline[i] - w[i]) * p[i];
        }
    }
    for (int panel = 0; panel < k; panel += 128) {
        int end = std::min(k, panel + 128);
        for (int j = panel; j < end; j += 32) {
            bool live = false;
            for (int i = j; i < j + 32; i++) {
                live |= var[i] > 0 && f.diagonal(i) > 0;
            }
            for (int row = 0; row < rows; row++) {
                int    off = row * k + j;
                auto & dst = out[off / 32];
                dst        = base[off / 32];
                if (live) {
                    alignas(64) double a[1024], weight[32], z[32], h[32]{};
                    for (int i = 0; i < 32; i++) {
                        // Solve h B = prefix. The propagated error remains relative to the unshifted weight.
                        if (b > 32) {
                            double v = prefix[off + i];
                            for (int t = 0; t < i; t++) {
                                v -= h[t] * f.r[(j + t) * b + j + i];
                            }
                            h[i] = v / f.r[(j + i) * b + j + i];
                        }
                        double m  = scale ? scale[j + i] : 1;
                        weight[i] = p[off + i] * m;
                        z[i]      = (w[off + i] - h[i] / p[off + i]) / m;
                    }
                    // The diagonal panel of R gives the Schur complement, not a slice of C.
                    for (int i = 0; i < 32; i++) {
                        for (int t = 0; t < 32; t++) {
                            a[i * 32 + t] = weight[i] * weight[t] * f.schur[(j + i) * 32 + t];
                        }
                    }
                    dst = solve_chiral(dst, z, a, fast);
                }
                decode(&dst, e + off, 32);
                for (int i = 0; i < 32; i++) {
                    e[off + i] = (e[off + i] * (scale ? scale[j + i] : 1) - w[off + i]) * p[off + i];
                }
            }
            if (b > 32 && j + 32 < end) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, end - j - 32, 32, 1, e + j, k,
                            f.r.data() + j * k + j + 32, k, 1, prefix + j + 32, k);
            }
        }
        if (b > 32 && end < k) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, k - end, end - panel, 1, e + panel, k,
                        f.r.data() + panel * k + end, k, 1, prefix + end, k);
        }
    }
    if (groups) {
        check(f.raw_b == 1 && scale, "group scores require diagonal smoothing");
        for (int i = 0; i < rows * k; i++) {
            auto & g = groups[(i % k) / 32];
            double weight = f.diagonal(i % k) / (double(p[i]) * p[i]);
            g.base += double(baseline[i]) * baseline[i];
            g.loss += double(e[i]) * e[i];
            g.original += double(baseline[i]) * baseline[i] * weight;
            g.physical += double(e[i]) * e[i] * weight;
        }
    }
    transform(f, rows, baseline, work, false);
    transform(f, rows, e, prefix, false);
    for (int i = 0; i < rows; i++) {
        int    off    = i * k;
        double before = energy(work + off, k), after = energy(prefix + off, k);
        check(std::isfinite(before) && std::isfinite(after), "nonfinite row loss");
        stats.base += before;
        if (!scale && after >= before) {
            std::copy_n(base + off / 32, k / 32, out + off / 32);
            std::copy_n(baseline + off, k, e + off);
            after = before;
            stats.kept++;
        }
        stats.loss += after;
    }
    for (int i = 0; i < rows * k; i++) {
        e[i] /= p[i];
        if (var != f.v.data()) {
            float v = f.diagonal(i % k);
            e[i] *= v > 0 ? sqrt(var[i % k] / v) : 0;
        }
    }
    transform(f, rows, e, work, true);
    for (int i = 0; i < rows * k; i++) {
        stats.physical += double(work[i]) * e[i];
    }
    check(std::isfinite(stats.physical), "nonfinite physical loss");
    return stats;
}
}  // namespace chiral
