#pragma once

#include "common-arch.cuh"

#include <cstdlib>

struct chiral_35_policy {
    bool enable_wide_load;
    bool enable_down_2warp;
    bool enable_gate_2row;
    int  mmq_j_slack_pct;
};

inline chiral_35_policy chiral_35_tuning_policy(int cc, int nsm) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || defined(GGML_USE_HGGC)
    GGML_UNUSED(cc);
    GGML_UNUSED(nsm);
    return {};
#else
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return {};
    }

    const auto read_override = [](const char * name, int limit) {
        const char * value = std::getenv(name);
        if (!value || !*value) {
            return -1;
        }
        int result = 0;
        for (; *value; ++value) {
            if (*value < '0' || *value > '9') {
                return -1;
            }
            result = 10*result + (*value - '0');
            if (result > limit) {
                return -1;
            }
        }
        return result;
    };
    static const bool disabled = read_override("GGML_CUDA_CHIRAL_OPT_DISABLE", 1) == 1;
    static const int gate = read_override("GGML_CUDA_CHIRAL_GATE_2ROW", 1);
    static const int slack = read_override("GGML_CUDA_CHIRAL_J_SLACK", 50);
    if (disabled) {
        return {};
    }

    // Put exact SM counts before the architecture default (nsm == 0).
    static constexpr struct {
        int  cc;
        int  nsm;
        bool gate_2row;
        int  j_slack_pct;
    } tuning[] = {
        { GGML_CUDA_CC_ADA_LOVELACE, 0, true, 0 },
        { GGML_CUDA_CC_BLACKWELL,    0, true, 0 },
    };

    chiral_35_policy policy = { true, true, false, 0 };
    for (const auto & row : tuning) {
        if (row.cc == cc && (row.nsm == 0 || row.nsm == nsm)) {
            policy.enable_gate_2row = row.gate_2row;
            policy.mmq_j_slack_pct = row.j_slack_pct;
            break;
        }
    }
    if (gate >= 0) {
        policy.enable_gate_2row = gate != 0;
    }
    if (slack >= 0) {
        policy.mmq_j_slack_pct = slack;
    }
    return policy;
#endif
}
