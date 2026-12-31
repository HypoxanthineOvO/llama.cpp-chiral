#include "../src/llama-ext.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static int n_failed = 0;

static void check(bool cond, const std::string & msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++n_failed;
    }
}

static bool match_blk_suffix(const std::string & tname, const char * suffix, int & il) {
    int pos = 0;
    if (sscanf(tname.c_str(), "blk.%d.%n", &il, &pos) == 1 && pos > 0) {
        return tname.compare((size_t) pos, std::string::npos, suffix) == 0;
    }
    return false;
}

static bool expected_use_more_bits(int i_layer, int n_layers) {
    return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2;
}

struct mock_model_guard {
    llama_model * model = nullptr;
    quantize_state_impl * qs = nullptr;
    llama_model_quantize_params params;

    mock_model_guard(const llama_quant_model_desc & desc, llama_ftype ftype = LLAMA_FTYPE_MOSTLY_CHIRAL_45_M) {
        model = llama_quant_model_from_metadata(&desc);
        params = llama_model_quantize_default_params();
        params.ftype = ftype;
        qs = llama_quant_init(model, &params);
    }

    ~mock_model_guard() {
        llama_quant_free(qs);
        llama_model_free(model);
    }
};

static ggml_tensor * make_tensor_2d(ggml_context * ctx, const std::string & name, int64_t ne0, int64_t ne1) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(t, name.c_str());
    return t;
}

static ggml_tensor * make_tensor_3d(ggml_context * ctx, const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_set_name(t, name.c_str());
    return t;
}

static ggml_tensor * make_tensor_1d(ggml_context * ctx, const std::string & name, int64_t ne0) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_set_name(t, name.c_str());
    return t;
}

static void test_ftype_metadata() {
    check(ggml_ftype_to_ggml_type(GGML_FTYPE_MOSTLY_CHIRAL_45_M) == GGML_TYPE_CHIRAL_45,
          "ggml_ftype_to_ggml_type(GGML_FTYPE_MOSTLY_CHIRAL_45_M) == GGML_TYPE_CHIRAL_45");
    check(llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_45_M) == GGML_TYPE_CHIRAL_45,
          "llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_45_M) == GGML_TYPE_CHIRAL_45");
    check(llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_45) == GGML_TYPE_CHIRAL_45,
          "llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_45) == GGML_TYPE_CHIRAL_45");
    check(llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_35) == GGML_TYPE_CHIRAL_35,
          "llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_CHIRAL_35) == GGML_TYPE_CHIRAL_35");

    const char * name = llama_ftype_name(LLAMA_FTYPE_MOSTLY_CHIRAL_45_M);
    check(name != nullptr && std::strcmp(name, "CHIRAL_45 - Medium") == 0,
          std::string("llama_ftype_name(CHIRAL_45_M) expected 'CHIRAL_45 - Medium', got '") + (name ? name : "null") + "'");
    check(LLAMA_FTYPE_MOSTLY_CHIRAL_45_M == 146, "LLAMA_FTYPE_MOSTLY_CHIRAL_45_M enum value is 146");
}

static void test_moe_qwen4exp_41() {
    const int n_layer = 41;
    llama_quant_model_desc desc = {
        /*.architecture  =*/ "qwen4exp",
        /*.n_embd        =*/ 2048,
        /*.n_ff          =*/ 512,
        /*.n_layer       =*/ (uint32_t) n_layer,
        /*.n_head        =*/ 16,
        /*.n_head_kv     =*/ 2,
        /*.n_expert      =*/ 256,
        /*.n_embd_head_k =*/ 256,
        /*.n_embd_head_v =*/ 256,
    };

    const ggml_init_params init_params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(init_params));

    std::vector<ggml_tensor *> tensors;
    tensors.push_back(make_tensor_2d(ctx.get(), "token_embd.weight", 2048, 248320));
    tensors.push_back(make_tensor_2d(ctx.get(), "output.weight", 2048, 248320));
    tensors.push_back(make_tensor_2d(ctx.get(), "output_hc_down.weight", 8192, 256));
    tensors.push_back(make_tensor_2d(ctx.get(), "output_hc_up.weight", 256, 8192));

    for (int i = 0; i < n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        tensors.push_back(make_tensor_3d(ctx.get(), p + "ffn_down_exps.weight", 512, 2048, 256));
        tensors.push_back(make_tensor_3d(ctx.get(), p + "ffn_up_exps.weight", 2048, 512, 256));
        tensors.push_back(make_tensor_3d(ctx.get(), p + "ffn_gate_exps.weight", 2048, 512, 256));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_down_shexp.weight", 512, 2048));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_gate_shexp.weight", 2048, 512));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_up_shexp.weight", 2048, 512));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "hc_ffn_down.weight", 8192, 256));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "hc_ffn_inject.weight", 8192, 4));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "hc_attn_down.weight", 8192, 256));
        tensors.push_back(make_tensor_2d(ctx.get(), p + "hc_attn_inject.weight", 8192, 4));
        if ((i + 1) % 4 == 0 || i == n_layer - 1) {
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_q.weight", 2048, 4096));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_k.weight", 2048, 512));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_v.weight", 2048, 512));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_output.weight", 4096, 2048));
        } else {
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_qkv.weight", 2048, 8192));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_gate.weight", 2048, 4096));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_beta.weight", 2048, 32));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_alpha.weight", 2048, 32));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_out.weight", 4096, 2048));
        }
    }

    const std::set<int> expected_q6_layers = {
        0, 1, 2, 3, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 35, 36, 37, 38, 39, 40
    };

    for (llama_ftype ft : { LLAMA_FTYPE_MOSTLY_CHIRAL_35, LLAMA_FTYPE_MOSTLY_CHIRAL_45, LLAMA_FTYPE_MOSTLY_CHIRAL_45_M }) {
        mock_model_guard mg(desc, ft);
        const ggml_type def = llama_ftype_get_default_type(ft);
        std::vector<ggml_type> out(tensors.size());
        llama_quant_compute_types(mg.qs, ft, tensors.data(), out.data(), tensors.size());

        std::set<int> promoted_down;
        for (size_t idx = 0; idx < tensors.size(); ++idx) {
            const std::string tname = ggml_get_name(tensors[idx]);
            const ggml_type got = out[idx];

            int il = -1;
            if (match_blk_suffix(tname, "ffn_down_exps.weight", il)) {
                if (ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M && expected_q6_layers.count(il)) {
                    check(got == GGML_TYPE_Q6_K, "qwen4exp CHIRAL_45_M " + tname + " should be Q6_K, got " + ggml_type_name(got));
                    promoted_down.insert(il);
                } else {
                    check(got == def, "qwen4exp " + tname + " should keep default type, got " + ggml_type_name(got));
                    if (got == GGML_TYPE_Q6_K) {
                        promoted_down.insert(il);
                    }
                }
            } else if (tname.find("ffn_up_exps.weight") != std::string::npos ||
                       tname.find("ffn_gate_exps.weight") != std::string::npos) {
                check(got == def, "qwen4exp " + tname + " should stay at default type");
            } else if (tname == "output.weight" ||
                       tname.find("ffn_down_shexp.weight") != std::string::npos ||
                       tname.find("attn_v.weight") != std::string::npos ||
                       tname.find("hc_ffn_down.weight") != std::string::npos ||
                       tname.find("hc_ffn_inject.weight") != std::string::npos) {
                check(got == GGML_TYPE_Q6_K, "qwen4exp " + tname + " should be Q6_K");
            } else if (tname.find("ssm_beta.weight") != std::string::npos ||
                       tname.find("ssm_alpha.weight") != std::string::npos) {
                check(got == GGML_TYPE_Q8_0, "qwen4exp " + tname + " should be Q8_0");
            } else {
                check(got == GGML_TYPE_Q4_K, "qwen4exp " + tname + " should be Q4_K");
            }
        }

        if (ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M) {
            check(promoted_down == expected_q6_layers, "qwen4exp CHIRAL_45_M promoted layers match exact 21-layer set");
            printf("qwen4exp 41L MoE CHIRAL_45_M promoted ffn_down_exps (%zu/%d):", promoted_down.size(), n_layer);
            for (int l : promoted_down) {
                printf(" %d", l);
            }
            printf("\n");
        } else {
            check(promoted_down.empty(), "qwen4exp CHIRAL_35/CHIRAL_45 must not promote ffn_down_exps");
        }
    }
}

static void test_moe_layer_counts() {
    for (int n_layer : { 24, 32, 48, 64, 80 }) {
        llama_quant_model_desc desc = {
            /*.architecture  =*/ "qwen35moe",
            /*.n_embd        =*/ 2048,
            /*.n_ff          =*/ 512,
            /*.n_layer       =*/ (uint32_t) n_layer,
            /*.n_head        =*/ 16,
            /*.n_head_kv     =*/ 2,
            /*.n_expert      =*/ 128,
            /*.n_embd_head_k =*/ 128,
            /*.n_embd_head_v =*/ 128,
        };
        const ggml_init_params init_params = { 32 * 1024 * 1024, nullptr, true };
        ggml_context_ptr ctx(ggml_init(init_params));

        std::vector<ggml_tensor *> tensors;
        for (int i = 0; i < n_layer; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            tensors.push_back(make_tensor_3d(ctx.get(), p + "ffn_down_exps.weight", 512, 2048, 128));
            tensors.push_back(make_tensor_3d(ctx.get(), p + "ffn_up_exps.weight", 2048, 512, 128));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_down_shexp.weight", 512, 2048));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_gate.weight", 2048, 2048));
        }

        mock_model_guard mg(desc, LLAMA_FTYPE_MOSTLY_CHIRAL_45_M);
        std::vector<ggml_type> out(tensors.size());
        llama_quant_compute_types(mg.qs, LLAMA_FTYPE_MOSTLY_CHIRAL_45_M, tensors.data(), out.data(), tensors.size());

        int n_promoted = 0;
        for (size_t idx = 0; idx < tensors.size(); ++idx) {
            const std::string tname = ggml_get_name(tensors[idx]);
            int il = -1;
            if (match_blk_suffix(tname, "ffn_down_exps.weight", il)) {
                const ggml_type exp = expected_use_more_bits(il, n_layer) ? GGML_TYPE_Q6_K : GGML_TYPE_CHIRAL_45;
                check(out[idx] == exp, "qwen35moe " + std::to_string(n_layer) + "L " + tname + " got " + ggml_type_name(out[idx]));
                if (out[idx] == GGML_TYPE_Q6_K) { ++n_promoted; }
            } else if (tname.find("ffn_up_exps.weight") != std::string::npos) {
                check(out[idx] == GGML_TYPE_CHIRAL_45, "qwen35moe up_exps stays CHIRAL_45");
            } else if (tname.find("ffn_down_shexp.weight") != std::string::npos) {
                check(out[idx] == GGML_TYPE_Q6_K, "qwen35moe down_shexp stays Q6_K");
            } else if (tname.find("attn_gate.weight") != std::string::npos) {
                check(out[idx] == GGML_TYPE_Q4_K, "qwen35moe attn_gate protected at Q4_K");
            }
        }
        check(n_promoted == n_layer / 2,
              "qwen35moe " + std::to_string(n_layer) + "L should promote half of ffn_down_exps");
    }
}

static void test_dense_qwen35_hybrid() {
    for (int n_layer : { 24, 32, 48, 64, 65, 80 }) {
        llama_quant_model_desc desc = {
            /*.architecture  =*/ "qwen35",
            /*.n_embd        =*/ 5120,
            /*.n_ff          =*/ 17408,
            /*.n_layer       =*/ (uint32_t) n_layer,
            /*.n_head        =*/ 24,
            /*.n_head_kv     =*/ 4,
            /*.n_expert      =*/ 0,
            /*.n_embd_head_k =*/ 256,
            /*.n_embd_head_v =*/ 256,
        };
        const ggml_init_params init_params = { 64 * 1024 * 1024, nullptr, true };
        ggml_context_ptr ctx(ggml_init(init_params));

        std::vector<ggml_tensor *> tensors;
        tensors.push_back(make_tensor_2d(ctx.get(), "token_embd.weight", 5120, 248320));
        tensors.push_back(make_tensor_2d(ctx.get(), "output.weight", 5120, 248320));

        // Verify tensor_allows_quantization exclusions on sensitive hybrid tensors across all 3 ftypes.
        std::vector<ggml_tensor *> disallowed = {
            make_tensor_1d(ctx.get(), "output_norm.weight", 5120),
            make_tensor_1d(ctx.get(), "blk.0.attn_norm.weight", 5120),
            make_tensor_1d(ctx.get(), "blk.0.ssm_norm.weight", 128),
            make_tensor_2d(ctx.get(), "blk.0.ssm_conv1d.weight", 4, 10240),
            make_tensor_1d(ctx.get(), "blk.0.ssm_a", 48),
            make_tensor_2d(ctx.get(), "blk.0.ssm_a.weight", 48, 32),
            make_tensor_1d(ctx.get(), "blk.0.ssm_dt.bias", 48),
            make_tensor_2d(ctx.get(), "blk.0.ssm_dt.weight", 48, 32),
        };
        std::vector<ggml_tensor *> allowed_gates = {
            make_tensor_2d(ctx.get(), "blk.0.ssm_beta.weight", 5120, 48),
            make_tensor_2d(ctx.get(), "blk.0.ssm_alpha.weight", 5120, 48),
            make_tensor_2d(ctx.get(), "blk.0.ssm_beta_alpha.weight", 5120, 96),
            make_tensor_2d(ctx.get(), "blk.0.ssm_ba.weight", 5120, 96),
        };

        for (int i = 0; i < n_layer; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            if ((i + 1) % 4 == 0) {
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_q.weight", 5120, 12288));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_k.weight", 5120, 1024));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_v.weight", 5120, 1024));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_output.weight", 6144, 5120));
            } else {
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_qkv.weight", 5120, 10240));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "attn_gate.weight", 5120, 6144));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_beta.weight", 5120, 48));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_alpha.weight", 5120, 48));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_beta_alpha.weight", 5120, 96));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_ba.weight", 5120, 96));
                tensors.push_back(make_tensor_2d(ctx.get(), p + "ssm_out.weight", 6144, 5120));
            }
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_gate.weight", 5120, 17408));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_up.weight", 5120, 17408));
            tensors.push_back(make_tensor_2d(ctx.get(), p + "ffn_down.weight", 17408, 5120));
        }

        for (llama_ftype ft : { LLAMA_FTYPE_MOSTLY_CHIRAL_35, LLAMA_FTYPE_MOSTLY_CHIRAL_45, LLAMA_FTYPE_MOSTLY_CHIRAL_45_M }) {
            mock_model_guard mg(desc, ft);
            const ggml_type def = llama_ftype_get_default_type(ft);

            for (ggml_tensor * dt : disallowed) {
                check(!llama_quant_tensor_allows_quantization(mg.qs, dt),
                      std::string("qwen35 must NOT quantize ") + ggml_get_name(dt));
            }
            for (ggml_tensor * gt : allowed_gates) {
                check(llama_quant_tensor_allows_quantization(mg.qs, gt),
                      std::string("qwen35 MUST allow quantizing ") + ggml_get_name(gt) + " to Q8_0");
            }

            std::vector<ggml_type> out(tensors.size());
            llama_quant_compute_types(mg.qs, ft, tensors.data(), out.data(), tensors.size());

            // Also verify tensor-order independence on reversed list.
            std::vector<ggml_tensor *> rev(tensors.rbegin(), tensors.rend());
            std::vector<ggml_type> out_rev(rev.size());
            llama_quant_compute_types(mg.qs, ft, rev.data(), out_rev.data(), rev.size());
            std::reverse(out_rev.begin(), out_rev.end());
            check(out == out_rev, "qwen35 type assignment must be invariant to tensor ordering");

            std::vector<int> promoted_down, promoted_v, promoted_o, promoted_ssm_out;
            for (size_t idx = 0; idx < tensors.size(); ++idx) {
                const std::string tname = ggml_get_name(tensors[idx]);
                const ggml_type got = out[idx];
                int il = -1;
                if (tname == "output.weight") {
                    check(got == GGML_TYPE_Q6_K, "qwen35 output.weight should be Q6_K");
                } else if (tname.find(".ssm_beta.weight") != std::string::npos ||
                           tname.find(".ssm_alpha.weight") != std::string::npos ||
                           tname.find(".ssm_beta_alpha.weight") != std::string::npos ||
                           tname.find(".ssm_ba.weight") != std::string::npos) {
                    check(got == GGML_TYPE_Q8_0, "qwen35 " + tname + " should be Q8_0");
                } else if (tname.find(".attn_qkv.weight") != std::string::npos ||
                           tname.find(".attn_gate.weight") != std::string::npos) {
                    check(got == GGML_TYPE_Q4_K, "qwen35 " + tname + " should be Q4_K");
                } else if (match_blk_suffix(tname, "ffn_down.weight", il)) {
                    const bool hi = ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M && expected_use_more_bits(il, n_layer);
                    const ggml_type exp = hi ? GGML_TYPE_Q6_K : def;
                    check(got == exp, "qwen35 " + tname + " expected " + ggml_type_name(exp) + ", got " + ggml_type_name(got));
                    if (got == GGML_TYPE_Q6_K) { promoted_down.push_back(il); }
                } else if (match_blk_suffix(tname, "attn_v.weight", il)) {
                    const bool hi = ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M && expected_use_more_bits(il, n_layer);
                    const ggml_type exp = hi ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
                    check(got == exp, "qwen35 " + tname + " expected " + ggml_type_name(exp) + ", got " + ggml_type_name(got));
                    if (got == GGML_TYPE_Q6_K) { promoted_v.push_back(il); }
                } else if (match_blk_suffix(tname, "attn_output.weight", il)) {
                    const bool hi = ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M && expected_use_more_bits(il, n_layer);
                    const ggml_type exp = hi ? GGML_TYPE_Q6_K : def;
                    check(got == exp, "qwen35 " + tname + " expected " + ggml_type_name(exp) + ", got " + ggml_type_name(got));
                    if (got == GGML_TYPE_Q6_K) { promoted_o.push_back(il); }
                } else if (match_blk_suffix(tname, "ssm_out.weight", il)) {
                    const bool hi = ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M && expected_use_more_bits(il, n_layer);
                    const ggml_type exp = hi ? GGML_TYPE_Q6_K : def;
                    check(got == exp, "qwen35 " + tname + " expected " + ggml_type_name(exp) + ", got " + ggml_type_name(got));
                    if (got == GGML_TYPE_Q6_K) { promoted_ssm_out.push_back(il); }
                } else {
                    check(got == def, "qwen35 " + tname + " should keep default type");
                }
            }

            if (n_layer == 64 && ft == LLAMA_FTYPE_MOSTLY_CHIRAL_45_M) {
                check(promoted_down.size() == 32, "qwen35 64L ffn_down promoted count == 32");
                check(promoted_v.size() == 8, "qwen35 64L attn_v promoted count == 8");
                check(promoted_o.size() == 8, "qwen35 64L attn_output promoted count == 8");
                check(promoted_ssm_out.size() == 24, "qwen35 64L ssm_out promoted count == 24");

                printf("qwen35 64L Dense CHIRAL_45_M promoted ffn_down (%zu/64):", promoted_down.size());
                for (int l : promoted_down) { printf(" %d", l); }
                printf("\n");
                printf("qwen35 64L Dense CHIRAL_45_M promoted attn_v/attn_output (%zu/16):", promoted_v.size());
                for (int l : promoted_v) { printf(" %d", l); }
                printf("\n");
                printf("qwen35 64L Dense CHIRAL_45_M promoted ssm_out (%zu/48):", promoted_ssm_out.size());
                for (int l : promoted_ssm_out) { printf(" %d", l); }
                printf("\n");
            }
        }
    }
}

int main() {
    test_ftype_metadata();
    test_moe_qwen4exp_41();
    test_moe_layer_counts();
    test_dense_qwen35_hybrid();

    if (n_failed > 0) {
        fprintf(stderr, "test-chiral-45-m: %d FAILED\n", n_failed);
        return 1;
    }
    printf("test-chiral-45-m: ALL PASSED\n");
    return 0;
}
