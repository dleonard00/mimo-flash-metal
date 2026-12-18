#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace mimo {

using ergo::MetalArena;
using ergo::Slice;

// Parameter structs matching Metal shaders exactly (16-byte/4-byte aligned)
struct EmbedParams { uint32_t B, H; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct VecAddParams { uint32_t count; };
struct Fp8GemvParams { uint32_t B, N, K, n_kb, scale_shift, flags; };
struct Bf16GemvParams { uint32_t B, N, K, flags; };
struct Q8NaxParams { uint32_t M, N, K, flags; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct RouterParams { uint32_t B, E, H, top_k; };
struct MoeMxfp4Params { uint32_t B, top_k, N, K; };
struct MoeCombineAddParams { uint32_t B, D, top_k; };
struct QkvPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, v_dim, qkv_dim, cache_cap, is_swa, q_head_major;
    uint32_t slot_stride_k, slot_stride_v;
    float rope_base, v_scale;
};
struct GqaDecodeParams {
    uint32_t B, q_heads, kv_heads, head_dim, v_dim, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v;
    float scale;
};
struct Fp8NaxParams { uint32_t M, N, K, n_kb, scale_shift, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
struct PairElemParams { uint32_t n; };
struct MoeBucketBuildParams { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_down, tile_m; };
struct MoeBucketNaxParams { uint32_t top_k, N, K, tile_m; };
struct GqaPrefillParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v;
    float scale;
};
struct DFlashConcatParams { uint32_t B, H; };
struct DFlashHeadPrepParams {
    uint32_t B, n_heads, start_pos, write_kv, ring_cap;
    float eps, rope_base, v_scale;
};
struct DFlashAttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
struct DFlashBatchHeadPrepParams { uint32_t B_streams, q_per_stream, n_heads, ring_cap; float eps, rope_base, v_scale; };
struct DFlashBatchAttnParams { uint32_t B_streams, q_per_stream, window, ring_cap, slot_stride; float scale; };
struct DFlashGatherDraftParams { uint32_t B_streams, K, H; };

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t len = 0;
    // Full layers (9): [9][len * 4 * 192] K + [9][len * 4 * 128] V
    std::vector<std::vector<uint16_t>> full_k;
    std::vector<std::vector<uint16_t>> full_v;
    // SWA layers (39): last min(len, 128) entries at positions [len - swa_len .. len - 1]
    uint32_t swa_len = 0;
    std::vector<std::vector<uint16_t>> swa_k;
    std::vector<std::vector<uint16_t>> swa_v;
    // DFlash (5 layers): last min(len, 1024) entries
    uint32_t df_len = 0;
    std::vector<std::vector<uint16_t>> df_k;
    std::vector<std::vector<uint16_t>> df_v;
};

class MimoEngine {
public:
    static constexpr uint32_t MAX_SLOTS = 4;
    static constexpr uint32_t SWA_RING = 4096;
    static constexpr uint32_t DFLASH_RING = 1024;
    static constexpr uint32_t PREFILL_CHUNK = 2048;
    static constexpr uint32_t MAX_VERIFY_B = 32;

    MimoEngine() = default;
    ~MimoEngine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch_); dp(p_embed_); dp(p_rms_norm_); dp(p_vec_add_);
        dp(p_fp8_b1_); dp(p_fp8_gu_b1_); dp(p_fp8_mb_); dp(p_fp8_gu_mb_);
        dp(p_bf16_b1_); dp(p_bf16_mb_); dp(p_bf16_gu_mb_);
        dp(p_q8_nax_); dp(p_q8_gu_nax_);
        dp(p_q8_nax_gemm_); dp(p_q8_gu_nax_gemm_);
        dp(p_q4_mb_); dp(p_q4_mb_2r_); dp(p_q4_gu_mb_);
        dp(p_q4_nax_gemm_); dp(p_q4_gu_nax_gemm_);
        dp(p_argmax1_); dp(p_argmax2_); dp(p_router_topk_);
        dp(p_moe_gu_mb_); dp(p_moe_down_mb_); dp(p_moe_combine_add_);
        dp(p_qkv_prep_); dp(p_gqa_decode_);
        dp(p_fp8_nax_); dp(p_bf16_nax_); dp(p_silu_pair_);
        dp(p_moe_buckets_); dp(p_moe_bkt_gu_); dp(p_moe_bkt_down_);
        dp(p_moe_ver_gu_); dp(p_moe_ver_down_); dp(p_gqa_prefill_); dp(p_gqa_prefill_full_);
        dp(p_df_concat5_); dp(p_df_qk_prep_); dp(p_df_v_prep_); dp(p_df_sdpa_);
        dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_gather_draft_);
        w_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = 32768, bool load_dflash = true, uint32_t num_slots = MAX_SLOTS) {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        max_ctx_ = max_ctx;
        num_slots_ = std::min(num_slots, MAX_SLOTS);

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine] mm_init failed for %s\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        fprintf(stderr, "[engine] Device: %s (%.1f GiB RAM, Metal4=%u)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4);

        auto load_p = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine] FAILED pipeline: %s\n", name);
            return p;
        };

        p_first_touch_     = load_p("first_touch_stripe");
        p_embed_           = load_p("embed_gather_bf16");
        p_rms_norm_        = load_p("rms_norm_bf16");
        p_vec_add_         = load_p("vec_add_bf16");
        p_fp8_b1_          = load_p("gemv_fp8_b1");
        p_fp8_gu_b1_       = load_p("gemv_fp8_gate_up_silu_b1");
        p_fp8_mb_          = load_p("gemv_fp8_mb");
        p_fp8_gu_mb_       = load_p("gemv_fp8_gate_up_silu_mb");
        p_bf16_b1_         = load_p("gemv_bf16_b1");
        p_bf16_mb_         = load_p("gemv_bf16_mb");
        p_bf16_gu_mb_      = load_p("gemv_bf16_gate_up_silu_mb");
        p_q8_nax_          = load_p("gemv_q8_mb");
        p_q8_gu_nax_       = load_p("gemv_q8_gate_up_silu_mb");
        p_q8_nax_gemm_     = load_p("gemm_q8_nax");
        p_q8_gu_nax_gemm_  = load_p("gemm_q8_gu_silu_nax");
        p_q4_mb_           = load_p("gemv_q4_mb");
        p_q4_mb_2r_        = load_p("gemv_q4_mb_2r_k");
        p_q4_gu_mb_        = load_p("gemv_q4_gate_up_silu_mb");
        p_q4_nax_gemm_     = load_p("gemm_q4_nax");
        p_q4_gu_nax_gemm_  = load_p("gemm_q4_gu_silu_nax");
        p_argmax1_         = load_p("argmax_f32_stage1");
        p_argmax2_         = load_p("argmax_f32_stage2");
        p_router_topk_     = load_p("mimo_router_topk_select");
        p_moe_gu_mb_       = load_p("moe_mxfp4_gate_up_silu_mb");
        p_moe_down_mb_     = load_p("moe_mxfp4_down_mb");
        p_moe_combine_add_ = load_p("moe_combine_add_bf16");
        p_qkv_prep_        = load_p("mimo_qkv_rope_kv_write");
        p_gqa_decode_      = load_p("mimo_gqa_decode_sdpa");
        p_fp8_nax_         = load_p("gemm_fp8_nax");
        p_bf16_nax_        = load_p("gemm_bf16_nax");
        p_silu_pair_       = load_p("silu_pair_bf16");
        p_moe_buckets_     = load_p("moe_build_buckets");
        p_moe_bkt_gu_      = load_p("moe_mxfp4_bucket_gu_silu");
        p_moe_bkt_down_    = load_p("moe_mxfp4_bucket_down");
        p_moe_ver_gu_      = load_p("moe_mxfp4_verify_gu_silu");
        p_moe_ver_down_    = load_p("moe_mxfp4_verify_down");
        p_gqa_prefill_     = load_p("mimo_gqa_prefill_nax");
        p_gqa_prefill_full_= load_p("mimo_gqa_prefill_full_nax");
        p_df_concat5_      = load_p("dflash_concat5_bf16");
        p_df_qk_prep_      = load_p("dflash_qk_norm_rope");
        p_df_v_prep_       = load_p("dflash_v_scale_write");
        p_df_sdpa_         = load_p("dflash_noncausal_sdpa");
        p_df_qk_batch_     = load_p("dflash_qk_norm_rope_batch");
        p_df_sdpa_batch_   = load_p("dflash_noncausal_sdpa_batch");
        p_df_gather_draft_ = load_p("dflash_gather_draft_rows");

        if (!p_first_touch_ || !p_gqa_decode_ || !p_gqa_prefill_ || !p_gqa_prefill_full_ || !p_df_sdpa_ || !p_df_gather_draft_) return false;
        at_ = mm_argtable_create(ctx_, 16);

        // Single-bank 16 GiB slab weight arena (~173 GiB < 240 GiB single bank!)
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, 174ull << 30, false, false);
        if (!weights_.load(model_dir, *w_arena_, p_first_touch_, load_dflash, false)) {
            fprintf(stderr, "[engine] Weight load failed\n");
            return false;
        }

        // Scratch + KV cache arena
        s_arena_ = std::make_unique<MetalArena>(ctx_, 2ull << 30, 0, false, false);
        alloc_runtime_buffers();
        s_arena_->commit_and_first_touch(p_first_touch_);

        // Map Full layer index (0..8) and SWA layer index (0..38)
        int fi = 0, si = 0;
        for (int l = 0; l < MimoConfig::NUM_LAYERS; ++l) {
            if (MimoConfig::is_swa_layer(l)) swa_idx_[l] = si++;
            else full_idx_[l] = fi++;
        }

        if (const char* env_tau = std::getenv("MIMO_DFLASH_TAU")) {
            dflash_tau_ = std::strtof(env_tau, nullptr);
        }
        if (const char* env_pr = std::getenv("MIMO_DFLASH_PRUNER")) {
            bayes_pruner_ = (std::strcmp(env_pr, "tau") != 0);
        }
        if (const char* env_dn = std::getenv("MIMO_DFLASH_NAX")) {
            df_use_nax_c1_ = (std::atoi(env_dn) != 0);
        }
        if (const char* env_bk = std::getenv("MIMO_BATCH_K")) {
            int bk = std::atoi(env_bk);
            if (bk >= 0 && bk <= 7) batch_k_ = (uint32_t)bk;
        }
        if (const char* env_bm = std::getenv("MIMO_BATCH_MAX_M")) {
            int bm = std::atoi(env_bm);
            if (bm >= 4 && bm <= 24) batch_max_m_ = (uint32_t)bm;
        }
        init_pruner_state();
        fprintf(stderr, "[engine] Speculative config: pruner=%s, tau=%.3f, batch_k=%u (0=bayes_R*, max_M=%u), df_nax_c1=%d\n",
                bayes_pruner_ ? "bayes_martingale" : "tau", dflash_tau_, batch_k_, batch_max_m_, df_use_nax_c1_ ? 1 : 0);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, runtime=%.2f GiB, dflash=%s, max_ctx=%u, slots=%u)\n",
                sec,
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                weights_.dflash.loaded ? "ON" : "OFF",
                max_ctx_, num_slots_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t batch_k() const { return batch_k_; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    bool has_dflash() const { return weights_.dflash.loaded; }
    bool dflash_enabled() const { return dflash_enabled_ && weights_.dflash.loaded; }
    void set_dflash_enabled(bool e) { dflash_enabled_ = e; }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (uint64_t)row * MimoConfig::VOCAB_SIZE;
    }

    void reset_slot(int slot) {
        slot_seq_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        slot_tokens_[slot].clear();
    }

    // ========================================================================
    // Exact Stochastic Sampling + Leviathan/Chen Lossless Speculative Helpers
    // ========================================================================
    static inline uint64_t xorshift64(uint64_t& state) {
        uint64_t x = state ? state : 0x9E3779B97F4A7C15ull;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return state = x;
    }
    static inline float rand_u01(uint64_t& state) {
        return (float)((xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
    }

    struct FilteredDist {
        std::vector<std::pair<int32_t, float>> items; // (tok_id, prob)
    };

    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p) {
        FilteredDist d;
        float max_l = -INFINITY;
        for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        // Fast threshold: keep tokens within ~18 nats of max (exp(-18) < 1.5e-8)
        float thresh = max_l - 18.0f * std::max(temp, 1e-5f);
        d.items.reserve(256);
        double sum_p = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= thresh) {
                float p = std::exp((logits[i] - max_l) * inv_t);
                d.items.emplace_back((int32_t)i, p);
                sum_p += p;
            }
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0;
            for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0;
            size_t keep = 1;
            for (size_t i = 0; i < d.items.size(); ++i) {
                cum += d.items[i].second / norm;
                keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0;
        for (const auto& kv : d.items) z += kv.second;
        float inv_z = (z > 0.0) ? (float)(1.0 / z) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_z;
        return d;
    }

    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    static int32_t sample_dist(const FilteredDist& d, uint64_t& rng) {
        if (d.items.empty()) return 0;
        float u = rand_u01(rng);
        float c = 0.0f;
        for (const auto& kv : d.items) {
            c += kv.second;
            if (u <= c) return kv.first;
        }
        return d.items.back().first;
    }

    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, uint64_t& rng) {
        std::vector<std::pair<int32_t, float>> res;
        res.reserve(p.items.size());
        double z = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { res.emplace_back(kv.first, diff); z += diff; }
        }
        if (z <= 0.0) return sample_dist(p, rng);
        float u = rand_u01(rng) * (float)z;
        float c = 0.0f;
        for (const auto& kv : res) {
            c += kv.second;
            if (u <= c) return kv.first;
        }
        return res.back().first;
    }

    // ========================================================================
    // Core Target Forward Pass (single-slot B=1..PREFILL_CHUNK)
    // ========================================================================
    // Runs tokens[0..B-1] into `slot` starting at `start_pos`.
    // If compute_all_logits is true, computes logits for ALL B rows; else only last row (B-1).
    // If capture_dflash_h is true, saves layer outputs {0, 11, 23, 35, 47} into s_df_cap_h_[0..4].
    int32_t forward_single_slot(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h
    ) {
        std::memcpy(s_tok_ids_.cpu_ptr, tokens, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target_layers(B, true, slot, start_pos, compute_all_logits, capture_dflash_h);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        return static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[compute_all_logits ? (B - 1u) : 0u];
    }

    // Multi-slot batched decode (B = 1..MAX_SLOTS, 1 token per active slot)
    void forward_batch_decode(const int32_t* slot_ids, const int32_t* tok_ids, uint32_t B, int32_t* out_argmax) {
        std::memcpy(s_tok_ids_.cpu_ptr, tok_ids, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            sl[i] = slot_ids[i];
            ps[i] = slot_seq_len_[slot_ids[i]];
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target_layers(B, false, 0, 0, true, false);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* res = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            out_argmax[i] = res[i];
            slot_seq_len_[slot_ids[i]] += 1u;
        }
    }

    // ========================================================================
    // Prefill with Exact Prefix Cache + DFlash Context Ingestion
    // ========================================================================
    int32_t prefill_slot_cached(
        int slot, const std::vector<int32_t>& prompt, bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        reset_slot(slot);
        uint32_t N = (uint32_t)prompt.size();
        uint32_t matched = 0;

        // Check prefix cache (allows partial match down to snap.len - 128 because we save 256 SWA tokens!)
        const PrefixSnapshot* best_snap = nullptr;
        for (const auto& snap : prefix_cache_) {
            uint32_t lim = std::min(N > 1 ? N - 1 : 0, snap.len);
            uint32_t m = 0;
            while (m < lim && snap.tokens[m] == prompt[m]) ++m;
            if (m >= 256u && (snap.len - m) <= MimoConfig::SWA_WINDOW && m > matched) {
                matched = m;
                best_snap = &snap;
            }
        }
        if (best_snap && matched > 0) {
            restore_prefix_snapshot(slot, *best_snap, matched);
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = best_snap->df_len > 0 ? matched : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        }

        // Prefill remaining tokens in PREFILL_CHUNK (512) chunks
        uint32_t pos = matched;
        // For DFlash, we only need context hidden states for the last <= DFLASH_RING (1024) tokens!
        uint32_t df_need_from = (N > DFLASH_RING) ? (N - DFLASH_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        int32_t first_argmax = 0;
        while (pos < N) {
            uint32_t chunk = std::min(PREFILL_CHUNK, N - pos);
            bool is_last = (pos + chunk == N);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            first_argmax = forward_single_slot(slot, prompt.data() + pos, chunk, pos, false, cap_df);
            if (cap_df) {
                uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_cnt = chunk - keep_off;
                dflash_ingest_captured(slot, keep_off, keep_cnt, pos + keep_off);
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = prompt;
        pending_snap_slot_[slot] = (N >= 256);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_filtered_dist(last_logits(0), MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }

        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        save_prefix_snapshot(slot);
    }

    // ========================================================================
    // Lossless DFlash Block-8 Speculative Decode Step (T=0.0 AND T>0.0!)
    // Unbiased Martingale / Wald's-Identity Bayes-Optimal Verify Depth Pruner
    // ========================================================================
    int32_t dflash_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out
    ) {
        constexpr uint32_t BS = MimoConfig::DFLASH_BLOCK; // 8
        constexpr uint32_t K = BS - 1u;                   // 7 drafted tokens
        uint32_t start = slot_seq_len_[slot];

        // 1. Run fused [pending ingest + 5-layer DFlash parallel drafter] in ONE GPU submit!
        auto tp0 = std::chrono::steady_clock::now();
        dflash_draft_block(slot, anchor_tok, start);
        auto tp1 = std::chrono::steady_clock::now();
        double prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ema_prop_c1_ms_ = 0.85 * ema_prop_c1_ms_ + 0.15 * std::clamp(prop_ms, 0.5, 15.0);

        const float* probs = static_cast<const float*>(s_df_margin_.cpu_ptr);
        int mode = (temp > 0.0f) ? 1 : 0;

        // 2. Choose verify depth eff_K in 0..7 (100% lossless for BOTH T=0 and T>0!)
        uint32_t eff_K = K;
        if (bayes_pruner_) {
            double best_rate = 1.0 / (ema_prop_c1_ms_ + ema_ver_c1_ms_[1]);
            eff_K = 0u;
            double surv = 1.0;
            double e_emit = 1.0;
            for (uint32_t k = 1u; k <= K; ++k) {
                float cal = std::clamp(cal_num_[mode][k - 1u] / std::max(cal_den_[mode][k - 1u], 1e-3f), 0.35f, 1.15f);
                double p_hat = std::clamp((double)probs[k - 1u] * (double)cal, 0.0, 0.99);
                surv *= p_hat;
                e_emit += surv;
                double rate = e_emit / (ema_prop_c1_ms_ + ema_ver_c1_ms_[k + 1u]);
                if (rate > best_rate) {
                    best_rate = rate;
                    eff_K = k;
                }
            }
        } else if (dflash_tau_ > 0.0f) {
            float cum_p = 1.0f;
            eff_K = 1u;
            for (uint32_t i = 0; i < K; ++i) {
                cum_p *= probs[i];
                if (cum_p >= dflash_tau_) eff_K = i + 1u;
                else break;
            }
        }
        uint32_t eff_B = eff_K + 1u;

        int32_t block_toks[BS];
        block_toks[0] = anchor_tok;
        std::vector<FilteredDist> q_dists;
        if (temp > 0.0f && eff_K > 0u) {
            q_dists.resize(eff_K);
            for (uint32_t i = 0; i < eff_K; ++i) {
                const float* dlog = static_cast<const float*>(s_df_logits_.cpu_ptr) + (uint64_t)i * MimoConfig::VOCAB_SIZE;
                q_dists[i] = build_filtered_dist(dlog, MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
                block_toks[1u + i] = sample_dist(q_dists[i], rng);
            }
        } else if (eff_K > 0u) {
            const int32_t* dtok = static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
            for (uint32_t i = 0; i < eff_K; ++i) block_toks[1u + i] = dtok[i];
        }

        // 3. Single-pass target verify of eff_B tokens + capture hidden states {0,11,23,35,47}!
        auto tv0 = std::chrono::steady_clock::now();
        forward_single_slot(slot, block_toks, eff_B, start, true, true);
        auto tv1 = std::chrono::steady_clock::now();
        double ver_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        update_ver_c1_ema(eff_B, ver_ms);

        // 4. Exact lossless acceptance (greedy or Leviathan/Chen)
        uint32_t acc = 0;
        int32_t bonus = 0;
        if (temp <= 0.0f) {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            while (acc < eff_K && block_toks[1u + acc] == targ[acc]) {
                emitted_out.push_back(block_toks[1u + acc]);
                ++acc;
            }
            bonus = targ[acc];
            emitted_out.push_back(bonus);
        } else {
            bool rejected = false;
            for (uint32_t i = 0; i < eff_K; ++i) {
                auto p_dist = build_filtered_dist(last_logits(i), MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
                int32_t dtok = block_toks[1u + i];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[i], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(rng) <= ratio) {
                    emitted_out.push_back(dtok);
                    ++acc;
                } else {
                    bonus = sample_residual(p_dist, q_dists[i], rng);
                    emitted_out.push_back(bonus);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                auto p_last = build_filtered_dist(last_logits(eff_K), MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // 5. Unbiased Martingale calibration update on conditionally reached positions 0..min(acc, eff_K-1)
        if (eff_K > 0u) {
            constexpr float DECAY = 0.985f;
            uint32_t obs_end = std::min(eff_K, acc + 1u);
            for (uint32_t i = 0u; i < obs_end; ++i) {
                float y = (i < acc) ? 1.0f : 0.0f;
                cal_num_[mode][i] = DECAY * cal_num_[mode][i] + y;
                cal_den_[mode][i] = DECAY * cal_den_[mode][i] + probs[i];
            }
        }

        // 6. Commit (acc + 1) tokens; defer DFlash ingest to fuse into NEXT draft command buffer!
        uint32_t n_commit = acc + 1u;
        slot_seq_len_[slot] = start + n_commit;
        pending_df_row_off_[slot] = 0u;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;

        df_stats_.cycles += 1;
        df_stats_.proposed += eff_K;
        df_stats_.accepted += acc;
        df_stats_.emitted += n_commit;
        return bonus;
    }

    // ========================================================================
    // Multi-Stream c2..c4 Marginal-Cost Bayes-Optimal R* Pruner (100% Lossless!)
    // Variable per-slot k_r in 0..K_draft (M_tot <= 16 -> 1-pass NAX DFlash!)
    // emitted_out has stride 8 per stream: emitted_out[i*8 + 0..cnts_out[i]-1]
    // ========================================================================
    void dflash_batch_step_k(
        const int32_t* slot_ids, const int32_t* anchors,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        uint32_t B_streams, int32_t* emitted_out, int32_t* cnts_out, int32_t* new_anchors
    ) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;
        // Dynamic per-stream draft depth: up to batch_max_m_ (<=24), clamped to K_draft <= 7
        uint32_t max_m = std::max<uint32_t>(B_streams, std::min<uint32_t>(24u, batch_max_m_));
        uint32_t K_draft = (batch_k_ > 0u) ? std::min(batch_k_, (max_m / B_streams) - 1u)
                                           : std::min<uint32_t>(7u, std::max<uint32_t>(1u, (max_m / B_streams) - 1u));
        uint32_t QPS = K_draft + 1u;
        uint32_t tot_q = B_streams * QPS;
        uint32_t tot_draft = B_streams * K_draft;

        // 1. Build batched noise embeddings [B_streams * QPS, H] + pos/ctx arrays
        uint8_t* dst = static_cast<uint8_t*>(s_df_h_.cpu_ptr);
        const uint8_t* msk = static_cast<const uint8_t*>(DF.mask_embedding.cpu_ptr);
        int32_t* b_slots = static_cast<int32_t*>(s_df_b_slots_.cpu_ptr);
        uint32_t* b_ctxs = static_cast<uint32_t*>(s_df_b_ctxs_.cpu_ptr);
        uint32_t* b_qpos = static_cast<uint32_t*>(s_df_b_qpos_.cpu_ptr);
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            b_slots[i] = s;
            b_ctxs[i] = st;
            const uint8_t* emb = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchors[i] * H * 2;
            std::memcpy(dst + (size_t)(i * QPS) * H * 2, emb, H * 2);
            b_qpos[i * QPS] = st;
            for (uint32_t k = 1u; k <= K_draft; ++k) {
                std::memcpy(dst + (size_t)(i * QPS + k) * H * 2, msk, H * 2);
                b_qpos[i * QPS + k] = st + k;
            }
        }

        // 2. ONE batched GPU command buffer: [flush pending ingests] + [5L NAX DFlash] + [draft lm_head]
        auto tp0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            if (pending_df_cnt_[s] > 0) {
                encode_dflash_ingest(s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                pending_df_cnt_[s] = 0;
            }
        }
        for (int l = 0; l < MimoConfig::DFLASH_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_rms_norm(s_df_h_.gpu_addr, DL.attn_norm.gpu_addr, s_df_norm_.gpu_addr, tot_q, H);
            mm_enc_barrier(ctx_);

            enc_q8_linear(s_df_norm_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, tot_q, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, tot_q, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, tot_q, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlashBatchHeadPrepParams qp{B_streams, QPS, 64u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_b_qpos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64u, tot_q, 1, 128, 1, 1);

                DFlashBatchHeadPrepParams kp{B_streams, QPS, 8u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_b_qpos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 8u, tot_q, 1, 128, 1, 1);

                DFlashHeadPrepParams vp{tot_q, 8u, 0u, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 8u, tot_q, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlashBatchAttnParams ap{B_streams, QPS, MimoConfig::DFLASH_WINDOW, DFLASH_RING, df_kv_stride_, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 5, DL.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_b_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_df_b_ctxs_.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64u, tot_q, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_aout_.gpu_addr, DL.o_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, tot_q, 3u);
            mm_enc_barrier(ctx_);
            enc_rms_norm(s_df_h_.gpu_addr, DL.ffn_norm.gpu_addr, s_df_norm_.gpu_addr, tot_q, H);
            mm_enc_barrier(ctx_);
            enc_q8_gu_silu(s_df_norm_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, tot_q);
            mm_enc_barrier(ctx_);
            enc_q8_linear(s_df_mlp_.gpu_addr, DL.down_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, tot_q, 3u);
            mm_enc_barrier(ctx_);
        }

        // Gather draft rows [s*QPS + 1..K_draft] -> norm -> draft lm_head -> argmax + exact softmax prob!
        {
            DFlashGatherDraftParams gp{B_streams, K_draft, H};
            mm_enc_set_pipeline(ctx_, p_df_gather_draft_);
            mm_argtable_set_addr(at_, 0, s_df_h_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_ctx_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tot_draft, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.norm.gpu_addr, s_df_norm_.gpu_addr, tot_draft, H);
        mm_enc_barrier(ctx_);
        enc_q8_linear(s_df_norm_.gpu_addr, DF.lm_head_q8, 0, s_df_logits_.gpu_addr, tot_draft, 0u);
        mm_enc_barrier(ctx_);
        enc_argmax(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr, tot_draft);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto tp1 = std::chrono::steady_clock::now();
        double prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        ema_prop_batch_ms_[B_streams] = 0.85 * ema_prop_batch_ms_[B_streams] + 0.15 * std::clamp(prop_ms, 0.5, 20.0);

        // 3. Marginal-Cost Bayes-Optimal R* allocation across B_streams (matroid-exact!)
        const float* dprobs = static_cast<const float*>(s_df_margin_.cpu_ptr);
        uint32_t k_r[MAX_SLOTS] = {};
        if (batch_k_ > 0u) {
            for (uint32_t i = 0; i < B_streams; ++i) k_r[i] = K_draft;
        } else {
            struct Cand { double gain; uint32_t stream; uint32_t pos; };
            Cand cands[MAX_SLOTS * 8];
            uint32_t nc = 0u;
            for (uint32_t i = 0; i < B_streams; ++i) {
                int mode = (temps[i] > 0.0f) ? 1 : 0;
                double surv = 1.0;
                for (uint32_t k = 0; k < K_draft; ++k) {
                    float cal = std::clamp(cal_num_[mode][k] / std::max(cal_den_[mode][k], 1e-3f), 0.35f, 1.15f);
                    double p_hat = std::clamp((double)dprobs[i * K_draft + k] * (double)cal, 0.0, 0.99);
                    surv *= p_hat;
                    cands[nc++] = Cand{surv, i, k};
                }
            }
            std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
                if (a.gain != b.gain) return a.gain > b.gain;
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.stream < b.stream;
            });
            double t_prop = ema_prop_batch_ms_[B_streams];
            double best_rate = (double)B_streams / (t_prop + ema_ver_batch_ms_[B_streams][B_streams]);
            uint32_t best_R = 0u;
            double sum_g = 0.0;
            uint32_t r_lim = std::min<uint32_t>(nc, (max_m > B_streams) ? (max_m - B_streams) : 0u);
            for (uint32_t R = 1u; R <= r_lim; ++R) {
                sum_g += cands[R - 1u].gain;
                uint32_t M = B_streams + R;
                double rate = ((double)B_streams + sum_g) / (t_prop + ema_ver_batch_ms_[B_streams][M]);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_R = R;
                }
            }
            for (uint32_t t = 0; t < best_R; ++t) k_r[cands[t].stream] += 1u;
        }

        // 4. Pick k_r[i] draft tokens per stream (greedy or stochastic q_dist)
        int32_t draft_toks[MAX_SLOTS][8];
        std::vector<FilteredDist> q_dists(tot_draft);
        const int32_t* dtok_gpu = static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B_streams; ++i) {
            for (uint32_t k = 0; k < k_r[i]; ++k) {
                uint32_t d_idx = i * K_draft + k;
                if (temps[i] > 0.0f) {
                    const float* dlog = static_cast<const float*>(s_df_logits_.cpu_ptr) + (uint64_t)d_idx * MimoConfig::VOCAB_SIZE;
                    q_dists[d_idx] = build_filtered_dist(dlog, MimoConfig::VOCAB_SIZE, temps[i], top_ks[i], top_ps[i]);
                    draft_toks[i][k] = sample_dist(q_dists[d_idx], rngs[i]);
                } else {
                    draft_toks[i][k] = dtok_gpu[d_idx];
                }
            }
        }

        // 5. Pack ONLY the M_tot = sum(1 + k_r[i]) selected tokens and run ONE batched target verify!
        int32_t* tids = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t* sids = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* pids = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        uint32_t row_off[MAX_SLOTS] = {};
        uint32_t M_tot = 0u;
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            row_off[i] = M_tot;
            tids[M_tot] = anchors[i]; sids[M_tot] = s; pids[M_tot] = st;
            ++M_tot;
            for (uint32_t k = 0; k < k_r[i]; ++k) {
                tids[M_tot] = draft_toks[i][k];
                sids[M_tot] = s;
                pids[M_tot] = st + 1u + k;
                ++M_tot;
            }
        }
        auto tv0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target_layers(M_tot, false, 0, 0, true, true);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto tv1 = std::chrono::steady_clock::now();
        double ver_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        update_ver_batch_ema(B_streams, M_tot, ver_ms);

        // 6. Exact lossless verification per stream + unbiased Martingale update + defer DFlash ingest!
        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            uint32_t r0 = row_off[i];
            uint32_t ki = k_r[i];
            uint32_t acc = 0;
            int32_t bonus = 0;
            if (temps[i] <= 0.0f) {
                while (acc < ki && draft_toks[i][acc] == targ[r0 + acc]) {
                    emitted_out[i * 8u + acc] = draft_toks[i][acc];
                    ++acc;
                }
                bonus = targ[r0 + acc];
                emitted_out[i * 8u + acc] = bonus;
            } else {
                bool rejected = false;
                for (uint32_t k = 0; k < ki; ++k) {
                    auto p_dist = build_filtered_dist(last_logits(r0 + k), MimoConfig::VOCAB_SIZE, temps[i], top_ks[i], top_ps[i]);
                    int32_t dtok = draft_toks[i][k];
                    float pv = dist_prob(p_dist, dtok);
                    float qv = dist_prob(q_dists[i * K_draft + k], dtok);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rngs[i]) <= ratio) {
                        emitted_out[i * 8u + acc] = dtok;
                        ++acc;
                    } else {
                        bonus = sample_residual(p_dist, q_dists[i * K_draft + k], rngs[i]);
                        emitted_out[i * 8u + acc] = bonus;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = build_filtered_dist(last_logits(r0 + ki), MimoConfig::VOCAB_SIZE, temps[i], top_ks[i], top_ps[i]);
                    bonus = sample_dist(p_last, rngs[i]);
                    emitted_out[i * 8u + acc] = bonus;
                }
            }
            if (ki > 0u) {
                int mode = (temps[i] > 0.0f) ? 1 : 0;
                constexpr float DECAY = 0.985f;
                uint32_t obs_end = std::min(ki, acc + 1u);
                for (uint32_t k = 0u; k < obs_end; ++k) {
                    float y = (k < acc) ? 1.0f : 0.0f;
                    cal_num_[mode][k] = DECAY * cal_num_[mode][k] + y;
                    cal_den_[mode][k] = DECAY * cal_den_[mode][k] + dprobs[i * K_draft + k];
                }
            }
            uint32_t n_commit = acc + 1u;
            cnts_out[i] = (int32_t)n_commit;
            slot_seq_len_[s] = st + n_commit;
            pending_df_row_off_[s] = r0;
            pending_df_pos_[s] = st;
            pending_df_cnt_[s] = n_commit;
            slot_df_len_[s] = st + n_commit;
            new_anchors[i] = bonus;
            df_stats_.proposed += ki;
            df_stats_.accepted += acc;
            df_stats_.emitted += n_commit;
        }
        df_stats_.cycles += 1;
    }

    void profile_breakdown(int slot, int32_t anchor_tok) {
        uint32_t start = slot_seq_len_[slot];
        int32_t toks[24];
        for (int i = 0; i < 24; ++i) toks[i] = anchor_tok + i;

        // Warmup
        dflash_draft_block(slot, anchor_tok, start);
        forward_single_slot(slot, toks, 8u, start, true, true);

        auto bench_ms = [&](auto fn, int iters) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        double df_ms = bench_ms([&]() { dflash_draft_block(slot, anchor_tok, start); }, 5);
        double ing_ms = bench_ms([&]() { dflash_ingest_captured(slot, 0u, 5u, start); }, 5);
        printf("=== PROFILE BREAKDOWN ===\n");
        printf("dflash_draft_block (5L Q8_0 + Q8_0 lm_head, B=8): %.2f ms\n", df_ms);
        printf("dflash_ingest_captured (B=5):                     %.2f ms\n", ing_ms);

        for (uint32_t B : {1u, 2u, 4u, 6u, 8u, 12u, 16u, 20u, 24u}) {
            double ms = bench_ms([&]() { forward_single_slot(slot, toks, B, start, true, true); }, 3);
            printf("target forward B=%2u (48L + logits):               %.2f ms (%.1f tok/s if 100%%)\n", B, ms, B * 1000.0 / ms);
        }

        // Prefill B=2048 per-op breakdown at pos=0 and pos=20480!
        {
            const auto& L1_swa  = weights_.layers[1];
            constexpr uint32_t PB = 2048u;
            constexpr uint32_t H = MimoConfig::H;
            auto run_gpu = [&](auto enc_fn) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_fn();
                mm_enc_end(ctx_);
                MMCommitTiming tm{};
                mm_cmd_submit_and_wait(ctx_, &tm);
                return (tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
            };
            run_gpu([&]() {
                enc_bf16_linear(s_norm_.gpu_addr, L1_swa.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, PB, 256u, H, 0u);
                mm_enc_barrier(ctx_);
                RouterParams rp{PB, 256u, H, 8u};
                mm_enc_set_pipeline(ctx_, p_router_topk_);
                mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L1_swa.moe.corr_bias.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, PB, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                MoeBucketBuildParams bp{PB * 8u, 256u, (2048u >> 6) * 2u, H >> 6, 64u};
                mm_enc_set_pipeline(ctx_, p_moe_buckets_);
                mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
            });
            double pf_qkv = run_gpu([&]() { enc_fp8_linear(s_norm_.gpu_addr, L1_swa.qkv_proj, 0, s_qkv_.gpu_addr, PB, 0); });
            double pf_o   = run_gpu([&]() { enc_bf16_linear(s_attn_out_.gpu_addr, L1_swa.o_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, H, 8192u, 3u); });
            double pf_mgu = run_gpu([&]() {
                MoeBucketNaxParams gup{8u, 2048u, H, 64u};
                mm_enc_set_pipeline(ctx_, p_moe_bkt_gu_);
                mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, L1_swa.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 7, L1_swa.moe.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 9, s_moe_out_.gpu_addr);
                mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &gup, sizeof(gup)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                mm_enc_barrier(ctx_);
                PairElemParams pp{PB * 8u * 2048u};
                mm_enc_set_pipeline(ctx_, p_silu_pair_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_moe_out_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
            });
            double pf_mdn = run_gpu([&]() {
                MoeBucketNaxParams dnp{8u, H, 2048u, 64u};
                mm_enc_set_pipeline(ctx_, p_moe_bkt_down_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
            });
            float attn_scale = 1.0f / std::sqrt(192.0f);
            double pf_swa = run_gpu([&]() {
                GqaPrefillParams gp{PB, 2048u, 0u, 64u, 8u, SWA_RING, 1u, 128u, 1u, swa_k_stride_, swa_v_stride_, attn_scale};
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, kv_swa_k_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, kv_swa_v_[0].gpu_addr); mm_argtable_set_addr(at_, 3, L1_swa.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, (PB + 31u) >> 5, 1, 128, 1, 1);
            });
            double pf_full0 = run_gpu([&]() {
                GqaPrefillParams gp{PB, 0u, 0u, 64u, 4u, max_ctx_, 0u, 128u, 0u, full_k_stride_, full_v_stride_, attn_scale};
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, kv_full_k_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, kv_full_v_[0].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, (PB + 31u) >> 5, 1, 128, 1, 1);
            });
            double pf_full20k = run_gpu([&]() {
                GqaPrefillParams gp{PB, 20480u, 0u, 64u, 4u, max_ctx_, 0u, 128u, 0u, full_k_stride_, full_v_stride_, attn_scale};
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, kv_full_k_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, kv_full_v_[0].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, (PB + 31u) >> 5, 1, 128, 1, 1);
            });
            printf("PREFILL B=2048: qkv=%.2f(x48=%.0f) o=%.2f(x48=%.0f) moe_gu=%.2f(x47=%.0f) moe_dn=%.2f(x47=%.0f) swa=%.2f(x39=%.0f) full@0=%.2f(x9=%.0f) full@20k=%.2f(x9=%.0f)\n",
                   pf_qkv, pf_qkv*48, pf_o, pf_o*48, pf_mgu, pf_mgu*47, pf_mdn, pf_mdn*47,
                   pf_swa, pf_swa*39, pf_full0, pf_full0*9, pf_full20k, pf_full20k*9);
        }

        // Per-op breakdown on Layer 1 (SWA MoE) at B=1 and B=8 using real drafted tokens!
        dflash_draft_block(slot, anchor_tok, start);
        toks[0] = anchor_tok;
        const int32_t* dt = static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
        for (int i = 0; i < 7; ++i) toks[1 + i] = dt[i];
        forward_single_slot(slot, toks, 8u, start, true, true);

        const auto& L1 = weights_.layers[1];
        constexpr uint32_t H = MimoConfig::H;
        for (uint32_t B : {1u, 4u, 8u}) {
            int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
            uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
            for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start + i; }

            auto run_one = [&](auto enc_fn) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                enc_fn();
                mm_enc_end(ctx_);
                MMCommitTiming tm{};
                mm_cmd_submit_and_wait(ctx_, &tm);
                return (tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
            };
            double t_qkv = 0, t_attn = 0, t_o = 0, t_moe_gu = 0, t_moe_dn = 0, t_lm = 0;
            // Run router once to populate exp_ids & buckets
            run_one([&]() {
                enc_bf16_linear(s_norm_.gpu_addr, L1.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, B, 256u, H, 0u);
                mm_enc_barrier(ctx_);
                RouterParams rp{B, 256u, H, 8u};
                mm_enc_set_pipeline(ctx_, p_router_topk_);
                mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L1.moe.corr_bias.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                if (B > 1u) {
                    MoeBucketBuildParams bp{B * 8u, 256u, 2048u >> 3, H >> 3, 16u};
                    mm_enc_set_pipeline(ctx_, p_moe_buckets_);
                    mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                }
            });
            uint32_t uniq_e = (B == 1u) ? 8u : static_cast<const uint32_t*>(s_ind_gu_.cpu_ptr)[1];

            for (int r = 0; r < 5; ++r) {
                t_qkv += run_one([&]() { enc_fp8_linear(s_norm_.gpu_addr, L1.qkv_proj, 0, s_qkv_.gpu_addr, B, 0); });
                t_o   += run_one([&]() { enc_bf16_linear(s_attn_out_.gpu_addr, L1.o_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, H, 8192u, 3u); });
                if (B == 1u) {
                    t_moe_gu += run_one([&]() {
                        MoeMxfp4Params gp{1u, 8u, 2048u, H};
                        mm_enc_set_pipeline(ctx_, p_moe_gu_mb_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L1.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 3, L1.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 2048u >> 2, 8u, 1, 64, 1, 1);
                    });
                    t_moe_dn += run_one([&]() {
                        MoeMxfp4Params dp{1u, 8u, H, 2048u};
                        mm_enc_set_pipeline(ctx_, p_moe_down_mb_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, L1.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 3, L1.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dp, sizeof(dp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, H >> 2, 8u, 1, 64, 1, 1);
                    });
                } else {
                    t_moe_gu += run_one([&]() {
                        MoeBucketNaxParams gup{8u, 2048u, H, 16u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_gu_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L1.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 7, L1.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                    });
                    t_moe_dn += run_one([&]() {
                        MoeBucketNaxParams dnp{8u, H, 2048u, 16u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_down_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L1.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
                    });
                }
                t_lm += run_one([&]() { enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, B, MimoConfig::VOCAB_SIZE, H, 0u); });
            }
            printf("Per-layer B=%u (uniq_E=%u): qkv=%.3fms (x48=%.1f)  o=%.3fms (x48=%.1f)  moe_gu=%.3fms (x47=%.1f)  moe_dn=%.3fms (x47=%.1f)  lm_head=%.2fms\n",
                   B, uniq_e, t_qkv/5, t_qkv/5*48, t_o/5, t_o/5*48, t_moe_gu/5, t_moe_gu/5*47, t_moe_dn/5, t_moe_dn/5*47, t_lm/5);
        }
    }

private:
    // ========================================================================
    // Buffer Allocation
    // ========================================================================
    void alloc_runtime_buffers() {
        constexpr uint32_t H = MimoConfig::H;
        constexpr uint32_t V = MimoConfig::VOCAB_SIZE;
        constexpr uint32_t MAX_B = PREFILL_CHUNK; // 512

        // 9 Full-attention layers KV caches: [MAX_SLOTS, max_ctx, 4, 192/128]
        full_k_stride_ = (uint32_t)((uint64_t)max_ctx_ * MimoConfig::FULL_KV_HEADS * MimoConfig::HEAD_DIM);
        full_v_stride_ = (uint32_t)((uint64_t)max_ctx_ * MimoConfig::FULL_KV_HEADS * MimoConfig::V_HEAD_DIM);
        for (int i = 0; i < 9; ++i) {
            kv_full_k_[i] = s_arena_->alloc((size_t)num_slots_ * full_k_stride_ * 2);
            kv_full_v_[i] = s_arena_->alloc((size_t)num_slots_ * full_v_stride_ * 2);
        }
        // 39 SWA-128 layers ring-1024 KV caches: [MAX_SLOTS, 1024, 8, 192/128]
        swa_k_stride_ = SWA_RING * MimoConfig::SWA_KV_HEADS * MimoConfig::HEAD_DIM;
        swa_v_stride_ = SWA_RING * MimoConfig::SWA_KV_HEADS * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < 39; ++i) {
            kv_swa_k_[i] = s_arena_->alloc((size_t)num_slots_ * swa_k_stride_ * 2);
            kv_swa_v_[i] = s_arena_->alloc((size_t)num_slots_ * swa_v_stride_ * 2);
        }

        // Main activations
        s_tok_ids_   = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_slot_ids_  = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_pos_ids_   = s_arena_->alloc(MAX_B * sizeof(uint32_t));
        s_hidden_    = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_      = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_qkv_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::SWA_QKV_DIM * 2);
        s_q_rot_     = s_arena_->alloc((size_t)MAX_B * MimoConfig::Q_DIM * 2);
        s_attn_out_  = s_arena_->alloc((size_t)MAX_B * MimoConfig::O_IN_DIM * 2);
        s_dense_g_   = s_arena_->alloc((size_t)MAX_B * MimoConfig::DENSE_I * 2);
        s_dense_u_   = s_arena_->alloc((size_t)MAX_B * MimoConfig::DENSE_I * 2);

        // MoE scratch
        s_router_logits_ = s_arena_->alloc((size_t)MAX_B * MimoConfig::NUM_EXPERTS * sizeof(float));
        s_exp_ids_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_exp_weights_   = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(float));
        s_moe_mid_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * MimoConfig::MOE_INTER * 2);
        s_moe_out_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * H * 2);
        s_bkt_offsets_   = s_arena_->alloc(257 * sizeof(uint32_t));
        s_bkt_sorted_    = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_bkt_tiles_     = s_arena_->alloc((size_t)(256 + MAX_B * MimoConfig::TOP_K) * 8);
        s_ind_gu_        = s_arena_->alloc(16);
        s_ind_down_      = s_arena_->alloc(16);

        // Logits + argmax (support up to MAX_VERIFY_B = 8 concurrent logit rows)
        uint32_t chunks = (V + 1023u) / 1024u;
        s_logits_     = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_val2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_out_tok_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
        s_out_margin_ = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));

        // DFlash buffers (if loaded)
        if (weights_.dflash.loaded) {
            df_kv_stride_ = DFLASH_RING * MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                df_k_ring_[i] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[i] = s_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) {
                s_df_cap_h_[k] = s_arena_->alloc((size_t)MAX_B * H * 2);
            }
            s_df_concat_   = s_arena_->alloc((size_t)MAX_B * 5u * H * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)MAX_B * 1024u * 2);
            s_df_h_        = s_arena_->alloc((size_t)MAX_VERIFY_B * H * 2);
            s_df_norm_     = s_arena_->alloc((size_t)MAX_VERIFY_B * H * 2);
            s_df_q_        = s_arena_->alloc((size_t)MAX_VERIFY_B * 8192u * 2);
            s_df_q_rot_    = s_arena_->alloc((size_t)MAX_VERIFY_B * 8192u * 2);
            s_df_k_        = s_arena_->alloc((size_t)MAX_VERIFY_B * 1024u * 2);
            s_df_k_rot_    = s_arena_->alloc((size_t)MAX_VERIFY_B * 1024u * 2);
            s_df_v_        = s_arena_->alloc((size_t)MAX_VERIFY_B * 1024u * 2);
            s_df_v_sc_     = s_arena_->alloc((size_t)MAX_VERIFY_B * 1024u * 2);
            s_df_aout_     = s_arena_->alloc((size_t)MAX_VERIFY_B * 8192u * 2);
            s_df_mlp_      = s_arena_->alloc((size_t)MAX_VERIFY_B * MimoConfig::DENSE_I * 2);
            s_df_logits_   = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
            s_df_out_tok_  = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
            s_df_margin_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
            s_df_b_slots_  = s_arena_->alloc(MAX_SLOTS * sizeof(int32_t));
            s_df_b_ctxs_   = s_arena_->alloc(MAX_SLOTS * sizeof(uint32_t));
            s_df_b_qpos_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(uint32_t));
        }
    }

    // ========================================================================
    // Dispatch Helpers
    // ========================================================================
    void enc_fp8_linear(uint64_t x_addr, const Fp8Linear& w, uint64_t aux_addr, uint64_t y_addr,
                        uint32_t B, uint32_t flags = 0) {
        if (B == 1u) {
            Fp8GemvParams p{1u, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_b1_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (B <= 8u) {
            Fp8GemvParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            Fp8NaxParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_nax_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        }
    }

    void enc_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t aux_addr, uint64_t y_addr,
                         uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B == 1u) {
            Bf16GemvParams p{1u, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_b1_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (B <= 8u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, (B + 7u) >> 3, 1, 64, 1, 1);
        } else {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        }
    }

    void enc_rms_norm(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, MimoConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, y_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_q8_linear(uint64_t x_addr, const Q8Linear& w, uint64_t aux_addr, uint64_t y_addr,
                       uint32_t B, uint32_t flags) {
        bool use_nax = (df_use_nax_c1_ && B >= 7u);
        bool use_q4_2r = (!use_nax && w.is_q4 && B <= 8u);
        Q8NaxParams p{B, w.N, w.K, flags};
        if (use_nax) {
            mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_nax_gemm_ : p_q8_nax_gemm_);
        } else if (use_q4_2r) {
            mm_enc_set_pipeline(ctx_, p_q4_mb_2r_);
        } else {
            mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_mb_ : p_q8_nax_);
        }
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
        mm_argtable_set_addr(at_, 4, y_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (use_nax) {
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else if (use_q4_2r) {
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
        }
    }

    void enc_q8_gu_silu(uint64_t x_addr, const Q8Linear& wg, const Q8Linear& wu, uint64_t y_addr, uint32_t B) {
        bool use_nax = (df_use_nax_c1_ && B >= 7u);
        Q8NaxParams p{B, wg.N, wg.K, 1u};
        if (use_nax) {
            mm_enc_set_pipeline(ctx_, wg.is_q4 ? p_q4_gu_nax_gemm_ : p_q8_gu_nax_gemm_);
        } else {
            mm_enc_set_pipeline(ctx_, wg.is_q4 ? p_q4_gu_mb_ : p_q8_gu_nax_);
        }
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, wu.w.gpu_addr);
        mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
        mm_argtable_set_addr(at_, 5, y_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (use_nax) {
            mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else {
            mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits_addr, uint64_t out_tok_addr, uint64_t out_margin_addr, uint32_t B) {
        uint32_t V = MimoConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, out_tok_addr);
        mm_argtable_set_addr(at_, 4, out_margin_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    // ========================================================================
    // Full 48-Layer Target Graph Encoding
    // ========================================================================
    void encode_target_layers(uint32_t B, bool single_slot, int slot, uint32_t start_pos,
                              bool compute_all_logits, bool capture_dflash_h) {
        constexpr uint32_t H = MimoConfig::H;

        // 1. Embed gather
        {
            EmbedParams ep{B, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // 2. 48 Transformer layers
        int df_cap_slot = 0;
        for (int l = 0; l < MimoConfig::NUM_LAYERS; ++l) {
            const auto& L = weights_.layers[l];

            // 2a. Input RMSNorm
            enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
            mm_enc_barrier(ctx_);

            // 2b. Fused QKV projection (FP8, scale_shift=6 for Full, 7 for SWA)
            enc_fp8_linear(s_norm_.gpu_addr, L.qkv_proj, 0, s_qkv_.gpu_addr, B, 0);
            mm_enc_barrier(ctx_);

            // 2c. Partial NeoX RoPE (64 dims) + V*0.707 + KV cache write
            const Slice& kc = L.is_swa ? kv_swa_k_[swa_idx_[l]] : kv_full_k_[full_idx_[l]];
            const Slice& vc = L.is_swa ? kv_swa_v_[swa_idx_[l]] : kv_full_v_[full_idx_[l]];
            uint32_t kv_h = L.is_swa ? MimoConfig::SWA_KV_HEADS : MimoConfig::FULL_KV_HEADS;
            uint32_t cap  = L.is_swa ? SWA_RING : max_ctx_;
            uint32_t sk   = L.is_swa ? swa_k_stride_ : full_k_stride_;
            uint32_t sv   = L.is_swa ? swa_v_stride_ : full_v_stride_;
            bool use_full_nax = (single_slot && !L.is_swa && B >= 16u);
            {
                QkvPrepParams qp{
                    B, MimoConfig::Q_HEADS, kv_h, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM,
                    L.qkv_proj.N, cap, L.is_swa ? 1u : 0u, use_full_nax ? 1u : 0u, sk, sv,
                    L.is_swa ? MimoConfig::SWA_ROPE_THETA : MimoConfig::FULL_ROPE_THETA,
                    MimoConfig::V_SCALE
                };
                mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, kc.gpu_addr);
                mm_argtable_set_addr(at_, 5, vc.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS + kv_h, B, 1, 192, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // 2d. GQA SDPA (Direct-device BQ=64 NAX for Full prefill, BQ=32 NAX for SWA prefill, split-SG for decode)
            float attn_scale = 1.0f / std::sqrt((float)MimoConfig::HEAD_DIM);
            if (use_full_nax) {
                GqaPrefillParams gp{
                    B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, kv_h, cap,
                    0u, MimoConfig::SWA_WINDOW, 0u,
                    sk, sv, attn_scale
                };
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
            } else if (single_slot && B >= 16u) {
                GqaPrefillParams gp{
                    B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, kv_h, cap,
                    1u, MimoConfig::SWA_WINDOW, 1u,
                    sk, sv, attn_scale
                };
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
            } else {
                GqaDecodeParams gp{
                    B, MimoConfig::Q_HEADS, kv_h, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM, cap,
                    L.is_swa ? 1u : 0u, MimoConfig::SWA_WINDOW, L.is_swa ? 1u : 0u,
                    sk, sv, attn_scale
                };
                mm_enc_set_pipeline(ctx_, p_gqa_decode_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc.gpu_addr);
                mm_argtable_set_addr(at_, 2, vc.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.is_swa ? L.attn_sink.gpu_addr : s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            // 2e. o_proj (BF16) + fused residual add into s_hidden_
            enc_bf16_linear(s_attn_out_.gpu_addr, L.o_proj.gpu_addr, s_hidden_.gpu_addr,
                            s_hidden_.gpu_addr, B, H, MimoConfig::O_IN_DIM, 3u); // bit0=bf16, bit1=add_residual
            mm_enc_barrier(ctx_);

            // 2f. Post-attention RMSNorm
            enc_rms_norm(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
            mm_enc_barrier(ctx_);

            // 2g. MLP (Dense FP8 on layer 0, MXFP4 MoE on layers 1..47)
            if (!L.is_moe) {
                if (B == 1u) {
                    Fp8GemvParams p{1u, MimoConfig::DENSE_I, H, H >> 7, 7u, 0u};
                    mm_enc_set_pipeline(ctx_, p_fp8_gu_b1_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, L.dense_mlp.gate.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.dense_mlp.gate.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.dense_mlp.up.w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.dense_mlp.up.s.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_dense_g_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (MimoConfig::DENSE_I + 3u) >> 2, 1, 1, 64, 1, 1);
                } else if (B <= 8u) {
                    Fp8GemvParams p{B, MimoConfig::DENSE_I, H, H >> 7, 7u, 0u};
                    mm_enc_set_pipeline(ctx_, p_fp8_gu_mb_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, L.dense_mlp.gate.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.dense_mlp.gate.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.dense_mlp.up.w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.dense_mlp.up.s.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_dense_g_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (MimoConfig::DENSE_I + 3u) >> 2, (B + 3u) >> 2, 1, 64, 1, 1);
                } else {
                    enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.gate, 0, s_dense_g_.gpu_addr, B, 0);
                    enc_fp8_linear(s_norm_.gpu_addr, L.dense_mlp.up,   0, s_dense_u_.gpu_addr, B, 0);
                    mm_enc_barrier(ctx_);
                    PairElemParams pp{B * MimoConfig::DENSE_I};
                    mm_enc_set_pipeline(ctx_, p_silu_pair_);
                    mm_argtable_set_addr(at_, 0, s_dense_g_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_dense_u_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_dense_g_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
                enc_fp8_linear(s_dense_g_.gpu_addr, L.dense_mlp.down, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, 2u);
                mm_enc_barrier(ctx_);
            } else {
                // Router GEMV/GEMM -> F32 [B, 256]
                enc_bf16_linear(s_norm_.gpu_addr, L.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr,
                                B, MimoConfig::NUM_EXPERTS, H, 0u);
                mm_enc_barrier(ctx_);

                // Router top-8 select
                {
                    RouterParams rp{B, MimoConfig::NUM_EXPERTS, H, MimoConfig::TOP_K};
                    mm_enc_set_pipeline(ctx_, p_router_topk_);
                    mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                // MXFP4 Experts: B=1 direct, B=2..8 bucketed verify, B>=9 bucketed NAX!
                if (B == 1u) {
                    MoeMxfp4Params gp{1u, MimoConfig::TOP_K, MimoConfig::MOE_INTER, H};
                    mm_enc_set_pipeline(ctx_, p_moe_gu_mb_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.moe.exp_w1_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w3_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (MimoConfig::MOE_INTER + 3u) >> 2, MimoConfig::TOP_K, 1, 64, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeMxfp4Params dp{1u, MimoConfig::TOP_K, H, MimoConfig::MOE_INTER};
                    mm_enc_set_pipeline(ctx_, p_moe_down_mb_);
                    mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L.moe.exp_w2_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, L.moe.exp_w2_s.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dp, sizeof(dp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (H + 3u) >> 2, MimoConfig::TOP_K, 1, 64, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    bool use_nax = (B >= 9u);
                    uint32_t tm = use_nax ? 64u : 16u;
                    MoeBucketBuildParams bp{
                        B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS,
                        use_nax ? (uint32_t)((MimoConfig::MOE_INTER >> 6) * 2u) : (uint32_t)(MimoConfig::MOE_INTER >> 3),
                        use_nax ? (uint32_t)(H >> 6) : (uint32_t)(H >> 3),
                        tm
                    };
                    mm_enc_set_pipeline(ctx_, p_moe_buckets_);
                    mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, tm};
                    mm_enc_set_pipeline(ctx_, use_nax ? p_moe_bkt_gu_ : p_moe_ver_gu_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                    mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                    if (use_nax) {
                        mm_argtable_set_addr(at_, 9, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    } else {
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    }
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                    if (use_nax) {
                        PairElemParams pp{B * MimoConfig::TOP_K * MimoConfig::MOE_INTER};
                        mm_enc_set_pipeline(ctx_, p_silu_pair_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }

                    MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, tm};
                    mm_enc_set_pipeline(ctx_, use_nax ? p_moe_bkt_down_ : p_moe_ver_down_);
                    mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                // Weighted combine + residual add into s_hidden_
                {
                    MoeCombineAddParams cp{B, H, MimoConfig::TOP_K};
                    mm_enc_set_pipeline(ctx_, p_moe_combine_add_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &cp, sizeof(cp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }

            // Optional DFlash target hidden state capture at layers {0, 11, 23, 35, 47}
            if (capture_dflash_h && df_cap_slot < 5 && l == MimoConfig::DFLASH_TARGET_IDS[df_cap_slot]) {
                mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset,
                                s_df_cap_h_[df_cap_slot].buf, s_df_cap_h_[df_cap_slot].offset,
                                (size_t)B * H * 2);
                mm_enc_barrier(ctx_);
                ++df_cap_slot;
            }
        }

        // 3. Final norm + LM head + argmax
        uint32_t logit_B = compute_all_logits ? B : 1u;
        uint64_t h_src = compute_all_logits ? s_hidden_.gpu_addr
                                            : (s_hidden_.gpu_addr + (uint64_t)(B - 1u) * H * 2);
        enc_rms_norm(h_src, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, logit_B, H);
        mm_enc_barrier(ctx_);

        enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr,
                        logit_B, MimoConfig::VOCAB_SIZE, H, 0u);
        mm_enc_barrier(ctx_);

        enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, logit_B);
    }

    // ========================================================================
    // DFlash Context Ingestion + Q4_0 Parallel Block-8 Drafting (Fused 1-Submit!)
    // ========================================================================
    void encode_dflash_ingest(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;

        // 1. Concat 5 captured layers [count, 20480]
        {
            DFlashConcatParams cp{count, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_);
            for (int k = 0; k < 5; ++k) {
                mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr + (uint64_t)row_off * H * 2);
            }
            mm_argtable_set_addr(at_, 5, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // 2. fc([count, 20480] -> [count, 4096]) + hidden_norm
        if (count <= 8u) {
            enc_q8_linear(s_df_concat_.gpu_addr, DF.fc_q8, 0, s_df_ctx_proj_.gpu_addr, count, 1u);
        } else {
            enc_bf16_linear(s_df_concat_.gpu_addr, DF.fc.gpu_addr, 0, s_df_ctx_proj_.gpu_addr, count, H, 5u * H, 1u);
        }
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, count, H);
        mm_enc_barrier(ctx_);

        // 3. Project K_ctx & V_ctx (Q8_0 NAX!) for each of the 5 DFlash layers into ring-1024 KV cache
        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            uint64_t k_ring_slot = df_k_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring_slot = df_v_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashHeadPrepParams kp{
                    count, MimoConfig::DFLASH_KV_HEADS, start_pos, 1u, DFLASH_RING,
                    MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE
                };
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_ring_slot);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlashHeadPrepParams vp{
                    count, MimoConfig::DFLASH_KV_HEADS, start_pos, 1u, DFLASH_RING,
                    MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE
                };
                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, v_ring_slot);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &vp, sizeof(vp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void flush_all_pending_dflash_ingests() {
        if (!weights_.dflash.loaded) return;
        bool any = false;
        for (uint32_t s = 0; s < num_slots_; ++s) if (pending_df_cnt_[s] > 0) any = true;
        if (!any) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_df_cnt_[s] > 0) {
                encode_dflash_ingest((int)s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                pending_df_cnt_[s] = 0;
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash_ingest_captured(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (!weights_.dflash.loaded || count == 0) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, row_off, count, start_pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos) {
        constexpr uint32_t BS = MimoConfig::DFLASH_BLOCK; // 8
        constexpr uint32_t K = BS - 1u;                   // 7
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;

        // Build noise_embedding [8, 4096]: row 0 = embed_tokens[anchor_tok], rows 1..7 = mask_embedding
        uint8_t* dst = static_cast<uint8_t*>(s_df_h_.cpu_ptr);
        const uint8_t* emb = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_tok * H * 2;
        const uint8_t* msk = static_cast<const uint8_t*>(DF.mask_embedding.cpu_ptr);
        std::memcpy(dst, emb, H * 2);
        for (uint32_t i = 1; i < BS; ++i) std::memcpy(dst + (size_t)i * H * 2, msk, H * 2);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Fused deferred ingest from previous round (saves 1 full GPU submit+wait round-trip!)
        if (pending_df_cnt_[slot] > 0) {
            encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]);
            pending_df_cnt_[slot] = 0;
        }

        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            uint64_t k_ring_slot = df_k_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring_slot = df_v_ring_[i].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            enc_rms_norm(s_df_h_.gpu_addr, DL.attn_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
            mm_enc_barrier(ctx_);

            enc_q8_linear(s_df_norm_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, BS, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, BS, 1u);
            enc_q8_linear(s_df_norm_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlashHeadPrepParams qp{BS, 64u, start_pos, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64u, BS, 1, 128, 1, 1);

                DFlashHeadPrepParams kp{BS, 8u, start_pos, 0u, DFLASH_RING, MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 8u, BS, 1, 128, 1, 1);

                mm_enc_set_pipeline(ctx_, p_df_v_prep_);
                mm_argtable_set_addr(at_, 0, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 8u, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }

            {
                DFlashAttnParams ap{BS, start_pos, MimoConfig::DFLASH_WINDOW, DFLASH_RING, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, k_ring_slot);
                mm_argtable_set_addr(at_, 2, v_ring_slot);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_sc_.gpu_addr);
                mm_argtable_set_addr(at_, 5, DL.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 64u, BS, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q8_linear(s_df_aout_.gpu_addr, DL.o_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, BS, 3u);
            mm_enc_barrier(ctx_);

            enc_rms_norm(s_df_h_.gpu_addr, DL.ffn_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
            mm_enc_barrier(ctx_);

            // 1-pass Q8_0 NAX Gate+Up+SiLU for ALL BS=8 tokens!
            enc_q8_gu_silu(s_df_norm_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, BS);
            mm_enc_barrier(ctx_);

            enc_q8_linear(s_df_mlp_.gpu_addr, DL.down_proj, s_df_h_.gpu_addr, s_df_h_.gpu_addr, BS, 3u);
            mm_enc_barrier(ctx_);
        }

        // Final norm on rows 1..7 + Q8_0 NAX draft lm_head + argmax + top1-top2 margin!
        enc_rms_norm(s_df_h_.gpu_addr + (uint64_t)H * 2, DF.norm.gpu_addr, s_df_norm_.gpu_addr, K, H);
        mm_enc_barrier(ctx_);

        enc_q8_linear(s_df_norm_.gpu_addr, DF.lm_head_q8, 0, s_df_logits_.gpu_addr, K, 0u);
        mm_enc_barrier(ctx_);

        enc_argmax(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr, K);

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ========================================================================
    // Prefix Cache Save / Restore
    // ========================================================================
    void save_prefix_snapshot(int slot) {
        uint32_t len = slot_seq_len_[slot];
        if (len < 256 || len > max_ctx_) return;
        // Deduplicate
        for (const auto& s : prefix_cache_) {
            if (s.len == len && s.tokens == slot_tokens_[slot]) return;
        }
        if (prefix_cache_.size() >= 4) prefix_cache_.erase(prefix_cache_.begin());

        PrefixSnapshot snap;
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.full_k.resize(9);
        snap.full_v.resize(9);
        size_t fk_head = (size_t)len * MimoConfig::HEAD_DIM;
        size_t fv_head = (size_t)len * MimoConfig::V_HEAD_DIM;
        size_t fk_cap  = (size_t)max_ctx_ * MimoConfig::HEAD_DIM;
        size_t fv_cap  = (size_t)max_ctx_ * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < 9; ++i) {
            snap.full_k[i].resize(fk_head * MimoConfig::FULL_KV_HEADS);
            snap.full_v[i].resize(fv_head * MimoConfig::FULL_KV_HEADS);
            const uint16_t* ks = static_cast<const uint16_t*>(kv_full_k_[i].cpu_ptr) + (size_t)slot * full_k_stride_;
            const uint16_t* vs = static_cast<const uint16_t*>(kv_full_v_[i].cpu_ptr) + (size_t)slot * full_v_stride_;
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                std::memcpy(snap.full_k[i].data() + (size_t)h * fk_head, ks + (size_t)h * fk_cap, fk_head * 2);
                std::memcpy(snap.full_v[i].data() + (size_t)h * fv_head, vs + (size_t)h * fv_cap, fv_head * 2);
            }
        }

        snap.swa_len = std::min(len, 256u);
        snap.swa_k.resize(39);
        snap.swa_v.resize(39);
        size_t sk_row = MimoConfig::SWA_KV_HEADS * MimoConfig::HEAD_DIM;
        size_t sv_row = MimoConfig::SWA_KV_HEADS * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < 39; ++i) {
            snap.swa_k[i].resize((size_t)snap.swa_len * sk_row);
            snap.swa_v[i].resize((size_t)snap.swa_len * sv_row);
            const uint16_t* ks = static_cast<const uint16_t*>(kv_swa_k_[i].cpu_ptr) + (size_t)slot * swa_k_stride_;
            const uint16_t* vs = static_cast<const uint16_t*>(kv_swa_v_[i].cpu_ptr) + (size_t)slot * swa_v_stride_;
            for (uint32_t j = 0; j < snap.swa_len; ++j) {
                uint32_t pos = len - snap.swa_len + j;
                uint32_t rp = pos & (SWA_RING - 1u);
                std::memcpy(snap.swa_k[i].data() + (size_t)j * sk_row, ks + (size_t)rp * sk_row, sk_row * 2);
                std::memcpy(snap.swa_v[i].data() + (size_t)j * sv_row, vs + (size_t)rp * sv_row, sv_row * 2);
            }
        }

        if (weights_.dflash.loaded && slot_df_len_[slot] == len) {
            snap.df_len = std::min(len, DFLASH_RING);
            snap.df_k.resize(MimoConfig::DFLASH_LAYERS);
            snap.df_v.resize(MimoConfig::DFLASH_LAYERS);
            size_t dr = MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                snap.df_k[i].resize((size_t)snap.df_len * dr);
                snap.df_v[i].resize((size_t)snap.df_len * dr);
                const uint16_t* ks = static_cast<const uint16_t*>(df_k_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                const uint16_t* vs = static_cast<const uint16_t*>(df_v_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                for (uint32_t j = 0; j < snap.df_len; ++j) {
                    uint32_t pos = len - snap.df_len + j;
                    uint32_t rp = pos & (DFLASH_RING - 1u);
                    std::memcpy(snap.df_k[i].data() + (size_t)j * dr, ks + (size_t)rp * dr, dr * 2);
                    std::memcpy(snap.df_v[i].data() + (size_t)j * dr, vs + (size_t)rp * dr, dr * 2);
                }
            }
        }
        prefix_cache_.push_back(std::move(snap));
    }

    void restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t restore_len) {
        size_t fk_src_h = (size_t)snap.len * MimoConfig::HEAD_DIM;
        size_t fv_src_h = (size_t)snap.len * MimoConfig::V_HEAD_DIM;
        size_t fk_cp_h  = (size_t)restore_len * MimoConfig::HEAD_DIM;
        size_t fv_cp_h  = (size_t)restore_len * MimoConfig::V_HEAD_DIM;
        size_t fk_cap   = (size_t)max_ctx_ * MimoConfig::HEAD_DIM;
        size_t fv_cap   = (size_t)max_ctx_ * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < 9; ++i) {
            uint16_t* kd = static_cast<uint16_t*>(kv_full_k_[i].cpu_ptr) + (size_t)slot * full_k_stride_;
            uint16_t* vd = static_cast<uint16_t*>(kv_full_v_[i].cpu_ptr) + (size_t)slot * full_v_stride_;
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                std::memcpy(kd + (size_t)h * fk_cap, snap.full_k[i].data() + (size_t)h * fk_src_h, fk_cp_h * 2);
                std::memcpy(vd + (size_t)h * fv_cap, snap.full_v[i].data() + (size_t)h * fv_src_h, fv_cp_h * 2);
            }
        }
        size_t sk_row = MimoConfig::SWA_KV_HEADS * MimoConfig::HEAD_DIM;
        size_t sv_row = MimoConfig::SWA_KV_HEADS * MimoConfig::V_HEAD_DIM;
        uint32_t swa_base = snap.len - snap.swa_len;
        for (int i = 0; i < 39; ++i) {
            uint16_t* kd = static_cast<uint16_t*>(kv_swa_k_[i].cpu_ptr) + (size_t)slot * swa_k_stride_;
            uint16_t* vd = static_cast<uint16_t*>(kv_swa_v_[i].cpu_ptr) + (size_t)slot * swa_v_stride_;
            for (uint32_t j = 0; j < snap.swa_len; ++j) {
                uint32_t pos = swa_base + j;
                if (pos >= restore_len) break;
                uint32_t rp = pos & (SWA_RING - 1u);
                std::memcpy(kd + (size_t)rp * sk_row, snap.swa_k[i].data() + (size_t)j * sk_row, sk_row * 2);
                std::memcpy(vd + (size_t)rp * sv_row, snap.swa_v[i].data() + (size_t)j * sv_row, sv_row * 2);
            }
        }
        if (weights_.dflash.loaded && snap.df_len > 0) {
            size_t dr = MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            uint32_t df_base = snap.len - snap.df_len;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                uint16_t* kd = static_cast<uint16_t*>(df_k_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                uint16_t* vd = static_cast<uint16_t*>(df_v_ring_[i].cpu_ptr) + (size_t)slot * df_kv_stride_;
                for (uint32_t j = 0; j < snap.df_len; ++j) {
                    uint32_t pos = df_base + j;
                    if (pos >= restore_len) break;
                    uint32_t rp = pos & (DFLASH_RING - 1u);
                    std::memcpy(kd + (size_t)rp * dr, snap.df_k[i].data() + (size_t)j * dr, dr * 2);
                    std::memcpy(vd + (size_t)rp * dr, snap.df_v[i].data() + (size_t)j * dr, dr * 2);
                }
            }
        }
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    MimoWeights weights_;

    uint32_t max_ctx_ = 32768;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t full_k_stride_ = 0, full_v_stride_ = 0;
    uint32_t swa_k_stride_ = 0, swa_v_stride_ = 0;
    uint32_t df_kv_stride_ = 0;
    int full_idx_[MimoConfig::NUM_LAYERS] = {};
    int swa_idx_[MimoConfig::NUM_LAYERS] = {};

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    std::vector<PrefixSnapshot> prefix_cache_;

    void init_pruner_state() {
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 7; ++i) {
                cal_num_[m][i] = 3.6f; // prior ~0.90
                cal_den_[m][i] = 4.0f;
            }
        }
        ema_prop_c1_ms_ = 2.4;
        const double seed_c1[9] = {0.0, 17.5, 21.5, 23.0, 24.5, 26.8, 28.7, 30.8, 32.7};
        for (int b = 0; b <= 8; ++b) ema_ver_c1_ms_[b] = seed_c1[b];
        for (int s = 0; s <= 4; ++s) {
            ema_prop_batch_ms_[s] = 3.0;
            for (int m = 0; m <= 24; ++m) {
                if (m <= 8) ema_ver_batch_ms_[s][m] = 18.0 + 2.4 * m;
                else        ema_ver_batch_ms_[s][m] = 36.5 + 0.85 * m; // profiled M=12:46.7, M=16:50.1, M=20:53.5, M=24:56.9
            }
        }
    }

    void update_ver_c1_ema(uint32_t B, double ms) {
        if (B < 1u || B > 8u) return;
        ms = std::clamp(ms, 5.0, 120.0);
        ema_ver_c1_ms_[B] = 0.85 * ema_ver_c1_ms_[B] + 0.15 * ms;
        for (uint32_t b = B + 1u; b <= 8u; ++b) {
            if (ema_ver_c1_ms_[b] < ema_ver_c1_ms_[b - 1u] + 0.4) ema_ver_c1_ms_[b] = ema_ver_c1_ms_[b - 1u] + 0.4;
        }
        for (uint32_t b = B; b > 1u; --b) {
            if (ema_ver_c1_ms_[b - 1u] > ema_ver_c1_ms_[b] - 0.4) ema_ver_c1_ms_[b - 1u] = ema_ver_c1_ms_[b] - 0.4;
        }
    }

    void update_ver_batch_ema(uint32_t B_streams, uint32_t M, double ms) {
        if (B_streams < 2u || B_streams > MAX_SLOTS || M < B_streams || M > 24u) return;
        ms = std::clamp(ms, 8.0, 200.0);
        double old = ema_ver_batch_ms_[B_streams][M];
        double nw  = 0.80 * old + 0.20 * ms;
        double delta = nw - old;
        ema_ver_batch_ms_[B_streams][M] = nw;
        // Propagate regime shift smoothly within the same kernel regime (M<=8 vs M>=9)
        uint32_t lo = (M <= 8u) ? B_streams : 9u;
        uint32_t hi = (M <= 8u) ? 8u : 24u;
        for (uint32_t m = lo; m <= hi; ++m) {
            if (m != M) ema_ver_batch_ms_[B_streams][m] = std::clamp(ema_ver_batch_ms_[B_streams][m] + 0.35 * delta, 8.0, 200.0);
        }
        for (uint32_t m = M + 1u; m <= 24u; ++m) {
            if (ema_ver_batch_ms_[B_streams][m] < ema_ver_batch_ms_[B_streams][m - 1u] + 0.35)
                ema_ver_batch_ms_[B_streams][m] = ema_ver_batch_ms_[B_streams][m - 1u] + 0.35;
        }
        for (uint32_t m = M; m > B_streams; --m) {
            if (ema_ver_batch_ms_[B_streams][m - 1u] > ema_ver_batch_ms_[B_streams][m] - 0.35)
                ema_ver_batch_ms_[B_streams][m - 1u] = ema_ver_batch_ms_[B_streams][m] - 0.35;
        }
    }

    bool dflash_enabled_ = true;
    bool bayes_pruner_ = true;
    bool df_use_nax_c1_ = false;
    float dflash_tau_ = 0.65f;
    uint32_t batch_k_ = 0u; // 0 = Bayes-Optimal Marginal-Cost R* Pruner!
    uint32_t batch_max_m_ = 24u;
    DFlashStats df_stats_;
    float cal_num_[2][7] = {};
    float cal_den_[2][7] = {};
    double ema_prop_c1_ms_ = 2.4;
    double ema_ver_c1_ms_[9] = {};
    double ema_prop_batch_ms_[MAX_SLOTS + 1] = {};
    double ema_ver_batch_ms_[MAX_SLOTS + 1][25] = {};

    // Pipelines
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_vec_add_ = nullptr;
    MMPipeline* p_fp8_b1_ = nullptr;
    MMPipeline* p_fp8_gu_b1_ = nullptr;
    MMPipeline* p_fp8_mb_ = nullptr;
    MMPipeline* p_fp8_gu_mb_ = nullptr;
    MMPipeline* p_bf16_b1_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_gu_mb_ = nullptr;
    MMPipeline* p_q8_nax_ = nullptr;
    MMPipeline* p_q8_gu_nax_ = nullptr;
    MMPipeline* p_q8_nax_gemm_ = nullptr;
    MMPipeline* p_q8_gu_nax_gemm_ = nullptr;
    MMPipeline* p_q4_mb_ = nullptr;
    MMPipeline* p_q4_mb_2r_ = nullptr;
    MMPipeline* p_q4_gu_mb_ = nullptr;
    MMPipeline* p_q4_nax_gemm_ = nullptr;
    MMPipeline* p_q4_gu_nax_gemm_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_router_topk_ = nullptr;
    MMPipeline* p_moe_gu_mb_ = nullptr;
    MMPipeline* p_moe_down_mb_ = nullptr;
    MMPipeline* p_moe_combine_add_ = nullptr;
    MMPipeline* p_qkv_prep_ = nullptr;
    MMPipeline* p_gqa_decode_ = nullptr;
    MMPipeline* p_fp8_nax_ = nullptr;
    MMPipeline* p_bf16_nax_ = nullptr;
    MMPipeline* p_silu_pair_ = nullptr;
    MMPipeline* p_moe_buckets_ = nullptr;
    MMPipeline* p_moe_bkt_gu_ = nullptr;
    MMPipeline* p_moe_bkt_down_ = nullptr;
    MMPipeline* p_moe_ver_gu_ = nullptr;
    MMPipeline* p_moe_ver_down_ = nullptr;
    MMPipeline* p_gqa_prefill_ = nullptr;
    MMPipeline* p_gqa_prefill_full_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_v_prep_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_gather_draft_ = nullptr;

    // KV caches & scratch slices
    Slice kv_full_k_[9], kv_full_v_[9];
    Slice kv_swa_k_[39], kv_swa_v_[39];
    Slice df_k_ring_[MimoConfig::DFLASH_LAYERS], df_v_ring_[MimoConfig::DFLASH_LAYERS];

    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_;
    Slice s_hidden_, s_norm_, s_qkv_, s_q_rot_, s_attn_out_;
    Slice s_dense_g_, s_dense_u_;
    Slice s_router_logits_, s_exp_ids_, s_exp_weights_, s_moe_mid_, s_moe_out_;
    Slice s_bkt_offsets_, s_bkt_sorted_, s_bkt_tiles_, s_ind_gu_, s_ind_down_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_out_tok_, s_out_margin_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_h_, s_df_norm_, s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_v_sc_;
    Slice s_df_aout_, s_df_mlp_, s_df_logits_, s_df_out_tok_, s_df_margin_;
    Slice s_df_b_slots_, s_df_b_ctxs_, s_df_b_qpos_;
};

} // namespace mimo
