#pragma once
#include <algorithm>
#include <arm_neon.h>
#include <atomic>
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
    uint32_t slot_stride_k, slot_stride_v, tree_row, tree_kv_pos;
    float rope_base, v_scale;
};
struct GqaDecodeParams {
    uint32_t B, q_heads, kv_heads, head_dim, v_dim, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v, tree_row, tree_kv_pos;
    float scale;
};
struct Fp8NaxParams { uint32_t M, N, K, n_kb, scale_shift, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
struct PairElemParams { uint32_t n; };
struct MoeBucketBuildParams { uint32_t total_slots, num_experts, n_tiles_gu, n_tiles_down, tile_m; };
struct RouterBucketsParams { uint32_t B, E, top_k, n_tiles_gu, n_tiles_down, tile_m; };
struct MoeBucketNaxParams { uint32_t top_k, N, K, tile_m; };
struct GqaPrefillParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, cache_cap, is_swa, window, has_sink;
    uint32_t slot_stride_k, slot_stride_v;
    float scale;
};
struct GqaPrefillSplitKVParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, cache_cap, num_splits;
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
struct MoeBkt128R4Params { uint32_t total_slots, num_experts, tile_m; };
struct MoeSegR4Params { uint32_t top_k, N, K; };
struct Fp8SegR4Params { uint32_t B, N, K, n_kb, scale_shift, flags; };
struct Fp8SkBn32R4Params { uint32_t B, N, K, n_kb, scale_shift, sk, flags; };
struct Bf16SkR4Params { int32_t M, N, K; uint32_t sk; };
struct SplitKReduceR4Params { uint32_t B, N, sk, flags; };
struct MoeVerifyR4Params { uint32_t top_k, N, K, tile_m; };
struct CandExtractParams { uint32_t B, V, chunks, max_cands; float delta; };
struct GatherRowsParams { uint32_t K, H; };
struct RouterBktSplitR6Params {
    uint32_t B, E, top_k, split_thresh, hi_tile_off;
    uint32_t lo_gu_tiles, lo_dn_tiles, hi_gu_tiles, hi_dn_tiles;
};
struct MoeNax16R6Params { uint32_t top_k, N, K, hi_tile_off; };
struct DFlashConcatBatchR6Params { uint32_t B_tot, H; };
struct DFlashIngestBatchR6Params {
    uint32_t B_tot, n_heads, ring_cap, slot_stride;
    float eps, rope_base, v_scale;
};
struct MoeR7Params { uint32_t top_k, N, K, tile_off; };
struct Q4R7Params { uint32_t M, N, K, flags; };
struct RouterBkt3WayR7Params {
    uint32_t B, E, top_k, split_thresh, mid_tile_off, hi_tile_off;
    uint32_t lo_gu_tiles, lo_dn_tiles, mid_gu_tiles, mid_dn_tiles, hi_gu_tiles, hi_dn_tiles;
};
struct Bkt3WayParR8Params {
    uint32_t total_slots, E, split_thresh, mid_tile_off, hi_tile_off;
    uint32_t lo_gu_tiles, lo_dn_tiles, mid_gu_tiles, mid_dn_tiles, hi_gu_tiles, hi_dn_tiles;
};

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

struct FullKvLayerTable {
    uint64_t k_ptrs[64];
    uint64_t v_ptrs[64];
    uint32_t caps[64];
};
static_assert(sizeof(FullKvLayerTable) == 1280, "FullKvLayerTable must match Metal layout");

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t len = 0;
    uint32_t full_cap = 0;
    uint32_t swa_len = 0;
    uint32_t df_len = 0;
    int32_t first_argmax = -1;
    uint64_t lru_tick = 0;
    bool gpu_allocated = false;
    std::unique_ptr<MetalArena> arena;
    Slice full_k[9];
    Slice full_v[9];
    Slice swa_k[39];
    Slice swa_v[39];
    Slice df_k[MimoConfig::DFLASH_LAYERS];
    Slice df_v[MimoConfig::DFLASH_LAYERS];
};

class MimoEngine {
public:
    static constexpr uint32_t MAX_SLOTS = 64;
    static constexpr uint32_t DEFAULT_MAX_CTX = 1048576u;
    static constexpr uint32_t SLOT0_INIT_CAP = 32768u;
    static constexpr uint32_t LAZY_INIT_CAP = 4096u;
    static constexpr uint32_t MAX_PREFIX_SNAP_LEN = 131072u;
    static constexpr uint32_t SWA_RING = 8192;
    static constexpr uint32_t DFLASH_RING = 1024;
    static constexpr uint32_t DFLASH_CAP = 4096;
    static constexpr uint32_t PREFILL_CHUNK = 4224;
    static constexpr uint32_t MAX_VERIFY_B = 256;
    static constexpr uint32_t CAND_MAX = 256;
    static constexpr uint32_t MID_TILE_OFF = 512;
    static constexpr uint32_t HI_TILE_OFF = 2048;

    static constexpr uint32_t next_full_tier(uint32_t need, uint32_t max_ctx) {
        constexpr uint32_t kTiers[] = {4096u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u};
        uint32_t req = std::min(max_ctx, std::max(need, 1u));
        for (uint32_t t : kTiers) {
            if (t >= req) return std::min(t, max_ctx);
        }
        return max_ctx;
    }

    static constexpr size_t full_kv_bytes_for_cap(uint32_t cap) {
        return 9ull * (size_t)MimoConfig::FULL_KV_HEADS * (size_t)cap *
               (size_t)(MimoConfig::HEAD_DIM + MimoConfig::V_HEAD_DIM) * 2ull;
    }

    MimoEngine() = default;
    ~MimoEngine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch_); dp(p_embed_); dp(p_rms_norm_); dp(p_vec_add_);
        dp(p_fp8_b1_); dp(p_fp8_gu_b1_); dp(p_fp8_mb_); dp(p_fp8_mb_hi_); dp(p_fp8_gu_mb_);
        dp(p_bf16_b1_); dp(p_bf16_mb_); dp(p_bf16_mb_hi_); dp(p_bf16_gu_mb_);
        dp(p_q8_nax_); dp(p_q8_gu_nax_);
        dp(p_q8_nax_gemm_); dp(p_q8_gu_nax_gemm_);
        dp(p_q4_mb_); dp(p_q4_mb_2r_); dp(p_q4_gu_mb_);
        dp(p_q4_nax_gemm_); dp(p_q4_gu_nax_gemm_);
        dp(p_argmax1_); dp(p_argmax2_); dp(p_router_topk_);
        dp(p_moe_gu_mb_); dp(p_moe_down_mb_); dp(p_moe_combine_add_);
        dp(p_qkv_prep_); dp(p_gqa_decode_);
        dp(p_fp8_nax_); dp(p_bf16_nax_); dp(p_silu_pair_);
        dp(p_moe_buckets_); dp(p_router_buckets_); dp(p_moe_pf_gather_x_); dp(p_moe_bkt_gu_); dp(p_moe_bkt_down_);
        dp(p_moe_ver_gu_); dp(p_moe_ver_down_); dp(p_gqa_prefill_); dp(p_gqa_prefill_full_);
        dp(p_gqa_prefill_full_skv_); dp(p_gqa_prefill_full_skv_red_);
        dp(p_df_concat5_); dp(p_df_qk_prep_); dp(p_df_v_prep_); dp(p_df_sdpa_);
        dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_gather_draft_);
        dp(p_moe_bkt128_r4_); dp(p_moe_up_seg128_r4_); dp(p_moe_dn_seg128_r4_);
        dp(p_fp8_seg128_r4_); dp(p_fp8_sk_m16_r4_); dp(p_fp8_sk_m32_r4_);
        dp(p_bf16_sk_m16_r4_); dp(p_bf16_sk_m32_r4_); dp(p_sk_reduce_r4_);
        dp(p_moe_ver_gu_r4_); dp(p_moe_ver_down_r4_);
        dp(p_gqa_prefill_full_r4_);
        dp(p_cand_max_r4_); dp(p_cand_filter_r4_);
        dp(p_gqa_full_bk128_r5_); dp(p_gqa_full_skv_bk128_r5_);
        dp(p_gqa_swa_direct_r5_); dp(p_gather_rows_r5_);
        dp(p_router_bkt_split_r6_); dp(p_moe_nax16_db_gu_r6_); dp(p_moe_nax16_db_dn_r6_);
        dp(p_df_concat5_batch_r6_); dp(p_df_qk_ingest_batch_r6_); dp(p_df_v_ingest_batch_r6_);
        dp(p_q4_nax_bm64_r6_); dp(p_q4_gu_nax_bm64_r6_); dp(p_q8_nax_bm64_r6_);
        dp(p_q4_b16_db_r7_); dp(p_q4_gu_b16_db_r7_);
        dp(p_q4_3tg_r7_); dp(p_q4_gu_3tg_r7_);
        dp(p_router_bkt_3way_r7_); dp(p_moe_nax64_gu_r7_); dp(p_moe_nax64_dn_r7_);
        dp(p_bkt_3way_par_r8_); dp(p_bkt128_par_r8_); dp(p_gqa_decode_grouped_r8_);
        prefix_cache_.clear();
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            full_kv_arena_[s].reset();
            slot_full_cap_[s] = 0u;
        }
        kv_arena_.reset();
        w_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              uint32_t max_ctx = DEFAULT_MAX_CTX, bool load_dflash = true, uint32_t num_slots = MAX_SLOTS) {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        max_ctx_ = std::clamp(max_ctx, 256u, DEFAULT_MAX_CTX);
        num_slots_ = std::clamp(num_slots, 1u, MAX_SLOTS);

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine] mm_init failed for %s\n", metallib_path.c_str());
            return false;
        }
        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        // Elastic per-slot Full-KV budget (keeps total residency safely inside 460 GiB / 90% WS while
        // serving full 64 slots AND up to 1,048,576 native context with +0.00 GiB cold RSS!):
        //   Weights (~160 GiB) + SWA/DFlash lazy ring (~99 GiB virtual, ~3-10 GiB touched) + Elastic Full KV
        const uint64_t swa_df_per_slot =
            39ull * 8ull * SWA_RING * (MimoConfig::HEAD_DIM + MimoConfig::V_HEAD_DIM) * 2ull +
            5ull * 2ull * DFLASH_RING * 8ull * 128ull * 2ull;
        const uint64_t ws_budget = (uint64_t)((double)di.max_recommended_working_set_size * 0.90);
        const uint64_t base_need = 162ull << 30;
        const uint64_t min_full_headroom = std::max<uint64_t>(24ull << 30, full_kv_bytes_for_cap(max_ctx_));
        uint32_t max_safe_slots = (ws_budget > base_need + min_full_headroom && swa_df_per_slot > 0ull)
            ? (uint32_t)std::clamp<uint64_t>((ws_budget - base_need - min_full_headroom) / swa_df_per_slot, 1ull, (uint64_t)MAX_SLOTS)
            : 4u;
        if (num_slots_ > max_safe_slots) num_slots_ = max_safe_slots;
        const uint64_t fixed_res = base_need + (uint64_t)num_slots_ * swa_df_per_slot;
        full_kv_budget_bytes_ = (ws_budget > fixed_res)
            ? (size_t)std::clamp<uint64_t>(ws_budget - fixed_res, min_full_headroom, 180ull << 30)
            : (size_t)min_full_headroom;
        fprintf(stderr, "[engine] Device: %s (%.1f GiB RAM, Metal4=%u, slots=%u/%u, max_ctx=%u, elastic_full_kv_budget=%.1f GiB)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4,
                num_slots_, max_safe_slots, max_ctx_, (double)full_kv_budget_bytes_ / (1024.0 * 1024.0 * 1024.0));

        auto load_p = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine] FAILED pipeline: %s\n", name);
            return p;
        };

        // Create ONLY p_first_touch_ synchronously; compile all ~90 PSOs across 4 threads CONCURRENTLY with weights_.load()!
        p_first_touch_ = load_p("first_touch_stripe");
        if (!p_first_touch_) return false;

        struct PsoSpec { MMPipeline** dst; const char* name; };
        PsoSpec specs[] = {
            {&p_embed_, "embed_gather_bf16"}, {&p_rms_norm_, "rms_norm_bf16"}, {&p_vec_add_, "vec_add_bf16"},
            {&p_fp8_b1_, "gemv_fp8_b1"}, {&p_fp8_gu_b1_, "gemv_fp8_gate_up_silu_b1"},
            {&p_fp8_mb_, "gemv_fp8_mb"}, {&p_fp8_mb_hi_, "gemv_fp8_mb_hi"}, {&p_fp8_gu_mb_, "gemv_fp8_gate_up_silu_mb"},
            {&p_bf16_b1_, "gemv_bf16_b1"}, {&p_bf16_mb_, "gemv_bf16_mb"}, {&p_bf16_mb_hi_, "gemv_bf16_mb_hi"}, {&p_bf16_gu_mb_, "gemv_bf16_gate_up_silu_mb"},
            {&p_q8_nax_, "gemv_q8_mb"}, {&p_q8_gu_nax_, "gemv_q8_gate_up_silu_mb"},
            {&p_q8_nax_gemm_, "gemm_q8_nax"}, {&p_q8_gu_nax_gemm_, "gemm_q8_gu_silu_nax"},
            {&p_q4_mb_, "gemv_q4_mb"}, {&p_q4_mb_2r_, "gemv_q4_mb_2r_k"}, {&p_q4_gu_mb_, "gemv_q4_gate_up_silu_mb"},
            {&p_q4_nax_gemm_, "gemm_q4_nax"}, {&p_q4_gu_nax_gemm_, "gemm_q4_gu_silu_nax"},
            {&p_argmax1_, "argmax_f32_stage1"}, {&p_argmax2_, "argmax_f32_stage2"}, {&p_router_topk_, "mimo_router_topk_select"},
            {&p_moe_gu_mb_, "moe_mxfp4_gate_up_silu_mb"}, {&p_moe_down_mb_, "moe_mxfp4_down_mb"}, {&p_moe_combine_add_, "moe_combine_add_bf16"},
            {&p_qkv_prep_, "mimo_qkv_rope_kv_write"}, {&p_gqa_decode_, "mimo_gqa_decode_sdpa"},
            {&p_fp8_nax_, "gemm_fp8_nax"}, {&p_bf16_nax_, "gemm_bf16_nax"}, {&p_silu_pair_, "silu_pair_bf16"},
            {&p_moe_buckets_, "moe_build_buckets"}, {&p_router_buckets_, "mimo_router_topk_and_buckets"},
            {&p_moe_pf_gather_x_, "moe_pf_gather_x"}, {&p_moe_bkt_gu_, "moe_mxfp4_bucket_gu_silu"}, {&p_moe_bkt_down_, "moe_mxfp4_bucket_down"},
            {&p_moe_ver_gu_, "moe_mxfp4_verify_gu_silu"}, {&p_moe_ver_down_, "moe_mxfp4_verify_down"},
            {&p_gqa_prefill_, "mimo_gqa_prefill_nax"}, {&p_gqa_prefill_full_, "mimo_gqa_prefill_full_nax"},
            {&p_gqa_prefill_full_skv_, "mimo_gqa_prefill_full_splitkv"}, {&p_gqa_prefill_full_skv_red_, "mimo_gqa_prefill_full_splitkv_reduce"},
            {&p_df_concat5_, "dflash_concat5_bf16"}, {&p_df_qk_prep_, "dflash_qk_norm_rope"}, {&p_df_v_prep_, "dflash_v_scale_write"}, {&p_df_sdpa_, "dflash_noncausal_sdpa"},
            {&p_df_qk_batch_, "dflash_qk_norm_rope_batch"}, {&p_df_sdpa_batch_, "dflash_noncausal_sdpa_batch"}, {&p_df_gather_draft_, "dflash_gather_draft_rows"},
            {&p_moe_bkt128_r4_, "moe_build_buckets_128_r4"}, {&p_moe_up_seg128_r4_, "moe_mxfp4_up_seg128_r4"}, {&p_moe_dn_seg128_r4_, "moe_mxfp4_dn_seg128_r4"},
            {&p_fp8_seg128_r4_, "gemm_fp8_seg128_r4"}, {&p_fp8_sk_m16_r4_, "gemm_fp8_nax_sk_bn32_m16_r4"}, {&p_fp8_sk_m32_r4_, "gemm_fp8_nax_sk_bn32_m32_r4"},
            {&p_bf16_sk_m16_r4_, "gemm_bf16_sk_m16_r4"}, {&p_bf16_sk_m32_r4_, "gemm_bf16_sk_m32_r4"}, {&p_sk_reduce_r4_, "splitk_reduce_f32_to_bf16_r4"},
            {&p_moe_ver_gu_r4_, "moe_mxfp4_verify_gu_silu_r4"}, {&p_moe_ver_down_r4_, "moe_mxfp4_verify_down_r4"},
            {&p_gqa_prefill_full_r4_, "mimo_gqa_prefill_full_nax_r4"}, {&p_cand_max_r4_, "topk_cands_stage1_max"}, {&p_cand_filter_r4_, "topk_cands_stage2_filter"},
            {&p_gqa_full_bk128_r5_, "mimo_gqa_prefill_full_bk128_r5"}, {&p_gqa_full_skv_bk128_r5_, "mimo_gqa_prefill_full_splitkv_bk128_r5"},
            {&p_gqa_swa_direct_r5_, "mimo_gqa_prefill_swa_direct_r5"}, {&p_gather_rows_r5_, "gather_rows_bf16"},
            {&p_router_bkt_split_r6_, "mimo_router_bkt_split_r6"}, {&p_moe_nax16_db_gu_r6_, "mimo_moe_mxfp4_nax16_db_gu"}, {&p_moe_nax16_db_dn_r6_, "mimo_moe_mxfp4_nax16_db_dn"},
            {&p_df_concat5_batch_r6_, "dflash_concat5_batch_r6"}, {&p_df_qk_ingest_batch_r6_, "dflash_qk_norm_rope_ingest_batch_r6"}, {&p_df_v_ingest_batch_r6_, "dflash_v_scale_write_batch_r6"},
            {&p_q4_nax_bm64_r6_, "gemm_q4_nax_bm64_r6"}, {&p_q4_gu_nax_bm64_r6_, "gemm_q4_gu_silu_nax_bm64_r6"}, {&p_q8_nax_bm64_r6_, "gemm_q8_nax_bm64_r6"},
            {&p_q4_b16_db_r7_, "gemm_q4_b16_db_r7"}, {&p_q4_gu_b16_db_r7_, "gemm_q4_gu_b16_db_r7"},
            {&p_q4_3tg_r7_, "gemm_q4_3tg_r7"}, {&p_q4_gu_3tg_r7_, "gemm_q4_gu_3tg_r7"},
            {&p_router_bkt_3way_r7_, "mimo_router_bkt_3way_r7"}, {&p_moe_nax64_gu_r7_, "mimo_moe_mxfp4_nax64_gu_r7"}, {&p_moe_nax64_dn_r7_, "mimo_moe_mxfp4_nax64_dn_r7"},
            {&p_bkt_3way_par_r8_, "mimo_bkt_3way_par_r8"}, {&p_bkt128_par_r8_, "moe_bkt128_par_r8"},
            {&p_gqa_decode_grouped_r8_, "mimo_gqa_decode_grouped_r8"},
        };
        constexpr size_t n_specs = sizeof(specs) / sizeof(specs[0]);
        std::atomic<size_t> next_pso{0};
        std::atomic<bool> pso_failed{false};
        std::thread pso_threads[4];
        for (int t = 0; t < 4; ++t) {
            pso_threads[t] = std::thread([&]() {
                while (true) {
                    size_t idx = next_pso.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n_specs) break;
                    MMPipeline* p = load_p(specs[idx].name);
                    *specs[idx].dst = p;
                    if (!p) pso_failed.store(true, std::memory_order_relaxed);
                }
            });
        }

        // Single-bank 16 GiB slab weight arena (~159.4 GiB < 240 GiB single bank!)
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, 160ull << 30, false, false);
        bool w_ok = weights_.load(model_dir, *w_arena_, p_first_touch_, load_dflash, false);
        for (int t = 0; t < 4; ++t) pso_threads[t].join();
        if (!w_ok) {
            fprintf(stderr, "[engine] Weight load failed\n");
            return false;
        }
        if (pso_failed.load()) return false;
        at_ = mm_argtable_create(ctx_, 16);

        // Split Lazy KV arena (zero first-touch -> +0.00 GiB cold RSS for unused slots up to MAX_SLOTS=16!)
        // + Eager scratch arena (~0.8 GiB first-touched)
        s_arena_  = std::make_unique<MetalArena>(ctx_, 2ull << 30, 0, false, false);
        kv_arena_ = std::make_unique<MetalArena>(ctx_, 8ull << 30, 0, false, false);
        alloc_runtime_buffers();
        s_arena_->commit_and_first_touch(p_first_touch_);
        // Initialize elastic Full-KV pointer table AFTER first_touch_stripe (which zeroes page-0 of s_arena_!)
        // Pre-allocate ONLY slot 0 at 32K (720 MiB virtual, 0 MiB touched cold); slots 1..63 grow lazily on demand!
        std::memset(s_full_kv_tbl_.cpu_ptr, 0, 9u * sizeof(FullKvLayerTable));
        ensure_slot_full_kv(0, std::min(max_ctx_, SLOT0_INIT_CAP), 0u, false);
        mm_residency_commit(ctx_);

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
            if (bm >= 4 && bm <= (int)MAX_VERIFY_B) { batch_max_m_ = (uint32_t)bm; batch_max_m_fixed_ = true; }
        }
        if (const char* env_mn = std::getenv("MIMO_MOE_NAX_B")) {
            int mn = std::atoi(env_mn);
            if (mn >= 9 && mn <= 128) moe_nax_b_ = (uint32_t)mn;
        }
        if (const char* env_sp = std::getenv("MIMO_MOE_SPLIT_THRESH")) {
            moe_split_thresh_ = (uint32_t)std::max(0, std::atoi(env_sp));
        }
        if (const char* env_bd = std::getenv("MIMO_BATCH_DF_INGEST")) {
            use_batch_df_ingest_r6_ = (std::atoi(env_bd) != 0);
        }
        if (const char* env_tb = std::getenv("MIMO_TREE_BR")) {
            int tb = std::atoi(env_tb);
            if (tb >= 1 && tb <= 2) tree_br_ = (uint32_t)tb;
        }
        if (const char* env_pld = std::getenv("MIMO_PLD")) {
            pld_enabled_ = (std::atoi(env_pld) != 0);
        }
        if (const char* e = std::getenv("MIMO_R8_PAR_BKT")) r8_par_bkt_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("MIMO_R8_GQA_GRP")) r8_gqa_grouped_ = (std::atoi(e) != 0);
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            slot_first_argmax_[s] = -1;
            last_slot_first_argmax_[s] = -1;
        }
        init_pruner_state();
        fprintf(stderr, "[engine] Speculative config: pruner=%s, tree_br=%u, pld=%d (prompt-8gram), moe_nax_b=%u, tau=%.3f, batch_k=%u (0=bayes_R*, max_M=%u), df_nax_c1=%d\n",
                bayes_pruner_ ? "bayes_martingale" : "tau", tree_br_, pld_enabled_ ? 1 : 0, moe_nax_b_, dflash_tau_, batch_k_, batch_max_m_, df_use_nax_c1_ ? 1 : 0);
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, scratch=%.2f GiB, kv_lazy=%.2f GiB, dflash=%s, max_ctx=%u, slots=%u)\n",
                sec,
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                weights_.dflash.loaded ? "ON" : "OFF",
                max_ctx_, num_slots_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t batch_k() const { return batch_k_; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    uint32_t slot_full_cap(int slot) const {
        return (slot >= 0 && slot < (int)MAX_SLOTS) ? slot_full_cap_[slot] : 0u;
    }
    size_t total_full_kv_bytes() const {
        size_t tot = 0;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (full_kv_arena_[s]) tot += full_kv_arena_[s]->total_slab_bytes();
        }
        return tot;
    }

    // Reclaim largest idle slots' elastic Full-KV arenas to stay strictly inside full_kv_budget_bytes_
    void reclaim_idle_full_kv(size_t need_bytes, const std::vector<int>& free_slots, int keep_slot = -1) {
        if (total_full_kv_bytes() + need_bytes <= full_kv_budget_bytes_) return;
        std::vector<std::pair<size_t, int>> cands;
        cands.reserve(free_slots.size());
        for (int s : free_slots) {
            if (s < 0 || s >= (int)MAX_SLOTS || s == keep_slot || !full_kv_arena_[s]) continue;
            if (s == 0 && slot_full_cap_[s] <= SLOT0_INIT_CAP) continue;
            cands.push_back({full_kv_arena_[s]->total_slab_bytes(), s});
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        bool freed_any = false;
        for (const auto& c : cands) {
            if (total_full_kv_bytes() + need_bytes <= full_kv_budget_bytes_) break;
            int s = c.second;
            full_kv_arena_[s].reset();
            slot_full_cap_[s] = 0u;
            for (int fi = 0; fi < 9; ++fi) {
                slot_full_k_[s][fi] = {};
                slot_full_v_[s][fi] = {};
            }
            sync_full_kv_table_slot(s);
            invalidate_slot_cache(s);
            freed_any = true;
        }
        if (freed_any) mm_residency_commit(ctx_);
    }

    // Allocate or grow slot's elastic Full-KV (4K -> 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M)
    void ensure_slot_full_kv(int slot, uint32_t need_ctx, uint32_t preserve_len = 0u, bool commit = true) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        const uint32_t req = std::min(max_ctx_, std::max(need_ctx, 1u));
        if (full_kv_arena_[slot] && slot_full_cap_[slot] >= req) return;

        const uint32_t min_cap = (slot == 0) ? std::min(max_ctx_, SLOT0_INIT_CAP) : std::min(max_ctx_, LAZY_INIT_CAP);
        const uint32_t new_cap = next_full_tier(std::max(req, min_cap), max_ctx_);
        const size_t est = full_kv_bytes_for_cap(new_cap);
        const size_t slab_bytes = std::min<size_t>(est, 4ull << 30);

        const uint32_t old_cap = slot_full_cap_[slot];
        const uint32_t copy_len = (full_kv_arena_[slot] && preserve_len > 0u) ? std::min(preserve_len, old_cap) : 0u;

        if (copy_len == 0u) {
            // Free old arena BEFORE allocating larger tier -> zero transient double-allocation peak!
            full_kv_arena_[slot].reset();
            slot_full_cap_[slot] = 0u;
            auto arena = std::make_unique<MetalArena>(ctx_, slab_bytes, est, false, false);
            const size_t fk_bytes = (size_t)MimoConfig::FULL_KV_HEADS * new_cap * MimoConfig::HEAD_DIM * 2ull;
            const size_t fv_bytes = (size_t)MimoConfig::FULL_KV_HEADS * new_cap * MimoConfig::V_HEAD_DIM * 2ull;
            for (int fi = 0; fi < 9; ++fi) {
                slot_full_k_[slot][fi] = arena->alloc(fk_bytes);
                slot_full_v_[slot][fi] = arena->alloc(fv_bytes);
            }
            full_kv_arena_[slot] = std::move(arena);
            slot_full_cap_[slot] = new_cap;
            sync_full_kv_table_slot(slot);
            if (commit) mm_residency_commit(ctx_);
            return;
        }

        // Grow live slot while preserving [0 .. copy_len) across all 9 Full layers x 4 heads!
        auto new_arena = std::make_unique<MetalArena>(ctx_, slab_bytes, est, false, false);
        Slice new_k[9], new_v[9];
        const size_t fk_bytes = (size_t)MimoConfig::FULL_KV_HEADS * new_cap * MimoConfig::HEAD_DIM * 2ull;
        const size_t fv_bytes = (size_t)MimoConfig::FULL_KV_HEADS * new_cap * MimoConfig::V_HEAD_DIM * 2ull;
        for (int fi = 0; fi < 9; ++fi) {
            new_k[fi] = new_arena->alloc(fk_bytes);
            new_v[fi] = new_arena->alloc(fv_bytes);
        }
        mm_residency_commit(ctx_);

        const size_t old_kh_b = (size_t)old_cap * MimoConfig::HEAD_DIM * 2ull;
        const size_t old_vh_b = (size_t)old_cap * MimoConfig::V_HEAD_DIM * 2ull;
        const size_t new_kh_b = (size_t)new_cap * MimoConfig::HEAD_DIM * 2ull;
        const size_t new_vh_b = (size_t)new_cap * MimoConfig::V_HEAD_DIM * 2ull;
        const size_t cp_k_b   = (size_t)copy_len * MimoConfig::HEAD_DIM * 2ull;
        const size_t cp_v_b   = (size_t)copy_len * MimoConfig::V_HEAD_DIM * 2ull;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int fi = 0; fi < 9; ++fi) {
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, slot_full_k_[slot][fi].buf, slot_full_k_[slot][fi].offset + (size_t)h * old_kh_b,
                                new_k[fi].buf, new_k[fi].offset + (size_t)h * new_kh_b, cp_k_b);
                mm_enc_copy_buf(ctx_, slot_full_v_[slot][fi].buf, slot_full_v_[slot][fi].offset + (size_t)h * old_vh_b,
                                new_v[fi].buf, new_v[fi].offset + (size_t)h * new_vh_b, cp_v_b);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        auto old_arena = std::move(full_kv_arena_[slot]);
        full_kv_arena_[slot] = std::move(new_arena);
        for (int fi = 0; fi < 9; ++fi) {
            slot_full_k_[slot][fi] = new_k[fi];
            slot_full_v_[slot][fi] = new_v[fi];
        }
        slot_full_cap_[slot] = new_cap;
        sync_full_kv_table_slot(slot);
        old_arena.reset();
        if (commit) mm_residency_commit(ctx_);
    }
    bool has_dflash() const { return weights_.dflash.loaded; }
    bool dflash_enabled() const { return dflash_enabled_ && weights_.dflash.loaded; }
    void set_dflash_enabled(bool e) { dflash_enabled_ = e; }
    void set_df_use_nax_c1(bool e) { df_use_nax_c1_ = e; }
    void set_moe_nax_b(uint32_t b) { moe_nax_b_ = b; }
    void set_moe_split_thresh(uint32_t t) { moe_split_thresh_ = t; }
    void set_batch_df_ingest_r6(bool e) { use_batch_df_ingest_r6_ = e; }
    void set_fused_rb(bool e) { fused_rb_ = e; }
    void set_tree_br(uint32_t br) { tree_br_ = std::clamp(br, 1u, 2u); }
    void set_batch_max_m(uint32_t m, bool fixed = true) { batch_max_m_ = std::clamp(m, 4u, MAX_VERIFY_B); batch_max_m_fixed_ = fixed; }
    void set_pld_enabled(bool e) { pld_enabled_ = e; }
    void set_r8_par_bkt(bool e) { r8_par_bkt_ = e; }
    void set_r8_gqa_grouped(bool e) { r8_gqa_grouped_ = e; }
    void reset_dflash_stats() { df_stats_ = {}; init_pruner_state(); }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (uint64_t)row * MimoConfig::VOCAB_SIZE;
    }

    void reset_slot(int slot) {
        // Move 37 Zero-Copy Same-Slot Sub-Prefix Retention: remember KV contents still live in kv_full/kv_swa[slot]!
        // NEVER retain multimodal slots in text-only prefix cache (placeholder IDs would collide across images/audio!).
        if (!slot_is_multimodal_[slot] && slot_seq_len_[slot] >= 256u && slot_tokens_[slot].size() >= 256u) {
            last_slot_tokens_[slot]       = slot_tokens_[slot];
            last_slot_len_[slot]          = slot_seq_len_[slot];
            last_slot_df_len_[slot]       = slot_df_len_[slot];
            last_slot_prompt_len_[slot]   = slot_prompt_len_[slot];
            last_slot_first_argmax_[slot] = slot_first_argmax_[slot];
        } else if (slot_is_multimodal_[slot]) {
            invalidate_slot_cache(slot);
        }
        slot_is_multimodal_[slot] = false;
        slot_seq_len_[slot] = 0;
        slot_prompt_len_[slot] = 0;
        slot_first_argmax_[slot] = -1;
        slot_df_len_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        pld_cooldown_[slot] = 0;
        pld_streak_[slot] = 0;
        slot_tokens_[slot].clear();
    }

    // Prefer a free slot without a hot live text prefix so multimodal requests don't evict warm text caches.
    int pick_best_slot_for_mm(const std::vector<int>& free_slots) const {
        if (free_slots.empty()) return -1;
        for (int sid : free_slots) {
            if (sid >= 0 && sid < (int)num_slots_ && last_slot_tokens_[sid].empty()) return sid;
        }
        return free_slots.front();
    }

    void invalidate_slot_cache(int slot) {
        last_slot_tokens_[slot].clear();
        last_slot_len_[slot] = 0;
        last_slot_df_len_[slot] = 0;
        last_slot_prompt_len_[slot] = 0;
        last_slot_first_argmax_[slot] = -1;
    }

    // Pick the free slot that already holds the longest live Zero-Copy Full+SWA KV prefix match!
    int pick_best_slot(const std::vector<int>& free_slots, const std::vector<int32_t>& prompt) const {
        if (free_slots.empty()) return -1;
        const uint32_t N = (uint32_t)prompt.size();
        if (N < 257u) return free_slots.front();
        int best_slot = free_slots.front();
        uint32_t best_m = 0u;
        for (int sid : free_slots) {
            if (sid < 0 || sid >= (int)num_slots_) continue;
            const auto& lt = last_slot_tokens_[sid];
            if (lt.size() < 256u) continue;
            const uint32_t lim = std::min<uint32_t>(N - 1u, (uint32_t)lt.size());
            uint32_t m = 0u;
            while (m < lim && lt[m] == prompt[m]) ++m;
            if (m >= 256u && last_slot_len_[sid] >= m &&
                (last_slot_len_[sid] - m) < (SWA_RING - (uint32_t)MimoConfig::SWA_WINDOW) && m > best_m) {
                best_m = m;
                best_slot = sid;
            }
        }
        return best_slot;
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
        // 16-wide ARM64 NEON max reduction (bit-exact!)
        float32x4_t vm0 = vdupq_n_f32(-INFINITY), vm1 = vm0, vm2 = vm0, vm3 = vm0;
        uint32_t i = 0;
        for (; i + 16u <= V; i += 16u) {
            vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
            vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4));
            vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8));
            vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12));
        }
        float32x4_t vm = vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3));
        float max_l = vmaxvq_f32(vm);
        for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];

        float inv_t = 1.0f / std::max(temp, 1e-5f);
        // Fast threshold: keep tokens within ~18 nats of max (exp(-18) < 1.5e-8)
        float thresh = max_l - 18.0f * std::max(temp, 1e-5f);
        d.items.reserve(256);
        // 16-wide NEON bitmask threshold scan (skips 99.8% of vocab in 1 SIMD op per 16 floats!)
        float32x4_t vt = vdupq_n_f32(thresh);
        i = 0;
        for (; i + 16u <= V; i += 16u) {
            uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + i), vt);
            uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + i + 4), vt);
            uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + i + 8), vt);
            uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + i + 12), vt);
            uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
            if (vmaxvq_u32(any) != 0u) {
                for (uint32_t j = i; j < i + 16u; ++j) {
                    if (logits[j] >= thresh) {
                        d.items.emplace_back((int32_t)j, std::exp((logits[j] - max_l) * inv_t));
                    }
                }
            }
        }
        for (; i < V; ++i) {
            if (logits[i] >= thresh) {
                d.items.emplace_back((int32_t)i, std::exp((logits[i] - max_l) * inv_t));
            }
        }
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0;
            for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0;
            size_t keep = 1;
            for (size_t k = 0; k < d.items.size(); ++k) {
                cum += d.items[k].second / norm;
                keep = k + 1;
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

    // Fast exact GPU-assisted FilteredDist (uses GPU candidate extractor when count <= CAND_MAX, falls back to exact NEON scan!)
    FilteredDist build_filtered_dist_gpu(uint32_t row, const float* logits, float temp, int32_t top_k, float top_p) const {
        const uint32_t cnt = static_cast<const uint32_t*>(s_cand_cnt_.cpu_ptr)[row];
        if (cnt == 0u || cnt > CAND_MAX) {
            return build_filtered_dist(logits, MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
        }
        const float max_l = static_cast<const float*>(s_cand_max_.cpu_ptr)[row];
        const int32_t* ids = static_cast<const int32_t*>(s_cand_ids_.cpu_ptr) + (size_t)row * CAND_MAX;
        const float* vals  = static_cast<const float*>(s_cand_vals_.cpu_ptr) + (size_t)row * CAND_MAX;
        const float eff_t = std::max(temp, 1e-5f);
        const float inv_t = 1.0f / eff_t;
        const float thresh = max_l - 18.0f * eff_t;
        FilteredDist d;
        d.items.reserve(cnt);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (vals[i] >= thresh) {
                d.items.emplace_back(ids[i], std::exp((vals[i] - max_l) * inv_t));
            }
        }
        if (d.items.empty()) return build_filtered_dist(logits, MimoConfig::VOCAB_SIZE, temp, top_k, top_p);
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0;
            for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0;
            size_t keep = 1;
            for (size_t k = 0; k < d.items.size(); ++k) {
                cum += d.items[k].second / norm;
                keep = k + 1;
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

    // Move 37 Longest-Suffix-Match (6..16-gram) Prompt-Lookup Matcher with Edit-Boundary >=10-gram Cooldown Bypass!
    // Searches strictly inside prompt [0..prompt_len); returns drafted token count + matched_ngram_out!
    uint32_t find_pld_match(int slot, int32_t anchor_tok, int32_t* out_draft, uint32_t max_k,
                            uint32_t min_ngram = 6u, uint32_t* matched_ngram_out = nullptr) const {
        const size_t plen = slot_prompt_len_[slot];
        if (plen < 128) return 0u;
        const auto& hist = slot_tokens_[slot];
        const size_t n = hist.size();
        const size_t max_ng = std::min<size_t>(16u, n + 1u);
        if (max_ng < min_ngram) return 0u;
        int32_t pat[16];
        for (size_t i = 0; i + 1 < max_ng; ++i) pat[i] = hist[n - (max_ng - 1) + i];
        pat[max_ng - 1] = anchor_tok;

        const size_t search_hi = (plen > min_ngram) ? (plen - min_ngram) : 0;
        const size_t search_lo = (search_hi > 16384) ? (search_hi - 16384) : 0;
        size_t best_end = 0;
        uint32_t best_ng = 0;
        for (size_t end_p = plen - 1; end_p > search_lo + min_ngram - 1; --end_p) {
            if (hist[end_p] != anchor_tok) continue;
            uint32_t ng = 1u;
            const size_t lim_ng = std::min<size_t>(max_ng, end_p + 1u);
            while (ng < lim_ng && hist[end_p - ng] == pat[max_ng - 1 - ng]) ++ng;
            if (ng >= min_ngram && ng > best_ng) {
                const size_t avail = plen - (end_p + 1u);
                if (avail >= 4u) {
                    best_ng = ng;
                    best_end = end_p + 1u;
                    if (best_ng >= 12u) break; // unambiguous long suffix hit!
                }
            }
        }
        if (best_ng >= min_ngram) {
            const uint32_t k = (uint32_t)std::min<size_t>(plen - best_end, max_k);
            for (uint32_t i = 0; i < k; ++i) out_draft[i] = hist[best_end + i];
            if (matched_ngram_out) *matched_ngram_out = best_ng;
            return k;
        }
        return 0u;
    }

    bool has_prefix_match(const std::vector<int32_t>& prompt) const {
        const uint32_t N = (uint32_t)prompt.size();
        if (N < 257u) return false;
        for (uint32_t s = 0; s < num_slots_; ++s) {
            const auto& lt = last_slot_tokens_[s];
            if (lt.size() < 256u) continue;
            const uint32_t lim = std::min<uint32_t>(N - 1u, (uint32_t)lt.size());
            uint32_t m = 0u;
            while (m < lim && lt[m] == prompt[m]) ++m;
            if (m >= 256u && last_slot_len_[s] >= m &&
                (last_slot_len_[s] - m) < (SWA_RING - (uint32_t)MimoConfig::SWA_WINDOW)) return true;
        }
        for (const auto& snap : prefix_cache_) {
            const uint32_t lim = std::min(N - 1u, snap.len);
            uint32_t m = 0;
            while (m < lim && snap.tokens[m] == prompt[m]) ++m;
            if (m >= 256u && (snap.len - m) <= MimoConfig::SWA_WINDOW) return true;
        }
        return false;
    }

    // ========================================================================
    // Core Target Forward Pass (single-slot B=1..PREFILL_CHUNK)
    // ========================================================================
    // Runs tokens[0..B-1] into `slot` starting at `start_pos`.
    // If compute_all_logits is true, computes logits for ALL B rows; else only last row (B-1).
    // If capture_dflash_h is true, saves layer outputs {0, 11, 23, 35, 47} into s_df_cap_h_[0..4].
    int32_t forward_single_slot(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h,
        uint32_t tree_row = 0xFFFFFFFFu, uint32_t tree_pos = 0u, uint32_t tree_kv_pos = 0u,
        float cand_temp = 0.0f,
        const PrefixSnapshot* inline_snap = nullptr, uint32_t inline_restore_len = 0u,
        bool skip_embed_gather = false
    ) {
        uint32_t max_pos_need = start_pos + B;
        if (tree_row < B) max_pos_need = std::max(max_pos_need, tree_kv_pos + 1u);
        if (max_pos_need > slot_full_cap_[slot]) {
            ensure_slot_full_kv(slot, std::min(max_ctx_, max_pos_need + 256u),
                                (inline_snap && inline_restore_len > 0u) ? 0u : std::min(start_pos, slot_full_cap_[slot]));
        }
        if (!skip_embed_gather && tokens) {
            std::memcpy(s_tok_ids_.cpu_ptr, tokens, B * sizeof(int32_t));
        }
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }
        if (tree_row < B) ps[tree_row] = tree_pos;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (inline_snap && inline_restore_len > 0u) {
            encode_restore_prefix_snapshot(slot, *inline_snap, inline_restore_len);
            mm_enc_blit_barrier(ctx_);
        }
        encode_target_layers(B, true, slot, start_pos, compute_all_logits, capture_dflash_h,
                             tree_row, tree_kv_pos, cand_temp, 0u, skip_embed_gather);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        return static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[compute_all_logits ? (B - 1u) : 0u];
    }

    // Multi-slot batched decode (B = 1..MAX_SLOTS, 1 token per active slot)
    void forward_batch_decode(const int32_t* slot_ids, const int32_t* tok_ids, uint32_t B, int32_t* out_argmax) {
        for (uint32_t i = 0; i < B; ++i) {
            int s = slot_ids[i];
            uint32_t st = slot_seq_len_[s];
            if (st + 1u > slot_full_cap_[s]) {
                ensure_slot_full_kv(s, std::min(max_ctx_, st + 256u), st);
            }
        }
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
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        reset_slot(slot);
        uint32_t N = (uint32_t)prompt.size();
        uint32_t matched = 0;

        // 1. Check Zero-Copy Same-Slot Live Sub-Prefix Match FIRST (0.00ms Full+SWA KV DMA!)
        //    + Zero-Cost Exact-Repeat Cache (m == N && temp <= 0.0f -> 0 GPU transformer layers!)
        uint32_t m_live = 0u;
        bool exact_live = false;
        {
            const auto& lt = last_slot_tokens_[slot];
            if (lt.size() >= 256u && last_slot_len_[slot] >= 256u) {
                uint32_t lim = std::min<uint32_t>(N > 1 ? N - 1 : 0, (uint32_t)lt.size());
                uint32_t m = 0u;
                while (m < lim && lt[m] == prompt[m]) ++m;
                if (m >= 256u && last_slot_len_[slot] >= m &&
                    (last_slot_len_[slot] - m) < (SWA_RING - (uint32_t)MimoConfig::SWA_WINDOW)) {
                    m_live = m;
                    if (temp <= 0.0f && N >= 256u && N == last_slot_prompt_len_[slot] &&
                        last_slot_first_argmax_[slot] >= 0 && m == N - 1u &&
                        lt.size() >= N && lt[N - 1u] == prompt[N - 1u] &&
                        last_slot_len_[slot] >= N &&
                        (last_slot_len_[slot] - N) < (SWA_RING - (uint32_t)MimoConfig::SWA_WINDOW)) {
                        exact_live = true;
                    }
                }
            }
        }
        // 2. Check cross-slot prefix_cache_ snapshots
        PrefixSnapshot* best_snap = nullptr;
        uint32_t m_snap = 0u;
        PrefixSnapshot* exact_snap = nullptr;
        for (auto& snap : prefix_cache_) {
            if (temp <= 0.0f && N >= 256u && snap.len == N && snap.first_argmax >= 0 && snap.tokens == prompt) {
                exact_snap = &snap;
            }
            uint32_t lim = std::min(N > 1 ? N - 1 : 0, snap.len);
            uint32_t m = 0;
            while (m < lim && snap.tokens[m] == prompt[m]) ++m;
            if (m >= 256u && (snap.len - m) <= MimoConfig::SWA_WINDOW && m > m_snap) {
                m_snap = m;
                best_snap = &snap;
            }
        }
        // 2b. Fast-path Zero-Cost Exact-Repeat Hit (same-slot 0ms OR cross-slot DMA ~0.8ms, 100% bit-exact!)
        bool want_df_check = init_dflash && dflash_enabled();
        if (exact_live && (!want_df_check || last_slot_df_len_[slot] == N || (exact_snap && exact_snap->df_len > 0u))) {
            slot_seq_len_[slot] = N;
            slot_prompt_len_[slot] = N;
            slot_first_argmax_[slot] = last_slot_first_argmax_[slot];
            slot_tokens_[slot] = prompt;
            pending_snap_slot_[slot] = false;
            if (want_df_check) {
                if (last_slot_df_len_[slot] == N) {
                    slot_df_len_[slot] = N;
                } else {
                    exact_snap->lru_tick = ++prefix_lru_;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    size_t df_bytes = (size_t)df_kv_stride_ * 2ull;
                    for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                        size_t slot_o = (size_t)slot * df_bytes;
                        mm_enc_copy_buf(ctx_, exact_snap->df_k[i].buf, exact_snap->df_k[i].offset,
                                        df_k_ring_[i].buf, df_k_ring_[i].offset + slot_o, df_bytes);
                        mm_enc_copy_buf(ctx_, exact_snap->df_v[i].buf, exact_snap->df_v[i].offset,
                                        df_v_ring_[i].buf, df_v_ring_[i].offset + slot_o, df_bytes);
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    slot_df_len_[slot] = N;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            if (cached_out) *cached_out = N;
            if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return slot_first_argmax_[slot];
        }
        if (exact_snap && (!want_df_check || exact_snap->df_len > 0u)) {
            exact_snap->lru_tick = ++prefix_lru_;
            ensure_slot_full_kv(slot, std::min(max_ctx_, N + 256u), 0u);
            restore_prefix_snapshot(slot, *exact_snap, N);
            slot_seq_len_[slot] = N;
            slot_prompt_len_[slot] = N;
            slot_first_argmax_[slot] = exact_snap->first_argmax;
            slot_df_len_[slot] = exact_snap->df_len > 0u ? N : 0u;
            slot_tokens_[slot] = prompt;
            pending_snap_slot_[slot] = false;
            auto t1 = std::chrono::steady_clock::now();
            if (cached_out) *cached_out = N;
            if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            return exact_snap->first_argmax;
        }
        const PrefixSnapshot* pending_inline_snap = nullptr;
        uint32_t pending_inline_len = 0u;
        if (m_live >= m_snap && m_live >= 256u) {
            // Zero-Copy Full+SWA Hit: KV is ALREADY live in kv_full[slot] & kv_swa[slot]!
            ensure_slot_full_kv(slot, std::min(max_ctx_, N + 256u), m_live);
            matched = m_live;
            slot_seq_len_[slot] = matched;
            // Restore tiny DFlash ring only if previous generation overwrote ring wrap-around
            if (last_slot_df_len_[slot] >= matched && (last_slot_df_len_[slot] - matched) == 0u) {
                slot_df_len_[slot] = matched;
            } else if (best_snap && best_snap->df_len > 0u && m_snap == m_live) {
                best_snap->lru_tick = ++prefix_lru_;
                // Fast inline DFlash-only ring restore (20 MB -> 0.04ms!) folded into first forward CB?
                // Or if DFlash ring only lost a few oldest tokens, keep matched! Even safer: restore df_k/v_ring directly!
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                size_t df_bytes = (size_t)df_kv_stride_ * 2ull;
                for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                    size_t slot_o = (size_t)slot * df_bytes;
                    mm_enc_copy_buf(ctx_, best_snap->df_k[i].buf, best_snap->df_k[i].offset,
                                    df_k_ring_[i].buf, df_k_ring_[i].offset + slot_o, df_bytes);
                    mm_enc_copy_buf(ctx_, best_snap->df_v[i].buf, best_snap->df_v[i].offset,
                                    df_v_ring_[i].buf, df_v_ring_[i].offset + slot_o, df_bytes);
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                slot_df_len_[slot] = matched;
            } else {
                slot_df_len_[slot] = 0u;
            }
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        } else if (best_snap && m_snap > 0u) {
            ensure_slot_full_kv(slot, std::min(max_ctx_, N + 256u), 0u);
            matched = m_snap;
            best_snap->lru_tick = ++prefix_lru_;
            // Move 37 Zero-Split Inline Prefix Restore: fold KV DMA directly into first forward_single_slot CB!
            pending_inline_snap = best_snap;
            pending_inline_len = matched;
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = best_snap->df_len > 0 ? matched : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        } else {
            ensure_slot_full_kv(slot, std::min(max_ctx_, N + 256u), 0u);
        }

        // Prefill remaining tokens in balanced chunks <= PREFILL_CHUNK (eliminates tiny tail passes!)
        uint32_t pos = matched;
        // For DFlash, we only need context hidden states for the last <= DFLASH_RING (1024) tokens!
        uint32_t df_need_from = (N > DFLASH_RING) ? (N - DFLASH_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) slot_df_len_[slot] = df_need_from;

        int32_t first_argmax = 0;
        while (pos < N) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                reset_slot(slot);
                return -1;
            }
            uint32_t rem = N - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = (rem + n_chunks - 1u) / n_chunks;
            bool is_last = (pos + chunk == N);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            first_argmax = forward_single_slot(slot, prompt.data() + pos, chunk, pos, false, cap_df,
                                               0xFFFFFFFFu, 0u, 0u, (is_last && temp > 0.0f) ? temp : 0.0f,
                                               pending_inline_snap, pending_inline_len);
            pending_inline_snap = nullptr;
            pending_inline_len = 0u;
            if (cap_df) {
                uint32_t cap_off = (chunk > DFLASH_RING) ? (chunk - DFLASH_RING) : 0u;
                uint32_t keep_abs = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_off = (keep_abs > cap_off) ? (keep_abs - cap_off) : 0u;
                uint32_t keep_cnt = chunk - (cap_off + keep_off);
                uint32_t keep_pos = pos + cap_off + keep_off;
                if (is_last) {
                    // Move 37: Defer final-chunk DFlash ingest until AFTER first token is emitted!
                    pending_df_row_off_[slot] = keep_off;
                    pending_df_pos_[slot] = keep_pos;
                    pending_df_cnt_[slot] = keep_cnt;
                    slot_df_len_[slot] = pos + chunk;
                } else {
                    dflash_ingest_captured(slot, keep_off, keep_cnt, keep_pos);
                    slot_df_len_[slot] = pos + chunk;
                }
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = prompt;
        slot_prompt_len_[slot] = N;
        slot_first_argmax_[slot] = first_argmax;
        pending_snap_slot_[slot] = (N >= 256u && N <= MAX_PREFIX_SNAP_LEN);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_filtered_dist_gpu(0u, last_logits(0), temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }

        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    // ========================================================================
    // Multimodal Prefill (Vision / Multi-Image / Audio / Video via metal-mm-sidecar)
    // Standard 1D RoPE + causal attention: embed_tokens[input_ids] with BF16 scatter
    // of mm_embeds_bf16 at mm_positions, bypassing text-only prefix KV cache!
    // ========================================================================
    int32_t prefill_slot_multimodal(
        int slot,
        const std::vector<int32_t>& input_ids,
        const std::vector<int32_t>& mm_positions,
        const std::vector<uint16_t>& mm_embeds_bf16,
        bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        double* prefill_ms_out = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        reset_slot(slot);
        invalidate_slot_cache(slot);
        slot_is_multimodal_[slot] = true;

        const uint32_t N = (uint32_t)input_ids.size();
        const size_t H = MimoConfig::H;
        const size_t row_bytes = H * sizeof(uint16_t);
        ensure_slot_full_kv(slot, std::min(max_ctx_, N + 256u), 0u);

        const uint16_t* emb_tbl = static_cast<const uint16_t*>(weights_.embed_tokens.cpu_ptr);
        uint16_t* hidden_bf16 = static_cast<uint16_t*>(s_hidden_.cpu_ptr);

        const bool mm_sorted = std::is_sorted(mm_positions.begin(), mm_positions.end());
        const size_t n_mm = std::min(mm_positions.size(), mm_embeds_bf16.size() / H);

        uint32_t pos = 0u;
        uint32_t df_need_from = (N > DFLASH_RING) ? (N - DFLASH_RING) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df) slot_df_len_[slot] = df_need_from;

        int32_t first_argmax = 0;
        while (pos < N) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                reset_slot(slot);
                return -1;
            }
            uint32_t rem = N - pos;
            uint32_t n_chunks = (rem + PREFILL_CHUNK - 1u) / PREFILL_CHUNK;
            uint32_t chunk = (rem + n_chunks - 1u) / n_chunks;
            bool is_last = (pos + chunk == N);
            bool cap_df = want_df && (pos + chunk > df_need_from);

            // 1. Gather text embeddings for [pos .. pos + chunk) into unified s_hidden_
            for (uint32_t i = 0; i < chunk; ++i) {
                int32_t tid = input_ids[pos + i];
                if (tid < 0 || tid >= MimoConfig::VOCAB_SIZE) tid = 0;
                std::memcpy(hidden_bf16 + (size_t)i * H, emb_tbl + (size_t)tid * H, row_bytes);
            }
            // 2. Scatter BF16 multimodal soft embeddings for positions inside [pos .. pos + chunk)
            if (n_mm > 0) {
                const int32_t lo_p = (int32_t)pos;
                const int32_t hi_p = (int32_t)(pos + chunk);
                if (mm_sorted) {
                    auto it = std::lower_bound(mm_positions.begin(), mm_positions.begin() + n_mm, lo_p);
                    for (; it != mm_positions.begin() + n_mm && *it < hi_p; ++it) {
                        size_t m_idx = (size_t)(it - mm_positions.begin());
                        std::memcpy(hidden_bf16 + (size_t)(*it - lo_p) * H,
                                    mm_embeds_bf16.data() + m_idx * H, row_bytes);
                    }
                } else {
                    for (size_t m_idx = 0; m_idx < n_mm; ++m_idx) {
                        int32_t mp = mm_positions[m_idx];
                        if (mp >= lo_p && mp < hi_p) {
                            std::memcpy(hidden_bf16 + (size_t)(mp - lo_p) * H,
                                        mm_embeds_bf16.data() + m_idx * H, row_bytes);
                        }
                    }
                }
            }

            first_argmax = forward_single_slot(
                slot, input_ids.data() + pos, chunk, pos, false, cap_df,
                0xFFFFFFFFu, 0u, 0u, (is_last && temp > 0.0f) ? temp : 0.0f,
                nullptr, 0u, /*skip_embed_gather=*/true
            );
            if (cap_df) {
                uint32_t cap_off = (chunk > DFLASH_RING) ? (chunk - DFLASH_RING) : 0u;
                uint32_t keep_abs = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                uint32_t keep_off = (keep_abs > cap_off) ? (keep_abs - cap_off) : 0u;
                uint32_t keep_cnt = chunk - (cap_off + keep_off);
                uint32_t keep_pos = pos + cap_off + keep_off;
                if (is_last) {
                    pending_df_row_off_[slot] = keep_off;
                    pending_df_pos_[slot] = keep_pos;
                    pending_df_cnt_[slot] = keep_cnt;
                    slot_df_len_[slot] = pos + chunk;
                } else {
                    dflash_ingest_captured(slot, keep_off, keep_cnt, keep_pos);
                    slot_df_len_[slot] = pos + chunk;
                }
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        slot_tokens_[slot] = input_ids;
        slot_prompt_len_[slot] = N;
        slot_first_argmax_[slot] = first_argmax;
        pending_snap_slot_[slot] = false; // NEVER snapshot multimodal KV into text prefix cache!

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = build_filtered_dist_gpu(0u, last_logits(0), temp, top_k, top_p);
            tok = sample_dist(dist, rng);
        }

        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    // Move 37 Multi-Slot Batched Cold Prefill (ONE single 48L weight pass for K concurrent cold prompts!)
    // Exact bit-identical native BF16 attention (`mimo_gqa_decode_sdpa` per slot) + deferred DFlash ingest!
    bool prefill_batch_cold(
        const int32_t* slot_ids, const std::vector<const std::vector<int32_t>*>& prompts,
        bool init_dflash, const float* temps, const int32_t* top_ks, const float* top_ps,
        uint64_t* rngs, int32_t* first_toks_out, double* prefill_ms_out = nullptr
    ) {
        const uint32_t K = (uint32_t)prompts.size();
        if (K < 2u || K > num_slots_) return false;
        uint32_t B_tot = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const uint32_t len = (uint32_t)prompts[i]->size();
            if (len == 0u || len > 512u) return false;
            B_tot += len;
        }
        const bool want_df = init_dflash && dflash_enabled();
        if (B_tot > PREFILL_CHUNK || (want_df && B_tot > DFLASH_CAP)) return false;

        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending_dflash_ingests();
        bool any_alloc = false;
        for (uint32_t i = 0; i < K; ++i) {
            const int s = slot_ids[i];
            const uint32_t len = (uint32_t)prompts[i]->size();
            if (!full_kv_arena_[s] || slot_full_cap_[s] < len + 256u) {
                ensure_slot_full_kv(s, std::min(max_ctx_, len + 256u), 0u, false);
                any_alloc = true;
            }
        }
        if (any_alloc) mm_residency_commit(ctx_);

        int32_t* tids = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t* sids = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* pids = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        uint32_t* gidx = static_cast<uint32_t*>(s_gather_idx_.cpu_ptr);
        uint32_t row_off[MAX_SLOTS] = {};
        float max_temp = 0.0f;
        uint32_t cur = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const int s = slot_ids[i];
            reset_slot(s);
            const auto& pr = *prompts[i];
            const uint32_t len = (uint32_t)pr.size();
            row_off[i] = cur;
            for (uint32_t j = 0; j < len; ++j) {
                tids[cur] = pr[j];
                sids[cur] = s;
                pids[cur] = j;
                ++cur;
            }
            gidx[i] = cur - 1u;
            if (temps[i] > max_temp) max_temp = temps[i];
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target_layers(B_tot, false, 0, 0, false, want_df, 0xFFFFFFFFu, 0u, max_temp, K);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < K; ++i) {
            const int s = slot_ids[i];
            const auto& pr = *prompts[i];
            const uint32_t len = (uint32_t)pr.size();
            slot_seq_len_[s] = len;
            slot_prompt_len_[s] = len;
            slot_first_argmax_[s] = targ[i];
            slot_tokens_[s] = pr;
            pending_snap_slot_[s] = (len >= 256u);
            if (want_df) {
                pending_df_row_off_[s] = row_off[i];
                pending_df_pos_[s] = 0u;
                pending_df_cnt_[s] = len;
                slot_df_len_[s] = len;
            }
            int32_t tok = targ[i];
            if (temps[i] > 0.0f) {
                auto dist = build_filtered_dist_gpu(i, last_logits(i), temps[i], top_ks[i], top_ps[i]);
                tok = sample_dist(dist, rngs[i]);
            }
            first_toks_out[i] = tok;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot] || slot_is_multimodal_[slot]) return;
        pending_snap_slot_[slot] = false;
        flush_all_pending_dflash_ingests();
        save_prefix_snapshot(slot);
    }

    // ========================================================================
    // Lossless DFlash Block-8 Speculative Decode Step (T=0.0 AND T>0.0!)
    // Unbiased Martingale / Wald's-Identity Bayes-Optimal Verify Depth Pruner
    // ========================================================================
    int32_t dflash_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out, uint32_t max_pld_k = 127u
    ) {
        constexpr uint32_t BS = MimoConfig::DFLASH_BLOCK; // 8
        constexpr uint32_t K = BS - 1u;                   // 7 drafted tokens
        uint32_t start = slot_seq_len_[slot];
        if (start + 140u > slot_full_cap_[slot] && slot_full_cap_[slot] < max_ctx_) {
            ensure_slot_full_kv(slot, std::min(max_ctx_, start + 256u), start);
        }

        // 0. Move 37 Edit-Boundary >=10-Gram Cooldown-Bypass Escalating PLD (K = 15 -> 31 -> 63 -> 127) for greedy c1!
        //    Longest-suffix match (6..16-gram); >=10-gram bypasses cooldown for instant re-lock after edits!
        if (pld_enabled_ && temp <= 0.0f && slot_prompt_len_[slot] >= 128u && (start + 8u) < max_ctx_) {
            const uint32_t min_ng = (pld_cooldown_[slot] > 0u) ? 10u : 6u;
            uint32_t streak = pld_streak_[slot];
            uint32_t esc_k = (streak >= 4u) ? 127u : ((streak == 3u) ? 63u : ((streak == 2u) ? 31u : 15u));
            const uint32_t room_k = (max_ctx_ > start + 2u) ? (max_ctx_ - start - 2u) : 0u;
            const uint32_t cap_k = std::min<uint32_t>({esc_k, max_pld_k, room_k, MAX_VERIFY_B - 1u});
            if (cap_k >= 4u) {
                int32_t pld_toks[128];
                pld_toks[0] = anchor_tok;
                uint32_t matched_ng = 0u;
                uint32_t pld_k = find_pld_match(slot, anchor_tok, pld_toks + 1, cap_k, min_ng, &matched_ng);
                // If not on a hot streak and only 6..9-gram match, keep initial probe conservative (K=7)
                if (streak == 0u && matched_ng < 10u && pld_k > K) pld_k = K;
                if (pld_k >= 4u) {
                    if (matched_ng >= 10u) pld_cooldown_[slot] = 0u;
                    flush_all_pending_dflash_ingests();
                    uint32_t tot_B = pld_k + 1u;
                    auto tv0 = std::chrono::steady_clock::now();
                    forward_single_slot(slot, pld_toks, tot_B, start, true, true);
                    auto tv1 = std::chrono::steady_clock::now();
                    if (tot_B <= 8u) update_ver_c1_ema(tot_B, std::chrono::duration<double, std::milli>(tv1 - tv0).count());

                    const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
                    uint32_t acc = 0;
                    while (acc < pld_k && pld_toks[1u + acc] == targ[acc]) {
                        emitted_out.push_back(pld_toks[1u + acc]);
                        ++acc;
                    }
                    int32_t bonus = targ[acc];
                    emitted_out.push_back(bonus);
                    if (acc < 4u) { pld_cooldown_[slot] = 6u; pld_streak_[slot] = 0u; }
                    else if (acc >= (pld_k * 3u) / 4u) { pld_streak_[slot] = std::min(pld_streak_[slot] + 1u, 8u); }
                    else if (acc >= 6u) { pld_streak_[slot] = std::max<uint32_t>(1u, pld_streak_[slot]); }
                    else { pld_streak_[slot] = 0u; }

                    uint32_t n_commit = acc + 1u;
                    slot_tokens_[slot].push_back(anchor_tok);
                    for (uint32_t i = 0; i < acc; ++i) slot_tokens_[slot].push_back(pld_toks[1u + i]);
                    slot_seq_len_[slot] = start + n_commit;
                    pending_df_row_off_[slot] = 0u;
                    pending_df_pos_[slot] = start;
                    pending_df_cnt_[slot] = n_commit;
                    slot_df_len_[slot] = start + n_commit;
                    df_stats_.cycles += 1;
                    df_stats_.proposed += pld_k;
                    df_stats_.accepted += acc;
                    df_stats_.emitted += n_commit;
                    return bonus;
                }
            }
        }
        pld_streak_[slot] = 0u;
        if (pld_cooldown_[slot] > 0u) --pld_cooldown_[slot];

        // 1. Run fused [pending ingest + 5-layer DFlash parallel drafter + optional GPU cand extract] in ONE GPU submit!
        auto tp0 = std::chrono::steady_clock::now();
        dflash_draft_block(slot, anchor_tok, start, temp);
        auto tp1 = std::chrono::steady_clock::now();
        double prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        if (ema_prop_c1_cnt_ < 2u || prop_ms <= ema_prop_c1_ms_ * 1.85) {
            ema_prop_c1_ms_ = 0.85 * ema_prop_c1_ms_ + 0.15 * std::clamp(prop_ms, 0.5, 15.0);
            if (ema_prop_c1_cnt_ < 1000u) ++ema_prop_c1_cnt_;
        }

        const float* probs  = static_cast<const float*>(s_df_margin_.cpu_ptr);
        const float* probs2 = static_cast<const float*>(s_df_prob2_.cpu_ptr);
        const int32_t* dtok1 = static_cast<const int32_t*>(s_df_out_tok_.cpu_ptr);
        const int32_t* dtok2 = static_cast<const int32_t*>(s_df_out_tok2_.cpu_ptr);
        int mode = (temp > 0.0f) ? 1 : 0;

        // 2. Choose verify depth eff_K in 0..7 + optional 2-Branch Speculative Tree leaf (ZERO extra DFlash pass!)
        uint32_t eff_K = K;
        double best_rate = 1.0 / (ema_prop_c1_ms_ + ema_ver_c1_ms_[1]);
        double best_e_emit = 1.0;
        double surv_before[K] = {};
        if (bayes_pruner_) {
            eff_K = 0u;
            double surv = 1.0;
            double e_emit = 1.0;
            for (uint32_t k = 1u; k <= K; ++k) {
                surv_before[k - 1u] = surv;
                float cal = std::clamp(cal_num_[mode][k - 1u] / std::max(cal_den_[mode][k - 1u], 1e-3f), 0.35f, 1.15f);
                double p_hat = std::clamp((double)probs[k - 1u] * (double)cal, 0.0, 0.99);
                surv *= p_hat;
                e_emit += surv;
                double rate = e_emit / (ema_prop_c1_ms_ + ema_ver_c1_ms_[k + 1u]);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_e_emit = e_emit;
                    eff_K = k;
                }
            }
        } else if (dflash_tau_ > 0.0f) {
            float cum_p = 1.0f;
            eff_K = 1u;
            for (uint32_t i = 0; i < K; ++i) {
                surv_before[i] = cum_p;
                cum_p *= probs[i];
                if (cum_p >= dflash_tau_) eff_K = i + 1u;
                else break;
            }
        }
        uint32_t eff_B = eff_K + 1u;

        // Move 37: Bayes-Optimal 2-Branch Speculative Tree (adds 1 branch leaf at best b_par when strictly +EV!)
        bool use_tree = false;
        uint32_t tree_b_par = 0u;
        int32_t branch_tok = 0;
        if (bayes_pruner_ && tree_br_ >= 2u && eff_K >= 1u && eff_K <= 6u && (start + eff_B) < max_ctx_) {
            float cal2 = std::clamp(cal_tree_num_[mode] / std::max(cal_tree_den_[mode], 1e-3f), 0.35f, 1.15f);
            double best_gain = 0.0;
            uint32_t best_bp = 0u;
            for (uint32_t bp = 0u; bp < eff_K; ++bp) {
                double g = surv_before[bp] * std::clamp((double)probs2[bp] * (double)cal2, 0.0, 0.95);
                if (g > best_gain) { best_gain = g; best_bp = bp; }
            }
            double tree_rate = (best_e_emit + best_gain) / (ema_prop_c1_ms_ + ema_ver_c1_ms_[eff_B + 1u]);
            if (tree_rate > best_rate * 1.03 && probs2[best_bp] >= 0.22f) {
                use_tree = true;
                tree_b_par = best_bp;
                branch_tok = dtok2[best_bp];
            }
        }

        int32_t block_toks[BS];
        block_toks[0] = anchor_tok;
        std::vector<FilteredDist> q_dists;
        if (temp > 0.0f && eff_K > 0u) {
            q_dists.resize(eff_K);
            for (uint32_t i = 0; i < eff_K; ++i) {
                const float* dlog = static_cast<const float*>(s_df_logits_.cpu_ptr) + (uint64_t)i * MimoConfig::VOCAB_SIZE;
                q_dists[i] = build_filtered_dist_gpu(i, dlog, temp, top_k, top_p);
                block_toks[1u + i] = sample_dist(q_dists[i], rng);
            }
            if (use_tree && branch_tok == block_toks[1u + tree_b_par]) {
                branch_tok = dtok1[tree_b_par];
                if (branch_tok == block_toks[1u + tree_b_par]) use_tree = false;
            }
        } else if (eff_K > 0u) {
            for (uint32_t i = 0; i < eff_K; ++i) block_toks[1u + i] = dtok1[i];
            if (use_tree && branch_tok == block_toks[1u + tree_b_par]) use_tree = false;
        }
        uint32_t tot_B = eff_B + (use_tree ? 1u : 0u);
        if (use_tree) block_toks[eff_B] = branch_tok;

        // 3. Single-pass target verify of tot_B tokens + capture hidden states {0,11,23,35,47} (+ GPU cand extract if T>0)!
        auto tv0 = std::chrono::steady_clock::now();
        forward_single_slot(
            slot, block_toks, tot_B, start, true, true,
            use_tree ? eff_B : 0xFFFFFFFFu,
            use_tree ? (start + tree_b_par + 1u) : 0u,
            use_tree ? (start + eff_B) : 0u,
            temp
        );
        auto tv1 = std::chrono::steady_clock::now();
        double ver_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        update_ver_c1_ema(tot_B, ver_ms);

        // 4. Exact lossless acceptance (greedy or Leviathan/Chen) + 2-Branch Tree hit rescue!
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
                auto p_dist = build_filtered_dist_gpu(i, last_logits(i), temp, top_k, top_p);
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
                auto p_last = build_filtered_dist_gpu(eff_K, last_logits(eff_K), temp, top_k, top_p);
                bonus = sample_dist(p_last, rng);
                emitted_out.push_back(bonus);
            }
        }

        // Check 2-Branch Speculative Tree hit (100% lossless for BOTH T=0 and T>0!)
        uint32_t tree_extra = 0u;
        if (use_tree && acc == tree_b_par) {
            constexpr float DECAY = 0.985f;
            bool hit = (bonus == branch_tok);
            cal_tree_num_[mode] = DECAY * cal_tree_num_[mode] + (hit ? 1.0f : 0.0f);
            cal_tree_den_[mode] = DECAY * cal_tree_den_[mode] + probs2[tree_b_par];
            if (hit) {
                int32_t extra_tok = 0;
                if (temp <= 0.0f) {
                    extra_tok = static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[eff_B];
                } else {
                    auto p_br = build_filtered_dist_gpu(eff_B, last_logits(eff_B), temp, top_k, top_p);
                    extra_tok = sample_dist(p_br, rng);
                }
                emitted_out.push_back(extra_tok);
                bonus = extra_tok;
                tree_extra = 1u;
                // Copy 1 winning branch KV token + 5 captured hidden rows into trunk position (single-CB ~0.04ms!)
                fixup_tree_branch_hit(slot, start + tree_b_par + 1u, start + eff_B, tree_b_par + 1u, eff_B);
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

        // 6. Commit (acc + 1 + tree_extra) tokens; defer DFlash ingest to fuse into NEXT draft command buffer!
        uint32_t n_commit = acc + 1u + tree_extra;
        if (pld_enabled_ && slot_prompt_len_[slot] >= 128u) {
            slot_tokens_[slot].push_back(anchor_tok);
            for (uint32_t i = 0; i < acc; ++i) slot_tokens_[slot].push_back(block_toks[1u + i]);
            if (tree_extra > 0u) slot_tokens_[slot].push_back(branch_tok);
        }
        slot_seq_len_[slot] = start + n_commit;
        pending_df_row_off_[slot] = 0u;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;

        df_stats_.cycles += 1;
        df_stats_.proposed += eff_K + (use_tree ? 1u : 0u);
        df_stats_.accepted += acc + tree_extra;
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
        // Move 37 R8 Dynamic per-concurrency max_m & K_draft (c64 sweet spot = M=192, K=2 -> 1,225+ tok/s!)
        uint32_t default_m = (moe_split_thresh_ < 999u)
            ? ((B_streams >= 48u) ? 192u : ((B_streams >= 24u) ? 128u : ((B_streams >= 12u) ? 64u : ((B_streams >= 8u) ? 40u : 24u))))
            : ((B_streams >= 8u) ? 31u : 24u);
        uint32_t dyn_max_m = batch_max_m_fixed_
            ? batch_max_m_
            : std::min<uint32_t>(MAX_VERIFY_B, std::max<uint32_t>(batch_max_m_, default_m));
        uint32_t max_m = std::max<uint32_t>(B_streams, std::min<uint32_t>(MAX_VERIFY_B, dyn_max_m));
        uint32_t k_cap = (moe_split_thresh_ < 999u)
            ? ((B_streams >= 24u) ? 3u : ((B_streams >= 12u) ? 3u : ((B_streams >= 8u) ? 3u : ((B_streams >= 4u) ? 3u : 5u))))
            : ((B_streams >= 12u) ? 1u : ((B_streams >= 8u) ? 2u : ((B_streams >= 4u) ? 3u : 5u)));
        uint32_t K_draft = (batch_k_ > 0u) ? std::min(batch_k_, std::max<uint32_t>(1u, (max_m / B_streams) - 1u))
                                           : std::min<uint32_t>(k_cap, std::max<uint32_t>(1u, (max_m / B_streams) - 1u));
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
            if (st + K_draft + 4u > slot_full_cap_[s] && slot_full_cap_[s] < max_ctx_) {
                ensure_slot_full_kv(s, std::min(max_ctx_, st + 256u), st);
            }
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

        // 2. ONE batched GPU command buffer: [batched pending ingests] + [5L NAX DFlash] + [draft lm_head]
        auto tp0 = std::chrono::steady_clock::now();
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (use_batch_df_ingest_r6_) {
            encode_dflash_ingest_batch_r6(slot_ids, B_streams);
        } else {
            for (uint32_t i = 0; i < B_streams; ++i) {
                int s = slot_ids[i];
                if (pending_df_cnt_[s] > 0) {
                    encode_dflash_ingest(s, pending_df_row_off_[s], pending_df_cnt_[s], pending_df_pos_[s]);
                    pending_df_cnt_[s] = 0;
                }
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
                mm_enc_dispatch_tg(ctx_, 64u, B_streams, 1, 256, 1, 1);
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
        float max_batch_temp = 0.0f;
        for (uint32_t i = 0; i < B_streams; ++i) if (temps[i] > max_batch_temp) max_batch_temp = temps[i];
        enc_argmax(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr,
                   s_df_out_tok2_.gpu_addr, s_df_prob2_.gpu_addr, tot_draft);
        if (max_batch_temp > 0.0f) {
            mm_enc_barrier(ctx_);
            enc_cand_extract(s_df_logits_.gpu_addr, tot_draft, max_batch_temp);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        auto tp1 = std::chrono::steady_clock::now();
        double prop_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        if (ema_prop_batch_cnt_[B_streams] < 2u || prop_ms <= ema_prop_batch_ms_[B_streams] * 1.85) {
            ema_prop_batch_ms_[B_streams] = 0.85 * ema_prop_batch_ms_[B_streams] + 0.15 * std::clamp(prop_ms, 0.5, 45.0);
            if (ema_prop_batch_cnt_[B_streams] < 1000u) ++ema_prop_batch_cnt_[B_streams];
        }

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
                    q_dists[d_idx] = build_filtered_dist_gpu(d_idx, dlog, temps[i], top_ks[i], top_ps[i]);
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
        encode_target_layers(M_tot, false, 0, 0, true, true, 0xFFFFFFFFu, 0u, max_batch_temp);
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
                    auto p_dist = build_filtered_dist_gpu(r0 + k, last_logits(r0 + k), temps[i], top_ks[i], top_ps[i]);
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
                    auto p_last = build_filtered_dist_gpu(r0 + ki, last_logits(r0 + ki), temps[i], top_ks[i], top_ps[i]);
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

    void profile_r8_ops() {
        printf("=== R8 PER-OP PROFILE (B=64, 128, 192, 256, 4096) ===\n");
        {
            const auto& L1_swa  = weights_.layers[1];
            const auto& L0_full = weights_.layers[0];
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
            // Initialize s_slot_ids_ and s_pos_ids_ for multi-slot c64 simulation (64 slots, pos=64)
            int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
            uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
            for (uint32_t i = 0; i < 256u; ++i) { sl[i] = (int32_t)(i % 64u); ps[i] = 64u + (i / 64u); }
            for (uint32_t PB : {64u, 128u, 192u, 256u}) {
                // Seed realistic router logits from layer 1
                run_gpu([&]() {
                    enc_bf16_linear(s_norm_.gpu_addr, L1_swa.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, PB, 256u, H, 0u);
                    mm_enc_barrier(ctx_);
                    RouterBkt3WayR7Params rbp{
                        PB, 256u, 8u, moe_split_thresh_, MID_TILE_OFF, HI_TILE_OFF,
                        (uint32_t)(MimoConfig::MOE_INTER >> 2), (uint32_t)(H >> 2),
                        (uint32_t)(MimoConfig::MOE_INTER >> 5), (uint32_t)(H >> 6),
                        (uint32_t)(MimoConfig::MOE_INTER >> 4), (uint32_t)(H >> 5)
                    };
                    mm_enc_set_pipeline(ctx_, p_router_bkt_3way_r7_);
                    mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, L1_swa.moe.corr_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 7, s_ind_3way_.gpu_addr);
                    mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                });
                double t_rms  = run_gpu([&]() { enc_rms_norm(s_hidden_.gpu_addr, L1_swa.attn_norm.gpu_addr, s_norm_.gpu_addr, PB, H); });
                double t_qkv  = run_gpu([&]() { enc_fp8_linear(s_norm_.gpu_addr, L1_swa.qkv_proj, 0, s_qkv_.gpu_addr, PB, 0); });
                double t_prep = run_gpu([&]() {
                    QkvPrepParams qp{PB, 64u, 8u, 192u, 128u, L1_swa.qkv_proj.N, SWA_RING, 1u, 0u, swa_k_stride_, swa_v_stride_, 0xFFFFFFFFu, 0u, MimoConfig::SWA_ROPE_THETA, MimoConfig::V_SCALE};
                    mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                    mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_slot_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_pos_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, kv_swa_k_[0].gpu_addr); mm_argtable_set_addr(at_, 5, kv_swa_v_[0].gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                    mm_argtable_set_addr(at_, 7, s_full_kv_tbl_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 72u, PB, 1, 192, 1, 1);
                });
                double t_gqa  = run_gpu([&]() {
                    GqaDecodeParams gp{PB, 64u, 8u, 192u, 128u, SWA_RING, 1u, 128u, 1u, swa_k_stride_, swa_v_stride_, 0xFFFFFFFFu, 0u, 1.0f / std::sqrt(192.0f)};
                    mm_enc_set_pipeline(ctx_, p_gqa_decode_);
                    mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, kv_swa_k_[0].gpu_addr);
                    mm_argtable_set_addr(at_, 2, kv_swa_v_[0].gpu_addr); mm_argtable_set_addr(at_, 3, L1_swa.attn_sink.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                    mm_argtable_set_addr(at_, 8, s_full_kv_tbl_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, PB, 1, 256, 1, 1);
                });
                double t_o    = run_gpu([&]() { enc_bf16_linear(s_attn_out_.gpu_addr, L1_swa.o_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, H, 8192u, 3u); });
                double t_rt   = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L1_swa.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, PB, 256u, H, 0u); });
                double t_bkt  = run_gpu([&]() {
                    RouterBkt3WayR7Params rbp{
                        PB, 256u, 8u, moe_split_thresh_, MID_TILE_OFF, HI_TILE_OFF,
                        (uint32_t)(MimoConfig::MOE_INTER >> 2), (uint32_t)(H >> 2),
                        (uint32_t)(MimoConfig::MOE_INTER >> 5), (uint32_t)(H >> 6),
                        (uint32_t)(MimoConfig::MOE_INTER >> 4), (uint32_t)(H >> 5)
                    };
                    mm_enc_set_pipeline(ctx_, p_router_bkt_3way_r7_);
                    mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, L1_swa.moe.corr_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr); mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr); mm_argtable_set_addr(at_, 7, s_ind_3way_.gpu_addr);
                    mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                });
                double t_mgu  = run_gpu([&]() {
                    MoeBucketNaxParams gup{8u, MimoConfig::MOE_INTER, H, 32u};
                    mm_enc_set_pipeline(ctx_, p_moe_ver_gu_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, L1_swa.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 7, L1_swa.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 0u, 128, 1, 1);
                    MoeNax16R6Params gup_mid{8u, MimoConfig::MOE_INTER, H, MID_TILE_OFF};
                    mm_enc_set_pipeline(ctx_, p_moe_nax16_db_gu_r6_);
                    mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup_mid, sizeof(gup_mid)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 32u, 64, 1, 1);
                    MoeR7Params gup_hi{8u, MimoConfig::MOE_INTER, H, HI_TILE_OFF};
                    mm_enc_set_pipeline(ctx_, p_moe_nax64_gu_r7_);
                    mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup_hi, sizeof(gup_hi)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 64u, 128, 1, 1);
                });
                double t_mdn  = run_gpu([&]() {
                    MoeBucketNaxParams dnp{8u, H, MimoConfig::MOE_INTER, 32u};
                    mm_enc_set_pipeline(ctx_, p_moe_ver_down_);
                    mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w2_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 16u, 128, 1, 1);
                    MoeNax16R6Params dnp_mid{8u, H, MimoConfig::MOE_INTER, MID_TILE_OFF};
                    mm_enc_set_pipeline(ctx_, p_moe_nax16_db_dn_r6_);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp_mid, sizeof(dnp_mid)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 48u, 64, 1, 1);
                    MoeR7Params dnp_hi{8u, H, MimoConfig::MOE_INTER, HI_TILE_OFF};
                    mm_enc_set_pipeline(ctx_, p_moe_nax64_dn_r7_);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp_hi, sizeof(dnp_hi)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 80u, 128, 1, 1);
                });
                double t_cmb  = run_gpu([&]() {
                    MoeCombineAddParams cp{PB, H, 8u};
                    mm_enc_set_pipeline(ctx_, p_moe_combine_add_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &cp, sizeof(cp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, PB, 1, 1, 256, 1, 1);
                });
                double t_lm   = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, PB, MimoConfig::VOCAB_SIZE, H, 0u); });
                double sum48 = 48.0 * (2.0 * t_rms + t_qkv + t_prep + t_gqa + t_o) + 47.0 * (t_rt + t_bkt + t_mgu + t_mdn + t_cmb) + t_lm;
                printf("  B=%3u (x48/47): rms=%.1f qkv=%.1f prep=%.1f gqa=%.1f o=%.1f | rt=%.1f bkt=%.1f mgu=%.1f mdn=%.1f cmb=%.1f | lm=%.1f | SUM=%.1fms\n",
                       PB, 96.0*t_rms, 48.0*t_qkv, 48.0*t_prep, 48.0*t_gqa, 48.0*t_o,
                       47.0*t_rt, 47.0*t_bkt, 47.0*t_mgu, 47.0*t_mdn, 47.0*t_cmb, t_lm, sum48);
                (void)L0_full;
            }
            // Also check B=4096 prefill missing 125ms (rms, prep, router, bkt, combine)!
            {
                uint32_t PB = 4096u;
                double t_rms  = run_gpu([&]() { enc_rms_norm(s_hidden_.gpu_addr, L1_swa.attn_norm.gpu_addr, s_norm_.gpu_addr, PB, H); });
                double t_prep = run_gpu([&]() {
                    QkvPrepParams qp{PB, 64u, 8u, 192u, 128u, L1_swa.qkv_proj.N, SWA_RING, 1u, 1u, swa_k_stride_, swa_v_stride_, 0xFFFFFFFFu, 0u, MimoConfig::SWA_ROPE_THETA, MimoConfig::V_SCALE};
                    mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                    mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr); mm_argtable_set_addr(at_, 1, s_slot_ids_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_pos_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, kv_swa_k_[0].gpu_addr); mm_argtable_set_addr(at_, 5, kv_swa_v_[0].gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                    mm_argtable_set_addr(at_, 7, s_full_kv_tbl_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 72u, PB, 1, 192, 1, 1);
                });
                double t_rt   = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L1_swa.moe.gate_w.gpu_addr, 0, s_router_logits_.gpu_addr, PB, 256u, H, 0u); });
                double t_topk = run_gpu([&]() {
                    RouterParams rp{PB, 256u, H, 8u};
                    mm_enc_set_pipeline(ctx_, p_router_topk_);
                    mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr); mm_argtable_set_addr(at_, 1, L1_swa.moe.corr_bias.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr); mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, PB, 1, 1, 256, 1, 1);
                });
                double t_bkt  = run_gpu([&]() {
                    MoeBkt128R4Params bp{PB * 8u, 256u, 128u};
                    mm_enc_set_pipeline(ctx_, p_moe_bkt128_r4_);
                    mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, s_ind_gu_.gpu_addr); mm_argtable_set_addr(at_, 5, s_ind_down_.gpu_addr);
                    mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &bp, sizeof(bp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                });
                double t_cmb  = run_gpu([&]() {
                    MoeCombineAddParams cp{PB, H, 8u};
                    mm_enc_set_pipeline(ctx_, p_moe_combine_add_);
                    mm_argtable_set_addr(at_, 0, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 1, s_exp_weights_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &cp, sizeof(cp)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, PB, 1, 1, 256, 1, 1);
                });
                printf("  B=4096 overhead (x48/47): rms=%.1f prep=%.1f rt=%.1f topk=%.1f bkt=%.1f cmb=%.1f | OVERHEAD=%.1fms\n",
                       96.0*t_rms, 48.0*t_prep, 47.0*t_rt, 47.0*t_topk, 47.0*t_bkt, 47.0*t_cmb,
                       96.0*t_rms + 48.0*t_prep + 47.0*(t_rt + t_topk + t_bkt + t_cmb));
            }
            fflush(stdout);
        }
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

        // Prefill B=2048 and B=4096 R4 per-op breakdown at pos=0 and pos=20480!
        for (uint32_t PB : {2048u, 4096u}) {
            const auto& L1_swa  = weights_.layers[1];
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
                MoeBkt128R4Params bp{PB * 8u, 256u, 128u};
                mm_enc_set_pipeline(ctx_, p_moe_bkt128_r4_);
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
                MoeSegR4Params gup{8u, 2048u, H};
                mm_enc_set_pipeline(ctx_, p_moe_up_seg128_r4_);
                mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w1_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w1_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, L1_swa.moe.exp_w3_w.gpu_addr); mm_argtable_set_addr(at_, 7, L1_swa.moe.exp_w3_s.gpu_addr);
                mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 256, 1, 1);
            });
            double pf_mdn = run_gpu([&]() {
                MoeSegR4Params dnp{8u, H, 2048u};
                mm_enc_set_pipeline(ctx_, p_moe_dn_seg128_r4_);
                mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr); mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr); mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                mm_argtable_set_addr(at_, 4, L1_swa.moe.exp_w2_w.gpu_addr); mm_argtable_set_addr(at_, 5, L1_swa.moe.exp_w2_s.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 256, 1, 1);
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
            ensure_slot_full_kv(0, 32768u, 0u);
            double pf_full0 = run_gpu([&]() {
                GqaPrefillParams gp{PB, 0u, 0u, 64u, 4u, slot_full_cap_[0], 0u, 128u, 0u, 0u, 0u, attn_scale};
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_r4_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, slot_full_k_[0][0].gpu_addr);
                mm_argtable_set_addr(at_, 2, slot_full_v_[0][0].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, (PB + 63u) >> 6, 1, 256, 1, 1);
            });
            double pf_full20k = run_gpu([&]() {
                GqaPrefillParams gp{PB, 20480u, 0u, 64u, 4u, slot_full_cap_[0], 0u, 128u, 0u, 0u, 0u, attn_scale};
                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_r4_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr); mm_argtable_set_addr(at_, 1, slot_full_k_[0][0].gpu_addr);
                mm_argtable_set_addr(at_, 2, slot_full_v_[0][0].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr); mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 64u, (PB + 63u) >> 6, 1, 256, 1, 1);
            });
            printf("PREFILL B=%4u: qkv=%.2f(x48=%.0f) o=%.2f(x48=%.0f) moe_gu=%.2f(x47=%.0f) moe_dn=%.2f(x47=%.0f) swa=%.2f(x39=%.0f) full@0=%.2f(x9=%.0f) full@20k=%.2f(x9=%.0f)\n",
                   PB, pf_qkv, pf_qkv*48, pf_o, pf_o*48, pf_mgu, pf_mgu*47, pf_mdn, pf_mdn*47,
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
        for (uint32_t B : {1u, 4u, 8u, 12u, 16u}) {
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
            double t_qkv = 0, t_o = 0, t_moe_gu = 0, t_moe_dn = 0, t_lm = 0;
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
                    MoeBucketBuildParams bp{B * 8u, 256u, 2048u >> 2, H >> 2, 16u};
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
            printf("Per-layer B=%2u (uniq_E=%u): qkv=%.3fms (x48=%.1f)  o=%.3fms (x48=%.1f)  moe_gu=%.3fms (x47=%.1f)  moe_dn=%.3fms (x47=%.1f)  lm_head=%.2fms\n",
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

        // 39 SWA-128 layers head-major ring-8192 KV caches (Lazy kv_arena_ -> +0.00 GiB cold RSS!)
        swa_k_stride_ = SWA_RING * MimoConfig::SWA_KV_HEADS * MimoConfig::HEAD_DIM;
        swa_v_stride_ = SWA_RING * MimoConfig::SWA_KV_HEADS * MimoConfig::V_HEAD_DIM;
        for (int i = 0; i < 39; ++i) {
            kv_swa_k_[i] = kv_arena_->alloc((size_t)num_slots_ * swa_k_stride_ * 2);
            kv_swa_v_[i] = kv_arena_->alloc((size_t)num_slots_ * swa_v_stride_ * 2);
        }

        // Elastic per-slot Full-KV GPU pointer table (9 Full layers x 1280 B = 11.5 KiB; initialized after first-touch)
        s_full_kv_tbl_ = s_arena_->alloc(9u * sizeof(FullKvLayerTable));

        // Main activations (Zero-RSS Pool A aliasing for PREFILL_CHUNK = 4096!)
        s_tok_ids_    = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_slot_ids_   = s_arena_->alloc(MAX_B * sizeof(int32_t));
        s_pos_ids_    = s_arena_->alloc(MAX_B * sizeof(uint32_t));
        s_gather_idx_ = s_arena_->alloc(MAX_SLOTS * sizeof(uint32_t));
        s_gather_h_   = s_arena_->alloc((size_t)MAX_SLOTS * H * 2);
        s_hidden_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_       = s_arena_->alloc((size_t)MAX_B * H * 2);

        // Pool A (400 MiB, 100% SLC-friendly for PREFILL_CHUNK=4224: 4K in 1 chunk, 16K in 4 balanced chunks!)
        auto sub_slice = [](const Slice& base, size_t off, size_t sz) {
            Slice s = base;
            s.offset += off;
            s.gpu_addr += off;
            s.cpu_ptr = static_cast<uint8_t*>(s.cpu_ptr) + off;
            s.size = sz;
            return s;
        };
        constexpr size_t MB = 1024ull * 1024ull;
        s_pool_a_      = s_arena_->alloc(400ull * MB);
        // Attention phase (0..288 MiB) + Split-KV (292..309 MiB, B<=128) + Split-K (312..320 MiB, B<=32)
        s_qkv_         = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::SWA_QKV_DIM * 2);
        s_q_rot_       = sub_slice(s_pool_a_, 124ull * MB, (size_t)MAX_B * MimoConfig::Q_DIM * 2);
        s_attn_out_    = sub_slice(s_pool_a_, 224ull * MB, (size_t)MAX_B * MimoConfig::O_IN_DIM * 2);
        s_skv_scratch_ = sub_slice(s_pool_a_, 292ull * MB, 17ull * MB);
        s_sk_partial_  = sub_slice(s_pool_a_, 312ull * MB, 8ull * MB);
        // Dense L0 MLP phase (0..264 MiB, disjoint from s_sk_partial_ at 312 MiB!)
        s_dense_g_     = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::DENSE_I * 2);
        s_dense_u_     = sub_slice(s_pool_a_, 132ull * MB, (size_t)MAX_B * MimoConfig::DENSE_I * 2);
        // MoE L1..47 phase (0..396 MiB):
        //   B>256: Direct-Gather BM=128 uses s_moe_mid_(0..132M) + s_moe_out_(132..396M)
        //   B=2..256: 3-Way Concurrent Wave MoE uses s_moe_mid_(0..8M) + s_moe_out_(132..148M)
        s_moe_mid_     = sub_slice(s_pool_a_, 0ull * MB,   (size_t)MAX_B * MimoConfig::TOP_K * MimoConfig::MOE_INTER * 2);
        s_moe_out_     = sub_slice(s_pool_a_, 132ull * MB, (size_t)MAX_B * MimoConfig::TOP_K * H * 2);
        s_moe_x_sorted_= sub_slice(s_pool_a_, 264ull * MB, 128ull * MimoConfig::TOP_K * H * 2);

        // MoE routing metadata
        s_router_logits_ = s_arena_->alloc((size_t)MAX_B * MimoConfig::NUM_EXPERTS * sizeof(float));
        s_exp_ids_       = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_exp_weights_   = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(float));
        s_bkt_offsets_   = s_arena_->alloc(257 * sizeof(uint32_t));
        s_bkt_sorted_    = s_arena_->alloc((size_t)MAX_B * MimoConfig::TOP_K * sizeof(uint32_t));
        s_bkt_tiles_     = s_arena_->alloc((size_t)(HI_TILE_OFF + 256u + MAX_B * MimoConfig::TOP_K) * 8u);
        s_ind_gu_        = s_arena_->alloc(16);
        s_ind_down_      = s_arena_->alloc(16);
        s_ind_hi_gu_     = s_arena_->alloc(16);
        s_ind_hi_dn_     = s_arena_->alloc(16);
        s_ind_3way_      = s_arena_->alloc(96);

        // Logits + argmax + 64 KiB GPU batched candidate extractor (T>0)
        uint32_t chunks = (V + 1023u) / 1024u;
        s_logits_     = s_arena_->alloc((size_t)MAX_VERIFY_B * V * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_part_val2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_part_idx2_  = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(int32_t));
        s_part_sum_   = s_arena_->alloc((size_t)MAX_VERIFY_B * chunks * sizeof(float));
        s_out_tok_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
        s_out_margin_ = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_out_tok2_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
        s_out_prob2_  = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_cand_max_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
        s_cand_cnt_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(uint32_t));
        s_cand_ids_   = s_arena_->alloc((size_t)MAX_VERIFY_B * CAND_MAX * sizeof(int32_t));
        s_cand_vals_  = s_arena_->alloc((size_t)MAX_VERIFY_B * CAND_MAX * sizeof(float));

        // DFlash buffers (if loaded) — KV rings in lazy kv_arena_, capture/scratch in s_arena_!
        if (weights_.dflash.loaded) {
            df_kv_stride_ = DFLASH_RING * MimoConfig::DFLASH_KV_HEADS * MimoConfig::DFLASH_HEAD_DIM;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                df_k_ring_[i] = kv_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[i] = kv_arena_->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) {
                s_df_cap_h_[k] = s_arena_->alloc((size_t)DFLASH_CAP * H * 2);
            }
            // Zero-RSS DFlash ingest aliasing into Pool A (0..244M, 100% temporally disjoint from target layers & s_sk_partial_ @ 312M!)
            s_df_concat_   = sub_slice(s_pool_a_, 0ull * MB,   (size_t)DFLASH_CAP * 5u * H * 2);
            s_df_ctx_proj_ = sub_slice(s_pool_a_, 164ull * MB, (size_t)DFLASH_CAP * H * 2);
            s_df_ctx_norm_ = sub_slice(s_pool_a_, 200ull * MB, (size_t)DFLASH_CAP * H * 2);
            s_df_ctx_kv_   = sub_slice(s_pool_a_, 236ull * MB, (size_t)DFLASH_CAP * 1024u * 2);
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
            // Zero-RSS s_df_logits_ alias onto s_logits_ (100% temporally disjoint: draft q_dists finish BEFORE target verify!)
            s_df_logits_   = s_logits_;
            s_df_out_tok_  = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
            s_df_margin_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
            s_df_out_tok2_ = s_arena_->alloc(MAX_VERIFY_B * sizeof(int32_t));
            s_df_prob2_    = s_arena_->alloc(MAX_VERIFY_B * sizeof(float));
            s_df_b_slots_  = s_arena_->alloc(MAX_SLOTS * sizeof(int32_t));
            s_df_b_ctxs_   = s_arena_->alloc(MAX_SLOTS * sizeof(uint32_t));
            s_df_b_qpos_   = s_arena_->alloc(MAX_VERIFY_B * sizeof(uint32_t));
            s_df_ing_src_  = s_arena_->alloc((size_t)DFLASH_CAP * sizeof(uint32_t));
            s_df_ing_slot_ = s_arena_->alloc((size_t)DFLASH_CAP * sizeof(uint32_t));
            s_df_ing_pos_  = s_arena_->alloc((size_t)DFLASH_CAP * sizeof(uint32_t));
        }
    }

    // ========================================================================
    // Dispatch Helpers
    // ========================================================================
    void enc_fp8_linear(uint64_t x_addr, const Fp8Linear& w, uint64_t aux_addr, uint64_t y_addr,
                        uint32_t B, uint32_t flags = 0) {
        if (B <= 4u) {
            Fp8GemvParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (B <= 8u) {
            Fp8GemvParams p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_mb_hi_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (B <= 32u && w.N <= 16384u) {
            constexpr uint32_t SK = 4u;
            Fp8SkBn32R4Params p{B, w.N, w.K, w.n_kb(), w.scale_shift, SK, flags};
            mm_enc_set_pipeline(ctx_, (B <= 16u) ? p_fp8_sk_m16_r4_ : p_fp8_sk_m32_r4_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            SplitKReduceR4Params rp{B, w.N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_sk_reduce_r4_);
            mm_argtable_set_addr(at_, 0, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, ((uint64_t)B * w.N + 3ull) >> 2, 1, 1, 256, 1, 1);
        } else if (B < 128u) {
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
        } else {
            Fp8SegR4Params p{B, w.N, w.K, w.n_kb(), w.scale_shift, flags};
            mm_enc_set_pipeline(ctx_, p_fp8_seg128_r4_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 4, y_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t aux_addr, uint64_t y_addr,
                         uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B <= 4u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, 1, 1, 64, 1, 1);
        } else if (B <= 8u) {
            Bf16GemvParams p{B, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb_hi_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 3, y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, 1, 1, 64, 1, 1);
        } else if (B <= 32u && (flags & 1u) && N <= 8192u && K >= 4096u) {
            constexpr uint32_t SK = 4u;
            Bf16SkR4Params p{(int32_t)B, (int32_t)N, (int32_t)K, SK};
            mm_enc_set_pipeline(ctx_, (B <= 16u) ? p_bf16_sk_m16_r4_ : p_bf16_sk_m32_r4_);
            mm_argtable_set_addr(at_, 0, x_addr);
            mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            SplitKReduceR4Params rp{B, N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_sk_reduce_r4_);
            mm_argtable_set_addr(at_, 0, s_sk_partial_.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : y_addr);
            mm_argtable_set_addr(at_, 2, y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, ((uint64_t)B * N + 3ull) >> 2, 1, 1, 256, 1, 1);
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

    void enc_cand_extract(uint64_t logits_addr, uint32_t B, float max_temp) {
        const uint32_t V = MimoConfig::VOCAB_SIZE;
        const uint32_t chunks = (V + 1023u) / 1024u;
        const float eff_t = std::max(max_temp, 1e-5f);
        CandExtractParams p{B, V, chunks, CAND_MAX, 18.0f * eff_t};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_cand_max_r4_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr); // O(149) floats already computed by argmax_f32_stage1!
        mm_argtable_set_addr(at_, 1, s_cand_max_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_cand_cnt_.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_cand_filter_r4_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_cand_max_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_cand_cnt_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_cand_ids_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_cand_vals_.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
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
        if (w.is_q4) {
            if (B > 16u) {
                // R7 8.5 KiB 3-TG/Core Padded BK=128 Q4_0 NAX (-22% to -38% at B=17..128!)
                Q4R7Params p{B, w.N, w.K, flags};
                mm_enc_set_pipeline(ctx_, p_q4_3tg_r7_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
                mm_argtable_set_addr(at_, 4, y_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 63u) >> 6, 1, 128, 1, 1);
                return;
            }
            if (B >= 9u || (B >= 7u && w.N > 16384u)) {
                // R7 Bank-Free Double-Buffered BM=16 Q4_0 NAX (-15% to -21% on c1 lm_head & B=9..16!)
                Q4R7Params p{B, w.N, w.K, flags};
                mm_enc_set_pipeline(ctx_, p_q4_b16_db_r7_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, w.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : y_addr);
                mm_argtable_set_addr(at_, 4, y_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 15u) >> 4, 1, 64, 1, 1);
                return;
            }
        }
        bool use_bm64 = (B > 16u);
        bool use_nax = (B > 8u) || (df_use_nax_c1_ && B >= 7u);
        bool use_q4_2r = (!use_nax && w.is_q4 && B <= 8u);
        Q8NaxParams p{B, w.N, w.K, flags};
        if (use_bm64) {
            mm_enc_set_pipeline(ctx_, w.is_q4 ? p_q4_nax_bm64_r6_ : p_q8_nax_bm64_r6_);
        } else if (use_nax) {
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
        if (use_bm64) {
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        } else if (use_nax) {
            mm_enc_dispatch_tg(ctx_, (w.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else if (use_q4_2r) {
            mm_enc_dispatch_tg(ctx_, (w.N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
        }
    }

    void enc_q8_gu_silu(uint64_t x_addr, const Q8Linear& wg, const Q8Linear& wu, uint64_t y_addr, uint32_t B) {
        if (wg.is_q4) {
            if (B > 16u) {
                // R7 8.5 KiB 3-TG/Core Padded BK=128 Q4_0 NAX Gate+Up+SiLU (-34% to -50% at B=17..128!)
                Q4R7Params p{B, wg.N, wg.K, 1u};
                mm_enc_set_pipeline(ctx_, p_q4_gu_3tg_r7_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, wu.w.gpu_addr);
                mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
                mm_argtable_set_addr(at_, 5, y_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (wg.N + 15u) >> 4, (B + 63u) >> 6, 1, 128, 1, 1);
                return;
            }
            if (B >= 7u) {
                // R7 Bank-Free Double-Buffered BM=16 Q4_0 NAX Gate+Up+SiLU (-7% to -11% at B=7..16!)
                Q4R7Params p{B, wg.N, wg.K, 1u};
                mm_enc_set_pipeline(ctx_, p_q4_gu_b16_db_r7_);
                mm_argtable_set_addr(at_, 0, x_addr);
                mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, wu.w.gpu_addr);
                mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
                mm_argtable_set_addr(at_, 5, y_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (wg.N + 31u) >> 5, (B + 15u) >> 4, 1, 64, 1, 1);
                return;
            }
        }
        bool use_bm64 = (B > 16u && wg.is_q4);
        bool use_nax = (B > 8u) || (df_use_nax_c1_ && B >= 7u);
        Q8NaxParams p{B, wg.N, wg.K, 1u};
        if (use_bm64) {
            mm_enc_set_pipeline(ctx_, p_q4_gu_nax_bm64_r6_);
        } else if (use_nax) {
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
        if (use_bm64) {
            mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, (B + 63u) >> 6, 1, 128, 1, 1);
        } else if (use_nax) {
            mm_enc_dispatch_tg(ctx_, (wg.N + 63u) >> 6, (B + 15u) >> 4, 1, 128, 1, 1);
        } else if (wg.is_q4) {
            mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (B + 15u) >> 4, 1, 128, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits_addr, uint64_t out_tok_addr, uint64_t out_margin_addr,
                    uint64_t out_tok2_addr, uint64_t out_prob2_addr, uint32_t B) {
        uint32_t V = MimoConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_part_idx2_.gpu_addr);
        mm_argtable_set_addr(at_, 5, s_part_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 6, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_part_idx2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_part_sum_.gpu_addr);
        mm_argtable_set_addr(at_, 5, out_tok_addr);
        mm_argtable_set_addr(at_, 6, out_margin_addr);
        mm_argtable_set_addr(at_, 7, out_tok2_addr);
        mm_argtable_set_addr(at_, 8, out_prob2_addr);
        mm_argtable_set_addr(at_, 9, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    // Single-CB GPU DMA fixup on 2-Branch Speculative Tree hit (~0.04ms: 48L x 1 KV token + 5 hidden rows!)
    void fixup_tree_branch_hit(int slot, uint32_t dst_pos, uint32_t src_pos, uint32_t dst_row, uint32_t src_row) {
        constexpr uint32_t H = MimoConfig::H;
        const uint32_t fcap = slot_full_cap_[slot];
        size_t fk_cap_b = (size_t)fcap * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_cap_b = (size_t)fcap * MimoConfig::V_HEAD_DIM * 2ull;
        size_t fk_tok_b = (size_t)MimoConfig::HEAD_DIM * 2ull;
        size_t fv_tok_b = (size_t)MimoConfig::V_HEAD_DIM * 2ull;
        size_t sk_cap_b = (size_t)SWA_RING * MimoConfig::HEAD_DIM * 2ull;
        size_t sv_cap_b = (size_t)SWA_RING * MimoConfig::V_HEAD_DIM * 2ull;
        uint32_t s_src = src_pos & (SWA_RING - 1u);
        uint32_t s_dst = dst_pos & (SWA_RING - 1u);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < 9; ++i) {
            size_t slot_ko = slot_full_k_[slot][i].offset;
            size_t slot_vo = slot_full_v_[slot][i].offset;
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, slot_full_k_[slot][i].buf, slot_ko + (size_t)h * fk_cap_b + (size_t)src_pos * fk_tok_b,
                                slot_full_k_[slot][i].buf, slot_ko + (size_t)h * fk_cap_b + (size_t)dst_pos * fk_tok_b, fk_tok_b);
                mm_enc_copy_buf(ctx_, slot_full_v_[slot][i].buf, slot_vo + (size_t)h * fv_cap_b + (size_t)src_pos * fv_tok_b,
                                slot_full_v_[slot][i].buf, slot_vo + (size_t)h * fv_cap_b + (size_t)dst_pos * fv_tok_b, fv_tok_b);
            }
        }
        for (int i = 0; i < 39; ++i) {
            size_t slot_ko = kv_swa_k_[i].offset + (size_t)slot * swa_k_stride_ * 2ull;
            size_t slot_vo = kv_swa_v_[i].offset + (size_t)slot * swa_v_stride_ * 2ull;
            for (uint32_t h = 0; h < MimoConfig::SWA_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)s_src * fk_tok_b,
                                kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)s_dst * fk_tok_b, fk_tok_b);
                mm_enc_copy_buf(ctx_, kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)s_src * fv_tok_b,
                                kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)s_dst * fv_tok_b, fv_tok_b);
            }
        }
        for (int k = 0; k < 5; ++k) {
            mm_enc_copy_buf(ctx_, s_df_cap_h_[k].buf, s_df_cap_h_[k].offset + (size_t)src_row * H * 2ull,
                            s_df_cap_h_[k].buf, s_df_cap_h_[k].offset + (size_t)dst_row * H * 2ull, (size_t)H * 2ull);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // ========================================================================
    // Full 48-Layer Target Graph Encoding
    // ========================================================================
    void encode_target_layers(uint32_t B, bool single_slot, int slot, uint32_t start_pos,
                              bool compute_all_logits, bool capture_dflash_h,
                              uint32_t tree_row = 0xFFFFFFFFu, uint32_t tree_kv_pos = 0u,
                              float cand_temp = 0.0f, uint32_t gather_k = 0u,
                              bool skip_embed_gather = false) {
        constexpr uint32_t H = MimoConfig::H;

        // 1. Embed gather (skipped when caller pre-scattered BF16 multimodal embeddings into s_hidden_!)
        if (!skip_embed_gather) {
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

            // 2c. Partial NeoX RoPE (64 dims, FP64-exact up to 1M+) + V*0.707 + KV cache write
            const int fi = L.is_swa ? 0 : full_idx_[l];
            const int si = L.is_swa ? swa_idx_[l] : 0;
            const uint64_t ftbl_addr = s_full_kv_tbl_.gpu_addr + (uint64_t)fi * sizeof(FullKvLayerTable);
            const uint64_t kc_addr = L.is_swa ? kv_swa_k_[si].gpu_addr
                                              : (single_slot ? slot_full_k_[slot][fi].gpu_addr : s_full_kv_tbl_.gpu_addr);
            const uint64_t vc_addr = L.is_swa ? kv_swa_v_[si].gpu_addr
                                              : (single_slot ? slot_full_v_[slot][fi].gpu_addr : s_full_kv_tbl_.gpu_addr);
            uint32_t kv_h = L.is_swa ? MimoConfig::SWA_KV_HEADS : MimoConfig::FULL_KV_HEADS;
            uint32_t cap  = L.is_swa ? SWA_RING : (single_slot ? slot_full_cap_[slot] : max_ctx_);
            uint32_t sk   = L.is_swa ? swa_k_stride_ : 0u;
            uint32_t sv   = L.is_swa ? swa_v_stride_ : 0u;
            bool no_tree  = (tree_row >= B);
            bool use_full_nax = (single_slot && no_tree && !L.is_swa && ((B >= 64u) || (B >= 8u && start_pos >= 1024u)));
            bool use_swa_nax  = (single_slot && no_tree && L.is_swa && B >= 64u);
            bool use_q_hm     = (use_full_nax || use_swa_nax);
            {
                QkvPrepParams qp{
                    B, MimoConfig::Q_HEADS, kv_h, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM,
                    L.qkv_proj.N, cap, L.is_swa ? 1u : 0u, use_q_hm ? 1u : 0u, sk, sv,
                    tree_row, tree_kv_pos,
                    L.is_swa ? MimoConfig::SWA_ROPE_THETA : MimoConfig::FULL_ROPE_THETA,
                    MimoConfig::V_SCALE
                };
                mm_enc_set_pipeline(ctx_, p_qkv_prep_);
                mm_argtable_set_addr(at_, 0, s_qkv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, kc_addr);
                mm_argtable_set_addr(at_, 5, vc_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_argtable_set_addr(at_, 7, ftbl_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS + kv_h, B, 1, 192, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // 2d. GQA SDPA (R5 2-Barrier BK=128 Split-KV & Full NAX, R5 Direct-Device Head-Major SWA NAX, split-SG decode)
            float attn_scale = 1.0f / std::sqrt((float)MimoConfig::HEAD_DIM);
            if (use_full_nax && B <= 128u && start_pos >= 1024u) {
                constexpr uint32_t SKV = 4u;
                // Disjoint Pool A Split-KV slice (17 MiB @ offset 292 MiB -> 0 extra RSS!)
                uint64_t po_addr = s_skv_scratch_.gpu_addr;
                uint64_t pm_addr = po_addr + 16777216ull;
                uint64_t pl_addr = pm_addr + 131072ull;
                GqaPrefillSplitKVParams sp{
                    B, start_pos, 0u, MimoConfig::Q_HEADS, kv_h, cap, SKV,
                    0u, 0u, attn_scale
                };
                uint64_t pa = mm_push_constants(ctx_, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx_, p_gqa_full_skv_bk128_r5_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc_addr);
                mm_argtable_set_addr(at_, 2, vc_addr);
                mm_argtable_set_addr(at_, 3, po_addr);
                mm_argtable_set_addr(at_, 4, pm_addr);
                mm_argtable_set_addr(at_, 5, pl_addr);
                mm_argtable_set_addr(at_, 6, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, SKV, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_gqa_prefill_full_skv_red_);
                mm_argtable_set_addr(at_, 0, po_addr);
                mm_argtable_set_addr(at_, 1, pm_addr);
                mm_argtable_set_addr(at_, 2, pl_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, pa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, B, 1, 128, 1, 1);
            } else if (use_full_nax) {
                GqaPrefillParams gp{
                    B, start_pos, 0u, MimoConfig::Q_HEADS, kv_h, cap,
                    0u, MimoConfig::SWA_WINDOW, 0u,
                    0u, 0u, attn_scale
                };
                mm_enc_set_pipeline(ctx_, p_gqa_full_bk128_r5_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc_addr);
                mm_argtable_set_addr(at_, 2, vc_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
            } else if (use_swa_nax) {
                GqaPrefillParams gp{
                    B, start_pos, (uint32_t)slot, MimoConfig::Q_HEADS, kv_h, cap,
                    1u, MimoConfig::SWA_WINDOW, 1u,
                    sk, sv, attn_scale
                };
                mm_enc_set_pipeline(ctx_, p_gqa_swa_direct_r5_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc_addr);
                mm_argtable_set_addr(at_, 2, vc_addr);
                mm_argtable_set_addr(at_, 3, L.attn_sink.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
            } else {
                GqaDecodeParams gp{
                    B, MimoConfig::Q_HEADS, kv_h, MimoConfig::HEAD_DIM, MimoConfig::V_HEAD_DIM, cap,
                    L.is_swa ? 1u : 0u, MimoConfig::SWA_WINDOW, L.is_swa ? 1u : 0u,
                    sk, sv, tree_row, tree_kv_pos, attn_scale
                };
                const bool use_grp = r8_gqa_grouped_ && (B >= 32u);
                mm_enc_set_pipeline(ctx_, use_grp ? p_gqa_decode_grouped_r8_ : p_gqa_decode_);
                mm_argtable_set_addr(at_, 0, s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, kc_addr);
                mm_argtable_set_addr(at_, 2, vc_addr);
                mm_argtable_set_addr(at_, 3, L.is_swa ? L.attn_sink.gpu_addr : s_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_slot_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &gp, sizeof(gp)));
                mm_argtable_set_addr(at_, 8, ftbl_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, use_grp ? kv_h : MimoConfig::Q_HEADS, B, 1, 256, 1, 1);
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
                    if (B <= 32u) mm_enc_barrier(ctx_);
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

                // Router top-8 select:
                //   B=1: direct GEMV | B=2..11: pure ver_r3 GEMV (4/4 exact c1 & c4 M8 parity + fastest low-B!)
                //   B=12..256: Move 37 R7/R8 3-Way Concurrent Wave MoE (c<=1 GEMV + 2..16 nax16_db + c>16 nax64_3tg!)
                //   B>256: Direct-Gather 2-Tier Adaptive Prefill MoE (seg128 + 4-SG 3-TG nax64 + SLC F32 atomic combine!)
                uint32_t moe_nax_b = moe_nax_b_;
                bool use_count_split_r7 = (B >= 12u && B <= MAX_VERIFY_B && moe_split_thresh_ < 999u);
                bool use_nax = (!use_count_split_r7 && B >= moe_nax_b);
                bool use_fused_rb = (!use_count_split_r7 && fused_rb_ && B >= 2u && B < moe_nax_b && B <= 32u);

                if (!use_fused_rb && !use_count_split_r7) {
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

                // MXFP4 Experts: B=1 direct, B=2..11 ver_r3, B=12..128 3-Way Wave, B>128 Adaptive Prefill!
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
                } else if (B > MAX_VERIFY_B) {
                    // Direct-Gather BM=128 BN=64(32G+32U) BK=128 Padded Ws[64*136] 8-SG MXFP4 MoE!
                    MoeBkt128R4Params bp{B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, 128u};
                    mm_enc_set_pipeline(ctx_, r8_par_bkt_ ? p_bkt128_par_r8_ : p_moe_bkt128_r4_);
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

                    MoeSegR4Params gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H};
                    mm_enc_set_pipeline(ctx_, p_moe_up_seg128_r4_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                    mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeSegR4Params dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER};
                    mm_enc_set_pipeline(ctx_, p_moe_dn_seg128_r4_);
                    mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_down_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else if (use_count_split_r7) {
                    // Move 37 R7/R8 3-Way Concurrent Wave MoE (B=12..256 -> c4/c8/c16/c32/c64 & K=127 PLD!):
                    //   c <= split_thresh -> zero-barrier GEMV (ver_gu / ver_down)
                    //   split < c <= 16   -> 2-SG Double-Buffered BM=16 NAX (nax16_db)
                    //   c > 16            -> 4-SG 8.5 KiB 3-TG/Core BM=64 NAX (nax64_3tg)
                    //   At B >= 32: parallel B-TG top-k + 2-level SIMD-prefix-sum bucket builder (0 serial scan!)
                    if (r8_par_bkt_ && B >= 32u) {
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

                        Bkt3WayParR8Params bp{
                            B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, moe_split_thresh_,
                            MID_TILE_OFF, HI_TILE_OFF,
                            (uint32_t)(MimoConfig::MOE_INTER >> 2), (uint32_t)(H >> 2),
                            (uint32_t)(MimoConfig::MOE_INTER >> 5), (uint32_t)(H >> 6),
                            (uint32_t)(MimoConfig::MOE_INTER >> 4), (uint32_t)(H >> 5)
                        };
                        mm_enc_set_pipeline(ctx_, p_bkt_3way_par_r8_);
                        mm_argtable_set_addr(at_, 0, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_ind_3way_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &bp, sizeof(bp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    } else {
                        RouterBkt3WayR7Params rbp{
                            B, MimoConfig::NUM_EXPERTS, MimoConfig::TOP_K, moe_split_thresh_,
                            MID_TILE_OFF, HI_TILE_OFF,
                            (uint32_t)(MimoConfig::MOE_INTER >> 2), (uint32_t)(H >> 2),
                            (uint32_t)(MimoConfig::MOE_INTER >> 5), (uint32_t)(H >> 6),
                            (uint32_t)(MimoConfig::MOE_INTER >> 4), (uint32_t)(H >> 5)
                        };
                        mm_enc_set_pipeline(ctx_, p_router_bkt_3way_r7_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, s_ind_3way_.gpu_addr);
                        mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }

                    // Gate + Up + SiLU wave: lo (GEMV) + mid (nax16_db) + hi (nax64_3tg) concurrently!
                    if (moe_split_thresh_ > 0u) {
                        MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, 32u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_gu_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 0u, 128, 1, 1);
                    }
                    {
                        MoeNax16R6Params gup_mid{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, MID_TILE_OFF};
                        mm_enc_set_pipeline(ctx_, p_moe_nax16_db_gu_r6_);
                        mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                        mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup_mid, sizeof(gup_mid)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 32u, 64, 1, 1);
                    }
                    if (B > 16u) {
                        MoeR7Params gup_hi{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, HI_TILE_OFF};
                        mm_enc_set_pipeline(ctx_, p_moe_nax64_gu_r7_);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup_hi, sizeof(gup_hi)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 64u, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);

                    // Down wave: lo + mid + hi concurrently!
                    if (moe_split_thresh_ > 0u) {
                        MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, 32u};
                        mm_enc_set_pipeline(ctx_, p_moe_ver_down_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp, sizeof(dnp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 16u, 128, 1, 1);
                    }
                    {
                        MoeNax16R6Params dnp_mid{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, MID_TILE_OFF};
                        mm_enc_set_pipeline(ctx_, p_moe_nax16_db_dn_r6_);
                        mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, L.moe.exp_w2_w.gpu_addr);
                        mm_argtable_set_addr(at_, 5, L.moe.exp_w2_s.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_moe_out_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp_mid, sizeof(dnp_mid)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 48u, 64, 1, 1);
                    }
                    if (B > 16u) {
                        MoeR7Params dnp_hi{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, HI_TILE_OFF};
                        mm_enc_set_pipeline(ctx_, p_moe_nax64_dn_r7_);
                        mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &dnp_hi, sizeof(dnp_hi)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg_indirect(ctx_, s_ind_3way_.gpu_addr + 80u, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                } else if (use_nax) {
                    // Tier 2 (c4/c8 verify B=moe_nax_b..32): Hybrid cnt<=3 GEMV + BM=16/32 NAX!
                    uint32_t nt_gu = (uint32_t)((MimoConfig::MOE_INTER >> 6) * 2u);
                    uint32_t nt_dn = (uint32_t)(H >> 6);
                    MoeBucketBuildParams bp{B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, nt_gu, nt_dn, 64u};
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

                    mm_enc_set_pipeline(ctx_, p_moe_pf_gather_x_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_moe_x_sorted_.gpu_addr);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, B * MimoConfig::TOP_K, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, 64u};
                    mm_enc_set_pipeline(ctx_, p_moe_bkt_gu_);
                    mm_argtable_set_addr(at_, 0, s_moe_x_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                    mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 9, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    PairElemParams pp{B * MimoConfig::TOP_K * MimoConfig::MOE_INTER};
                    mm_enc_set_pipeline(ctx_, p_silu_pair_);
                    mm_argtable_set_addr(at_, 0, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_moe_out_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, 64u};
                    mm_enc_set_pipeline(ctx_, p_moe_bkt_down_);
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
                } else {
                    // Tier 1 (c1/c4/c8/c16 verify B=2..31): Exact bit-identical low-register Bucketed MXFP4 Verify!
                    constexpr uint32_t ver_tm = 32u;
                    uint32_t nt_gu = (uint32_t)(MimoConfig::MOE_INTER >> 2);
                    uint32_t nt_dn = (uint32_t)(H >> 2);
                    if (use_fused_rb) {
                        RouterBucketsParams rbp{B, MimoConfig::NUM_EXPERTS, MimoConfig::TOP_K, nt_gu, nt_dn, ver_tm};
                        mm_enc_set_pipeline(ctx_, p_router_buckets_);
                        mm_argtable_set_addr(at_, 0, s_router_logits_.gpu_addr);
                        mm_argtable_set_addr(at_, 1, L.moe.corr_bias.gpu_addr);
                        mm_argtable_set_addr(at_, 2, s_exp_ids_.gpu_addr);
                        mm_argtable_set_addr(at_, 3, s_exp_weights_.gpu_addr);
                        mm_argtable_set_addr(at_, 4, s_bkt_offsets_.gpu_addr);
                        mm_argtable_set_addr(at_, 5, s_bkt_sorted_.gpu_addr);
                        mm_argtable_set_addr(at_, 6, s_bkt_tiles_.gpu_addr);
                        mm_argtable_set_addr(at_, 7, s_ind_gu_.gpu_addr);
                        mm_argtable_set_addr(at_, 8, s_ind_down_.gpu_addr);
                        mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &rbp, sizeof(rbp)));
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    } else {
                        MoeBucketBuildParams bp{B * MimoConfig::TOP_K, MimoConfig::NUM_EXPERTS, nt_gu, nt_dn, ver_tm};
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
                    }

                    MoeBucketNaxParams gup{MimoConfig::TOP_K, MimoConfig::MOE_INTER, H, ver_tm};
                    mm_enc_set_pipeline(ctx_, p_moe_ver_gu_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, s_bkt_offsets_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, s_bkt_sorted_.gpu_addr);
                    mm_argtable_set_addr(at_, 3, s_bkt_tiles_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, L.moe.exp_w1_w.gpu_addr);
                    mm_argtable_set_addr(at_, 5, L.moe.exp_w1_s.gpu_addr);
                    mm_argtable_set_addr(at_, 6, L.moe.exp_w3_w.gpu_addr);
                    mm_argtable_set_addr(at_, 7, L.moe.exp_w3_s.gpu_addr);
                    mm_argtable_set_addr(at_, 8, s_moe_mid_.gpu_addr);
                    mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &gup, sizeof(gup)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg_indirect(ctx_, s_ind_gu_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    MoeBucketNaxParams dnp{MimoConfig::TOP_K, H, MimoConfig::MOE_INTER, ver_tm};
                    mm_enc_set_pipeline(ctx_, p_moe_ver_down_);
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

            // Optional DFlash target hidden state capture at layers {0, 11, 23, 35, 47} (last <= DFLASH_RING rows!)
            if (capture_dflash_h && df_cap_slot < 5 && l == MimoConfig::DFLASH_TARGET_IDS[df_cap_slot]) {
                uint32_t cap_lim = single_slot ? DFLASH_RING : DFLASH_CAP;
                uint32_t cap_off = (B > cap_lim) ? (B - cap_lim) : 0u;
                uint32_t cap_cnt = B - cap_off;
                mm_enc_blit_barrier(ctx_);
                mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + (size_t)cap_off * H * 2,
                                s_df_cap_h_[df_cap_slot].buf, s_df_cap_h_[df_cap_slot].offset,
                                (size_t)cap_cnt * H * 2);
                mm_enc_blit_barrier(ctx_);
                ++df_cap_slot;
            }
        }

        // 3. Final norm + LM head + argmax (+ optional GPU batched T>0 candidate extractor!)
        uint32_t logit_B = (gather_k > 0u) ? gather_k : (compute_all_logits ? B : 1u);
        uint64_t h_src = 0;
        if (gather_k > 0u) {
            GatherRowsParams gp{gather_k, H};
            mm_enc_set_pipeline(ctx_, p_gather_rows_r5_);
            mm_argtable_set_addr(at_, 0, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_gather_idx_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_gather_h_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, gather_k, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            h_src = s_gather_h_.gpu_addr;
        } else {
            h_src = compute_all_logits ? s_hidden_.gpu_addr
                                       : (s_hidden_.gpu_addr + (uint64_t)(B - 1u) * H * 2);
        }
        enc_rms_norm(h_src, weights_.norm_w.gpu_addr, s_norm_.gpu_addr, logit_B, H);
        mm_enc_barrier(ctx_);

        enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr,
                        logit_B, MimoConfig::VOCAB_SIZE, H, 0u);
        mm_enc_barrier(ctx_);

        enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr,
                   s_out_tok2_.gpu_addr, s_out_prob2_.gpu_addr, logit_B);
        if (cand_temp > 0.0f) {
            mm_enc_barrier(ctx_);
            enc_cand_extract(s_logits_.gpu_addr, logit_B, cand_temp);
        }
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

    // Move 37 R6 Batched Multi-Slot DFlash Context Ingestion (reads fc + 5L K/V STRICTLY ONCE across all active slots!)
    void encode_dflash_ingest_batch_r6(const int32_t* slot_ids, uint32_t B_streams) {
        constexpr uint32_t H = MimoConfig::H;
        const auto& DF = weights_.dflash;
        uint32_t* src_rows = static_cast<uint32_t*>(s_df_ing_src_.cpu_ptr);
        uint32_t* dst_slots = static_cast<uint32_t*>(s_df_ing_slot_.cpu_ptr);
        uint32_t* dst_pos = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        uint32_t B_tot = 0u;
        uint32_t n_active_slots = 0u;
        int sole_slot = -1;
        for (uint32_t i = 0; i < B_streams; ++i) {
            int s = slot_ids[i];
            uint32_t cnt = pending_df_cnt_[s];
            if (cnt == 0u) continue;
            if (B_tot + cnt > DFLASH_CAP) {
                // Fallback if total pending exceeds ring scratch (rare, e.g. massive cold batch)
                encode_dflash_ingest(s, pending_df_row_off_[s], cnt, pending_df_pos_[s]);
                pending_df_cnt_[s] = 0u;
                continue;
            }
            ++n_active_slots;
            sole_slot = s;
            uint32_t ro = pending_df_row_off_[s];
            uint32_t p0 = pending_df_pos_[s];
            for (uint32_t j = 0; j < cnt; ++j) {
                src_rows[B_tot]  = ro + j;
                dst_slots[B_tot] = (uint32_t)s;
                dst_pos[B_tot]   = p0 + j;
                ++B_tot;
            }
            pending_df_cnt_[s] = 0u;
        }
        if (B_tot == 0u) return;
        if (n_active_slots == 1u && sole_slot >= 0) {
            // Single slot pending: use direct contiguous path
            encode_dflash_ingest(sole_slot, src_rows[0], B_tot, dst_pos[0]);
            return;
        }

        // 1. Batched concat5 across all pending rows [B_tot, 20480]
        {
            DFlashConcatBatchR6Params cp{B_tot, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_batch_r6_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_ing_src_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        // 2. ONE fc + hidden_norm across ALL slots!
        if (B_tot <= 32u) {
            enc_q8_linear(s_df_concat_.gpu_addr, DF.fc_q8, 0, s_df_ctx_proj_.gpu_addr, B_tot, 1u);
        } else {
            enc_bf16_linear(s_df_concat_.gpu_addr, DF.fc.gpu_addr, 0, s_df_ctx_proj_.gpu_addr, B_tot, H, 5u * H, 1u);
        }
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, B_tot, H);
        mm_enc_barrier(ctx_);

        // 3. ONE K_proj & V_proj per DFlash layer, scattering directly into each slot's ring KV cache!
        DFlashIngestBatchR6Params ip{
            B_tot, MimoConfig::DFLASH_KV_HEADS, DFLASH_RING, df_kv_stride_,
            MimoConfig::RMS_EPS, MimoConfig::DFLASH_ROPE_THETA, MimoConfig::DFLASH_V_SCALE
        };
        uint64_t ip_addr = mm_push_constants(ctx_, &ip, sizeof(ip));
        for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
            const auto& DL = DF.layers[i];
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                mm_enc_set_pipeline(ctx_, p_df_qk_ingest_batch_r6_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_slot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 4, df_k_ring_[i].gpu_addr);
                mm_argtable_set_addr(at_, 5, ip_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q8_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
            {
                mm_enc_set_pipeline(ctx_, p_df_v_ingest_batch_r6_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_ing_slot_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_ing_pos_.gpu_addr);
                mm_argtable_set_addr(at_, 3, df_v_ring_[i].gpu_addr);
                mm_argtable_set_addr(at_, 4, ip_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, MimoConfig::DFLASH_KV_HEADS, B_tot, 1, 128, 1, 1);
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

    void dflash_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos, float cand_temp = 0.0f) {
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
                mm_enc_dispatch_tg(ctx_, 64u, 1u, 1, 256, 1, 1);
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

        enc_argmax(s_df_logits_.gpu_addr, s_df_out_tok_.gpu_addr, s_df_margin_.gpu_addr,
                   s_df_out_tok2_.gpu_addr, s_df_prob2_.gpu_addr, K);
        if (cand_temp > 0.0f) {
            mm_enc_barrier(ctx_);
            enc_cand_extract(s_df_logits_.gpu_addr, K, cand_temp);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void sync_full_kv_table_slot(int slot) {
        if (slot < 0 || slot >= (int)MAX_SLOTS || !s_full_kv_tbl_.cpu_ptr) return;
        auto* tbls = static_cast<FullKvLayerTable*>(s_full_kv_tbl_.cpu_ptr);
        for (int fi = 0; fi < 9; ++fi) {
            tbls[fi].k_ptrs[slot] = slot_full_k_[slot][fi].gpu_addr;
            tbls[fi].v_ptrs[slot] = slot_full_v_[slot][fi].gpu_addr;
            tbls[fi].caps[slot]   = slot_full_cap_[slot];
        }
    }

    // ========================================================================
    // Lazy GPU-Resident Prefix Cache Save / Restore (Tight per-snap sizing!)
    // ========================================================================
    void alloc_prefix_slot_gpu(PrefixSnapshot& snap, uint32_t need_len) {
        const uint32_t cap = std::min(MAX_PREFIX_SNAP_LEN, (need_len + 255u) & ~255u);
        if (snap.gpu_allocated && snap.full_cap >= cap && (snap.full_cap <= cap * 2u || snap.full_cap <= 32768u)) {
            return;
        }
        snap.arena.reset();
        snap.gpu_allocated = false;
        snap.full_cap = cap;

        const size_t fk_bytes = (size_t)MimoConfig::FULL_KV_HEADS * cap * MimoConfig::HEAD_DIM * 2ull;
        const size_t fv_bytes = (size_t)MimoConfig::FULL_KV_HEADS * cap * MimoConfig::V_HEAD_DIM * 2ull;
        const size_t sk_bytes = 256ull * MimoConfig::SWA_KV_HEADS * MimoConfig::HEAD_DIM * 2ull;
        const size_t sv_bytes = 256ull * MimoConfig::SWA_KV_HEADS * MimoConfig::V_HEAD_DIM * 2ull;
        const size_t df_bytes = weights_.dflash.loaded ? ((size_t)df_kv_stride_ * 2ull) : 0ull;
        const size_t est = 9ull * (fk_bytes + fv_bytes) + 39ull * (sk_bytes + sv_bytes) +
                           (size_t)MimoConfig::DFLASH_LAYERS * 2ull * df_bytes;
        const size_t slab_bytes = std::min<size_t>(std::max<size_t>(est, 64ull << 20), 1ull << 30);
        snap.arena = std::make_unique<MetalArena>(ctx_, slab_bytes, est, false, false);

        for (int i = 0; i < 9; ++i) {
            snap.full_k[i] = snap.arena->alloc(fk_bytes);
            snap.full_v[i] = snap.arena->alloc(fv_bytes);
        }
        for (int i = 0; i < 39; ++i) {
            snap.swa_k[i] = snap.arena->alloc(sk_bytes);
            snap.swa_v[i] = snap.arena->alloc(sv_bytes);
        }
        if (weights_.dflash.loaded) {
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                snap.df_k[i] = snap.arena->alloc(df_bytes);
                snap.df_v[i] = snap.arena->alloc(df_bytes);
            }
        }
        mm_residency_commit(ctx_);
        snap.gpu_allocated = true;
    }

    void save_prefix_snapshot(int slot) {
        if (slot_is_multimodal_[slot]) return;
        uint32_t len = slot_seq_len_[slot];
        if (len < 256u || len > MAX_PREFIX_SNAP_LEN || len > slot_full_cap_[slot]) return;
        // Deduplicate
        for (auto& s : prefix_cache_) {
            if (s.len == len && s.tokens == slot_tokens_[slot]) {
                s.lru_tick = ++prefix_lru_;
                return;
            }
        }
        PrefixSnapshot* target = nullptr;
        constexpr size_t MAX_PREFIX_SNAPS = 3;
        if (prefix_cache_.size() >= MAX_PREFIX_SNAPS) {
            target = &(*std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                         [](const PrefixSnapshot& a, const PrefixSnapshot& b) { return a.lru_tick < b.lru_tick; }));
        } else {
            prefix_cache_.emplace_back();
            target = &prefix_cache_.back();
        }
        alloc_prefix_slot_gpu(*target, len);
        PrefixSnapshot& snap = *target;
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.swa_len = std::min(len, 256u);
        snap.df_len = (weights_.dflash.loaded && slot_df_len_[slot] == len) ? std::min(len, DFLASH_RING) : 0u;
        snap.first_argmax = (len == slot_prompt_len_[slot]) ? slot_first_argmax_[slot] : -1;
        snap.lru_tick = ++prefix_lru_;

        size_t fk_head_b   = (size_t)len * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_head_b   = (size_t)len * MimoConfig::V_HEAD_DIM * 2ull;
        size_t fk_slot_hb  = (size_t)slot_full_cap_[slot] * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_slot_hb  = (size_t)slot_full_cap_[slot] * MimoConfig::V_HEAD_DIM * 2ull;
        size_t fk_snap_hb  = (size_t)snap.full_cap * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_snap_hb  = (size_t)snap.full_cap * MimoConfig::V_HEAD_DIM * 2ull;
        size_t sk_tok_b    = (size_t)MimoConfig::HEAD_DIM * 2ull;
        size_t sv_tok_b    = (size_t)MimoConfig::V_HEAD_DIM * 2ull;
        size_t sk_cap_b    = (size_t)SWA_RING * sk_tok_b;
        size_t sv_cap_b    = (size_t)SWA_RING * sv_tok_b;
        size_t sk_sn_hb    = 256ull * sk_tok_b;
        size_t sv_sn_hb    = 256ull * sv_tok_b;
        uint32_t swa_base  = len - snap.swa_len;
        uint32_t rp0 = swa_base & (SWA_RING - 1u);
        uint32_t c0 = std::min(snap.swa_len, SWA_RING - rp0);
        uint32_t c1 = snap.swa_len - c0;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int i = 0; i < 9; ++i) {
            size_t slot_ko = slot_full_k_[slot][i].offset;
            size_t slot_vo = slot_full_v_[slot][i].offset;
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, slot_full_k_[slot][i].buf, slot_ko + (size_t)h * fk_slot_hb,
                                snap.full_k[i].buf, snap.full_k[i].offset + (size_t)h * fk_snap_hb, fk_head_b);
                mm_enc_copy_buf(ctx_, slot_full_v_[slot][i].buf, slot_vo + (size_t)h * fv_slot_hb,
                                snap.full_v[i].buf, snap.full_v[i].offset + (size_t)h * fv_snap_hb, fv_head_b);
            }
        }
        for (int i = 0; i < 39; ++i) {
            size_t slot_ko = kv_swa_k_[i].offset + (size_t)slot * swa_k_stride_ * 2ull;
            size_t slot_vo = kv_swa_v_[i].offset + (size_t)slot * swa_v_stride_ * 2ull;
            for (uint32_t h = 0; h < MimoConfig::SWA_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)rp0 * sk_tok_b,
                                snap.swa_k[i].buf, snap.swa_k[i].offset + (size_t)h * sk_sn_hb, (size_t)c0 * sk_tok_b);
                mm_enc_copy_buf(ctx_, kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)rp0 * sv_tok_b,
                                snap.swa_v[i].buf, snap.swa_v[i].offset + (size_t)h * sv_sn_hb, (size_t)c0 * sv_tok_b);
                if (c1 > 0u) {
                    mm_enc_copy_buf(ctx_, kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b,
                                    snap.swa_k[i].buf, snap.swa_k[i].offset + (size_t)h * sk_sn_hb + (size_t)c0 * sk_tok_b, (size_t)c1 * sk_tok_b);
                    mm_enc_copy_buf(ctx_, kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b,
                                    snap.swa_v[i].buf, snap.swa_v[i].offset + (size_t)h * sv_sn_hb + (size_t)c0 * sv_tok_b, (size_t)c1 * sv_tok_b);
                }
            }
        }
        if (snap.df_len > 0u) {
            size_t df_bytes = (size_t)df_kv_stride_ * 2ull;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                size_t slot_o = (size_t)slot * df_bytes;
                mm_enc_copy_buf(ctx_, df_k_ring_[i].buf, df_k_ring_[i].offset + slot_o,
                                snap.df_k[i].buf, snap.df_k[i].offset, df_bytes);
                mm_enc_copy_buf(ctx_, df_v_ring_[i].buf, df_v_ring_[i].offset + slot_o,
                                snap.df_v[i].buf, snap.df_v[i].offset, df_bytes);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t restore_len) {
        size_t fk_cp_b    = (size_t)restore_len * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_cp_b    = (size_t)restore_len * MimoConfig::V_HEAD_DIM * 2ull;
        size_t fk_slot_hb = (size_t)slot_full_cap_[slot] * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_slot_hb = (size_t)slot_full_cap_[slot] * MimoConfig::V_HEAD_DIM * 2ull;
        size_t fk_snap_hb = (size_t)snap.full_cap * MimoConfig::HEAD_DIM * 2ull;
        size_t fv_snap_hb = (size_t)snap.full_cap * MimoConfig::V_HEAD_DIM * 2ull;
        size_t sk_tok_b   = (size_t)MimoConfig::HEAD_DIM * 2ull;
        size_t sv_tok_b   = (size_t)MimoConfig::V_HEAD_DIM * 2ull;
        size_t sk_cap_b   = (size_t)SWA_RING * sk_tok_b;
        size_t sv_cap_b   = (size_t)SWA_RING * sv_tok_b;
        size_t sk_sn_hb   = 256ull * sk_tok_b;
        size_t sv_sn_hb   = 256ull * sv_tok_b;
        uint32_t swa_base = snap.len - snap.swa_len;
        uint32_t swa_rc = (restore_len > swa_base) ? std::min(snap.swa_len, restore_len - swa_base) : 0u;
        uint32_t rp0 = swa_base & (SWA_RING - 1u);
        uint32_t c0 = std::min(swa_rc, SWA_RING - rp0);
        uint32_t c1 = swa_rc - c0;

        for (int i = 0; i < 9; ++i) {
            size_t slot_ko = slot_full_k_[slot][i].offset;
            size_t slot_vo = slot_full_v_[slot][i].offset;
            for (uint32_t h = 0; h < MimoConfig::FULL_KV_HEADS; ++h) {
                mm_enc_copy_buf(ctx_, snap.full_k[i].buf, snap.full_k[i].offset + (size_t)h * fk_snap_hb,
                                slot_full_k_[slot][i].buf, slot_ko + (size_t)h * fk_slot_hb, fk_cp_b);
                mm_enc_copy_buf(ctx_, snap.full_v[i].buf, snap.full_v[i].offset + (size_t)h * fv_snap_hb,
                                slot_full_v_[slot][i].buf, slot_vo + (size_t)h * fv_slot_hb, fv_cp_b);
            }
        }
        if (swa_rc > 0u) {
            for (int i = 0; i < 39; ++i) {
                size_t slot_ko = kv_swa_k_[i].offset + (size_t)slot * swa_k_stride_ * 2ull;
                size_t slot_vo = kv_swa_v_[i].offset + (size_t)slot * swa_v_stride_ * 2ull;
                for (uint32_t h = 0; h < MimoConfig::SWA_KV_HEADS; ++h) {
                    mm_enc_copy_buf(ctx_, snap.swa_k[i].buf, snap.swa_k[i].offset + (size_t)h * sk_sn_hb,
                                    kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b + (size_t)rp0 * sk_tok_b, (size_t)c0 * sk_tok_b);
                    mm_enc_copy_buf(ctx_, snap.swa_v[i].buf, snap.swa_v[i].offset + (size_t)h * sv_sn_hb,
                                    kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b + (size_t)rp0 * sv_tok_b, (size_t)c0 * sv_tok_b);
                    if (c1 > 0u) {
                        mm_enc_copy_buf(ctx_, snap.swa_k[i].buf, snap.swa_k[i].offset + (size_t)h * sk_sn_hb + (size_t)c0 * sk_tok_b,
                                        kv_swa_k_[i].buf, slot_ko + (size_t)h * sk_cap_b, (size_t)c1 * sk_tok_b);
                        mm_enc_copy_buf(ctx_, snap.swa_v[i].buf, snap.swa_v[i].offset + (size_t)h * sv_sn_hb + (size_t)c0 * sv_tok_b,
                                        kv_swa_v_[i].buf, slot_vo + (size_t)h * sv_cap_b, (size_t)c1 * sv_tok_b);
                    }
                }
            }
        }
        if (weights_.dflash.loaded && snap.df_len > 0u) {
            size_t df_bytes = (size_t)df_kv_stride_ * 2ull;
            for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                size_t slot_o = (size_t)slot * df_bytes;
                mm_enc_copy_buf(ctx_, snap.df_k[i].buf, snap.df_k[i].offset,
                                df_k_ring_[i].buf, df_k_ring_[i].offset + slot_o, df_bytes);
                mm_enc_copy_buf(ctx_, snap.df_v[i].buf, snap.df_v[i].offset,
                                df_v_ring_[i].buf, df_v_ring_[i].offset + slot_o, df_bytes);
            }
        }
    }

    void restore_prefix_snapshot(int slot, const PrefixSnapshot& snap, uint32_t restore_len) {
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_restore_prefix_snapshot(slot, snap, restore_len);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    std::unique_ptr<MetalArena> full_kv_arena_[MAX_SLOTS];
    uint64_t prefix_lru_ = 0;
    MimoWeights weights_;

    uint32_t max_ctx_ = DEFAULT_MAX_CTX;
    uint32_t num_slots_ = MAX_SLOTS;
    size_t full_kv_budget_bytes_ = 160ull << 30;
    uint32_t swa_k_stride_ = 0, swa_v_stride_ = 0;
    uint32_t df_kv_stride_ = 0;
    int full_idx_[MimoConfig::NUM_LAYERS] = {};
    int swa_idx_[MimoConfig::NUM_LAYERS] = {};

    uint32_t slot_full_cap_[MAX_SLOTS] = {};
    bool slot_is_multimodal_[MAX_SLOTS] = {};
    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_prompt_len_[MAX_SLOTS] = {};
    int32_t  slot_first_argmax_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    std::vector<int32_t> last_slot_tokens_[MAX_SLOTS];
    uint32_t last_slot_len_[MAX_SLOTS] = {};
    uint32_t last_slot_df_len_[MAX_SLOTS] = {};
    uint32_t last_slot_prompt_len_[MAX_SLOTS] = {};
    int32_t  last_slot_first_argmax_[MAX_SLOTS] = {};
    bool pending_snap_slot_[MAX_SLOTS] = {};
    std::vector<PrefixSnapshot> prefix_cache_;

    void init_pruner_state() {
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 7; ++i) {
                cal_num_[m][i] = 3.6f; // prior ~0.90
                cal_den_[m][i] = 4.0f;
            }
            cal_tree_num_[m] = 1.65f; // conservative prior ~0.55 for branch 2
            cal_tree_den_[m] = 3.0f;
        }
        ema_prop_c1_ms_ = 2.45;
        ema_prop_c1_cnt_ = 0u;
        const double seed_c1[9] = {0.0, 19.0, 21.5, 23.2, 24.6, 26.6, 28.5, 30.6, 32.6};
        for (int b = 0; b <= 8; ++b) { ema_ver_c1_ms_[b] = seed_c1[b]; ema_ver_c1_cnt_[b] = 0u; }
        for (int s = 0; s <= (int)MAX_SLOTS; ++s) {
            ema_prop_batch_ms_[s] = 2.8 + 0.12 * s;
            ema_prop_batch_cnt_[s] = 0u;
            for (int m = 0; m <= (int)MAX_VERIFY_B; ++m) {
                // Proven R7/R8 3-Way Concurrent Wave MoE model (optimal acceptance across c4..c64!)
                double uniq_e = 256.0 * (1.0 - std::pow(248.0 / 256.0, 0.72 * (double)m));
                ema_ver_batch_ms_[s][m] = (m >= 12) ? (18.0 + 0.34 * uniq_e + 0.22 * (double)m)
                                                    : (13.5 + 0.68 * uniq_e);
                ema_ver_batch_cnt_[s][m] = 0u;
            }
        }
    }

    void update_ver_c1_ema(uint32_t B, double ms) {
        if (B < 1u || B > 8u) return;
        ms = std::clamp(ms, 5.0, 120.0);
        // Cold-spike-proof guard: ignore transient OS/thermal spikes (>1.85x steady EMA)!
        if (ema_ver_c1_cnt_[B] >= 2u && ms > ema_ver_c1_ms_[B] * 1.85) return;
        ema_ver_c1_ms_[B] = 0.85 * ema_ver_c1_ms_[B] + 0.15 * ms;
        if (ema_ver_c1_cnt_[B] < 1000u) ++ema_ver_c1_cnt_[B];
        for (uint32_t b = B + 1u; b <= 8u; ++b) {
            if (ema_ver_c1_ms_[b] < ema_ver_c1_ms_[b - 1u] + 0.4) ema_ver_c1_ms_[b] = ema_ver_c1_ms_[b - 1u] + 0.4;
        }
        for (uint32_t b = B; b > 1u; --b) {
            if (ema_ver_c1_ms_[b - 1u] > ema_ver_c1_ms_[b] - 0.4) ema_ver_c1_ms_[b - 1u] = ema_ver_c1_ms_[b] - 0.4;
        }
    }

    void update_ver_batch_ema(uint32_t B_streams, uint32_t M, double ms) {
        if (B_streams < 2u || B_streams > MAX_SLOTS || M < B_streams || M > MAX_VERIFY_B) return;
        ms = std::clamp(ms, 8.0, 420.0);
        if (ema_ver_batch_cnt_[B_streams][M] >= 2u && ms > ema_ver_batch_ms_[B_streams][M] * 1.85) return;
        double old = ema_ver_batch_ms_[B_streams][M];
        double nw  = 0.80 * old + 0.20 * ms;
        double delta = nw - old;
        ema_ver_batch_ms_[B_streams][M] = nw;
        if (ema_ver_batch_cnt_[B_streams][M] < 1000u) ++ema_ver_batch_cnt_[B_streams][M];
        // Two-Regime smooth propagation: M < 12 (ver_r3 GEMV) vs M >= 12 (3-Way Concurrent Wave MoE)!
        uint32_t split_m = (moe_split_thresh_ < 999u) ? 12u : moe_nax_b_;
        uint32_t lo = (M < split_m) ? B_streams : std::max(B_streams, split_m);
        uint32_t hi = (M < split_m) ? std::min(split_m - 1u, MAX_VERIFY_B) : MAX_VERIFY_B;
        for (uint32_t m = lo; m <= hi; ++m) {
            if (m != M) ema_ver_batch_ms_[B_streams][m] = std::clamp(ema_ver_batch_ms_[B_streams][m] + 0.35 * delta, 8.0, 420.0);
        }
        const double min_slope = (B_streams >= 48u) ? 0.15 : 0.35;
        for (uint32_t m = M + 1u; m <= MAX_VERIFY_B; ++m) {
            if (ema_ver_batch_ms_[B_streams][m] < ema_ver_batch_ms_[B_streams][m - 1u] + min_slope)
                ema_ver_batch_ms_[B_streams][m] = ema_ver_batch_ms_[B_streams][m - 1u] + min_slope;
        }
        for (uint32_t m = M; m > B_streams; --m) {
            if (ema_ver_batch_ms_[B_streams][m - 1u] > ema_ver_batch_ms_[B_streams][m] - min_slope)
                ema_ver_batch_ms_[B_streams][m - 1u] = ema_ver_batch_ms_[B_streams][m] - min_slope;
        }
    }

    bool dflash_enabled_ = true;
    bool bayes_pruner_ = true;
    bool df_use_nax_c1_ = false;
    uint32_t moe_nax_b_ = 32u;
    uint32_t moe_split_thresh_ = 1u; // Move 37 R6: B>=16 c<=1 zero-barrier GEMV, c>=2 nax16_db (999=R5 baseline)
    bool use_batch_df_ingest_r6_ = true;
    bool fused_rb_ = true;
    bool pld_enabled_ = true;
    bool r8_par_bkt_ = true;
    bool r8_gqa_grouped_ = true;
    uint32_t pld_cooldown_[MAX_SLOTS] = {};
    uint32_t pld_streak_[MAX_SLOTS] = {};
    uint32_t tree_br_ = 2u;
    float dflash_tau_ = 0.65f;
    uint32_t batch_k_ = 0u; // 0 = Bayes-Optimal Marginal-Cost R* Pruner!
    uint32_t batch_max_m_ = 24u;
    bool batch_max_m_fixed_ = false;
    DFlashStats df_stats_;
    float cal_num_[2][7] = {};
    float cal_den_[2][7] = {};
    float cal_tree_num_[2] = {};
    float cal_tree_den_[2] = {};
    double ema_prop_c1_ms_ = 2.45;
    uint32_t ema_prop_c1_cnt_ = 0u;
    double ema_ver_c1_ms_[9] = {};
    uint32_t ema_ver_c1_cnt_[9] = {};
    double ema_prop_batch_ms_[MAX_SLOTS + 1] = {};
    uint32_t ema_prop_batch_cnt_[MAX_SLOTS + 1] = {};
    double ema_ver_batch_ms_[MAX_SLOTS + 1][MAX_VERIFY_B + 1] = {};
    uint32_t ema_ver_batch_cnt_[MAX_SLOTS + 1][MAX_VERIFY_B + 1] = {};

    // Pipelines
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_vec_add_ = nullptr;
    MMPipeline* p_fp8_b1_ = nullptr;
    MMPipeline* p_fp8_gu_b1_ = nullptr;
    MMPipeline* p_fp8_mb_ = nullptr;
    MMPipeline* p_fp8_mb_hi_ = nullptr;
    MMPipeline* p_fp8_gu_mb_ = nullptr;
    MMPipeline* p_bf16_b1_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_mb_hi_ = nullptr;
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
    MMPipeline* p_router_buckets_ = nullptr;
    MMPipeline* p_moe_pf_gather_x_ = nullptr;
    MMPipeline* p_moe_bkt_gu_ = nullptr;
    MMPipeline* p_moe_bkt_down_ = nullptr;
    MMPipeline* p_moe_ver_gu_ = nullptr;
    MMPipeline* p_moe_ver_down_ = nullptr;
    MMPipeline* p_gqa_prefill_ = nullptr;
    MMPipeline* p_gqa_prefill_full_ = nullptr;
    MMPipeline* p_gqa_prefill_full_skv_ = nullptr;
    MMPipeline* p_gqa_prefill_full_skv_red_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_v_prep_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_gather_draft_ = nullptr;
    MMPipeline* p_moe_bkt128_r4_ = nullptr;
    MMPipeline* p_moe_up_seg128_r4_ = nullptr;
    MMPipeline* p_moe_dn_seg128_r4_ = nullptr;
    MMPipeline* p_fp8_seg128_r4_ = nullptr;
    MMPipeline* p_fp8_sk_m16_r4_ = nullptr;
    MMPipeline* p_fp8_sk_m32_r4_ = nullptr;
    MMPipeline* p_bf16_sk_m16_r4_ = nullptr;
    MMPipeline* p_bf16_sk_m32_r4_ = nullptr;
    MMPipeline* p_sk_reduce_r4_ = nullptr;
    MMPipeline* p_moe_ver_gu_r4_ = nullptr;
    MMPipeline* p_moe_ver_down_r4_ = nullptr;
    MMPipeline* p_gqa_prefill_full_r4_ = nullptr;
    MMPipeline* p_cand_max_r4_ = nullptr;
    MMPipeline* p_cand_filter_r4_ = nullptr;
    MMPipeline* p_gqa_full_bk128_r5_ = nullptr;
    MMPipeline* p_gqa_full_skv_bk128_r5_ = nullptr;
    MMPipeline* p_gqa_swa_direct_r5_ = nullptr;
    MMPipeline* p_gather_rows_r5_ = nullptr;
    MMPipeline* p_router_bkt_split_r6_ = nullptr;
    MMPipeline* p_moe_nax16_db_gu_r6_ = nullptr;
    MMPipeline* p_moe_nax16_db_dn_r6_ = nullptr;
    MMPipeline* p_df_concat5_batch_r6_ = nullptr;
    MMPipeline* p_df_qk_ingest_batch_r6_ = nullptr;
    MMPipeline* p_df_v_ingest_batch_r6_ = nullptr;
    MMPipeline* p_q4_nax_bm64_r6_ = nullptr;
    MMPipeline* p_q4_gu_nax_bm64_r6_ = nullptr;
    MMPipeline* p_q8_nax_bm64_r6_ = nullptr;
    MMPipeline* p_q4_b16_db_r7_ = nullptr;
    MMPipeline* p_q4_gu_b16_db_r7_ = nullptr;
    MMPipeline* p_q4_3tg_r7_ = nullptr;
    MMPipeline* p_q4_gu_3tg_r7_ = nullptr;
    MMPipeline* p_router_bkt_3way_r7_ = nullptr;
    MMPipeline* p_moe_nax64_gu_r7_ = nullptr;
    MMPipeline* p_moe_nax64_dn_r7_ = nullptr;
    MMPipeline* p_bkt_3way_par_r8_ = nullptr;
    MMPipeline* p_bkt128_par_r8_ = nullptr;
    MMPipeline* p_gqa_decode_grouped_r8_ = nullptr;

    // KV caches & scratch slices
    Slice slot_full_k_[MAX_SLOTS][9], slot_full_v_[MAX_SLOTS][9];
    Slice s_full_kv_tbl_;
    Slice kv_swa_k_[39], kv_swa_v_[39];
    Slice df_k_ring_[MimoConfig::DFLASH_LAYERS], df_v_ring_[MimoConfig::DFLASH_LAYERS];

    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_, s_gather_idx_, s_gather_h_;
    Slice s_hidden_, s_norm_, s_pool_a_, s_qkv_, s_q_rot_, s_attn_out_, s_skv_scratch_, s_sk_partial_;
    Slice s_dense_g_, s_dense_u_, s_moe_x_sorted_;
    Slice s_router_logits_, s_exp_ids_, s_exp_weights_, s_moe_mid_, s_moe_out_;
    Slice s_bkt_offsets_, s_bkt_sorted_, s_bkt_tiles_, s_ind_gu_, s_ind_down_, s_ind_hi_gu_, s_ind_hi_dn_, s_ind_3way_;
    Slice s_logits_, s_part_val_, s_part_idx_, s_part_val2_, s_part_idx2_, s_part_sum_;
    Slice s_out_tok_, s_out_margin_, s_out_tok2_, s_out_prob2_;
    Slice s_cand_max_, s_cand_cnt_, s_cand_ids_, s_cand_vals_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_h_, s_df_norm_, s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_v_sc_;
    Slice s_df_aout_, s_df_mlp_, s_df_logits_, s_df_out_tok_, s_df_margin_, s_df_out_tok2_, s_df_prob2_;
    Slice s_df_b_slots_, s_df_b_ctxs_, s_df_b_qpos_;
    Slice s_df_ing_src_, s_df_ing_slot_, s_df_ing_pos_;
};

} // namespace mimo
