#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include "arena.hpp"
#include "safetensors.hpp"

namespace mimo {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

struct MimoConfig {
    static constexpr int VOCAB_SIZE = 152576;
    static constexpr int H = 4096;
    static constexpr int DENSE_I = 16384;
    static constexpr int NUM_LAYERS = 48;
    static constexpr float RMS_EPS = 1e-6f;

    // Attention
    static constexpr int Q_HEADS = 64;
    static constexpr int FULL_KV_HEADS = 4;
    static constexpr int SWA_KV_HEADS = 8;
    static constexpr int HEAD_DIM = 192;
    static constexpr int V_HEAD_DIM = 128;
    static constexpr int ROPE_DIM = 64; // int(192 * 0.334)
    static constexpr int SWA_WINDOW = 128;
    static constexpr float FULL_ROPE_THETA = 10000000.0f;
    static constexpr float SWA_ROPE_THETA = 10000.0f;
    static constexpr float V_SCALE = 0.707f;

    static constexpr int Q_DIM = Q_HEADS * HEAD_DIM;            // 12288
    static constexpr int FULL_K_DIM = FULL_KV_HEADS * HEAD_DIM; // 768
    static constexpr int FULL_V_DIM = FULL_KV_HEADS * V_HEAD_DIM; // 512
    static constexpr int FULL_QKV_DIM = Q_DIM + FULL_K_DIM + FULL_V_DIM; // 13568
    static constexpr int SWA_K_DIM = SWA_KV_HEADS * HEAD_DIM;   // 1536
    static constexpr int SWA_V_DIM = SWA_KV_HEADS * V_HEAD_DIM; // 1024
    static constexpr int SWA_QKV_DIM = Q_DIM + SWA_K_DIM + SWA_V_DIM; // 14848
    static constexpr int O_IN_DIM = Q_HEADS * V_HEAD_DIM;       // 8192

    // MoE (layers 1..47)
    static constexpr int NUM_EXPERTS = 256;
    static constexpr int TOP_K = 8;
    static constexpr int MOE_INTER = 2048;

    // DFlash (5 layers, block_size = 8)
    static constexpr int DFLASH_LAYERS = 5;
    static constexpr int DFLASH_BLOCK = 8;
    static constexpr int DFLASH_Q_HEADS = 64;
    static constexpr int DFLASH_KV_HEADS = 8;
    static constexpr int DFLASH_HEAD_DIM = 128;
    static constexpr int DFLASH_ROPE_DIM = 64;
    static constexpr int DFLASH_WINDOW = 1024;
    static constexpr float DFLASH_ROPE_THETA = 10000.0f;
    static constexpr float DFLASH_V_SCALE = 0.612f;
    static constexpr int DFLASH_TARGET_IDS[5] = {0, 11, 23, 35, 47};

    // MTP (3 layers)
    static constexpr int MTP_LAYERS = 3;

    static constexpr bool is_swa_layer(int l) {
        // Full layers: 0, 5, 11, 17, 23, 29, 35, 41, 47
        return !(l == 0 || (l >= 5 && (l - 5) % 6 == 0));
    }
    static constexpr bool is_moe_layer(int l) {
        return l >= 1;
    }
};

struct Fp8Linear {
    Slice w; // [N, K] uint8 E4M3FN
    Slice s; // [N >> scale_shift, K >> 7] F32
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t scale_shift = 7; // 7 = 128-row blocks, 6 = 64-row blocks (exact for TP=4 Full QKV!)
    uint32_t n_kb() const { return (K + 127u) >> 7; }
};

struct DenseMlpWeights {
    Fp8Linear gate; // [16384, 4096]
    Fp8Linear up;   // [16384, 4096]
    Fp8Linear down; // [4096, 16384]
};

struct MoeWeights {
    Slice gate_w;    // [256, 4096] BF16
    Slice corr_bias; // [256] F32
    // 256 routed MXFP4 experts packed contiguously
    // gate/up: [256, 2048, 2048] U8 weights, [256, 2048, 128] U8 scales
    // down:    [256, 4096, 1024] U8 weights, [256, 4096, 64]  U8 scales
    Slice exp_w1_w, exp_w1_s;
    Slice exp_w3_w, exp_w3_s;
    Slice exp_w2_w, exp_w2_s;
};

struct LayerWeights {
    bool is_swa = false;
    bool is_moe = false;
    Slice attn_norm;    // [4096] BF16
    Slice ffn_norm;     // [4096] BF16
    Fp8Linear qkv_proj; // Full: [13568, 4096] (scale_shift=6), SWA: [14848, 4096] (scale_shift=7)
    Slice o_proj;       // [4096, 8192] BF16
    Slice attn_sink;    // [64] F32 (valid iff is_swa)
    DenseMlpWeights dense_mlp;
    MoeWeights moe;
};

struct Q8Linear {
    Slice w; // Q8_0: [N, K] int8_t signed [-127..127]; Q4_0: [N, K/2] uint8_t packed nibbles (q+8)
    Slice s; // [N, K/32] uint16 IEEE FP16 scales
    uint32_t N = 0;
    uint32_t K = 0;
    bool is_q4 = false;
};

#include <arm_neon.h>

static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

static inline void quantize_bf16_to_q4_0_rows(
    const uint16_t* src_bf16, uint8_t* dst_w, uint16_t* dst_s,
    size_t row_start, size_t row_end, size_t K
) {
    const size_t kg = K >> 5;
    const size_t kb = K >> 1;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const int32x4_t vmin_q = vdupq_n_s32(-8);
    const int32x4_t vmax_q = vdupq_n_s32(7);
    const int32x4_t voff_q = vdupq_n_s32(8);
    for (size_t r = row_start; r < row_end; ++r) {
        const uint16_t* row = src_bf16 + r * K;
        uint8_t* wp = dst_w + r * kb;
        uint16_t* sp = dst_s + r * kg;
        for (size_t g = 0; g < kg; ++g) {
            const uint16_t* blk = row + g * 32;
            float32x4_t v[8];
            float32x4_t vmax = vzero, vmin = vzero;
            for (int j = 0; j < 8; ++j) {
                v[j] = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(blk + j * 4), 16));
                vmax = vmaxq_f32(vmax, v[j]);
                vmin = vminq_f32(vmin, v[j]);
            }
            const float max_pos = vmaxvq_f32(vmax);
            const float min_neg = vminvq_f32(vmin);
            const float sc = std::max(max_pos / 7.0f, -min_neg / 8.0f);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[g] = f32_to_fp16(sc);
            const float32x4_t vinv = vdupq_n_f32(inv_sc);
            uint8_t* wblk = wp + g * 16;
            // Split-nibble SIMD layout per 8 elements: bytes[0..3] lo=elems 0..3, hi=elems 4..7 (bit-exact!)
            for (int s = 0; s < 4; ++s) {
                int32x4_t q0 = vaddq_s32(vmaxq_s32(vmin_q, vminq_s32(vmax_q, vcvtnq_s32_f32(vmulq_f32(v[s * 2 + 0], vinv)))), voff_q);
                int32x4_t q1 = vaddq_s32(vmaxq_s32(vmin_q, vminq_s32(vmax_q, vcvtnq_s32_f32(vmulq_f32(v[s * 2 + 1], vinv)))), voff_q);
                uint32x4_t pk = vorrq_u32(vreinterpretq_u32_s32(q0), vshlq_n_u32(vreinterpretq_u32_s32(q1), 4));
                wblk[s * 4 + 0] = (uint8_t)vgetq_lane_u32(pk, 0);
                wblk[s * 4 + 1] = (uint8_t)vgetq_lane_u32(pk, 1);
                wblk[s * 4 + 2] = (uint8_t)vgetq_lane_u32(pk, 2);
                wblk[s * 4 + 3] = (uint8_t)vgetq_lane_u32(pk, 3);
            }
        }
    }
}

static inline void quantize_bf16_to_q8_0_rows(
    const uint16_t* src_bf16, int8_t* dst_w, uint16_t* dst_s,
    size_t row_start, size_t row_end, size_t K
) {
    const size_t kg = K >> 5;
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const int32x4_t vmin_q = vdupq_n_s32(-127);
    const int32x4_t vmax_q = vdupq_n_s32(127);
    for (size_t r = row_start; r < row_end; ++r) {
        const uint16_t* row = src_bf16 + r * K;
        int8_t* wp = dst_w + r * K;
        uint16_t* sp = dst_s + r * kg;
        for (size_t g = 0; g < kg; ++g) {
            const uint16_t* blk = row + g * 32;
            float32x4_t v[8];
            float32x4_t vamax = vzero;
            for (int j = 0; j < 8; ++j) {
                v[j] = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(blk + j * 4), 16));
                vamax = vmaxq_f32(vamax, vabsq_f32(v[j]));
            }
            const float sc = vmaxvq_f32(vamax) / 127.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[g] = f32_to_fp16(sc);
            const float32x4_t vinv = vdupq_n_f32(inv_sc);
            int8_t* wblk = wp + g * 32;
            for (int j = 0; j < 8; j += 2) {
                int32x4_t q0 = vmaxq_s32(vmin_q, vminq_s32(vmax_q, vcvtnq_s32_f32(vmulq_f32(v[j + 0], vinv))));
                int32x4_t q1 = vmaxq_s32(vmin_q, vminq_s32(vmax_q, vcvtnq_s32_f32(vmulq_f32(v[j + 1], vinv))));
                int16x8_t q16 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                vst1_s8(wblk + j * 4, vmovn_s16(q16));
            }
        }
    }
}

struct DFlashLayerWeights {
    Slice attn_norm; // [4096] BF16
    Slice ffn_norm;  // [4096] BF16
    Q8Linear q_proj;    // [8192, 4096] Q8_0
    Q8Linear k_proj;    // [1024, 4096] Q8_0
    Q8Linear v_proj;    // [1024, 4096] Q8_0
    Q8Linear o_proj;    // [4096, 8192] Q8_0
    Slice q_norm;    // [128] BF16
    Slice k_norm;    // [128] BF16
    Slice attn_sink; // [64] F32
    Q8Linear gate_proj; // [16384, 4096] Q8_0
    Q8Linear up_proj;   // [16384, 4096] Q8_0
    Q8Linear down_proj; // [4096, 16384] Q8_0
};

struct DFlashWeights {
    bool loaded = false;
    Slice fc;             // [4096, 20480] BF16
    Q8Linear fc_q8;       // [4096, 20480] Q8_0
    Slice hidden_norm;    // [4096] BF16
    Slice norm;           // [4096] BF16
    Slice mask_embedding; // [4096] BF16
    Q8Linear lm_head_q8;  // [152576, 4096] Q8_0 (zero-loss draft head!)
    DFlashLayerWeights layers[MimoConfig::DFLASH_LAYERS];
};

struct MtpLayerWeights {
    Slice enorm;           // [4096] BF16
    Slice hnorm;           // [4096] BF16
    Slice eh_proj;         // [4096, 8192] BF16
    Slice attn_norm;       // [4096] BF16
    Fp8Linear qkv_proj;    // [14848, 4096] FP8 (scale_shift=7)
    Slice o_proj;          // [4096, 8192] BF16
    Slice attn_sink;       // [64] F32
    Slice pre_mlp_norm;    // [4096] BF16
    DenseMlpWeights mlp;   // [16384, 4096] FP8
    Slice final_norm;      // [4096] BF16
};

struct MimoWeights {
    Slice embed_tokens; // [152576, 4096] BF16
    Slice lm_head;      // [152576, 4096] BF16
    Slice norm_w;       // [4096] BF16
    LayerWeights layers[MimoConfig::NUM_LAYERS];

    DFlashWeights dflash;
    bool mtp_loaded = false;
    MtpLayerWeights mtp[MimoConfig::MTP_LAYERS];

    struct CopyJob {
        std::string key;
        void* dst = nullptr;
        size_t expected_bytes = 0;
        enum Kind { RAW, BF16_TO_F32 } kind = RAW;
    };

    struct QkvUnfuseJob {
        std::string key_w;
        std::string key_s;
        void* dst_w = nullptr;
        void* dst_s = nullptr;
        bool is_swa = false;
    };

    static bool load_mask_embedding_pt(const std::string& path, void* dst_8192) {
        // mask_embedding.pt is a PyTorch zip containing "mask_embedding/data/0" (8192 bytes raw BF16)
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::vector<uint8_t> buf((size_t)sz);
        if (std::fread(buf.data(), 1, (size_t)sz, fp) != (size_t)sz) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);
        // Locate local file header for "mask_embedding/data/0" (stored uncompressed in PyTorch zip)
        const char* needle = "mask_embedding/data/0";
        size_t nlen = std::strlen(needle);
        for (size_t i = 0; i + 30 + nlen < buf.size(); ++i) {
            if (buf[i] == 0x50 && buf[i+1] == 0x4B && buf[i+2] == 0x03 && buf[i+3] == 0x04) {
                uint16_t comp = (uint16_t)(buf[i+8] | (buf[i+9] << 8));
                uint32_t csize = (uint32_t)(buf[i+18] | (buf[i+19] << 8) | (buf[i+20] << 16) | (buf[i+21] << 24));
                uint16_t fnlen = (uint16_t)(buf[i+26] | (buf[i+27] << 8));
                uint16_t exlen = (uint16_t)(buf[i+28] | (buf[i+29] << 8));
                if (fnlen == nlen && std::memcmp(buf.data() + i + 30, needle, nlen) == 0) {
                    size_t data_off = i + 30 + fnlen + exlen;
                    // PyTorch zip stores tensors uncompressed (comp == 0), sometimes with data descriptor (csize == 0)
                    if (comp == 0 && (csize == 8192 || csize == 0) && data_off + 8192 <= buf.size()) {
                        std::memcpy(dst_8192, buf.data() + data_off, 8192);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool load(const std::string& model_dir, MetalArena& arena, MMPipeline* first_touch_pso,
              bool load_dflash = true, bool load_mtp = false) {
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights] Indexed %zu tensors across %zu shards\n",
                idx.tensors.size(), idx.shard_files.size());

        std::vector<CopyJob> jobs;
        std::vector<QkvUnfuseJob> qkv_jobs;
        jobs.reserve(80000);

        auto req_slice = [&](const std::string& key, size_t nbytes, CopyJob::Kind kind = CopyJob::RAW) -> Slice {
            Slice s = arena.alloc(nbytes);
            jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, kind});
            return s;
        };

        auto req_fp8 = [&](const std::string& pfx, uint32_t N, uint32_t K) -> Fp8Linear {
            Fp8Linear f;
            f.N = N;
            f.K = K;
            f.scale_shift = 7;
            f.w = req_slice(pfx + ".weight", (size_t)N * K);
            size_t sn = ((N + 127u) >> 7) * ((K + 127u) >> 7) * sizeof(float);
            f.s = req_slice(pfx + ".weight_scale_inv", sn);
            return f;
        };

        // 1. Embeddings, final norm, lm_head
        embed_tokens = req_slice("model.embed_tokens.weight", (size_t)MimoConfig::VOCAB_SIZE * MimoConfig::H * 2);
        lm_head      = req_slice("lm_head.weight", (size_t)MimoConfig::VOCAB_SIZE * MimoConfig::H * 2);
        norm_w       = req_slice("model.norm.weight", (size_t)MimoConfig::H * 2);

        // 2. 48 Transformer layers
        for (int l = 0; l < MimoConfig::NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.is_swa = MimoConfig::is_swa_layer(l);
            L.is_moe = MimoConfig::is_moe_layer(l);
            std::string pfx = "model.layers." + std::to_string(l);

            L.attn_norm = req_slice(pfx + ".input_layernorm.weight", (size_t)MimoConfig::H * 2);
            L.ffn_norm  = req_slice(pfx + ".post_attention_layernorm.weight", (size_t)MimoConfig::H * 2);

            // QKV proj (TP=4 fused FP8 -> contiguous [Q, K, V] FP8)
            uint32_t qkv_n = L.is_swa ? (uint32_t)MimoConfig::SWA_QKV_DIM : (uint32_t)MimoConfig::FULL_QKV_DIM;
            L.qkv_proj.N = qkv_n;
            L.qkv_proj.K = MimoConfig::H;
            L.qkv_proj.scale_shift = L.is_swa ? 7u : 6u; // 128-row exact for SWA, 64-row exact for Full!
            L.qkv_proj.w = arena.alloc((size_t)qkv_n * MimoConfig::H);
            size_t s_rows = L.is_swa ? (qkv_n >> 7) : (qkv_n >> 6);
            L.qkv_proj.s = arena.alloc(s_rows * (MimoConfig::H >> 7) * sizeof(float));
            qkv_jobs.push_back(QkvUnfuseJob{
                pfx + ".self_attn.qkv_proj.weight",
                pfx + ".self_attn.qkv_proj.weight_scale_inv",
                L.qkv_proj.w.cpu_ptr,
                L.qkv_proj.s.cpu_ptr,
                L.is_swa
            });

            L.o_proj = req_slice(pfx + ".self_attn.o_proj.weight", (size_t)MimoConfig::H * MimoConfig::O_IN_DIM * 2);
            if (L.is_swa) {
                L.attn_sink = req_slice(pfx + ".self_attn.attention_sink_bias",
                                        (size_t)MimoConfig::Q_HEADS * sizeof(float), CopyJob::BF16_TO_F32);
            }

            if (!L.is_moe) {
                L.dense_mlp.gate = req_fp8(pfx + ".mlp.gate_proj", MimoConfig::DENSE_I, MimoConfig::H);
                L.dense_mlp.up   = req_fp8(pfx + ".mlp.up_proj",   MimoConfig::DENSE_I, MimoConfig::H);
                L.dense_mlp.down = req_fp8(pfx + ".mlp.down_proj", MimoConfig::H, MimoConfig::DENSE_I);
            } else {
                L.moe.gate_w    = req_slice(pfx + ".mlp.gate.weight", (size_t)MimoConfig::NUM_EXPERTS * MimoConfig::H * 2);
                L.moe.corr_bias = req_slice(pfx + ".mlp.gate.e_score_correction_bias", (size_t)MimoConfig::NUM_EXPERTS * sizeof(float));

                constexpr size_t E = MimoConfig::NUM_EXPERTS;
                constexpr size_t MI = MimoConfig::MOE_INTER;
                constexpr size_t H = MimoConfig::H;
                size_t w13_e = MI * (H / 2);
                size_t s13_e = MI * (H / 32);
                size_t w2_e  = H * (MI / 2);
                size_t s2_e  = H * (MI / 32);

                L.moe.exp_w1_w = arena.alloc(E * w13_e);
                L.moe.exp_w1_s = arena.alloc(E * s13_e);
                L.moe.exp_w3_w = arena.alloc(E * w13_e);
                L.moe.exp_w3_s = arena.alloc(E * s13_e);
                L.moe.exp_w2_w = arena.alloc(E * w2_e);
                L.moe.exp_w2_s = arena.alloc(E * s2_e);

                for (size_t e = 0; e < E; ++e) {
                    std::string ep = pfx + ".mlp.experts." + std::to_string(e);
                    jobs.push_back({ep + ".gate_proj.weight",       (uint8_t*)L.moe.exp_w1_w.cpu_ptr + e * w13_e, w13_e, CopyJob::RAW});
                    jobs.push_back({ep + ".gate_proj.weight_scale", (uint8_t*)L.moe.exp_w1_s.cpu_ptr + e * s13_e, s13_e, CopyJob::RAW});
                    jobs.push_back({ep + ".up_proj.weight",         (uint8_t*)L.moe.exp_w3_w.cpu_ptr + e * w13_e, w13_e, CopyJob::RAW});
                    jobs.push_back({ep + ".up_proj.weight_scale",   (uint8_t*)L.moe.exp_w3_s.cpu_ptr + e * s13_e, s13_e, CopyJob::RAW});
                    jobs.push_back({ep + ".down_proj.weight",       (uint8_t*)L.moe.exp_w2_w.cpu_ptr + e * w2_e,  w2_e,  CopyJob::RAW});
                    jobs.push_back({ep + ".down_proj.weight_scale", (uint8_t*)L.moe.exp_w2_s.cpu_ptr + e * s2_e,  s2_e,  CopyJob::RAW});
                }
            }
        }

        // 3. Optional DFlash draft model (in-memory Q8_0 or Q4_0 NAX quantized; MIMO_DFLASH_QUANT=q8|q4_body|q4)
        SafetensorsIndex df_idx;
        std::vector<CopyJob> df_jobs;
        struct DfQ8Job {
            std::string key;
            Q8Linear* dst = nullptr;
        };
        std::vector<DfQ8Job> df_q8_jobs;
        bool df_q4_body = true;
        bool df_q4_head = true;
        if (const char* env_q = std::getenv("MIMO_DFLASH_QUANT")) {
            if (std::strcmp(env_q, "q8") == 0) { df_q4_body = false; df_q4_head = false; }
            else if (std::strcmp(env_q, "q4_body") == 0) { df_q4_body = true; df_q4_head = false; }
            else if (std::strcmp(env_q, "q4") == 0) { df_q4_body = true; df_q4_head = true; }
        }
        if (load_dflash) {
            std::string df_file = model_dir + "/dflash/dflash_draft_model.safetensors";
            if (df_idx.parse_shard_header(df_file)) {
                auto req_df = [&](const std::string& key, size_t nbytes, CopyJob::Kind kind = CopyJob::RAW) -> Slice {
                    Slice s = arena.alloc(nbytes);
                    df_jobs.push_back(CopyJob{key, s.cpu_ptr, nbytes, kind});
                    return s;
                };
                auto alloc_df = [&](uint32_t N, uint32_t K, bool is_q4) -> Q8Linear {
                    Q8Linear q;
                    q.N = N; q.K = K; q.is_q4 = is_q4;
                    q.w = arena.alloc(is_q4 ? ((size_t)N * (K >> 1)) : ((size_t)N * K));
                    q.s = arena.alloc((size_t)N * (K >> 5) * sizeof(uint16_t));
                    return q;
                };
                dflash.fc             = req_df("fc.weight", (size_t)MimoConfig::H * (5 * MimoConfig::H) * 2);
                dflash.fc_q8          = alloc_df(MimoConfig::H, 5 * MimoConfig::H, df_q4_body);
                dflash.hidden_norm    = req_df("hidden_norm.weight", (size_t)MimoConfig::H * 2);
                dflash.norm           = req_df("norm.weight", (size_t)MimoConfig::H * 2);
                dflash.mask_embedding = arena.alloc((size_t)MimoConfig::H * 2);
                dflash.lm_head_q8     = alloc_df(MimoConfig::VOCAB_SIZE, MimoConfig::H, df_q4_head);
                for (int i = 0; i < MimoConfig::DFLASH_LAYERS; ++i) {
                    auto& DL = dflash.layers[i];
                    std::string pfx = "layers." + std::to_string(i);
                    DL.attn_norm = req_df(pfx + ".input_layernorm.weight", (size_t)MimoConfig::H * 2);
                    DL.ffn_norm  = req_df(pfx + ".post_attention_layernorm.weight", (size_t)MimoConfig::H * 2);
                    DL.q_proj    = alloc_df(8192, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.q_proj.weight", &DL.q_proj});
                    DL.k_proj    = alloc_df(1024, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.k_proj.weight", &DL.k_proj});
                    DL.v_proj    = alloc_df(1024, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.v_proj.weight", &DL.v_proj});
                    DL.o_proj    = alloc_df(MimoConfig::H, 8192, df_q4_body); df_q8_jobs.push_back({pfx + ".self_attn.o_proj.weight", &DL.o_proj});
                    DL.q_norm    = req_df(pfx + ".self_attn.q_norm.weight", (size_t)128 * 2);
                    DL.k_norm    = req_df(pfx + ".self_attn.k_norm.weight", (size_t)128 * 2);
                    DL.attn_sink = req_df(pfx + ".self_attn.attention_sink_bias", (size_t)64 * sizeof(float), CopyJob::BF16_TO_F32);
                    DL.gate_proj = alloc_df(MimoConfig::DENSE_I, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.gate_proj.weight", &DL.gate_proj});
                    DL.up_proj   = alloc_df(MimoConfig::DENSE_I, MimoConfig::H, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.up_proj.weight",   &DL.up_proj});
                    DL.down_proj = alloc_df(MimoConfig::H, MimoConfig::DENSE_I, df_q4_body); df_q8_jobs.push_back({pfx + ".mlp.down_proj.weight", &DL.down_proj});
                }
                dflash.loaded = true;
            } else {
                fprintf(stderr, "[weights] WARNING: dflash/dflash_draft_model.safetensors not found\n");
            }
        }

        // 4. Optional 3-layer MTP
        if (load_mtp && idx.tensors.count("model.mtp.layers.0.eh_proj.weight")) {
            for (int i = 0; i < MimoConfig::MTP_LAYERS; ++i) {
                auto& M = mtp[i];
                std::string pfx = "model.mtp.layers." + std::to_string(i);
                M.enorm        = req_slice(pfx + ".enorm.weight", (size_t)MimoConfig::H * 2);
                M.hnorm        = req_slice(pfx + ".hnorm.weight", (size_t)MimoConfig::H * 2);
                M.eh_proj      = req_slice(pfx + ".eh_proj.weight", (size_t)MimoConfig::H * (2 * MimoConfig::H) * 2);
                M.attn_norm    = req_slice(pfx + ".input_layernorm.weight", (size_t)MimoConfig::H * 2);
                M.qkv_proj.N   = MimoConfig::SWA_QKV_DIM;
                M.qkv_proj.K   = MimoConfig::H;
                M.qkv_proj.scale_shift = 7u;
                M.qkv_proj.w   = arena.alloc((size_t)MimoConfig::SWA_QKV_DIM * MimoConfig::H);
                M.qkv_proj.s   = arena.alloc((size_t)(MimoConfig::SWA_QKV_DIM >> 7) * (MimoConfig::H >> 7) * sizeof(float));
                qkv_jobs.push_back(QkvUnfuseJob{
                    pfx + ".self_attn.qkv_proj.weight",
                    pfx + ".self_attn.qkv_proj.weight_scale_inv",
                    M.qkv_proj.w.cpu_ptr,
                    M.qkv_proj.s.cpu_ptr,
                    true
                });
                M.o_proj       = req_slice(pfx + ".self_attn.o_proj.weight", (size_t)MimoConfig::H * MimoConfig::O_IN_DIM * 2);
                M.attn_sink    = req_slice(pfx + ".self_attn.attention_sink_bias", (size_t)64 * sizeof(float), CopyJob::BF16_TO_F32);
                M.pre_mlp_norm = req_slice(pfx + ".pre_mlp_layernorm.weight", (size_t)MimoConfig::H * 2);
                M.mlp.gate     = req_fp8(pfx + ".mlp.gate_proj", MimoConfig::DENSE_I, MimoConfig::H);
                M.mlp.up       = req_fp8(pfx + ".mlp.up_proj",   MimoConfig::DENSE_I, MimoConfig::H);
                M.mlp.down     = req_fp8(pfx + ".mlp.down_proj", MimoConfig::H, MimoConfig::DENSE_I);
                M.final_norm   = req_slice(pfx + ".final_layernorm.weight", (size_t)MimoConfig::H * 2);
            }
            mtp_loaded = true;
        }

        // GPU first-touch page striping across all weight slabs BEFORE CPU pread!
        fprintf(stderr, "[weights] Allocated %.2f GiB across %zu slabs; running GPU first-touch...\n",
                (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), arena.num_slabs());
        arena.commit_and_first_touch(first_touch_pso);

        // Group main jobs by shard file for optimal sequential Direct-DMA pread across 16 threads
        std::unordered_map<std::string, std::vector<const CopyJob*>> by_shard;
        for (const auto& j : jobs) {
            auto it = idx.tensors.find(j.key);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] MISSING tensor: %s\n", j.key.c_str());
                return false;
            }
            by_shard[it->second.file_path].push_back(&j);
        }

        std::vector<std::string> shards;
        shards.reserve(by_shard.size());
        for (auto& kv : by_shard) {
            std::sort(kv.second.begin(), kv.second.end(), [&](const CopyJob* a, const CopyJob* b) {
                return idx.tensors.at(a->key).file_offset < idx.tensors.at(b->key).file_offset;
            });
            shards.push_back(kv.first);
        }

        std::atomic<size_t> next_shard{0};
        std::atomic<bool> failed{false};
        const int n_threads = 16;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);

        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
                std::vector<uint16_t> tmp_bf16;
                while (!failed.load(std::memory_order_relaxed)) {
                    size_t si = next_shard.fetch_add(1, std::memory_order_relaxed);
                    if (si >= shards.size()) break;
                    const std::string& path = shards[si];
                    int fd = ::open(path.c_str(), O_RDONLY);
                    if (fd < 0) { failed.store(true); break; }
                    SafetensorsIndex::configure_direct_io(fd);
                    for (const CopyJob* j : by_shard[path]) {
                        const TensorInfo& ti = idx.tensors.at(j->key);
                        if (j->kind == CopyJob::RAW) {
                            if (ti.nbytes != j->expected_bytes) {
                                fprintf(stderr, "[weights] Size mismatch %s: got %llu expected %zu\n",
                                        j->key.c_str(), (unsigned long long)ti.nbytes, j->expected_bytes);
                                failed.store(true);
                                break;
                            }
                            if (!SafetensorsIndex::pread_exact(fd, j->dst, ti.nbytes, ti.file_offset, bounce)) {
                                failed.store(true);
                                break;
                            }
                        } else if (j->kind == CopyJob::BF16_TO_F32) {
                            size_t n_el = ti.nbytes / 2;
                            tmp_bf16.resize(n_el);
                            if (!SafetensorsIndex::pread_exact(fd, tmp_bf16.data(), ti.nbytes, ti.file_offset, bounce)) {
                                failed.store(true);
                                break;
                            }
                            float* dst_f = static_cast<float*>(j->dst);
                            for (size_t i = 0; i < n_el; ++i) dst_f[i] = bf16_to_f32(tmp_bf16[i]);
                        }
                    }
                    ::close(fd);
                }
            });
        }
        for (auto& w : workers) w.join();
        if (failed.load()) return false;

        // Unfuse TP=4 QKV projections into contiguous [Q, K, V] FP8 in parallel across 12 threads!
        {
            std::atomic<size_t> next_qkv{0};
            std::atomic<bool> qkv_fail{false};
            const int qkv_threads = std::min<int>(12, (int)std::max<size_t>(1, qkv_jobs.size()));
            std::vector<std::thread> qkv_workers;
            qkv_workers.reserve(qkv_threads);
            for (int t = 0; t < qkv_threads; ++t) {
                qkv_workers.emplace_back([&]() {
                    SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
                    std::vector<uint8_t> raw_w;
                    std::vector<float> raw_s;
                    while (!qkv_fail.load(std::memory_order_relaxed)) {
                        size_t qi = next_qkv.fetch_add(1, std::memory_order_relaxed);
                        if (qi >= qkv_jobs.size()) break;
                        const auto& qj = qkv_jobs[qi];
                        auto itw = idx.tensors.find(qj.key_w);
                        auto its = idx.tensors.find(qj.key_s);
                        if (itw == idx.tensors.end() || its == idx.tensors.end()) {
                            fprintf(stderr, "[weights] MISSING QKV %s\n", qj.key_w.c_str());
                            qkv_fail.store(true);
                            break;
                        }
                        const TensorInfo& tw = itw->second;
                        const TensorInfo& ts = its->second;
                        raw_w.resize(tw.nbytes);
                        raw_s.resize(ts.nbytes / sizeof(float));
                        int fdw = ::open(tw.file_path.c_str(), O_RDONLY);
                        SafetensorsIndex::configure_direct_io(fdw);
                        bool ok = (fdw >= 0) && SafetensorsIndex::pread_exact(fdw, raw_w.data(), tw.nbytes, tw.file_offset, bounce);
                        if (fdw >= 0) ::close(fdw);
                        int fds = ::open(ts.file_path.c_str(), O_RDONLY);
                        SafetensorsIndex::configure_direct_io(fds);
                        ok = ok && (fds >= 0) && SafetensorsIndex::pread_exact(fds, raw_s.data(), ts.nbytes, ts.file_offset, bounce);
                        if (fds >= 0) ::close(fds);
                        if (!ok) { qkv_fail.store(true); break; }

                        constexpr size_t K = MimoConfig::H; // 4096
                        constexpr size_t KB = K / 128;      // 32
                        constexpr int DEG = 4;
                        size_t q_r = 16 * 192; // 3072 per rank
                        size_t k_r = qj.is_swa ? (2 * 192) : (1 * 192); // 384 or 192
                        size_t v_r = qj.is_swa ? (2 * 128) : (1 * 128); // 256 or 128
                        size_t shard = q_r + k_r + v_r; // 3712 or 3392
                        size_t s_per_rank = (shard + 127) / 128; // 29 or 27

                        size_t q_tot = DEG * q_r; // 12288
                        size_t k_tot = DEG * k_r; // 1536 or 768
                        uint8_t* dw = static_cast<uint8_t*>(qj.dst_w);
                        float* ds = static_cast<float*>(qj.dst_s);

                        for (int r = 0; r < DEG; ++r) {
                            const uint8_t* rw = raw_w.data() + (size_t)r * shard * K;
                            const float* rs = raw_s.data() + (size_t)r * s_per_rank * KB;
                            std::memcpy(dw + (size_t)r * q_r * K, rw, q_r * K);
                            std::memcpy(dw + (q_tot + (size_t)r * k_r) * K, rw + q_r * K, k_r * K);
                            std::memcpy(dw + (q_tot + k_tot + (size_t)r * v_r) * K, rw + (q_r + k_r) * K, v_r * K);

                            if (qj.is_swa) {
                                std::memcpy(ds + (size_t)r * 24 * KB, rs, 24 * KB * sizeof(float));
                                std::memcpy(ds + (96 + (size_t)r * 3) * KB, rs + 24 * KB, 3 * KB * sizeof(float));
                                std::memcpy(ds + (108 + (size_t)r * 2) * KB, rs + 27 * KB, 2 * KB * sizeof(float));
                            } else {
                                for (size_t hb = 0; hb < 48; ++hb) {
                                    std::memcpy(ds + ((size_t)r * 48 + hb) * KB, rs + (hb / 2) * KB, KB * sizeof(float));
                                }
                                std::memcpy(ds + (192 + (size_t)r * 3 + 0) * KB, rs + 24 * KB, KB * sizeof(float));
                                std::memcpy(ds + (192 + (size_t)r * 3 + 1) * KB, rs + 24 * KB, KB * sizeof(float));
                                std::memcpy(ds + (192 + (size_t)r * 3 + 2) * KB, rs + 25 * KB, KB * sizeof(float));
                                std::memcpy(ds + (204 + (size_t)r * 2 + 0) * KB, rs + 25 * KB, KB * sizeof(float));
                                std::memcpy(ds + (204 + (size_t)r * 2 + 1) * KB, rs + 26 * KB, KB * sizeof(float));
                            }
                        }
                    }
                });
            }
            for (auto& w : qkv_workers) w.join();
            if (qkv_fail.load()) return false;
        }

        // Load & Q4_0-quantize DFlash weights + draft lm_head in parallel across 16 threads!
        if (dflash.loaded) {
            std::string df_file = model_dir + "/dflash/dflash_draft_model.safetensors";
            int fd = ::open(df_file.c_str(), O_RDONLY);
            if (fd < 0) return false;
            SafetensorsIndex::configure_direct_io(fd);
            SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
            std::vector<uint16_t> tmp_bf16;
            for (const auto& j : df_jobs) {
                auto it = df_idx.tensors.find(j.key);
                if (it == df_idx.tensors.end()) {
                    fprintf(stderr, "[weights] MISSING DFlash tensor: %s\n", j.key.c_str());
                    ::close(fd);
                    return false;
                }
                const TensorInfo& ti = it->second;
                if (j.kind == CopyJob::RAW) {
                    if (!SafetensorsIndex::pread_exact(fd, j.dst, ti.nbytes, ti.file_offset, bounce)) {
                        ::close(fd);
                        return false;
                    }
                } else {
                    size_t n_el = ti.nbytes / 2;
                    tmp_bf16.resize(n_el);
                    if (!SafetensorsIndex::pread_exact(fd, tmp_bf16.data(), ti.nbytes, ti.file_offset, bounce)) {
                        ::close(fd);
                        return false;
                    }
                    float* dst_f = static_cast<float*>(j.dst);
                    for (size_t i = 0; i < n_el; ++i) dst_f[i] = bf16_to_f32(tmp_bf16[i]);
                }
            }
            ::close(fd);

            // Parallel read + quantize all 35 DFlash layer matrices + fc + lm_head (Q8_0 or Q4_0)!
            auto quant_parallel = [&](const uint16_t* src, Q8Linear& dst) {
                const int nt = 16;
                std::vector<std::thread> ts;
                for (int t = 0; t < nt; ++t) {
                    size_t r0 = (size_t)dst.N * t / nt;
                    size_t r1 = (size_t)dst.N * (t + 1) / nt;
                    ts.emplace_back([&, r0, r1]() {
                        if (dst.is_q4) {
                            quantize_bf16_to_q4_0_rows(
                                src, static_cast<uint8_t*>(dst.w.cpu_ptr),
                                static_cast<uint16_t*>(dst.s.cpu_ptr), r0, r1, dst.K
                            );
                        } else {
                            quantize_bf16_to_q8_0_rows(
                                src, static_cast<int8_t*>(dst.w.cpu_ptr),
                                static_cast<uint16_t*>(dst.s.cpu_ptr), r0, r1, dst.K
                            );
                        }
                    });
                }
                for (auto& th : ts) th.join();
            };
            quant_parallel(static_cast<const uint16_t*>(dflash.fc.cpu_ptr), dflash.fc_q8);
            quant_parallel(static_cast<const uint16_t*>(lm_head.cpu_ptr), dflash.lm_head_q8);

            std::atomic<size_t> qj_idx{0};
            std::atomic<bool> q_fail{false};
            std::vector<std::thread> qworkers;
            for (int t = 0; t < 12; ++t) {
                qworkers.emplace_back([&]() {
                    int qfd = ::open(df_file.c_str(), O_RDONLY);
                    if (qfd < 0) { q_fail.store(true); return; }
                    SafetensorsIndex::configure_direct_io(qfd);
                    SafetensorsIndex::AlignedBounce qb(8u * 1024u * 1024u);
                    std::vector<uint16_t> buf;
                    while (!q_fail.load(std::memory_order_relaxed)) {
                        size_t ji = qj_idx.fetch_add(1, std::memory_order_relaxed);
                        if (ji >= df_q8_jobs.size()) break;
                        const auto& qj = df_q8_jobs[ji];
                        auto it = df_idx.tensors.find(qj.key);
                        if (it == df_idx.tensors.end()) { q_fail.store(true); break; }
                        const TensorInfo& ti = it->second;
                        buf.resize(ti.nbytes / 2);
                        if (!SafetensorsIndex::pread_exact(qfd, buf.data(), ti.nbytes, ti.file_offset, qb)) {
                            q_fail.store(true); break;
                        }
                        if (qj.dst->is_q4) {
                            quantize_bf16_to_q4_0_rows(
                                buf.data(), static_cast<uint8_t*>(qj.dst->w.cpu_ptr),
                                static_cast<uint16_t*>(qj.dst->s.cpu_ptr), 0, qj.dst->N, qj.dst->K
                            );
                        } else {
                            quantize_bf16_to_q8_0_rows(
                                buf.data(), static_cast<int8_t*>(qj.dst->w.cpu_ptr),
                                static_cast<uint16_t*>(qj.dst->s.cpu_ptr), 0, qj.dst->N, qj.dst->K
                            );
                        }
                    }
                    ::close(qfd);
                });
            }
            for (auto& th : qworkers) th.join();
            if (q_fail.load()) return false;

            if (!load_mask_embedding_pt(model_dir + "/dflash/mask_embedding.pt", dflash.mask_embedding.cpu_ptr)) {
                fprintf(stderr, "[weights] Failed to load dflash/mask_embedding.pt\n");
                return false;
            }
            fprintf(stderr, "[weights] Loaded & quantized DFlash 5L (%s) + draft lm_head (%s)\n",
                    df_q4_body ? "Q4_0 ~0.83 GB" : "Q8_0 ~1.56 GB",
                    df_q4_head ? "Q4_0 ~0.35 GB" : "Q8_0 ~0.66 GB");
        }

        return true;
    }
};

} // namespace mimo
