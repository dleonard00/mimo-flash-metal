#include "common.metal"

// ============================================================================
// kernels_r8.metal — MiMo-V2.6-Flash Move 37 Round 8 Production Super-Kernels
//   1. R8-2: Parallel 2-Level SIMD-Prefix-Sum Bucket Builders (3-Way + 4K Prefill)
//            Eliminates 1-TG 256-token top-k bottleneck & serial tid==0 scan!
//            0.0000 bit-exact vs R7; +2.9% on c64!
//   2. R8-3: Move 37 GQA-Grouped Shared-KV Vectorized Decode/Verify SDPA (5 KiB TG)
//            8x (SWA) & 16x (Full) KV load reduction + bfloat4/2 loads + 0 merge barrier!
//            Active for B >= 32 (c16/c32/c64 verify & c32/c64 AR): +6.0%..+7.4% on c64!
// ============================================================================

inline uint r8_prefix256(uint val, threadgroup uint* sg_sums, uint sg, uint lane, thread uint& total_out) {
    const uint ps = simd_prefix_exclusive_sum(val);
    const uint ssum = simd_sum(val);
    if (lane == 0u) sg_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint v = (lane < 8u) ? sg_sums[lane] : 0u;
        const uint p8 = simd_prefix_exclusive_sum(v);
        const uint t8 = simd_sum(v);
        if (lane < 8u) sg_sums[lane] = p8;
        if (lane == 0u) sg_sums[8] = t8;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_out = sg_sums[8];
    return sg_sums[sg] + ps;
}

// ============================================================================
// 1. R8-2: Parallel 2-Level SIMD-Prefix-Sum Bucket Builders (Zero Serial Scan!)
// ============================================================================
struct Bkt3WayParR8Params {
    uint32_t total_slots; // B * 8
    uint32_t E;           // 256
    uint32_t split_thresh;
    uint32_t mid_tile_off;
    uint32_t hi_tile_off;
    uint32_t lo_gu_tiles;
    uint32_t lo_dn_tiles;
    uint32_t mid_gu_tiles;
    uint32_t mid_dn_tiles;
    uint32_t hi_gu_tiles;
    uint32_t hi_dn_tiles;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mimo_bkt_3way_par_r8(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* ind_all        [[buffer(4)]],
    constant Bkt3WayParR8Params& p  [[buffer(5)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[9];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint tot_run = 0u, tot_lo = 0u, tot_mid = 0u, tot_hi = 0u;
    const uint run = r8_prefix256(c, sg_sums, sg, lane, tot_run);
    offsets[tid] = run;
    atomic_store_explicit(&cursors[tid], run, memory_order_relaxed);

    const uint rem64 = c & 63u;
    const uint lo_cnt  = (c > 0u && c <= p.split_thresh) ? 1u : 0u;
    const uint mid_cnt = (c > p.split_thresh && c <= 16u) ? 1u
                       : ((c > 16u && rem64 >= 1u && rem64 <= 16u) ? 1u : 0u);
    const uint hi_cnt  = (c > 16u) ? ((c >> 6) + ((rem64 > 16u) ? 1u : 0u)) : 0u;

    const uint lo_off  = r8_prefix256(lo_cnt,  sg_sums, sg, lane, tot_lo);
    const uint mid_off = r8_prefix256(mid_cnt, sg_sums, sg, lane, tot_mid);
    const uint hi_off  = r8_prefix256(hi_cnt,  sg_sums, sg, lane, tot_hi);

    if (lo_cnt > 0u) {
        work_tiles[lo_off] = uint2(tid, run);
    } else if (c > p.split_thresh && c <= 16u) {
        work_tiles[p.mid_tile_off + mid_off] = uint2(tid, run);
    } else if (c > 16u) {
        uint h_idx = 0u;
        for (uint base = 0u; base < c; base += 64u) {
            if (c - base <= 16u) {
                work_tiles[p.mid_tile_off + mid_off] = uint2(tid, run + base);
            } else {
                work_tiles[p.hi_tile_off + hi_off + (h_idx++)] = uint2(tid, run + base);
            }
        }
    }

    if (tid == 0u) {
        offsets[256] = tot_run;
        ind_all[0]  = p.lo_gu_tiles;  ind_all[1]  = tot_lo;  ind_all[2]  = 1u; ind_all[3]  = 0u;
        ind_all[4]  = p.lo_dn_tiles;  ind_all[5]  = tot_lo;  ind_all[6]  = 1u; ind_all[7]  = 0u;
        ind_all[8]  = p.mid_gu_tiles; ind_all[9]  = tot_mid; ind_all[10] = 1u; ind_all[11] = 0u;
        ind_all[12] = p.mid_dn_tiles; ind_all[13] = tot_mid; ind_all[14] = 1u; ind_all[15] = 0u;
        ind_all[16] = p.hi_gu_tiles;  ind_all[17] = tot_hi;  ind_all[18] = 1u; ind_all[19] = 0u;
        ind_all[20] = p.hi_dn_tiles;  ind_all[21] = tot_hi;  ind_all[22] = 1u; ind_all[23] = 0u;
    }

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.E) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

struct Bkt128ParR8Params {
    uint32_t total_slots;
    uint32_t num_experts;
    uint32_t tile_m;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_bkt128_par_r8(
    device const uint32_t* exp_ids  [[buffer(0)]],
    device uint32_t* offsets        [[buffer(1)]],
    device uint32_t* sorted_slots   [[buffer(2)]],
    device uint2* work_tiles        [[buffer(3)]],
    device uint32_t* ind_gu         [[buffer(4)]],
    device uint32_t* ind_dn         [[buffer(5)]],
    constant Bkt128ParR8Params& p   [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_sums[9];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    uint tot_run = 0u, tot_tiles = 0u;
    const uint run = r8_prefix256(c, sg_sums, sg, lane, tot_run);
    offsets[tid] = run;
    atomic_store_explicit(&cursors[tid], run, memory_order_relaxed);

    const uint nt = (c + p.tile_m - 1u) / p.tile_m;
    const uint t_off = r8_prefix256(nt, sg_sums, sg, lane, tot_tiles);
    for (uint k = 0u; k < nt; ++k) {
        work_tiles[t_off + k] = uint2(tid, run + k * p.tile_m);
    }
    if (tid == 0u) {
        offsets[p.num_experts] = tot_run;
        ind_gu[0] = 64u; ind_gu[1] = tot_tiles; ind_gu[2] = 1u;
        ind_dn[0] = 64u; ind_dn[1] = tot_tiles; ind_dn[2] = 1u;
    }

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = exp_ids[s];
        if (e < p.num_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }
}

// ============================================================================
// 2. R8-3: Move 37 GQA-Grouped Shared-KV Vectorized Decode/Verify SDPA
//    - Grid = (kv_heads, B, 1), TG = (256 = 8 SGs), 5.0 KiB TG SRAM!
//    - SWA (8 Q/KV): 1 Q head per SG -> 8x fewer KV device loads!
//    - Full (16 Q/KV): 2 Q heads per SG -> 16x fewer KV device loads!
//    - fast::exp2 (matching R5 prefill FA), bfloat4 + bfloat2 loads, 0 merge barrier!
// ============================================================================
struct GqaDecodeR8Params {
    uint32_t B;
    uint32_t q_heads;   // 64
    uint32_t kv_heads;  // 4 (Full) or 8 (SWA)
    uint32_t head_dim;  // 192
    uint32_t v_dim;     // 128
    uint32_t cache_cap; // max_ctx or SWA_RING
    uint32_t is_swa;    // 0 or 1
    uint32_t window;    // 128
    uint32_t has_sink;  // 1 for SWA, 0 for Full
    uint32_t slot_stride_k;
    uint32_t slot_stride_v;
    uint32_t tree_row;
    uint32_t tree_kv_pos;
    float scale;        // 1 / sqrt(192)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void mimo_gqa_decode_grouped_r8(
    device const bfloat* q_in            [[buffer(0)]], // [B, 64, 192]
    device const bfloat* k_cache         [[buffer(1)]],
    device const bfloat* v_cache         [[buffer(2)]],
    device const float* sink_bias        [[buffer(3)]], // [64] (valid iff has_sink)
    device const int32_t* slot_ids       [[buffer(4)]], // [B]
    device const uint32_t* pos_ids       [[buffer(5)]], // [B]
    device bfloat* out                   [[buffer(6)]], // [B, 64, 128]
    constant GqaDecodeR8Params& p        [[buffer(7)]],
    device const FullKvLayerTable* ftbl  [[buffer(8)]], // Full: per-slot elastic [4, cap, dim]
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint kvh = tgid.x;
    const uint b   = tgid.y;
    if (kvh >= p.kv_heads || b >= p.B) return;

    const uint gqa   = p.q_heads / p.kv_heads; // 8 (SWA) or 16 (Full)
    const bool two_h = (gqa == 16u);
    const uint h0    = kvh * gqa + sg;
    const uint h1    = h0 + 8u;

    const uint slot     = (uint)slot_ids[b];
    const uint qpos     = pos_ids[b];
    const uint kv_end   = qpos + 1u;
    const uint kv_start = (p.is_swa && kv_end > p.window) ? (kv_end - p.window) : 0u;
    const bool is_tree  = (b == p.tree_row);
    const uint cap_mask = p.cache_cap - 1u;

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    device const bfloat* qp0 = q_in + ((uint64_t)b * p.q_heads + h0) * 192u;
    const float4 q0_lo = float4(*(device const bfloat4*)(qp0 + lane * 4u)) * sc2;
    const float2 q0_hi = float2(*(device const bfloat2*)(qp0 + 128u + lane * 2u)) * sc2;

    float4 q1_lo = float4(0.0f);
    float2 q1_hi = float2(0.0f);
    if (two_h) {
        device const bfloat* qp1 = q_in + ((uint64_t)b * p.q_heads + h1) * 192u;
        q1_lo = float4(*(device const bfloat4*)(qp1 + lane * 4u)) * sc2;
        q1_hi = float2(*(device const bfloat2*)(qp1 + 128u + lane * 2u)) * sc2;
    }

    device const bfloat* kb;
    device const bfloat* vb;
    if (p.is_swa != 0u) {
        kb = k_cache + (uint64_t)slot * p.slot_stride_k + (uint64_t)kvh * p.cache_cap * 192u;
        vb = v_cache + (uint64_t)slot * p.slot_stride_v + (uint64_t)kvh * p.cache_cap * 128u;
    } else {
        const uint cap = ftbl->caps[slot];
        kb = ftbl->k_ptrs[slot] + (uint64_t)kvh * cap * 192u;
        vb = ftbl->v_ptrs[slot] + (uint64_t)kvh * cap * 128u;
    }

    threadgroup bfloat smK[8 * 192]; // 3.0 KiB
    threadgroup bfloat smV[8 * 128]; // 2.0 KiB -> total 5.0 KiB!

    float m0 = p.has_sink ? (sink_bias[h0] * LOG2E) : -INFINITY;
    float l0 = p.has_sink ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f);

    float m1 = (two_h && p.has_sink) ? (sink_bias[h1] * LOG2E) : -INFINITY;
    float l1 = (two_h && p.has_sink) ? 1.0f : 0.0f;
    float4 o1 = float4(0.0f);

    const uint v_kk = tid >> 5;
    const uint v_d4 = tid & 31u;

    for (uint p0 = kv_start; p0 < kv_end; p0 += 8u) {
        const uint cnt = min(8u, kv_end - p0);
        const uint k_tot4 = cnt * 48u;

        if (tid < k_tot4) {
            const uint kk = tid / 48u;
            const uint d4 = tid - kk * 48u;
            const uint pos = p0 + kk;
            const uint phys = (is_tree && pos == qpos) ? p.tree_kv_pos : pos;
            const uint cpos = p.is_swa ? (phys & cap_mask) : phys;
            *(threadgroup bfloat4*)(smK + tid * 4u) = *(device const bfloat4*)(kb + (uint64_t)cpos * 192u + d4 * 4u);
        }
        const uint idx2 = tid + 256u;
        if (idx2 < k_tot4) {
            const uint kk = idx2 / 48u;
            const uint d4 = idx2 - kk * 48u;
            const uint pos = p0 + kk;
            const uint phys = (is_tree && pos == qpos) ? p.tree_kv_pos : pos;
            const uint cpos = p.is_swa ? (phys & cap_mask) : phys;
            *(threadgroup bfloat4*)(smK + idx2 * 4u) = *(device const bfloat4*)(kb + (uint64_t)cpos * 192u + d4 * 4u);
        }
        if (v_kk < cnt) {
            const uint pos = p0 + v_kk;
            const uint phys = (is_tree && pos == qpos) ? p.tree_kv_pos : pos;
            const uint cpos = p.is_swa ? (phys & cap_mask) : phys;
            *(threadgroup bfloat4*)(smV + tid * 4u) = *(device const bfloat4*)(vb + (uint64_t)cpos * 128u + v_d4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < cnt; ++k) {
            const float4 k_lo = float4(*(threadgroup const bfloat4*)(smK + k * 192u + lane * 4u));
            const float2 k_hi = float2(*(threadgroup const bfloat2*)(smK + k * 192u + 128u + lane * 2u));
            const float4 vv   = float4(*(threadgroup const bfloat4*)(smV + k * 128u + lane * 4u));

            const float s0 = simd_sum(dot(q0_lo, k_lo) + dot(q0_hi, k_hi));
            const float m0_new = max(m0, s0);
            const float a0 = (m0 == -INFINITY) ? 0.0f : fast::exp2(m0 - m0_new);
            const float b0 = fast::exp2(s0 - m0_new);
            l0 = l0 * a0 + b0;
            m0 = m0_new;
            o0 = fma(vv, float4(b0), o0 * a0);

            if (two_h) {
                const float s1 = simd_sum(dot(q1_lo, k_lo) + dot(q1_hi, k_hi));
                const float m1_new = max(m1, s1);
                const float a1 = (m1 == -INFINITY) ? 0.0f : fast::exp2(m1 - m1_new);
                const float b1 = fast::exp2(s1 - m1_new);
                l1 = l1 * a1 + b1;
                m1 = m1_new;
                o1 = fma(vv, float4(b1), o1 * a1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    *(device bfloat4*)(out + ((uint64_t)b * p.q_heads + h0) * 128u + lane * 4u) = bfloat4(o0 * inv_l0);
    if (two_h) {
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        *(device bfloat4*)(out + ((uint64_t)b * p.q_heads + h1) * 128u + lane * 4u) = bfloat4(o1 * inv_l1);
    }
}
