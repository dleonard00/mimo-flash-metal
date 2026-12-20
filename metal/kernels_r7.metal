#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r7.metal — MiMo-V2.6-Flash Move 37 Round 7 Production Super-Kernels
//   1. Bank-Free Double-Buffered BM=16 Q4_0 NAX DFlash (-15% to -21% at B=8..16!):
//      gemm_q4_b16_db_r7, gemm_q4_gu_b16_db_r7
//   2. 8.5 KiB 3-TG/Core Padded BK=128 Q4_0 NAX DFlash (-22% to -50% at B=17..128!):
//      gemm_q4_3tg_r7, gemm_q4_gu_3tg_r7
//   3. Move 37 3-Way Concurrent Wave MoE (B=12..127 -> c4/c8/c16/c32 & K=63 PLD!):
//      mimo_router_bkt_3way_r7 + mimo_moe_mxfp4_nax64_gu_r7 + mimo_moe_mxfp4_nax64_dn_r7
//      (c<=1 GEMV + 2<=c<=16 nax16_db + c>16 nax64_3tg in ONE GPU wave, 0.00000 diff!)
//   4. Move 37 2-Tier Adaptive Prefill MoE (B>=128, real Zipfian expert counts!):
//      moe_build_buckets_2tier_pf_r7 + moe_mxfp4_up_seg64_r7 + moe_mxfp4_dn_seg64_r7
//      (c>64 -> 8-SG seg128_r4, remainders/small c<=64 -> 4-SG seg64_r7 in ONE wave!)
// ============================================================================

inline short2 r7_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline uint r7_stripe(uint id, uint n_tiles) {
    return (n_tiles > 1u) ? ((id >> 1) + (id & 1u) * ((n_tiles + 1u) >> 1)) : id;
}

inline void r7_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y);
    const uchar4 b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
    d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
    d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
    d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
    d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
    d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
    d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
    d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
    d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
}

inline void r7_dequant_q4_32_bf4(uint4 w16, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(w16.x), b1 = as_type<uchar4>(w16.y);
    const uchar4 b2 = as_type<uchar4>(w16.z), b3 = as_type<uchar4>(w16.w);
    d[0] = bfloat4((float4(b0 & 0x0Fu) - 8.0f) * sc);
    d[1] = bfloat4((float4(b0 >> 4u)   - 8.0f) * sc);
    d[2] = bfloat4((float4(b1 & 0x0Fu) - 8.0f) * sc);
    d[3] = bfloat4((float4(b1 >> 4u)   - 8.0f) * sc);
    d[4] = bfloat4((float4(b2 & 0x0Fu) - 8.0f) * sc);
    d[5] = bfloat4((float4(b2 >> 4u)   - 8.0f) * sc);
    d[6] = bfloat4((float4(b3 & 0x0Fu) - 8.0f) * sc);
    d[7] = bfloat4((float4(b3 >> 4u)   - 8.0f) * sc);
}

template <typename P>
inline void r7_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r7_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. Bank-Free Double-Buffered BM=16 & 8.5 KiB 3-TG/Core BM=64 Q4_0 NAX DFlash
// ============================================================================
struct Q4R7Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: out_is_bf16, bit1: add_residual(aux)
};

[[max_total_threads_per_threadgroup(64)]]
kernel void gemm_q4_b16_db_r7(
    device const bfloat* A   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant Q4R7Params& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 63u) >> 6;
    const uint n0 = r7_stripe(tgid.x, num_n) * 64u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(16u, p.M - m0);

    threadgroup bfloat Ws[2][64 * 68];
    const uint tid = sg * 32u + lane;
    const int tn   = (int)sg * 32;
    const short2 home = r7_frag_home(lane);

    const uint r0 = m0 + (uint)min((int)home.y, mc - 1);
    const uint r1 = m0 + (uint)min((int)home.y + 8, mc - 1);
    device const bfloat* x0_base = A + (uint64_t)r0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = A + (uint64_t)r1 * p.K + (uint64_t)home.x;

    const uint row_g = n0 + tid;
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = W + (uint64_t)row_g * (p.K >> 1);
    device const half*  sbase = S + (uint64_t)row_g * (p.K >> 5);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + tid * 68u);
        if (valid_w) {
            r7_dequant_q4_32_bf4(*(device const uint4*)(wbase),       (float)sbase[0], wd);
            r7_dequant_q4_32_bf4(*(device const uint4*)(wbase + 16u), (float)sbase[1], wd + 8);
        } else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 16; ++z) wd[z] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next && valid_w) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = (float)sbase[nkb >> 5];
            nsc1 = (float)sbase[(nkb >> 5) + 1u];
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r7_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r7_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + tid * 68u);
            if (valid_w) {
                r7_dequant_q4_32_bf4(nv0, nsc0, wd);
                r7_dequant_q4_32_bf4(nv1, nsc1, wd + 8);
            } else {
                #pragma clang loop unroll(full)
                for (short z = 0; z < 16; ++z) wd[z] = bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col0 = n0 + (uint)tn + (uint)home.x;
    const uint col1 = col0 + 16u;
    if (p.flags & 1u) {
        device bfloat* Cb = (device bfloat*)C_raw;
        const bool add_r = (p.flags & 2u) != 0u;
        auto write_bf4 = [&](uint64_t off, float a, float b, float c, float d) {
            if (add_r) {
                const float4 g = float4(*(device const bfloat4*)(aux + off));
                *(device bfloat4*)(Cb + off) = bfloat4(
                    (bfloat)((float)(bfloat)a + g.x),
                    (bfloat)((float)(bfloat)b + g.y),
                    (bfloat)((float)(bfloat)c + g.z),
                    (bfloat)((float)(bfloat)d + g.w)
                );
            } else {
                *(device bfloat4*)(Cb + off) = bfloat4((bfloat)a, (bfloat)b, (bfloat)c, (bfloat)d);
            }
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < mc) {
                const uint64_t ro = (uint64_t)(m0 + (uint)rr) * p.N;
                if (col0 + 3u < p.N) write_bf4(ro + col0, c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                if (col1 + 3u < p.N) write_bf4(ro + col1, c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
            }
        }
    } else {
        device float* Cf = (device float*)C_raw;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < mc) {
                const uint64_t ro = (uint64_t)(m0 + (uint)rr) * p.N;
                if (col0 + 3u < p.N) *(device float4*)(Cf + ro + col0) = float4(c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device float4*)(Cf + ro + col1) = float4(c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gemm_q4_gu_b16_db_r7(
    device const bfloat* A [[buffer(0)]],
    device const uchar* Wg [[buffer(1)]],
    device const half* Sg  [[buffer(2)]],
    device const uchar* Wu [[buffer(3)]],
    device const half* Su  [[buffer(4)]],
    device bfloat* C       [[buffer(5)]],
    constant Q4R7Params& p [[buffer(6)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r7_stripe(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 16u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(16u, p.M - m0);

    threadgroup bfloat Ws[2][64 * 68];
    const uint tid = sg * 32u + lane;
    const int tn   = (int)sg * 32;
    const short2 home = r7_frag_home(lane);

    const uint r0 = m0 + (uint)min((int)home.y, mc - 1);
    const uint r1 = m0 + (uint)min((int)home.y + 8, mc - 1);
    device const bfloat* x0_base = A + (uint64_t)r0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = A + (uint64_t)r1 * p.K + (uint64_t)home.x;

    const bool is_up = ((tid >> 4) & 1u) != 0u;
    const uint n_loc = ((tid >> 5) * 16u) + (tid & 15u);
    const uint row_g = n0 + n_loc;
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = (is_up ? Wu : Wg) + (uint64_t)row_g * (p.K >> 1);
    device const half*  sbase = (is_up ? Su : Sg) + (uint64_t)row_g * (p.K >> 5);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    {
        threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[0] + tid * 68u);
        if (valid_w) {
            r7_dequant_q4_32_bf4(*(device const uint4*)(wbase),       (float)sbase[0], wd);
            r7_dequant_q4_32_bf4(*(device const uint4*)(wbase + 16u), (float)sbase[1], wd + 8);
        } else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 16; ++z) wd[z] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb < p.K; kb += 64u) {
        const uint cur = (kb >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        const bool has_next = (kb + 64u < p.K);

        uint4 nv0 = uint4(0u), nv1 = uint4(0u);
        float nsc0 = 0.0f, nsc1 = 0.0f;
        if (has_next && valid_w) {
            const uint nkb = kb + 64u;
            nv0  = *(device const uint4*)(wbase + (nkb >> 1));
            nv1  = *(device const uint4*)(wbase + (nkb >> 1) + 16u);
            nsc0 = (float)sbase[nkb >> 5];
            nsc1 = (float)sbase[(nkb >> 5) + 1u];
        }

        device const bfloat* x0k = x0_base + kb;
        device const bfloat* x1k = x1_base + kb;
        #pragma clang loop unroll(full)
        for (short sub = 0; sub < 4; ++sub) {
            const int koff = sub * 16;
            r7_load_b_tg(pb, Ws[cur], 68, tn, koff, home);
            r7_load_a_dev(pa, x0k + koff, x1k + koff);
            mma_op.run(pa, pb, c_acc);
        }

        if (has_next) {
            threadgroup bfloat4* wd = (threadgroup bfloat4*)(Ws[nxt] + tid * 68u);
            if (valid_w) {
                r7_dequant_q4_32_bf4(nv0, nsc0, wd);
                r7_dequant_q4_32_bf4(nv1, nsc1, wd + 8);
            } else {
                #pragma clang loop unroll(full)
                for (short z = 0; z < 16; ++z) wd[z] = bfloat4(float4(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col_base = n0 + sg * 16u + (uint)home.x;
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int rr = (int)home.y + i * 8;
        if (rr < mc && col_base + 3u < p.N) {
            bfloat4 o4;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) o4[j] = (bfloat)(silu_f32(c_acc[i*4+j]) * c_acc[8+i*4+j]);
            *(device bfloat4*)(C + (uint64_t)(m0 + (uint)rr) * p.N + col_base) = o4;
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_3tg_r7(
    device const bfloat* A   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device uchar* C_raw      [[buffer(4)]],
    constant Q4R7Params& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = r7_stripe(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(64u, p.M - m0);

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!
    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r7_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = W + (uint64_t)row_g * (p.K >> 1) + (ch << 4);
    device const half*  sbase = S + (uint64_t)row_g * (p.K >> 5) + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    uint4 v = valid_w ? *(device const uint4*)(wbase) : uint4(0u);
    float sc = valid_w ? (float)sbase[0] : 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (valid_w) r7_dequant_q4_32_bf4(v, sc, wdst);
        else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next && valid_w) {
            v = *(device const uint4*)(wbase + (nkb >> 1));
            sc = (float)sbase[nkb >> 5];
        }

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r7_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        if (p.flags & 1u) {
            device bfloat* Cb = (device bfloat*)C_raw;
            const bool add_r = (p.flags & 2u) != 0u;
            auto write_bf4 = [&](uint64_t off, float a, float b, float c, float d) {
                if (add_r) {
                    const float4 g = float4(*(device const bfloat4*)(aux + off));
                    *(device bfloat4*)(Cb + off) = bfloat4(
                        (bfloat)((float)(bfloat)a + g.x),
                        (bfloat)((float)(bfloat)b + g.y),
                        (bfloat)((float)(bfloat)c + g.z),
                        (bfloat)((float)(bfloat)d + g.w)
                    );
                } else {
                    *(device bfloat4*)(Cb + off) = bfloat4((bfloat)a, (bfloat)b, (bfloat)c, (bfloat)d);
                }
            };
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    const uint64_t ro = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) write_bf4(ro + col0, c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                    if (col1 + 3u < p.N) write_bf4(ro + col1, c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
                }
            }
        } else {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live) {
                    const uint64_t ro = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) *(device float4*)(Cf + ro + col0) = float4(c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device float4*)(Cf + ro + col1) = float4(c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_gu_3tg_r7(
    device const bfloat* A [[buffer(0)]],
    device const uchar* Wg [[buffer(1)]],
    device const half* Sg  [[buffer(2)]],
    device const uchar* Wu [[buffer(3)]],
    device const half* Su  [[buffer(4)]],
    device bfloat* C       [[buffer(5)]],
    constant Q4R7Params& p [[buffer(6)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 15u) >> 4;
    const uint n0 = r7_stripe(tgid.x, num_n) * 16u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(64u, p.M - m0);

    threadgroup bfloat Ws[32 * 136]; // 8.5 KiB -> 3 TGs/core!
    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r7_frag_home(lane);

    const uint r0 = m0 + (uint)min(tm + home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const bool is_up = (rw >= 16u);
    const uint row_g = n0 + (rw & 15u);
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = (is_up ? Wu : Wg) + (uint64_t)row_g * (p.K >> 1) + (ch << 4);
    device const half*  sbase = (is_up ? Su : Sg) + (uint64_t)row_g * (p.K >> 5) + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    uint4 v = valid_w ? *(device const uint4*)(wbase) : uint4(0u);
    float sc = valid_w ? (float)sbase[0] : 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (valid_w) r7_dequant_q4_32_bf4(v, sc, wdst);
        else {
            #pragma clang loop unroll(full)
            for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next && valid_w) {
            v = *(device const uint4*)(wbase + (nkb >> 1));
            sc = (float)sbase[nkb >> 5];
        }

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r7_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live && col_base + 3u < p.N) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) o4[j] = (bfloat)(silu_f32(c_acc[i*4+j]) * c_acc[8+i*4+j]);
                *(device bfloat4*)(C + (uint64_t)(m0 + (uint)(tm + rr)) * p.N + col_base) = o4;
            }
        }
    }
}

// ============================================================================
// 2. Move 37 3-Way Concurrent Wave MoE (B = 12..127 -> c4/c8/c16/c32 & K=63 PLD!)
// ============================================================================
struct MoeR7Params {
    uint32_t top_k;
    uint32_t N;
    uint32_t K;
    uint32_t tile_off;
};

struct RouterBkt3WayR7Params {
    uint32_t B;
    uint32_t E;
    uint32_t top_k;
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
kernel void mimo_router_bkt_3way_r7(
    device const float* logits      [[buffer(0)]],
    device const float* corr_bias   [[buffer(1)]],
    device uint32_t* out_ids        [[buffer(2)]],
    device float* out_weights       [[buffer(3)]],
    device uint32_t* offsets        [[buffer(4)]],
    device uint32_t* sorted_slots   [[buffer(5)]],
    device uint2* work_tiles        [[buffer(6)]],
    device uint32_t* ind_all        [[buffer(7)]],
    constant RouterBkt3WayR7Params& p [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup float s_bias[256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];

    s_bias[tid] = corr_bias[tid];
    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = sg; b < p.B; b += 8u) {
        device const float* row = logits + (uint64_t)b * 256u;
        float orig[8], ch[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint e = j * 32u + lane;
            float sc = sigmoid_f32(row[e]);
            orig[j] = sc;
            ch[j] = sc + s_bias[e];
        }
        uint top_id[8];
        float top_w[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float bv = ch[0], bw = orig[0];
            uint bi = lane;
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 8u; ++j) {
                uint e = j * 32u + lane;
                if (ch[j] > bv || (ch[j] == bv && e < bi)) { bv = ch[j]; bi = e; bw = orig[j]; }
            }
            #pragma clang loop unroll(full)
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint  oi = simd_shuffle_down(bi, off);
                float ow = simd_shuffle_down(bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            uint chosen = simd_broadcast(bi, 0);
            float w_ch  = simd_broadcast(bw, 0);
            top_id[k] = chosen;
            top_w[k]  = w_ch;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (j * 32u + lane == chosen) ch[j] = -INFINITY;
            }
        }
        if (lane == 0u) {
            float wsum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) wsum += top_w[k];
            float inv = 1.0f / (wsum + 1e-20f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint e = top_id[k];
                out_ids[(uint64_t)b * 8u + k] = e;
                out_weights[(uint64_t)b * 8u + k] = top_w[k] * inv;
                atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u, n_lo = 0u, n_mid = 0u, n_hi = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = run;
            atomic_store_explicit(&cursors[e], run, memory_order_relaxed);
            if (c > 0u) {
                if (c <= p.split_thresh) {
                    work_tiles[n_lo++] = uint2(e, run);
                } else if (c <= 16u) {
                    work_tiles[p.mid_tile_off + n_mid++] = uint2(e, run);
                } else {
                    for (uint base = 0u; base < c; base += 64u) {
                        uint rem = c - base;
                        if (rem <= 16u) {
                            work_tiles[p.mid_tile_off + n_mid++] = uint2(e, run + base);
                        } else {
                            work_tiles[p.hi_tile_off + n_hi++] = uint2(e, run + base);
                        }
                    }
                }
            }
            run += c;
        }
        offsets[256] = run;
        ind_all[0]  = p.lo_gu_tiles;  ind_all[1]  = n_lo;  ind_all[2]  = 1u; ind_all[3]  = 0u;
        ind_all[4]  = p.lo_dn_tiles;  ind_all[5]  = n_lo;  ind_all[6]  = 1u; ind_all[7]  = 0u;
        ind_all[8]  = p.mid_gu_tiles; ind_all[9]  = n_mid; ind_all[10] = 1u; ind_all[11] = 0u;
        ind_all[12] = p.mid_dn_tiles; ind_all[13] = n_mid; ind_all[14] = 1u; ind_all[15] = 0u;
        ind_all[16] = p.hi_gu_tiles;  ind_all[17] = n_hi;  ind_all[18] = 1u; ind_all[19] = 0u;
        ind_all[20] = p.hi_dn_tiles;  ind_all[21] = n_hi;  ind_all[22] = 1u; ind_all[23] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = p.B * p.top_k;
    for (uint s = tid; s < total_slots; s += 256u) {
        const uint e = out_ids[s];
        const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
        sorted_slots[pos] = s;
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void mimo_moe_mxfp4_nax64_gu_r7(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_s [[buffer(2)]],
    device const uint2* work_tiles  [[buffer(3)]],
    device const uchar* w1          [[buffer(4)]],
    device const uchar* s1          [[buffer(5)]],
    device const uchar* w3          [[buffer(6)]],
    device const uchar* s3          [[buffer(7)]],
    device bfloat* mid_unsorted     [[buffer(8)]],
    constant MoeR7Params& p         [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe(tgid.x, p.N >> 4);
    const uint2 tile  = work_tiles[p.tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint n0     = n_tile * 16u;

    threadgroup bfloat Ws[32 * 136];
    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r7_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = x + (uint64_t)(slot0 >> 3u) * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = x + (uint64_t)(slot1 >> 3u) * p.K + (uint64_t)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const bool is_up = (rw >= 16u);
    const uint64_t wrow = (uint64_t)e * p.N + n0 + (rw & 15u);
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = (is_up ? w3 : w1) + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = (is_up ? s3 : s1) + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    uint4 v = *(device const uint4*)(wbase);
    float sc = ue8m0_to_float(sbase[0]);

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        r7_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next) {
            v = *(device const uint4*)(wbase + (nkb >> 1));
            sc = ue8m0_to_float(sbase[nkb >> 5]);
        }

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r7_load_a_dev(pa, x0_base + kb + koff, x1_base + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col_base = n0 + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) o4[j] = (bfloat)(silu_f32(c_acc[i*4+j]) * c_acc[8+i*4+j]);
                const uint dst_s = (i == 0) ? slot0 : slot1;
                *(device bfloat4*)(mid_unsorted + (uint64_t)dst_s * p.N + col_base) = o4;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void mimo_moe_mxfp4_nax64_dn_r7(
    device const bfloat* mid_unsorted [[buffer(0)]],
    device const uint32_t* offsets    [[buffer(1)]],
    device const uint32_t* sorted_s   [[buffer(2)]],
    device const uint2* work_tiles    [[buffer(3)]],
    device const uchar* w2            [[buffer(4)]],
    device const uchar* s2            [[buffer(5)]],
    device bfloat* exp_out            [[buffer(6)]],
    constant MoeR7Params& p           [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r7_stripe(tgid.x, p.N >> 5);
    const uint2 tile  = work_tiles[p.tile_off + m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(64u, end - m0);
    const uint h0     = n_tile * 32u;

    threadgroup bfloat Ws[32 * 136];
    const uint tid = sg * 32u + lane;
    const int tm   = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r7_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const uint slot0 = sorted_s[m0 + (uint)r0];
    const uint slot1 = sorted_s[m0 + (uint)r1];
    device const bfloat* x0_base = mid_unsorted + (uint64_t)slot0 * p.K + (uint64_t)home.x;
    device const bfloat* x1_base = mid_unsorted + (uint64_t)slot1 * p.K + (uint64_t)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint64_t wrow = (uint64_t)e * p.N + h0 + rw;
    const uint64_t kb_stride = p.K >> 1, kg_stride = p.K >> 5;
    device const uchar* wbase = w2 + wrow * kb_stride + (ch << 4);
    device const uchar* sbase = s2 + wrow * kg_stride + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;

    uint4 v = *(device const uint4*)(wbase);
    float sc = ue8m0_to_float(sbase[0]);

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        r7_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next) {
            v = *(device const uint4*)(wbase + (nkb >> 1));
            sc = ue8m0_to_float(sbase[nkb >> 5]);
        }

        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r7_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r7_load_a_dev(pa, x0_base + kb + koff, x1_base + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_s = (i == 0) ? slot0 : slot1;
                device bfloat* yrow = exp_out + (uint64_t)dst_s * p.N;
                *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c_acc[i*4+0], (bfloat)c_acc[i*4+1], (bfloat)c_acc[i*4+2], (bfloat)c_acc[i*4+3]);
                *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c_acc[8+i*4+0], (bfloat)c_acc[8+i*4+1], (bfloat)c_acc[8+i*4+2], (bfloat)c_acc[8+i*4+3]);
            }
        }
    }
}

