#ifndef MIMO_METAL_COMMON_H
#define MIMO_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Exact OCP MXFP4 E2M1 pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB L0 const cache)
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact OCP FP8 E4M3FN LUT: 256 bytes -> half (512 B L0 const cache, 100% bit-exact!)
constant constexpr half FP8_E4M3_H[256] = {
              0.0h,   0.001953125h,    0.00390625h,   0.005859375h,     0.0078125h,   0.009765625h,    0.01171875h,   0.013671875h,
         0.015625h,   0.017578125h,    0.01953125h,   0.021484375h,     0.0234375h,   0.025390625h,    0.02734375h,   0.029296875h,
          0.03125h,    0.03515625h,     0.0390625h,    0.04296875h,      0.046875h,    0.05078125h,     0.0546875h,    0.05859375h,
           0.0625h,     0.0703125h,      0.078125h,     0.0859375h,       0.09375h,     0.1015625h,      0.109375h,     0.1171875h,
            0.125h,      0.140625h,       0.15625h,      0.171875h,        0.1875h,      0.203125h,       0.21875h,      0.234375h,
             0.25h,       0.28125h,        0.3125h,       0.34375h,         0.375h,       0.40625h,        0.4375h,       0.46875h,
              0.5h,        0.5625h,         0.625h,        0.6875h,          0.75h,        0.8125h,         0.875h,        0.9375h,
              1.0h,         1.125h,          1.25h,         1.375h,           1.5h,         1.625h,          1.75h,         1.875h,
              2.0h,          2.25h,           2.5h,          2.75h,           3.0h,          3.25h,           3.5h,          3.75h,
              4.0h,           4.5h,           5.0h,           5.5h,           6.0h,           6.5h,           7.0h,           7.5h,
              8.0h,           9.0h,          10.0h,          11.0h,          12.0h,          13.0h,          14.0h,          15.0h,
             16.0h,          18.0h,          20.0h,          22.0h,          24.0h,          26.0h,          28.0h,          30.0h,
             32.0h,          36.0h,          40.0h,          44.0h,          48.0h,          52.0h,          56.0h,          60.0h,
             64.0h,          72.0h,          80.0h,          88.0h,          96.0h,         104.0h,         112.0h,         120.0h,
            128.0h,         144.0h,         160.0h,         176.0h,         192.0h,         208.0h,         224.0h,         240.0h,
            256.0h,         288.0h,         320.0h,         352.0h,         384.0h,         416.0h,         448.0h,           0.0h,
             -0.0h,  -0.001953125h,   -0.00390625h,  -0.005859375h,    -0.0078125h,  -0.009765625h,   -0.01171875h,  -0.013671875h,
        -0.015625h,  -0.017578125h,   -0.01953125h,  -0.021484375h,    -0.0234375h,  -0.025390625h,   -0.02734375h,  -0.029296875h,
         -0.03125h,   -0.03515625h,    -0.0390625h,   -0.04296875h,     -0.046875h,   -0.05078125h,    -0.0546875h,   -0.05859375h,
          -0.0625h,    -0.0703125h,     -0.078125h,    -0.0859375h,      -0.09375h,    -0.1015625h,     -0.109375h,    -0.1171875h,
           -0.125h,     -0.140625h,      -0.15625h,     -0.171875h,       -0.1875h,     -0.203125h,      -0.21875h,     -0.234375h,
            -0.25h,      -0.28125h,       -0.3125h,      -0.34375h,        -0.375h,      -0.40625h,       -0.4375h,      -0.46875h,
             -0.5h,       -0.5625h,        -0.625h,       -0.6875h,         -0.75h,       -0.8125h,        -0.875h,       -0.9375h,
             -1.0h,        -1.125h,         -1.25h,        -1.375h,          -1.5h,        -1.625h,         -1.75h,        -1.875h,
             -2.0h,         -2.25h,          -2.5h,         -2.75h,          -3.0h,         -3.25h,          -3.5h,         -3.75h,
             -4.0h,          -4.5h,          -5.0h,          -5.5h,          -6.0h,          -6.5h,          -7.0h,          -7.5h,
             -8.0h,          -9.0h,         -10.0h,         -11.0h,         -12.0h,         -13.0h,         -14.0h,         -15.0h,
            -16.0h,         -18.0h,         -20.0h,         -22.0h,         -24.0h,         -26.0h,         -28.0h,         -30.0h,
            -32.0h,         -36.0h,         -40.0h,         -44.0h,         -48.0h,         -52.0h,         -56.0h,         -60.0h,
            -64.0h,         -72.0h,         -80.0h,         -88.0h,         -96.0h,        -104.0h,        -112.0h,        -120.0h,
           -128.0h,        -144.0h,        -160.0h,        -176.0h,        -192.0h,        -208.0h,        -224.0h,        -240.0h,
           -256.0h,        -288.0h,        -320.0h,        -352.0h,        -384.0h,        -416.0h,        -448.0h,           0.0h,
};

// Fast half4 FP8 E4M3FN unpack via 512B L0 constant cache LUT
inline half4 fp8_unpack4_h(uint w32) {
    uchar4 b = as_type<uchar4>(w32);
    return half4(FP8_E4M3_H[b.x], FP8_E4M3_H[b.y], FP8_E4M3_H[b.z], FP8_E4M3_H[b.w]);
}

// Fast native half4 dot product of 8 FP4 nibbles with 8 halfs (2x ALU throughput on Apple Silicon!)
inline float fp4_dot8_h4(uint p32, half4 x0, half4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    half4 w0 = half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]);
    half4 w1 = half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]);
    return (float)dot(w0, x0) + (float)dot(w1, x1);
}

// Exact Q4_0 signed [-8..7] pair LUT: 256 packed bytes -> half2(lo - 8, hi - 8) (1 KiB L0 const cache)
#define Q4_PAIR_ROW(H) \
    half2(-8.0h, H), half2(-7.0h, H), half2(-6.0h, H), half2(-5.0h, H), \
    half2(-4.0h, H), half2(-3.0h, H), half2(-2.0h, H), half2(-1.0h, H), \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H)

constant constexpr half2 Q4_PAIR_H[256] = {
    Q4_PAIR_ROW(-8.0h), Q4_PAIR_ROW(-7.0h), Q4_PAIR_ROW(-6.0h), Q4_PAIR_ROW(-5.0h),
    Q4_PAIR_ROW(-4.0h), Q4_PAIR_ROW(-3.0h), Q4_PAIR_ROW(-2.0h), Q4_PAIR_ROW(-1.0h),
    Q4_PAIR_ROW( 0.0h), Q4_PAIR_ROW( 1.0h), Q4_PAIR_ROW( 2.0h), Q4_PAIR_ROW( 3.0h),
    Q4_PAIR_ROW( 4.0h), Q4_PAIR_ROW( 5.0h), Q4_PAIR_ROW( 6.0h), Q4_PAIR_ROW( 7.0h)
};

inline float q4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(Q4_PAIR_H[b.x], Q4_PAIR_H[b.y]));
    float4 w1 = float4(half4(Q4_PAIR_H[b.z], Q4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Exact OCP MXFP4 UE8M0 scale decode: 2^(e8m0 - 127)
inline float ue8m0_to_float(uchar e8m0) {
    if (e8m0 == 0u) return 5.87747175e-39f;
    if (e8m0 == 255u) return 0.0f;
    return as_type<float>((uint)e8m0 << 23);
}

// Dot product of 8 FP4 nibbles (packed uint32) with 8 floats (1 KiB half2 LUT!)
inline float fp4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Zero-LUT exact bitwise OCP FP8 E4M3FN unpack: 4 bytes -> float4 (100% bit-exact for all 254 finite values!)
inline float4 fp8_unpack4(uint w32) {
    ushort4 b = ushort4(w32 & 0xFFu, (w32 >> 8) & 0xFFu, (w32 >> 16) & 0xFFu, w32 >> 24);
    ushort4 s = (b & 0x80u) << 8;
    ushort4 em = b & 0x7Fu;
    half4 norm = as_type<half4>(ushort4(s | ((em << 7) + 0x2000u)));
    half4 sub  = as_type<half4>(ushort4(s | (0x2400u | (em << 7)))) - as_type<half4>(ushort4(s | 0x2400u));
    return float4(select(norm, sub, em < 8u));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// Apple M5 Ultra UltraFusion dual-die memory-controller striping bijection (32 bands)
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) buf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

// Per-layer elastic Full-KV slot table (64 slots x 1M native context, 1280 B L0/L1-resident!)
struct FullKvLayerTable {
    device bfloat* k_ptrs[64];
    device bfloat* v_ptrs[64];
    uint32_t caps[64];
};

// FP64-derived 3-part split (12b + 12b + 24b) tables for inv_freq / (2*pi) (32 rotary pairs, ROPE_DIM=64).
// Combined with 11b+11b exact position split (pos_hi + pos_lo), achieves < 5e-7 cos/sin error up to
// pos = 4,194,303 even under -ffast-math (vs ~2.5e-2 error from naive FP32 pow*pos at 1M context!).
constant constexpr float4 ROPE_Q_FULL_1E7[32] = {
    float4(1.591796875e-01f, -2.474337816e-05f, -1.029942243e-09f, 0.0f),
    float4(9.619140625e-02f, -1.464784145e-05f, -8.095586423e-10f, 0.0f),
    float4(5.812072754e-02f, -1.460313797e-06f,  2.166107432e-10f, 0.0f),
    float4(3.512573242e-02f, -4.468485713e-06f, -4.177515556e-10f, 0.0f),
    float4(2.122497559e-02f, -1.322943717e-06f,  1.225574087e-10f, 0.0f),
    float4(1.282501221e-02f,  3.644963726e-07f,  5.001881895e-11f, 0.0f),
    float4(7.749557495e-03f,  7.713679224e-07f,  1.249779273e-11f, 0.0f),
    float4(4.684448242e-03f, -9.525101632e-07f,  3.062131104e-11f, 0.0f),
    float4(2.830505371e-03f, -2.857996151e-07f,  1.158367499e-11f, 0.0f),
    float4(1.710414886e-03f, -1.234002411e-07f, -8.607627631e-12f, 0.0f),
    float4(1.033306122e-03f,  2.168235369e-07f,  2.082126659e-11f, 0.0f),
    float4(6.246566772e-04f, -1.024745870e-07f, -4.965650720e-12f, 0.0f),
    float4(3.774166107e-04f, -7.635208021e-10f, -2.277355821e-14f, 0.0f),
    float4(2.280473709e-04f,  2.366141416e-08f,  1.741228581e-12f, 0.0f),
    float4(1.378059387e-04f,  1.656735549e-08f, -3.472207764e-12f, 0.0f),
    float4(8.329749107e-05f, -1.184889697e-08f, -1.359461155e-12f, 0.0f),
    float4(5.033612251e-05f, -6.910340744e-09f, -6.758627674e-14f, 0.0f),
    float4(3.041327000e-05f,  4.911271390e-10f,  7.448883632e-14f, 0.0f),
    float4(1.838058233e-05f, -1.656189852e-09f, -3.707948729e-14f, 0.0f),
    float4(1.110509038e-05f,  1.228272595e-09f,  4.980589644e-14f, 0.0f),
    float4(6.711110473e-06f,  3.977902452e-10f,  3.759840001e-14f, 0.0f),
    float4(4.054978490e-06f,  7.617018127e-10f,  4.737061912e-14f, 0.0f),
    float4(2.451241016e-06f, -3.718696462e-10f,  3.946523352e-14f, 0.0f),
    float4(1.481268555e-06f, -2.171418600e-10f, -1.089511883e-14f, 0.0f),
    float4(8.950009942e-07f, -6.977529665e-12f, -5.868993883e-16f, 0.0f),
    float4(5.408655852e-07f, -2.393107934e-11f, -9.213409243e-16f, 0.0f),
    float4(3.267778084e-07f,  5.084643817e-11f,  3.917192803e-15f, 0.0f),
    float4(1.974985935e-07f,  2.785327524e-12f, -1.138951471e-16f, 0.0f),
    float4(1.193257049e-07f,  2.366817853e-11f, -2.839887596e-15f, 0.0f),
    float4(7.211929187e-08f,  3.101519042e-12f,  2.050245102e-16f, 0.0f),
    float4(4.358298611e-08f,  3.159694728e-13f,  2.687579955e-17f, 0.0f),
    float4(2.633896656e-08f, -1.734612454e-12f,  1.860049015e-16f, 0.0f),
};

constant constexpr float4 ROPE_Q_SWA_1E4[32] = {
    float4(1.591796875e-01f, -2.474337816e-05f, -1.029942243e-09f, 0.0f),
    float4(1.193542480e-01f, -4.878267646e-06f,  4.320196978e-10f, 0.0f),
    float4(8.950805664e-02f, -8.653849363e-06f, -1.182370646e-09f, 0.0f),
    float4(6.710815430e-02f,  6.929039955e-06f, -3.316028840e-10f, 0.0f),
    float4(5.032348633e-02f,  5.725771189e-06f,  5.173299289e-12f, 0.0f),
    float4(3.773498535e-02f,  6.599351764e-06f,  1.409354577e-11f, 0.0f),
    float4(2.830505371e-02f, -2.858228981e-06f,  3.486674005e-10f, 0.0f),
    float4(2.122497559e-02f, -1.322943717e-06f,  1.225574087e-10f, 0.0f),
    float4(1.591491699e-02f,  5.774199963e-07f, -1.029942243e-10f, 0.0f),
    float4(1.193618774e-02f, -1.250766218e-06f,  4.320196978e-11f, 0.0f),
    float4(8.949279785e-03f,  6.603077054e-07f,  6.802745173e-11f, 0.0f),
    float4(6.711959839e-03f, -4.515750334e-07f,  3.668890539e-11f, 0.0f),
    float4(5.033493042e-03f, -5.718320608e-07f,  5.173301024e-13f, 0.0f),
    float4(3.773689270e-03f,  4.691537470e-07f,  4.797548470e-11f, 0.0f),
    float4(2.830505371e-03f, -2.857996151e-07f,  1.158367499e-11f, 0.0f),
    float4(2.121925354e-03f,  4.399335012e-07f, -1.102732402e-11f, 0.0f),
    float4(1.591682434e-03f, -1.330045052e-07f,  1.342109583e-12f, 0.0f),
    float4(1.193523407e-03f, -2.970773494e-08f,  2.865005325e-12f, 0.0f),
    float4(8.950233459e-04f, -2.932938514e-08f, -4.732126149e-13f, 0.0f),
    float4(6.711483002e-04f,  2.530214260e-09f, -3.328861709e-13f, 0.0f),
    float4(5.033016205e-04f, -9.498762665e-09f, -6.758627945e-13f, 0.0f),
    float4(3.774166107e-04f, -7.635208021e-10f, -2.277355821e-14f, 0.0f),
    float4(2.830028534e-04f,  1.910666469e-08f, -1.752015633e-12f, 0.0f),
    float4(2.122521400e-04f, -1.561420504e-08f,  1.807650600e-12f, 0.0f),
    float4(1.591444016e-04f,  1.054286258e-08f, -1.320980543e-12f, 0.0f),
    float4(1.193583012e-04f, -8.931237971e-09f,  2.865005325e-13f, 0.0f),
    float4(8.949637413e-05f,  3.027707862e-09f, -2.292202073e-13f, 0.0f),
    float4(6.711483002e-05f,  2.529532139e-10f,  3.492348012e-14f, 0.0f),
    float4(5.033612251e-05f, -6.910340744e-09f, -6.758627674e-14f, 0.0f),
    float4(3.774464130e-05f, -3.056811693e-09f,  2.250963223e-13f, 0.0f),
    float4(2.830475569e-05f, -2.560227585e-09f,  3.704952740e-13f, 0.0f),
    float4(2.122670412e-05f, -3.051354724e-09f, -1.133878961e-15f, 0.0f),
};

inline void apply_neox_rope_pair_exact(thread float& x0, thread float& x1, uint d, uint pos, bool is_full_1e7) {
    const float4 q = is_full_1e7 ? ROPE_Q_FULL_1E7[d] : ROPE_Q_SWA_1E4[d];
    const float p_hi = (float)(pos & ~2047u);
    const float p_lo = (float)(pos & 2047u);
    const float pf   = (float)pos;
    float t0 = p_hi * q.x; t0 -= rint(t0);
    float t1 = p_lo * q.x; t1 -= rint(t1);
    float t2 = p_hi * q.y; t2 -= rint(t2);
    float t3 = p_lo * q.y; t3 -= rint(t3);
    float t4 = pf   * q.z; t4 -= rint(t4);
    float f  = (t0 + t1) + (t2 + t3);
    f = f + t4;
    f -= rint(f);
    const float theta = f * 6.2831853071795864769f;
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    const float nx0 = x0 * c - x1 * s;
    const float nx1 = x1 * c + x0 * s;
    x0 = nx0;
    x1 = nx1;
}

#endif // MIMO_METAL_COMMON_H
