#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// ============================================================================
// Qwen4-35B-A3B Hand-Fused Metal 4 Engine (Apple M5 Max Neural Accelerators)
//   40 layers: 30 Gated DeltaNet SSM (il % 4 != 3) + 10 QSA Sparse Attention (il % 4 == 3)
//   4-stream Hyper-Connections (HC=4, LR=256), Layer-1 PLE (CPU-mmap Shard 2),
//   256-expert Top-8 MoE (Q4_K/Q5_K/Q6_K) + sigmoid-gated Shared Expert (Q8_0)
//   Shared DFlash-2 tap (`hc_stream_mean`) at layers [20, 24, 28, 32, 36]
// ============================================================================

constant uint E        = 2048;
constant uint HC       = 4;
constant uint HC_DIM   = 8192;
constant uint HC_LR    = 256;
constant uint GDN_HK   = 16;
constant uint GDN_HV   = 32;
constant uint GDN_HD   = 128;
constant uint GDN_CH   = 8192; // 16*128 + 16*128 + 32*128
constant uint GDN_Z    = 4096; // 32*128
constant uint GDN_K    = 4;
constant uint GDN_SNAP = 9;    // circular O(1) speculative rollback ring (pre-state + up to 8 verify tokens!)
constant uint QSA_NH   = 16;
constant uint QSA_NKV  = 2;
constant uint QSA_HD   = 256;
constant uint QSA_ROPE = 64;
constant uint IDX_NH   = 4;
constant uint IDX_HD   = 128;
constant uint KPOOL    = 4;
constant uint TOP_BLK  = 512;  // 512 * 4 = 2048 selected KV tokens!
constant uint N_EXP    = 256;
constant uint TOP_EXP  = 8;
constant uint FF_EXP   = 512;
constant uint SPLITS   = 16;

constant uint T_F32    = 0;
constant uint T_F16    = 1;
constant uint T_Q8_0   = 8;
constant uint T_Q4_K   = 12;
constant uint T_Q5_K   = 13;
constant uint T_Q6_K   = 14;
constant uint T_IQ4_NL = 20;
constant uint T_BF16   = 30;

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline float f16_load(device const uchar * p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}
inline float bf16_load(device const uchar * p) {
    return as_type<float>((uint(p[0]) | (uint(p[1]) << 8)) << 16);
}
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline float tg_sum(float v, threadgroup float * sh, ushort sg, ushort lane, ushort n_sg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = (lane < n_sg) ? sh[lane] : 0.0f;
    s = simd_sum(s);
    return s;
}

template <uint M_TOK>
inline void dot_q8_0_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    const uint nb = cols >> 5;
    const uint b_lane = lane >> 3;
    const uint g_lane = (lane & 7u) << 2;
    for (uint ib = 0; ib < nb; ib += 4u) {
        const uint bidx = ib + b_lane;
        if (bidx < nb) {
            device const uchar * b = row + bidx * 34u;
            const float d = f16_load(b);
            const packed_char4 q4 = *(device const packed_char4 *) (b + 2u + g_lane);
            const float4 wf = float4(q4) * d;
            const uint x_off = bidx * 32u + g_lane;
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                acc[t] += dot(wf, *(device const float4 *) (X + t * cols + x_off));
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_bf16_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    device const ushort * bp = (device const ushort *) row;
    for (uint i = lane * 4u; i < cols; i += 128u) {
        const float4 wf = float4(
            as_type<float>(uint(bp[i + 0u]) << 16),
            as_type<float>(uint(bp[i + 1u]) << 16),
            as_type<float>(uint(bp[i + 2u]) << 16),
            as_type<float>(uint(bp[i + 3u]) << 16)
        );
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            acc[t] += dot(wf, *(device const float4 *) (X + t * cols + i));
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_q6_k_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    const uint nb = cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 210u;
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const packed_uchar4 ql4 = *(device const packed_uchar4 *) (qlh + sub * 32u + l4);
        const packed_uchar4 qh4 = *(device const packed_uchar4 *) (qhh + l4);
        const float s_lo = d * float(sch[is + sh_lo]);
        const float s_hi = d * float(sch[is + sh_hi]);
        const float4 wlo = float4(
            int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
        ) * s_lo;
        const float4 whi = float4(
            int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
        ) * s_hi;
        const uint base = ib * 256u + x_lane;
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float * xt = X + t * cols + base;
            acc[t] += dot(wlo, *(device const float4 *) xt) + dot(whi, *(device const float4 *) (xt + 64u));
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_q8_0_m_nr2(
    device const uchar * row0, device const uchar * row1,
    device const float * X, uint cols, ushort lane,
    thread float (&acc0)[M_TOK], thread float (&acc1)[M_TOK]
) {
    const uint nb = cols >> 5;
    const uint b_lane = lane >> 3;
    const uint g_lane = (lane & 7u) << 2;
    for (uint ib = 0; ib < nb; ib += 4u) {
        const uint bidx = ib + b_lane;
        if (bidx < nb) {
            device const uchar * b0 = row0 + bidx * 34u;
            device const uchar * b1 = row1 + bidx * 34u;
            const float4 wf0 = float4(*(device const packed_char4 *) (b0 + 2u + g_lane)) * f16_load(b0);
            const float4 wf1 = float4(*(device const packed_char4 *) (b1 + 2u + g_lane)) * f16_load(b1);
            const uint x_off = bidx * 32u + g_lane;
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                const float4 xv = *(device const float4 *) (X + t * cols + x_off);
                acc0[t] += dot(wf0, xv);
                acc1[t] += dot(wf1, xv);
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) {
        acc0[t] = simd_sum(acc0[t]);
        acc1[t] = simd_sum(acc1[t]);
    }
}

template <uint M_TOK>
inline void dot_bf16_m_nr2(
    device const uchar * row0, device const uchar * row1,
    device const float * X, uint cols, ushort lane,
    thread float (&acc0)[M_TOK], thread float (&acc1)[M_TOK]
) {
    device const ushort * bp0 = (device const ushort *) row0;
    device const ushort * bp1 = (device const ushort *) row1;
    for (uint i = lane * 4u; i < cols; i += 128u) {
        const float4 wf0 = float4(
            as_type<float>(uint(bp0[i + 0u]) << 16), as_type<float>(uint(bp0[i + 1u]) << 16),
            as_type<float>(uint(bp0[i + 2u]) << 16), as_type<float>(uint(bp0[i + 3u]) << 16)
        );
        const float4 wf1 = float4(
            as_type<float>(uint(bp1[i + 0u]) << 16), as_type<float>(uint(bp1[i + 1u]) << 16),
            as_type<float>(uint(bp1[i + 2u]) << 16), as_type<float>(uint(bp1[i + 3u]) << 16)
        );
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            const float4 xv = *(device const float4 *) (X + t * cols + i);
            acc0[t] += dot(wf0, xv);
            acc1[t] += dot(wf1, xv);
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) {
        acc0[t] = simd_sum(acc0[t]);
        acc1[t] = simd_sum(acc1[t]);
    }
}

template <uint M_TOK>
inline void dot_q6_k_m_nr2(
    device const uchar * row0, device const uchar * row1,
    device const float * X, uint cols, ushort lane,
    thread float (&acc0)[M_TOK], thread float (&acc1)[M_TOK]
) {
    const uint nb = cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b0 = row0 + ib * 210u;
        device const uchar * b1 = row1 + ib * 210u;
        const float d0 = f16_load(b0 + 208u);
        const float d1 = f16_load(b1 + 208u);
        const packed_uchar4 ql0 = *(device const packed_uchar4 *) (b0 + half_i * 64u + sub * 32u + l4);
        const packed_uchar4 qh0 = *(device const packed_uchar4 *) (b0 + 128u + half_i * 32u + l4);
        device const int8_t * sc0 = (device const int8_t *) (b0 + 192u + half_i * 8u);
        const float4 wlo0 = float4(
            int((ql0.x & 0xFu) | (((qh0.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql0.y & 0xFu) | (((qh0.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql0.z & 0xFu) | (((qh0.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql0.w & 0xFu) | (((qh0.w >> sh_lo) & 3u) << 4)) - 32
        ) * (d0 * float(sc0[is + sh_lo]));
        const float4 whi0 = float4(
            int((ql0.x >> 4) | (((qh0.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql0.y >> 4) | (((qh0.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql0.z >> 4) | (((qh0.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql0.w >> 4) | (((qh0.w >> sh_hi) & 3u) << 4)) - 32
        ) * (d0 * float(sc0[is + sh_hi]));

        const packed_uchar4 ql1 = *(device const packed_uchar4 *) (b1 + half_i * 64u + sub * 32u + l4);
        const packed_uchar4 qh1 = *(device const packed_uchar4 *) (b1 + 128u + half_i * 32u + l4);
        device const int8_t * sc1 = (device const int8_t *) (b1 + 192u + half_i * 8u);
        const float4 wlo1 = float4(
            int((ql1.x & 0xFu) | (((qh1.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql1.y & 0xFu) | (((qh1.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql1.z & 0xFu) | (((qh1.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql1.w & 0xFu) | (((qh1.w >> sh_lo) & 3u) << 4)) - 32
        ) * (d1 * float(sc1[is + sh_lo]));
        const float4 whi1 = float4(
            int((ql1.x >> 4) | (((qh1.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql1.y >> 4) | (((qh1.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql1.z >> 4) | (((qh1.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql1.w >> 4) | (((qh1.w >> sh_hi) & 3u) << 4)) - 32
        ) * (d1 * float(sc1[is + sh_hi]));

        const uint base = ib * 256u + x_lane;
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float * xt = X + t * cols + base;
            const float4 xlo = *(device const float4 *) xt;
            const float4 xhi = *(device const float4 *) (xt + 64u);
            acc0[t] += dot(wlo0, xlo) + dot(whi0, xhi);
            acc1[t] += dot(wlo1, xlo) + dot(whi1, xhi);
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) {
        acc0[t] = simd_sum(acc0[t]);
        acc1[t] = simd_sum(acc1[t]);
    }
}

inline void qk45_scale_min(uint j, device const uchar * sc, thread float & s_out, thread float & m_out, float d, float dmin) {
    uint s, m;
    if (j < 4u) {
        s = sc[j] & 63u;
        m = sc[j + 4u] & 63u;
    } else {
        s = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        m = (sc[j + 4u] >> 4)   | ((sc[j]      >> 6) << 4);
    }
    s_out = d * float(s);
    m_out = dmin * float(m);
}

// Zero-shmem L1-cached vectorized Q4_K / Q5_K / Q6_K dot products (maximum GPU occupancy!)
inline float dot_q4_k_dev(device const uchar * row, device const float * x, uint cols, ushort lane) {
    const uint nb = cols >> 8;
    const uint g  = lane >> 3;
    const uint j4 = (lane & 7u) << 2;
    float sum = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 144u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        device const uchar * qs = b + 16u + g * 32u + j4;
        float d1, m1, d2, m2;
        qk45_scale_min(g * 2u + 0u, sc, d1, m1, d, dmin);
        qk45_scale_min(g * 2u + 1u, sc, d2, m2, d, dmin);
        const packed_uchar4 q4 = *(device const packed_uchar4 *) qs;
        const float4 wlo = float4(q4.x & 0xFu, q4.y & 0xFu, q4.z & 0xFu, q4.w & 0xFu) * d1 - m1;
        const float4 whi = float4(q4.x >> 4,   q4.y >> 4,   q4.z >> 4,   q4.w >> 4)   * d2 - m2;
        const uint x0 = ib * 256u + g * 64u + j4;
        sum += dot(wlo, *(device const float4 *) (x + x0));
        sum += dot(whi, *(device const float4 *) (x + x0 + 32u));
    }
    return simd_sum(sum);
}

inline float dot_q5_k_dev(device const uchar * row, device const float * x, uint cols, ushort lane) {
    const uint nb = cols >> 8;
    const uint g  = lane >> 3;
    const uint j4 = (lane & 7u) << 2;
    const uint sh1 = g * 2u;
    const uint sh2 = g * 2u + 1u;
    float sum = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 176u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        const packed_uchar4 h4 = *(device const packed_uchar4 *) (b + 16u + j4);
        const packed_uchar4 q4 = *(device const packed_uchar4 *) (b + 48u + g * 32u + j4);
        float d1, m1, d2, m2;
        qk45_scale_min(g * 2u + 0u, sc, d1, m1, d, dmin);
        qk45_scale_min(g * 2u + 1u, sc, d2, m2, d, dmin);
        const float4 wlo = float4(
            (q4.x & 0xFu) | (((h4.x >> sh1) & 1u) << 4),
            (q4.y & 0xFu) | (((h4.y >> sh1) & 1u) << 4),
            (q4.z & 0xFu) | (((h4.z >> sh1) & 1u) << 4),
            (q4.w & 0xFu) | (((h4.w >> sh1) & 1u) << 4)
        ) * d1 - m1;
        const float4 whi = float4(
            (q4.x >> 4) | (((h4.x >> sh2) & 1u) << 4),
            (q4.y >> 4) | (((h4.y >> sh2) & 1u) << 4),
            (q4.z >> 4) | (((h4.z >> sh2) & 1u) << 4),
            (q4.w >> 4) | (((h4.w >> sh2) & 1u) << 4)
        ) * d2 - m2;
        const uint x0 = ib * 256u + g * 64u + j4;
        sum += dot(wlo, *(device const float4 *) (x + x0));
        sum += dot(whi, *(device const float4 *) (x + x0 + 32u));
    }
    return simd_sum(sum);
}

inline float dot_q6_k_dev(device const uchar * row, device const float * x, uint cols, ushort lane) {
    const uint nb = cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    float sum = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 210u;
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const packed_uchar4 ql4 = *(device const packed_uchar4 *) (qlh + sub * 32u + l4);
        const packed_uchar4 qh4 = *(device const packed_uchar4 *) (qhh + l4);
        const float s_lo = d * float(sch[is + sh_lo]);
        const float s_hi = d * float(sch[is + sh_hi]);
        const float4 wlo = float4(
            int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
        ) * s_lo;
        const float4 whi = float4(
            int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
        ) * s_hi;
        device const float * xp = x + ib * 256u + x_lane;
        sum += dot(wlo, *(device const float4 *) xp) + dot(whi, *(device const float4 *) (xp + 64u));
    }
    return simd_sum(sum);
}

inline float dot_exp_dev(uint ty, device const uchar * row, device const float * x, uint cols, ushort lane) {
    if (ty == T_Q4_K) return dot_q4_k_dev(row, x, cols, lane);
    if (ty == T_Q5_K) return dot_q5_k_dev(row, x, cols, lane);
    return dot_q6_k_dev(row, x, cols, lane);
}

// Compile-time unrolled multi-token expert dot products (C in {1, 2, 4}: ZERO register spill!)
template <uint C>
inline void dot_q4_k_dev_c(device const uchar * row, device const float * const thread * xs, uint cols, ushort lane, thread float * out) {
    const uint nb = cols >> 8;
    const uint g  = lane >> 3;
    const uint j4 = (lane & 7u) << 2;
    float sum[C];
    #pragma unroll
    for (uint c = 0; c < C; c++) sum[c] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 144u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        device const uchar * qs = b + 16u + g * 32u + j4;
        float d1, m1, d2, m2;
        qk45_scale_min(g * 2u + 0u, sc, d1, m1, d, dmin);
        qk45_scale_min(g * 2u + 1u, sc, d2, m2, d, dmin);
        const packed_uchar4 q4 = *(device const packed_uchar4 *) qs;
        const float4 wlo = float4(q4.x & 0xFu, q4.y & 0xFu, q4.z & 0xFu, q4.w & 0xFu) * d1 - m1;
        const float4 whi = float4(q4.x >> 4,   q4.y >> 4,   q4.z >> 4,   q4.w >> 4)   * d2 - m2;
        const uint x0 = ib * 256u + g * 64u + j4;
        #pragma unroll
        for (uint c = 0; c < C; c++) {
            sum[c] += dot(wlo, *(device const float4 *) (xs[c] + x0));
            sum[c] += dot(whi, *(device const float4 *) (xs[c] + x0 + 32u));
        }
    }
    #pragma unroll
    for (uint c = 0; c < C; c++) out[c] = simd_sum(sum[c]);
}

template <uint C>
inline void dot_q5_k_dev_c(device const uchar * row, device const float * const thread * xs, uint cols, ushort lane, thread float * out) {
    const uint nb = cols >> 8;
    const uint g  = lane >> 3;
    const uint j4 = (lane & 7u) << 2;
    const uint sh1 = g * 2u;
    const uint sh2 = g * 2u + 1u;
    float sum[C];
    #pragma unroll
    for (uint c = 0; c < C; c++) sum[c] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 176u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        const packed_uchar4 h4 = *(device const packed_uchar4 *) (b + 16u + j4);
        const packed_uchar4 q4 = *(device const packed_uchar4 *) (b + 48u + g * 32u + j4);
        float d1, m1, d2, m2;
        qk45_scale_min(g * 2u + 0u, sc, d1, m1, d, dmin);
        qk45_scale_min(g * 2u + 1u, sc, d2, m2, d, dmin);
        const float4 wlo = float4(
            (q4.x & 0xFu) | (((h4.x >> sh1) & 1u) << 4),
            (q4.y & 0xFu) | (((h4.y >> sh1) & 1u) << 4),
            (q4.z & 0xFu) | (((h4.z >> sh1) & 1u) << 4),
            (q4.w & 0xFu) | (((h4.w >> sh1) & 1u) << 4)
        ) * d1 - m1;
        const float4 whi = float4(
            (q4.x >> 4) | (((h4.x >> sh2) & 1u) << 4),
            (q4.y >> 4) | (((h4.y >> sh2) & 1u) << 4),
            (q4.z >> 4) | (((h4.z >> sh2) & 1u) << 4),
            (q4.w >> 4) | (((h4.w >> sh2) & 1u) << 4)
        ) * d2 - m2;
        const uint x0 = ib * 256u + g * 64u + j4;
        #pragma unroll
        for (uint c = 0; c < C; c++) {
            sum[c] += dot(wlo, *(device const float4 *) (xs[c] + x0));
            sum[c] += dot(whi, *(device const float4 *) (xs[c] + x0 + 32u));
        }
    }
    #pragma unroll
    for (uint c = 0; c < C; c++) out[c] = simd_sum(sum[c]);
}

template <uint C>
inline void dot_q6_k_dev_c(device const uchar * row, device const float * const thread * xs, uint cols, ushort lane, thread float * out) {
    const uint nb = cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    float sum[C];
    #pragma unroll
    for (uint c = 0; c < C; c++) sum[c] = 0.0f;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 210u;
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const packed_uchar4 ql4 = *(device const packed_uchar4 *) (qlh + sub * 32u + l4);
        const packed_uchar4 qh4 = *(device const packed_uchar4 *) (qhh + l4);
        const float s_lo = d * float(sch[is + sh_lo]);
        const float s_hi = d * float(sch[is + sh_hi]);
        const float4 wlo = float4(
            int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
        ) * s_lo;
        const float4 whi = float4(
            int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
        ) * s_hi;
        const uint x0 = ib * 256u + x_lane;
        #pragma unroll
        for (uint c = 0; c < C; c++) {
            device const float * xp = xs[c] + x0;
            sum[c] += dot(wlo, *(device const float4 *) xp) + dot(whi, *(device const float4 *) (xp + 64u));
        }
    }
    #pragma unroll
    for (uint c = 0; c < C; c++) out[c] = simd_sum(sum[c]);
}

template <uint C>
inline void dot_exp_dev_c(uint ty, device const uchar * row, device const float * const thread * xs, uint cols, ushort lane, thread float * out) {
    if (ty == T_Q4_K) { dot_q4_k_dev_c<C>(row, xs, cols, lane, out); return; }
    if (ty == T_Q5_K) { dot_q5_k_dev_c<C>(row, xs, cols, lane, out); return; }
    dot_q6_k_dev_c<C>(row, xs, cols, lane, out);
}

inline void dot_exp_dev_n(uint ty, device const uchar * row, device const float * const thread * xs, uint cnt, uint cols, ushort lane, thread float * out) {
    if (cnt == 1u) { dot_exp_dev_c<1u>(ty, row, xs, cols, lane, out); }
    else if (cnt == 2u) { dot_exp_dev_c<2u>(ty, row, xs, cols, lane, out); }
    else if (cnt == 3u) { dot_exp_dev_c<3u>(ty, row, xs, cols, lane, out); }
    else { dot_exp_dev_c<4u>(ty, row, xs, cols, lane, out); }
}

// ---- Metal 4 Neural Accelerator Batched GEMM (MT_NRA=32, MT_NRB=16, MT_BK=128, 8 KiB shmem) ----
#define MT_NRA 32
#define MT_NRB 16
#define MT_BK  128

template <uint WTYPE>
inline void q4_deq32_tg(device const uchar * wrow, uint k, threadgroup half4 * dst, bool valid) {
    if (!valid) {
        for (uint j = 0; j < 8u; j++) dst[j] = half4(0.0h);
        return;
    }
    if constexpr (WTYPE == T_Q8_0) {
        device const uchar * b = wrow + (k >> 5) * 34u;
        const half d = as_type<half>(ushort(uint(b[0]) | (uint(b[1]) << 8)));
        device const packed_char4 * qs = (device const packed_char4 *) (b + 2u);
        for (uint j = 0; j < 8u; j++) dst[j] = half4(qs[j]) * d;
    } else if constexpr (WTYPE == T_BF16) {
        device const ushort * bp = (device const ushort *) (wrow + k * 2u);
        for (uint j = 0; j < 8u; j++) {
            dst[j] = half4(
                as_type<float>(uint(bp[j * 4u + 0u]) << 16),
                as_type<float>(uint(bp[j * 4u + 1u]) << 16),
                as_type<float>(uint(bp[j * 4u + 2u]) << 16),
                as_type<float>(uint(bp[j * 4u + 3u]) << 16)
            );
        }
    } else if constexpr (WTYPE == T_Q4_K) {
        const uint ib = k >> 8;
        const uint sub = (k & 255u) >> 5;
        const uint g = sub >> 1;
        const bool hi = (sub & 1u) != 0u;
        device const uchar * b = wrow + ib * 144u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        float d1, m1;
        qk45_scale_min(sub, sc, d1, m1, d, dmin);
        device const uchar * qs = b + 16u + g * 32u;
        for (uint j = 0; j < 8u; j++) {
            const packed_uchar4 q4 = *(device const packed_uchar4 *) (qs + j * 4u);
            const float4 qv = hi
                ? float4(q4.x >> 4, q4.y >> 4, q4.z >> 4, q4.w >> 4)
                : float4(q4.x & 0xFu, q4.y & 0xFu, q4.z & 0xFu, q4.w & 0xFu);
            dst[j] = half4(qv * d1 - m1);
        }
    } else if constexpr (WTYPE == T_Q5_K) {
        const uint ib = k >> 8;
        const uint sub = (k & 255u) >> 5;
        const uint g = sub >> 1;
        const bool hi = (sub & 1u) != 0u;
        device const uchar * b = wrow + ib * 176u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        device const uchar * sc = b + 4u;
        float d1, m1;
        qk45_scale_min(sub, sc, d1, m1, d, dmin);
        device const uchar * qh = b + 16u;
        device const uchar * qs = b + 48u + g * 32u;
        for (uint j = 0; j < 8u; j++) {
            const packed_uchar4 h4 = *(device const packed_uchar4 *) (qh + j * 4u);
            const packed_uchar4 q4 = *(device const packed_uchar4 *) (qs + j * 4u);
            const float4 qv = hi
                ? float4(
                    (q4.x >> 4) | (((h4.x >> sub) & 1u) << 4),
                    (q4.y >> 4) | (((h4.y >> sub) & 1u) << 4),
                    (q4.z >> 4) | (((h4.z >> sub) & 1u) << 4),
                    (q4.w >> 4) | (((h4.w >> sub) & 1u) << 4))
                : float4(
                    (q4.x & 0xFu) | (((h4.x >> sub) & 1u) << 4),
                    (q4.y & 0xFu) | (((h4.y >> sub) & 1u) << 4),
                    (q4.z & 0xFu) | (((h4.z >> sub) & 1u) << 4),
                    (q4.w & 0xFu) | (((h4.w >> sub) & 1u) << 4));
            dst[j] = half4(qv * d1 - m1);
        }
    } else if constexpr (WTYPE == T_Q6_K) {
        const uint ib = k >> 8;
        const uint in_blk = k & 255u;
        device const uchar * b = wrow + ib * 210u;
        const uint half_i = in_blk >> 7;        // 0 or 1
        const uint sub = (in_blk >> 5) & 3u;    // 0, 1, 2, 3 (each 32 elems)
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const uint ql_off = (sub & 1u) ? 32u : 0u;
        const bool hi_nib = (sub >= 2u);
        const uint qh_sh  = sub * 2u;
        const uint sc_base = sub * 2u;
        for (uint j = 0; j < 8u; j++) {
            const uint l0 = j * 4u;
            const float sc0 = d * float(sch[sc_base + (l0 >> 4)]);
            float4 v;
            for (uint t = 0; t < 4u; t++) {
                const uint l = l0 + t;
                const uchar qlv = qlh[ql_off + l];
                const uint lo4 = hi_nib ? (qlv >> 4) : (qlv & 0xFu);
                const uint hi2 = (qhh[l] >> qh_sh) & 3u;
                v[t] = sc0 * float(int(lo4 | (hi2 << 4)) - 32);
            }
            dst[j] = half4(v);
        }
    } else {
        // F32 fallback
        device const float4 * fp = (device const float4 *) (wrow + k * 4u);
        for (uint j = 0; j < 8u; j++) dst[j] = half4(fp[j]);
    }
}

struct GemmArgs {
    uint w_lo, w_hi, row_bytes, ty;
    uint in_off, out_off, rows, cols, m_total;
    uint inj_off, hc_post; // hc_post: 0=normal, 1=hc_lo_silu, 2=hc_lo_silu+inj
};

// Compile-time unrolled register-only Multi-M GEMV (NR=1 -> 4 rows/TG for full 40-core M5 Max occupancy!)
// Optional fused hc_lo_silu + inject epilogue eliminates 81 barriers/forward!
// Grid: (ceil(rows/4), 1, 1), TG = 128
template <uint M_TOK>
kernel void k_q4_gemv_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant GemmArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid * 4u + sg;
    if (r >= a.rows) return;
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrow = W + w_base + ulong(r) * ulong(a.row_bytes);
    device const float * X = A + a.in_off;
    float acc[M_TOK];
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;
    if (a.ty == T_Q8_0) dot_q8_0_m<M_TOK>(wrow, X, a.cols, lane, acc);
    else dot_bf16_m<M_TOK>(wrow, X, a.cols, lane, acc);
    if (lane == 0) {
        if (a.hc_post == 0u) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) A[a.out_off + t * a.rows + r] = acc[t];
        } else if (r < HC_LR) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                const float v = acc[t] * 0.25f;
                A[a.out_off + t * HC_LR + r] = v * sigm(v);
            }
        } else if (a.hc_post == 2u) {
            const uint ir = r - HC_LR;
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) A[a.inj_off + t * HC + ir] = acc[t] * 0.25f;
        }
    }
}
template [[host_name("k_q4_gemv_m1")]] kernel void k_q4_gemv_t<1u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m2")]] kernel void k_q4_gemv_t<2u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m3")]] kernel void k_q4_gemv_t<3u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m4")]] kernel void k_q4_gemv_t<4u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m5")]] kernel void k_q4_gemv_t<5u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m6")]] kernel void k_q4_gemv_t<6u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m7")]] kernel void k_q4_gemv_t<7u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_gemv_m8")]] kernel void k_q4_gemv_t<8u>(device const uchar *, device float *, constant GemmArgs &, uint, ushort, ushort);

// Fused HC Up GEMV (Q8_0, cols=256) + 4-stream sigmoid collapse -> A_CUR (-81 barriers & zero A_HC_GATE traffic!)
// Grid: (E / 4 = 512, 1, 1), TG = 128
struct HcUpMixArgs { uint w_lo, w_hi, row_bytes, in_lo_off, xn_off, out_off; };

template <uint M_TOK>
kernel void k_q4_hc_up_mix_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant HcUpMixArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid * 4u + sg;
    if (r >= E) return;
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const float * X_lo = A + a.in_lo_off;
    float out_acc[M_TOK];
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) out_acc[t] = 0.0f;

    #pragma unroll
    for (uint s = 0; s < HC; s++) {
        device const uchar * wrow = W + w_base + ulong(s * E + r) * ulong(a.row_bytes);
        float g[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) g[t] = 0.0f;
        dot_q8_0_m<M_TOK>(wrow, X_lo, HC_LR, lane, g);
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                out_acc[t] += A[a.xn_off + t * HC_DIM + s * E + r] * sigm(g[t]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) A[a.out_off + t * E + r] = out_acc[t] * 0.25f;
    }
}
template [[host_name("k_q4_hc_up_mix_m1")]] kernel void k_q4_hc_up_mix_t<1u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m2")]] kernel void k_q4_hc_up_mix_t<2u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m3")]] kernel void k_q4_hc_up_mix_t<3u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m4")]] kernel void k_q4_hc_up_mix_t<4u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m5")]] kernel void k_q4_hc_up_mix_t<5u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m6")]] kernel void k_q4_hc_up_mix_t<6u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m7")]] kernel void k_q4_hc_up_mix_t<7u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);
template [[host_name("k_q4_hc_up_mix_m8")]] kernel void k_q4_hc_up_mix_t<8u>(device const uchar *, device float *, constant HcUpMixArgs &, uint, ushort, ushort);

// Fast F32 -> F16 slab conversion for native FP16xFP16 dense matmul2d prefill!
struct F32ToF16Args { uint in_off, out_h_off, n4; };
kernel void k_q4_f32_to_f16(
    device float * A [[buffer(2)]],
    constant F32ToF16Args & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= a.n4) return;
    ((device half4 *) (A + a.out_h_off))[idx] = half4(((device const float4 *) (A + a.in_off))[idx]);
}

template <uint WTYPE, bool TO_LOGITS, int NRB>
inline void q4_gemm_mt_impl(
    device const uchar * W,
    device float * A,
    device float * L,
    constant GemmArgs & a,
    threadgroup half * sa,
    uint2 gid,
    ushort tid
) {
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    const int M = int(a.rows);
    const int N = int(a.m_total);
    const int K = int(a.cols);
    const int ra = int(gid.x) * MT_NRA;
    const int rb = int(gid.y) * NRB;

    const uint wr = uint(tid) >> 2;
    const uint wk = (uint(tid) & 3u) << 5;
    const bool wvalid = (ra + int(wr)) < M;
    device const uchar * wrow = W + w_base + ulong(min(ra + int(wr), M - 1)) * ulong(a.row_bytes);

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    device float * ptrB = A + a.in_off;
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MT_BK) {
        q4_deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(ptrB + ulong(rb) * ulong(K) + ulong(k0), dextents<int32_t, 2>(MT_BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(MT_NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    device float * dst_base = TO_LOGITS ? L : (A + a.out_off);
    auto tC = tensor(dst_base + ulong(rb) * ulong(M) + ulong(ra), dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tC);
}

kernel void k_q4_gemm_mt_q8_0(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_gemm_mt_impl<T_Q8_0, false, 16>(W, A, L, a, sa, gid, tid);
}
kernel void k_q4_gemm_mt_bf16(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_gemm_mt_impl<T_BF16, false, 16>(W, A, L, a, sa, gid, tid);
}
kernel void k_q4_gemm_mt64_q8_0(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_gemm_mt_impl<T_Q8_0, false, 64>(W, A, L, a, sa, gid, tid);
}
kernel void k_q4_gemm_mt64_bf16(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_gemm_mt_impl<T_BF16, false, 64>(W, A, L, a, sa, gid, tid);
}
kernel void k_q4_lm_mt_q6k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_gemm_mt_impl<T_Q6_K, true, 16>(W, A, L, a, sa, gid, tid);
}
// Compile-time unrolled Multi-M Q6_K LM Head GEMV (NR=2 for M<=4 -> 8 rows/TG, 2x less X traffic!)
template <uint M_TOK, uint NR>
kernel void k_q4_lm_gemv_q6k_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device float * L [[buffer(4)]],
    constant GemmArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = (gid * 4u + sg) * NR;
    if (r0 >= a.rows) return;
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrow0 = W + w_base + ulong(r0) * ulong(a.row_bytes);
    device const float * X = A + a.in_off;
    if (NR == 2u) {
        const bool has_r1 = (r0 + 1u) < a.rows;
        device const uchar * wrow1 = has_r1 ? (wrow0 + ulong(a.row_bytes)) : wrow0;
        float acc0[M_TOK], acc1[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        dot_q6_k_m_nr2<M_TOK>(wrow0, wrow1, X, a.cols, lane, acc0, acc1);
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                L[t * a.rows + r0] = acc0[t];
                if (has_r1) L[t * a.rows + r0 + 1u] = acc1[t];
            }
        }
    } else {
        float acc[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;
        dot_q6_k_m<M_TOK>(wrow0, X, a.cols, lane, acc);
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) L[t * a.rows + r0] = acc[t];
        }
    }
}
template [[host_name("k_q4_lm_q6k_m1")]] kernel void k_q4_lm_gemv_q6k_t<1u, 2u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m2")]] kernel void k_q4_lm_gemv_q6k_t<2u, 2u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m3")]] kernel void k_q4_lm_gemv_q6k_t<3u, 2u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m4")]] kernel void k_q4_lm_gemv_q6k_t<4u, 2u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m5")]] kernel void k_q4_lm_gemv_q6k_t<5u, 1u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m6")]] kernel void k_q4_lm_gemv_q6k_t<6u, 1u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m7")]] kernel void k_q4_lm_gemv_q6k_t<7u, 1u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_q4_lm_q6k_m8")]] kernel void k_q4_lm_gemv_q6k_t<8u, 1u>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);

// ---- 1. Batched IQ4_NL Token Embed -> Broadcast to 4 Hyper-Connection Streams [M, 4, E] ----
struct EmbedArgs { uint emb_lo, emb_hi, row_bytes, out_off; };

kernel void k_q4_embed_hc(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device const uint * TOKS [[buffer(6)]],
    constant EmbedArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint tok = TOKS[m];
    const ulong base = ((ulong(a.emb_hi) << 32) | ulong(a.emb_lo)) + (ulong)tok * (ulong)a.row_bytes;
    device const uchar * row = W + base;
    device float * dst = A + a.out_off + m * HC_DIM;
    // E = 2048 -> 64 IQ4_NL blocks of 32 elems; TG = 256 -> each thread decodes 8 elems!
    for (uint idx = tid; idx < E; idx += 256u) {
        const uint ib = idx >> 5;
        const uint j  = idx & 31u;
        device const uchar * blk = row + ib * 18u;
        const float d = f16_load(blk);
        const uchar qb = blk[2u + (j & 15u)];
        const uint nib = (j < 16u) ? (qb & 0xFu) : (qb >> 4);
        const float val = d * float(KVALUES_IQ4NL[nib]);
        dst[0u * E + idx] = val;
        dst[1u * E + idx] = val;
        dst[2u * E + idx] = val;
        dst[3u * E + idx] = val;
    }
}

// ---- 2. DFlash-2 Tap: `hc_stream_mean(res_hc)` -> token-major tap_buf[m, tap_idx, E] ----
struct TapArgs { uint src_off, tap_idx, n_taps; };

kernel void k_q4_hc_tap(
    device const float * A [[buffer(2)]],
    device float * TAP [[buffer(7)]],
    constant TapArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    device const float * src = A + a.src_off + m * HC_DIM;
    device float * dst = TAP + (m * a.n_taps + a.tap_idx) * E;
    for (uint i = tid; i < E; i += 256u) {
        dst[i] = 0.25f * (src[i] + src[E + i] + src[2u * E + i] + src[3u * E + i]);
    }
}

// ---- 3. 4-Stream Hyper-Connections: Grouped RMSNorm -> Down/Inject -> SiLU -> Up -> Gated Mean ----
struct HcNormArgs { uint in_off, out_off, w_off; float eps; };

// Grid: (HC=4, M, 1), TG = 256
kernel void k_q4_hc_norm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant HcNormArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint s = gid.x; // 0..3
    const uint m = gid.y;
    device const float * x = A + a.in_off + m * HC_DIM + s * E;
    device const float * w = (device const float *) (PB + a.w_off) + s * E;
    device float * y = A + a.out_off + m * HC_DIM + s * E;
    float ss = 0.0f;
    for (uint i = tid; i < E; i += 256u) { float v = x[i]; ss += v * v; }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(E) + a.eps);
    for (uint i = tid; i < E; i += 256u) y[i] = x[i] * r * w[i];
}

// Scale lo_inject by 1/4, copy inject[4] to inj_off, apply SiLU to lo[256] -> lo_off. Grid: (M, 1, 1), TG = 256
struct HcLoArgs { uint src_off, lo_off, inj_off, has_inj; };

kernel void k_q4_hc_lo_silu(
    device float * A [[buffer(2)]],
    constant HcLoArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint stride = a.has_inj ? (HC_LR + HC) : HC_LR;
    device const float * src = A + a.src_off + m * stride;
    const float v = src[tid] * 0.25f;
    A[a.lo_off + m * HC_LR + tid] = v * sigm(v);
    if (a.has_inj != 0u && tid < HC) {
        A[a.inj_off + m * HC + tid] = src[HC_LR + tid] * 0.25f;
    }
}

// Collapse 4 streams: mixed[i] = 0.25 * sum_s (xn[s, i] * sigmoid(gate[s, i])). Grid: (M, 1, 1), TG = 256
struct HcMixOutArgs { uint xn_off, gate_off, out_off; };

kernel void k_q4_hc_mix_out(
    device float * A [[buffer(2)]],
    constant HcMixOutArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    device const float * xn = A + a.xn_off + m * HC_DIM;
    device const float * g  = A + a.gate_off + m * HC_DIM;
    device float * dst = A + a.out_off + m * E;
    for (uint i = tid; i < E; i += 256u) {
        float acc = 0.0f;
        for (uint s = 0; s < HC; s++) {
            const uint idx = s * E + i;
            acc += xn[idx] * sigm(g[idx]);
        }
        dst[i] = acc * 0.25f;
    }
}

// Fused HC Combine + Optional Next HC RMSNorm (keeps updated stream in 8 registers, ZERO res_hc re-read!)
// Grid: (HC=4, M, 1), TG = 256
struct HcCombNormArgs { uint res_off, blk_off, inj_off, norm_out_off, w_off, do_norm; float eps; };

kernel void k_q4_hc_combine_norm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant HcCombNormArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint s = gid.x;
    const uint m = gid.y;
    device float * res = A + a.res_off + m * HC_DIM + s * E;
    device const float * blk = A + a.blk_off + m * E;
    const float inj_w = 2.0f * sigm(A[a.inj_off + m * HC + s]);

    float r_loc[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; k++) {
        const uint i = k * 256u + uint(tid);
        const float v = res[i] + blk[i] * inj_w;
        res[i] = v;
        r_loc[k] = v;
        ss += v * v;
    }
    if (a.do_norm != 0u) {
        ss = tg_sum(ss, sh, sg, lane, 8);
        const float r = rsqrt(ss / float(E) + a.eps);
        device const float * w = (device const float *) (PB + a.w_off) + s * E;
        device float * y = A + a.norm_out_off + m * HC_DIM + s * E;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            const uint i = k * 256u + uint(tid);
            y[i] = r_loc[k] * r * w[i];
        }
    }
}

// Fused MoE Exact Reduce + HC Combine + Optional Next HC RMSNorm (-2 barriers/layer & zero A_BLK_OUT traffic!)
// Grid: (HC=4, M, 1), TG = 256
struct MoeReduceHcArgs {
    uint exp_out_off, exp_inv_off, exp_w_off, shexp_out_off, sh_val_off;
    uint res_off, inj_off, norm_out_off, w_off, do_norm;
    float eps;
};

kernel void k_q4_moe_reduce_hc_combine_norm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant MoeReduceHcArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint s = gid.x;
    const uint m = gid.y;
    device const uint  * einv_p = ((device const uint *) (A + a.exp_inv_off)) + m * TOP_EXP;
    device const float * ews_p  = A + a.exp_w_off + m * TOP_EXP;
    uint einv[TOP_EXP];
    float ews[TOP_EXP];
    #pragma unroll
    for (uint slot = 0; slot < TOP_EXP; slot++) {
        einv[slot] = einv_p[slot];
        ews[slot]  = ews_p[slot];
    }
    const float sh_val = A[a.sh_val_off + m];
    const float inj_w  = 2.0f * sigm(A[a.inj_off + m * HC + s]);
    device const float * sh_out = A + a.shexp_out_off + m * E;
    device float * res = A + a.res_off + m * HC_DIM + s * E;

    float r_loc[8];
    float ss = 0.0f;
    for (uint k = 0; k < 8u; k++) {
        const uint i = k * 256u + uint(tid);
        float acc = 0.0f;
        #pragma unroll
        for (uint slot = 0; slot < TOP_EXP; slot++) {
            acc += A[a.exp_out_off + ulong(einv[slot]) * E + i] * ews[slot];
        }
        const float blk = acc + sh_val * sh_out[i];
        const float v = res[i] + blk * inj_w;
        res[i] = v;
        r_loc[k] = v;
        ss += v * v;
    }
    if (a.do_norm != 0u) {
        ss = tg_sum(ss, sh, sg, lane, 8);
        const float r = rsqrt(ss / float(E) + a.eps);
        device const float * w = (device const float *) (PB + a.w_off) + s * E;
        device float * y = A + a.norm_out_off + m * HC_DIM + s * E;
        #pragma unroll
        for (uint k = 0; k < 8u; k++) {
            const uint i = k * 256u + uint(tid);
            y[i] = r_loc[k] * r * w[i];
        }
    }
}

// ---- 4. Layer-1 PLE Gate + Dilated Causal Depthwise Conv (kern=4, dil=3, hist=9) + Snapshot Ring ----
struct PleGateArgs {
    uint res_off, key_off, val_off, gated_off, norm_off;
    uint nk_off, nq_off, nc_off;
    float eps;
};

// Grid: (HC=4, M, 1), TG = 256
kernel void k_q4_ple_gate(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant PleGateArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint s = gid.x;
    const uint m = gid.y;
    device const float * key = A + a.key_off + m * HC_DIM + s * E;
    device const float * qry = A + a.res_off + m * HC_DIM + s * E;
    device const float * val = A + a.val_off + m * E;
    device const float * wk = (device const float *) (PB + a.nk_off) + s * E;
    device const float * wq = (device const float *) (PB + a.nq_off) + s * E;
    device const float * wc = (device const float *) (PB + a.nc_off) + s * E;
    device float * g_dst = A + a.gated_off + m * HC_DIM + s * E;
    device float * n_dst = A + a.norm_off  + m * HC_DIM + s * E;

    float ssk = 0.0f, ssq = 0.0f;
    for (uint i = tid; i < E; i += 256u) {
        ssk += key[i] * key[i];
        ssq += qry[i] * qry[i];
    }
    const float rk = rsqrt(tg_sum(ssk, sh, sg, lane, 8) / float(E) + a.eps);
    const float rq = rsqrt(tg_sum(ssq, sh, sg, lane, 8) / float(E) + a.eps);

    float dot_kq = 0.0f;
    for (uint i = tid; i < E; i += 256u) {
        dot_kq += (key[i] * rk * wk[i]) * (qry[i] * rq * wq[i]);
    }
    const float sc = tg_sum(dot_kq, sh, sg, lane, 8) * (1.0f / sqrt(float(E)));
    const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
    const float gate = sigm(sgn * sqrt(max(fabs(sc), 1e-6f)));

    float ssg = 0.0f;
    for (uint i = tid; i < E; i += 256u) {
        const float gv = val[i] * gate;
        g_dst[i] = gv;
        ssg += gv * gv;
    }
    const float rg = rsqrt(tg_sum(ssg, sh, sg, lane, 8) / float(E) + a.eps);
    for (uint i = tid; i < E; i += 256u) {
        n_dst[i] = g_dst[i] * rg * wc[i];
    }
}

struct PleConvArgs {
    uint res_off, gated_off, norm_off, conv_w_off;
    uint m_tokens, read_slot, save_snaps;
};

// PLE dilated conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out.
// Buffer 8 = PLE conv history snapshots: [GDN_SNAP, 9, HC_DIM] floats!
// Grid: (HC_DIM / 256 = 32, 1, 1), TG = 256
kernel void k_q4_ple_conv_add(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device float * PLE_HIST [[buffer(8)]],
    constant PleConvArgs & a [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= HC_DIM) return;
    // w layout in GGUF: [kern=4, 1, hc_dim] -> channel c has 4 weights at c*4 + 0..3
    device const float * w = (device const float *) (PB + a.conv_w_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const uint snap_stride = 9u * HC_DIM;
    device const float * h_in = PLE_HIST + a.read_slot * snap_stride;

    float ring[9];
    for (uint k = 0; k < 9u; k++) ring[k] = h_in[k * HC_DIM + c];

    for (uint t = 0; t < a.m_tokens; t++) {
        const float x_cur = A[a.norm_off + t * HC_DIM + c];
        // out = w0*x[t-9] + w1*x[t-6] + w2*x[t-3] + w3*x[t]
        const float y = w0 * ring[0] + w1 * ring[3] + w2 * ring[6] + w3 * x_cur;
        const float ys = y * sigm(y);
        A[a.res_off + t * HC_DIM + c] += A[a.gated_off + t * HC_DIM + c] + ys;

        for (uint k = 0; k < 8u; k++) ring[k] = ring[k + 1u];
        ring[8] = x_cur;

        if (a.save_snaps != 0u && t < 8u) {
            const uint ws = (a.read_slot + 1u + t) % GDN_SNAP;
            device float * h_out = PLE_HIST + ws * snap_stride;
            for (uint k = 0; k < 9u; k++) h_out[k * HC_DIM + c] = ring[k];
        }
    }
    if (a.save_snaps == 0u) {
        device float * h_out = PLE_HIST + a.read_slot * snap_stride;
        for (uint k = 0; k < 9u; k++) h_out[k * HC_DIM + c] = ring[k];
    }
}

// ---- 5. 30 Gated DeltaNet SSM Layers (Causal Conv1d + SiLU + L2-Norm + Delta Recurrence + Gated RMSNorm) ----
struct GdnConvArgs {
    uint qkvz_off, conv_out_off, ba_off, g_off, b_off;
    uint conv_w_off, dt_off, a_off;
    uint layer_idx, m_tokens, read_slot, save_snaps, write_bank;
};

constant uint GDN_PEND_STRIDE = GDN_CH + 2u * GDN_HV; // 8256 floats per pending verify token!
constant ulong GDN_PEND_BANK_ELEMS = ulong(30u) * 8u * ulong(GDN_PEND_STRIDE);

// Buffer 9 = GDN conv state: [30, GDN_SNAP, 3, GDN_CH] floats
// Buffer 13 = Ping-pong GDN pending replay inputs: [2, 30, 8, GDN_PEND_STRIDE] floats (15.12 MiB total!)
// Grid: (GDN_CH / 256 = 32, 1, 1), TG = 256
kernel void k_q4_gdn_conv(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device float * GDN_CONV [[buffer(9)]],
    device float * GDN_PEND [[buffer(13)]],
    constant GdnConvArgs & a [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= GDN_CH) return;
    device const float * w = (device const float *) (PB + a.conv_w_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const ulong layer_stride = ulong(GDN_SNAP) * 3u * GDN_CH;
    const ulong snap_stride  = 3u * GDN_CH;
    device float * layer_buf = GDN_CONV + ulong(a.layer_idx) * layer_stride;
    device const float * s_in = layer_buf + ulong(a.read_slot) * snap_stride;
    device float * pend_layer = GDN_PEND + ulong(a.write_bank) * GDN_PEND_BANK_ELEMS + ulong(a.layer_idx) * 8u * ulong(GDN_PEND_STRIDE);

    float h0 = s_in[0u * GDN_CH + c];
    float h1 = s_in[1u * GDN_CH + c];
    float h2 = s_in[2u * GDN_CH + c];

    for (uint t = 0; t < a.m_tokens; t++) {
        const float x_cur = A[a.qkvz_off + t * (GDN_CH + GDN_Z) + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_cur;
        const float ys = y * sigm(y);
        A[a.conv_out_off + t * GDN_CH + c] = ys;
        h0 = h1; h1 = h2; h2 = x_cur;
        if (a.save_snaps != 0u && t < 8u) {
            pend_layer[ulong(t) * GDN_PEND_STRIDE + c] = ys;
            const uint ws = (a.read_slot + 1u + t) % GDN_SNAP;
            device float * s_out = layer_buf + ulong(ws) * snap_stride;
            s_out[0u * GDN_CH + c] = h0;
            s_out[1u * GDN_CH + c] = h1;
            s_out[2u * GDN_CH + c] = h2;
        }
    }
    if (a.save_snaps == 0u) {
        device float * s_out = layer_buf + ulong(a.read_slot) * snap_stride;
        s_out[0u * GDN_CH + c] = h0;
        s_out[1u * GDN_CH + c] = h1;
        s_out[2u * GDN_CH + c] = h2;
    }

    // Compute beta = sigmoid(b) and gate = softplus(alpha + dt) * ssm_a for the 32 v-heads
    if (c < GDN_HV) {
        const float dt = ((device const float *) (PB + a.dt_off))[c];
        const float sa = ((device const float *) (PB + a.a_off))[c];
        for (uint t = 0; t < a.m_tokens; t++) {
            device const float * ba = A + a.ba_off + t * (2u * GDN_HV);
            const float bv = sigm(ba[c]);
            const float gv = softplus_f(ba[GDN_HV + c] + dt) * sa;
            A[a.b_off + t * GDN_HV + c] = bv;
            A[a.g_off + t * GDN_HV + c] = gv;
            if (a.save_snaps != 0u && t < 8u) {
                pend_layer[ulong(t) * GDN_PEND_STRIDE + GDN_CH + c] = gv;
                pend_layer[ulong(t) * GDN_PEND_STRIDE + GDN_CH + GDN_HV + c] = bv;
            }
        }
    }
}

// 1-Slot GDN `rs_replay` Zero-Snapshot Recurrence (-472 MiB GPU RAM & -251.7 MB/round DRAM writes!)
// Buffer 10 = SINGLE committed GDN SSM state: [30, GDN_HV=32, 128, 128] floats (60 MiB!)
// Buffer 13 = Ping-pong pending verify inputs: [2, 30, 8, GDN_PEND_STRIDE] floats (15.12 MiB!)
// Grid: (GDN_HD / 4 = 32, GDN_HV = 32, 1), TG = (32, 4, 1)
struct GdnRecArgs {
    uint conv_out_off, g_off, b_off, out_off;
    uint layer_idx, m_tokens, replay_n, save_snaps, read_bank;
    float eps;
};

kernel void k_q4_gdn_recurrence(
    device float * A [[buffer(2)]],
    device float * SSM [[buffer(10)]],
    device const float * GDN_PEND [[buffer(13)]],
    constant GdnRecArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]]
) {
    const uint tx  = tpitg.x; // 0..31 (lane)
    const uint ty  = tpitg.y; // 0..3
    const uint row = gid.x * 4u + ty; // 0..127 (value dim)
    const uint hv  = gid.y;           // 0..31 (v head)
    const uint hk  = hv % GDN_HK;     // exact llama.cpp broadcast: i01 = i21 % 16!
    const float scale = 1.0f / sqrt(float(GDN_HD));

    const ulong snap_elems = ulong(GDN_HV) * GDN_HD * GDN_HD;
    const ulong head_row   = (ulong(hv) * GDN_HD + row) * GDN_HD;
    device float * s_slot  = SSM + ulong(a.layer_idx) * snap_elems + head_row;
    float4 ls = *(device const float4 *) (s_slot + tx * 4u);

    // Step 1: Replay `replay_n` accepted tokens from previous spec_verify into `ls` & commit ONCE!
    if (a.replay_n > 0u) {
        device const float * pend_layer = GDN_PEND + ulong(a.read_bank) * GDN_PEND_BANK_ELEMS + ulong(a.layer_idx) * 8u * ulong(GDN_PEND_STRIDE);
        for (uint rt = 0; rt < a.replay_n; rt++) {
            device const float * p_t = pend_layer + ulong(rt) * GDN_PEND_STRIDE;
            device const float * k_t = p_t + (GDN_HK + hk) * GDN_HD;
            const float v_t   = p_t[(2u * GDN_HK + hv) * GDN_HD + row];
            const float g_exp = exp(p_t[GDN_CH + hv]);
            const float beta  = p_t[GDN_CH + GDN_HV + hv];
            float4 kv = *(device const float4 *) (k_t + tx * 4u);
            kv *= rsqrt(simd_sum(dot(kv, kv)) + a.eps);
            ls *= g_exp;
            const float s_k = simd_sum(dot(ls, kv));
            ls += kv * ((v_t - s_k) * beta);
        }
        if (a.save_snaps != 0u || a.m_tokens == 0u) {
            *(device float4 *) (s_slot + tx * 4u) = ls;
        }
    }

    // Step 2: Advance current tokens in registers (ZERO snapshot writes when save_snaps != 0!)
    for (uint t = 0; t < a.m_tokens; t++) {
        device const float * conv_t = A + a.conv_out_off + t * GDN_CH;
        device const float * q_t = conv_t + hk * GDN_HD;
        device const float * k_t = conv_t + (GDN_HK + hk) * GDN_HD;
        const float v_t = conv_t[(2u * GDN_HK + hv) * GDN_HD + row];
        const float g_exp = exp(A[a.g_off + t * GDN_HV + hv]);
        const float beta  = A[a.b_off + t * GDN_HV + hv];

        float4 qv = *(device const float4 *) (q_t + tx * 4u);
        float4 kv = *(device const float4 *) (k_t + tx * 4u);
        qv *= rsqrt(simd_sum(dot(qv, qv)) + a.eps);
        kv *= rsqrt(simd_sum(dot(kv, kv)) + a.eps);

        ls *= g_exp;
        const float s_k = simd_sum(dot(ls, kv));
        const float d = (v_t - s_k) * beta;
        ls += kv * d;
        const float y = simd_sum(dot(ls, qv));

        if (tx == 0) {
            A[a.out_off + t * GDN_Z + hv * GDN_HD + row] = y * scale;
        }
    }
    if (a.save_snaps == 0u && a.m_tokens > 0u) {
        *(device float4 *) (s_slot + tx * 4u) = ls;
    }
}

// GDN Gated Output RMSNorm: RMSNorm(y, ssm_norm) * sigmoid(z). Grid: (GDN_HV=32, M, 1), TG = 128
struct GdnOutNormArgs { uint y_off, qkvz_off, w_off; float eps; };

kernel void k_q4_gdn_out_norm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant GdnOutNormArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint hv = gid.x;
    const uint m  = gid.y;
    device float * y = A + a.y_off + m * GDN_Z + hv * GDN_HD;
    device const float * z = A + a.qkvz_off + m * (GDN_CH + GDN_Z) + GDN_CH + hv * GDN_HD;
    device const float * w = (device const float *) (PB + a.w_off);
    const float v = y[tid];
    const float ss = tg_sum(v * v, sh, sg, lane, 4);
    const float r = rsqrt(ss / float(GDN_HD) + a.eps);
    y[tid] = (v * r * w[tid]) * sigm(z[tid]);
}

// ---- 6. 10 QSA Sparse-Indexed Attention Layers (HD=256, NH=16, NKV=2, IMRoPE=64, KPOOL=4, TOP_K=2048) ----
struct QsaQkArgs {
    uint qg_off, k_off, v_off, q_out_off, gate_out_off;
    uint qn_off, kn_off;
    uint kv_off_lo, kv_off_hi, kv_cap, pos0;
    float rope_theta, eps;
};

// Grid: (QSA_NH + QSA_NKV = 18, M, 1), TG = 256
kernel void k_q4_qsa_qk_rope_kv(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant QsaQkArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[QSA_ROPE];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    const bool is_q = (h < QSA_NH);
    const uint hi = is_q ? h : (h - QSA_NH);

    device const float * src = is_q
        ? (A + a.qg_off + m * (QSA_NH * QSA_HD * 2u) + hi * (QSA_HD * 2u))
        : (A + a.k_off  + m * (QSA_NKV * QSA_HD)     + hi * QSA_HD);
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));

    const float val = src[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, 8);
    const float normed = val * rsqrt(ss / float(QSA_HD) + a.eps) * w[tid];

    if (tid < QSA_ROPE) hbuf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial NeoX IMRoPE on dims 0..64 (for 1D text, all 3 M-RoPE axes = pos!)
    float out_v = normed;
    if (tid < QSA_ROPE) {
        const uint half_r = QSA_ROPE >> 1; // 32
        const uint pair = (tid < half_r) ? tid : (tid - half_r);
        const float freq = pow(a.rope_theta, -float(2u * pair) / float(QSA_ROPE));
        const float ang = float(pos) * freq;
        const float c = cos(ang), s = sin(ang);
        const float x0 = hbuf[pair], x1 = hbuf[pair + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }

    if (is_q) {
        A[a.q_out_off    + m * (QSA_NH * QSA_HD) + hi * QSA_HD + tid] = out_v;
        A[a.gate_out_off + m * (QSA_NH * QSA_HD) + hi * QSA_HD + tid] = src[QSA_HD + tid];
    } else {
        const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
        const ulong stride_pos = ulong(QSA_NKV * QSA_HD);
        const ulong off = ulong(pos) * stride_pos + ulong(hi * QSA_HD + tid);
        KV[kv_base + off] = half(out_v);
        KV[kv_base + ulong(a.kv_cap) * stride_pos + off] = half(A[a.v_off + m * (QSA_NKV * QSA_HD) + hi * QSA_HD + tid]);
    }
}

// QSA Indexer: store raw k_idx, update newly completed 4-token pooled keys, and norm+IMRoPE q_idx!
// Buffer 11 = IDX_KV: per QSA layer `[max_ctx * 128 raw_k | (max_ctx/4) * 128 pooled_k]` in half!
struct QsaIdxPrepArgs {
    uint iq_off, ik_off, iqn_off, ikn_off;
    uint idx_off_lo, idx_off_hi, max_ctx, pos0, m_tokens;
    float rope_theta, eps;
};

// Store raw k_idx + norm/IMRoPE q_idx. Grid: (IDX_NH + 1 = 5, M, 1), TG = 128
kernel void k_q4_qsa_idx_qk(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * IDX_KV [[buffer(11)]],
    constant QsaIdxPrepArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[QSA_ROPE];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    if (h == IDX_NH) {
        const ulong base = (ulong(a.idx_off_hi) << 32) | ulong(a.idx_off_lo);
        IDX_KV[base + ulong(pos) * IDX_HD + tid] = half(A[a.ik_off + m * IDX_HD + tid]);
        return;
    }
    device float * q = A + a.iq_off + m * (IDX_NH * IDX_HD) + h * IDX_HD;
    device const float * w = (device const float *) (PB + a.iqn_off);
    const float v = q[tid];
    const float ss = tg_sum(v * v, sh, sg, lane, 4);
    const float normed = v * rsqrt(ss / float(IDX_HD) + a.eps) * w[tid];
    if (tid < QSA_ROPE) hbuf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = normed;
    if (tid < QSA_ROPE) {
        const uint half_r = QSA_ROPE >> 1;
        const uint pair = (tid < half_r) ? tid : (tid - half_r);
        const float freq = pow(a.rope_theta, -float(2u * pair) / float(QSA_ROPE));
        const float ang = float(pos) * freq;
        const float c = cos(ang), s = sin(ang);
        const float x0 = hbuf[pair], x1 = hbuf[pair + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    q[tid] = out_v;
}

// Pool every newly completed 4-token block b in [b_start .. b_end). Grid: (n_new_blocks, 1, 1), TG = 128
struct QsaPoolArgs {
    uint ikn_off, idx_off_lo, idx_off_hi, max_ctx, b_start;
    float rope_theta, eps;
};

kernel void k_q4_qsa_idx_pool(
    device const uchar * PB [[buffer(1)]],
    device half * IDX_KV [[buffer(11)]],
    constant QsaPoolArgs & a [[buffer(5)]],
    uint bi [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[QSA_ROPE];
    const uint b = a.b_start + bi;
    const uint p0 = b * KPOOL;
    const ulong base = (ulong(a.idx_off_hi) << 32) | ulong(a.idx_off_lo);
    const ulong pool_base = base + ulong(a.max_ctx) * IDX_HD;

    float mean_v = 0.0f;
    for (uint k = 0; k < KPOOL; k++) mean_v += float(IDX_KV[base + ulong(p0 + k) * IDX_HD + tid]);
    mean_v *= 0.25f;
    device const float * w = (device const float *) (PB + a.ikn_off);
    const float ss = tg_sum(mean_v * mean_v, sh, sg, lane, 4);
    const float normed = mean_v * rsqrt(ss / float(IDX_HD) + a.eps) * w[tid];
    if (tid < QSA_ROPE) hbuf[tid] = normed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out_v = normed;
    if (tid < QSA_ROPE) {
        const uint half_r = QSA_ROPE >> 1;
        const uint pair = (tid < half_r) ? tid : (tid - half_r);
        const float freq = pow(a.rope_theta, -float(2u * pair) / float(QSA_ROPE));
        const float ang = float(p0) * freq;
        const float c = cos(ang), s = sin(ang);
        const float x0 = hbuf[pair], x1 = hbuf[pair + half_r];
        out_v = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
    IDX_KV[pool_base + ulong(b) * IDX_HD + tid] = half(out_v);
}

// Lightning Indexer Score: 8-token pk-reuse tiled scorer (4 blocks/TG x up to 8 tokens/TG -> 8x less pk DRAM!)
// Grid: (ceil(n_pool / 4), ceil(M / 8), 1), TG = 128 (4 simdgroups, 1 block per simdgroup)
struct QsaScoreArgs {
    uint iq_off, scores_off, idx_off_lo, idx_off_hi, max_ctx, pos0, n_pool, m_tokens;
};

kernel void k_q4_qsa_idx_score(
    device float * A [[buffer(2)]],
    device const half * IDX_KV [[buffer(11)]],
    constant QsaScoreArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint b = gid.x * 4u + sg;
    if (b >= a.n_pool) return;
    const uint m0 = gid.y * 8u;
    const uint m1 = min(m0 + 8u, a.m_tokens);

    const ulong pool_base = ((ulong(a.idx_off_hi) << 32) | ulong(a.idx_off_lo)) + ulong(a.max_ctx) * IDX_HD;
    const float4 kv = float4(*(device const half4 *) (IDX_KV + pool_base + ulong(b) * IDX_HD + lane * 4u));
    const float inv_s = 1.0f / sqrt(float(IDX_HD));

    for (uint m = m0; m < m1; m++) {
        const uint pos = a.pos0 + m;
        if (b * KPOOL + (KPOOL - 1u) > pos) {
            if (lane == 0) A[a.scores_off + m * a.n_pool + b] = -1e30f;
            continue;
        }
        device const float * qm = A + a.iq_off + m * (IDX_NH * IDX_HD);
        float total = 0.0f;
        for (uint h = 0; h < IDX_NH; h++) {
            const float4 qv = *(device const float4 *) (qm + h * IDX_HD + lane * 4u);
            const float d = simd_sum(dot(qv, kv));
            total += max(d, 0.0f);
        }
        if (lane == 0) {
            A[a.scores_off + m * a.n_pool + b] = total * inv_s;
        }
    }
}

// Exact Top-512 Block Selection per token using 4-pass 8-bit MSB radix select (8x fewer DRAM reads than 32-pass binary search!).
// Writes top `min(n_pool, 512)` block indices into `SEL_BLKS[m, 0..511]` (uint32).
// Grid: (M, 1, 1), TG = 256
struct QsaTopkArgs { uint scores_off, n_pool; };

kernel void k_q4_qsa_topk_blocks(
    device const float * A [[buffer(2)]],
    device uint * SEL [[buffer(12)]],
    constant QsaTopkArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup uint cnt_gt[256];
    threadgroup uint cnt_eq[256];
    threadgroup uint state[3]; // [prefix, mask, rem]
    device const float * sc = A + a.scores_off + m * a.n_pool;
    device uint * dst = SEL + m * TOP_BLK;

    const uint target_k = min(a.n_pool, TOP_BLK);
    if (a.n_pool <= TOP_BLK) {
        for (uint i = tid; i < a.n_pool; i += 256u) dst[i] = i;
        return;
    }

    if (tid == 0) {
        state[0] = 0u;
        state[1] = 0u;
        state[2] = target_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-pass 8-bit MSB radix select (zero-skip fast path eliminates >90% ReLU 0.0f atomic contention!)
    for (int pass = 0; pass < 4; pass++) {
        const uint shift = uint((3 - pass) * 8);
        const uint prefix = state[0];
        const uint mask   = state[1];
        const bool skip_le_zero = (pass > 0) && (prefix > 0x80000000u);
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint zero_cnt = 0u;
        for (uint i = tid; i < a.n_pool; i += 256u) {
            const float v = sc[i];
            if (skip_le_zero && v <= 0.0f) continue;
            if (v == 0.0f) {
                if ((0x80000000u & mask) == prefix) zero_cnt++;
                continue;
            }
            const uint bits = as_type<uint>(v);
            const uint ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            if ((ord & mask) == prefix) {
                const uint bucket = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        zero_cnt = simd_sum(zero_cnt);
        if ((tid & 31u) == 0u && zero_cnt > 0u) {
            const uint zb = (0x80000000u >> shift) & 0xFFu;
            atomic_fetch_add_explicit(&hist[zb], zero_cnt, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint rem = state[2];
            uint acc = 0u;
            uint chosen = 0u;
            for (int b = 255; b >= 0; b--) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem) {
                    chosen = uint(b);
                    state[2] = rem - acc;
                    break;
                }
                acc += c;
            }
            state[0] = prefix | (chosen << shift);
            state[1] = mask | (0xFFu << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh = state[0];

    // Pass 1: collect strictly greater than thresh; Pass 2: fill ties == thresh in strict ascending block-index order!
    const uint chunk = (a.n_pool + 255u) / 256u;
    const uint i0 = uint(tid) * chunk;
    const uint i1 = min(i0 + chunk, a.n_pool);
    uint n_gt = 0u, n_eq = 0u;
    for (uint i = i0; i < i1; i++) {
        const float v = sc[i];
        const uint bits = (v == 0.0f) ? 0u : as_type<uint>(v);
        const uint ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        if (ord > thresh) n_gt++;
        else if (ord == thresh) n_eq++;
    }
    cnt_gt[tid] = n_gt;
    cnt_eq[tid] = n_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0u;
        for (uint t = 0; t < 256u; t++) { uint v = cnt_gt[t]; cnt_gt[t] = acc; acc += v; }
        uint acc2 = acc;
        for (uint t = 0; t < 256u; t++) { uint v = cnt_eq[t]; cnt_eq[t] = acc2; acc2 += v; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wg = cnt_gt[tid];
    uint we = cnt_eq[tid];
    for (uint i = i0; i < i1; i++) {
        const float v = sc[i];
        const uint bits = (v == 0.0f) ? 0u : as_type<uint>(v);
        const uint ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        if (ord > thresh && wg < target_k) dst[wg++] = i;
        else if (ord == thresh && we < target_k) dst[we++] = i;
    }
}

// QSA SDPA * sigmoid(gate): HD=256 (32 lanes x 8 floats = 2 float4s per lane!).
// Supports BOTH dense (when pos < 2048) AND sparse top-512 blocks + tail (when pos >= 2048)!
// Split-K across SPLITS=16 TGs per (head, tok) -> ZERO long-context degradation!
struct QsaSdpaArgs {
    uint q_off, gate_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi, kv_cap, pos0, use_sparse, n_sel_blks, m_tokens, union_off, n_splits;
    float scale;
};

// Grid: (QSA_NKV=2, M, SPLITS=16), TG = 256 (8 simdgroups = all 8 GQA query heads sharing 1 KV head -> 8x less KV DRAM!)
kernel void k_q4_qsa_sdpa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    device const uint * SEL [[buffer(12)]],
    constant QsaSdpaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sk[4u * QSA_HD];
    threadgroup half sv[4u * QSA_HD];
    threadgroup uint valid_tok[4];

    const uint kvh = gid.x;
    const uint h   = kvh * (QSA_NH / QSA_NKV) + uint(sg);
    const uint m   = gid.y;
    const uint sp  = gid.z;
    const uint pos = a.pos0 + m;

    const uint q_base = m * (QSA_NH * QSA_HD) + h * QSA_HD;
    const float4 q0 = *(device const float4 *) (A + a.q_off + q_base + lane * 4u) * a.scale;
    const float4 q1 = *(device const float4 *) (A + a.q_off + q_base + 128u + lane * 4u) * a.scale;

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = ulong(QSA_NKV * QSA_HD);
    const ulong v_slab = kv_base + ulong(a.kv_cap) * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);

    // 256 threads cooperatively load 4 KV tokens (4 * 256 = 1024 halves -> 1 half4 per thread!)
    const uint tok_c = uint(tid) >> 6;        // 0..3
    const uint el4   = (uint(tid) & 63u) * 4u;// 0, 4, ..., 252

    // Per-query sparse gate: if this query has <= TOP_BLK complete pools ((pos+1)/4 <= 512),
    // EVERY visible token is attended -> run exact dense causal attention (prevents tail double-counting
    // when a batch crosses pos=2048!).
    const bool query_sparse = (a.use_sparse != 0u) && (((pos + 1u) / KPOOL) > TOP_BLK);

    if (!query_sparse) {
        const uint total = pos + 1u;
        const uint p0 = (sp * total) / SPLITS;
        const uint p1 = ((sp + 1u) * total) / SPLITS;
        for (uint p = p0; p < p1; p += 4u) {
            const uint cnt = min(4u, p1 - p);
            if (tok_c < cnt) {
                const ulong off_kv = ulong(p + tok_c) * stride_pos + ulong(kvh * QSA_HD + el4);
                *(threadgroup half4 *) (sk + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + kv_base + off_kv);
                *(threadgroup half4 *) (sv + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + v_slab + off_kv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0; c < cnt; c++) {
                const float4 k0 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + lane * 4u));
                const float4 k1 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + 128u + lane * 4u));
                const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
                const float4 v0 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + lane * 4u));
                const float4 v1 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + 128u + lane * 4u));
                const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
                const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                const float beta  = exp(score - m_new);
                acc0 = acc0 * alpha + beta * v0;
                acc1 = acc1 * alpha + beta * v1;
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint n_blk = a.n_sel_blks;
        const uint tail_start = ((pos + 1u) / KPOOL) * KPOOL;
        const uint tail_len = (pos + 1u) - tail_start;
        const uint total_items = n_blk * KPOOL + tail_len;
        const uint i0 = (sp * total_items) / SPLITS;
        const uint i1 = ((sp + 1u) * total_items) / SPLITS;
        device const uint * sel_m = SEL + m * TOP_BLK;
        for (uint it = i0; it < i1; it += 4u) {
            const uint cnt = min(4u, i1 - it);
            if (tok_c < cnt) {
                const uint it_c = it + tok_c;
                bool ok = true;
                uint p = 0u;
                if (it_c < n_blk * KPOOL) {
                    const uint bi = sel_m[it_c / KPOOL];
                    if (bi * KPOOL + (KPOOL - 1u) > pos) {
                        ok = false;
                    } else {
                        p = bi * KPOOL + (it_c % KPOOL);
                    }
                } else {
                    p = tail_start + (it_c - n_blk * KPOOL);
                }
                if (el4 == 0u) valid_tok[tok_c] = ok ? 1u : 0u;
                if (ok) {
                    const ulong off_kv = ulong(p) * stride_pos + ulong(kvh * QSA_HD + el4);
                    *(threadgroup half4 *) (sk + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + kv_base + off_kv);
                    *(threadgroup half4 *) (sv + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + v_slab + off_kv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0; c < cnt; c++) {
                if (valid_tok[c] == 0u) continue;
                const float4 k0 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + lane * 4u));
                const float4 k1 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + 128u + lane * 4u));
                const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
                const float4 v0 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + lane * 4u));
                const float4 v1 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + 128u + lane * 4u));
                const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
                const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
                const float beta  = exp(score - m_new);
                acc0 = acc0 * alpha + beta * v0;
                acc1 = acc1 * alpha + beta * v1;
                l_sum = l_sum * alpha + beta;
                m_max = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 16-byte aligned record: [m, l, pad, pad, acc[0..255]] -> stride 260 floats
    const ulong rec = (ulong(m * QSA_NH + h) * SPLITS + sp) * (QSA_HD + 4u);
    device float * dst = A + a.scratch_off + rec;
    if (lane == 0) { dst[0] = m_max; dst[1] = l_sum; }
    *(device float4 *) (dst + 4u + lane * 4u)        = acc0;
    *(device float4 *) (dst + 4u + 128u + lane * 4u) = acc1;
}

// Reduce `a.n_splits` partials + sigmoid(gate). Grid: (QSA_NH=16, M, 1), TG = 32
kernel void k_q4_qsa_sdpa_reduce(
    device float * A [[buffer(2)]],
    constant QsaSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint m = gid.y;
    const uint ns = a.n_splits;
    device const float * base = A + a.scratch_off + ulong(m * QSA_NH + h) * ns * (QSA_HD + 4u);

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < ns; s++) {
        const float ls = base[s * (QSA_HD + 4u) + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * (QSA_HD + 4u)];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g0 = float4(0.0f), g1 = float4(0.0f);
    for (uint s = 0; s < ns; s++) {
        device const float * p = base + s * (QSA_HD + 4u);
        const float ms = p[0], ls = p[1];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g0 += *(device const float4 *) (p + 4u + lane * 4u) * w;
            g1 += *(device const float4 *) (p + 4u + 128u + lane * 4u) * w;
        }
    }
    const float inv = 1.0f / max(g_sum, 1e-20f);
    const uint ob = m * (QSA_NH * QSA_HD) + h * QSA_HD;
    const float4 gv0 = *(device const float4 *) (A + a.gate_off + ob + lane * 4u);
    const float4 gv1 = *(device const float4 *) (A + a.gate_off + ob + 128u + lane * 4u);
    *(device float4 *) (A + a.out_off + ob + lane * 4u)        = (g0 * inv) * float4(sigm(gv0.x), sigm(gv0.y), sigm(gv0.z), sigm(gv0.w));
    *(device float4 *) (A + a.out_off + ob + 128u + lane * 4u) = (g1 * inv) * float4(sigm(gv1.x), sigm(gv1.y), sigm(gv1.z), sigm(gv1.w));
}

// Q_GRP=4 Exact Union of SEL[m0..m0+3] blocks (4096-slot device hash table, max load <= 0.50 -> ~15us!).
// Per-group layout at `union_off + g * QSA_U_STRIDE`:
//   [0..4096) ht keys, [4096..8192) hmask, [8192..10240) u_blks, [10240..12288) u_mask, [12288] u_cnt.
constant uint QSA_U_STRIDE = 12292u;

kernel void k_q4_qsa_union4(
    device float * A [[buffer(2)]],
    device const uint * SEL [[buffer(12)]],
    constant QsaSdpaArgs & a [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = g * 4u;
    if (m0 >= a.m_tokens) return;
    const uint cnt_m = min(4u, a.m_tokens - m0);
    device uint * base = ((device uint *) (A + a.union_off)) + ulong(g) * QSA_U_STRIDE;
    device atomic_uint * ht    = (device atomic_uint *) (base);
    device atomic_uint * hmask = (device atomic_uint *) (base + 4096u);
    device uint * u_blks       = base + 8192u;
    device uint * u_mask       = base + 10240u;
    device atomic_uint * u_cnt = (device atomic_uint *) (base + 12288u);

    for (uint i = tid; i < 4096u; i += 256u) {
        atomic_store_explicit(&ht[i], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&hmask[i], 0u, memory_order_relaxed);
    }
    if (tid == 0) atomic_store_explicit(u_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);

    const uint total_in = cnt_m * a.n_sel_blks;
    for (uint idx = tid; idx < total_in; idx += 256u) {
        const uint j  = idx / a.n_sel_blks;
        const uint k  = idx - j * a.n_sel_blks;
        const uint bi = SEL[(m0 + j) * TOP_BLK + k];
        const uint bit = 1u << j;
        uint slot = (bi * 2654435761u) & 4095u;
        for (uint probe = 0; probe < 4096u; probe++) {
            uint cur = atomic_load_explicit(&ht[slot], memory_order_relaxed);
            while (cur == 0xFFFFFFFFu) {
                if (atomic_compare_exchange_weak_explicit(&ht[slot], &cur, bi, memory_order_relaxed, memory_order_relaxed)) {
                    const uint p = atomic_fetch_add_explicit(u_cnt, 1u, memory_order_relaxed);
                    u_blks[p] = bi;
                    u_mask[p] = slot; // temporarily hold slot index
                    atomic_fetch_or_explicit(&hmask[slot], bit, memory_order_relaxed);
                    cur = 0xFFFFFFFEu;
                    break;
                }
            }
            if (cur == 0xFFFFFFFEu) break;
            if (cur == bi) {
                atomic_fetch_or_explicit(&hmask[slot], bit, memory_order_relaxed);
                break;
            }
            slot = (slot + 1u) & 4095u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint nu = atomic_load_explicit(u_cnt, memory_order_relaxed);
    for (uint p = tid; p < nu; p += 256u) {
        const uint slot = u_mask[p];
        u_mask[p] = atomic_load_explicit(&hmask[slot], memory_order_relaxed);
    }
}

// Q_GRP=4 Shared-KV QSA Prefill (4x less KV DRAM & 4x less Split-K scratch, 100% exact FP32!)
// Grid: (QSA_NKV=2, ceil(M/4), n_splits=4), TG = 256 (8 simdgroups = 8 GQA heads x 4 query tokens = 32 queries!)
kernel void k_q4_qsa_sdpa_prefill4(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant QsaSdpaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sk[4u * QSA_HD];
    threadgroup half sv[4u * QSA_HD];
    threadgroup uint tok_mask[4];
    threadgroup uint tok_pos[4];
    threadgroup uint tok_bend[4];

    const uint kvh = gid.x;
    const uint h   = kvh * (QSA_NH / QSA_NKV) + uint(sg);
    const uint g   = gid.y;
    const uint sp  = gid.z;
    const uint m0  = g * 4u;
    if (m0 >= a.m_tokens) return;
    const uint cnt_m = min(4u, a.m_tokens - m0);
    const uint ns = a.n_splits;

    float4 q0[4], q1[4], acc0[4], acc1[4];
    float m_max[4], l_sum[4];
    uint q_pos[4], q_tail[4];
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        m_max[j] = -1e30f; l_sum[j] = 0.0f;
        acc0[j] = float4(0.0f); acc1[j] = float4(0.0f);
        q_pos[j] = a.pos0 + m0 + j;
        q_tail[j] = ((q_pos[j] + 1u) / KPOOL) * KPOOL;
        if (j < cnt_m) {
            const uint qb = (m0 + j) * (QSA_NH * QSA_HD) + h * QSA_HD;
            q0[j] = *(device const float4 *) (A + a.q_off + qb + lane * 4u) * a.scale;
            q1[j] = *(device const float4 *) (A + a.q_off + qb + 128u + lane * 4u) * a.scale;
        } else {
            q0[j] = float4(0.0f); q1[j] = float4(0.0f);
        }
    }

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = ulong(QSA_NKV * QSA_HD);
    const ulong v_slab = kv_base + ulong(a.kv_cap) * stride_pos;
    const uint tok_c = uint(tid) >> 6;
    const uint el4   = (uint(tid) & 63u) * 4u;

    if (a.use_sparse == 0u) {
        const uint total = a.pos0 + m0 + cnt_m;
        const uint p0 = (sp * total) / ns;
        const uint p1 = ((sp + 1u) * total) / ns;
        for (uint p = p0; p < p1; p += 4u) {
            const uint cnt = min(4u, p1 - p);
            if (tok_c < cnt) {
                const ulong off_kv = ulong(p + tok_c) * stride_pos + ulong(kvh * QSA_HD + el4);
                *(threadgroup half4 *) (sk + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + kv_base + off_kv);
                *(threadgroup half4 *) (sv + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + v_slab + off_kv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0; c < cnt; c++) {
                const uint kv_p = p + c;
                const float4 k0 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + lane * 4u));
                const float4 k1 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + 128u + lane * 4u));
                const float4 v0 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + lane * 4u));
                const float4 v1 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + 128u + lane * 4u));
                #pragma unroll
                for (uint j = 0; j < 4u; j++) {
                    if (j < cnt_m && kv_p <= q_pos[j]) {
                        const float score = simd_sum(dot(q0[j], k0) + dot(q1[j], k1));
                        const float m_new = (l_sum[j] > 0.0f) ? max(m_max[j], score) : score;
                        const float alpha = (l_sum[j] > 0.0f) ? exp(m_max[j] - m_new) : 0.0f;
                        const float beta  = exp(score - m_new);
                        acc0[j] = acc0[j] * alpha + beta * v0;
                        acc1[j] = acc1[j] * alpha + beta * v1;
                        l_sum[j] = l_sum[j] * alpha + beta;
                        m_max[j] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const uint * base = ((device const uint *) (A + a.union_off)) + ulong(g) * QSA_U_STRIDE;
        device const uint * u_blks = base + 8192u;
        device const uint * u_mask = base + 10240u;
        const uint nu = base[12288u];
        const uint tail_start = ((a.pos0 + m0 + 1u) / KPOOL) * KPOOL;
        const uint tail_end   = a.pos0 + m0 + cnt_m;
        const uint tail_len   = (tail_end > tail_start) ? (tail_end - tail_start) : 0u;
        const uint total_items = nu * KPOOL + tail_len;
        const uint i0 = (sp * total_items) / ns;
        const uint i1 = ((sp + 1u) * total_items) / ns;
        for (uint it = i0; it < i1; it += 4u) {
            const uint cnt = min(4u, i1 - it);
            if (tok_c < cnt) {
                const uint it_c = it + tok_c;
                uint kv_p = 0u, mask = 0u, bend = 0u;
                if (it_c < nu * KPOOL) {
                    const uint ui = it_c / KPOOL;
                    const uint bi = u_blks[ui];
                    mask = u_mask[ui];
                    kv_p = bi * KPOOL + (it_c - ui * KPOOL);
                    bend = bi * KPOOL + (KPOOL - 1u);
                } else {
                    kv_p = tail_start + (it_c - nu * KPOOL);
                    mask = 0x10u; // tail sentinel
                    bend = kv_p;
                }
                if (el4 == 0u) { tok_mask[tok_c] = mask; tok_pos[tok_c] = kv_p; tok_bend[tok_c] = bend; }
                const ulong off_kv = ulong(kv_p) * stride_pos + ulong(kvh * QSA_HD + el4);
                *(threadgroup half4 *) (sk + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + kv_base + off_kv);
                *(threadgroup half4 *) (sv + tok_c * QSA_HD + el4) = *(device const half4 *) (KV + v_slab + off_kv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0; c < cnt; c++) {
                const uint mask = tok_mask[c];
                const uint kv_p = tok_pos[c];
                const uint bend = tok_bend[c];
                const float4 k0 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + lane * 4u));
                const float4 k1 = float4(*(threadgroup const half4 *) (sk + c * QSA_HD + 128u + lane * 4u));
                const float4 v0 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + lane * 4u));
                const float4 v1 = float4(*(threadgroup const half4 *) (sv + c * QSA_HD + 128u + lane * 4u));
                #pragma unroll
                for (uint j = 0; j < 4u; j++) {
                    const bool take = (j < cnt_m) && (
                        (mask == 0x10u) ? (kv_p >= q_tail[j] && kv_p <= q_pos[j])
                                        : (((mask & (1u << j)) != 0u) && (bend <= q_pos[j]))
                    );
                    if (take) {
                        const float score = simd_sum(dot(q0[j], k0) + dot(q1[j], k1));
                        const float m_new = (l_sum[j] > 0.0f) ? max(m_max[j], score) : score;
                        const float alpha = (l_sum[j] > 0.0f) ? exp(m_max[j] - m_new) : 0.0f;
                        const float beta  = exp(score - m_new);
                        acc0[j] = acc0[j] * alpha + beta * v0;
                        acc1[j] = acc1[j] * alpha + beta * v1;
                        l_sum[j] = l_sum[j] * alpha + beta;
                        m_max[j] = m_new;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        if (j < cnt_m) {
            const ulong rec = (ulong((m0 + j) * QSA_NH + h) * ns + sp) * (QSA_HD + 4u);
            device float * dst = A + a.scratch_off + rec;
            if (lane == 0) { dst[0] = m_max[j]; dst[1] = l_sum[j]; }
            *(device float4 *) (dst + 4u + lane * 4u)        = acc0[j];
            *(device float4 *) (dst + 4u + 128u + lane * 4u) = acc1[j];
        }
    }
}

// ---- 7. Parallel 256-Expert Top-8 MoE Router (Shared-Weight M=1..8 + Tiled FP32 M>8!) ----
struct RouterArgs {
    uint in_off, router_off, shgate_off, sh_val_off;
    uint exp_ids_off, exp_w_off, router_logits_off, m_tokens;
};

// Stage 1 (M=1..8): Reads each F32 router row ONCE across all M tokens (-252 MB/round for M=4!)
// Grid: (64, 1, 1), TG = 128
template <uint M_TOK>
kernel void k_q4_moe_router_dot_t(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant RouterArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint e = gid * 4u + sg;
    device const float * X = A + a.in_off;
    device const float * rw = (device const float *) (PB + a.router_off) + e * E;
    float acc[M_TOK];
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;
    for (uint i = lane * 4u; i < E; i += 128u) {
        const float4 wv = *(device const float4 *) (rw + i);
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            acc[t] += dot(wv, *(device const float4 *) (X + t * E + i));
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) A[a.router_logits_off + t * N_EXP + e] = acc[t];
    }

    if (e == 0u) {
        device const float * shw = (device const float *) (PB + a.shgate_off);
        float sd[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) sd[t] = 0.0f;
        for (uint i = lane * 4u; i < E; i += 128u) {
            const float4 sv = *(device const float4 *) (shw + i);
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                sd[t] += dot(sv, *(device const float4 *) (X + t * E + i));
            }
        }
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) sd[t] = simd_sum(sd[t]);
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) A[a.sh_val_off + t] = sigm(sd[t]);
        }
    }
}
template [[host_name("k_q4_moe_router_dot_m1")]] kernel void k_q4_moe_router_dot_t<1u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m2")]] kernel void k_q4_moe_router_dot_t<2u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m3")]] kernel void k_q4_moe_router_dot_t<3u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m4")]] kernel void k_q4_moe_router_dot_t<4u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m5")]] kernel void k_q4_moe_router_dot_t<5u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m6")]] kernel void k_q4_moe_router_dot_t<6u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m7")]] kernel void k_q4_moe_router_dot_t<7u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);
template [[host_name("k_q4_moe_router_dot_m8")]] kernel void k_q4_moe_router_dot_t<8u>(device const uchar *, device float *, constant RouterArgs &, uint, ushort, ushort);

// Stage 1 (M > 8): 32x16 Exact FP32 Tiled Router GEMM (40.0 GiB -> 2.5 GiB per 512-tok chunk = 16x less DRAM!)
// Grid: (N_EXP / 32 = 8, ceil(M / 16), 1), TG = (16, 8, 1) = 128 threads (6 KiB shmem)
kernel void k_q4_moe_router_gemm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant RouterArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]]
) {
    alignas(16) threadgroup float sa[32][32];
    alignas(16) threadgroup float sb[16][32];
    const uint tx  = tpitg.x; // 0..15 (token in tile)
    const uint ty  = tpitg.y; // 0..7  (4 experts/thread -> 32 experts)
    const uint tid = ty * 16u + tx;
    const uint e0  = gid.x * 32u;
    const uint m0  = gid.y * 16u;
    const uint m   = m0 + tx;
    const bool m_ok = m < a.m_tokens;

    device const float * RW = (device const float *) (PB + a.router_off);
    device const float * X  = A + a.in_off;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint k0 = 0; k0 < E; k0 += 32u) {
        // 128 threads load sa[32][32] = 1024 floats (2 float4s/thread)
        const uint er0 = tid >> 2;             // 0..31
        const uint kc0 = (tid & 3u) << 3;      // 0, 8, 16, 24
        device const float * rwp = RW + (e0 + er0) * E + k0 + kc0;
        *(threadgroup float4 *) (&sa[er0][kc0 + 0u]) = *(device const float4 *) (rwp + 0u);
        *(threadgroup float4 *) (&sa[er0][kc0 + 4u]) = *(device const float4 *) (rwp + 4u);

        // 128 threads load sb[16][32] = 512 floats (1 float4/thread)
        const uint mr = tid >> 3;              // 0..15
        const uint kc = (tid & 7u) << 2;       // 0, 4, ..., 28
        const float4 xv = (m0 + mr < a.m_tokens) ? *(device const float4 *) (X + (m0 + mr) * E + k0 + kc) : float4(0.0f);
        *(threadgroup float4 *) (&sb[mr][kc]) = xv;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rbase = ty * 4u;
        for (uint k = 0; k < 32u; k += 4u) {
            const float4 b4 = *(threadgroup const float4 *) (&sb[tx][k]);
            acc0 += dot(*(threadgroup const float4 *) (&sa[rbase + 0u][k]), b4);
            acc1 += dot(*(threadgroup const float4 *) (&sa[rbase + 1u][k]), b4);
            acc2 += dot(*(threadgroup const float4 *) (&sa[rbase + 2u][k]), b4);
            acc3 += dot(*(threadgroup const float4 *) (&sa[rbase + 3u][k]), b4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m_ok) {
        device float * dst = A + a.router_logits_off + m * N_EXP + e0 + ty * 4u;
        dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
    }

    // Also compute sh_val[m] once per token tile when gid.x == 0! (All 128 threads = 4 simdgroups!)
    if (gid.x == 0u) {
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        device const float * shw = (device const float *) (PB + a.shgate_off);
        for (uint t = sg; t < 16u; t += 4u) {
            const uint mt = m0 + t;
            if (mt < a.m_tokens) {
                device const float * xt = X + mt * E;
                float sd = 0.0f;
                for (uint i = lane * 4u; i < E; i += 128u) {
                    sd += dot(*(device const float4 *) (shw + i), *(device const float4 *) (xt + i));
                }
                sd = simd_sum(sd);
                if (lane == 0) A[a.sh_val_off + mt] = sigm(sd);
            }
        }
    }
}

// Stage 2: Softmax + Top-8 + renormalize (Grid: (M, 1, 1), TG = 32 -> ~1us!)
kernel void k_q4_moe_router_topk(
    device float * A [[buffer(2)]],
    constant RouterArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float logits[N_EXP];
    device const float * src = A + a.router_logits_off + m * N_EXP;
    float mx = -1e30f;
    for (uint i = lane; i < N_EXP; i += 32u) {
        const float v = src[i];
        logits[i] = v;
        mx = max(mx, v);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint i = lane; i < N_EXP; i += 32u) {
        const float p = exp(logits[i] - mx);
        logits[i] = p;
        sum += p;
    }
    const float inv = 1.0f / max(simd_sum(sum), 1e-20f);
    for (uint i = lane; i < N_EXP; i += 32u) logits[i] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        uint top_i[TOP_EXP];
        float top_v[TOP_EXP];
        for (uint k = 0; k < TOP_EXP; k++) { top_i[k] = 0u; top_v[k] = -1.0f; }
        for (uint e = 0; e < N_EXP; e++) {
            const float v = logits[e];
            if (v > top_v[TOP_EXP - 1u]) {
                uint p = TOP_EXP - 1u;
                while (p > 0u && v > top_v[p - 1u]) {
                    top_v[p] = top_v[p - 1u];
                    top_i[p] = top_i[p - 1u];
                    p--;
                }
                top_v[p] = v;
                top_i[p] = e;
            }
        }
        float wsum = 0.0f;
        for (uint k = 0; k < TOP_EXP; k++) wsum += top_v[k];
        const float winv = 1.0f / max(wsum, 1e-20f);
        device uint  * dst_i = (device uint  *) (A + a.exp_ids_off) + m * TOP_EXP;
        device float * dst_w = A + a.exp_w_off + m * TOP_EXP;
        for (uint k = 0; k < TOP_EXP; k++) {
            dst_i[k] = top_i[k];
            dst_w[k] = top_v[k] * winv;
        }
    }
}

// Zero-Shmem L1-Cached MoE Gate + Up + SwiGLU (max GPU occupancy, zero TG barriers!)
// Grid: (FF_EXP / 4 = 128, TOP_EXP = 8, M), TG = 128
struct MoeGateUpArgs {
    uint wg_lo, wg_hi, wg_row_bytes, wg_ty;
    uint wu_lo, wu_hi, wu_row_bytes, wu_ty;
    uint in_off, exp_ids_off, mid_off;
};

kernel void k_q4_moe_gate_up(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant MoeGateUpArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint m    = gid.z;
    const uint slot = gid.y;
    const uint r    = gid.x * 4u + sg;
    if (r >= FF_EXP) return;

    device const float * x = A + a.in_off + m * E;
    const uint eid = ((device const uint *) (A + a.exp_ids_off))[m * TOP_EXP + slot];
    const ulong exp_g_bytes = ulong(FF_EXP) * ulong(a.wg_row_bytes);
    const ulong exp_u_bytes = ulong(FF_EXP) * ulong(a.wu_row_bytes);
    const ulong wg_base = ((ulong(a.wg_hi) << 32) | ulong(a.wg_lo)) + ulong(eid) * exp_g_bytes;
    const ulong wu_base = ((ulong(a.wu_hi) << 32) | ulong(a.wu_lo)) + ulong(eid) * exp_u_bytes;

    const float gv = dot_exp_dev(a.wg_ty, W + wg_base + ulong(r) * ulong(a.wg_row_bytes), x, E, lane);
    const float uv = dot_exp_dev(a.wu_ty, W + wu_base + ulong(r) * ulong(a.wu_row_bytes), x, E, lane);
    if (lane == 0) {
        A[a.mid_off + (m * TOP_EXP + slot) * FF_EXP + r] = (gv * sigm(gv)) * uv;
    }
}

// Zero-Shmem L1-Cached MoE Down + Weighted Reduce + Shared Expert Add (max GPU occupancy, zero TG barriers!)
// Grid: (E / 4 = 512, M, 1), TG = 128
struct MoeDownArgs {
    uint wd_lo, wd_hi, wd_row_bytes, wd_ty;
    uint mid_off, exp_ids_off, exp_w_off, shexp_out_off, sh_val_off, out_off;
};

kernel void k_q4_moe_down_reduce(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant MoeDownArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint m = gid.y;
    const uint r = gid.x * 4u + sg;
    if (r >= E) return;

    const ulong wd_root = (ulong(a.wd_hi) << 32) | ulong(a.wd_lo);
    const ulong exp_bytes = ulong(E) * ulong(a.wd_row_bytes);
    device const uint  * eids = (device const uint *) (A + a.exp_ids_off) + m * TOP_EXP;
    device const float * ews  = A + a.exp_w_off + m * TOP_EXP;
    device const float * mid_m = A + a.mid_off + m * (TOP_EXP * FF_EXP);

    float acc = 0.0f;
    for (uint slot = 0; slot < TOP_EXP; slot++) {
        const uint eid = eids[slot];
        const float dv = dot_exp_dev(a.wd_ty, W + wd_root + ulong(eid) * exp_bytes + ulong(r) * ulong(a.wd_row_bytes), mid_m + slot * FF_EXP, FF_EXP, lane);
        acc += dv * ews[slot];
    }
    if (lane == 0) {
        A[a.out_off + m * E + r] = acc + A[a.sh_val_off + m] * A[a.shexp_out_off + m * E + r];
    }
}

// ---- Metal 4 Neural Accelerator Expert-Grouped MoE for Prefill (M > 8, up to M = 512!) ----
// Compacts active experts, gathers routed activations into contiguous `device half` slabs per expert,
// runs native FP16xFP16->FP32 `mpp::tensor_ops::matmul2d` (MT_NRA=32, NRB=32, MT_BK=128, sa=8KiB!),
// and reduces in exact slot=0..7 order!
// Layout at exp_off_off: [0..257] = expert prefix offsets; [257] = n_active; [260..516] = active_eids[0..n_active].
struct MoeGroupArgs { uint exp_ids_off, exp_off_off, exp_assign_off, exp_inv_off, m_tokens; };

// Fused Softmax + Top-8 + Expert Compact Grouping for small verify batches (2 <= M <= 8, -40 barriers!)
// Grid: (1, 1, 1), TG = 256 (8 simdgroups -> 1 simdgroup/token for top-8, then 1 thread/expert for grouping!)
struct RouterGroupArgs {
    uint router_logits_off, exp_ids_off, exp_w_off;
    uint exp_off_off, exp_assign_off, exp_inv_off, m_tokens;
};

kernel void k_q4_moe_router_topk_group(
    device float * A [[buffer(2)]],
    constant RouterGroupArgs & a [[buffer(5)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float logits[8][N_EXP];
    threadgroup uint sh_eids[8 * TOP_EXP];
    threadgroup uint cnt[256];
    threadgroup uint off[257];

    if (uint(sg) < a.m_tokens) {
        const uint m = uint(sg);
        device const float * src = A + a.router_logits_off + m * N_EXP;
        float mx = -1e30f;
        for (uint i = lane; i < N_EXP; i += 32u) {
            const float v = src[i];
            logits[m][i] = v;
            mx = max(mx, v);
        }
        mx = simd_max(mx);
        float sum = 0.0f;
        for (uint i = lane; i < N_EXP; i += 32u) {
            const float p = exp(logits[m][i] - mx);
            logits[m][i] = p;
            sum += p;
        }
        const float inv = 1.0f / max(simd_sum(sum), 1e-20f);
        for (uint i = lane; i < N_EXP; i += 32u) logits[m][i] *= inv;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0) {
            uint top_i[TOP_EXP];
            float top_v[TOP_EXP];
            for (uint k = 0; k < TOP_EXP; k++) { top_i[k] = 0u; top_v[k] = -1.0f; }
            for (uint e = 0; e < N_EXP; e++) {
                const float v = logits[m][e];
                if (v > top_v[TOP_EXP - 1u]) {
                    uint p = TOP_EXP - 1u;
                    while (p > 0u && v > top_v[p - 1u]) {
                        top_v[p] = top_v[p - 1u];
                        top_i[p] = top_i[p - 1u];
                        p--;
                    }
                    top_v[p] = v;
                    top_i[p] = e;
                }
            }
            float wsum = 0.0f;
            for (uint k = 0; k < TOP_EXP; k++) wsum += top_v[k];
            const float winv = 1.0f / max(wsum, 1e-20f);
            device uint  * dst_i = (device uint  *) (A + a.exp_ids_off) + m * TOP_EXP;
            device float * dst_w = A + a.exp_w_off + m * TOP_EXP;
            for (uint k = 0; k < TOP_EXP; k++) {
                dst_i[k] = top_i[k];
                dst_w[k] = top_v[k] * winv;
                sh_eids[m * TOP_EXP + k] = top_i[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = a.m_tokens * TOP_EXP;
    uint c = 0u;
    for (uint i = 0; i < total; i++) {
        if (sh_eids[i] == uint(tid)) c++;
    }
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint * dst_off = (device uint *) (A + a.exp_off_off);
    if (tid == 0) {
        uint run = 0u;
        uint n_act = 0u;
        for (uint e = 0; e < 256u; e++) {
            off[e] = run;
            if (cnt[e] > 0u) {
                dst_off[260u + n_act] = e;
                n_act++;
                run += cnt[e];
            }
        }
        off[256] = run;
        dst_off[257] = n_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint * dst_asg = (device uint *) (A + a.exp_assign_off);
    device uint * dst_inv = (device uint *) (A + a.exp_inv_off);
    dst_off[tid] = off[tid];
    if (tid == 0) dst_off[256] = off[256];

    uint wpos = off[tid];
    for (uint i = 0; i < total; i++) {
        if (sh_eids[i] == uint(tid)) {
            dst_asg[wpos] = i;
            dst_inv[i] = wpos;
            wpos++;
        }
    }
}

// Grid: (1, 1, 1), TG = 256 (1 thread per expert 0..255!)
kernel void k_q4_moe_group(
    device float * A [[buffer(2)]],
    constant MoeGroupArgs & a [[buffer(5)]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint cnt[256];
    threadgroup uint off[257];
    device const uint * eids = (device const uint *) (A + a.exp_ids_off);
    const uint total = a.m_tokens * TOP_EXP;
    uint c = 0u;
    for (uint i = 0; i < total; i++) {
        if (eids[i] == uint(tid)) c++;
    }
    cnt[tid] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint * dst_off = (device uint *) (A + a.exp_off_off);
    if (tid == 0) {
        uint run = 0u;
        uint n_act = 0u;
        for (uint e = 0; e < 256u; e++) {
            off[e] = run;
            if (cnt[e] > 0u) {
                dst_off[260u + n_act] = e;
                n_act++;
                run += cnt[e];
            }
        }
        off[256] = run;
        dst_off[257] = n_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint * dst_asg = (device uint *) (A + a.exp_assign_off);
    device uint * dst_inv = (device uint *) (A + a.exp_inv_off);
    dst_off[tid] = off[tid];
    if (tid == 0) dst_off[256] = off[256];

    uint wpos = off[tid];
    for (uint i = 0; i < total; i++) {
        if (eids[i] == uint(tid)) {
            dst_asg[wpos] = i; // packed (m * TOP_EXP + slot)
            dst_inv[i] = wpos;
            wpos++;
        }
    }
}

// Gather token hidden states into expert-grouped contiguous `half` slab [m*8, E]. Grid: (m*TOP_EXP, 1, 1), TG = 256
struct MoeGatherArgs { uint in_off, exp_assign_off, out_h_off; };

kernel void k_q4_moe_gather_in(
    device float * A [[buffer(2)]],
    constant MoeGatherArgs & a [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint pair = ((device const uint *) (A + a.exp_assign_off))[g];
    const uint m = pair >> 3;
    device const float * src = A + a.in_off + m * E;
    device half * dst = ((device half *) (A + a.out_h_off)) + ulong(g) * E;
    for (uint i = tid; i < E; i += 256u) {
        dst[i] = half(src[i]);
    }
}

// SwiGLU(G, U) -> contiguous `half` slab [m*8, FF_EXP]. Grid: (ceil(n/256), 1, 1), TG = 256
struct MoeSwigluHArgs { uint g_off, u_off, out_h_off, n; };

kernel void k_q4_moe_swiglu_h(
    device float * A [[buffer(2)]],
    constant MoeSwigluHArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= a.n) return;
    const float g = A[a.g_off + idx];
    ((device half *) (A + a.out_h_off))[idx] = half((g * sigm(g)) * A[a.u_off + idx]);
}

// Metal 4 NA Grouped Expert GEMM: W_exp[eid] (rows x cols) @ X_h[s0..s1, cols] -> Y_f32[s0..s1, rows]
// Native FP16xFP16->FP32 (`sa = 8 KiB`, NRB = 32, zero `sb` spill!). Grid: (rows / 32, max_act, 1), TG = 128
struct MoeMtArgs {
    uint w_lo, w_hi, row_bytes, rows, cols;
    uint in_h_off, exp_off_off, out_off;
};

template <uint WTYPE, int NRB>
inline void q4_moe_mt_impl(
    device const uchar * W,
    device float * A,
    constant MoeMtArgs & a,
    threadgroup half * sa,
    uint2 gid,
    ushort tid
) {
    device const uint * eoff = (device const uint *) (A + a.exp_off_off);
    const uint n_act = eoff[257];
    if (gid.y >= n_act) return;
    const uint eid = eoff[260u + gid.y];
    const uint s0 = eoff[eid];
    const uint s1 = eoff[eid + 1u];
    const int cnt = int(s1 - s0);
    if (cnt <= 0) return;

    const int M = int(a.rows);
    const int K = int(a.cols);
    const int ra = int(gid.x) * MT_NRA;
    const uint wr = uint(tid) >> 2;
    const uint wk = (uint(tid) & 3u) << 5;
    const bool wvalid = (ra + int(wr)) < M;
    const ulong exp_base = ((ulong(a.w_hi) << 32) | ulong(a.w_lo)) + ulong(eid) * ulong(M) * ulong(a.row_bytes);
    device const uchar * wrow = W + exp_base + ulong(min(ra + int(wr), M - 1)) * ulong(a.row_bytes);

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    device half * ptrB = ((device half *) (A + a.in_h_off)) + ulong(s0) * ulong(K);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, cnt), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    device float * dst_base = A + a.out_off + ulong(s0) * ulong(M);
    const int tileM = min(MT_NRA, M - ra);

    for (int rb = 0; rb < cnt; rb += NRB) {
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
        for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

        for (int k0 = 0; k0 < K; k0 += MT_BK) {
            q4_deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tBv = tensor(ptrB + ulong(rb) * ulong(K) + ulong(k0), dextents<int32_t, 2>(MT_BK, cnt - rb), array<int, 2>({1, K}));
            mm.run(tBv, tA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int tileN = min(NRB, cnt - rb);
        auto tC = tensor(dst_base + ulong(rb) * ulong(M) + ulong(ra), dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
        cT.store(tC);
    }
}

kernel void k_q4_moe_mt_q4k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant MoeMtArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_moe_mt_impl<T_Q4_K, 16>(W, A, a, sa, gid, tid);
}
kernel void k_q4_moe_mt_q5k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant MoeMtArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_moe_mt_impl<T_Q5_K, 16>(W, A, a, sa, gid, tid);
}
kernel void k_q4_moe_mt_q6k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant MoeMtArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK];
    q4_moe_mt_impl<T_Q6_K, 16>(W, A, a, sa, gid, tid);
}

template <uint WTYPE>
inline void deq_exp_qk45_pair(
    device const uchar * row, uint boff, uint g, uint j4, uint sh1, uint sh2,
    thread float4 & wlo, thread float4 & whi
) {
    device const uchar * b = row + boff;
    const float d = f16_load(b), dmin = f16_load(b + 2u);
    device const uchar * sc = b + 4u;
    float d1, m1, d2, m2;
    qk45_scale_min(sh1, sc, d1, m1, d, dmin);
    qk45_scale_min(sh2, sc, d2, m2, d, dmin);
    const uint qs_off = (WTYPE == T_Q4_K) ? 16u : 48u;
    const packed_uchar4 q4 = *(device const packed_uchar4 *) (b + qs_off + g * 32u + j4);
    if (WTYPE == T_Q4_K) {
        wlo = float4(q4.x & 0xFu, q4.y & 0xFu, q4.z & 0xFu, q4.w & 0xFu) * d1 - m1;
        whi = float4(q4.x >> 4,   q4.y >> 4,   q4.z >> 4,   q4.w >> 4)   * d2 - m2;
    } else {
        const packed_uchar4 h4 = *(device const packed_uchar4 *) (b + 16u + j4);
        wlo = float4(
            (q4.x & 0xFu) | (((h4.x >> sh1) & 1u) << 4), (q4.y & 0xFu) | (((h4.y >> sh1) & 1u) << 4),
            (q4.z & 0xFu) | (((h4.z >> sh1) & 1u) << 4), (q4.w & 0xFu) | (((h4.w >> sh1) & 1u) << 4)
        ) * d1 - m1;
        whi = float4(
            (q4.x >> 4) | (((h4.x >> sh2) & 1u) << 4), (q4.y >> 4) | (((h4.y >> sh2) & 1u) << 4),
            (q4.z >> 4) | (((h4.z >> sh2) & 1u) << 4), (q4.w >> 4) | (((h4.w >> sh2) & 1u) << 4)
        ) * d2 - m2;
    }
}

// Zero-spill Multi-Row (NR=2) Single-Pass Gate+Up Expert Dot (ONLY 1 wlo/whi pair live at a time -> max occupancy!)
template <uint C, uint WTYPE>
inline void dot_exp_gu_nr2_c(
    device const uchar * wg0, device const uchar * wg1,
    device const uchar * wu0, device const uchar * wu1,
    device const float * const thread * xs,
    uint cols, ushort lane,
    thread float * g0_out, thread float * g1_out,
    thread float * u0_out, thread float * u1_out
) {
    const uint nb = cols >> 8;
    const uint g  = lane >> 3;
    const uint j4 = (lane & 7u) << 2;
    const uint sh1 = g * 2u;
    const uint sh2 = g * 2u + 1u;
    const uint stride_b = (WTYPE == T_Q4_K) ? 144u : 176u;
    float sg0[C], sg1[C], su0[C], su1[C];
    #pragma unroll
    for (uint c = 0; c < C; c++) { sg0[c] = 0.0f; sg1[c] = 0.0f; su0[c] = 0.0f; su1[c] = 0.0f; }

    for (uint ib = 0; ib < nb; ib++) {
        const uint boff = ib * stride_b;
        const uint x0 = ib * 256u + g * 64u + j4;
        float4 xlo[C], xhi[C];
        #pragma unroll
        for (uint c = 0; c < C; c++) {
            xlo[c] = *(device const float4 *) (xs[c] + x0);
            xhi[c] = *(device const float4 *) (xs[c] + x0 + 32u);
        }
        float4 wl, wh;
        deq_exp_qk45_pair<WTYPE>(wg0, boff, g, j4, sh1, sh2, wl, wh);
        #pragma unroll
        for (uint c = 0; c < C; c++) sg0[c] += dot(wl, xlo[c]) + dot(wh, xhi[c]);
        deq_exp_qk45_pair<WTYPE>(wg1, boff, g, j4, sh1, sh2, wl, wh);
        #pragma unroll
        for (uint c = 0; c < C; c++) sg1[c] += dot(wl, xlo[c]) + dot(wh, xhi[c]);
        deq_exp_qk45_pair<WTYPE>(wu0, boff, g, j4, sh1, sh2, wl, wh);
        #pragma unroll
        for (uint c = 0; c < C; c++) su0[c] += dot(wl, xlo[c]) + dot(wh, xhi[c]);
        deq_exp_qk45_pair<WTYPE>(wu1, boff, g, j4, sh1, sh2, wl, wh);
        #pragma unroll
        for (uint c = 0; c < C; c++) su1[c] += dot(wl, xlo[c]) + dot(wh, xhi[c]);
    }
    #pragma unroll
    for (uint c = 0; c < C; c++) {
        g0_out[c] = simd_sum(sg0[c]); g1_out[c] = simd_sum(sg1[c]);
        u0_out[c] = simd_sum(su0[c]); u1_out[c] = simd_sum(su1[c]);
    }
}

// Zero-spill Multi-Row (NR=4) Down-Proj Expert Dot (ONLY 1 wlo/whi pair live at a time -> max occupancy!)
template <uint C, uint WTYPE>
inline void dot_exp_nr4_c(
    device const uchar * row0, uint row_bytes,
    device const float * const thread * xs,
    uint cols, ushort lane,
    thread float * o0, thread float * o1, thread float * o2, thread float * o3
) {
    const uint nb = cols >> 8;
    float s0[C], s1[C], s2[C], s3[C];
    #pragma unroll
    for (uint c = 0; c < C; c++) { s0[c] = 0.0f; s1[c] = 0.0f; s2[c] = 0.0f; s3[c] = 0.0f; }

    if (WTYPE == T_Q6_K) {
        const uint half_i = lane >> 4;
        const uint sub = (lane >> 3) & 1u;
        const uint l4 = (lane & 7u) << 2;
        const uint is = l4 >> 4;
        const uint sh_lo = sub * 2u;
        const uint sh_hi = sh_lo + 4u;
        const uint x_lane = half_i * 128u + sub * 32u + l4;
        for (uint ib = 0; ib < nb; ib++) {
            const uint boff = ib * 210u;
            const uint x0 = ib * 256u + x_lane;
            float4 xlo[C], xhi[C];
            #pragma unroll
            for (uint c = 0; c < C; c++) {
                device const float * xp = xs[c] + x0;
                xlo[c] = *(device const float4 *) xp;
                xhi[c] = *(device const float4 *) (xp + 64u);
            }
            #pragma unroll
            for (uint r = 0; r < 4u; r++) {
                device const uchar * b = row0 + ulong(r) * ulong(row_bytes) + boff;
                const float d = f16_load(b + 208u);
                const packed_uchar4 ql4 = *(device const packed_uchar4 *) (b + half_i * 64u + sub * 32u + l4);
                const packed_uchar4 qh4 = *(device const packed_uchar4 *) (b + 128u + half_i * 32u + l4);
                device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
                const float4 wl = float4(
                    int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
                    int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
                    int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
                    int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
                ) * (d * float(sch[is + sh_lo]));
                const float4 wh = float4(
                    int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
                    int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
                    int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
                    int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
                ) * (d * float(sch[is + sh_hi]));
                #pragma unroll
                for (uint c = 0; c < C; c++) {
                    const float dp = dot(wl, xlo[c]) + dot(wh, xhi[c]);
                    if (r == 0u) s0[c] += dp;
                    else if (r == 1u) s1[c] += dp;
                    else if (r == 2u) s2[c] += dp;
                    else s3[c] += dp;
                }
            }
        }
    } else {
        const uint g  = lane >> 3;
        const uint j4 = (lane & 7u) << 2;
        const uint sh1 = g * 2u;
        const uint sh2 = g * 2u + 1u;
        for (uint ib = 0; ib < nb; ib++) {
            const uint boff = ib * 176u;
            const uint x0 = ib * 256u + g * 64u + j4;
            float4 xlo[C], xhi[C];
            #pragma unroll
            for (uint c = 0; c < C; c++) {
                xlo[c] = *(device const float4 *) (xs[c] + x0);
                xhi[c] = *(device const float4 *) (xs[c] + x0 + 32u);
            }
            #pragma unroll
            for (uint r = 0; r < 4u; r++) {
                device const uchar * b = row0 + ulong(r) * ulong(row_bytes) + boff;
                const float d = f16_load(b), dmin = f16_load(b + 2u);
                device const uchar * sc = b + 4u;
                float d1, m1, d2, m2;
                qk45_scale_min(sh1, sc, d1, m1, d, dmin);
                qk45_scale_min(sh2, sc, d2, m2, d, dmin);
                const packed_uchar4 h4 = *(device const packed_uchar4 *) (b + 16u + j4);
                const packed_uchar4 q4 = *(device const packed_uchar4 *) (b + 48u + g * 32u + j4);
                const float4 wl = float4(
                    (q4.x & 0xFu) | (((h4.x >> sh1) & 1u) << 4), (q4.y & 0xFu) | (((h4.y >> sh1) & 1u) << 4),
                    (q4.z & 0xFu) | (((h4.z >> sh1) & 1u) << 4), (q4.w & 0xFu) | (((h4.w >> sh1) & 1u) << 4)
                ) * d1 - m1;
                const float4 wh = float4(
                    (q4.x >> 4) | (((h4.x >> sh2) & 1u) << 4), (q4.y >> 4) | (((h4.y >> sh2) & 1u) << 4),
                    (q4.z >> 4) | (((h4.z >> sh2) & 1u) << 4), (q4.w >> 4) | (((h4.w >> sh2) & 1u) << 4)
                ) * d2 - m2;
                #pragma unroll
                for (uint c = 0; c < C; c++) {
                    const float dp = dot(wl, xlo[c]) + dot(wh, xhi[c]);
                    if (r == 0u) s0[c] += dp;
                    else if (r == 1u) s1[c] += dp;
                    else if (r == 2u) s2[c] += dp;
                    else s3[c] += dp;
                }
            }
        }
    }
    #pragma unroll
    for (uint c = 0; c < C; c++) {
        o0[c] = simd_sum(s0[c]); o1[c] = simd_sum(s1[c]);
        o2[c] = simd_sum(s2[c]); o3[c] = simd_sum(s3[c]);
    }
}

// Zero-spill compacted active-expert MoE for M = 2..32 (NR=1 for full 40-core MLP & zero register spill!)
// Grid: (FF_EXP / 4 = 128, max_act, 1), TG = 128
struct MoeDedupGateUpArgs {
    uint wg_lo, wg_hi, wg_row_bytes, wg_ty;
    uint wu_lo, wu_hi, wu_row_bytes, wu_ty;
    uint in_off, exp_off_off, exp_assign_off, mid_off;
};

kernel void k_q4_moe_gate_up_dedup(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant MoeDedupGateUpArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const uint * eoff = (device const uint *) (A + a.exp_off_off);
    const uint n_act = eoff[257];
    if (gid.y >= n_act) return;
    const uint eid = eoff[260u + gid.y];
    const uint r = gid.x * 4u + sg;
    if (r >= FF_EXP) return;

    const uint s0 = eoff[eid];
    const uint s1 = eoff[eid + 1u];
    device const uint * easg = (device const uint *) (A + a.exp_assign_off);
    const ulong wg_row = ((ulong(a.wg_hi) << 32) | ulong(a.wg_lo)) + ulong(eid) * ulong(FF_EXP) * ulong(a.wg_row_bytes) + ulong(r) * ulong(a.wg_row_bytes);
    const ulong wu_row = ((ulong(a.wu_hi) << 32) | ulong(a.wu_lo)) + ulong(eid) * ulong(FF_EXP) * ulong(a.wu_row_bytes) + ulong(r) * ulong(a.wu_row_bytes);

    for (uint p = s0; p < s1; p += 4u) {
        const uint cnt = min(4u, s1 - p);
        device const float * xs[4];
        for (uint c = 0; c < cnt; c++) {
            xs[c] = A + a.in_off + (easg[p + c] >> 3) * E;
        }
        float gv[4], uv[4];
        dot_exp_dev_n(a.wg_ty, W + wg_row, xs, cnt, E, lane, gv);
        dot_exp_dev_n(a.wu_ty, W + wu_row, xs, cnt, E, lane, uv);
        if (lane == 0) {
            for (uint c = 0; c < cnt; c++) {
                A[a.mid_off + ulong(p + c) * FF_EXP + r] = (gv[c] * sigm(gv[c])) * uv[c];
            }
        }
    }
}

struct MoeDedupDownArgs {
    uint wd_lo, wd_hi, wd_row_bytes, wd_ty;
    uint mid_off, exp_off_off, exp_out_off;
};

// Zero-spill Dedup MoE Down (NR=1 -> 4 rows/TG, full 40-core memory-level parallelism!)
// Grid: (E / 4 = 512, min(N_EXP, m * TOP_EXP), 1), TG = 128
kernel void k_q4_moe_down_dedup(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant MoeDedupDownArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const uint * eoff = (device const uint *) (A + a.exp_off_off);
    const uint n_act = eoff[257];
    if (gid.y >= n_act) return;
    const uint eid = eoff[260u + gid.y];
    const uint r = gid.x * 4u + sg;
    if (r >= E) return;

    const uint s0 = eoff[eid];
    const uint s1 = eoff[eid + 1u];
    const ulong wd_row = ((ulong(a.wd_hi) << 32) | ulong(a.wd_lo)) + ulong(eid) * ulong(E) * ulong(a.wd_row_bytes) + ulong(r) * ulong(a.wd_row_bytes);

    for (uint p = s0; p < s1; p += 4u) {
        const uint cnt = min(4u, s1 - p);
        device const float * xs[4];
        for (uint c = 0; c < cnt; c++) {
            xs[c] = A + a.mid_off + ulong(p + c) * FF_EXP;
        }
        float dv[4];
        dot_exp_dev_n(a.wd_ty, W + wd_row, xs, cnt, FF_EXP, lane, dv);
        if (lane == 0) {
            for (uint c = 0; c < cnt; c++) {
                A[a.exp_out_off + ulong(p + c) * E + r] = dv[c];
            }
        }
    }
}

// Batched SwiGLU for Shared Expert
struct SwigluArgs { uint gate_off, up_off, out_off, n; };

kernel void k_q4_swiglu(
    device float * A [[buffer(2)]],
    constant SwigluArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= a.n) return;
    const float g = A[a.gate_off + idx];
    A[a.out_off + idx] = (g * sigm(g)) * A[a.up_off + idx];
}
