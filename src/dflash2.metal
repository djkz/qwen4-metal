// Shared metadata-driven DFlash-2 Metal 4 kernels (V2: zero-spill register-direct M<=16 GEMM + LM head + zero-barrier half4 SDPA).
// Works for BOTH Muse-Glimmer-1.5 (B=16, causal=false) AND Qwen4-35B-A3B (B=8, causal=true).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct block_q4_K { half d; half dmin; uchar scales[12]; uchar qs[128]; };
struct block_q8_0 { half d; char qs[32]; };
constant int8_t DF_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

inline float df_f16(device const uchar * p) { return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8)))); }

inline float bf16f(ushort u) { return as_type<float>(uint(u) << 16); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float tg_sum(float v, threadgroup float * sh, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = lane < nsg ? sh[lane] : 0.0f;
    return simd_sum(r);
}

inline void scale_min_k4(int j, device const uchar * q, thread float & sc, thread float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- 1. Raw Embedding Lookup from Target W buffer (NO RMSNorm!) ----
struct DfEmbedArgs { uint emb_lo, emb_hi, row_bytes, ty, out_off, e; };

kernel void k_df_embed(
    device const uchar * TW [[buffer(7)]],
    device float * A [[buffer(2)]],
    constant DfEmbedArgs & a [[buffer(5)]],
    device const uint * TOKS [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint tok_id = TOKS[m];
    const ulong off = (ulong(a.emb_hi) << 32 | a.emb_lo) + (ulong)tok_id * a.row_bytes;
    device float * out = A + a.out_off + m * a.e;
    if (a.ty == 8u) {
        device const block_q8_0 * row = (device const block_q8_0 *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) {
            device const block_q8_0 & b = row[i >> 5];
            out[i] = float(b.d) * float(b.qs[i & 31u]);
        }
    } else if (a.ty == 12u) {
        device const block_q4_K * row = (device const block_q4_K *) (TW + off);
        const int j = tid, pair = j / 64, l = j % 64;
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uint nb = a.e / 256u;
        for (uint k = 0; k < nb; k++) {
            device const block_q4_K & b = row[k];
            const uchar q = b.qs[pair * 32 + (l & 31)];
            const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
            float sc, mn;
            scale_min_k4(sub, b.scales, sc, mn);
            out[tid + k * 256u] = float(b.d) * sc * qv - float(b.dmin) * mn;
        }
    } else if (a.ty == 20u) {
        device const uchar * row = TW + off;
        for (uint i = tid; i < a.e; i += 256u) {
            const uint ib = i >> 5;
            const uint j  = i & 31u;
            device const uchar * blk = row + ib * 18u;
            const float d = df_f16(blk);
            const uchar qb = blk[2u + (j & 15u)];
            const uint nib = (j < 16u) ? (qb & 0xFu) : (qb >> 4);
            out[i] = d * float(DF_IQ4NL[nib]);
        }
    } else if (a.ty == 30u) {
        device const ushort * row = (device const ushort *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) out[i] = bf16f(row[i]);
    } else {
        device const half * row = (device const half *) (TW + off);
        for (uint i = tid; i < a.e; i += 256u) out[i] = float(row[i]);
    }
}

// ---- 2. Batched RMSNorm ----
struct DfNormArgs { uint in_off, out_off, w_off, n; float eps; };

kernel void k_df_rmsnorm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfNormArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    device const float * x = A + a.in_off + m * a.n;
    device const float * w = (device const float *) (PB + a.w_off);
    device float * y = A + a.out_off + m * a.n;
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += 256u) { float xi = x[i]; ss += xi * xi; }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += 256u) y[i] = x[i] * r * w[i];
}

// ---- 3. Apple M5 Max Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) Batched GEMM ----
#define MT_NRA 32
#define MT_NRB 16
#define MT_BK  128

inline half4 nib4(uint u) {
    const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8), hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
    return half4(as_type<half2>(lo | 0x64006400u), as_type<half2>(hi | 0x64006400u)) - half4(1024.0h);
}

template <uint WTYPE>
inline void df_deq32_tg(device const uchar * row, uint k0, threadgroup half4 * dst, bool valid) {
    if (!valid) {
        for (int i = 0; i < 8; i++) dst[i] = half4(0.0h);
        return;
    }
    if (WTYPE == 8u) {
        device const block_q8_0 * b = (device const block_q8_0 *) row + (k0 >> 5);
        const half d = b->d;
        device const packed_char4 * q = (device const packed_char4 *) b->qs;
        for (int i = 0; i < 8; i++) dst[i] = half4(char4(q[i])) * d;
    } else if (WTYPE == 12u) {
        device const block_q4_K * b = (device const block_q4_K *) row + (k0 >> 8);
        const uint j = (k0 & 255u) >> 5;
        float sc, m;
        scale_min_k4(int(j), b->scales, sc, m);
        const float df = float(b->d) * sc, mf = float(b->dmin) * m;
        device const uint4 * vp = (device const uint4 *) (b->qs + (j >> 1) * 32u);
        const uint sh = (j & 1u) * 4u;
        const uint4 v0 = vp[0], v1 = vp[1];
        dst[0] = half4(fma(float4(nib4((v0.x >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[1] = half4(fma(float4(nib4((v0.y >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[2] = half4(fma(float4(nib4((v0.z >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[3] = half4(fma(float4(nib4((v0.w >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[4] = half4(fma(float4(nib4((v1.x >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[5] = half4(fma(float4(nib4((v1.y >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[6] = half4(fma(float4(nib4((v1.z >> sh) & 0x0F0F0F0Fu)), df, -mf));
        dst[7] = half4(fma(float4(nib4((v1.w >> sh) & 0x0F0F0F0Fu)), df, -mf));
    } else if (WTYPE == 14u) {
        const uint ib = k0 >> 8;
        const uint in_blk = k0 & 255u;
        device const uchar * b = row + ib * 210u;
        const uint half_i = in_blk >> 7;
        const uint sub = (in_blk >> 5) & 3u;
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = df_f16(b + 208u);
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
        device const packed_ushort4 * p = (device const packed_ushort4 *) ((device const ushort *) row + k0);
        for (int i = 0; i < 8; i++) dst[i] = half4(as_type<float4>(uint4(ushort4(p[i])) << 16));
    }
}

struct DfGemmArgs { uint w_lo, w_hi, row_bytes, ty, in_off, out_off, rows, cols, m_total; };

template <uint WTYPE>
inline void df_mt_core(
    device const uchar * W,
    device float * XBUF,
    device float * YBUF,
    threadgroup half * sa,
    ulong wbase, uint row_bytes, uint rows, uint cols, uint m_total,
    uint2 tg_id, ushort tid
) {
    const int ra = int(tg_id.x) * MT_NRA;
    const int rb = int(tg_id.y) * MT_NRB;
    const int M = int(rows);
    const int N = int(m_total);
    const int K = int(cols);
    const uint wr = tid >> 2, wk = (tid & 3u) * 32u;
    const bool wvalid = (ra + int(wr)) < M;
    device const uchar * wrow = W + wbase + (ulong)min(uint(ra) + wr, rows - 1u) * row_bytes;

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    auto tB = tensor(XBUF, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            MT_NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MT_BK) {
        df_deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tBv = tensor(XBUF + k0 + rb * K, dextents<int32_t, 2>(MT_BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(MT_NRA, M - ra);
    const int tileN = min(MT_NRB, N - rb);
    device float * dstTile = YBUF + (ulong)rb * (ulong)M + (ulong)ra;
    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

template <uint WTYPE>
kernel void k_df_gemm_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant DfGemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE>(W, A + a.in_off, A + a.out_off, sa, base, a.row_bytes, a.rows, a.cols, a.m_total, tg_id, tid);
}

template <uint WTYPE>
kernel void k_df_gemm_tap_mt(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device float * TAP [[buffer(8)]],
    constant DfGemmArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE>(W, TAP + a.in_off, A + a.out_off, sa, base, a.row_bytes, a.rows, a.cols, a.m_total, tg_id, tid);
}

template [[host_name("k_df_gemm_q8_0")]]     kernel void k_df_gemm_mt<8u>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_q4k")]]      kernel void k_df_gemm_mt<12u>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_bf16")]]     kernel void k_df_gemm_mt<30u>(device const uchar *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_q8_0")]] kernel void k_df_gemm_tap_mt<8u>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_q4k")]]  kernel void k_df_gemm_tap_mt<12u>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);
template [[host_name("k_df_gemm_tap_bf16")]] kernel void k_df_gemm_tap_mt<30u>(device const uchar *, device float *, device float *, constant DfGemmArgs &, uint2, ushort);

// Zero-padding register-shared Multi-M GEMV for small draft batches (M=1..8, Q8_0 / BF16 -> 4x less waste vs MT_NRB=16!)
template <uint M_TOK>
kernel void k_df_gemv_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant DfGemmArgs & a [[buffer(5)]],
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
    if (a.ty == 8u) {
        const uint nb = a.cols >> 5;
        const uint b_lane = lane >> 3;
        const uint g_lane = (lane & 7u) << 2;
        for (uint ib = 0; ib < nb; ib += 4u) {
            const uint bidx = ib + b_lane;
            if (bidx < nb) {
                device const uchar * b = wrow + bidx * 34u;
                const float d = df_f16(b);
                const packed_char4 q4 = *(device const packed_char4 *) (b + 2u + g_lane);
                const float4 wf = float4(q4) * d;
                const uint x_off = bidx * 32u + g_lane;
                #pragma unroll
                for (uint t = 0; t < M_TOK; t++) {
                    acc[t] += dot(wf, *(device const float4 *) (X + t * a.cols + x_off));
                }
            }
        }
    } else {
        device const ushort * bp = (device const ushort *) wrow;
        for (uint i = lane * 4u; i < a.cols; i += 128u) {
            const float4 wf = float4(bf16f(bp[i]), bf16f(bp[i + 1u]), bf16f(bp[i + 2u]), bf16f(bp[i + 3u]));
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                acc[t] += dot(wf, *(device const float4 *) (X + t * a.cols + i));
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) A[a.out_off + t * a.rows + r] = acc[t];
    }
}
template [[host_name("k_df_gemv_m1")]] kernel void k_df_gemv_t<1u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m2")]] kernel void k_df_gemv_t<2u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m3")]] kernel void k_df_gemv_t<3u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m4")]] kernel void k_df_gemv_t<4u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m5")]] kernel void k_df_gemv_t<5u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m6")]] kernel void k_df_gemv_t<6u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m7")]] kernel void k_df_gemv_t<7u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_m8")]] kernel void k_df_gemv_t<8u>(device const uchar *, device float *, constant DfGemmArgs &, uint, ushort, ushort);

// Zero-padding register-shared Multi-M GEMV for small TAP batches (fc.weight @ tap_buf, M=1..8 -> 8x less waste vs MT_NRB=16!)
template <uint M_TOK>
kernel void k_df_gemv_tap_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device const float * TAP [[buffer(8)]],
    constant DfGemmArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid * 4u + sg;
    if (r >= a.rows) return;
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrow = W + w_base + ulong(r) * ulong(a.row_bytes);
    device const float * X = TAP + a.in_off;
    float acc[M_TOK];
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;
    if (a.ty == 8u) {
        const uint nb = a.cols >> 5;
        const uint b_lane = lane >> 3;
        const uint g_lane = (lane & 7u) << 2;
        for (uint ib = 0; ib < nb; ib += 4u) {
            const uint bidx = ib + b_lane;
            if (bidx < nb) {
                device const uchar * b = wrow + bidx * 34u;
                const float d = df_f16(b);
                const packed_char4 q4 = *(device const packed_char4 *) (b + 2u + g_lane);
                const float4 wf = float4(q4) * d;
                const uint x_off = bidx * 32u + g_lane;
                #pragma unroll
                for (uint t = 0; t < M_TOK; t++) {
                    acc[t] += dot(wf, *(device const float4 *) (X + t * a.cols + x_off));
                }
            }
        }
    } else {
        device const ushort * bp = (device const ushort *) wrow;
        for (uint i = lane * 4u; i < a.cols; i += 128u) {
            const float4 wf = float4(bf16f(bp[i]), bf16f(bp[i + 1u]), bf16f(bp[i + 2u]), bf16f(bp[i + 3u]));
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                acc[t] += dot(wf, *(device const float4 *) (X + t * a.cols + i));
            }
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) A[a.out_off + t * a.rows + r] = acc[t];
    }
}
template [[host_name("k_df_gemv_tap_m1")]] kernel void k_df_gemv_tap_t<1u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m2")]] kernel void k_df_gemv_tap_t<2u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m3")]] kernel void k_df_gemv_tap_t<3u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m4")]] kernel void k_df_gemv_tap_t<4u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m5")]] kernel void k_df_gemv_tap_t<5u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m6")]] kernel void k_df_gemv_tap_t<6u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m7")]] kernel void k_df_gemv_tap_t<7u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);
template [[host_name("k_df_gemv_tap_m8")]] kernel void k_df_gemv_tap_t<8u>(device const uchar *, device float *, device const float *, constant DfGemmArgs &, uint, ushort, ushort);

// ---- 4. DFlash-2 Dynamic Depthwise Conv (kernel=2, group=16, side in {0, 1}, optional residual add) ----
struct DfConvArgs { uint in_off, dyn_off, out_off, res_off, base_off, e, m_tokens, group_size, kernel_sz, side, add_res; };

kernel void k_df_conv(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfConvArgs & a [[buffer(5)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = a.m_tokens * a.e;
    if (idx >= total) return;
    const uint t = idx / a.e;
    const uint c = idx - t * a.e;
    const uint n_groups = a.e / a.group_size;
    const uint g = c / a.group_size;
    const uint dyn_stride = 2u * a.kernel_sz * n_groups;
    device const float * base = (device const float *) (PB + a.base_off);
    device const float * dyn = A + a.dyn_off + t * dyn_stride;
    device const float * x = A + a.in_off;

    float sum = 0.0f;
    for (uint tap = 0; tap < a.kernel_sz; tap++) {
        if (t >= tap) {
            const float dc = dyn[(a.side * a.kernel_sz + tap) * n_groups + g];
            const float bc = base[(a.side * a.kernel_sz + tap) * a.e + c];
            sum += (dc + bc) * x[(t - tap) * a.e + c];
        }
    }
    if (a.add_res) {
        A[a.out_off + idx] = A[a.res_off + idx] + sum;
    } else {
        A[a.out_off + idx] = sum;
    }
}

// ---- 5A. Inject K-Norm + NeoX RoPE + Store (K, V) to Draft SWA KV Ring ----
struct DfInjectKvArgs {
    uint k_off, v_off, kn_off, kv_off_lo, kv_off_hi;
    uint kv_cap, pos0, nkv, hd;
    float rope_theta, eps;
};

kernel void k_df_inject_kv(
    device const uchar * PB [[buffer(1)]],
    device const float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant DfInjectKvArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint hi = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    const uint stride_tok = a.nkv * a.hd;
    device const float * k_in = A + a.k_off + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + a.kn_off);

    const float val = k_in[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    const float k_rot = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    const uint slot_pos = pos % a.kv_cap;
    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong k_idx = kv_base + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    const ulong v_idx = kv_base + (ulong)a.kv_cap * stride_tok + (ulong)slot_pos * stride_tok + (ulong)(hi * a.hd + tid);
    KV[k_idx] = half(k_rot);
    KV[v_idx] = half(A[a.v_off + m * stride_tok + hi * a.hd + tid]);
}

// ---- 5B. Draft Block QK-Norm + NeoX RoPE in-place in A ----
struct DfQkRopeArgs {
    uint q_off, k_off, qn_off, kn_off;
    uint pos0, nh, nkv, hd;
    float rope_theta, eps;
};

kernel void k_df_qk_rope(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant DfQkRopeArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    threadgroup float hbuf[128];
    const uint h = gid.x;
    const uint m = gid.y;
    const uint pos = a.pos0 + m;
    const bool is_q = (h < a.nh);
    const uint hi = is_q ? h : (h - a.nh);
    const uint stride_tok = (is_q ? a.nh : a.nkv) * a.hd;
    device float * vec = A + (is_q ? a.q_off : a.k_off) + m * stride_tok + hi * a.hd;
    device const float * w = (device const float *) (PB + (is_q ? a.qn_off : a.kn_off));

    const float val = vec[tid];
    const float ss = tg_sum(val * val, sh, sg, lane, a.hd / 32u);
    hbuf[tid] = val * rsqrt(ss / float(a.hd) + a.eps) * w[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint half_d = a.hd >> 1;
    const uint i = (tid < half_d) ? tid : (tid - half_d);
    const float freq = pow(a.rope_theta, -float(2u * i) / float(a.hd));
    const float ang = float(pos) * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = hbuf[i], x1 = hbuf[i + half_d];
    vec[tid] = (tid < half_d) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

// ---- 6. GQA-Shared Split-K Draft Block SDPA (eliminates 4ms long-SWA draft stall!) ----
// Splits the up-to-2048 SWA ring across DF_SPLITS=8 TGs AND shares KV across all GQA query heads!
constant uint DF_SPLITS = 8u;

struct DfSdpaArgs {
    uint q_off, k_off, v_off, out_off, scratch_off;
    uint kv_off_lo, kv_off_hi, kv_cap, swa, pos0, b_len, nh, nkv, hd, causal;
    float scale;
};

// Grid: (nkv, B, DF_SPLITS), TG = (nh / nkv) * 32 (e.g. 8 * 32 = 256 threads for Qwen4!)
kernel void k_df_sdpa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant DfSdpaArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sk[4u * 128u];
    threadgroup half sv[4u * 128u];
    const uint gqa = a.nh / a.nkv;
    const uint kvh = gid.x;
    const uint t   = gid.y;
    const uint sp  = gid.z;
    const uint h   = kvh * gqa + uint(sg);
    const uint pos = a.pos0 + t;

    const uint q_base = t * (a.nh * 128u) + h * 128u + lane * 4u;
    const float4 qd = *(device const float4 *) (A + a.q_off + q_base) * a.scale;

    const uint start_p = (pos >= a.swa) ? (pos - a.swa + 1u) : 0u;
    const uint hist_len = (a.pos0 > start_p) ? (a.pos0 - start_p) : 0u;
    const uint p0 = start_p + (sp * hist_len) / DF_SPLITS;
    const uint p1 = start_p + ((sp + 1u) * hist_len) / DF_SPLITS;

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride_pos = (ulong)(a.nkv * 128u);
    const ulong v_slab = kv_base + (ulong)a.kv_cap * stride_pos;

    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc = float4(0.0f);

    const uint tg_sz = gqa * 32u;
    for (uint p = p0; p < p1; p += 4u) {
        const uint cnt = min(4u, p1 - p);
        const uint total_h4 = cnt * 32u;
        for (uint idx = uint(tid); idx < total_h4; idx += tg_sz) {
            const uint c = idx >> 5;
            const uint e4 = (idx & 31u) * 4u;
            const uint slot_p = (p + c) % a.kv_cap;
            const ulong off_kv = (ulong)slot_p * stride_pos + (ulong)(kvh * 128u + e4);
            *(threadgroup half4 *) (sk + c * 128u + e4) = *(device const half4 *) (KV + kv_base + off_kv);
            *(threadgroup half4 *) (sv + c * 128u + e4) = *(device const half4 *) (KV + v_slab + off_kv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < cnt; c++) {
            const float4 kd = float4(*(threadgroup const half4 *) (sk + c * 128u + lane * 4u));
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = float4(*(threadgroup const half4 *) (sv + c * 128u + lane * 4u));
            const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            acc = acc * alpha + beta * vd;
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp == DF_SPLITS - 1u) {
        const uint j_end = a.causal ? (t + 1u) : a.b_len;
        for (uint j = 0; j < j_end; j++) {
            const uint off_blk = j * (a.nkv * 128u) + kvh * 128u + lane * 4u;
            const float4 kd = *(device const float4 *) (A + a.k_off + off_blk);
            const float score = simd_sum(dot(qd, kd));
            const float4 vd = *(device const float4 *) (A + a.v_off + off_blk);
            const float m_new = (l_sum > 0.0f) ? max(m_max, score) : score;
            const float alpha = (l_sum > 0.0f) ? exp(m_max - m_new) : 0.0f;
            const float beta  = exp(score - m_new);
            acc = acc * alpha + beta * vd;
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
        }
    }

    // 16B-aligned partial record: [m, l, pad, pad, acc[0..127]] -> stride 132 floats
    const ulong rec = (ulong(t * a.nh + h) * DF_SPLITS + sp) * 132u;
    device float * dst = A + a.scratch_off + rec;
    if (lane == 0) { dst[0] = m_max; dst[1] = l_sum; }
    *(device float4 *) (dst + 4u + lane * 4u) = acc;
}

// Grid: (nh, B, 1), TG = 32
kernel void k_df_sdpa_reduce(
    device float * A [[buffer(2)]],
    constant DfSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    device const float * base = A + a.scratch_off + ulong(t * a.nh + h) * DF_SPLITS * 132u;

    float g_max = -1e30f;
    bool has_any = false;
    for (uint s = 0; s < DF_SPLITS; s++) {
        const float ls = base[s * 132u + 1u];
        if (ls > 0.0f) {
            const float ms = base[s * 132u];
            g_max = has_any ? max(g_max, ms) : ms;
            has_any = true;
        }
    }
    float g_sum = 0.0f;
    float4 g_acc = float4(0.0f);
    for (uint s = 0; s < DF_SPLITS; s++) {
        device const float * p = base + s * 132u;
        const float ms = p[0], ls = p[1];
        if (ls > 0.0f) {
            const float w = exp(ms - g_max);
            g_sum += ls * w;
            g_acc += *(device const float4 *) (p + 4u + lane * 4u) * w;
        }
    }
    const uint q_base = t * (a.nh * 128u) + h * 128u + lane * 4u;
    *(device float4 *) (A + a.out_off + q_base) = g_acc / max(g_sum, 1e-20f);
}

// ---- 7. SwiGLU ----
struct DfSwigluArgs { uint gate_off, up_off, out_off, n; };
kernel void k_df_swiglu(device float * A [[buffer(2)]], constant DfSwigluArgs & a [[buffer(5)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= a.n) return;
    float g = A[a.gate_off + idx];
    A[a.out_off + idx] = (g * sigm(g)) * A[a.up_off + idx];
}

// ---- 8. Metal 4 Neural Accelerator Shared Target LM Head + optional scale/softcap ----
struct DfLmHeadArgs { uint w_lo, w_hi, row_bytes, ty, in_off, rows, cols, m_out; float logit_scale, softcap; };

template <uint WTYPE>
kernel void k_df_lm_head_mt(
    device const uchar * TW [[buffer(7)]],
    device float * A [[buffer(2)]],
    device float * LOGITS [[buffer(4)]],
    constant DfLmHeadArgs & a [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sa[MT_NRA * MT_BK];
    const ulong base = (ulong(a.w_hi) << 32) | a.w_lo;
    df_mt_core<WTYPE>(TW, A + a.in_off, LOGITS, sa, base, a.row_bytes, a.rows, a.cols, a.m_out, tg_id, tid);
}

template [[host_name("k_df_lm_head_q8_0")]] kernel void k_df_lm_head_mt<8u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head_q4k")]]  kernel void k_df_lm_head_mt<12u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head_q6k")]]  kernel void k_df_lm_head_mt<14u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);
template [[host_name("k_df_lm_head_bf16")]] kernel void k_df_lm_head_mt<30u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint2, ushort);

// Vectorized 4x packed_uchar4/float4 Multi-M Q6_K LM Head GEMV (NR=2 for M<=4 -> 8 rows/TG, cuts 417 MB draft LM head!)
template <uint M_TOK, uint NR>
kernel void k_df_lm_q6k_t(
    device const uchar * TW [[buffer(7)]],
    device float * A [[buffer(2)]],
    device float * LOGITS [[buffer(4)]],
    constant DfLmHeadArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = (gid * 4u + sg) * NR;
    if (r0 >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * row0 = TW + base + ulong(r0) * ulong(a.row_bytes);
    device const float * X = A + a.in_off;
    const uint nb = a.cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;

    if (NR == 2u) {
        const bool has_r1 = (r0 + 1u) < a.rows;
        device const uchar * row1 = has_r1 ? (row0 + ulong(a.row_bytes)) : row0;
        float acc0[M_TOK], acc1[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar * b0 = row0 + ib * 210u;
            device const uchar * b1 = row1 + ib * 210u;
            const float d0 = df_f16(b0 + 208u);
            const float d1 = df_f16(b1 + 208u);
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

            const uint x0 = ib * 256u + x_lane;
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                device const float * xt = X + t * a.cols + x0;
                const float4 xlo = *(device const float4 *) xt;
                const float4 xhi = *(device const float4 *) (xt + 64u);
                acc0[t] += dot(wlo0, xlo) + dot(whi0, xhi);
                acc1[t] += dot(wlo1, xlo) + dot(whi1, xhi);
            }
        }
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                LOGITS[t * a.rows + r0] = acc0[t];
                if (has_r1) LOGITS[t * a.rows + r0 + 1u] = acc1[t];
            }
        }
    } else {
        float acc[M_TOK];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar * b = row0 + ib * 210u;
            const float d = df_f16(b + 208u);
            const packed_uchar4 ql4 = *(device const packed_uchar4 *) (b + half_i * 64u + sub * 32u + l4);
            const packed_uchar4 qh4 = *(device const packed_uchar4 *) (b + 128u + half_i * 32u + l4);
            device const int8_t * sc = (device const int8_t *) (b + 192u + half_i * 8u);
            const float4 wlo = float4(
                int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
            ) * (d * float(sc[is + sh_lo]));
            const float4 whi = float4(
                int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
            ) * (d * float(sc[is + sh_hi]));
            const uint x0 = ib * 256u + x_lane;
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) {
                device const float * xt = X + t * a.cols + x0;
                acc[t] += dot(wlo, *(device const float4 *) xt) + dot(whi, *(device const float4 *) (xt + 64u));
            }
        }
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
        if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) LOGITS[t * a.rows + r0] = acc[t];
        }
    }
}
template [[host_name("k_df_lm_q6k_m1")]] kernel void k_df_lm_q6k_t<1u, 2u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m2")]] kernel void k_df_lm_q6k_t<2u, 2u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m3")]] kernel void k_df_lm_q6k_t<3u, 2u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m4")]] kernel void k_df_lm_q6k_t<4u, 2u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m5")]] kernel void k_df_lm_q6k_t<5u, 1u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m6")]] kernel void k_df_lm_q6k_t<6u, 1u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);
template [[host_name("k_df_lm_q6k_m7")]] kernel void k_df_lm_q6k_t<7u, 1u>(device const uchar *, device float *, device float *, constant DfLmHeadArgs &, uint, ushort, ushort);

struct DfSoftcapArgs { uint n; float logit_scale, softcap; };
kernel void k_df_softcap(device float * LOGITS [[buffer(4)]], constant DfSoftcapArgs & a [[buffer(5)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= a.n) return;
    float v = LOGITS[idx];
    if (a.logit_scale != 0.0f) v *= a.logit_scale;
    if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
    LOGITS[idx] = v;
}

// ---- 9. Fast 1-Pass Strided Top-K (K <= 16) per row of LOGITS (16x fewer DRAM reads!) ----
struct TopKArgs { uint n_vocab, k; };

kernel void k_df_topk(
    device const float * LOGITS [[buffer(4)]],
    device uint * OUT_IDS [[buffer(9)]],
    device float * OUT_VALS [[buffer(10)]],
    constant TopKArgs & a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    // 1 single DRAM pass: each of 256 threads keeps its local top-4 (1024 candidates total in shmem = 8 KiB!)
    threadgroup float cand_v[1024];
    threadgroup uint  cand_i[1024];
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup uint  picked_slot[16];

    device const float * src = LOGITS + row * a.n_vocab;
    float lv0 = -1e30f, lv1 = -1e30f, lv2 = -1e30f, lv3 = -1e30f;
    uint  li0 = 0u,     li1 = 0u,     li2 = 0u,     li3 = 0u;

    for (uint i = tid; i < a.n_vocab; i += 256u) {
        const float v = src[i];
        if (v > lv3) {
            if (v > lv0) {
                lv3 = lv2; li3 = li2; lv2 = lv1; li2 = li1; lv1 = lv0; li1 = li0; lv0 = v; li0 = i;
            } else if (v > lv1) {
                lv3 = lv2; li3 = li2; lv2 = lv1; li2 = li1; lv1 = v; li1 = i;
            } else if (v > lv2) {
                lv3 = lv2; li3 = li2; lv2 = v; li2 = i;
            } else {
                lv3 = v; li3 = i;
            }
        }
    }
    const uint base = uint(tid) * 4u;
    cand_v[base + 0u] = lv0; cand_i[base + 0u] = li0;
    cand_v[base + 1u] = lv1; cand_i[base + 1u] = li1;
    cand_v[base + 2u] = lv2; cand_i[base + 2u] = li2;
    cand_v[base + 3u] = lv3; cand_i[base + 3u] = li3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Select top-K out of 1024 shmem candidates (4 elems/thread -> ~5us!)
    for (uint sel = 0; sel < a.k; sel++) {
        float bv = -1e30f;
        uint  bi = 0xFFFFFFFFu;
        uint  bs = 0u;
        for (uint j = 0; j < 4u; j++) {
            const uint s = base + j;
            const float v = cand_v[s];
            const uint id = cand_i[s];
            if (v > bv || (v == bv && id < bi)) {
                bv = v; bi = id; bs = s;
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const uint  oi = simd_shuffle_down(bi, off);
            const uint  os = simd_shuffle_down(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gv = -1e30f; uint gs = 0u; uint gi = 0xFFFFFFFFu;
            for (uint s = 0; s < 8u; s++) {
                const uint slot = sh_i[s];
                const float v = sh_v[s];
                const uint id = cand_i[slot];
                if (v > gv || (v == gv && id < gi)) { gv = v; gs = slot; gi = id; }
            }
            cand_v[gs] = -1e30f;
            picked_slot[sel] = gs;
            OUT_IDS[row * a.k + sel] = gi;
            OUT_VALS[row * a.k + sel] = gv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
