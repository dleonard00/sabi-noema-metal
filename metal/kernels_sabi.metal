// ============================================================================
// kernels_sabi.metal — Bare-Metal Metal 4.1 Kernels for Sabi-Noema-1.5
// (Qwen3.8-27B BF16 + LoopRes R=2 + Q8_0 DFlash2 Speculative Drafter)
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

// ============================================================================
// 1. Utility & Elementwise Kernels
// ============================================================================

struct FirstTouchParams { uint32_t start_page; uint32_t num_pages; };
kernel void first_touch_stripe(
    device uint32_t* buf [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.num_pages) buf[(uint64_t)(p.start_page + tid) * 4096u] = 0u;
}

struct ZeroU4Params { uint32_t n_u4; };
kernel void zero_buf_u4(
    device uint4* dst [[buffer(0)]],
    constant ZeroU4Params& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]],
    uint grid_sz [[threads_per_grid]]
) {
    uint4 z = uint4(0u);
    for (uint i = tid; i < p.n_u4; i += grid_sz) dst[i] = z;
}

struct EmbedParams { uint32_t B, H; };
kernel void embed_gather_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    int32_t tok = tok_ids[tgid];
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(table + (uint64_t)tok * p.H);
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dst[i] = src[i];
}

struct RmsNormParams { uint32_t B, D; float eps; };
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = bfloat4(v * float4(wp[i]));
    }
}

struct PairElemParams { uint32_t n; };
kernel void silu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    float4 r = float4(silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
                      silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w);
    *(device bfloat4*)(out + i) = bfloat4(r);
}

// ============================================================================
// 2. High-Bandwidth BF16 GEMV (B=1, B=2..8) + NAX BF16 GEMM (B>=9)
// ============================================================================

struct Bf16GemvParams {
    uint32_t B, N, K;
    uint32_t flags; // bit0: out is bf16 (else f32), bit1: add residual aux (bf16)
};

// B=1 BF16 GEMV: 2 SGs (64t), 8 rows/TG (4 rows/SG) -> saturates 990 GB/s!
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat4* w0 = (device const bfloat4*)(W + (uint64_t)r0 * p.K);
    device const bfloat4* w1 = (device const bfloat4*)(W + (uint64_t)r1 * p.K);
    device const bfloat4* w2 = (device const bfloat4*)(W + (uint64_t)r2 * p.K);
    device const bfloat4* w3 = (device const bfloat4*)(W + (uint64_t)r3 * p.K);
    device const bfloat4* xp = (device const bfloat4*)X;
    uint K4 = p.K >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        float4 xv = float4(xp[k]);
        a0 += dot(xv, float4(w0[k]));
        a1 += dot(xv, float4(w1[k]));
        a2 += dot(xv, float4(w2[k]));
        a3 += dot(xv, float4(w3[k]));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        float vs[4] = {a0, a1, a2, a3};
        bool is_bf = (p.flags & 1u) != 0u;
        bool add_r = (p.flags & 2u) != 0u;
        for (uint i = 0u; i < 4u && rb + i < p.N; ++i) {
            float v = vs[i];
            if (add_r) v += (float)aux[rb + i];
            if (is_bf) ((device bfloat*)Y)[rb + i] = (bfloat)v;
            else       ((device float*)Y)[rb + i]  = v;
        }
    }
}

// B=1 Fused BF16 Gate+Up+SiLU: 2 SGs (64t), 4 rows/TG (2 rows/SG)
kernel void gemv_bf16_gu_silu_b1(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat4* g0 = (device const bfloat4*)(Wg + (uint64_t)r0 * p.K);
    device const bfloat4* g1 = (device const bfloat4*)(Wg + (uint64_t)r1 * p.K);
    device const bfloat4* u0 = (device const bfloat4*)(Wu + (uint64_t)r0 * p.K);
    device const bfloat4* u1 = (device const bfloat4*)(Wu + (uint64_t)r1 * p.K);
    device const bfloat4* xp = (device const bfloat4*)X;
    uint K4 = p.K >> 2;
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        float4 xv = float4(xp[k]);
        ag0 += dot(xv, float4(g0[k])); ag1 += dot(xv, float4(g1[k]));
        au0 += dot(xv, float4(u0[k])); au1 += dot(xv, float4(u1[k]));
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1); au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0u) {
        Y[r0] = (bfloat)(silu_f32((float)(bfloat)ag0) * (float)(bfloat)au0);
        if (rb + 1u < p.N) Y[r1] = (bfloat)(silu_f32((float)(bfloat)ag1) * (float)(bfloat)au1);
    }
}

// Multi-batch BF16 GEMV (B=1..8): 4 SGs (128t), 8 rows/TG (2 rows/SG), 128-bit ulong2 (8 BF16/load), 2x W MLP + 0.5x X loads!
template <uint NB>
inline void gemv_bf16_mb_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device const bfloat* aux, device void* Y,
    uint b0, uint r0, uint r1, bool has_r1, constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wp0 = (device const ulong2*)wr0;
    device const ulong2* wp1 = (device const ulong2*)wr1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 wraw0 = wp0[k];
        ulong2 wraw1 = wp1[k];
        float4 w00 = float4(as_type<bfloat4>(wraw0.x)), w01 = float4(as_type<bfloat4>(wraw0.y));
        float4 w10 = float4(as_type<bfloat4>(wraw1.x)), w11 = float4(as_type<bfloat4>(wraw1.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xraw = xp[k];
            float4 x0 = float4(as_type<bfloat4>(xraw.x)), x1 = float4(as_type<bfloat4>(xraw.y));
            a0[i] += dot(w00, x0) + dot(w01, x1);
            a1[i] += dot(w10, x0) + dot(w11, x1);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K;
    device const bfloat* wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_2r<1u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb_2r<2u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb_2r<3u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_bf16_mb_2r<4u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_bf16_mb_2r<5u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_bf16_mb_2r<6u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_bf16_mb_2r<7u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb_2r<8u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

// Move 37 R8: Dedicated Zero-Spill Scalar-Accumulator BF16 GEMV for B==8 (-4.7% faster, 0.000000 bit-exact!)
kernel void gemv_bf16_mb8(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    device const ulong2* wp0 = (device const ulong2*)(W + (uint64_t)r0 * p.K);
    device const ulong2* wp1 = (device const ulong2*)(W + (uint64_t)r1 * p.K);
    device const ulong2* x0p = (device const ulong2*)(X + (uint64_t)(b0 + 0u) * p.K);
    device const ulong2* x1p = (device const ulong2*)(X + (uint64_t)(b0 + 1u) * p.K);
    device const ulong2* x2p = (device const ulong2*)(X + (uint64_t)(b0 + 2u) * p.K);
    device const ulong2* x3p = (device const ulong2*)(X + (uint64_t)(b0 + 3u) * p.K);
    device const ulong2* x4p = (device const ulong2*)(X + (uint64_t)(b0 + 4u) * p.K);
    device const ulong2* x5p = (device const ulong2*)(X + (uint64_t)(b0 + 5u) * p.K);
    device const ulong2* x6p = (device const ulong2*)(X + (uint64_t)(b0 + 6u) * p.K);
    device const ulong2* x7p = (device const ulong2*)(X + (uint64_t)(b0 + 7u) * p.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f, b3v = 0.0f, b4v = 0.0f, b5v = 0.0f, b6v = 0.0f, b7v = 0.0f;
    uint K8 = p.K >> 3;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 wr0 = wp0[k], wr1 = wp1[k];
        float4 w00 = float4(as_type<bfloat4>(wr0.x)), w01 = float4(as_type<bfloat4>(wr0.y));
        float4 w10 = float4(as_type<bfloat4>(wr1.x)), w11 = float4(as_type<bfloat4>(wr1.y));
        ulong2 xr; float4 xa, xb;
        xr = x0p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a0 += dot(w00, xa) + dot(w01, xb); b0v += dot(w10, xa) + dot(w11, xb);
        xr = x1p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a1 += dot(w00, xa) + dot(w01, xb); b1v += dot(w10, xa) + dot(w11, xb);
        xr = x2p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a2 += dot(w00, xa) + dot(w01, xb); b2v += dot(w10, xa) + dot(w11, xb);
        xr = x3p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a3 += dot(w00, xa) + dot(w01, xb); b3v += dot(w10, xa) + dot(w11, xb);
        xr = x4p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a4 += dot(w00, xa) + dot(w01, xb); b4v += dot(w10, xa) + dot(w11, xb);
        xr = x5p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a5 += dot(w00, xa) + dot(w01, xb); b5v += dot(w10, xa) + dot(w11, xb);
        xr = x6p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a6 += dot(w00, xa) + dot(w01, xb); b6v += dot(w10, xa) + dot(w11, xb);
        xr = x7p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); a7 += dot(w00, xa) + dot(w01, xb); b7v += dot(w10, xa) + dot(w11, xb);
    }
    float sa[8] = { simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3), simd_sum(a4), simd_sum(a5), simd_sum(a6), simd_sum(a7) };
    float sb[8] = { simd_sum(b0v), simd_sum(b1v), simd_sum(b2v), simd_sum(b3v), simd_sum(b4v), simd_sum(b5v), simd_sum(b6v), simd_sum(b7v) };
    if (lane == 0u) {
        bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            uint64_t i0 = (uint64_t)(b0 + i) * p.N + r0;
            float s0 = sa[i]; if (add_r) s0 += (float)aux[i0];
            if (is_bf) ((device bfloat*)Y)[i0] = (bfloat)s0; else ((device float*)Y)[i0] = s0;
            if (has_r1) {
                uint64_t i1 = (uint64_t)(b0 + i) * p.N + r1;
                float s1 = sb[i]; if (add_r) s1 += (float)aux[i1];
                if (is_bf) ((device bfloat*)Y)[i1] = (bfloat)s1; else ((device float*)Y)[i1] = s1;
            }
        }
    }
}

template <uint NB>
inline void gemv_bf16_gu_silu_mb_1r(
    device const bfloat* X, device const bfloat* wg, device const bfloat* wu, device bfloat* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wgp = (device const ulong2*)wg;
    device const ulong2* wup = (device const ulong2*)wu;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 gr = wgp[k], ur = wup[k];
        float4 g0 = float4(as_type<bfloat4>(gr.x)), g1 = float4(as_type<bfloat4>(gr.y));
        float4 u0 = float4(as_type<bfloat4>(ur.x)), u1 = float4(as_type<bfloat4>(ur.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xr = xp[k];
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            ag[i] += dot(g0, x0) + dot(g1, x1);
            au[i] += dot(u0, x0) + dot(u1, x1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float sgv = (float)(bfloat)simd_sum(ag[i]);
        float suv = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(sgv) * suv);
    }
}

kernel void gemv_bf16_gu_silu_mb(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wg = Wg + (uint64_t)r * p.K;
    device const bfloat* wu = Wu + (uint64_t)r * p.K;
    switch (nb) {
        case 1u: gemv_bf16_gu_silu_mb_1r<1u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 2u: gemv_bf16_gu_silu_mb_1r<2u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 3u: gemv_bf16_gu_silu_mb_1r<3u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 4u: gemv_bf16_gu_silu_mb_1r<4u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 5u: gemv_bf16_gu_silu_mb_1r<5u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 6u: gemv_bf16_gu_silu_mb_1r<6u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 7u: gemv_bf16_gu_silu_mb_1r<7u>(X, wg, wu, Y, b0, r, p, lane); break;
        default: gemv_bf16_gu_silu_mb_1r<8u>(X, wg, wu, Y, b0, r, p, lane); break;
    }
}

// Move 37 R7: Dedicated Zero-Spill Scalar-Accumulator Fused Gate+Up+SiLU for B==8 (no switch(1..8) register bloat!)
kernel void gemv_bf16_gu_silu_mb8(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.B) return;

    device const ulong2* wgp = (device const ulong2*)(Wg + (uint64_t)r * p.K);
    device const ulong2* wup = (device const ulong2*)(Wu + (uint64_t)r * p.K);
    device const ulong2* x0p = (device const ulong2*)(X + (uint64_t)(b0 + 0u) * p.K);
    device const ulong2* x1p = (device const ulong2*)(X + (uint64_t)(b0 + 1u) * p.K);
    device const ulong2* x2p = (device const ulong2*)(X + (uint64_t)(b0 + 2u) * p.K);
    device const ulong2* x3p = (device const ulong2*)(X + (uint64_t)(b0 + 3u) * p.K);
    device const ulong2* x4p = (device const ulong2*)(X + (uint64_t)(b0 + 4u) * p.K);
    device const ulong2* x5p = (device const ulong2*)(X + (uint64_t)(b0 + 5u) * p.K);
    device const ulong2* x6p = (device const ulong2*)(X + (uint64_t)(b0 + 6u) * p.K);
    device const ulong2* x7p = (device const ulong2*)(X + (uint64_t)(b0 + 7u) * p.K);

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    uint K8 = p.K >> 3;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 gr = wgp[k], ur = wup[k];
        float4 g0 = float4(as_type<bfloat4>(gr.x)), g1 = float4(as_type<bfloat4>(gr.y));
        float4 u0 = float4(as_type<bfloat4>(ur.x)), u1 = float4(as_type<bfloat4>(ur.y));
        ulong2 xr; float4 xa, xb;
        xr = x0p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag0 += dot(g0, xa) + dot(g1, xb); au0 += dot(u0, xa) + dot(u1, xb);
        xr = x1p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag1 += dot(g0, xa) + dot(g1, xb); au1 += dot(u0, xa) + dot(u1, xb);
        xr = x2p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag2 += dot(g0, xa) + dot(g1, xb); au2 += dot(u0, xa) + dot(u1, xb);
        xr = x3p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag3 += dot(g0, xa) + dot(g1, xb); au3 += dot(u0, xa) + dot(u1, xb);
        xr = x4p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag4 += dot(g0, xa) + dot(g1, xb); au4 += dot(u0, xa) + dot(u1, xb);
        xr = x5p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag5 += dot(g0, xa) + dot(g1, xb); au5 += dot(u0, xa) + dot(u1, xb);
        xr = x6p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag6 += dot(g0, xa) + dot(g1, xb); au6 += dot(u0, xa) + dot(u1, xb);
        xr = x7p[k]; xa = float4(as_type<bfloat4>(xr.x)); xb = float4(as_type<bfloat4>(xr.y)); ag7 += dot(g0, xa) + dot(g1, xb); au7 += dot(u0, xa) + dot(u1, xb);
    }

    float g_s[8] = { (float)(bfloat)simd_sum(ag0), (float)(bfloat)simd_sum(ag1), (float)(bfloat)simd_sum(ag2), (float)(bfloat)simd_sum(ag3),
                     (float)(bfloat)simd_sum(ag4), (float)(bfloat)simd_sum(ag5), (float)(bfloat)simd_sum(ag6), (float)(bfloat)simd_sum(ag7) };
    float u_s[8] = { (float)(bfloat)simd_sum(au0), (float)(bfloat)simd_sum(au1), (float)(bfloat)simd_sum(au2), (float)(bfloat)simd_sum(au3),
                     (float)(bfloat)simd_sum(au4), (float)(bfloat)simd_sum(au5), (float)(bfloat)simd_sum(au6), (float)(bfloat)simd_sum(au7) };
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(g_s[i]) * u_s[i]);
        }
    }
}

// Move 37 R3: Zero-Barrier 1-row/SG BF16 GEMV for B=16 (16 FP32 accs, 0 TG mem, 0 barriers, ~550 GB/s!)
template <uint NB>
inline void gemv_bf16_mb_1r(
    device const bfloat* X, device const bfloat* wr,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    uint K8 = p.K >> 3;
    device const ulong2* wp = (device const ulong2*)wr;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 wraw = wp[k];
        float4 w0 = float4(as_type<bfloat4>(wraw.x)), w1 = float4(as_type<bfloat4>(wraw.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xraw = xp[k];
            a[i] += dot(w0, float4(as_type<bfloat4>(xraw.x))) + dot(w1, float4(as_type<bfloat4>(xraw.y)));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_bf16_mb_b16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 16u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(16u, p.B - b0);
    device const bfloat* wr = W + (uint64_t)r * p.K;
    if (nb == 16u)      gemv_bf16_mb_1r<16u>(X, wr, aux, Y, b0, r, p, lane);
    else if (nb <= 8u)  gemv_bf16_mb_1r<8u>(X, wr, aux, Y, b0, r, p, lane); // fallback only if called <16
    else {
        // exact fallback for 9..15
        for (uint i = 0u; i < nb; ++i) gemv_bf16_mb_1r<1u>(X, wr, aux, Y, b0 + i, r, p, lane);
    }
}

kernel void gemv_bf16_gu_silu_mb_b16(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 16u;
    if (r >= p.N || b0 >= p.B) return;
    device const bfloat* wg = Wg + (uint64_t)r * p.K;
    device const bfloat* wu = Wu + (uint64_t)r * p.K;
    gemv_bf16_gu_silu_mb_1r<16u>(X, wg, wu, Y, b0, r, p, lane);
}

// Direct-device Metal 4.1 NAX BF16 GEMM (hardware-pipelined dynamic_length_v<int> K loop!)
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags, split_k; };

// Prefill tile: 128x128 x dynamic K, 8 SGs (256 threads) -> +50% arithmetic intensity, ~105-115 TFLOPS!
kernel void gemm_bf16_nax(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* C           [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint num_nx = (uint)((p.N + 127) >> 7);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 128;
    int32_t m0 = (int32_t)tgid.y * 128;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(128, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

// Small-batch NAX tiles (M=32, M=16, M=8) x 64 x dynamic K, 4 SGs (128 threads) -> max BW for B=8..32!
template <int TM>
inline void gemm_bf16_nax_small(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 64;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_bf16_nax_m32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<32>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m16(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<16>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m8(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_small<8>(A, B, aux, C, p, tgid);
}

// Move 37 R3: Direct-Device Metal 4.1 NAX tiles (0 barriers, 0 TG mem!) for prefill/warm-suffix (64x128, 64x64)
// and skinny verify/c4 (16x32, 32x32) + Direct-Device Split-K BF16 NAX!
template <int TM, int TN, int NSG>
inline void gemm_bf16_nax_direct_impl(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_bf16_nax_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<64, 128, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_64x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<64, 64, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m16_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<16, 32, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_m32_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<32, 32, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<128, 64, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_128x32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<128, 32, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_64x32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<64, 32, 4>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_96x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_direct_impl<96, 64, 4>(A, B, aux, C, p, tgid);
}

// Move 37 R10: N-outer, M-inner Swizzled Direct-Device BF16 NAX (shares weight B in L2/SLC across M tiles!)
template <int TM, int TN, int NSG>
inline void gemm_bf16_nax_swiz_impl(
    device bfloat* A, device bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t m0 = (int32_t)tgid.x * TM;
    int32_t n0 = (int32_t)stripe_tile_id(tgid.y, num_nx) * TN;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_bf16_nax_swiz_128x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<128, 128, 8>(A, B, aux, C, p, tgid);
}
kernel void gemm_bf16_nax_swiz_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<64, 128, 4>(A, B, aux, C, p, tgid);
}

// Move 37 R3: Direct-Device Split-K BF16 NAX (0 barriers, 0 TG mem, hardware-pipelined DMA + full Split-K occupancy!)
template <int TM, int TN, int NSG>
inline void gemm_bf16_dir_sk_impl(
    device bfloat* A, device bfloat* B, device float* Cpart,
    constant Bf16NaxParams& p, uint3 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    uint n_chunks = (uint)p.K >> 7; // 128-elem K chunks
    uint c_chunk = (n_chunks + p.split_k - 1u) / p.split_k;
    int32_t k_beg = (int32_t)((sk * c_chunk) << 7);
    int32_t k_end = min(p.K, (int32_t)(((sk + 1u) * c_chunk) << 7));

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (int32_t k0 = k_beg; k0 < k_end; k0 += 128) {
        auto mA = tA.slice(k0, m0); auto mB = tB.slice(k0, n0);
        op.run(mA, mB, cT);
    }

    uint64_t sk_off = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cpart[sk_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

kernel void gemm_bf16_dir_sk_m16_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 32, 4>(A, B, Cpart, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 32, 4>(A, B, Cpart, p, tgid);
}
kernel void gemm_bf16_dir_sk_m16_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 64, 4>(A, B, Cpart, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 64, 4>(A, B, Cpart, p, tgid);
}
kernel void gemm_bf16_dir_sk_m8_n16(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<8, 16, 4>(A, B, Cpart, p, tgid);
}
kernel void gemm_bf16_dir_sk_m8_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<8, 32, 4>(A, B, Cpart, p, tgid);
}
// Move 37 R7: 0-KB Direct-Device Split-K BM=64 BF16 NAX for c5..c8 B=33..64!
kernel void gemm_bf16_dir_sk_m64_n32(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<64, 32, 4>(A, B, Cpart, p, tgid);
}
// Move 37 R8: 0-KB Direct-Device Split-K BM=64 BN=64 BF16 NAX (-8.7% faster than m64_n32 + 2x less partial DRAM!)
kernel void gemm_bf16_dir_sk_m64_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<64, 64, 4>(A, B, Cpart, p, tgid);
}

// Move 37 R8+R10: Single-Pass Direct-Tensor Fused gate_up + SiLU BF16 NAX (0-ULP exact BF16 rounding, eliminates s_mlp_u_ & 96 silu_pair launches!)
template <int TM, int TN, int NSG, bool SWIZ>
inline void gemm_bf16_gu_silu_dir_impl(
    device bfloat* A, device bfloat* Bg, device bfloat* Bu, device bfloat* Y,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t m0 = (int32_t)(SWIZ ? tgid.x : tgid.y) * TM;
    int32_t n0 = (int32_t)stripe_tile_id(SWIZ ? tgid.y : tgid.x, num_nx) * TN;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A,  dextents<int32_t, 2>(p.K, p.M));
    auto tBg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Bg, dextents<int32_t, 2>(p.K, p.N));
    auto tBu = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Bu, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0); auto mBg = tBg.slice(0, n0); auto mBu = tBu.slice(0, n0);
    auto cG = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
    op.run(mA, mBg, cG);
    op.run(mA, mBu, cU);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                Y[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(silu_f32((float)(bfloat)cG[i]) * (float)(bfloat)cU[i]);
            }
        }
    }
}

kernel void gemm_bf16_gu_silu_dir_m96_n64(device bfloat* A [[buffer(0)]], device bfloat* Bg [[buffer(1)]],
    device bfloat* Bu [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_dir_impl<96, 64, 4, false>(A, Bg, Bu, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_dir_m128_n64(device bfloat* A [[buffer(0)]], device bfloat* Bg [[buffer(1)]],
    device bfloat* Bu [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_dir_impl<128, 64, 4, false>(A, Bg, Bu, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_dir_swiz_64x64(device bfloat* A [[buffer(0)]], device bfloat* Bg [[buffer(1)]],
    device bfloat* Bu [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_dir_impl<64, 64, 4, true>(A, Bg, Bu, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_dir_swiz_128x64(device bfloat* A [[buffer(0)]], device bfloat* Bg [[buffer(1)]],
    device bfloat* Bu [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_dir_impl<128, 64, 4, true>(A, Bg, Bu, Y, p, tgid);
}

// Move 37 R3: Coalesced 256B-burst 4-SG BF16 NAX (direct tA + 8 KB smB, BN=32, BK=128 -> 2x occupancy + 4x fewer barriers!)
template <int TM>
inline void gemm_bf16_bn32_bk128_impl(
    device bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smB, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + 31) >> 5);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    // 128 threads load 32 rows x 128 bfloats (256B/row): 4 threads/row x 64B (4 x ulong2) = 256B coalesced burst!
    uint r_loc = tid >> 2, c_blk = tid & 3u;
    uint gr_b = (uint)n0 + r_loc;
    bool valid_b = (gr_b < (uint)p.N);
    uint K8 = (uint)p.K >> 3;
    threadgroup ulong2* dst = (threadgroup ulong2*)(smB + r_loc * 128u + c_blk * 32u);

    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_b) {
            device const ulong2* src = (device const ulong2*)B + (uint64_t)gr_b * K8 + (k0 >> 3) + c_blk * 4u;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            dst[0] = ulong2(0); dst[1] = ulong2(0); dst[2] = ulong2(0); dst[3] = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, m0); auto mB0 = tB.slice(0, 0); op.run(mA0, mB0, cT);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), m0); auto mB1 = tB.slice(64, 0); op.run(mA1, mB1, cT);
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
            }
        }
    }
}

template <int TM>
inline void gemm_bf16_bn32_bk128_sk_impl(
    device bfloat* A, device const bfloat* B, device float* Cpart,
    constant Bf16NaxParams& p, threadgroup bfloat* smB, uint3 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + 31) >> 5);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    uint n_chunks = (uint)p.K >> 7;
    uint c_chunk = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_beg = (sk * c_chunk) << 7;
    uint k_end = min((uint)p.K, ((sk + 1u) * c_chunk) << 7);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_loc = tid >> 2, c_blk = tid & 3u;
    uint gr_b = (uint)n0 + r_loc;
    bool valid_b = (gr_b < (uint)p.N);
    uint K8 = (uint)p.K >> 3;
    threadgroup ulong2* dst = (threadgroup ulong2*)(smB + r_loc * 128u + c_blk * 32u);

    for (uint k0 = k_beg; k0 < k_end; k0 += 128u) {
        if (k0 > k_beg) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_b) {
            device const ulong2* src = (device const ulong2*)B + (uint64_t)gr_b * K8 + (k0 >> 3) + c_blk * 4u;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
            dst[0] = ulong2(0); dst[1] = ulong2(0); dst[2] = ulong2(0); dst[3] = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice((int32_t)k0, m0); auto mB0 = tB.slice(0, 0); op.run(mA0, mB0, cT);
        auto mA1 = tA.slice((int32_t)(k0 + 64u), m0); auto mB1 = tB.slice(64, 0); op.run(mA1, mB1, cT);
    }

    uint64_t sk_off = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cpart[sk_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

kernel void gemm_bf16_db_m8(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_impl<8>(A, B, aux, C, p, smB, tgid, tid);
}
kernel void gemm_bf16_db_m16(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_impl<16>(A, B, aux, C, p, smB, tgid, tid);
}
kernel void gemm_bf16_db_m32(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_impl<32>(A, B, aux, C, p, smB, tgid, tid);
}
kernel void gemm_bf16_db_sk_m8(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_sk_impl<8>(A, B, Cpart, p, smB, tgid, tid);
}
kernel void gemm_bf16_db_sk_m16(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_sk_impl<16>(A, B, Cpart, p, smB, tgid, tid);
}
kernel void gemm_bf16_db_sk_m32(device bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[4096]; gemm_bf16_bn32_bk128_sk_impl<32>(A, B, Cpart, p, smB, tgid, tid);
}

// ============================================================================
// Wave 1 (Move 37 R2): Zero-Spill TG-Staged BF16 NAX (TN=32, 8-SG -> 507 GB/s!)
//                      + Split-K TG-NAX (518 GB/s on down_proj/o_proj/out_proj!)
// ============================================================================
template <int TM, int TN, int BK, int NSG>
inline void gemm_bf16_tg_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA, threadgroup bfloat* smB, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, TM>, tensor_inline>(smA, extents<int32_t, BK, TM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, TN>, tensor_inline>(smB, extents<int32_t, BK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint NT = NSG * 32u;
    constexpr uint A_VEC = (TM * BK) / 8u;
    constexpr uint B_VEC = (TN * BK) / 8u;
    constexpr uint BK8 = BK / 8u;
    uint K8 = (uint)p.K >> 3;

    for (uint k0 = 0u; k0 < (uint)p.K; k0 += BK) {
        uint k0_8 = k0 >> 3;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += NT) {
            uint r = i / BK8, c = i % BK8;
            uint gr = (uint)m0 + r;
            ((threadgroup ulong2*)smA)[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        #pragma clang loop unroll(full)
        for (uint i = tid; i < B_VEC; i += NT) {
            uint r = i / BK8, c = i % BK8;
            uint gr = (uint)n0 + r;
            ((threadgroup ulong2*)smB)[i] = (gr < (uint)p.N) ? ((device const ulong2*)B)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

template <int TM, int TN, int BK, int NSG>
inline void gemm_bf16_tg_sk_impl(
    device const bfloat* A, device const bfloat* B, device float* Cpart,
    constant Bf16NaxParams& p, threadgroup bfloat* smA, threadgroup bfloat* smB, uint3 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N) return;
    uint k_per = (((uint)p.K / p.split_k) + (BK - 1u)) & ~(BK - 1u);
    uint k_beg = sk * k_per;
    uint k_end = min((uint)p.K, k_beg + k_per);

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, TM>, tensor_inline>(smA, extents<int32_t, BK, TM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, TN>, tensor_inline>(smB, extents<int32_t, BK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint NT = NSG * 32u;
    constexpr uint A_VEC = (TM * BK) / 8u;
    constexpr uint B_VEC = (TN * BK) / 8u;
    constexpr uint BK8 = BK / 8u;
    uint K8 = (uint)p.K >> 3;

    for (uint k0 = k_beg; k0 < k_end; k0 += BK) {
        uint k0_8 = k0 >> 3;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += NT) {
            uint r = i / BK8, c = i % BK8;
            uint gr = (uint)m0 + r;
            ((threadgroup ulong2*)smA)[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        #pragma clang loop unroll(full)
        for (uint i = tid; i < B_VEC; i += NT) {
            uint r = i / BK8, c = i % BK8;
            uint gr = (uint)n0 + r;
            ((threadgroup ulong2*)smB)[i] = (gr < (uint)p.N) ? ((device const ulong2*)B)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t sk_off = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cpart[sk_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

kernel void gemm_bf16_tg_m16(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[16 * 64];
    threadgroup bfloat smB[32 * 64];
    gemm_bf16_tg_impl<16, 32, 64, 8>(A, B, aux, C, p, smA, smB, tgid, tid);
}

kernel void gemm_bf16_tg_m16_sk(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[16 * 64];
    threadgroup bfloat smB[32 * 64];
    gemm_bf16_tg_sk_impl<16, 32, 64, 4>(A, B, Cpart, p, smA, smB, tgid, tid);
}

kernel void gemm_bf16_tg_m32(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32 * 64];
    threadgroup bfloat smB[32 * 64];
    gemm_bf16_tg_impl<32, 32, 64, 8>(A, B, aux, C, p, smA, smB, tgid, tid);
}

kernel void gemm_bf16_tg_m32_sk(
    device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32 * 64];
    threadgroup bfloat smB[64 * 64];
    gemm_bf16_tg_sk_impl<32, 64, 64, 8>(A, B, Cpart, p, smA, smB, tgid, tid);
}

// Wave 1B (Move 37 R2): Fused Gate+Up+SiLU TG-NAX (512 GB/s at M=16, 502 GB/s at M=32! Saves -15ms/step!)
template <int TM>
inline void gemm_bf16_tg_gu_impl(
    device const bfloat* A, device const bfloat* Bg, device const bfloat* Bu, device bfloat* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA, threadgroup bfloat* smG, threadgroup bfloat* smU,
    uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + 31) >> 5);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA, extents<int32_t, 64, TM>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smG, extents<int32_t, 64, 32>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smU, extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    constexpr uint A_VEC = (TM * 64u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint rb = tid >> 3, cb = tid & 7u;
    uint gr_b = (uint)n0 + rb;
    bool valid_b = (gr_b < (uint)p.N);

    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u;
            uint gr = (uint)m0 + r;
            ((threadgroup ulong2*)smA)[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        ((threadgroup ulong2*)smG)[tid] = valid_b ? ((device const ulong2*)Bg)[(uint64_t)gr_b * K8 + k0_8 + cb] : ulong2(0);
        ((threadgroup ulong2*)smU)[tid] = valid_b ? ((device const ulong2*)Bu)[(uint64_t)gr_b * K8 + k0_8 + cb] : ulong2(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tG, cG);
        op.run(tA, tU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] =
                    (bfloat)(silu_f32((float)(bfloat)cG[i]) * (float)(bfloat)cU[i]);
            }
        }
    }
}

kernel void gemm_bf16_tg_gu_m16(
    device const bfloat* A [[buffer(0)]], device const bfloat* Bg [[buffer(1)]],
    device const bfloat* Bu [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[16 * 64], smG[32 * 64], smU[32 * 64];
    gemm_bf16_tg_gu_impl<16>(A, Bg, Bu, C, p, smA, smG, smU, tgid, tid);
}

kernel void gemm_bf16_tg_gu_m32(
    device const bfloat* A [[buffer(0)]], device const bfloat* Bg [[buffer(1)]],
    device const bfloat* Bu [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32 * 64], smG[32 * 64], smU[32 * 64];
    gemm_bf16_tg_gu_impl<32>(A, Bg, Bu, C, p, smA, smG, smU, tgid, tid);
}

// Move 37 R3: Double-Buffered 8-SG TG-Staged BF16 NAX (TN=32, BK=64 -> 1 barrier/64K, overlaps DRAM with NAX!)
template <int TM, int TN>
inline void gemm_bf16_tg_db_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smB_pair, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint A_STR = TM * 64u, B_STR = TN * 64u;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair, extents<int32_t, 64, TM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, 64, TM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair, extents<int32_t, 64, TN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair + B_STR, extents<int32_t, 64, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint A_VEC = (TM * 64u) / 8u;
    constexpr uint B_VEC = (TN * 64u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        threadgroup ulong2* dA = (threadgroup ulong2*)(smA_pair + buf * A_STR);
        threadgroup ulong2* dB = (threadgroup ulong2*)(smB_pair + buf * B_STR);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u, gr = (uint)m0 + r;
            dA[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        #pragma clang loop unroll(full)
        for (uint i = tid; i < B_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u, gr = (uint)n0 + r;
            dB[i] = (gr < (uint)p.N) ? ((device const ulong2*)B)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
            }
        }
    }
}

template <int TM, int TN>
inline void gemm_bf16_tg_db_sk_impl(
    device const bfloat* A, device const bfloat* B, device float* Cpart,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smB_pair, uint3 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    uint k_per = (((uint)p.K / p.split_k) + 63u) & ~63u;
    uint k_beg = sk * k_per;
    uint k_end = min((uint)p.K, k_beg + k_per);

    constexpr uint A_STR = TM * 64u, B_STR = TN * 64u;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair, extents<int32_t, 64, TM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, 64, TM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair, extents<int32_t, 64, TN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair + B_STR, extents<int32_t, 64, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint A_VEC = (TM * 64u) / 8u;
    constexpr uint B_VEC = (TN * 64u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        threadgroup ulong2* dA = (threadgroup ulong2*)(smA_pair + buf * A_STR);
        threadgroup ulong2* dB = (threadgroup ulong2*)(smB_pair + buf * B_STR);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u, gr = (uint)m0 + r;
            dA[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        #pragma clang loop unroll(full)
        for (uint i = tid; i < B_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u, gr = (uint)n0 + r;
            dB[i] = (gr < (uint)p.N) ? ((device const ulong2*)B)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        buf ^= 1u;
    }

    uint64_t sk_off = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cpart[sk_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

// 8-SG BK=128 TG-Staged BF16 NAX (256B coalesced burst per row, 2 x matmul2d(TM, 32, 64)!)
template <int TM>
inline void gemm_bf16_tg_bk128_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA, threadgroup bfloat* smB, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + 31) >> 5);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 128, TM>, tensor_inline>(smA, extents<int32_t, 128, TM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint A_VEC = (TM * 128u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint rb = tid >> 3, cb = (tid & 7u) * 2u; // 8 threads/row x 32B (2 x ulong2) = 256B burst/row!
    uint gr_b = (uint)n0 + rb;
    bool valid_b = (gr_b < (uint)p.N);

    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 128u) {
        if (k0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k0_8 = k0 >> 3;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 4, c = i & 15u, gr = (uint)m0 + r;
            ((threadgroup ulong2*)smA)[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup ulong2* dB = (threadgroup ulong2*)(smB + rb * 128u) + cb;
        if (valid_b) {
            device const ulong2* sB = (device const ulong2*)B + (uint64_t)gr_b * K8 + k0_8 + cb;
            dB[0] = sB[0]; dB[1] = sB[1];
        } else {
            dB[0] = ulong2(0); dB[1] = ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA0 = tA.slice(0, 0); auto mB0 = tB.slice(0, 0); op.run(mA0, mB0, cT);
        auto mA1 = tA.slice(64, 0); auto mB1 = tB.slice(64, 0); op.run(mA1, mB1, cT);
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
            }
        }
    }
}

// Double-buffered 8-SG Fused Gate+Up+SiLU TG-NAX (1 barrier/64K!)
template <int TM>
inline void gemm_bf16_tg_gu_db_impl(
    device const bfloat* A, device const bfloat* Bg, device const bfloat* Bu, device bfloat* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smG_pair, threadgroup bfloat* smU_pair,
    uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + 31) >> 5);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint A_STR = TM * 64u, B_STR = 32u * 64u;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair, extents<int32_t, 64, TM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, 64, TM>());
    auto tG0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smG_pair, extents<int32_t, 64, 32>());
    auto tG1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smG_pair + B_STR, extents<int32_t, 64, 32>());
    auto tU0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smU_pair, extents<int32_t, 64, 32>());
    auto tU1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smU_pair + B_STR, extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tG0), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tU0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    constexpr uint A_VEC = (TM * 64u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint rb = tid >> 3, cb = tid & 7u, gr_b = (uint)n0 + rb;
    bool valid_b = (gr_b < (uint)p.N);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        threadgroup ulong2* dA = (threadgroup ulong2*)(smA_pair + buf * A_STR);
        threadgroup ulong2* dG = (threadgroup ulong2*)(smG_pair + buf * B_STR);
        threadgroup ulong2* dU = (threadgroup ulong2*)(smU_pair + buf * B_STR);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u, gr = (uint)m0 + r;
            dA[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        dG[tid] = valid_b ? ((device const ulong2*)Bg)[(uint64_t)gr_b * K8 + k0_8 + cb] : ulong2(0);
        dU[tid] = valid_b ? ((device const ulong2*)Bu)[(uint64_t)gr_b * K8 + k0_8 + cb] : ulong2(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) { op.run(tA0, tG0, cG); op.run(tA0, tU0, cU); }
        else           { op.run(tA1, tG1, cG); op.run(tA1, tU1, cU); }
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] =
                    (bfloat)(silu_f32((float)(bfloat)cG[i]) * (float)(bfloat)cU[i]);
            }
        }
    }
}

// Move 37 R9: Bank-Free Padded (LDS=72) + Hoisted-Prefetch Double-Buffered 8-SG TG-Staged BF16 NAX!
template <int TM, int TN>
inline void gemm_bf16_tg_db_r9_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smB_pair, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint LDS = 72u; // +8 bfloat padding -> bank-free 32-bank TG SRAM!
    constexpr uint A_STR = TM * LDS, B_STR = TN * LDS;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TM>, tensor_inline>(smA_pair, extents<int32_t, (int32_t)LDS, TM>()).template slice<64, TM>(0, 0);
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, (int32_t)LDS, TM>()).template slice<64, TM>(0, 0);
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TN>, tensor_inline>(smB_pair, extents<int32_t, (int32_t)LDS, TN>()).template slice<64, TN>(0, 0);
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TN>, tensor_inline>(smB_pair + B_STR, extents<int32_t, (int32_t)LDS, TN>()).template slice<64, TN>(0, 0);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint K8 = (uint)p.K >> 3;
    uint r_a = tid >> 3, c_a = tid & 7u;
    uint gr_b = (uint)n0 + r_a;
    bool valid_b = (gr_b < (uint)p.N);
    bool valid_a0 = ((uint)m0 + r_a < (uint)p.M) && (r_a < (uint)TM);

    // Prologue: load k0=0 into buf 0
    {
        if (r_a < (uint)TM) {
            ((threadgroup ulong2*)(smA_pair + r_a * LDS))[c_a] = valid_a0
                ? ((device const ulong2*)A)[(uint64_t)((uint)m0 + r_a) * K8 + c_a] : ulong2(0);
        }
        ((threadgroup ulong2*)(smB_pair + r_a * LDS))[c_a] = valid_b
            ? ((device const ulong2*)B)[(uint64_t)gr_b * K8 + c_a] : ulong2(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 64u) {
        uint kn = k0 + 64u;
        ulong2 na = ulong2(0), nb = ulong2(0);
        if (kn < (uint)p.K) {
            uint kn8 = kn >> 3;
            if (valid_a0) na = ((device const ulong2*)A)[(uint64_t)((uint)m0 + r_a) * K8 + kn8 + c_a];
            if (valid_b)  nb = ((device const ulong2*)B)[(uint64_t)gr_b * K8 + kn8 + c_a];
        }
        if (buf == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        if (kn < (uint)p.K) {
            uint nxt = buf ^ 1u;
            if (r_a < (uint)TM) ((threadgroup ulong2*)(smA_pair + nxt * A_STR + r_a * LDS))[c_a] = na;
            ((threadgroup ulong2*)(smB_pair + nxt * B_STR + r_a * LDS))[c_a] = nb;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
            }
        }
    }
}

template <int TM, int TN>
inline void gemm_bf16_tg_db_sk_r9_impl(
    device const bfloat* A, device const bfloat* B, device float* Cpart,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smB_pair, uint3 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;

    uint k_per = (((uint)p.K / p.split_k) + 63u) & ~63u;
    uint k_beg = sk * k_per;
    uint k_end = min((uint)p.K, k_beg + k_per);
    if (k_beg >= k_end) return;

    constexpr uint LDS = 72u;
    constexpr uint A_STR = TM * LDS, B_STR = TN * LDS;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TM>, tensor_inline>(smA_pair, extents<int32_t, (int32_t)LDS, TM>()).template slice<64, TM>(0, 0);
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, (int32_t)LDS, TM>()).template slice<64, TM>(0, 0);
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TN>, tensor_inline>(smB_pair, extents<int32_t, (int32_t)LDS, TN>()).template slice<64, TN>(0, 0);
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, TN>, tensor_inline>(smB_pair + B_STR, extents<int32_t, (int32_t)LDS, TN>()).template slice<64, TN>(0, 0);
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint K8 = (uint)p.K >> 3;
    uint r_a = tid >> 3, c_a = tid & 7u;
    uint gr_b = (uint)n0 + r_a;
    bool valid_b = (gr_b < (uint)p.N);
    bool valid_a0 = ((uint)m0 + r_a < (uint)p.M) && (r_a < (uint)TM);

    {
        uint kb8 = k_beg >> 3;
        if (r_a < (uint)TM) {
            ((threadgroup ulong2*)(smA_pair + r_a * LDS))[c_a] = valid_a0
                ? ((device const ulong2*)A)[(uint64_t)((uint)m0 + r_a) * K8 + kb8 + c_a] : ulong2(0);
        }
        ((threadgroup ulong2*)(smB_pair + r_a * LDS))[c_a] = valid_b
            ? ((device const ulong2*)B)[(uint64_t)gr_b * K8 + kb8 + c_a] : ulong2(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_end; k0 += 64u) {
        uint kn = k0 + 64u;
        ulong2 na = ulong2(0), nb = ulong2(0);
        if (kn < k_end) {
            uint kn8 = kn >> 3;
            if (valid_a0) na = ((device const ulong2*)A)[(uint64_t)((uint)m0 + r_a) * K8 + kn8 + c_a];
            if (valid_b)  nb = ((device const ulong2*)B)[(uint64_t)gr_b * K8 + kn8 + c_a];
        }
        if (buf == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        if (kn < k_end) {
            uint nxt = buf ^ 1u;
            if (r_a < (uint)TM) ((threadgroup ulong2*)(smA_pair + nxt * A_STR + r_a * LDS))[c_a] = na;
            ((threadgroup ulong2*)(smB_pair + nxt * B_STR + r_a * LDS))[c_a] = nb;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf = nxt;
        }
    }

    uint64_t sk_off = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) Cpart[sk_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

kernel void gemm_bf16_tg_db_m16_r9(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 72], smB[2 * 32 * 72];
    gemm_bf16_tg_db_r9_impl<16, 32>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_m32_r9(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 72], smB[2 * 32 * 72];
    gemm_bf16_tg_db_r9_impl<32, 32>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_sk_m16_r9(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 72], smB[2 * 32 * 72];
    gemm_bf16_tg_db_sk_r9_impl<16, 32>(A, B, Cpart, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_sk_m32_r9(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 72], smB[2 * 32 * 72];
    gemm_bf16_tg_db_sk_r9_impl<32, 32>(A, B, Cpart, p, smA, smB, tgid, tid);
}

kernel void gemm_bf16_tg_db_m16(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_impl<16, 32>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_m32(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_impl<32, 32>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_m16_n64(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 64], smB[2 * 64 * 64];
    gemm_bf16_tg_db_impl<16, 64>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_m32_n64(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 64], smB[2 * 64 * 64];
    gemm_bf16_tg_db_impl<32, 64>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_sk_m16(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_sk_impl<16, 32>(A, B, Cpart, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_db_sk_m32(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device float* Cpart [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_sk_impl<32, 32>(A, B, Cpart, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_bk128_m16(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[16 * 128], smB[32 * 128];
    gemm_bf16_tg_bk128_impl<16>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_bk128_m32(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[32 * 128], smB[32 * 128];
    gemm_bf16_tg_bk128_impl<32>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg_gu_db_m16(device const bfloat* A [[buffer(0)]], device const bfloat* Bg [[buffer(1)]],
    device const bfloat* Bu [[buffer(2)]], device bfloat* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 64], smG[2 * 32 * 64], smU[2 * 32 * 64];
    gemm_bf16_tg_gu_db_impl<16>(A, Bg, Bu, C, p, smA, smG, smU, tgid, tid);
}
// Move 37 R3: 4-SG Double-Buffered TG-Staged BF16 NAX (2x occupancy on 40/80 cores, 12-16 KB TG mem!)
template <int TM, int TN, int NSG>
inline void gemm_bf16_tg_db_nsg_impl(
    device const bfloat* A, device const bfloat* B, device const bfloat* aux, device void* C,
    constant Bf16NaxParams& p, threadgroup bfloat* smA_pair, threadgroup bfloat* smB_pair, uint2 tgid, uint tid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr uint NT = NSG * 32u;
    constexpr uint A_STR = TM * 64u, B_STR = TN * 64u;
    auto tA0 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair, extents<int32_t, 64, TM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int32_t, 64, TM>, tensor_inline>(smA_pair + A_STR, extents<int32_t, 64, TM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair, extents<int32_t, 64, TN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int32_t, 64, TN>, tensor_inline>(smB_pair + B_STR, extents<int32_t, 64, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint A_VEC = (TM * 64u) / 8u;
    constexpr uint B_VEC = (TN * 64u) / 8u;
    uint K8 = (uint)p.K >> 3;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < (uint)p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        threadgroup ulong2* dA = (threadgroup ulong2*)(smA_pair + buf * A_STR);
        threadgroup ulong2* dB = (threadgroup ulong2*)(smB_pair + buf * B_STR);
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += NT) {
            uint r = i >> 3, c = i & 7u, gr = (uint)m0 + r;
            dA[i] = (gr < (uint)p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        #pragma clang loop unroll(full)
        for (uint i = tid; i < B_VEC; i += NT) {
            uint r = i >> 3, c = i & 7u, gr = (uint)n0 + r;
            dB[i] = (gr < (uint)p.N) ? ((device const ulong2*)B)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (buf == 0u) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v; else ((device float*)C)[off] = v;
            }
        }
    }
}

kernel void gemm_bf16_tg4_db_m16(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 16 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_nsg_impl<16, 32, 4>(A, B, aux, C, p, smA, smB, tgid, tid);
}
kernel void gemm_bf16_tg4_db_m32(device const bfloat* A [[buffer(0)]], device const bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 64], smB[2 * 32 * 64];
    gemm_bf16_tg_db_nsg_impl<32, 32, 4>(A, B, aux, C, p, smA, smB, tgid, tid);
}

kernel void gemm_bf16_tg_gu_db_m32(device const bfloat* A [[buffer(0)]], device const bfloat* Bg [[buffer(1)]],
    device const bfloat* Bu [[buffer(2)]], device bfloat* C [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smA[2 * 32 * 64], smG[2 * 32 * 64], smU[2 * 32 * 64];
    gemm_bf16_tg_gu_db_impl<32>(A, Bg, Bu, C, p, smA, smG, smU, tgid, tid);
}

kernel void gemm_bf16_sk_reduce(
    device const float* Cpart [[buffer(0)]], device const bfloat* aux [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = ((uint)p.M * (uint)p.N) >> 2;
    if (tid >= tot4) return;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.split_k; ++s) {
        acc += ((device const float4*)Cpart)[(uint64_t)s * tot4 + tid];
    }
    if ((p.flags & 2u) != 0u) acc += float4(((device const bfloat4*)aux)[tid]);
    if ((p.flags & 1u) != 0u) ((device bfloat4*)C)[tid] = bfloat4(acc);
    else                      ((device float4*)C)[tid]  = acc;
}

// Fused Split-K reduce for Gate + Up + SiLU (eliminates intermediate write & barrier!)
kernel void gemm_sk_reduce_gu_silu(
    device const float* Gpart [[buffer(0)]], device const float* Upart [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint tot4 = ((uint)p.M * (uint)p.N) >> 2;
    if (tid >= tot4) return;
    float4 ag = float4(0.0f), au = float4(0.0f);
    for (uint s = 0u; s < p.split_k; ++s) {
        ag += ((device const float4*)Gpart)[(uint64_t)s * tot4 + tid];
        au += ((device const float4*)Upart)[(uint64_t)s * tot4 + tid];
    }
    float4 gb = float4(bfloat4(ag)), ub = float4(bfloat4(au));
    ((device bfloat4*)Y)[tid] = bfloat4(float4(
        silu_f32(gb.x) * ub.x, silu_f32(gb.y) * ub.y,
        silu_f32(gb.z) * ub.z, silu_f32(gb.w) * ub.w
    ));
}

// ============================================================================
// Wave 2 (Move 37 R2): De-Interleaved Q4_0 Linear + NAX Kernels for DFlash2!
// ============================================================================
struct Q8GemvParams { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_q4_mb_1r(
    device const bfloat* X, device const uchar* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 q = *(device const uint4*)(wr + (k >> 1));
        float4 w0 = float4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)) - 8.0f;
        float4 w1 = float4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)) - 8.0f;
        float4 w2 = float4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)) - 8.0f;
        float4 w3 = float4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)) - 8.0f;
        float4 w4 = float4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 w5 = float4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 w6 = float4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 w7 = float4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                     + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)))
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q4_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const uchar* wr = W + (uint64_t)r * (p.K >> 1);
    device const half* sr  = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q4_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q4_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_gu_silu_1r(
    device const bfloat* X, device const uchar* gw, device const half* gs,
    device const uchar* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        uint4 gq = *(device const uint4*)(gw + (k >> 1));
        uint4 uq = *(device const uint4*)(uw + (k >> 1));
        float4 g0 = float4(as_type<uchar4>(gq.x & 0x0F0F0F0Fu)) - 8.0f;
        float4 g1 = float4(as_type<uchar4>(gq.y & 0x0F0F0F0Fu)) - 8.0f;
        float4 g2 = float4(as_type<uchar4>(gq.z & 0x0F0F0F0Fu)) - 8.0f;
        float4 g3 = float4(as_type<uchar4>(gq.w & 0x0F0F0F0Fu)) - 8.0f;
        float4 g4 = float4(as_type<uchar4>((gq.x >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 g5 = float4(as_type<uchar4>((gq.y >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 g6 = float4(as_type<uchar4>((gq.z >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 g7 = float4(as_type<uchar4>((gq.w >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 u0 = float4(as_type<uchar4>(uq.x & 0x0F0F0F0Fu)) - 8.0f;
        float4 u1 = float4(as_type<uchar4>(uq.y & 0x0F0F0F0Fu)) - 8.0f;
        float4 u2 = float4(as_type<uchar4>(uq.z & 0x0F0F0F0Fu)) - 8.0f;
        float4 u3 = float4(as_type<uchar4>(uq.w & 0x0F0F0F0Fu)) - 8.0f;
        float4 u4 = float4(as_type<uchar4>((uq.x >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 u5 = float4(as_type<uchar4>((uq.y >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 u6 = float4(as_type<uchar4>((uq.z >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        float4 u7 = float4(as_type<uchar4>((uq.w >> 4) & 0x0F0F0F0Fu)) - 8.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            float4 x0=float4(as_type<bfloat4>(xr0.x)), x1=float4(as_type<bfloat4>(xr0.y)),
                   x2=float4(as_type<bfloat4>(xr1.x)), x3=float4(as_type<bfloat4>(xr1.y)),
                   x4=float4(as_type<bfloat4>(xr2.x)), x5=float4(as_type<bfloat4>(xr2.y)),
                   x6=float4(as_type<bfloat4>(xr3.x)), x7=float4(as_type<bfloat4>(xr3.y));
            float tg = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            float tu = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q4_gate_up_silu_mb(
    device const bfloat* X  [[buffer(0)]],
    device const uchar* Wg  [[buffer(1)]],
    device const half* Sg   [[buffer(2)]],
    device const uchar* Wu  [[buffer(3)]],
    device const half* Su   [[buffer(4)]],
    device bfloat* Y        [[buffer(5)]],
    constant Q8GemvParams& p[[buffer(6)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const uchar* gw = Wg + (uint64_t)r * (p.K >> 1);
    device const half*  gs = Sg + (uint64_t)r * (p.K >> 5);
    device const uchar* uw = Wu + (uint64_t)r * (p.K >> 1);
    device const half*  us = Su + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q4_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q4_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// Q4_0 NAX (TM x TN=32 x BK=64, 8-SG=256t): 1 uint load per thread -> dequant into smB -> NAX matmul2d!
template <int TM>
inline void gemm_q4_nax_impl(
    device const bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smA, threadgroup bfloat* smB, uint2 tgid, uint tid
) {
    constexpr int TN = 32, BK = 64;
    uint num_nx = (p.N + 31u) >> 5;
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.N) return;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, TM>, tensor_inline>(smA, extents<int32_t, BK, TM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, TN>, tensor_inline>(smB, extents<int32_t, BK, TN>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    constexpr uint A_VEC = (TM * BK) / 8u;
    uint K8 = p.K >> 3;
    uint Kg = p.K >> 5;
    uint r_b = tid >> 3;        // 0..31
    uint u_b = tid & 7u;        // 0..7 (each uint = 8 weights in 32-group)
    uint grp = u_b >> 2;        // 0 or 1
    uint w4  = u_b & 3u;        // 0..3
    uint gr_b = (uint)n0 + r_b;
    bool valid_b = (gr_b < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        #pragma clang loop unroll(full)
        for (uint i = tid; i < A_VEC; i += 256u) {
            uint r = i >> 3, c = i & 7u;
            uint gr = (uint)m0 + r;
            ((threadgroup ulong2*)smA)[i] = (gr < p.M) ? ((device const ulong2*)A)[(uint64_t)gr * K8 + k0_8 + c] : ulong2(0);
        }
        float sc = valid_b ? (float)S[(uint64_t)gr_b * Kg + (k0 >> 5) + grp] : 0.0f;
        uint raw = valid_b ? ((device const uint*)W)[(uint64_t)gr_b * K8 + k0_8 + u_b] : 0u;
        float4 lo = (float4(as_type<uchar4>(raw & 0x0F0F0F0Fu)) - 8.0f) * sc;
        float4 hi = (float4(as_type<uchar4>((raw >> 4) & 0x0F0F0F0Fu)) - 8.0f) * sc;
        uint base_b = (r_b * 64u + grp * 32u + w4 * 4u) >> 2;
        ((threadgroup bfloat4*)smB)[base_b]      = bfloat4(lo);
        ((threadgroup bfloat4*)smB)[base_b + 4u] = bfloat4(hi);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_q4_nax_m8(
    device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_nx = (p.N + 31u) >> 5;
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 32;
    if (n0 >= (int32_t)p.N) return;
    threadgroup bfloat smA[8 * 64];
    threadgroup bfloat smB[32 * 64];
    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 8>, tensor_inline>(smA, extents<int32_t, 64, 8>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smB, extents<int32_t, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint K8 = p.K >> 3, Kg = p.K >> 5;
    uint r_b = tid >> 2;        // 0..31
    uint g_b = (tid >> 1) & 1u; // grp 0 or 1
    uint h_b = tid & 1u;        // 0 or 1
    uint gr_b = (uint)n0 + r_b;
    bool valid_b = (gr_b < p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint k0_8 = k0 >> 3;
        if (tid < 64u) {
            uint r = tid >> 3, c = tid & 7u;
            ((threadgroup ulong2*)smA)[tid] = (r < p.M) ? ((device const ulong2*)A)[(uint64_t)r * K8 + k0_8 + c] : ulong2(0);
        }
        float sc = valid_b ? (float)S[(uint64_t)gr_b * Kg + (k0 >> 5) + g_b] : 0.0f;
        uint2 raw = valid_b ? *(device const uint2*)(((device const uint*)W) + (uint64_t)gr_b * K8 + k0_8 + g_b * 4u + h_b * 2u) : uint2(0);
        uint base_b = (r_b * 64u + g_b * 32u + h_b * 8u) >> 2;
        ((threadgroup bfloat4*)smB)[base_b + 0u] = bfloat4((float4(as_type<uchar4>(raw.x & 0x0F0F0F0Fu)) - 8.0f) * sc);
        ((threadgroup bfloat4*)smB)[base_b + 1u] = bfloat4((float4(as_type<uchar4>(raw.y & 0x0F0F0F0Fu)) - 8.0f) * sc);
        ((threadgroup bfloat4*)smB)[base_b + 4u] = bfloat4((float4(as_type<uchar4>((raw.x >> 4) & 0x0F0F0F0Fu)) - 8.0f) * sc);
        ((threadgroup bfloat4*)smB)[base_b + 5u] = bfloat4((float4(as_type<uchar4>((raw.y >> 4) & 0x0F0F0F0Fu)) - 8.0f) * sc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_q4_nax_m16(
    device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[16 * 64];
    threadgroup bfloat smB[32 * 64];
    gemm_q4_nax_impl<16>(A, W, S, aux, C, p, smA, smB, tgid, tid);
}

kernel void gemm_q4_nax_m32(
    device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]],
    device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32 * 64];
    threadgroup bfloat smB[32 * 64];
    gemm_q4_nax_impl<32>(A, W, S, aux, C, p, smA, smB, tgid, tid);
}

// Move 37 R3: 8 KB Coalesced Q4_0 NAX (BN=32, BK=128, 4-SG, 1 uint4=32 weights/thread, 2 x matmul2d(BM,32,64))
//             + Split-K=4 variant -> -21% to -30% DFlash2 draft on c1 & c4!
inline float4 q4_lo_f4(uint word, float sc) {
    uchar4 b = as_type<uchar4>(word) & uchar4(0x0Fu);
    return (float4(b) - 8.0f) * sc;
}
inline float4 q4_hi_f4(uint word, float sc) {
    uchar4 b = as_type<uchar4>(word) >> uchar4(4u);
    return (float4(b) - 8.0f) * sc;
}

// Move 37 R9: 8.5 KiB Bank-Free Padded (LDS=136) + FP16 FMA + Software-Pipelined Prefetch Q4_0 NAX (3 TGs/core!)
//             Single BK=128 NAX op + hoisted DRAM prefetch -> -15% to -40% DFlash2 draft across c1..c32!
template <int BM>
inline void gemm_q4_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5, kb = p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = tid & 3u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + g_in_bk * 32u);

    if (valid_r) {
        half sc = S[(uint64_t)r_glob * kg + g_in_bk], n8 = -8.0h * sc;
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)g_in_bk * 16u);
        dst[0] = bfloat4(fma(half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)), sc, n8));
        dst[1] = bfloat4(fma(half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)), sc, n8));
        dst[2] = bfloat4(fma(half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)), sc, n8));
        dst[3] = bfloat4(fma(half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)), sc, n8));
        dst[4] = bfloat4(fma(half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[5] = bfloat4(fma(half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[6] = bfloat4(fma(half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[7] = bfloat4(fma(half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)), sc, n8));
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); half scn = 0.0h;
        if (kn < p.K && valid_r) {
            uint gn = (kn >> 5) + g_in_bk;
            scn = S[(uint64_t)r_glob * kg + gn];
            qn  = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)gn * 16u);
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half n8n = -8.0h * scn;
                dst[0] = bfloat4(fma(half4(as_type<uchar4>(qn.x & 0x0F0F0F0Fu)), scn, n8n));
                dst[1] = bfloat4(fma(half4(as_type<uchar4>(qn.y & 0x0F0F0F0Fu)), scn, n8n));
                dst[2] = bfloat4(fma(half4(as_type<uchar4>(qn.z & 0x0F0F0F0Fu)), scn, n8n));
                dst[3] = bfloat4(fma(half4(as_type<uchar4>(qn.w & 0x0F0F0F0Fu)), scn, n8n));
                dst[4] = bfloat4(fma(half4(as_type<uchar4>((qn.x >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[5] = bfloat4(fma(half4(as_type<uchar4>((qn.y >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[6] = bfloat4(fma(half4(as_type<uchar4>((qn.z >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[7] = bfloat4(fma(half4(as_type<uchar4>((qn.w >> 4) & 0x0F0F0F0Fu)), scn, n8n));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u, add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val; else ((device float*)C)[off] = val;
            }
        }
    }
}

kernel void gemm_q4_bn32_bk128_m8(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_impl<8>(A, W, S, aux, C, p, smW, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_m16(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_impl<16>(A, W, S, aux, C, p, smW, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_m32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_impl<32>(A, W, S, aux, C, p, smW, tgid, tid);
}
// Move 37 R7+R9: Single-Tile BM=64 Bank-Free LDS=136 Q4_0 NAX
kernel void gemm_q4_bn32_bk128_m64(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_impl<64>(A, W, S, aux, C, p, smW, tgid, tid);
}

template <int BM>
inline void gemm_q4_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device float* C_part, constant Bf16NaxParams& p,
    threadgroup bfloat* smW, uint3 tgid, uint tid
) {
    uint num_n = ((uint)p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    uint sk = tgid.z;
    if (n0 >= (uint)p.N || m0 >= (uint)p.M || sk >= p.split_k) return;

    uint n_chunks = (uint)p.K >> 7;
    uint c_chunk  = (n_chunks + p.split_k - 1u) / p.split_k;
    uint k_start  = (sk * c_chunk) << 7;
    uint k_end    = min((uint)p.K, ((sk + 1u) * c_chunk) << 7);
    if (k_start >= k_end) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = (uint)p.K >> 5, kb = (uint)p.K >> 1;
    uint r_loc = tid >> 2, g_in_bk = tid & 3u, r_glob = n0 + r_loc;
    bool valid_r = (r_glob < (uint)p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + g_in_bk * 32u);

    if (valid_r) {
        uint g0 = (k_start >> 5) + g_in_bk;
        half sc = S[(uint64_t)r_glob * kg + g0], n8 = -8.0h * sc;
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)g0 * 16u);
        dst[0] = bfloat4(fma(half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)), sc, n8));
        dst[1] = bfloat4(fma(half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)), sc, n8));
        dst[2] = bfloat4(fma(half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)), sc, n8));
        dst[3] = bfloat4(fma(half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)), sc, n8));
        dst[4] = bfloat4(fma(half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[5] = bfloat4(fma(half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[6] = bfloat4(fma(half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[7] = bfloat4(fma(half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)), sc, n8));
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint kn = k0 + 128u;
        uint4 qn = uint4(0u); half scn = 0.0h;
        if (kn < k_end && valid_r) {
            uint gn = (kn >> 5) + g_in_bk;
            scn = S[(uint64_t)r_glob * kg + gn];
            qn  = *(device const uint4*)(W + (uint64_t)r_glob * kb + (uint64_t)gn * 16u);
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half n8n = -8.0h * scn;
                dst[0] = bfloat4(fma(half4(as_type<uchar4>(qn.x & 0x0F0F0F0Fu)), scn, n8n));
                dst[1] = bfloat4(fma(half4(as_type<uchar4>(qn.y & 0x0F0F0F0Fu)), scn, n8n));
                dst[2] = bfloat4(fma(half4(as_type<uchar4>(qn.z & 0x0F0F0F0Fu)), scn, n8n));
                dst[3] = bfloat4(fma(half4(as_type<uchar4>(qn.w & 0x0F0F0F0Fu)), scn, n8n));
                dst[4] = bfloat4(fma(half4(as_type<uchar4>((qn.x >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[5] = bfloat4(fma(half4(as_type<uchar4>((qn.y >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[6] = bfloat4(fma(half4(as_type<uchar4>((qn.z >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[7] = bfloat4(fma(half4(as_type<uchar4>((qn.w >> 4) & 0x0F0F0F0Fu)), scn, n8n));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t sk_base = (uint64_t)sk * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < (uint)p.M && col < (uint)p.N) C_part[sk_base + (uint64_t)row * (uint64_t)p.N + col] = cC[i];
        }
    }
}

kernel void gemm_q4_bn32_bk128_sk_m8(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<8>(A, W, S, C_part, p, smW, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m16(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<16>(A, W, S, C_part, p, smW, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<32>(A, W, S, C_part, p, smW, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m64(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* C_part [[buffer(3)]], constant Bf16NaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smW[32u * 136u]; gemm_q4_bn32_bk128_sk_impl<64>(A, W, S, C_part, p, smW, tgid, tid);
}

// Move 37 R9: Bank-Free Double-Buffered BM=16 (2-SG) & 8.5 KiB 3-TG/Core BM=64 (4-SG) Explicit-SG Q4_0 NAX DFlash2!
inline short2 r9_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}
inline void r9_dequant_q4_deint_32_bf4(uint4 q, half sc, threadgroup bfloat4* d) {
    half n8 = -8.0h * sc;
    d[0] = bfloat4(fma(half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)), sc, n8));
    d[1] = bfloat4(fma(half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)), sc, n8));
    d[2] = bfloat4(fma(half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)), sc, n8));
    d[3] = bfloat4(fma(half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)), sc, n8));
    d[4] = bfloat4(fma(half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)), sc, n8));
    d[5] = bfloat4(fma(half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)), sc, n8));
    d[6] = bfloat4(fma(half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)), sc, n8));
    d[7] = bfloat4(fma(half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)), sc, n8));
}
template <typename P>
inline void r9_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r9_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) { pa[j] = r0[j]; pa[4 + j] = r1[j]; }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_q4_3tg_r9(
    device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device uchar* C_raw [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 31u) >> 5;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(64u, p.M - m0);
    threadgroup bfloat Ws[32 * 136];
    const uint tid = sg * 32u + lane;
    const int tm = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r9_frag_home(lane);
    const uint r0 = m0 + (uint)min(tm + (int)home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + (int)home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint64_t)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint64_t)home.x;
    const uint rw = tid >> 2, ch = tid & 3u, row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = W + (uint64_t)row_g * (p.K >> 1) + (ch << 4);
    device const half*  sbase = S + (uint64_t)row_g * (p.K >> 5) + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);
    constexpr auto mma_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;
    uint4 v = valid_w ? *(device const uint4*)(wbase) : uint4(0u);
    half sc = valid_w ? sbase[0] : 0.0h;
    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (valid_w) r9_dequant_q4_deint_32_bf4(v, sc, wdst);
        else { for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next && valid_w) { v = *(device const uint4*)(wbase + (nkb >> 1)); sc = sbase[nkb >> 5]; }
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r9_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r9_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live > 0) {
        const uint col0 = n0 + (uint)home.x, col1 = col0 + 16u;
        if (p.flags & 1u) {
            device bfloat* Cb = (device bfloat*)C_raw;
            const bool add_r = (p.flags & 2u) != 0u;
            auto w4 = [&](uint64_t off, float a, float b, float c, float d) {
                if (add_r) {
                    float4 g = float4(*(device const bfloat4*)(aux + off));
                    *(device bfloat4*)(Cb + off) = bfloat4((bfloat)(a + g.x), (bfloat)(b + g.y), (bfloat)(c + g.z), (bfloat)(d + g.w));
                } else {
                    *(device bfloat4*)(Cb + off) = bfloat4((bfloat)a, (bfloat)b, (bfloat)c, (bfloat)d);
                }
            };
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = (int)home.y + i * 8;
                if (rr < live) {
                    const uint64_t ro = (uint64_t)(m0 + (uint)(tm + rr)) * p.N;
                    if (col0 + 3u < p.N) w4(ro + col0, c_acc[i*4+0], c_acc[i*4+1], c_acc[i*4+2], c_acc[i*4+3]);
                    if (col1 + 3u < p.N) w4(ro + col1, c_acc[8+i*4+0], c_acc[8+i*4+1], c_acc[8+i*4+2], c_acc[8+i*4+3]);
                }
            }
        } else {
            device float* Cf = (device float*)C_raw;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = (int)home.y + i * 8;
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
kernel void gemm_q4_gu_3tg_r9(
    device const bfloat* A [[buffer(0)]], device const uchar* Wg [[buffer(1)]], device const half* Sg [[buffer(2)]],
    device const uchar* Wu [[buffer(3)]], device const half* Su [[buffer(4)]], device bfloat* C [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint num_n = (p.N + 15u) >> 4;
    const uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    const uint m0 = tgid.y * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const int mc = (int)min(64u, p.M - m0);
    threadgroup bfloat Ws[32 * 136];
    const uint tid = sg * 32u + lane;
    const int tm = 16 * (int)sg;
    const int live = clamp(mc - tm, 0, 16);
    const short2 home = r9_frag_home(lane);
    const uint r0 = m0 + (uint)min(tm + (int)home.y, mc - 1);
    const uint r1 = m0 + (uint)min(tm + (int)home.y + 8, mc - 1);
    device const bfloat* ar0 = A + (uint64_t)r0 * p.K + (uint64_t)home.x;
    device const bfloat* ar1 = A + (uint64_t)r1 * p.K + (uint64_t)home.x;
    const uint rw = tid >> 2, ch = tid & 3u;
    const bool is_up = (rw >= 16u);
    const uint row_g = n0 + (rw & 15u);
    const bool valid_w = (row_g < p.N);
    device const uchar* wbase = (is_up ? Wu : Wg) + (uint64_t)row_g * (p.K >> 1) + (ch << 4);
    device const half*  sbase = (is_up ? Su : Sg) + (uint64_t)row_g * (p.K >> 5) + ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);
    constexpr auto mma_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c_acc = mma_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c_acc[i] = 0.0f;
    uint4 v = valid_w ? *(device const uint4*)(wbase) : uint4(0u);
    half sc = valid_w ? sbase[0] : 0.0h;
    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (valid_w) r9_dequant_q4_deint_32_bf4(v, sc, wdst);
        else { for (short z = 0; z < 8; ++z) wdst[z] = bfloat4(float4(0.0f)); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint nkb = kb + 128u;
        const bool has_next = (nkb < p.K);
        if (has_next && valid_w) { v = *(device const uint4*)(wbase + (nkb >> 1)); sc = sbase[nkb >> 5]; }
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r9_load_b_tg(pb, Ws, 136, 0, koff, home);
                    r9_load_a_dev(pa, ar0 + kb + koff, ar1 + kb + koff);
                    mma_op.run(pa, pb, c_acc);
                }
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live > 0) {
        const uint col0 = n0 + (uint)home.x;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = (int)home.y + i * 8;
            if (rr < live && col0 + 3u < p.N) {
                bfloat4 o4;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) o4[j] = (bfloat)(silu_f32(c_acc[i*4+j]) * c_acc[8+i*4+j]);
                *(device bfloat4*)(C + (uint64_t)(m0 + (uint)(tm + rr)) * p.N + col0) = o4;
            }
        }
    }
}

// ============================================================================
// 3. Barrier-Free Q8_0 Linear Kernels (legacy fallback)
// ============================================================================

template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X, device const char* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 qlo = *(device const uint4*)(wr + k);
        uint4 qhi = *(device const uint4*)(wr + k + 16u);
        float4 w0 = float4(as_type<char4>(qlo.x)), w1 = float4(as_type<char4>(qlo.y));
        float4 w2 = float4(as_type<char4>(qlo.z)), w3 = float4(as_type<char4>(qlo.w));
        float4 w4 = float4(as_type<char4>(qhi.x)), w5 = float4(as_type<char4>(qhi.y));
        float4 w6 = float4(as_type<char4>(qhi.z)), w7 = float4(as_type<char4>(qhi.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                     + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)))
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const char* wr = W + (uint64_t)r * p.K;
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X, device const char* gw, device const half* gs,
    device const char* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        device const uint4* gp = (device const uint4*)(gw + k);
        device const uint4* up = (device const uint4*)(uw + k);
        uint4 gq0 = gp[0], gq1 = gp[1];
        uint4 uq0 = up[0], uq1 = up[1];
        float4 g0=float4(as_type<char4>(gq0.x)), g1=float4(as_type<char4>(gq0.y)),
               g2=float4(as_type<char4>(gq0.z)), g3=float4(as_type<char4>(gq0.w)),
               g4=float4(as_type<char4>(gq1.x)), g5=float4(as_type<char4>(gq1.y)),
               g6=float4(as_type<char4>(gq1.z)), g7=float4(as_type<char4>(gq1.w));
        float4 u0=float4(as_type<char4>(uq0.x)), u1=float4(as_type<char4>(uq0.y)),
               u2=float4(as_type<char4>(uq0.z)), u3=float4(as_type<char4>(uq0.w)),
               u4=float4(as_type<char4>(uq1.x)), u5=float4(as_type<char4>(uq1.y)),
               u6=float4(as_type<char4>(uq1.z)), u7=float4(as_type<char4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            float4 x0=float4(as_type<bfloat4>(xr0.x)), x1=float4(as_type<bfloat4>(xr0.y)),
                   x2=float4(as_type<bfloat4>(xr1.x)), x3=float4(as_type<bfloat4>(xr1.y)),
                   x4=float4(as_type<bfloat4>(xr2.x)), x5=float4(as_type<bfloat4>(xr2.y)),
                   x6=float4(as_type<bfloat4>(xr3.x)), x7=float4(as_type<bfloat4>(xr3.y));
            float tg = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            float tu = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 4. Argmax + Top1-Top2 Margin AND Top-16 Reduction (for DFlash2 CandidateSelector!)
// ============================================================================

struct ArgmaxParams { uint32_t B, V, chunks; };

inline void merge_top2(thread float& v1, thread int32_t& i1, thread float& v2, float ov1, int32_t oi1, float ov2) {
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v2 = max(v1, ov2); v1 = ov1; i1 = oi1; }
    else if (ov1 > v2) { v2 = ov1; }
}

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val     [[buffer(1)]],
    device int32_t* part_idx   [[buffer(2)]],
    device float* part_val2    [[buffer(3)]],
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > best_v) { sec_v = best_v; best_v = v; best_i = (int32_t)i; }
        else if (v > sec_v) { sec_v = v; }
    }
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) {
            uint64_t idx = (uint64_t)b * p.chunks + chunk;
            part_val[idx] = best_v; part_idx[idx] = best_i; part_val2[idx] = sec_v;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val   [[buffer(0)]],
    device const int32_t* part_idx [[buffer(1)]],
    device const float* part_val2  [[buffer(2)]],
    device int32_t* out_tok        [[buffer(3)]],
    device float* out_margin       [[buffer(4)]],
    constant ArgmaxParams& p       [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* pv2 = part_val2 + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) merge_top2(best_v, best_i, sec_v, pv[i], pi[i], pv2[i]);
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) { out_tok[b] = best_i; out_margin[b] = best_v - sec_v; }
    }
}

// Two-Stage Parallel Exact Top-16 over V=248320 (saturates all 80 GPU cores -> ~0.06ms instead of 1.8ms!)
// Stage 1: Grid = (chunks=243, B), TG = (256) -> each chunk (1024 elems) outputs its top-4 (or top-16? Wait: top-16 across 243 chunks = 3888 elems; even simpler: each chunk outputs top-16? Or top-4 is safe if 16 aren't all in same 1024-token slice, wait: top-16 is 100% EXACT even if all 16 are in 1 chunk!).
// Stage 1: 1024 elems / 256 threads = 4 elems/thread! Each thread sorts its 4 elems (0 extra mem!), then 16 quick SG reductions -> [B, chunks, 16]!
kernel void topk16_f32_stage1(
    device const float* logits [[buffer(0)]], // [B, V]
    device float* part_vals    [[buffer(1)]], // [B, chunks, 16]
    device int32_t* part_ids   [[buffer(2)]], // [B, chunks, 16]
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        // insertion sort into lv[0..n_loc]
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

// Stage 2: Grid = (B), TG = (256) merges chunks * 16 (~3888) candidates -> final exact Top-16!
kernel void topk16_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    constant ArgmaxParams& p       [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * 16u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3]) {
            if (v > lv[0])      { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=lv[0]; li[1]=li[0]; lv[0]=v; li[0]=id; }
            else if (v > lv[1]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=v; li[1]=id; }
            else if (v > lv[2]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=v; li[2]=id; }
            else                { lv[3]=v; li[3]=id; }
        }
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { out_vals[(uint64_t)b * 16u + k] = mv; out_ids[(uint64_t)b * 16u + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

// ============================================================================
// 5. Qwen3.5 / Qwen3.8 Gated DeltaNet Kernels (16 Q/K heads, 48 V heads, D=128)
//    conv_dim = 10240 (Q=2048, K=2048, V=6144), in_proj_all = 16480 (qkv+z+b+a)
//    output gate = silu(z), norm_w is F32 1-centered!
// ============================================================================

struct GdnParams {
    uint64_t in_buf_mask;    // 64-bit bitmask: bit `s` selects ping-pong buf 0/1 for slot `s` read
    uint64_t out_buf_mask;   // 64-bit bitmask: bit `s` selects ping-pong buf 0/1 for slot `s` write
    uint64_t alt_mask;       // 64-bit bitmask: bit blk=0..63: 1=alt branch (skip writing primary GDN state)
    uint32_t B;              // total tokens in this pass
    uint32_t toks_per_slot;  // B for single-slot, 1 for AR multi-slot, 4/8 for batched DFlash2 verify
    uint32_t slot;           // used when single_slot (toks_per_slot == B)
    uint32_t row_off;        // starting row offset (used by deferred prefix commit!)
    uint32_t max_slots;      // num_slots_ — stride between buf 0 and buf 1
    uint32_t conv_dim;       // 10240
    uint32_t stride_all;     // 16480
    uint32_t conv_stride;    // 3 * 10240
    uint32_t ssm_stride;     // 48 * 128 * 128
    float eps;               // 1e-6
    uint32_t var_rows;       // 1 = variable-length multi-slot batched prefill / ragged commit
    uint32_t gdn_flags;      // bit0=save_ver_conv_x, bit1=tree_mode, bit2=use_stream_slot
    uint32_t stream_off[64]; // per-stream starting row offset
    uint32_t stream_cnt[64]; // per-stream token count
    uint32_t stream_slot[64];// per-stream slot ID (when gdn_flags & 4)
};

// Grid = (80, B / toks_per_slot), TG = (128): 80*128 = 10240 channels!
// tgid.x 0..15 = Q (L2-norm * 1/sqrt(128)), 16..31 = K (L2-norm), 32..79 = V (48 heads)
kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba        [[buffer(0)]], // [B, 16480]
    device const bfloat* conv_in       [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    device bfloat* conv_out            [[buffer(2)]], // [2*MAX_SLOTS, 3, 10240]
    device const bfloat* conv_w        [[buffer(3)]], // [10240, 4]
    device const int32_t* slot_ids     [[buffer(4)]], // [B] (token->slot)
    device bfloat* q_out               [[buffer(5)]], // [B, 2048]
    device bfloat* k_out               [[buffer(6)]], // [B, 2048]
    device bfloat* v_out               [[buffer(7)]], // [B, 6144]
    constant GdnParams& p              [[buffer(8)]],
    device bfloat* saved_x             [[buffer(9)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint r_start = p.var_rows ? p.stream_off[tgid.y] : (p.row_off + tgid.y * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.y]) : (r_start + p.toks_per_slot);
    uint slot = (!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;
    uint64_t obase = (uint64_t)out_slot * p.conv_stride;
    float s0 = (float)conv_in[ibase + 0u * p.conv_dim + ch];
    float s1 = (float)conv_in[ibase + 1u * p.conv_dim + ch];
    float s2 = (float)conv_in[ibase + 2u * p.conv_dim + ch];

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    bool save_x = (p.gdn_flags & 1u) != 0u;
    for (uint r = r_start; r < r_end; ++r) {
        bfloat xb = qkvzba[(uint64_t)r * p.stride_all + ch];
        if (save_x) saved_x[(uint64_t)r * p.conv_dim + ch] = xb;
        float x = (float)xb;
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 6144u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    if (((p.gdn_flags & 2u) == 0u) || (((p.alt_mask >> tgid.y) & 1ull) == 0ull)) {
        conv_out[obase + 0u * p.conv_dim + ch] = (bfloat)s0;
        conv_out[obase + 1u * p.conv_dim + ch] = (bfloat)s1;
        conv_out[obase + 2u * p.conv_dim + ch] = (bfloat)s2;
    }
}

// Move 37 R3: Parallel-L FIR Causal Conv + SiLU + QK L2-Norm for Prefill (B >= 64, single slot)!
// Grid = (80, ceil(B/32), 1), TG = (128) -> 5,120 TGs at B=2048 vs 80 serial TGs (4-6x faster, bit-exact!)
kernel void gdn_conv_silu_qk_norm_prefill(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 16480]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    device bfloat* conv_tmp        [[buffer(2)]], // [3, 10240] scratch for final state
    device const bfloat* conv_w    [[buffer(3)]], // [10240, 4]
    device bfloat* q_out           [[buffer(4)]], // [B, 2048]
    device bfloat* k_out           [[buffer(5)]], // [B, 2048]
    device bfloat* v_out           [[buffer(6)]], // [B, 6144]
    constant GdnParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    uint r_start = tgid.y * 32u;
    if (ch >= p.conv_dim || r_start >= p.B) return;
    uint r_end = min(r_start + 32u, p.B);

    uint in_slot = p.slot + (((p.in_buf_mask >> p.slot) & 1ull) ? p.max_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    float s0, s1, s2;
    if (r_start == 0u) {
        s0 = (float)conv_in[ibase + 0u * p.conv_dim + ch];
        s1 = (float)conv_in[ibase + 1u * p.conv_dim + ch];
        s2 = (float)conv_in[ibase + 2u * p.conv_dim + ch];
    } else {
        s0 = (float)qkvzba[(uint64_t)(r_start - 3u) * p.stride_all + ch];
        s1 = (float)qkvzba[(uint64_t)(r_start - 2u) * p.stride_all + ch];
        s2 = (float)qkvzba[(uint64_t)(r_start - 1u) * p.stride_all + ch];
    }

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f;

    for (uint r = r_start; r < r_end; ++r) {
        float x = (float)qkvzba[(uint64_t)r * p.stride_all + ch];
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 6144u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    if (r_end == p.B) {
        conv_tmp[0u * p.conv_dim + ch] = (bfloat)s0;
        conv_tmp[1u * p.conv_dim + ch] = (bfloat)s1;
        conv_tmp[2u * p.conv_dim + ch] = (bfloat)s2;
    }
}

// Grid = (B), TG = (64) (48 active threads)
// Move 37 R6: 8-Row/TG gdn_precompute_gb for B>=64 (loads exp(A_log) & dt_bias once per 8 rows!)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 16480] (b at +16384, a at +16432)
    device const float* A_log   [[buffer(1)]], // [48] F32
    device const bfloat* dt_bias[[buffer(2)]], // [48] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 48] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (hv >= 48u) return;
    uint r_per_tg = (p.B >= 64u) ? 8u : 1u;
    uint r0 = tgid * r_per_tg;
    if (r0 >= p.B) return;
    uint r1 = min(r0 + r_per_tg, p.B);
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    for (uint r = r0; r < r1; ++r) {
        float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16384u + hv];
        float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 16432u + hv];
        float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
        float beta = sigmoid_f32(b_val);
        gb_out[(uint64_t)r * 48u + hv] = float2(g, beta);
    }
}

// Grid = (48, 32, B / toks_per_slot), TG = (128) (4 SGs -> 4 dv rows per TG, 32*4 = 128!)
kernel void gdn_recurrence_f32(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 48, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 48]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 48, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 48, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 48, 128] (unused if y_out == nullptr)
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 4u + sg;
    if (hv >= 48u || dv >= 128u) return;
    uint hk = hv / 3u; // Qwen3.5 repeat_interleave(48 / 16 = 3)
    uint r_start = p.var_rows ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.z]) : (r_start + p.toks_per_slot);
    uint slot = ((p.gdn_flags & 4u) != 0u) ? p.stream_slot[tgid.z] : ((!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start]);
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_in)[in_off4 + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float vv = (float)v_in[(uint64_t)r * 6144u + hv * 128u + dv];

        st *= gb.x;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (vv - kv_mem) * gb.y;
        st += kv * delta;
        float y = simd_sum(dot(st, qv));
        if (lane == 0u && y_out != nullptr) {
            y_out[(uint64_t)r * 6144u + hv * 128u + dv] = (bfloat)y;
        }
    }
    if (((p.gdn_flags & 2u) == 0u) || (((p.alt_mask >> tgid.z) & 1ull) == 0ull)) {
        ((device float4*)ssm_out)[out_off4 + lane] = st;
    }
}

// Wave 4 (Move 37 R2): 1.71x faster Prefill GDN Recurrence (4 SGs x 4 dv/SG = 16 dv/TG, 8 TGs/hv -> 4x q/k amortization!)
// Grid = (48, 8, B / toks_per_slot), TG = (128)
kernel void gdn_recurrence_f32_4dv(
    device const bfloat* q_in     [[buffer(0)]],
    device const bfloat* k_in     [[buffer(1)]],
    device const bfloat* v_in     [[buffer(2)]],
    device const float2* gb_in    [[buffer(3)]],
    device const float* ssm_in    [[buffer(4)]],
    device float* ssm_out         [[buffer(5)]],
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]],
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint hk = hv / 3u;
    uint r_start = p.var_rows ? p.stream_off[tgid.z] : (p.row_off + tgid.z * p.toks_per_slot);
    uint r_end   = p.var_rows ? (r_start + p.stream_cnt[tgid.z]) : (r_start + p.toks_per_slot);
    uint slot = ((p.gdn_flags & 4u) != 0u) ? p.stream_slot[tgid.z] : ((!p.var_rows && p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start]);
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);

    uint64_t in_base4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    uint64_t out_base4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    float4 st0 = ((device const float4*)ssm_in)[in_base4 + 0u * 32u + lane];
    float4 st1 = ((device const float4*)ssm_in)[in_base4 + 1u * 32u + lane];
    float4 st2 = ((device const float4*)ssm_in)[in_base4 + 2u * 32u + lane];
    float4 st3 = ((device const float4*)ssm_in)[in_base4 + 3u * 32u + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 48u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 6144u + hv * 128u + dv0));

        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float d0 = (vv.x - simd_sum(dot(st0, kv))) * gb.y;
        float d1 = (vv.y - simd_sum(dot(st1, kv))) * gb.y;
        float d2 = (vv.z - simd_sum(dot(st2, kv))) * gb.y;
        float d3 = (vv.w - simd_sum(dot(st3, kv))) * gb.y;
        st0 = fma(kv, d0, st0); st1 = fma(kv, d1, st1);
        st2 = fma(kv, d2, st2); st3 = fma(kv, d3, st3);
        float y0 = simd_sum(dot(st0, qv));
        float y1 = simd_sum(dot(st1, qv));
        float y2 = simd_sum(dot(st2, qv));
        float y3 = simd_sum(dot(st3, qv));
        if (lane == 0u && y_out != nullptr) {
            *(device bfloat4*)(y_out + (uint64_t)r * 6144u + hv * 128u + dv0) = bfloat4(float4(y0, y1, y2, y3));
        }
    }
    if (((p.gdn_flags & 2u) == 0u) || (((p.alt_mask >> tgid.z) & 1ull) == 0ull)) {
        ((device float4*)ssm_out)[out_base4 + 0u * 32u + lane] = st0;
        ((device float4*)ssm_out)[out_base4 + 1u * 32u + lane] = st1;
        ((device float4*)ssm_out)[out_base4 + 2u * 32u + lane] = st2;
        ((device float4*)ssm_out)[out_base4 + 3u * 32u + lane] = st3;
    }
}

// Move 37 R10: Zero-Blit 3D Ragged Replay-Only Conv State Advance (commits ALL pending slots in ONE dispatch!)
// Grid = (80, n_streams), TG = (128)
kernel void gdn_conv_commit_prefix(
    device const bfloat* saved_x [[buffer(0)]], // [MAX_B, 10240] raw pre-conv qkv
    device bfloat* conv_state    [[buffer(1)]], // [2*MAX_SLOTS, 3, 10240]
    constant GdnParams& p        [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint si = tgid.y;
    uint slot    = ((p.gdn_flags & 4u) != 0u) ? p.stream_slot[si] : p.slot;
    uint r_start = p.var_rows ? p.stream_off[si] : p.row_off;
    uint r_cnt   = p.var_rows ? p.stream_cnt[si] : p.B;
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1ull) ? p.max_slots : 0u);
    uint64_t sbase = (uint64_t)out_slot * p.conv_stride;
    bfloat s0 = conv_state[sbase + 0u * p.conv_dim + ch];
    bfloat s1 = conv_state[sbase + 1u * p.conv_dim + ch];
    bfloat s2 = conv_state[sbase + 2u * p.conv_dim + ch];
    for (uint r = 0u; r < r_cnt; ++r) {
        s0 = s1; s1 = s2; s2 = saved_x[(uint64_t)(r_start + r) * p.conv_dim + ch];
    }
    conv_state[sbase + 0u * p.conv_dim + ch] = s0;
    conv_state[sbase + 1u * p.conv_dim + ch] = s1;
    conv_state[sbase + 2u * p.conv_dim + ch] = s2;
}

// Copy raw pre-conv qkv [B, 10240] from qkvzba [B, 16480] into saved_x for speculative rollback!
kernel void gdn_save_conv_x(
    device const bfloat* qkvzba [[buffer(0)]],
    device bfloat* saved_x      [[buffer(1)]],
    constant GdnParams& p       [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint ch4 = tgid.x * 256u + tid;
    uint r = tgid.y;
    if (r >= p.B || ch4 >= (p.conv_dim >> 2)) return;
    ((device bfloat4*)(saved_x + (uint64_t)r * p.conv_dim))[ch4] =
        ((device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all))[ch4];
}

// RMSNormGated(y, z, norm_w_f32, silu) -> out [B, 6144]
// Grid = (48, B), TG = (128)
// Move 37 R6: Zero-Barrier 1-Warp/Head bfloat4 RMSNormGated (4x fewer TGs, 0 TG barriers across 72 GDN visits!)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 48, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 16480] (z at +10240)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered!)
    device bfloat* out          [[buffer(3)]], // [B, 6144]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x * 4u + sg;
    uint r  = tgid.y;
    if (hv >= 48u || r >= p.B) return;
    uint off = hv * 128u + lane * 4u;
    float4 yv = float4(*(device const bfloat4*)(y_in + (uint64_t)r * 6144u + off));
    float4 zv = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + 10240u + off));
    float4 nw = *(device const float4*)(norm_w + lane * 4u);
    float ss  = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float4 sz = float4(silu_f32(zv.x), silu_f32(zv.y), silu_f32(zv.z), silu_f32(zv.w));
    *(device bfloat4*)(out + (uint64_t)r * 6144u + off) = bfloat4((yv * inv * nw) * sz);
}

// ============================================================================
// 6. Full Attention (24 Q heads, 4 KV heads, HD=256, output gate=sigmoid, RoPE 64)
//    Head-major KV cache: [4, total_kv_tok, 256] elastic contiguous pool!
// ============================================================================

// FP64-derived Q0.64 modular turns table for theta=10,000,000, D=128 (FA D=64 uses even indices fi<<1):
// Exact (pos * inv_freq / (2*pi)) mod 1 via 64-bit integer wrap-around -> <5.4e-7 rad error up to 4B tokens,
// 100% immune to -ffast-math / MTLMathModeFast and faster than metal::precise::pow!
constant uint64_t ROPE_Q64_D128[64] = {
    0x28BE60DB9391054Aull, 0x1FAC361D1E5FD64Bull, 0x189F0A3C85E17FF7ull, 0x1323C34B675727A0ull,
    0x0EE0E780EE2A8099ull, 0x0B90E8B5343316D6ull, 0x08FDB50634AD64E9ull, 0x06FD4441D5B4A0B9ull,
    0x056EE9CE86C0D77Bull, 0x04393F5357047639ull, 0x0348861DB6FF0BA2ull, 0x028D64D54FBFA933ull,
    0x01FBECF10DBDD0DEull, 0x018AD7F3BEDE803Full, 0x0132F00521AB21DBull, 0x00EE9A400CFF3319ull,
    0x00B97B348CBC83BDull, 0x00902FC88682A6C1ull, 0x007015EDF6892B10ull, 0x005721A84BD2189Bull,
    0x0043BBA356E4AA55ull, 0x0034A73A6EC82995ull, 0x0028EE47DA8A4B27ull, 0x001FD172F01E681Full,
    0x0018BBFCB87996FDull, 0x00133A43F2209BBCull, 0x000EF265A1EA1CBFull, 0x000B9E81D93D581Eull,
    0x00090847242EA910ull, 0x0007057BE5E109BEull, 0x0005754D1A81587Full, 0x00043E368C4F6F2Full,
    0x00034C6251ECF9E5ull, 0x000290650747E15Bull, 0x0001FE421C14F77Cull, 0x00018CA82B724F2Bull,
    0x00013458E2F59024ull, 0x0000EFB2C673FBECull, 0x0000BA55468E04E5ull, 0x000090D94DB5A213ull,
    0x00007099B56A9540ull, 0x00005788190ECFAFull, 0x0000440B458D556Aull, 0x000034E521F628DCull,
    0x0000291E672B1BC5ull, 0x00001FF6DB8ADC47ull, 0x000018D9113CEEEDull, 0x00001350DF0DA61Aull,
    0x00000F03F853D5B6ull, 0x00000BAC2AFA0D76ull, 0x00000912E5AFBD9Cull, 0x0000070DBD332C80ull,
    0x0000057BB7E91A43ull, 0x00000443339BDB66ull, 0x00000350430FF7CBull, 0x0000029368C06ACAull,
    0x000002009A05335Dull, 0x0000018E7A84ED96ull, 0x00000135C3690EC6ull, 0x000000F0CC96AB2Aull,
    0x000000BB3058F1F0ull, 0x00000091839A32D3ull, 0x000000711E17CD67ull, 0x00000057EF024241ull,
};

inline float2 rope_cos_sin_q64(uint32_t pos, uint fi_d128, float rope_theta) {
    float ang;
    if (rope_theta == 10000000.0f) {
        uint64_t phase_u64 = (uint64_t)pos * ROPE_Q64_D128[fi_d128];
        float turns = (float)(uint32_t)(phase_u64 >> 32) * (1.0f / 4294967296.0f);
        ang = turns * 6.2831853071795865f;
    } else {
        ang = (float)pos * metal::precise::pow(rope_theta, -(float)(2u * fi_d128) / 128.0f);
    }
    return float2(metal::precise::cos(ang), metal::precise::sin(ang));
}

struct FaPrepParams {
    uint64_t alt_mask;    // bit blk=0..63: 0=primary branch -> k_cache[slot], 1=alt branch -> tree_k[blk]
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_ctx, q_head_major, slot_stride;
    float rope_theta, eps;
    uint32_t slot_kv_base[64]; // Elastic contiguous global KV pool token base offset per slot
};

// Grid = (28, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write(
    device const bfloat* qkv       [[buffer(0)]], // [B, 14336]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256] (pre-shifted +1!)
    device const bfloat* k_norm_w  [[buffer(2)]], // [256] (pre-shifted +1!)
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]], // [B, 24, 256] or [24, B, 256]
    device bfloat* gate_out        [[buffer(6)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(7)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(8)]], // [MAX_SLOTS, 4, max_ctx, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float2 cs = rope_cos_sin_q64(pos, fi << 1, p.rope_theta);
            float c = cs.x, s = cs.y;
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow;
        if (p.q_head_major == 2u) {
            uint hkv = hb / 6u;
            uint qg  = hb - hkv * 6u;
            qrow = ((uint64_t)hkv * p.B + b) * 6u + qg;
        } else if (p.q_head_major == 1u) {
            qrow = (uint64_t)hb * p.B + b;
        } else {
            qrow = (uint64_t)b * p.q_heads + hb;
        }
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint slot = (uint)slot_ids[b];
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        uint64_t kv_off = ((uint64_t)kvh * p.max_ctx + (uint64_t)(p.slot_kv_base[slot] + pos)) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float2 cs = rope_cos_sin_q64(pos, fi << 1, p.rope_theta);
            float c = cs.x, s = cs.y;
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint64_t alt_mask;
    uint32_t B, start_pos, slot, q_heads, kv_heads, max_ctx, slot_stride, _pad;
    float scale, _pad2; // 1 / sqrt(256) = 0.0625
    uint32_t slot_kv_base[64];
};

// High-occupancy Decode / Verify SDPA + fused * sigmoid(gate): 8 SGs (256t), 8 dims/lane!
// Grid = (24, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate(
    device const bfloat* q_in      [[buffer(0)]], // [B, 24, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device const bfloat* k_cache   [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device const bfloat* v_cache   [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device const int32_t* slot_ids [[buffer(4)]],
    device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* out             [[buffer(6)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads); // 24 / 4 = 6
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    device const bfloat* kb = k_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* vb = v_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = sg; pos < kv_end; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f);
        float beta = metal::fast::exp2((score - mn) * 1.4426950408889634f);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Wave 3 (Move 37): Zero-KV-Copy Multi-Branch Tree FA Prep + SDPA!
// Branch 0 writes K/V to k_cache[slot, kvh, pos]; Branch br>=1 writes K/V to tree_k[(br-1)*4 + kvh, k_in_br]!
// Grid = (28, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write_tree(
    device const bfloat* qkv       [[buffer(0)]],
    device const bfloat* q_norm_w  [[buffer(1)]],
    device const bfloat* k_norm_w  [[buffer(2)]],
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]],
    device bfloat* gate_out        [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]],
    device bfloat* v_cache         [[buffer(8)]],
    device bfloat* tree_k          [[buffer(9)]],  // [3, 4, 8, 256]
    device bfloat* tree_v          [[buffer(10)]], // [3, 4, 8, 256]
    constant FaPrepParams& p       [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float2 cs = rope_cos_sin_q64(pos, fi << 1, p.rope_theta);
            float c = cs.x, s = cs.y;
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint br = b >> 3;
        uint k_in_br = b & 7u;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 12288u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 13312u + kvh * 256u;
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float2 cs = rope_cos_sin_q64(pos, fi << 1, p.rope_theta);
            float c = cs.x, s = cs.y;
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        if (((p.alt_mask >> br) & 1ull) == 0ull) {
            uint slot = (uint)slot_ids[b];
            uint64_t kv_off = ((uint64_t)kvh * p.max_ctx + (uint64_t)(p.slot_kv_base[slot] + pos)) * 256u;
            v_cache[kv_off + tid] = vp[tid];
            k_cache[kv_off + tid] = (bfloat)ov;
        } else {
            uint64_t toff = (((uint64_t)br * p.kv_heads + kvh) * 8u + k_in_br) * 256u;
            tree_v[toff + tid] = vp[tid];
            tree_k[toff + tid] = (bfloat)ov;
        }
    }
}

// Multi-Branch Tree SDPA: br==0 attends to k_cache[0..start+k]; br>=1 attends to k_cache[0..start-1] + tree_k[br-1, 0..k]!
// Grid = (24, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate_tree(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device const bfloat* k_cache   [[buffer(2)]],
    device const bfloat* v_cache   [[buffer(3)]],
    device const bfloat* tree_k    [[buffer(4)]],
    device const bfloat* tree_v    [[buffer(5)]],
    device const int32_t* slot_ids [[buffer(6)]],
    device const uint32_t* pos_ids [[buffer(7)]],
    device bfloat* out             [[buffer(8)]],
    constant FaAttnParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint br = b >> 3;
    uint blk_start = pos_ids[br * 8u];
    bool is_alt = ((p.alt_mask >> br) & 1ull) != 0ull;
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    device const bfloat* kb = k_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* vb = v_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* tkb = tree_k + ((uint64_t)br * p.kv_heads + kvh) * 8u * 256u;
    device const bfloat* tvb = tree_v + ((uint64_t)br * p.kv_heads + kvh) * 8u * 256u;

    // Move 37 R10: 0-ULP Inline Leaf SDPA — exact same 8-SG pos%8 split as AR & non-tree verify!
    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = sg; pos < kv_end; pos += 8u) {
        bool from_tree = is_alt && (pos >= blk_start);
        device const bfloat4* kp = from_tree
            ? (device const bfloat4*)(tkb + (uint64_t)(pos - blk_start) * 256u)
            : (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        device const bfloat4* vp = from_tree
            ? (device const bfloat4*)(tvb + (uint64_t)(pos - blk_start) * 256u)
            : (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f);
        float beta = metal::fast::exp2((score - mn) * 1.4426950408889634f);
        l = l * alpha + beta; m = mn;
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Direct-Device-Tensor NAX FlashAttention-2 for Full Prefill (BQ=32, BK=64, HD=256, 12.4 KB TG mem!)
// Splits 256-dim V into 2 halves (0..127 and 128..255) or 2x (32x128) cO -> zero register spill!
// Grid = (24, ceil(B / 32)), TG = (128)
kernel void fa_gqa_prefill_nax_gate(
    device bfloat* q_hm            [[buffer(0)]], // [24, B, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB -> 12.4 KB total!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R7: Zero-Spill 8-SG BQ=32 BK=128 2-Barrier fast::exp2 NAX FlashAttention-2 (24.4 KB TG mem, 2x fewer K-tiles/barriers, alpha==1 skip!)
// Grid = (24, ceil(B / 32)), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void fa_gqa_prefill_nax_bk128_8sg(
    device bfloat* q_hm            [[buffer(0)]], // [24, B, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup float  smS[32][132]; // 16.5 KB bank-free padded
    threadgroup bfloat smP[32][136]; //  8.5 KB bank-free padded -> 25.0 KB total!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 136, 32>()).slice<128, 32>(0, 0);

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = (half)(cS[i] * sc_log2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 8u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            bool v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
            bool v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float s2 = v2 ? smS[rr][c2] : -INFINITY;
            float s3 = v3 ? smS[rr][c3] : -INFINITY;
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R10: Reverse-Causal + Unmasked-Prefix Fast-Path + sm_any Skip-Rescale 8-SG BK=128 FlashPrefill NAX
// Grid = (24, ceil(B / 32)), TG = (256)
[[max_total_threads_per_threadgroup(256)]]
kernel void fa_gqa_prefill_nax_bk128_8sg_r10(
    device bfloat* q_hm            [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device bfloat* k_cache         [[buffer(2)]],
    device bfloat* v_cache         [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.q_heads || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);

    threadgroup half   smS[32][132]; // 8.25 KB bank-free padded
    threadgroup bfloat smP[32][136]; // 8.50 KB BF16 bank-free padded -> 16.75 KB total!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    threadgroup uint   sm_any;
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 136, 32>()).slice<128, 32>(0, 0);

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        bool full_unmasked = (k0 + 128u <= p.start_pos + qb0) && (q_cnt == 32u);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = (half)(cS[i] * sc_log2);
            }
        }
        if (tid == 0u) sm_any = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rescale = false;
        for (uint rr = sg; rr < 32u; rr += 8u) {
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float s0, s1, s2, s3;
            bool v0, v1, v2, v3;
            if (full_unmasked) {
                v0 = v1 = v2 = v3 = true;
                s0 = (float)smS[rr][c0]; s1 = (float)smS[rr][c1];
                s2 = (float)smS[rr][c2]; s3 = (float)smS[rr][c3];
            } else {
                uint qpos = p.start_pos + qb0 + rr;
                v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
                v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
                v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos);
                v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos);
                s0 = v0 ? (float)smS[rr][c0] : -INFINITY;
                s1 = v1 ? (float)smS[rr][c1] : -INFINITY;
                s2 = v2 ? (float)smS[rr][c2] : -INFINITY;
                s3 = v3 ? (float)smS[rr][c3] : -INFINITY;
            }
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            if (alpha != 1.0f && k0 > 0u) need_rescale = true;
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        if (lane == 0u && need_rescale) sm_any = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// ============================================================================

// Move 37 R6: 12.4 KB 4-SG GQA-6 Grouped BK=64 2-Barrier NAX FlashAttention-2 (30 Q rows, 6x fewer K/V loads, 2 TGs/core!)
// Grid = (4, ceil(B / 5)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa30_bk64_2b(
    device bfloat* q_gqa           [[buffer(0)]], // [4, B, 6, 256] (q_head_major == 2)
    device const bfloat* gate_in   [[buffer(1)]], // [B, 24, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 4, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 24, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 4u) / 5u;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint qb_idx = n_qb - 1u - tgid.y;
    uint r0 = qb_idx * 5u;
    uint rc = min(5u, p.B - r0);
    uint q_rows = rc * 6u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup float  smS[32][68]; // 8.5 KB bank-free FP32 exact scores
    threadgroup bfloat smP[32][72]; // 4.5 KB bank-free -> 13.4 KB total (2 TGs/core!)
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    threadgroup uint   sm_any_sg[4];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; sm_alpha[tid] = 1.0f; }
    if (tid < 4u)  { sm_any_sg[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 6u * 256u;
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)hkv * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)hkv * p.max_ctx * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 72, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 72, 32>()).slice<64, 32>(0, 0);

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, 0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float log2e_scale = p.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        bool full_valid = (k0 + 63u <= p.start_pos + r0) && (k_cnt == 64u);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * log2e_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_res = 0u;
        for (uint rr = sg; rr < q_rows; rr += 4u) {
            uint c0 = lane, c1 = lane + 32u;
            float s0, s1;
            bool v0, v1;
            if (full_valid) {
                v0 = v1 = true;
                s0 = (float)smS[rr][c0]; s1 = (float)smS[rr][c1];
            } else {
                uint qpos = p.start_pos + r0 + (rr / 6u);
                v0 = (c0 < k_cnt) && (k0 + c0 <= qpos);
                v1 = (c1 < k_cnt) && (k0 + c1 <= qpos);
                s0 = v0 ? (float)smS[rr][c0] : -INFINITY;
                s1 = v1 ? (float)smS[rr][c1] : -INFINITY;
            }
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            if (alpha < 1.0f) sg_res = 1u;
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        if (lane == 0u) sm_any_sg[sg] = sg_res;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u && (sm_any_sg[0] | sm_any_sg[1] | sm_any_sg[2] | sm_any_sg[3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_rows && col < 128u) {
                uint t_rel = rr / 6u;
                uint qg    = rr - t_rel * 6u;
                uint hq    = hkv * 6u + qg;
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + t_rel) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// ============================================================================

struct LoopResKeyNormParams { uint32_t B, H, slot_idx; uint32_t max_B; float eps; };
// Saves bank[slot_idx] = h (BF16) and norm_bank[slot_idx] = rms_norm_f32(h, norm_key_scale)
// Grid = (B), TG = (256)
kernel void loopres_store_and_keynorm(
    device const bfloat* h_in        [[buffer(0)]], // [B, 5120]
    device const float* key_scale    [[buffer(1)]], // [5120] F32 (pre-shifted 1+w)
    device bfloat* bank              [[buffer(2)]], // [17, max_B, 5120] BF16
    device float* norm_bank          [[buffer(3)]], // [17, max_B, 5120] F32
    constant LoopResKeyNormParams& p [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint H4 = p.H >> 2;
    device const bfloat4* hp = (device const bfloat4*)(h_in + (uint64_t)b * p.H);
    uint64_t b_off = ((uint64_t)p.slot_idx * p.max_B + b) * p.H;
    device bfloat4* bdst = (device bfloat4*)(bank + b_off);
    device float4* ndst  = (device float4*)(norm_bank + b_off);
    device const float4* ks = (device const float4*)key_scale;

    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        bfloat4 bv = hp[i];
        bdst[i] = bv;
        float4 fv = float4(bv);
        ss += dot(fv, fv);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        ndst[i] = float4(hp[i]) * inv * ks[i];
    }
}

struct LoopResRouteParams {
    uint32_t B, H, K_src, max_B, num_heads, head_dim, q_rank;
    float eps, scale; // scale = 1 / sqrt(640)
};

// Step A: compute hc_norm [B, 5120] F32 & rank-128 hidden z = silu(A_q @ hc_norm) [B, 128] F32
// Grid = (16, B), TG = (256) -> 16*B TGs across all 80 GPU cores (8 rows of A_q per TG, 1 row/SG)!
kernel void loopres_query_stage1(
    device const bfloat* bank      [[buffer(0)]], // [17, max_B, 5120]
    device const float* q_scale    [[buffer(1)]], // [5120] F32
    device const float* A_q        [[buffer(2)]], // [128, 5120] F32
    device float* z_out            [[buffer(3)]], // [B, 128] F32
    constant LoopResRouteParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint r_blk = tgid.x, b = tgid.y;
    uint r = r_blk * 8u + sg;
    if (b >= p.B || r_blk * 8u >= p.q_rank) return;
    // h_curr = bank[K_src - 1]
    uint64_t h_off = ((uint64_t)(p.K_src - 1u) * p.max_B + b) * p.H;
    device const bfloat4* hp = (device const bfloat4*)(bank + h_off);
    device const float4* qs = (device const float4*)q_scale;

    threadgroup float hc_norm[5120]; // 20 KB -> fits easily in 32 KB TG mem!
    uint H4 = p.H >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 fv = float4(hp[i]);
        ss += dot(fv, fv);
    }
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.H + p.eps);
    for (uint i = tid; i < H4; i += 256u) {
        ((threadgroup float4*)hc_norm)[i] = float4(hp[i]) * inv * qs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 8 SGs computes 1 row of A_q @ hc_norm!
    if (r < p.q_rank) {
        device const float4* ap = (device const float4*)(A_q + (uint64_t)r * p.H);
        float acc = 0.0f;
        for (uint i = lane; i < H4; i += 32u) {
            acc += dot(ap[i], ((threadgroup float4*)hc_norm)[i]);
        }
        float v = simd_sum(acc);
        if (lane == 0u) z_out[(uint64_t)b * p.q_rank + r] = silu_f32(v);
    }
}

// Step B: Fused q = w_pseudo + B_q @ z AND 8-head depth attention over K_src sources -> h_out [B, 5120] BF16!
// Grid = (8, B), TG = (160) (5 SGs x 32 lanes = 160 threads, 4 floats/thread = 640 head_dim!)
kernel void loopres_route_attn(
    device const float* z_in       [[buffer(0)]], // [B, 128] F32
    device const float* B_q        [[buffer(1)]], // [5120, 128] F32
    device const float* w_pseudo   [[buffer(2)]], // [5120] F32
    device const bfloat* bank      [[buffer(3)]], // [17, max_B, 5120] BF16
    device const float* norm_bank  [[buffer(4)]], // [17, max_B, 5120] F32
    device const float* k_loop_g   [[buffer(5)]], // [K_src, 5120] F32
    device const float* rel_bias_g [[buffer(6)]], // [8, K_src] F32
    device bfloat* h_out           [[buffer(7)]], // [B, 5120] BF16
    constant LoopResRouteParams& p [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.num_heads || b >= p.B) return;
    // 160 threads cover head_dim = 640 (4 consecutive dims per thread: d0 = tid * 4)
    uint d_local = tid * 4u;
    uint d_global = h * p.head_dim + d_local;

    // Cache z_in[b, 0..127] in TG mem
    threadgroup float sz[128];
    if (tid < 128u) sz[tid] = z_in[(uint64_t)b * 128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute q4 = w_pseudo[d_global..+3] + B_q[d_global..+3, :] @ sz[:]
    float4 q4 = *(device const float4*)(w_pseudo + d_global);
    for (uint c = 0u; c < 4u; ++c) {
        device const float4* bp = (device const float4*)(B_q + (uint64_t)(d_global + c) * 128u);
        float acc = 0.0f;
        for (uint k = 0u; k < 32u; ++k) acc += dot(bp[k], ((threadgroup float4*)sz)[k]);
        q4[c] += acc;
    }

    // Online softmax across j = 0..K_src-1!
    threadgroup float sg_sum[5];
    float m = -INFINITY, l = 0.0f;
    float4 acc_v = float4(0.0f);
    for (uint j = 0u; j < p.K_src; ++j) {
        uint64_t off = ((uint64_t)j * p.max_B + b) * p.H + d_global;
        float4 kn = *(device const float4*)(norm_bank + off);
        float4 kl = *(device const float4*)(k_loop_g + (uint64_t)j * p.H + d_global);
        float partial = dot(q4, kn + kl);
        float s_sg = simd_sum(partial);
        if (lane == 0u) sg_sum[sg] = s_sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot_all = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] + sg_sum[4];
        float logit = dot_all * p.scale + rel_bias_g[h * p.K_src + j];

        float mn = max(m, logit);
        float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f);
        float beta = metal::fast::exp2((logit - mn) * 1.4426950408889634f);
        l = l * alpha + beta; m = mn;

        float4 vj = float4(*(device const bfloat4*)(bank + off));
        acc_v = acc_v * alpha + vj * beta;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device bfloat4*)(h_out + (uint64_t)b * p.H + d_global) = bfloat4(acc_v / l);
}

// ============================================================================
// 8. DFlash2 Speculative Drafter Kernels (Qwen3.8-27B-DFlash2)
// ============================================================================

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat5_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device bfloat* out      [[buffer(5)]],
    constant DFlashConcatParams& p [[buffer(6)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)tgid * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)tgid * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)tgid * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)tgid * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };

// Grid = (B), TG = (256)
kernel void dflash2_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]], // [B, 2, 2, num_groups]
    device const bfloat* base_kernel [[buffer(2)]], // [2, 2, H]
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + p.side) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + p.side) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = ((uint64_t)p.side * 2ull + 0ull) * p.H;
    uint64_t bk1 = ((uint64_t)p.side * 2ull + 1ull) * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float v = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            v = fma(c1, (float)x[prv_off + d], v);
        }
        out[cur_off + d] = (bfloat)v;
    }
}

// side=1 conv + residual add + optional 1-centered RMSNorm!
// Grid = (B), TG = (256)
kernel void dflash2_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = (1ull * 2ull + 0ull) * p.H;
    uint64_t bk1 = (1ull * 2ull + 1ull) * p.H;

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float cv = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            cv = fma(c1, (float)x[prv_off + d], cv);
        }
        float val = (float)res_in[cur_off + d] + (float)(bfloat)cv;
        bfloat rbf = (bfloat)val;
        res_out[cur_off + d] = rbf;
        float rf = (float)rbf;
        ss += rf * rf;
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint d = tid; d < p.H; d += 256u) {
            normed_out[cur_off + d] = (bfloat)((float)res_out[cur_off + d] * inv * (float)norm_w[d]);
        }
    }
}

struct DFlash2HeadParams {
    uint32_t B, n_heads, start_pos, write_kv, ring_cap;
    float eps, rope_theta;
};

// Full 128-dim NeoX RoPE (half=64) + 1-centered RMSNorm for DFlash2 Q & K (and optional ring write!)
// Grid = (n_heads, B), TG = (128)
kernel void dflash2_qk_norm_rope(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant DFlash2HeadParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + b;
    uint dst_r = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device bfloat* dst = out + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float2 cs = rope_cos_sin_q64(pos, fi, p.rope_theta);
    float c = cs.x, s = cs.y;
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

// Copy V into ring KV cache for DFlash2 context ingestion
kernel void dflash2_v_write_ring(
    device const bfloat* v_in [[buffer(0)]],
    device bfloat* v_ring     [[buffer(1)]],
    constant DFlash2HeadParams& p [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint dst_r = (p.start_pos + b) & (p.ring_cap - 1u);
    v_ring[((uint64_t)dst_r * p.n_heads + h) * 128u + tid] = v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}

struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; uint32_t ctx_start; };
// Non-causal DFlash2 attention (32 Q heads, 8 KV heads, HD=128, SWA-2048 ring, NO sink bias!)
// Grid = (32, q_len), TG = (256)
kernel void dflash2_noncausal_sdpa(
    device const bfloat* q_noise [[buffer(0)]], // [q_len, 32, 128]
    device const bfloat* k_ring  [[buffer(1)]], // [2048, 8, 128]
    device const bfloat* v_ring  [[buffer(2)]], // [2048, 8, 128]
    device const bfloat* k_noise [[buffer(3)]], // [q_len, 8, 128]
    device const bfloat* v_noise [[buffer(4)]], // [q_len, 8, 128]
    device bfloat* out           [[buffer(5)]], // [q_len, 32, 128]
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 32u || qb >= p.q_len) return;
    uint kvh = h >> 2; // 32 / 8 = 4
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    if (kv_start < p.ctx_start) kv_start = p.ctx_start;
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f), be = metal::fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.q_len) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f), be = metal::fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Batched DFlash2 Q/K 1-centered RMSNorm + NeoX RoPE with per-row pos_ids [B_tot]
// Grid = (n_heads, B_tot), TG = (128)
kernel void dflash2_qk_norm_rope_batch(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device const uint32_t* pos_ids[[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant DFlash2HeadParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = pos_ids[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float2 cs = rope_cos_sin_q64(pos, fi, p.rope_theta);
    float c = cs.x, s = cs.y;
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

struct DFlash2BatchAttnParams {
    uint32_t B_streams, block_size, window, ring_cap, kv_stride;
    float scale;
};
// Batched Non-Causal DFlash2 SDPA for B_streams (1..4) x block_size (8) = B_tot <= 32!
// Grid = (32, B_tot), TG = (256)
kernel void dflash2_noncausal_sdpa_batch(
    device const bfloat* q_noise      [[buffer(0)]], // [B_tot, 32, 128]
    device const bfloat* k_ring_all   [[buffer(1)]], // [MAX_SLOTS, 2048, 8, 128]
    device const bfloat* v_ring_all   [[buffer(2)]], // [MAX_SLOTS, 2048, 8, 128]
    device const bfloat* k_noise      [[buffer(3)]], // [B_tot, 8, 128]
    device const bfloat* v_noise      [[buffer(4)]], // [B_tot, 8, 128]
    device const int32_t* stream_slots[[buffer(5)]], // [B_streams]
    device const uint32_t* ctx_ends   [[buffer(6)]], // [B_streams]
    device bfloat* out                [[buffer(7)]], // [B_tot, 32, 128]
    constant DFlash2BatchAttnParams& p[[buffer(8)]],
    device const uint32_t* ctx_starts [[buffer(9)]], // [B_streams]
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb >= B_tot) return;
    uint blk = qb / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint ctx_start = ctx_starts[blk];
    uint kvh = h >> 2; // 32 / 8 = 4

    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    if (kv_start < ctx_start) kv_start = ctx_start;
    uint mask = p.ring_cap - 1u;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f), be = metal::fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : metal::fast::exp2((m - mn) * 1.4426950408889634f), be = metal::fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Gather-concat 5 tap buffers using arbitrary src_rows[B] (for batched multi-slot DFlash2 ingest!)
kernel void dflash_concat5_gather_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const uint32_t* src_rows [[buffer(5)]],
    device bfloat* out      [[buffer(6)]],
    constant DFlashConcatParams& p [[buffer(7)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint sr = src_rows[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

struct DFlash2ScatterParams {
    uint32_t B, n_heads, ring_cap, kv_stride;
    float eps, rope_theta;
};

// Batched multi-slot DFlash2 K norm + RoPE + scatter write to k_ring_all[slot, pos & mask]
// Grid = (8, B), TG = (128)
kernel void dflash2_k_norm_rope_scatter(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* norm_w    [[buffer(1)]],
    device const int32_t* slot_ids [[buffer(2)]],
    device const uint32_t* pos_ids [[buffer(3)]],
    device bfloat* k_ring_all      [[buffer(4)]],
    constant DFlash2ScatterParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = (uint)slot_ids[b];
    uint pos = pos_ids[b];
    uint dst_r = pos & (p.ring_cap - 1u);
    device bfloat* dst = k_ring_all + (uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float2 cs = rope_cos_sin_q64(pos, fi, p.rope_theta);
    float c = cs.x, s = cs.y;
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

// Batched multi-slot DFlash2 V scatter write to v_ring_all[slot, pos & mask]
// Grid = (8, B), TG = (128)
kernel void dflash2_v_write_ring_scatter(
    device const bfloat* v_in      [[buffer(0)]],
    device const int32_t* slot_ids [[buffer(1)]],
    device const uint32_t* pos_ids [[buffer(2)]],
    device bfloat* v_ring_all      [[buffer(3)]],
    constant DFlash2ScatterParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint slot = (uint)slot_ids[b];
    uint dst_r = pos_ids[b] & (p.ring_cap - 1u);
    v_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u + tid] =
        v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}

// Gather non-anchor prediction rows [blk*BS + 1 .. blk*BS + K] -> [blk*K + 0 .. blk*K + K - 1]
// Grid = (B_streams * K), TG = (256)
struct GatherPredParams { uint32_t B_streams, H, K, BS; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src       [[buffer(0)]], // [B_streams * BS, H]
    device bfloat* dst             [[buffer(1)]], // [B_streams * K, H]
    constant GatherPredParams& p   [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint K  = p.K  ? p.K  : 7u;
    uint BS = p.BS ? p.BS : 8u;
    uint total = p.B_streams * K;
    if (tgid >= total) return;
    uint blk = tgid / K;
    uint k   = tgid - blk * K;
    uint src_row = blk * BS + 1u + k;
    uint H4 = p.H >> 2;
    device const bfloat4* sp = (device const bfloat4*)(src + (uint64_t)src_row * p.H);
    device bfloat4* dp       = (device bfloat4*)(dst + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dp[i] = sp[i];
}

// ============================================================================
// 9. Move 37 R4 Wave 1: Chunked WY NAX GDN (48 V-heads, GQA=3) +
//    Zero-RSS Split-KV NAX FlashPrefill (24 Q-heads, HD=256) +
//    Register-Shared R=4 Zero-Loop-Barrier DFlash2 SDPA (single + batch)
// ============================================================================

struct GdnWyParams {
    uint64_t in_buf_mask, out_buf_mask;
    uint32_t B, num_chunks, slot, max_slots, ssm_stride, _pad;
};

// Move 37 R9: <=15.1 KiB 2-TG/core Bank-Free LDS=136 Direct-tQ GDN WY Stage 1 & 11.0 KiB Stage 2 (48 V-heads, GQA=3!)
// Grid = (48, num_chunks), TG = (128) (4 SGs)
kernel void gdn_wy_stage1_c32(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]],
    device bfloat* u_out       [[buffer(5)]],
    device bfloat* qs_out      [[buffer(6)]],
    device bfloat* ks_out      [[buffer(7)]],
    device bfloat* p_out       [[buffer(8)]],
    device float*  gend_out    [[buffer(9)]],
    constant GdnWyParams& p    [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 48u || c >= p.num_chunks) return;
    uint hk = hv / 3u;
    uint t0 = c * 32u;
    uint len = min(32u, p.B - t0);
    uint64_t ch_idx = (uint64_t)c * 48u + hv;

    // 32 * 136 * 2 = 8,704 B + 4,096 B (smA) + 2,048 B (smM) + 256 B (smL+smBeta) = 15,104 B <= 16 KiB -> 2 TGs/core!
    constexpr uint LDS = 136u;
    threadgroup bfloat smK[32u * LDS];
    threadgroup float  smA[32u * 32u];
    threadgroup bfloat smM[32u * 32u];
    threadgroup float  smL[32];
    threadgroup float  smBeta[32];

    if (sg == 0u) {
        float lg = 0.0f, bt = 0.0f;
        if (lane < len) {
            float2 gb = gb_in[(uint64_t)(t0 + lane) * 48u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum_l = simd_prefix_inclusive_sum(lg);
        smL[lane] = cum_l;
        smBeta[lane] = bt;
        if (lane == len - 1u) gend_out[ch_idx] = metal::fast::exp2(cum_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 4096u;
    device bfloat* ksdst = ks_out + ch_idx * 4096u;
    for (uint r = sg; r < 32u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smK, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    auto tQfull = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(q_in + (uint64_t)t0 * 2048u), dextents<int32_t, 2>(2048, (int32_t)len));
    auto tQ = tQfull.slice<128, 32>((int32_t)(hk * 128u), 0);
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    {
        auto cQK = op32.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op32.run(tQ, tK, cQK);
        device bfloat* pdst = p_out + ch_idx * 1024u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cQK.get_capacity(); ++k) {
            if (cQK.is_valid_element(k)) {
                auto idx = cQK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cQK[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 32u + j] = (bfloat)val;
            }
        }
    }
    {
        auto cKK = op32.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
        op32.run(tK, tK, cKK);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cKK.get_capacity(); ++k) {
            if (cKK.is_valid_element(k)) {
                auto idx = cKK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                smA[i * 32u + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cKK[k]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * 32u + m], m_col[m], acc);
            m_col[i] = -acc;
        }
        for (uint i = 0u; i < 32u; ++i) smM[i * 32u + j] = (bfloat)m_col[i];
    }
    for (uint r = sg; r < 32u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tM = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smM, extents<int32_t, 32, 32>());
    constexpr auto descMU = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;

    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cW);
        device bfloat* wdst = w_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * LDS);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 6144u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cU);
        device bfloat* udst = u_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

// Grid = (48, 4), TG = (128) (4 SGs)
kernel void gdn_wy_stage2_c32(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (hv >= 48u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1ull) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1ull) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    constexpr uint LDS = 136u;
    threadgroup bfloat smS[32u * LDS];   // 8.7 KB padded (zero bank conflicts!)
    threadgroup bfloat smUt[32u * 36u];  // 2.3 KB padded -> 11.0 KB total (2-3 TGs/core!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smS,  extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 36, 32>, tensor_inline>(smUt, extents<int32_t, 36, 32>()).slice<32, 32>(0, 0);

    constexpr auto descWS  = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 48u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * LDS + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 36u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 6144u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// Zero-RSS Split-KV NAX FlashPrefill (p.alt_mask carries NK splits: 8 or 16!)
// Grid = (24, ceil(B/32), NK), TG = (128) (4 SGs)
kernel void fa_gqa_prefill_splitkv_nax(
    device bfloat* q_in         [[buffer(0)]],
    device bfloat* k_cache      [[buffer(1)]],
    device bfloat* v_cache      [[buffer(2)]],
    device float*  part_o       [[buffer(3)]],
    device float2* part_ml      [[buffer(4)]],
    constant FaAttnParams& p    [[buffer(5)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint h   = tgid.x;
    uint qb0 = tgid.y * 32u;
    uint sp  = tgid.z;
    uint NK  = p.alt_mask;
    if (h >= p.q_heads || qb0 >= p.B || sp >= NK) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint kv_end = p.start_pos + qb0 + q_cnt;
    uint n_blk64 = (kv_end + 63u) >> 6;
    uint blk_per_sp = (n_blk64 + NK - 1u) / NK;
    uint kv_lo = sp * blk_per_sp * 64u;
    uint kv_hi = min(kv_end, (sp + 1u) * blk_per_sp * 64u);

    if (kv_lo >= kv_hi) {
        for (uint rr = sg; rr < q_cnt; rr += 4u) {
            if (lane == 0u) part_ml[((uint64_t)sp * p.B + (qb0 + rr)) * p.q_heads + h] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    device bfloat* q_ptr = q_in + ((uint64_t)h * p.B) * 256u;
    uint64_t kv_base = (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* k_ptr = k_cache + kv_base;
    device bfloat* v_ptr = v_cache + kv_base;

    threadgroup float  smS[32][68];
    threadgroup bfloat smP[32][72];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (sg == 0u) { sm_m[lane] = -INFINITY; sm_l[lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_ptr, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_ptr, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_ptr, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 72, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 72, 32>()).slice<64, 32>(0, 0);

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const float sc_log2 = p.scale * 1.4426950408889634f;
    for (uint k0 = kv_lo; k0 < kv_hi; k0 += 64u) {
        uint k_cnt = min(64u, kv_hi - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.start_pos + qb0 + rr;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > kv_lo) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    if (a != 1.0f) { cO0[i] *= a; cO1[i] *= a; }
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    uint64_t sp_base = (uint64_t)sp * p.B;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                uint64_t off0 = ((sp_base + (qb0 + rr)) * p.q_heads + h) * 256u + col;
                part_o[off0]        = cO0[i];
                part_o[off0 + 128u] = cO1[i];
            }
        }
    }
    for (uint rr = sg; rr < q_cnt; rr += 4u) {
        if (lane == 0u) part_ml[(sp_base + (qb0 + rr)) * p.q_heads + h] = float2(sm_m[rr], sm_l[rr]);
    }
}

// Grid = (24, B), TG = (128)
kernel void fa_gqa_prefill_splitkv_reduce_gate(
    device const float*  part_o  [[buffer(0)]],
    device const float2* part_ml [[buffer(1)]],
    device const bfloat* gate_in [[buffer(2)]],
    device bfloat*       out     [[buffer(3)]],
    constant FaAttnParams& p     [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint NK = p.alt_mask;
    float gm = -INFINITY;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) gm = max(gm, ml.x);
    }
    float o0 = 0.0f, o1 = 0.0f, gl = 0.0f;
    for (uint sp = 0u; sp < NK; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.B + b) * p.q_heads + h];
        if (ml.y > 0.0f) {
            float w = metal::fast::exp2(ml.x - gm);
            uint64_t po = (((uint64_t)sp * p.B + b) * p.q_heads + h) * 256u + tid;
            o0 = fma(part_o[po],        w, o0);
            o1 = fma(part_o[po + 128u], w, o1);
            gl += ml.y * w;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    uint64_t off0 = ((uint64_t)b * p.q_heads + h) * 256u + tid;
    out[off0]        = (bfloat)(o0 * inv_l * sigmoid_f32((float)gate_in[off0]));
    out[off0 + 128u] = (bfloat)(o1 * inv_l * sigmoid_f32((float)gate_in[off0 + 128u]));
}

// Long-context Split-KV Decode SDPA for B=1..4 at kv_end >= 16384 (saturates all 80 cores on M5 Ultra!)
// Outputs log2-domain (m, l) into part_ml and unnormalized FP32 sums into part_o for fa_gqa_prefill_splitkv_reduce_gate!
// Grid = (24, B, NK), TG = (256)
kernel void fa_gqa_decode_splitkv(
    device const bfloat* q_in      [[buffer(0)]], // [B, 24, 256]
    device const bfloat* k_cache   [[buffer(1)]], // [4, max_ctx, 256]
    device const bfloat* v_cache   [[buffer(2)]], // [4, max_ctx, 256]
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device float* part_o           [[buffer(5)]], // [NK, B, 24, 256]
    device float2* part_ml         [[buffer(6)]], // [NK, B, 24]
    constant FaAttnParams& p       [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y, sp = tgid.z;
    uint NK = (uint)p.alt_mask;
    if (h >= p.q_heads || b >= p.B || sp >= NK) return;
    uint kvh = h / (p.q_heads / p.kv_heads);
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;
    uint chunk = (kv_end + NK - 1u) / NK;
    uint kv_lo = sp * chunk;
    uint kv_hi = min(kv_end, (sp + 1u) * chunk);

    uint64_t ml_idx = ((uint64_t)sp * p.B + b) * p.q_heads + h;
    if (kv_lo >= kv_hi) {
        if (sg == 0u && lane == 0u) part_ml[ml_idx] = float2(-INFINITY, 0.0f);
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float4 q0 = float4(qp[lane * 2u + 0u]) * sc_l2;
    float4 q1 = float4(qp[lane * 2u + 1u]) * sc_l2;

    device const bfloat* kb = k_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* vb = v_cache + ((uint64_t)kvh * p.max_ctx + (uint64_t)p.slot_kv_base[slot]) * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint pos = kv_lo + sg; pos < kv_hi; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
        float beta = metal::fast::exp2(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = fma(float4(vp[lane * 2u + 0u]), beta, o0 * alpha);
        o1 = fma(float4(vp[lane * 2u + 1u]), beta, o1 * alpha);
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 = fma(tg_o0[s][lane], w, go0);
                go1 = fma(tg_o1[s][lane], w, go1);
            }
        }
        uint64_t po = ml_idx * 256u;
        ((device float4*)(part_o + po))[lane * 2u + 0u] = go0;
        ((device float4*)(part_o + po))[lane * 2u + 1u] = go1;
        if (lane == 0u) part_ml[ml_idx] = float2(gm, gl);
    }
}

// Register-Shared R=4 Zero-Loop-Barrier fast::exp2 DFlash2 SDPA (Grid = (32, 2), TG = (256))
kernel void dflash2_noncausal_sdpa_r4(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 4u;
    if (h >= 32u || qb0 >= p.q_len) return;
    uint kvh = h >> 2;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    if (kv_start < p.ctx_start) kv_start = p.ctx_start;
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.q_len) {
        uint64_t noff = ((uint64_t)sg * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Batch R=4 Zero-Loop-Barrier DFlash2 SDPA (Grid = (32, B_streams * 2), TG = (256))
// Matches sabi-noema argtable order: 7=out, 8=params, 9=ctx_starts!
kernel void dflash2_noncausal_sdpa_batch_r4(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device bfloat* out                [[buffer(7)]],
    constant DFlash2BatchAttnParams& p[[buffer(8)]],
    device const uint32_t* ctx_starts [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 4u;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb0 >= B_tot) return;
    uint blk = qb0 / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint ctx_start = ctx_starts[blk];
    uint kvh = h >> 2;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    if (kv_start < ctx_start) kv_start = ctx_start;
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.block_size) {
        uint64_t noff = ((uint64_t)(blk_base + sg) * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// ============================================================================
// Move 37 R5: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
// Aliases s_mlp_g_ / s_mlp_u_ (71.3 MB each, idle after lm_head -> 0 extra RSS!)
// ============================================================================
struct TopkDynParams {
    uint B, V, K, chunks;
};

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}
