#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace sabi {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct SabiConfig {
    static constexpr uint32_t NUM_LAYERS      = 64;
    static constexpr uint32_t LOOP_START      = 16;
    static constexpr uint32_t LOOP_END        = 48;
    static constexpr uint32_t NUM_LOOPS       = 2;
    static constexpr uint32_t MAX_LOOPS       = 3;
    static constexpr uint32_t NUM_SB          = 8;     // (48 - 16) / 4
    static constexpr uint32_t NUM_SITES       = 9;     // 8 superblocks + 1 exit_attn
    static constexpr uint32_t LOOPRES_HEADS   = 8;
    static constexpr uint32_t LOOPRES_HDIM    = 640;   // 5120 / 8
    static constexpr uint32_t LOOPRES_QRANK   = 128;
    static constexpr uint32_t LOOPRES_KEY_IDS = 25;    // 1 + 3*8

    static constexpr uint32_t H               = 5120;
    static constexpr uint32_t INTER           = 17408;
    static constexpr uint32_t VOCAB_SIZE      = 248320;
    static constexpr float    RMS_EPS         = 1e-6f;
    static constexpr float    ROPE_THETA      = 10000000.0f;

    // Gated DeltaNet (48 physical -> 72 virtual visits)
    static constexpr uint32_t GDN_K_HEADS     = 16;
    static constexpr uint32_t GDN_V_HEADS     = 48;
    static constexpr uint32_t GDN_HEAD_DIM    = 128;
    static constexpr uint32_t GDN_Q_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_K_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_V_DIM       = 6144;  // 48 * 128
    static constexpr uint32_t GDN_CONV_DIM    = 10240; // Q+K+V
    static constexpr uint32_t GDN_Z_DIM       = 6144;  // 48 * 128
    static constexpr uint32_t GDN_IN_ALL_DIM  = 16480; // qkv(10240) + z(6144) + b(48) + a(48)

    // Full Attention (16 physical -> 24 virtual visits, every 4th layer: 3, 7, ..., 63)
    static constexpr uint32_t FA_Q_HEADS      = 24;
    static constexpr uint32_t FA_KV_HEADS     = 4;
    static constexpr uint32_t FA_HEAD_DIM     = 256;
    static constexpr uint32_t FA_Q_OUT_DIM    = 12288; // 24 * 256 * 2 (Q + gate interleaved per head!)
    static constexpr uint32_t FA_KV_DIM       = 1024;  // 4 * 256
    static constexpr uint32_t FA_QKV_DIM      = 14336; // 12288 + 1024 + 1024
    static constexpr uint32_t FA_O_IN_DIM     = 6144;  // 24 * 256

    // Virtual visit counts for R=2
    static constexpr uint32_t NUM_GDN_VISITS  = 72;    // 48 + 24
    static constexpr uint32_t NUM_FA_VISITS   = 24;    // 16 + 8

    // DFlash2 (incoai/Qwen3.8-27B-DFlash2)
    static constexpr uint32_t DF_LAYERS       = 5;
    static constexpr uint32_t DF_BLOCK        = 8;
    static constexpr uint32_t DF_Q_HEADS      = 32;
    static constexpr uint32_t DF_KV_HEADS     = 8;
    static constexpr uint32_t DF_HEAD_DIM     = 128;
    static constexpr uint32_t DF_Q_DIM        = 4096;
    static constexpr uint32_t DF_KV_DIM       = 1024;
    static constexpr uint32_t DF_INTER        = 17408;
    static constexpr uint32_t DF_WINDOW       = 2048;
    static constexpr uint32_t DF_CONV_GROUP   = 16;
    static constexpr uint32_t DF_CONV_GROUPS  = 320;   // 5120 / 16
    static constexpr uint32_t DF_CONV_PROJ    = 1280;  // 2 * 2 * 320
    static constexpr uint32_t DF_SEL_RANK     = 256;
    static constexpr uint32_t DF_SEL_TOPK     = 16;
    static constexpr uint32_t DF_MASK_TOKEN   = 248070;
    static constexpr int      DF_TAPS[5]      = {5, 19, 33, 47, 61};

    static constexpr bool is_full_attn(int l) { return (l % 4) == 3; }
};

struct Q8Linear {
    Slice w; // [N, K] int8
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct Q4Linear {
    Slice w; // [N, K/2] uint8 (de-interleaved per 32-group: byte j has lo=q[j]+8, hi=q[j+16]+8)
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct GdnWeights {
    Slice in_proj_all; // [16480, 5120] BF16: qkv(10240) + z(6144) + b(48) + a(48)
    Slice conv_w;      // [10240, 4] BF16
    Slice A_log;       // [48] F32
    Slice dt_bias;     // [48] BF16
    Slice norm_w;      // [128] F32 (1-centered, no +1!)
    Slice out_proj;    // [5120, 6144] BF16
};

struct FullAttnWeights {
    Slice qkv_proj;    // [14336, 5120] BF16: q_and_gate(12288) + k(1024) + v(1024)
    Slice q_norm;      // [256] BF16 (pre-shifted +1.0!)
    Slice k_norm;      // [256] BF16 (pre-shifted +1.0!)
    Slice o_proj;      // [5120, 6144] BF16
};

struct LayerWeights {
    bool is_full = false;
    Slice attn_norm;   // [5120] BF16 (pre-shifted +1.0!)
    Slice ffn_norm;    // [5120] BF16 (pre-shifted +1.0!)
    GdnWeights gdn;
    FullAttnWeights fa;
    Slice gate_proj;   // [17408, 5120] BF16
    Slice up_proj;     // [17408, 5120] BF16
    Slice down_proj;   // [5120, 17408] BF16
};

struct LoopResWeights {
    bool loaded = false;
    Slice norm_key_scale;   // [5120] F32 (1.0 + norm_key.weight)
    Slice norm_query_scale; // [5120] F32 (1.0 + norm_query.weight)
    Slice A_q[SabiConfig::NUM_SITES];       // [128, 5120] F32
    Slice B_q[SabiConfig::NUM_SITES];       // [5120, 128] F32
    Slice w_pseudo[SabiConfig::NUM_SITES];  // [5120] F32 (pass_idx=2 -> p_idx=0)
    // Pre-gathered per site s=0..8 for pass r=2 (K_s = 9 + s sources: pre, (1,0..7), (2,0..s-1))
    Slice k_loop_g[SabiConfig::NUM_SITES];  // [K_s, 8, 640] F32
    Slice rel_bias_g[SabiConfig::NUM_SITES];// [8, K_s] F32
    uint32_t site_K[SabiConfig::NUM_SITES] = {};
};

struct DFlash2LayerWeights {
    Slice input_norm;      // [5120] BF16 (1-centered!)
    Slice post_norm;       // [5120] BF16
    Slice attn_conv_base;  // [2, 2, 5120] BF16
    Slice attn_conv_proj;  // [1280, 5120] BF16
    Slice mlp_conv_base;   // [2, 2, 5120] BF16
    Slice mlp_conv_proj;   // [1280, 5120] BF16
    Slice q_norm;          // [128] BF16
    Slice k_norm;          // [128] BF16
    Q4Linear q_proj;       // [4096, 5120] de-interleaved Q4_0
    Q4Linear k_proj;       // [1024, 5120] de-interleaved Q4_0
    Q4Linear v_proj;       // [1024, 5120] de-interleaved Q4_0
    Q4Linear o_proj;       // [5120, 4096] de-interleaved Q4_0
    Q4Linear gate_proj;    // [17408, 5120] de-interleaved Q4_0
    Q4Linear up_proj;      // [17408, 5120] de-interleaved Q4_0
    Q4Linear down_proj;    // [5120, 17408] de-interleaved Q4_0
};

struct DFlash2Weights {
    bool loaded = false;
    Q4Linear fc_w;         // [5120, 25600] de-interleaved Q4_0
    Slice hidden_norm;     // [5120] BF16
    Slice final_norm;      // [5120] BF16
    Slice sel_hidden_proj; // [256, 5120] BF16
    Slice sel_pred_cb;     // [248320, 256] BF16
    Slice sel_succ_cb;     // [248320, 256] BF16
    Q4Linear lm_head_q4;   // [248320, 5120] de-interleaved Q4_0 (draft-only! target lm_head stays untouched BF16!)
    DFlash2LayerWeights layers[SabiConfig::DF_LAYERS];
};

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline void quantize_bf16_to_q4(const uint16_t* src, uint8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    uint32_t k2 = K >> 1;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        uint8_t* wrow = dst_w + (size_t)r * k2;
        uint16_t* srow = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* rp = row + g * 32u;
            uint8_t* wg = wrow + g * 16u;
#if defined(__aarch64__)
            float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp +  0), 16));
            float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp +  4), 16));
            float32x4_t v2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp +  8), 16));
            float32x4_t v3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp + 12), 16));
            float32x4_t v4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp + 16), 16));
            float32x4_t v5 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp + 20), 16));
            float32x4_t v6 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp + 24), 16));
            float32x4_t v7 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(rp + 28), 16));
            float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)), vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
            float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)), vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
            float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
            float sc = amax / 7.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            srow[g] = f32_to_f16(sc);
            float32x4_t vinv = vdupq_n_f32(inv);
            int32x4_t vlo = vdupq_n_s32(-8), vhi = vdupq_n_s32(7), vbias = vdupq_n_s32(8);
            auto pack4 = [&](float32x4_t a, float32x4_t b, uint8_t* out) {
                int32x4_t qa = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(a, vinv)), vlo), vhi), vbias);
                int32x4_t qb = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(b, vinv)), vlo), vhi), vbias);
                int32x4_t pk = vorrq_s32(qa, vshlq_n_s32(qb, 4));
                out[0] = (uint8_t)vgetq_lane_s32(pk, 0);
                out[1] = (uint8_t)vgetq_lane_s32(pk, 1);
                out[2] = (uint8_t)vgetq_lane_s32(pk, 2);
                out[3] = (uint8_t)vgetq_lane_s32(pk, 3);
            };
            pack4(v0, v4, wg +  0);
            pack4(v1, v5, wg +  4);
            pack4(v2, v6, wg +  8);
            pack4(v3, v7, wg + 12);
#else
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(rp[i]);
                vals[i] = v;
                float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float sc = amax / 7.0f;
            float inv = (sc > 0.0f) ? (7.0f / amax) : 0.0f;
            srow[g] = f32_to_f16(sc);
            for (int j = 0; j < 16; ++j) {
                int q0 = (int)std::lrintf(vals[j] * inv);
                int q1 = (int)std::lrintf(vals[j + 16] * inv);
                if (q0 > 7) q0 = 7; else if (q0 < -8) q0 = -8;
                if (q1 > 7) q1 = 7; else if (q1 < -8) q1 = -8;
                wg[j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
            }
#endif
        }
    }
}

static inline void quantize_bf16_to_q8(const uint16_t* src, int8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src + (size_t)r * K;
        int8_t* wrow = dst_w + (size_t)r * K;
        uint16_t* srow = dst_s + (size_t)r * kg;
        for (uint32_t g = 0; g < kg; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(row[g * 32u + i]);
                vals[i] = v;
                float a = std::fabs(v);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
            srow[g] = f32_to_f16(sc);
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(vals[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                wrow[g * 32u + i] = (int8_t)q;
            }
        }
    }
}

struct SabiWeights {
    Slice embed_tokens; // [248320, 5120] BF16
    Slice final_norm;   // [5120] BF16 (pre-shifted +1.0!)
    Slice lm_head;      // [248320, 5120] BF16
    LayerWeights layers[SabiConfig::NUM_LAYERS];
    LoopResWeights loopres;
    DFlash2Weights dflash;

    struct CopyJob {
        std::string file;
        uint64_t offset;
        size_t nbytes;
        void* dst;
        bool add_one_bf16 = false;
    };

    static bool run_copy_jobs(const std::vector<CopyJob>& jobs, unsigned max_threads = 16) {
        if (jobs.empty()) return true;
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        unsigned nthreads = std::min<unsigned>(max_threads, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(nthreads);
        for (unsigned t = 0; t < nthreads; ++t) {
            workers.emplace_back([&]() {
                std::unordered_map<std::string, int> fds;
                while (ok.load(std::memory_order_relaxed)) {
                    size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    const auto& j = jobs[i];
                    auto it = fds.find(j.file);
                    int fd = -1;
                    if (it == fds.end()) {
                        fd = ::open(j.file.c_str(), O_RDONLY);
                        if (fd < 0) { ok.store(false); break; }
                        fds[j.file] = fd;
                    } else {
                        fd = it->second;
                    }
                    uint8_t* dst = static_cast<uint8_t*>(j.dst);
                    size_t rem = j.nbytes;
                    uint64_t off = j.offset;
                    while (rem > 0) {
                        ssize_t r = ::pread(fd, dst, std::min<size_t>(rem, 64ull << 20), (off_t)off);
                        if (r <= 0) { ok.store(false); break; }
                        dst += r; off += (uint64_t)r; rem -= (size_t)r;
                    }
                    if (ok.load(std::memory_order_relaxed) && j.add_one_bf16) {
                        uint16_t* p = static_cast<uint16_t*>(j.dst);
                        size_t n = j.nbytes >> 1;
                        for (size_t k = 0; k < n; ++k) p[k] = f32_to_bf16(bf16_to_f32(p[k]) + 1.0f);
                    }
                }
                for (auto& kv : fds) ::close(kv.second);
            });
        }
        for (auto& w : workers) w.join();
        return ok.load();
    }

    bool load(const std::string& model_dir, const std::string& dflash_dir,
              MetalArena& arena, MMPipeline* first_touch_pso,
              const std::function<void()>& on_parallel_during_pread = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights] Indexed %zu tensors in %s\n", idx.tensors.size(), model_dir.c_str());

        std::vector<CopyJob> jobs;
        jobs.reserve(1200);

        auto req = [&](const std::string& name) -> const TensorInfo* {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end()) {
                fprintf(stderr, "[weights] Missing tensor: %s\n", name.c_str());
                return nullptr;
            }
            return &it->second;
        };
        auto alloc_job = [&](const std::string& name, size_t expected, Slice& out, bool add_one = false) -> bool {
            const TensorInfo* ti = req(name);
            if (!ti) return false;
            if (ti->nbytes != expected) {
                fprintf(stderr, "[weights] Size mismatch %s: got %llu exp %zu\n",
                        name.c_str(), (unsigned long long)ti->nbytes, expected);
                return false;
            }
            out = arena.alloc(expected);
            jobs.push_back(CopyJob{ti->file_path, ti->file_offset, expected, out.cpu_ptr, add_one});
            return true;
        };
        auto push_into = [&](const std::string& name, size_t expected, void* dst) -> bool {
            const TensorInfo* ti = req(name);
            if (!ti || ti->nbytes != expected) {
                fprintf(stderr, "[weights] Bad tensor %s\n", name.c_str());
                return false;
            }
            jobs.push_back(CopyJob{ti->file_path, ti->file_offset, expected, dst, false});
            return true;
        };

        constexpr size_t H = SabiConfig::H;
        constexpr size_t I = SabiConfig::INTER;
        constexpr size_t V = SabiConfig::VOCAB_SIZE;

        if (!alloc_job("model.language_model.embed_tokens.weight", V * H * 2, embed_tokens)) return false;
        if (!alloc_job("model.language_model.norm.weight", H * 2, final_norm, true)) return false;
        if (!alloc_job("lm_head.weight", V * H * 2, lm_head)) return false;

        for (int l = 0; l < (int)SabiConfig::NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.is_full = SabiConfig::is_full_attn(l);
            std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            if (!alloc_job(pfx + "input_layernorm.weight", H * 2, L.attn_norm, true)) return false;
            if (!alloc_job(pfx + "post_attention_layernorm.weight", H * 2, L.ffn_norm, true)) return false;

            if (!L.is_full) {
                // Fuse in_proj_qkv(10240) + in_proj_z(6144) + in_proj_b(48) + in_proj_a(48) = [16480, 5120] BF16!
                L.gdn.in_proj_all = arena.alloc((size_t)SabiConfig::GDN_IN_ALL_DIM * H * 2);
                uint8_t* base = static_cast<uint8_t*>(L.gdn.in_proj_all.cpu_ptr);
                size_t off = 0;
                if (!push_into(pfx + "linear_attn.in_proj_qkv.weight", 10240ull * H * 2, base + off)) return false;
                off += 10240ull * H * 2;
                if (!push_into(pfx + "linear_attn.in_proj_z.weight", 6144ull * H * 2, base + off)) return false;
                off += 6144ull * H * 2;
                if (!push_into(pfx + "linear_attn.in_proj_b.weight", 48ull * H * 2, base + off)) return false;
                off += 48ull * H * 2;
                if (!push_into(pfx + "linear_attn.in_proj_a.weight", 48ull * H * 2, base + off)) return false;

                if (!alloc_job(pfx + "linear_attn.conv1d.weight", 10240ull * 4 * 2, L.gdn.conv_w)) return false;
                if (!alloc_job(pfx + "linear_attn.A_log", 48ull * 4, L.gdn.A_log)) return false;
                if (!alloc_job(pfx + "linear_attn.dt_bias", 48ull * 2, L.gdn.dt_bias)) return false;
                if (!alloc_job(pfx + "linear_attn.norm.weight", 128ull * 4, L.gdn.norm_w, false)) return false;
                if (!alloc_job(pfx + "linear_attn.out_proj.weight", H * 6144ull * 2, L.gdn.out_proj)) return false;
            } else {
                // Fuse q_proj(12288) + k_proj(1024) + v_proj(1024) = [14336, 5120] BF16!
                L.fa.qkv_proj = arena.alloc((size_t)SabiConfig::FA_QKV_DIM * H * 2);
                uint8_t* base = static_cast<uint8_t*>(L.fa.qkv_proj.cpu_ptr);
                size_t off = 0;
                if (!push_into(pfx + "self_attn.q_proj.weight", 12288ull * H * 2, base + off)) return false;
                off += 12288ull * H * 2;
                if (!push_into(pfx + "self_attn.k_proj.weight", 1024ull * H * 2, base + off)) return false;
                off += 1024ull * H * 2;
                if (!push_into(pfx + "self_attn.v_proj.weight", 1024ull * H * 2, base + off)) return false;

                if (!alloc_job(pfx + "self_attn.q_norm.weight", 256ull * 2, L.fa.q_norm, true)) return false;
                if (!alloc_job(pfx + "self_attn.k_norm.weight", 256ull * 2, L.fa.k_norm, true)) return false;
                if (!alloc_job(pfx + "self_attn.o_proj.weight", H * 6144ull * 2, L.fa.o_proj)) return false;
            }

            if (!alloc_job(pfx + "mlp.gate_proj.weight", I * H * 2, L.gate_proj)) return false;
            if (!alloc_job(pfx + "mlp.up_proj.weight",   I * H * 2, L.up_proj)) return false;
            if (!alloc_job(pfx + "mlp.down_proj.weight", H * I * 2, L.down_proj)) return false;
        }

        // Commit base slabs + GPU first-touch BEFORE parallel pread!
        arena.commit_and_first_touch(first_touch_pso);
        // Move 37 R9 Parallel Boot Pipeline: overlap KV/runtime arena alloc + Metal 4 residency commit (~1.96s)
        // with pure POSIX pread (zero Metal API calls in run_copy_jobs)!
        std::thread bg_rt;
        if (on_parallel_during_pread) bg_rt = std::thread(on_parallel_during_pread);
        bool copy_ok = run_copy_jobs(jobs, on_parallel_during_pread ? 14u : 16u);
        if (bg_rt.joinable()) bg_rt.join();
        if (!copy_ok) {
            fprintf(stderr, "[weights] Parallel pread failed\n");
            return false;
        }

        // Load optional DFlash2 drafter + quantize 5L & draft lm_head to Q4_0!
        if (!dflash_dir.empty()) {
            if (!load_dflash2(dflash_dir, arena, first_touch_pso)) {
                fprintf(stderr, "[weights] WARNING: DFlash2 load failed from %s (continuing without DFlash2)\n",
                        dflash_dir.c_str());
            }
        }

        // Load LoopRes adapter AFTER all first_touch_stripe calls (zero risk of overwriting FP32 adapter weights!)
        if (!load_loopres_adapter(model_dir + "/loopres_adapter", arena)) {
            fprintf(stderr, "[weights] Failed to load LoopRes adapter!\n");
            return false;
        }
        arena.commit_lazy();

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[weights] Loaded Sabi-Noema-1.5 BF16 + LoopRes R=2%s in %.2fs (%.2f GiB across %zu slabs)\n",
                dflash.loaded ? " + Q4_0 DFlash2" : "",
                sec,
                (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                arena.num_slabs());
        return true;
    }

private:
    static bool read_raw_bf16_to_f32(const SafetensorsIndex& idx, const std::string& name, std::vector<float>& out, float add_c = 0.0f) {
        auto it = idx.tensors.find(name);
        if (it == idx.tensors.end()) return false;
        const auto& ti = it->second;
        size_t n = ti.nbytes >> 1;
        std::vector<uint16_t> raw(n);
        int fd = ::open(ti.file_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ssize_t r = ::pread(fd, raw.data(), ti.nbytes, (off_t)ti.file_offset);
        ::close(fd);
        if (r != (ssize_t)ti.nbytes) return false;
        out.resize(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]) + add_c;
        return true;
    }

    bool load_loopres_adapter(const std::string& adapter_dir, MetalArena& arena) {
        SafetensorsIndex idx;
        if (!idx.parse_shard_header(adapter_dir + "/adapter.safetensors")) return false;

        std::vector<float> tmp, k_loop, w_pseudo_all, rel_bias_all;
        if (!read_raw_bf16_to_f32(idx, "loopres.norm_key.weight", tmp, 1.0f)) return false;
        loopres.norm_key_scale = arena.alloc(tmp.size() * 4);
        std::memcpy(loopres.norm_key_scale.cpu_ptr, tmp.data(), tmp.size() * 4);

        if (!read_raw_bf16_to_f32(idx, "loopres.norm_query.weight", tmp, 1.0f)) return false;
        loopres.norm_query_scale = arena.alloc(tmp.size() * 4);
        std::memcpy(loopres.norm_query_scale.cpu_ptr, tmp.data(), tmp.size() * 4);

        if (!read_raw_bf16_to_f32(idx, "loopres.k_loop", k_loop, 0.0f)) return false;           // [25, 5120]
        if (!read_raw_bf16_to_f32(idx, "loopres.w_pseudo", w_pseudo_all, 0.0f)) return false;   // [2, 9, 5120]
        if (!read_raw_bf16_to_f32(idx, "loopres.rel_bias", rel_bias_all, 0.0f)) return false;   // [9, 8, 25]

        constexpr uint32_t H = SabiConfig::H;
        constexpr uint32_t S = SabiConfig::NUM_SB;       // 8
        constexpr uint32_t NH = SabiConfig::LOOPRES_HEADS; // 8
        constexpr uint32_t NR = SabiConfig::LOOPRES_KEY_IDS; // 25

        for (uint32_t s = 0; s < SabiConfig::NUM_SITES; ++s) {
            if (!read_raw_bf16_to_f32(idx, "loopres.A_q." + std::to_string(s), tmp, 0.0f)) return false;
            loopres.A_q[s] = arena.alloc(tmp.size() * 4);
            std::memcpy(loopres.A_q[s].cpu_ptr, tmp.data(), tmp.size() * 4);

            if (!read_raw_bf16_to_f32(idx, "loopres.B_q." + std::to_string(s), tmp, 0.0f)) return false;
            loopres.B_q[s] = arena.alloc(tmp.size() * 4);
            std::memcpy(loopres.B_q[s].cpu_ptr, tmp.data(), tmp.size() * 4);

            // w_pseudo[p_idx=0, s, :]
            loopres.w_pseudo[s] = arena.alloc(H * 4);
            std::memcpy(loopres.w_pseudo[s].cpu_ptr, w_pseudo_all.data() + (size_t)s * H, H * 4);

            // Build source spec for pass_idx=2, site_idx=s:
            // keys: "pre" (kid=0, rid=0), (1,0..7) (kid=1+ps, rid=1+S+ps), (2,0..min(s,S)-1) (kid=1+S+cs, rid=1+cs)
            std::vector<uint32_t> kids, rids;
            kids.push_back(0); rids.push_back(0);
            for (uint32_t ps = 0; ps < S; ++ps) {
                kids.push_back(1u + ps);
                rids.push_back(1u + S + ps);
            }
            uint32_t max_cs = std::min(s, S);
            for (uint32_t cs = 0; cs < max_cs; ++cs) {
                kids.push_back(1u + S + cs);
                rids.push_back(1u + cs);
            }
            uint32_t K_s = (uint32_t)kids.size();
            loopres.site_K[s] = K_s;

            loopres.k_loop_g[s] = arena.alloc((size_t)K_s * H * 4);
            float* kd = static_cast<float*>(loopres.k_loop_g[s].cpu_ptr);
            for (uint32_t j = 0; j < K_s; ++j) {
                std::memcpy(kd + (size_t)j * H, k_loop.data() + (size_t)kids[j] * H, H * 4);
            }

            loopres.rel_bias_g[s] = arena.alloc((size_t)NH * K_s * 4);
            float* rb = static_cast<float*>(loopres.rel_bias_g[s].cpu_ptr);
            for (uint32_t h = 0; h < NH; ++h) {
                for (uint32_t j = 0; j < K_s; ++j) {
                    rb[h * K_s + j] = rel_bias_all[((size_t)s * NH + h) * NR + rids[j]];
                }
            }
        }
        loopres.loaded = true;
        return true;
    }

    bool load_dflash2(const std::string& dflash_dir, MetalArena& arena, MMPipeline* first_touch_pso) {
        std::string st_file = dflash_dir + "/model.safetensors";
        SafetensorsIndex idx;
        if (!idx.load_directory(dflash_dir)) return false;

        constexpr uint32_t H = SabiConfig::H;
        constexpr uint32_t V = SabiConfig::VOCAB_SIZE;
        std::vector<CopyJob> jobs;
        auto alloc_bf16 = [&](const std::string& name, size_t expected, Slice& out) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end() || it->second.nbytes != expected) {
                fprintf(stderr, "[dflash2] Missing/bad tensor %s\n", name.c_str());
                return false;
            }
            out = arena.alloc(expected);
            jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, out.cpu_ptr, false});
            return true;
        };

        if (!alloc_bf16("hidden_norm.weight", H * 2, dflash.hidden_norm)) return false;
        if (!alloc_bf16("norm.weight", H * 2, dflash.final_norm)) return false;
        if (!alloc_bf16("candidate_selector.hidden_projection.weight", (size_t)SabiConfig::DF_SEL_RANK * H * 2, dflash.sel_hidden_proj)) return false;
        if (!alloc_bf16("candidate_selector.predecessor_codebook", (size_t)V * SabiConfig::DF_SEL_RANK * 2, dflash.sel_pred_cb)) return false;
        if (!alloc_bf16("candidate_selector.successor_codebook",   (size_t)V * SabiConfig::DF_SEL_RANK * 2, dflash.sel_succ_cb)) return false;

        struct Q4Job {
            std::string name;
            uint32_t N, K;
            Q4Linear* dst;
        };
        std::vector<Q4Job> qjobs;

        auto add_q4 = [&](const std::string& name, uint32_t N, uint32_t K, Q4Linear& dst) -> bool {
            if (idx.tensors.find(name) == idx.tensors.end()) {
                fprintf(stderr, "[dflash2] Missing %s\n", name.c_str());
                return false;
            }
            dst.N = N; dst.K = K;
            dst.w = arena.alloc((size_t)N * (K >> 1));
            dst.s = arena.alloc((size_t)N * (K >> 5) * 2);
            qjobs.push_back(Q4Job{name, N, K, &dst});
            return true;
        };

        if (!add_q4("fc.weight", H, 5u * H, dflash.fc_w)) return false;

        for (int l = 0; l < (int)SabiConfig::DF_LAYERS; ++l) {
            auto& DL = dflash.layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            if (!alloc_bf16(pfx + "input_layernorm.weight", H * 2, DL.input_norm)) return false;
            if (!alloc_bf16(pfx + "post_attention_layernorm.weight", H * 2, DL.post_norm)) return false;
            if (!alloc_bf16(pfx + "attention_conv.base_kernel", 2ull * 2 * H * 2, DL.attn_conv_base)) return false;
            if (!alloc_bf16(pfx + "attention_conv.kernel_projection.weight", (size_t)SabiConfig::DF_CONV_PROJ * H * 2, DL.attn_conv_proj)) return false;
            if (!alloc_bf16(pfx + "mlp_conv.base_kernel", 2ull * 2 * H * 2, DL.mlp_conv_base)) return false;
            if (!alloc_bf16(pfx + "mlp_conv.kernel_projection.weight", (size_t)SabiConfig::DF_CONV_PROJ * H * 2, DL.mlp_conv_proj)) return false;
            if (!alloc_bf16(pfx + "self_attn.q_norm.weight", 128ull * 2, DL.q_norm)) return false;
            if (!alloc_bf16(pfx + "self_attn.k_norm.weight", 128ull * 2, DL.k_norm)) return false;

            if (!add_q4(pfx + "self_attn.q_proj.weight", SabiConfig::DF_Q_DIM, H, DL.q_proj)) return false;
            if (!add_q4(pfx + "self_attn.k_proj.weight", SabiConfig::DF_KV_DIM, H, DL.k_proj)) return false;
            if (!add_q4(pfx + "self_attn.v_proj.weight", SabiConfig::DF_KV_DIM, H, DL.v_proj)) return false;
            if (!add_q4(pfx + "self_attn.o_proj.weight", H, SabiConfig::DF_Q_DIM, DL.o_proj)) return false;
            if (!add_q4(pfx + "mlp.gate_proj.weight", SabiConfig::DF_INTER, H, DL.gate_proj)) return false;
            if (!add_q4(pfx + "mlp.up_proj.weight",   SabiConfig::DF_INTER, H, DL.up_proj)) return false;
            if (!add_q4(pfx + "mlp.down_proj.weight", H, SabiConfig::DF_INTER, DL.down_proj)) return false;
        }

        // Quantize draft-only lm_head to de-interleaved Q4_0 (saves 635 MB + 2x faster draft head! Target lm_head stays untouched BF16!)
        dflash.lm_head_q4.N = V;
        dflash.lm_head_q4.K = H;
        dflash.lm_head_q4.w = arena.alloc((size_t)V * (H >> 1));
        dflash.lm_head_q4.s = arena.alloc((size_t)V * (H >> 5) * 2);

        arena.commit_and_first_touch(first_touch_pso);
        if (!run_copy_jobs(jobs)) return false;

        // Parallel Q4_0 quantization of DFlash2 5L + fc_w + draft lm_head (~0.35s across 16 CPU threads!)
        std::atomic<size_t> qnext{0};
        unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        std::vector<std::thread> qw;
        for (unsigned t = 0; t < nthreads; ++t) {
            qw.emplace_back([&]() {
                int fd = ::open(st_file.c_str(), O_RDONLY);
                std::vector<uint16_t> buf;
                while (true) {
                    size_t i = qnext.fetch_add(1, std::memory_order_relaxed);
                    if (i >= qjobs.size()) break;
                    const auto& qj = qjobs[i];
                    const auto& ti = idx.tensors.at(qj.name);
                    buf.resize(ti.nbytes >> 1);
                    ::pread(fd, buf.data(), ti.nbytes, (off_t)ti.file_offset);
                    quantize_bf16_to_q4(buf.data(), static_cast<uint8_t*>(qj.dst->w.cpu_ptr),
                                        static_cast<uint16_t*>(qj.dst->s.cpu_ptr), qj.N, qj.K);
                }
                if (fd >= 0) ::close(fd);
            });
        }
        for (auto& w : qw) w.join();

        // Parallel Q4_0 quantization of draft-only lm_head (split by rows across 16 threads)
        {
            const uint16_t* src = static_cast<const uint16_t*>(lm_head.cpu_ptr);
            uint8_t* dw = static_cast<uint8_t*>(dflash.lm_head_q4.w.cpu_ptr);
            uint16_t* ds = static_cast<uint16_t*>(dflash.lm_head_q4.s.cpu_ptr);
            uint32_t rows_per = (V + nthreads - 1u) / nthreads;
            std::vector<std::thread> lw;
            for (unsigned t = 0; t < nthreads; ++t) {
                uint32_t r0 = t * rows_per;
                uint32_t r1 = std::min(V, r0 + rows_per);
                if (r0 >= r1) continue;
                lw.emplace_back([=]() {
                    quantize_bf16_to_q4(src + (size_t)r0 * H, dw + (size_t)r0 * (H >> 1),
                                        ds + (size_t)r0 * (H >> 5), r1 - r0, H);
                });
            }
            for (auto& w : lw) w.join();
        }

        dflash.loaded = true;
        return true;
    }
};

} // namespace sabi
