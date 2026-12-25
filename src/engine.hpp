#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace sabi {

using ergo::MetalArena;
using ergo::Slice;

// Parameter structs matching kernels_sabi.metal byte-for-byte
struct EmbedParams { uint32_t B, H; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct PairElemParams { uint32_t n; };
struct Bf16GemvParams { uint32_t B, N, K, flags; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags, split_k; };
struct Q8GemvParams { uint32_t M, N, K, flags; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct GdnParams {
    uint64_t in_buf_mask = 0;
    uint64_t out_buf_mask = 0;
    uint64_t alt_mask = 0;
    uint32_t B = 0, toks_per_slot = 0, slot = 0, row_off = 0, max_slots = 0;
    uint32_t conv_dim = 0, stride_all = 0, conv_stride = 0, ssm_stride = 0;
    float eps = 1e-6f;
    uint32_t var_rows = 0;
    uint32_t gdn_flags = 0; // bit0=save_ver_conv_x, bit1=tree_mode, bit2=use_stream_slot
    uint32_t stream_off[64] = {};
    uint32_t stream_cnt[64] = {};
    uint32_t stream_slot[64] = {};
};
struct VarSlotLayout {
    uint32_t n_streams = 0;
    uint32_t off[64] = {};
    uint32_t cnt[64] = {};
};
struct GdnWyParams {
    uint64_t in_buf_mask = 0, out_buf_mask = 0;
    uint32_t B = 0, num_chunks = 0, slot = 0, max_slots = 0, ssm_stride = 0, _pad = 0;
};
struct FaPrepParams {
    uint64_t alt_mask = 0;
    uint32_t B = 0, q_heads = 0, kv_heads = 0, head_dim = 0, qkv_dim = 0, max_ctx = 0, q_head_major = 0, slot_stride = 0;
    float rope_theta = 0.0f, eps = 1e-6f;
    uint32_t slot_kv_base[64] = {};
};
struct FaAttnParams {
    uint64_t alt_mask = 0;
    uint32_t B = 0, start_pos = 0, slot = 0, q_heads = 0, kv_heads = 0, max_ctx = 0, slot_stride = 0, _pad = 0;
    float scale = 0.0625f, _pad2 = 0.0f;
    uint32_t slot_kv_base[64] = {};
};
struct LoopResKeyNormParams { uint32_t B, H, slot_idx, max_B; float eps; };
struct LoopResRouteParams {
    uint32_t B, H, K_src, max_B, num_heads, head_dim, q_rank;
    float eps, scale;
};
struct DFlashConcatParams { uint32_t B, H; };
struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };
struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; uint32_t ctx_start; };
struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
struct DFlash2ScatterParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };
struct GatherPredParams { uint32_t B_streams, H, K, BS; };

struct DFlashStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

struct PrefixSlot {
    std::vector<int32_t> tokens;
    uint32_t len = 0;
    uint32_t df_len = 0;
    uint32_t df_start = 0;
    uint64_t lru_seq = 0;
    bool allocated = false;
    int32_t first_argmax = 0;
    std::vector<float> last_logits;
    Slice fa_k[SabiConfig::NUM_FA_VISITS], fa_v[SabiConfig::NUM_FA_VISITS];
    Slice gdn_conv[SabiConfig::NUM_GDN_VISITS], gdn_ssm[SabiConfig::NUM_GDN_VISITS];
    Slice df_k[SabiConfig::DF_LAYERS], df_v[SabiConfig::DF_LAYERS];
};

class SabiEngine {
public:
    static constexpr uint32_t MAX_SLOTS        = 64;
    static constexpr uint32_t KV_BLOCK_TOK     = 4096;
    static constexpr uint32_t NUM_KV_BLOCKS    = 64;     // Legacy baseline block count (64 x 4K = 262,144 tokens = 24.0 GiB lazy)
    static constexpr uint32_t MAX_KV_BLOCKS    = 128;    // Up to 128 x 4K = 524,288 elastic contiguous KV tokens (48.0 GiB lazy on 512 GiB M5 Ultra!)
    static constexpr uint32_t MAX_PREFIX_SLOTS = 2;
    static constexpr uint32_t PREFILL_CHUNK    = 2048;
    static constexpr uint32_t MAX_VERIFY_B     = 256;
    static constexpr uint32_t DF_RING          = 2048;
    static constexpr uint32_t DF_PF_WIN        = 512;

    SabiEngine() = default;
    ~SabiEngine() { shutdown(); }

    void shutdown() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch_); dp(p_zero_u4_); dp(p_embed_); dp(p_rms_norm_); dp(p_silu_pair_);
        dp(p_bf16_b1_); dp(p_bf16_gu_b1_); dp(p_bf16_mb_); dp(p_bf16_mb8_); dp(p_bf16_gu_mb_); dp(p_bf16_gu_mb8_); dp(p_bf16_mb_b16_); dp(p_bf16_gu_b16_);
        dp(p_bf16_tg4_db_m16_); dp(p_bf16_tg4_db_m32_);
        dp(p_bf16_nax_); dp(p_bf16_nax_64x128_); dp(p_bf16_nax_64x64_); dp(p_bf16_nax_128x64_); dp(p_bf16_nax_128x32_); dp(p_bf16_nax_64x32_); dp(p_bf16_nax_96x64_); dp(p_bf16_dir_sk_m8_n16_); dp(p_bf16_dir_sk_m8_n32_);
        dp(p_bf16_swiz_128x128_); dp(p_bf16_swiz_64x128_);
        dp(p_bf16_gu_dir_m96_); dp(p_bf16_gu_dir_m128_);
        dp(p_bf16_gu_swiz_64x64_); dp(p_bf16_gu_swiz_128x64_);
        dp(p_bf16_nax_m32_); dp(p_bf16_nax_m16_); dp(p_bf16_nax_m8_);
        dp(p_bf16_nax_m16_n32_); dp(p_bf16_nax_m32_n32_);
        dp(p_bf16_dir_sk_m16_n32_); dp(p_bf16_dir_sk_m32_n32_); dp(p_bf16_dir_sk_m64_n32_); dp(p_bf16_dir_sk_m64_n64_);
        dp(p_bf16_dir_sk_m16_n64_); dp(p_bf16_dir_sk_m32_n64_);
        dp(p_bf16_db_m8_); dp(p_bf16_db_m16_); dp(p_bf16_db_m32_);
        dp(p_bf16_db_sk_m8_); dp(p_bf16_db_sk_m16_); dp(p_bf16_db_sk_m32_);
        dp(p_bf16_tg_m16_); dp(p_bf16_tg_m16_sk_); dp(p_bf16_tg_m32_); dp(p_bf16_tg_m32_sk_);
        dp(p_bf16_sk_reduce_); dp(p_sk_reduce_gu_silu_);
        dp(p_bf16_tg_gu_m16_); dp(p_bf16_tg_gu_m32_);
        dp(p_bf16_tg_db_m16_r9_); dp(p_bf16_tg_db_m32_r9_); dp(p_bf16_tg_db_sk_m16_r9_); dp(p_bf16_tg_db_sk_m32_r9_);
        dp(p_bf16_tg_bk128_m16_); dp(p_bf16_tg_bk128_m32_); dp(p_bf16_tg_gu_db_m16_); dp(p_bf16_tg_gu_db_m32_);
        dp(p_q8_mb_); dp(p_q8_gu_mb_);
        dp(p_q4_mb_); dp(p_q4_gu_mb_); dp(p_q4_nax_m8_); dp(p_q4_nax_m16_); dp(p_q4_nax_m32_);
        dp(p_q4_bn32_m8_); dp(p_q4_bn32_m16_); dp(p_q4_bn32_m32_); dp(p_q4_bn32_m64_);
        dp(p_q4_bn32_sk_m8_); dp(p_q4_bn32_sk_m16_); dp(p_q4_bn32_sk_m32_); dp(p_q4_bn32_sk_m64_);
        dp(p_q4_3tg_r9_); dp(p_q4_gu_3tg_r9_);
        dp(p_argmax1_); dp(p_argmax2_); dp(p_topk_s1_); dp(p_topk_s2_); dp(p_topk16_1_); dp(p_topk16_2_);
        dp(p_gdn_conv_); dp(p_gdn_conv_pf_); dp(p_gdn_gb_); dp(p_gdn_rec_); dp(p_gdn_rec_4dv_); dp(p_gdn_wy1_); dp(p_gdn_wy2_); dp(p_gdn_norm_gate_);
        dp(p_gdn_save_x_); dp(p_gdn_conv_commit_);
        dp(p_fa_prep_); dp(p_fa_dec_); dp(p_fa_dec_skv_); dp(p_fa_prep_tree_); dp(p_fa_dec_tree_); dp(p_fa_prefill_); dp(p_fa_prefill_bk128_); dp(p_fa_prefill_bk128_r10_); dp(p_fa_prefill_gqa30_); dp(p_fa_prefill_skv_); dp(p_fa_prefill_skv_red_);
        dp(p_lr_keynorm_); dp(p_lr_q1_); dp(p_lr_route_);
        dp(p_df_concat5_); dp(p_df_concat5_gather_); dp(p_df_conv_prep_); dp(p_df_conv_fin_);
        dp(p_df_qk_prep_); dp(p_df_v_ring_); dp(p_df_k_scatter_); dp(p_df_v_scatter_); dp(p_df_sdpa_);
        dp(p_df_qk_batch_); dp(p_df_sdpa_batch_); dp(p_df_sdpa_r4_); dp(p_df_sdpa_batch_r4_); dp(p_df_gather_pred_);
        p_arena_.reset();
        w_arena_.reset();
        kv_arena_.reset();
        s_arena_.reset();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 262144, uint32_t num_slots = MAX_SLOTS) {
        mm_set_qos_interactive();
        auto t0 = std::chrono::steady_clock::now();
        max_ctx_ = max_ctx;
        num_slots_ = std::min(num_slots, MAX_SLOTS);

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;

        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        is_ultra_ = (std::strstr(di.device_name, "Ultra") != nullptr);
        fprintf(stderr, "[sabi] Device: %s (%.1f GiB RAM, Metal4=%u, is_ultra=%d)\n",
                di.device_name, (double)di.memory_size / (1024.0 * 1024.0 * 1024.0), di.supports_metal4, is_ultra_ ? 1 : 0);

        // Move 37 R9: 4-Thread Parallel PSO Compilation Overlapped with weights_.load() + Pruned Dead PSOs!
        p_first_touch_ = mm_pipeline_create(ctx_, "first_touch_stripe");
        if (!p_first_touch_) { fprintf(stderr, "[sabi] FAILED pipeline: first_touch_stripe\n"); return false; }

        struct PsoSpec { MMPipeline** slot; const char* name; };
        std::vector<PsoSpec> pso_list = {
            {&p_zero_u4_, "zero_buf_u4"},
            {&p_embed_, "embed_gather_bf16"},
            {&p_rms_norm_, "rms_norm_bf16"},
            {&p_silu_pair_, "silu_pair_bf16"},
            {&p_bf16_b1_, "gemv_bf16_b1"},
            {&p_bf16_gu_b1_, "gemv_bf16_gu_silu_b1"},
            {&p_bf16_mb_, "gemv_bf16_mb"},
            {&p_bf16_gu_mb_, "gemv_bf16_gu_silu_mb"},
            {&p_bf16_gu_mb8_, "gemv_bf16_gu_silu_mb8"},
            {&p_bf16_nax_, "gemm_bf16_nax"},
            {&p_bf16_nax_64x64_, "gemm_bf16_nax_64x64"},
            {&p_bf16_nax_96x64_, "gemm_bf16_nax_96x64"},
            {&p_bf16_nax_128x64_, "gemm_bf16_nax_128x64"},
            {&p_bf16_nax_128x32_, "gemm_bf16_nax_128x32"},
            {&p_bf16_nax_64x32_, "gemm_bf16_nax_64x32"},
            {&p_bf16_swiz_128x128_, "gemm_bf16_nax_swiz_128x128"},
            {&p_bf16_swiz_64x128_, "gemm_bf16_nax_swiz_64x128"},
            {&p_bf16_dir_sk_m8_n16_, "gemm_bf16_dir_sk_m8_n16"},
            {&p_bf16_dir_sk_m64_n64_, "gemm_bf16_dir_sk_m64_n64"},
            {&p_bf16_gu_dir_m96_, "gemm_bf16_gu_silu_dir_m96_n64"},
            {&p_bf16_gu_dir_m128_, "gemm_bf16_gu_silu_dir_m128_n64"},
            {&p_bf16_gu_swiz_64x64_, "gemm_bf16_gu_silu_dir_swiz_64x64"},
            {&p_bf16_gu_swiz_128x64_, "gemm_bf16_gu_silu_dir_swiz_128x64"},
            {&p_bf16_nax_m8_, "gemm_bf16_nax_m8"},
            {&p_bf16_sk_reduce_, "gemm_bf16_sk_reduce"},
            {&p_sk_reduce_gu_silu_, "gemm_sk_reduce_gu_silu"},
            {&p_bf16_tg_db_m16_r9_, "gemm_bf16_tg_db_m16_r9"},
            {&p_bf16_tg_db_m32_r9_, "gemm_bf16_tg_db_m32_r9"},
            {&p_bf16_tg_db_sk_m16_r9_, "gemm_bf16_tg_db_sk_m16_r9"},
            {&p_bf16_tg_db_sk_m32_r9_, "gemm_bf16_tg_db_sk_m32_r9"},
            {&p_q4_mb_, "gemv_q4_mb"},
            {&p_q4_gu_mb_, "gemv_q4_gate_up_silu_mb"},
            {&p_q4_bn32_m8_, "gemm_q4_bn32_bk128_m8"},
            {&p_q4_bn32_m16_, "gemm_q4_bn32_bk128_m16"},
            {&p_q4_bn32_m32_, "gemm_q4_bn32_bk128_m32"},
            {&p_q4_bn32_m64_, "gemm_q4_bn32_bk128_m64"},
            {&p_q4_bn32_sk_m8_, "gemm_q4_bn32_bk128_sk_m8"},
            {&p_q4_bn32_sk_m16_, "gemm_q4_bn32_bk128_sk_m16"},
            {&p_q4_bn32_sk_m32_, "gemm_q4_bn32_bk128_sk_m32"},
            {&p_q4_bn32_sk_m64_, "gemm_q4_bn32_bk128_sk_m64"},
            {&p_q4_3tg_r9_, "gemm_q4_3tg_r9"},
            {&p_q4_gu_3tg_r9_, "gemm_q4_gu_3tg_r9"},
            {&p_argmax1_, "argmax_f32_stage1"},
            {&p_argmax2_, "argmax_f32_stage2"},
            {&p_topk_s1_, "topk_f32_stage1"},
            {&p_topk_s2_, "topk_f32_stage2"},
            {&p_topk16_1_, "topk16_f32_stage1"},
            {&p_topk16_2_, "topk16_f32_stage2"},
            {&p_gdn_conv_, "gdn_conv_silu_qk_norm"},
            {&p_gdn_conv_pf_, "gdn_conv_silu_qk_norm_prefill"},
            {&p_gdn_gb_, "gdn_precompute_gb"},
            {&p_gdn_rec_, "gdn_recurrence_f32"},
            {&p_gdn_rec_4dv_, "gdn_recurrence_f32_4dv"},
            {&p_gdn_wy1_, "gdn_wy_stage1_c32"},
            {&p_gdn_wy2_, "gdn_wy_stage2_c32"},
            {&p_gdn_norm_gate_, "gdn_norm_gate"},
            {&p_gdn_conv_commit_, "gdn_conv_commit_prefix"},
            {&p_fa_prep_, "fa_qkv_norm_rope_kv_write"},
            {&p_fa_dec_, "fa_gqa_decode_sdpa_gate"},
            {&p_fa_dec_skv_, "fa_gqa_decode_splitkv"},
            {&p_fa_prep_tree_, "fa_qkv_norm_rope_kv_write_tree"},
            {&p_fa_dec_tree_, "fa_gqa_decode_sdpa_gate_tree"},
            {&p_fa_prefill_, "fa_gqa_prefill_nax_gate"},
            {&p_fa_prefill_bk128_, "fa_gqa_prefill_nax_bk128_8sg"},
            {&p_fa_prefill_bk128_r10_, "fa_gqa_prefill_nax_bk128_8sg_r10"},
            {&p_fa_prefill_gqa30_, "fa_gqa_prefill_nax_gqa30_bk64_2b"},
            {&p_fa_prefill_skv_, "fa_gqa_prefill_splitkv_nax"},
            {&p_fa_prefill_skv_red_, "fa_gqa_prefill_splitkv_reduce_gate"},
            {&p_lr_keynorm_, "loopres_store_and_keynorm"},
            {&p_lr_q1_, "loopres_query_stage1"},
            {&p_lr_route_, "loopres_route_attn"},
            {&p_df_concat5_, "dflash_concat5_bf16"},
            {&p_df_concat5_gather_, "dflash_concat5_gather_bf16"},
            {&p_df_conv_prep_, "dflash2_conv_prepare"},
            {&p_df_conv_fin_, "dflash2_conv_finish_add_norm"},
            {&p_df_qk_prep_, "dflash2_qk_norm_rope"},
            {&p_df_v_ring_, "dflash2_v_write_ring"},
            {&p_df_k_scatter_, "dflash2_k_norm_rope_scatter"},
            {&p_df_v_scatter_, "dflash2_v_write_ring_scatter"},
            {&p_df_qk_batch_, "dflash2_qk_norm_rope_batch"},
            {&p_df_sdpa_r4_, "dflash2_noncausal_sdpa_r4"},
            {&p_df_sdpa_batch_r4_, "dflash2_noncausal_sdpa_batch_r4"},
            {&p_df_gather_pred_, "dflash2_gather_pred_rows"},
        };
        if (!is_ultra_) pso_list.push_back({&p_bf16_mb8_, "gemv_bf16_mb8"});

        std::atomic<size_t> pso_idx{0};
        std::atomic<bool> pso_ok{true};
        std::thread pso_thr[4];
        for (int ti = 0; ti < 4; ++ti) {
            pso_thr[ti] = std::thread([&]() {
                while (true) {
                    size_t i = pso_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= pso_list.size()) break;
                    MMPipeline* p = mm_pipeline_create(ctx_, pso_list[i].name);
                    if (!p) {
                        fprintf(stderr, "[sabi] FAILED pipeline: %s\n", pso_list[i].name);
                        pso_ok.store(false, std::memory_order_relaxed);
                    }
                    *pso_list[i].slot = p;
                }
            });
        }
        at_ = mm_argtable_create(ctx_, 16);

        // Build virtual layer index maps (72 GDN visits + 24 FA visits)
        build_visit_maps();

        // Weight arena (exact 52.5 GiB hint -> avoids empty tail slab & keeps DFlash2 inside slab 0!)
        const bool has_dflash = !dflash_dir.empty();
        size_t w_hint = has_dflash ? ((52ull << 30) + (512ull << 20)) : (51ull << 30);
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, w_hint, false, false);

        // Move 37 R9 Parallel Boot Pipeline:
        // Overlap kv_arena_ + s_arena_ + p_arena_ allocation & Metal 4 residency commit (~1.96s)
        // with base weights parallel POSIX pread (~2.8s) -> 100% hides 32-slot residency commit!
        double rt_overlap_s = 0.0;
        auto alloc_and_commit_runtime = [&]() {
            auto tr0 = std::chrono::steady_clock::now();
            // Elastic Contiguous Global KV Pool (4K-token blocks, lazy-faulted -> 0 GiB cold RSS at boot!):
            //   - 384 MiB per 4K block across 24 virtual FA visits (K+V, 4 KV heads, HD=256, BF16)
            //   - At max_ctx=262,144 on 512 GiB M5 Ultra: 128 x 4K = 524,288 tokens (48.0 GiB lazy) ->
            //     full 256K request + 63 concurrent short slots (or 2x simultaneous 256K!) with 0 MB swap!
            //   - On <=128 GiB Macs, auto-trims pool to 64 blocks (24.0 GiB lazy) before trimming slots.
            uint32_t min_ctx_blocks = std::clamp((max_ctx_ + KV_BLOCK_TOK - 1u) / KV_BLOCK_TOK, 1u, MAX_KV_BLOCKS);
            uint32_t want_blocks = (max_ctx_ <= 32768u) ? NUM_KV_BLOCKS : std::min(MAX_KV_BLOCKS, std::max(NUM_KV_BLOCKS, min_ctx_blocks * 2u));
            if (const char* ekv = std::getenv("SABI_KV_POOL_TOK")) {
                uint32_t req_tok = (uint32_t)std::strtoul(ekv, nullptr, 10);
                if (req_tok >= KV_BLOCK_TOK) {
                    want_blocks = std::clamp((req_tok + KV_BLOCK_TOK - 1u) / KV_BLOCK_TOK, min_ctx_blocks, MAX_KV_BLOCKS);
                }
            }
            const size_t fa_bytes_per_block = (size_t)SabiConfig::NUM_FA_VISITS * 2ull * SabiConfig::FA_KV_HEADS * KV_BLOCK_TOK * SabiConfig::FA_HEAD_DIM * 2ull;
            const size_t gdn_per_slot = (size_t)SabiConfig::NUM_GDN_VISITS * 2ull * ((size_t)SabiConfig::GDN_V_HEADS * 128u * 128u * 4ull + 3ull * SabiConfig::GDN_CONV_DIM * 2ull);
            const size_t df_kv_per_slot = has_dflash ? ((size_t)SabiConfig::DF_LAYERS * 2ull * DF_RING * SabiConfig::DF_KV_HEADS * SabiConfig::DF_HEAD_DIM * 2ull) : 0ull;
            const size_t state_per_slot = gdn_per_slot + df_kv_per_slot;
            const size_t w_slabs = std::max(w_arena_->total_slab_bytes(), w_hint);
            const size_t s_overhead_est = (3200ull << 20);
            if (di.max_recommended_working_set_size > 0 && state_per_slot > 0) {
                size_t safe_ws = (size_t)((double)di.max_recommended_working_set_size * 0.92);
                size_t base_fixed = w_slabs + s_overhead_est + (512ull << 20);
                // Preserve headroom for >=8 slots before keeping 2x KV pool blocks on smaller Macs
                size_t min_slots_reserve = (size_t)std::min(num_slots_, 8u) * state_per_slot;
                if (want_blocks > min_ctx_blocks && base_fixed + (size_t)want_blocks * fa_bytes_per_block + min_slots_reserve > safe_ws) {
                    size_t avail_fa = (safe_ws > base_fixed + min_slots_reserve) ? (safe_ws - base_fixed - min_slots_reserve) : 0ull;
                    uint32_t fit_blocks = (uint32_t)(avail_fa / fa_bytes_per_block);
                    want_blocks = std::clamp(fit_blocks, min_ctx_blocks, want_blocks);
                }
                size_t fixed = base_fixed + (size_t)want_blocks * fa_bytes_per_block;
                uint32_t max_safe = (safe_ws > fixed) ? (uint32_t)((safe_ws - fixed) / state_per_slot) : 1u;
                if (max_safe < 1u) max_safe = 1u;
                if (num_slots_ > max_safe) {
                    fprintf(stderr, "[sabi] Auto-capped slots %u -> %u to stay within 92%% of %.2f GiB Metal working set (elastic_kv=%uK)\n",
                            num_slots_, max_safe,
                            (double)di.max_recommended_working_set_size / (1024.0 * 1024.0 * 1024.0), (want_blocks * KV_BLOCK_TOK) >> 10);
                    num_slots_ = max_safe;
                }
            }
            num_kv_blocks_ = want_blocks;
            total_kv_tok_ = num_kv_blocks_ * KV_BLOCK_TOK;
            if (max_ctx_ > total_kv_tok_) max_ctx_ = total_kv_tok_;
            const size_t fa_pool_bytes = (size_t)num_kv_blocks_ * fa_bytes_per_block;

            bool eager_gdn = false;
            if (const char* eg = std::getenv("SABI_EAGER_GDN")) eager_gdn = (std::atoi(eg) != 0);
            eager_gdn_ = (is_ultra_ && eager_gdn);

            size_t gdn_bytes = gdn_per_slot * num_slots_;
            size_t df_kv_bytes = df_kv_per_slot * num_slots_;
            size_t kv_hint = fa_pool_bytes + (eager_gdn_ ? 0ull : (gdn_bytes + df_kv_bytes)) + (128ull << 20);
            prefill_chunk_ = is_ultra_ ? 2560u : PREFILL_CHUNK;
            if (const char* epc = std::getenv("SABI_PREFILL_CHUNK")) {
                uint32_t v = (uint32_t)std::atoi(epc);
                if (v >= 1024u && v <= 4608u && (v & 127u) == 0u) prefill_chunk_ = v;
            }
            ver_b_cap_ = std::min(MAX_VERIFY_B, std::max(32u, num_slots_ * 8u));
            size_t s_base_hint = (size_t)prefill_chunk_ * (900ull << 10) + (size_t)ver_b_cap_ * (6ull << 20) + (256ull << 20);
            size_t s_hint  = s_base_hint + (eager_gdn_ ? (gdn_bytes + df_kv_bytes + (256ull << 20)) : 0ull);
            kv_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, kv_hint, false, false);
            s_arena_  = std::make_unique<MetalArena>(ctx_, is_ultra_ ? (4ull << 30) : (2ull << 30), s_hint, false, false);
            alloc_runtime_buffers(has_dflash);
            // Default elastic KV layout (slot 0 gets full max_ctx for CLI/tests; http_server & c_api reassign dynamically!)
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                slot_kv_base_[s] = (s == 0u) ? 0u : std::min(s * KV_BLOCK_TOK, total_kv_tok_ - KV_BLOCK_TOK);
                slot_kv_cap_[s]  = (s == 0u) ? std::min(max_ctx_, total_kv_tok_) : KV_BLOCK_TOK;
            }
            kv_arena_->commit_lazy();
            s_arena_->commit_and_first_touch(p_first_touch_);
            ensure_prefix_pool(has_dflash);
            rt_overlap_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
        };

        bool w_ok = weights_.load(model_dir, dflash_dir, *w_arena_, is_ultra_ ? p_first_touch_ : nullptr,
                                  alloc_and_commit_runtime);
        auto t_w = std::chrono::steady_clock::now();
        for (int ti = 0; ti < 4; ++ti) pso_thr[ti].join();
        auto t_pso = std::chrono::steady_clock::now();
        if (!w_ok || !pso_ok.load()) return false;

        for (uint32_t s = 0; s < MAX_SLOTS; ++s) reset_martingale_priors((int)s);
        fprintf(stderr, "[sabi] Init phases: weights+rt_overlap=%.2fs (rt_bg=%.2fs) pso_wait=%.2fs chunk=%u\n",
                std::chrono::duration<double>(t_w - t0).count(), rt_overlap_s,
                std::chrono::duration<double>(t_pso - t_w).count(), prefill_chunk_);

        if (is_ultra_) {
            t_df_ema_ = 3.6;
            t_ver_1_ema_ = 86.0;
            t_ver_2_ema_ = 91.0;
            t_ver_4_ema_ = 99.5;
            t_ver_8_ema_ = 114.2;
        }

        if (const char* et = std::getenv("SABI_DFLASH_TAU")) dflash_tau_ = std::strtof(et, nullptr);
        if (const char* ep = std::getenv("SABI_DF_TAP_PASS")) df_tap_pass_ = std::atoi(ep);
        if (const char* ed = std::getenv("SABI_NO_DFLASH")) if (std::atoi(ed) != 0) dflash_enabled_ = false;
        if (const char* edm = std::getenv("SABI_DFLASH_MAX_CTX")) {
            uint32_t v = (uint32_t)std::strtoul(edm, nullptr, 10);
            if (v >= 2048u) dflash_max_ctx_ = v;
        }
        if (const char* en = std::getenv("SABI_NAX_M8")) use_nax_m8_ = (std::atoi(en) != 0);
        if (const char* eb = std::getenv("SABI_MAX_TREE_BR")) max_tree_br_ = (uint32_t)std::max(1, std::min(4, std::atoi(eb)));
        if (const char* ng = std::getenv("SABI_NGRAM")) use_ngram_ = (std::atoi(ng) != 0);
        if (const char* fm = std::getenv("SABI_FA_PF_MODE")) fa_pf_mode_ = std::atoi(fm);
        if (const char* bs4 = std::getenv("SABI_DF_C64_BS4")) df_c64_bs4_ = (std::atoi(bs4) != 0);
        if (const char* tm = std::getenv("SABI_GPU_TOPK_MODE")) {
            if (std::strcmp(tm, "off") == 0 || std::strcmp(tm, "0") == 0) gpu_topk_mode_ = 0;
            else if (std::strcmp(tm, "all") == 0 || std::strcmp(tm, "2") == 0) gpu_topk_mode_ = 2;
            else gpu_topk_mode_ = 1;
        }

        auto t1 = std::chrono::steady_clock::now();
        size_t total_slabs = w_arena_->total_slab_bytes() + kv_arena_->total_slab_bytes() + s_arena_->total_slab_bytes();
        fprintf(stderr, "[sabi] Ready in %.2fs (weights=%.2f GiB, runtime=%.2f GiB, residency=%.2f/%.2f GiB, dflash2=%s, tau=%.2f, tap_pass=%d, max_ctx=%u, kv_pool=%uK, prefix_cap=%u, slots=%u)\n",
                std::chrono::duration<double>(t1 - t0).count(),
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)s_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)total_slabs / (1024.0 * 1024.0 * 1024.0),
                (double)di.max_recommended_working_set_size / (1024.0 * 1024.0 * 1024.0),
                dflash_enabled() ? "ON" : "OFF", dflash_tau_, df_tap_pass_, max_ctx_, total_kv_tok_ >> 10, prefix_cap_, num_slots_);
        return true;
    }

    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t dflash_max_ctx() const { return dflash_max_ctx_; }
    uint32_t num_kv_blocks() const { return num_kv_blocks_; }
    uint32_t total_kv_tok() const { return total_kv_tok_; }
    uint32_t slot_max_ctx(int slot) const {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return max_ctx_;
        return std::min(max_ctx_, slot_kv_cap_[slot]);
    }
    void set_slot_kv(int slot, uint32_t base_tok, uint32_t cap_tok, bool invalidate_live = false) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        if (invalidate_live || slot_kv_base_[slot] != base_tok) {
            slot_live_tokens_[slot].clear();
            slot_seq_len_[slot] = 0;
        }
        slot_kv_base_[slot] = base_tok;
        slot_kv_cap_[slot]  = cap_tok;
    }
    // Zero-copy in-place capacity extension when trailing elastic KV blocks are free
    void extend_slot_kv_inplace(int slot, uint32_t new_cap_tok) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        if (new_cap_tok > slot_kv_cap_[slot]) slot_kv_cap_[slot] = new_cap_tok;
    }
    // Fast GPU-DMA relocation of live FA KV rows [0..seq_len) into a larger non-overlapping contiguous run
    void relocate_slot_kv(int slot, uint32_t new_base_tok, uint32_t new_cap_tok) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        flush_slot_pending(slot);
        uint32_t old_base = slot_kv_base_[slot];
        uint32_t L = slot_seq_len_[slot];
        if (L > 0u && new_base_tok != old_base) {
            size_t head_bytes = (size_t)L * SabiConfig::FA_HEAD_DIM * 2;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
                for (uint32_t h = 0; h < SabiConfig::FA_KV_HEADS; ++h) {
                    size_t src_off = ((size_t)h * total_kv_tok_ + (size_t)old_base) * SabiConfig::FA_HEAD_DIM * 2;
                    size_t dst_off = ((size_t)h * total_kv_tok_ + (size_t)new_base_tok) * SabiConfig::FA_HEAD_DIM * 2;
                    mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + src_off,
                                    fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, head_bytes);
                    mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + src_off,
                                    fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, head_bytes);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        slot_kv_base_[slot] = new_base_tok;
        slot_kv_cap_[slot]  = new_cap_tok;
    }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t prefill_chunk() const { return prefill_chunk_; }
    uint32_t seq_len(int slot) const { return slot_seq_len_[slot]; }
    bool dflash_enabled() const { return dflash_enabled_ && weights_.dflash.loaded; }
    void set_dflash_enabled(bool e) { dflash_enabled_ = e; }
    const DFlashStats& dflash_stats() const { return df_stats_; }
    const float* last_logits(uint32_t row = 0) const {
        return static_cast<const float*>(s_logits_.cpu_ptr) + (uint64_t)row * SabiConfig::VOCAB_SIZE;
    }

    void reset_slot(int slot) {
        slot_seq_len_[slot] = 0;
        slot_df_len_[slot] = 0;
        slot_df_start_[slot] = 0;
        pending_df_cnt_[slot] = 0;
        pending_gdn_commit_[slot] = 0;
        pending_gdn_row_off_[slot] = 0;
        pending_fa_blit_cnt_[slot] = 0;
        pending_prefix_restore_[slot] = nullptr;
        pending_prefix_skip_fa_[slot] = false;
        gdn_cur_buf_[slot] = 0;
        slot_tokens_[slot].clear();
        slot_live_tokens_[slot].clear();
        slot_history_[slot].clear();
        ngram_cooldown_[slot] = 0u;
        ngram_streak_[slot] = 0u;
        // Move 37 R8: Defer 220.4 MiB 72-visit GDN zeroing to GPU zero_buf_u4 (~0.23 ms vs ~15 ms CPU memset!)
        // and skip completely on warm prefix-cache hits!
        pending_gdn_zero_[slot] = true;
    }

    // Exact stochastic sampling + Leviathan/Chen helpers
    static inline uint64_t xorshift64(uint64_t& state) {
        uint64_t x = state ? state : 0x9E3779B97F4A7C15ull;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        return state = x;
    }
    static inline float rand_u01(uint64_t& state) {
        return (float)((xorshift64(state) >> 11) * (1.0 / 9007199254740992.0));
    }
    static inline void ensure_worker_qos() {
        thread_local bool pinned = false;
        if (!pinned) { mm_set_qos_interactive(); pinned = true; }
    }
    static inline void neon_score_topk16(
        const uint16_t* p_row, const uint16_t* g_row,
        const uint16_t* succ_cb, const float* tk_v, const int32_t* tk_i,
        std::pair<double, int32_t> out_sorted[SabiConfig::DF_SEL_TOPK]
    ) {
        constexpr uint32_t RANK = SabiConfig::DF_SEL_RANK; // 256
        constexpr uint32_t TOPK = SabiConfig::DF_SEL_TOPK; // 16
        alignas(16) float q_vec[RANK];
#if defined(__aarch64__)
        for (uint32_t r = 0; r < RANK; r += 4u) {
            float32x4_t pv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p_row + r), 16));
            float32x4_t gv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(g_row + r), 16));
            vst1q_f32(q_vec + r, vmulq_f32(pv, gv));
        }
        for (uint32_t c = 0; c < TOPK; ++c) {
            int32_t cid = tk_i[c];
            const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (uint32_t r = 0; r < RANK; r += 16u) {
                a0 = vfmaq_f32(a0, vld1q_f32(q_vec + r +  0u), vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_row + r +  0u), 16)));
                a1 = vfmaq_f32(a1, vld1q_f32(q_vec + r +  4u), vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_row + r +  4u), 16)));
                a2 = vfmaq_f32(a2, vld1q_f32(q_vec + r +  8u), vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_row + r +  8u), 16)));
                a3 = vfmaq_f32(a3, vld1q_f32(q_vec + r + 12u), vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(s_row + r + 12u), 16)));
            }
            float dv = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            out_sorted[c] = {(double)tk_v[c] + (double)dv, cid};
        }
#else
        for (uint32_t r = 0; r < RANK; ++r) q_vec[r] = bf16_to_f32(p_row[r]) * bf16_to_f32(g_row[r]);
        for (uint32_t c = 0; c < TOPK; ++c) {
            int32_t cid = tk_i[c];
            const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
            float dv = 0.0f;
            for (uint32_t r = 0; r < RANK; ++r) dv += q_vec[r] * bf16_to_f32(s_row[r]);
            out_sorted[c] = {(double)tk_v[c] + (double)dv, cid};
        }
#endif
        std::sort(out_sorted, out_sorted + TOPK, [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    struct FilteredDist { std::vector<std::pair<int32_t, float>> items; };
    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p, int32_t known_argmax = -1) {
        FilteredDist d;
        float max_l = -INFINITY;
        if (known_argmax >= 0 && (uint32_t)known_argmax < V) {
            max_l = logits[known_argmax];
        } else {
#if defined(__aarch64__)
            float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0, m2 = m0, m3 = m0;
            uint32_t i = 0;
            for (; i + 16u <= V; i += 16u) {
                m0 = vmaxq_f32(m0, vld1q_f32(logits + i +  0u));
                m1 = vmaxq_f32(m1, vld1q_f32(logits + i +  4u));
                m2 = vmaxq_f32(m2, vld1q_f32(logits + i +  8u));
                m3 = vmaxq_f32(m3, vld1q_f32(logits + i + 12u));
            }
            max_l = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            for (; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
#else
            for (uint32_t i = 0; i < V; ++i) if (logits[i] > max_l) max_l = logits[i];
#endif
        }
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        float thresh = max_l - 18.0f * std::max(temp, 1e-5f);
        d.items.reserve(256);
#if defined(__aarch64__)
        float32x4_t vth = vdupq_n_f32(thresh);
        uint32_t i = 0;
        for (; i + 16u <= V; i += 16u) {
            uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + i +  0u), vth);
            uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + i +  4u), vth);
            uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + i +  8u), vth);
            uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + i + 12u), vth);
            uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
            if (vmaxvq_u32(any)) {
                for (uint32_t j = i; j < i + 16u; ++j) {
                    if (logits[j] >= thresh) d.items.emplace_back((int32_t)j, std::exp((logits[j] - max_l) * inv_t));
                }
            }
        }
        for (; i < V; ++i) {
            if (logits[i] >= thresh) d.items.emplace_back((int32_t)i, std::exp((logits[i] - max_l) * inv_t));
        }
#else
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= thresh) d.items.emplace_back((int32_t)i, std::exp((logits[i] - max_l) * inv_t));
        }
#endif
        std::sort(d.items.begin(), d.items.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        if (top_k > 0 && (size_t)top_k < d.items.size()) d.items.resize((size_t)top_k);
        if (top_p > 0.0f && top_p < 1.0f && d.items.size() > 1) {
            double norm = 0.0; for (const auto& kv : d.items) norm += kv.second;
            double cum = 0.0; size_t keep = 1;
            for (size_t i = 0; i < d.items.size(); ++i) {
                cum += d.items[i].second / norm; keep = i + 1;
                if (cum >= (double)top_p) break;
            }
            d.items.resize(keep);
        }
        double z = 0.0; for (const auto& kv : d.items) z += kv.second;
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
        float u = rand_u01(rng), c = 0.0f;
        for (const auto& kv : d.items) { c += kv.second; if (u <= c) return kv.first; }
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
        float u = rand_u01(rng) * (float)z, c = 0.0f;
        for (const auto& kv : res) { c += kv.second; if (u <= c) return kv.first; }
        return res.back().first;
    }

    FilteredDist build_filtered_dist_from_topk(uint32_t row, uint32_t stride_k, uint32_t use_k, float temp, float top_p) const {
        FilteredDist d;
        const float*   tv = static_cast<const float*>(s_topk_out_val_.cpu_ptr) + (uint64_t)row * stride_k;
        const int32_t* ti = static_cast<const int32_t*>(s_topk_out_id_.cpu_ptr) + (uint64_t)row * stride_k;
        uint32_t K = std::min(use_k, stride_k);
        if (K == 0u) return d;
        float max_v = tv[0];
        float inv_t = 1.0f / std::max(temp, 1e-5f);
        d.items.reserve(K);
        double sum = 0.0;
        for (uint32_t i = 0u; i < K; ++i) {
            float w = std::exp((tv[i] - max_v) * inv_t);
            d.items.emplace_back(ti[i], w);
            sum += w;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
        for (auto& kv : d.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 0.9999f && d.items.size() > 1u) {
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < d.items.size(); ++keep) {
                cum += d.items[keep].second;
                if (cum >= (double)top_p) { ++keep; break; }
            }
            if (keep < 1) keep = 1;
            d.items.resize(keep);
            double ren = 0.0;
            for (const auto& kv : d.items) ren += kv.second;
            float ri = (ren > 0.0) ? (float)(1.0 / ren) : 1.0f;
            for (auto& kv : d.items) kv.second *= ri;
        }
        return d;
    }

    // Move 37 R9: Longest-Suffix-Match (5..16-gram) Prompt/History Lookup Hybrid with match_len output
    // (enables Edit-Boundary >=10-gram Cooldown-Bypass & aggressive K=15->31->63->127 escalation!)
    static uint32_t find_ngram_draft(const std::vector<int32_t>& hist, int32_t* out, uint32_t max_k, uint32_t min_ng = 6u, uint32_t* match_len_out = nullptr) {
        if (match_len_out) *match_len_out = 0u;
        size_t n = hist.size();
        if (n < 16 || max_k < 6u) return 0u;
        size_t lo_bound = (n > 12288) ? (n - 12288) : 0;
        const int32_t* h = hist.data();
        int32_t last0 = h[n - 1];
        int32_t last1 = h[n - 2];
        int32_t last2 = h[n - 3];
        size_t best_match = 0;
        size_t best_end   = 0;
        // Scan from most recent to oldest so ties prefer the most recent occurrence
        for (size_t e = n - 7; e > lo_bound + 4; --e) {
            if (h[e - 1] != last0 || h[e - 2] != last1 || h[e - 3] != last2) continue;
            size_t max_len = std::min<size_t>(16u, e - lo_bound);
            size_t m = 3;
            while (m < max_len && h[e - 1 - m] == h[n - 1 - m]) ++m;
            if (m >= min_ng && m > best_match) {
                size_t avail = n - e;
                if (avail >= 6u) {
                    best_match = m;
                    best_end   = e;
                    if (best_match == 16u) break;
                }
            }
        }
        if (best_match >= min_ng) {
            uint32_t k = (uint32_t)std::min<size_t>(n - best_end, max_k);
            if (k >= 6u) {
                for (uint32_t c = 0u; c < k; ++c) out[c] = h[best_end + c];
                if (match_len_out) *match_len_out = (uint32_t)best_match;
                return k;
            }
        }
        return 0u;
    }

    // Move 37 R10: Zero-Copy Live-Slot Selector (prefers exact full live-state OR longest FA KV sub-prefix reuse!)
    uint32_t pick_best_slot(const std::vector<uint32_t>& free_slots, const std::vector<int32_t>& prompt) const {
        if (free_slots.empty()) return 0u;
        uint32_t N = (uint32_t)prompt.size();
        if (N < 128u) return free_slots.front();
        uint32_t best_sid = free_slots.front();
        uint32_t best_score = 0u;
        for (uint32_t sid : free_slots) {
            if (sid >= num_slots_) continue;
            uint32_t sl = (uint32_t)slot_live_tokens_[sid].size();
            if (sl < 128u) continue;
            if (sl < N && sl == slot_seq_len_[sid] &&
                std::memcmp(slot_live_tokens_[sid].data(), prompt.data(), sl * sizeof(int32_t)) == 0) {
                uint32_t sc = sl + 1000000u;
                if (sc > best_score) { best_score = sc; best_sid = sid; }
                continue;
            }
            uint32_t lim = std::min(sl, N);
            if (lim >= 128u && std::memcmp(slot_live_tokens_[sid].data(), prompt.data(), 128u * sizeof(int32_t)) == 0) {
                uint32_t lcp = 128u;
                const int32_t* a = slot_live_tokens_[sid].data();
                const int32_t* b = prompt.data();
                while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
                if (lcp > best_score) { best_score = lcp; best_sid = sid; }
            }
        }
        return best_sid;
    }

    // ========================================================================
    // Single-Slot Forward Pass (Prefill, AR B=1, or Speculative Verify B=2..256)
    // ========================================================================
    uint64_t forward_single_slot_async(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h, bool verify_mode = false,
        uint32_t gpu_topk_K = 0u, const PrefixSlot* inline_restore = nullptr,
        bool skip_lm_head = false,
        uint32_t inline_df_off = 0u, uint32_t inline_df_cnt = 0u, uint32_t inline_df_pos = 0u,
        PrefixSlot* inline_save_snap = nullptr, bool inline_restore_skip_fa = false,
        uint32_t ring_idx = 0u, uint64_t wait_ticket = 0ull, uint32_t inline_snap_mid = 0u
    ) {
        uint64_t r_off = (uint64_t)(ring_idx & 3u) * prefill_chunk_;
        int32_t*  tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr) + r_off;
        int32_t*  sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr) + r_off;
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr) + r_off;
        std::memcpy(tk, tokens, B * sizeof(int32_t));
        for (uint32_t i = 0; i < B; ++i) { sl[i] = slot; ps[i] = start_pos + i; }

        if (wait_ticket > 0ull) mm_cmd_queue_wait_event(ctx_, wait_ticket);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (inline_restore) {
            encode_restore_prefix_snapshot(slot, *inline_restore, inline_restore_skip_fa);
            pending_gdn_zero_[slot] = false;
            mm_enc_blit_barrier(ctx_);
        } else if (pending_gdn_zero_[slot]) {
            encode_gdn_zero_slot(slot);
            pending_gdn_zero_[slot] = false;
            mm_enc_barrier(ctx_);
        }
        bool use_mid_snap = (inline_save_snap != nullptr && inline_snap_mid >= 64u && inline_snap_mid < B);
        encode_target_loopres(B, B, slot, start_pos, compute_all_logits, capture_dflash_h, verify_mode, false, 0ull, gpu_topk_K, nullptr, skip_lm_head, r_off,
                              use_mid_snap ? inline_save_snap : nullptr, use_mid_snap ? inline_snap_mid : 0u);
        if (inline_df_cnt > 0u && weights_.dflash.loaded) {
            mm_enc_barrier(ctx_);
            encode_dflash_ingest(slot, inline_df_off, inline_df_cnt, inline_df_pos);
        }
        if (inline_save_snap) {
            mm_enc_blit_barrier(ctx_);
            encode_save_prefix_snapshot_gpu(slot, *inline_save_snap, use_mid_snap);
        }
        mm_enc_end(ctx_);
        return mm_cmd_submit_event(ctx_);
    }

    int32_t forward_single_slot(
        int slot, const int32_t* tokens, uint32_t B, uint32_t start_pos,
        bool compute_all_logits, bool capture_dflash_h, bool verify_mode = false,
        uint32_t gpu_topk_K = 0u, const PrefixSlot* inline_restore = nullptr,
        bool skip_lm_head = false,
        uint32_t inline_df_off = 0u, uint32_t inline_df_cnt = 0u, uint32_t inline_df_pos = 0u,
        PrefixSlot* inline_save_snap = nullptr, bool inline_restore_skip_fa = false
    ) {
        uint64_t tkt = forward_single_slot_async(
            slot, tokens, B, start_pos, compute_all_logits, capture_dflash_h, verify_mode,
            gpu_topk_K, inline_restore, skip_lm_head, inline_df_off, inline_df_cnt, inline_df_pos,
            inline_save_snap, inline_restore_skip_fa, 0u, 0ull
        );
        mm_cmd_wait_event(ctx_, tkt);
        return skip_lm_head ? 0 : static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[compute_all_logits ? (B - 1u) : 0u];
    }

    // Multi-slot batched decode (B = 1..MAX_SLOTS, 1 token per active slot)
    void forward_batch_decode(const int32_t* slot_ids, const int32_t* tok_ids, uint32_t B, int32_t* out_argmax, uint32_t gpu_topk_K = 0u) {
        ensure_worker_qos();
        // Flush any deferred GDN commit or DFlash ingest before batched AR step!
        flush_all_pending();

        std::memcpy(s_tok_ids_.cpu_ptr, tok_ids, B * sizeof(int32_t));
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            sl[i] = slot_ids[i];
            ps[i] = slot_seq_len_[slot_ids[i]];
        }

        int single_slot_id = (B == 1u) ? slot_ids[0] : 0;
        uint32_t max_pos = 0u;
        for (uint32_t i = 0; i < B; ++i) max_pos = std::max(max_pos, slot_seq_len_[slot_ids[i]]);
        uint32_t single_pos = (B == 1u) ? slot_seq_len_[slot_ids[0]] : max_pos;
        uint32_t eff_topk = (gpu_topk_mode_ >= 1 && gpu_topk_K >= 1u && gpu_topk_K <= 64u) ? gpu_topk_K : 0u;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_target_loopres(B, 1u, single_slot_id, single_pos, true, false, false, false, 0u, eff_topk);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* res = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < B; ++i) {
            out_argmax[i] = res[i];
            slot_live_tokens_[slot_ids[i]].push_back(tok_ids[i]);
            slot_seq_len_[slot_ids[i]] += 1u;
        }
    }
    int gpu_topk_mode() const { return gpu_topk_mode_; }

    // Exact Prefix-Cached Prefill + DFlash2 Context Ingestion
    int32_t prefill_slot_cached(
        int slot, const std::vector<int32_t>& prompt, bool init_dflash,
        float temp, int32_t top_k, float top_p, uint64_t& rng,
        uint32_t* cached_out = nullptr, double* prefill_ms_out = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    ) {
        ensure_worker_qos();
        auto t0 = std::chrono::steady_clock::now();
        flush_all_pending();
        uint32_t N = (uint32_t)prompt.size();
        cal_alpha_ = 0.72; // fresh per-request calibration prior (no cross-request carry-over!)
        reset_martingale_priors(slot);
        uint32_t matched = 0;

        // Move 37 R9: Zero-Copy Live-Slot Reuse! If this free slot ALREADY holds an exact live GDN+FA prefix
        // of `prompt` (e.g. multi-turn follow-up!), reuse in-place with 0.00 ms GPU blit!
        bool live_reuse = false;
        if (slot_seq_len_[slot] >= 128u && slot_seq_len_[slot] < N &&
            slot_live_tokens_[slot].size() == slot_seq_len_[slot] &&
            std::memcmp(slot_live_tokens_[slot].data(), prompt.data(), slot_seq_len_[slot] * sizeof(int32_t)) == 0) {
            matched = slot_seq_len_[slot];
            live_reuse = true;
            pending_gdn_zero_[slot] = false;
            ngram_cooldown_[slot] = 0u;
            ngram_streak_[slot] = 0u;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
        }

        // Exact prefix or full-prompt match in GPU-resident PrefixSlot pool!
        PrefixSlot* best_snap = nullptr;
        bool exact_hit = false;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            auto& snap = prefix_pool_[pi];
            if (!snap.allocated || snap.len == 0) continue;
            if (snap.len == N && !snap.last_logits.empty() &&
                std::memcmp(snap.tokens.data(), prompt.data(), N * sizeof(int32_t)) == 0) {
                matched = N;
                best_snap = &snap;
                exact_hit = true;
                live_reuse = false;
                break;
            }
            if (snap.len < N && snap.len > matched) {
                if (std::memcmp(snap.tokens.data(), prompt.data(), snap.len * sizeof(int32_t)) == 0) {
                    matched = snap.len;
                    best_snap = &snap;
                    live_reuse = false;
                }
            }
        }
        bool live_fa_matches_snap = false;
        if (best_snap && matched > 0 && slot_live_tokens_[slot].size() >= matched &&
            std::memcmp(slot_live_tokens_[slot].data(), best_snap->tokens.data(), matched * sizeof(int32_t)) == 0) {
            live_fa_matches_snap = true;
        }
        if (!live_reuse) reset_slot(slot);
        int32_t first_argmax = 0;
        const PrefixSlot* pending_inline_restore = nullptr;
        bool pending_inline_skip_fa = false;
        if (best_snap && matched > 0) {
            best_snap->lru_seq = ++prefix_lru_clock_;
            pending_gdn_zero_[slot] = false;
            slot_seq_len_[slot] = matched;
            slot_df_len_[slot] = best_snap->df_len > 0 ? matched : 0;
            slot_df_start_[slot] = best_snap->df_len > 0 ? best_snap->df_start : 0;
            slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + matched);
            slot_live_tokens_[slot] = slot_tokens_[slot];
            if (exact_hit) {
                pending_prefix_restore_[slot] = best_snap;
                pending_prefix_skip_fa_[slot] = live_fa_matches_snap;
                first_argmax = best_snap->first_argmax;
                if (temp > 0.0f) {
                    std::memcpy(s_logits_.cpu_ptr, best_snap->last_logits.data(), (size_t)SabiConfig::VOCAB_SIZE * sizeof(float));
                }
            } else {
                pending_inline_restore = best_snap;
                pending_inline_skip_fa = live_fa_matches_snap;
            }
        }

        uint32_t pos = matched;
        uint32_t df_need_from = (N > DF_PF_WIN) ? (N - DF_PF_WIN) : 0u;
        bool want_df = init_dflash && dflash_enabled();
        if (want_df && slot_df_len_[slot] < df_need_from) {
            slot_df_len_[slot] = df_need_from;
            slot_df_start_[slot] = df_need_from;
        }

        // Move 37 R7+R8+R9: Checkpoint at exact <|im_end|> (248046) turn boundary + 128-aligned balanced chunks
        // + Fused Zero-Split Inline DFlash Ingest & Prefix Checkpoint + Skip lm_head on intermediate chunks!
        // Only split for prefix snapshotting when the turn boundary actually fits within prefix_cap_!
        uint32_t snap_pos = 0u;
        if (!exact_hit && N >= 256u && prefix_cap_ >= 256u && N <= prefix_cap_ + 512u) {
            uint32_t hi = std::min(N - 12u, prefix_cap_ - 1u);
            for (uint32_t i = hi; i >= 128u; --i) {
                if (prompt[i] == 248046) { snap_pos = i + 1u; break; }
            }
        }
        // Move 37 R10: Zero-Split Inline Mid-Chunk GDN Prefix Checkpoint + 2-Deep MTL4 waitForEvent CB Chaining
        // + Adaptive pos-aware chunk cap (keeps every prefill CB ~1.0-1.3s all the way to 262K -> zero AGX Channel error 2!).
        uint32_t pf_res_topk = 0u;
        uint64_t ring_tickets[2] = {};
        uint64_t prev_ticket = 0ull;
        uint32_t chunk_idx = 0u;
        bool aborted = false;
        while (pos < N) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                aborted = true;
                break;
            }
            uint32_t eff_cap = prefill_chunk_;
            if (pos >= 196608u)      eff_cap = std::min(eff_cap, 384u);
            else if (pos >= 114688u) eff_cap = std::min(eff_cap, 512u);
            else if (pos >= 49152u)  eff_cap = std::min(eff_cap, 768u);
            else if (pos >= 16384u)  eff_cap = std::min(eff_cap, 1280u);
            else if (pos >= 4096u)   eff_cap = std::min(eff_cap, 1792u);
            bool can_fold_snap = (snap_pos >= 128u && snap_pos > pos && snap_pos < N && (N - snap_pos) <= 512u);
            uint32_t target_end = (snap_pos >= 128u && snap_pos > pos && !can_fold_snap) ? snap_pos : N;
            uint32_t rem = target_end - pos;
            uint32_t chunk = std::min(eff_cap, rem);
            if (rem > eff_cap && rem <= 2u * eff_cap) {
                uint32_t half = (rem + 1u) >> 1;
                chunk = std::min(eff_cap, (half + 127u) & ~127u);
            }
            bool is_final_chunk = (pos + chunk == N);
            bool do_mid_snap = (can_fold_snap && is_final_chunk && snap_pos >= pos + 64u && snap_pos < pos + chunk && snap_pos > matched);
            uint32_t mid_len = do_mid_snap ? (snap_pos - pos) : 0u;
            bool save_near_end = (!do_mid_snap && snap_pos >= 128u && pos + chunk == snap_pos);
            bool cap_df = want_df && (pos + chunk > df_need_from);
            uint32_t pf_topk = (gpu_topk_mode_ >= 1 && is_final_chunk && temp > 0.0f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
            if (is_final_chunk) pf_res_topk = pf_topk;

            uint32_t inl_df_off = 0u, inl_df_cnt = 0u, inl_df_pos = 0u;
            if (cap_df && do_mid_snap) {
                if (snap_pos > df_need_from) {
                    inl_df_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                    inl_df_cnt = mid_len - inl_df_off;
                    inl_df_pos = pos + inl_df_off;
                }
            } else if (cap_df && !is_final_chunk) {
                inl_df_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                inl_df_cnt = chunk - inl_df_off;
                inl_df_pos = pos + inl_df_off;
            }
            PrefixSlot* inl_snap = nullptr;
            if (do_mid_snap) {
                slot_seq_len_[slot] = snap_pos;
                if (cap_df && snap_pos > df_need_from) slot_df_len_[slot] = snap_pos;
                slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + snap_pos);
                inl_snap = prepare_prefix_snapshot_slot(slot, false);
                if (!inl_snap) { do_mid_snap = false; mid_len = 0u; inl_df_off = inl_df_cnt = inl_df_pos = 0u; }
            } else if (save_near_end && pos + chunk < N && pos + chunk > matched) {
                slot_seq_len_[slot] = pos + chunk;
                if (cap_df) slot_df_len_[slot] = pos + chunk;
                slot_tokens_[slot].assign(prompt.begin(), prompt.begin() + pos + chunk);
                inl_snap = prepare_prefix_snapshot_slot(slot, false);
            }
            uint32_t rslot = chunk_idx & 1u;
            if (ring_tickets[rslot] > 0ull) {
                mm_cmd_wait_event(ctx_, ring_tickets[rslot]);
                ring_tickets[rslot] = 0ull;
            }
            uint64_t tkt = forward_single_slot_async(
                slot, prompt.data() + pos, chunk, pos, false, cap_df, false, pf_topk,
                pending_inline_restore, !is_final_chunk,
                inl_df_off, inl_df_cnt, inl_df_pos, inl_snap, pending_inline_skip_fa,
                rslot, prev_ticket, mid_len
            );
            ring_tickets[rslot] = tkt;
            prev_ticket = tkt;
            ++chunk_idx;
            pending_inline_restore = nullptr;
            pending_inline_skip_fa = false;
            if (cap_df) {
                if (do_mid_snap) {
                    uint32_t tail_off = std::max(mid_len, (pos < df_need_from) ? (df_need_from - pos) : 0u);
                    uint32_t tail_cnt = chunk - tail_off;
                    if (tail_cnt > 0u && tail_cnt <= DF_PF_WIN) {
                        pending_df_row_off_[slot] = tail_off;
                        pending_df_pos_[slot] = pos + tail_off;
                        pending_df_cnt_[slot] = tail_cnt;
                    }
                } else {
                    uint32_t keep_off = (pos < df_need_from) ? (df_need_from - pos) : 0u;
                    uint32_t keep_cnt = chunk - keep_off;
                    if (is_final_chunk && keep_cnt <= DF_PF_WIN) {
                        pending_df_row_off_[slot] = keep_off;
                        pending_df_pos_[slot] = pos + keep_off;
                        pending_df_cnt_[slot] = keep_cnt;
                    }
                }
                slot_df_len_[slot] = pos + chunk;
            }
            pos += chunk;
            slot_seq_len_[slot] = pos;
        }
        if (prev_ticket > 0ull) {
            mm_cmd_wait_event(ctx_, prev_ticket);
            if (!aborted) first_argmax = static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[0];
        }
        if (aborted) {
            reset_slot(slot);
            if (cached_out) *cached_out = matched;
            if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        slot_tokens_[slot] = prompt;
        slot_live_tokens_[slot] = prompt;
        if (!exact_hit && N >= 128u && N <= prefix_cap_) {
            slot_last_argmax_[slot] = first_argmax;
            slot_last_logits_[slot].assign(last_logits(0), last_logits(0) + SabiConfig::VOCAB_SIZE);
        } else if (!exact_hit) {
            slot_last_logits_[slot].clear();
        }
        pending_snap_slot_[slot] = (!exact_hit && N >= 128u && N <= prefix_cap_);

        int32_t tok = first_argmax;
        if (temp > 0.0f) {
            auto dist = (pf_res_topk >= 1u)
                ? build_filtered_dist_from_topk(0u, pf_res_topk, pf_res_topk, temp, top_p)
                : build_filtered_dist(last_logits(0), SabiConfig::VOCAB_SIZE, temp, top_k, top_p, first_argmax);
            tok = sample_dist(dist, rng);
        }
        slot_history_[slot].reserve((size_t)N + 512);
        slot_history_[slot].assign(prompt.begin(), prompt.end());
        slot_history_[slot].push_back(tok);
        auto t1 = std::chrono::steady_clock::now();
        if (cached_out) *cached_out = matched;
        if (prefill_ms_out) *prefill_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return tok;
    }

    void commit_pending_prefix_snapshot(int slot) {
        if (slot < 0 || slot >= (int)num_slots_ || !pending_snap_slot_[slot]) return;
        pending_snap_slot_[slot] = false;
        flush_slot_pending(slot);
        save_prefix_snapshot(slot, true);
    }

    bool has_prefix_hit(const std::vector<int32_t>& prompt) const {
        uint32_t N = (uint32_t)prompt.size();
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            const auto& snap = prefix_pool_[pi];
            if (!snap.allocated || snap.len == 0 || snap.len > N) continue;
            if (std::memcmp(snap.tokens.data(), prompt.data(), snap.len * sizeof(int32_t)) == 0) return true;
        }
        return false;
    }

    // Move 37 R6: Multi-Slot Batched Short-Prompt Cold Prefill (2..8 simultaneous slots in ONE 96-visit LoopRes R=2 GPU pass!)
    void prefill_batch_cold(
        const int32_t* slots,
        const std::vector<const std::vector<int32_t>*>& prompts,
        bool init_dflash,
        const float* temps, const int32_t* top_ks, const float* top_ps, uint64_t* rngs,
        int32_t* out_first_toks
    ) {
        uint32_t n_req = (uint32_t)prompts.size();
        if (n_req == 0u || n_req > MAX_SLOTS) return;
        ensure_worker_qos();
        flush_all_pending();

        VarSlotLayout lay;
        lay.n_streams = n_req;
        uint32_t B_tot = 0u;
        int32_t*  tok_p = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t*  sl_p  = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps_p  = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);

        uint32_t bat_topk = 0u;
        bool all_gpu_tk = (gpu_topk_mode_ >= 1);
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            reset_slot(slot);
            const auto& pr = *prompts[i];
            uint32_t plen = (uint32_t)pr.size();
            lay.off[i] = B_tot;
            lay.cnt[i] = plen;
            std::memcpy(tok_p + B_tot, pr.data(), plen * sizeof(int32_t));
            for (uint32_t k = 0; k < plen; ++k) {
                sl_p[B_tot + k] = slot;
                ps_p[B_tot + k] = k;
            }
            B_tot += plen;
            if (temps[i] > 0.0f) {
                if (all_gpu_tk && top_ks[i] >= 1 && top_ks[i] <= 64) bat_topk = std::max(bat_topk, (uint32_t)top_ks[i]);
                else all_gpu_tk = false;
            }
        }
        if (!all_gpu_tk) bat_topk = 0u;
        bool want_df = init_dflash && dflash_enabled();

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        bool any_zero = false;
        for (uint32_t i = 0; i < n_req; ++i) {
            if (pending_gdn_zero_[slots[i]]) {
                encode_gdn_zero_slot(slots[i]);
                pending_gdn_zero_[slots[i]] = false;
                any_zero = true;
            }
        }
        if (any_zero) mm_enc_barrier(ctx_);
        encode_target_loopres(B_tot, 1u, 0, 0u, false, want_df, false, false, 0u, bat_topk, &lay);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* argmax_p = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        for (uint32_t i = 0; i < n_req; ++i) {
            int slot = slots[i];
            const auto& pr = *prompts[i];
            uint32_t plen = lay.cnt[i];
            slot_seq_len_[slot] = plen;
            slot_tokens_[slot] = pr;
            slot_live_tokens_[slot] = pr;
            if (plen >= 128u && plen <= prefix_cap_) {
                slot_last_argmax_[slot] = argmax_p[i];
                slot_last_logits_[slot].assign(last_logits(i), last_logits(i) + SabiConfig::VOCAB_SIZE);
            } else {
                slot_last_logits_[slot].clear();
            }
            pending_snap_slot_[slot] = (plen >= 128u && plen <= prefix_cap_);
            if (want_df) {
                pending_df_row_off_[slot] = lay.off[i];
                pending_df_pos_[slot] = 0u;
                pending_df_cnt_[slot] = plen;
                slot_df_len_[slot] = plen;
                slot_df_start_[slot] = 0u;
            }
            int32_t tok = argmax_p[i];
            if (temps[i] > 0.0f) {
                auto dist = (bat_topk >= 1u && top_ks[i] >= 1 && (uint32_t)top_ks[i] <= bat_topk)
                    ? build_filtered_dist_from_topk(i, bat_topk, (uint32_t)top_ks[i], temps[i], top_ps[i])
                    : build_filtered_dist(last_logits(i), SabiConfig::VOCAB_SIZE, temps[i], top_ks[i], top_ps[i], argmax_p[i]);
                tok = sample_dist(dist, rngs[i]);
            }
            slot_history_[slot].reserve((size_t)plen + 512);
            slot_history_[slot].assign(pr.begin(), pr.end());
            slot_history_[slot].push_back(tok);
            out_first_toks[i] = tok;
        }
    }

    // ========================================================================
    // Wave 2A (Move 37 R3): Recursive Greedy Multi-Level Bayes Speculative Tree!
    // Zero extra GPU draft pass! Dynamically builds 1-br (B=8), 2-br (B=16), or
    // multi-level 4-br (B=32, where branches 2/3 can split off branch 0 OR branch 1!)
    // using Unbiased Martingale per-slot calibration, exact materialized continuation EV,
    // calibrated Simpson collision index for T>0, and hardware auto-scaling timing EMAs!
    // ========================================================================
    int32_t dflash2_step_slot(
        int slot, int32_t anchor_tok, float temp, int32_t top_k, float top_p,
        uint64_t& rng, std::vector<int32_t>& emitted_out, uint32_t max_emit = 16u
    ) {
        constexpr uint32_t BS = SabiConfig::DF_BLOCK;     // 8
        constexpr uint32_t K  = BS - 1u;                  // 7
        constexpr uint32_t TOPK = SabiConfig::DF_SEL_TOPK; // 16
        constexpr uint32_t RANK = SabiConfig::DF_SEL_RANK; // 256
        ensure_worker_qos();
        uint32_t start = slot_seq_len_[slot];
        bool stochastic = (temp > 0.0f);

        // 0. Move 37 R9: Edit-Boundary >=10-Gram Cooldown-Bypass + Escalating LSM (5..16-gram) PLD Hybrid!
        // On M5 Ultra BF16 LoopRes R=2, B=16/32/64/128 scale smoothly (95/102/115/144 ms -> 888 tok/s ceiling!),
        // so >=10-gram strong matches bypass cooldown and jump directly to K=15 -> 31 -> 63 -> 127 (100% bit-exact!)
        if (use_ngram_ && !stochastic && max_emit >= 7u && start + 130u < slot_max_ctx(slot)) {
            int32_t ng_draft[127];
            uint32_t st = ngram_streak_[slot];
            bool in_cd = (ngram_cooldown_[slot] > 0u);
            uint32_t min_ng = in_cd ? 10u : ((st >= 1u) ? 5u : 6u);
            uint32_t probe_cap = std::min<uint32_t>(127u, std::min<uint32_t>(ver_b_cap_ - 1u, max_emit - 1u));
            uint32_t match_len = 0u;
            uint32_t ng_k = find_ngram_draft(slot_history_[slot], ng_draft, probe_cap, min_ng, &match_len);
            if (ng_k >= 6u) {
                uint32_t eff_st = (match_len >= 10u && st == 0u) ? 1u : st;
                uint32_t cap_ng = (eff_st >= 4u && is_ultra_ && ver_b_cap_ >= 128u) ? 127u
                                : ((eff_st >= 3u && ver_b_cap_ >= 64u) ? 63u
                                : ((eff_st >= 2u) ? 31u
                                : ((eff_st >= 1u) ? 15u : 7u)));
                ng_k = std::min<uint32_t>(ng_k, std::min<uint32_t>(cap_ng, probe_cap));
                if (in_cd) ngram_cooldown_[slot] = 0u;
                uint32_t B_ver = ng_k + 1u;
                int32_t*  tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
                int32_t*  sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
                uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
                tk[0] = anchor_tok; sl[0] = slot; ps[0] = start;
                for (uint32_t k = 0u; k < ng_k; ++k) {
                    tk[1u + k] = ng_draft[k]; sl[1u + k] = slot; ps[1u + k] = start + 1u + k;
                }
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                if (pending_prefix_restore_[slot]) {
                    encode_restore_prefix_snapshot(slot, *pending_prefix_restore_[slot], pending_prefix_skip_fa_[slot]);
                    pending_prefix_restore_[slot] = nullptr;
                    pending_prefix_skip_fa_[slot] = false;
                    mm_enc_blit_barrier(ctx_);
                }
                if (pending_fa_blit_cnt_[slot] > 0) {
                    encode_fa_tree_blit(slot, pending_fa_blit_br_[slot], pending_fa_blit_pos_[slot], pending_fa_blit_cnt_[slot]);
                    pending_fa_blit_cnt_[slot] = 0;
                }
                if (pending_gdn_commit_[slot] > 0) {
                    encode_gdn_commit_prefix(slot, pending_gdn_commit_[slot], pending_gdn_row_off_[slot]);
                    pending_gdn_commit_[slot] = 0;
                }
                if (pending_df_cnt_[slot] > 0 && weights_.dflash.loaded) {
                    encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]);
                    pending_df_cnt_[slot] = 0;
                }
                encode_target_loopres(B_ver, B_ver, slot, start, true, weights_.dflash.loaded, true);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);

                const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
                uint32_t acc = 0u;
                while (acc < ng_k && ng_draft[acc] == targ[acc]) {
                    emitted_out.push_back(ng_draft[acc]);
                    ++acc;
                }
                int32_t bonus = targ[acc];
                emitted_out.push_back(bonus);
                uint32_t n_commit = acc + 1u;
                if (n_commit == B_ver) { gdn_cur_buf_[slot] ^= 1; pending_gdn_commit_[slot] = 0; }
                else { pending_gdn_commit_[slot] = n_commit; pending_gdn_row_off_[slot] = 0u; }
                slot_seq_len_[slot] = start + n_commit;
                slot_live_tokens_[slot].push_back(anchor_tok);
                for (uint32_t c = 0u; c + 1u < n_commit; ++c) slot_live_tokens_[slot].push_back(ng_draft[c]);
                if (weights_.dflash.loaded) {
                    pending_df_row_off_[slot] = 0u;
                    pending_df_pos_[slot] = start;
                    pending_df_cnt_[slot] = n_commit;
                    slot_df_len_[slot] = start + n_commit;
                }
                slot_history_[slot].insert(slot_history_[slot].end(), emitted_out.end() - n_commit, emitted_out.end());
                if (acc >= std::min(ng_k, 6u)) { ngram_streak_[slot] = eff_st + 1u; } else { ngram_streak_[slot] = 0u; if (acc < 4u) ngram_cooldown_[slot] = 3u; }
                df_stats_.cycles += 1; df_stats_.proposed += ng_k; df_stats_.accepted += acc; df_stats_.emitted += n_commit;
                return bonus;
            }
        }
        if (ngram_cooldown_[slot] > 0u) --ngram_cooldown_[slot];
        ngram_streak_[slot] = 0u;

        // 1. ONE fused GPU submit: [pending GDN commit + batched DFlash2 ingest + 5L Q4_0 BN=32 BK=128 DFlash2 + Top16]
        auto td0 = std::chrono::steady_clock::now();
        dflash2_draft_block(slot, anchor_tok, start);
        double df_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        t_df_ema_ = (t_df_ema_ <= 0.0) ? df_ms : (0.85 * t_df_ema_ + 0.15 * df_ms);

        // 2. CandidateSelector scorer + per-slot Unbiased Martingale calibrator
        const float* tk_vals = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_slot = [&](uint32_t sk, int32_t prev_tok, std::pair<double, int32_t> out_sorted[TOPK]) {
            neon_score_topk16(pred_cb + (size_t)prev_tok * RANK, g_all + (size_t)sk * RANK,
                              succ_cb, tk_vals + sk * TOPK, tk_ids + sk * TOPK, out_sorted);
        };

        auto slot_cal = [&](uint32_t sk) -> double {
            double num = stochastic ? slot_acc_num_t_[slot][sk] : slot_acc_num_g_[slot][sk];
            double den = stochastic ? slot_conf_den_t_[slot][sk] : slot_conf_den_g_[slot][sk];
            return std::clamp(num / std::max(0.1, den), 0.35, 1.08);
        };

        int32_t branches[4][BS];
        FilteredDist q_dists[4][K];
        double raw_conf[4][K];
        double cal_p[4][K];
        double reach_prob[4][BS];
        int32_t alt_ids[4][K][3];
        double  alt_probs[4][K][3];
        double  chosen_raw_p[4][K];

        // Walk slots [from_sk..K-1] of branch `bi` given `branches[bi][from_sk]` as prev_tok
        auto walk_branch = [&](uint32_t bi, uint32_t from_sk, double init_reach, uint64_t& walk_rng) -> double {
            int32_t prev_tok = branches[bi][from_sk];
            for (uint32_t sk = from_sk; sk < K; ++sk) {
                std::pair<double, int32_t> sc[TOPK];
                score_slot(sk, prev_tok, sc);
                double best_sc = sc[0].first;
                if (!stochastic) {
                    double sum_e = 0.0;
                    for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                    double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    branches[bi][1u + sk] = sc[0].second;
                    raw_conf[bi][sk] = inv_e;
                    chosen_raw_p[bi][sk] = inv_e;
                    for (int r = 0; r < 3; ++r) {
                        alt_ids[bi][sk][r] = sc[1 + r].second;
                        alt_probs[bi][sk][r] = std::exp(sc[1 + r].first - best_sc) * inv_e;
                    }
                    prev_tok = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temp, 1e-4);
                    double sum_p = 0.0;
                    q_dists[bi][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        q_dists[bi][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    double simpson = 0.0;
                    for (auto& kv : q_dists[bi][sk].items) {
                        kv.second *= inv_s;
                        simpson += (double)kv.second * (double)kv.second;
                    }
                    float u = rand_u01(walk_rng), acc_p = 0.0f;
                    uint32_t pick = TOPK - 1u;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        acc_p += q_dists[bi][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    int32_t chosen = q_dists[bi][sk].items[pick].first;
                    branches[bi][1u + sk] = chosen;
                    chosen_raw_p[bi][sk] = (double)q_dists[bi][sk].items[pick].second;
                    // Calibrated Simpson collision index for T > 0 acceptance!
                    raw_conf[bi][sk] = std::clamp(0.20 + 0.80 * simpson, 0.15, 0.99);
                    int ai = 0;
                    for (uint32_t c = 0; c < TOPK && ai < 3; ++c) {
                        if (q_dists[bi][sk].items[c].first != chosen) {
                            alt_ids[bi][sk][ai] = q_dists[bi][sk].items[c].first;
                            alt_probs[bi][sk][ai] = (double)q_dists[bi][sk].items[c].second;
                            ++ai;
                        }
                    }
                    while (ai < 3) { alt_ids[bi][sk][ai] = chosen; alt_probs[bi][sk][ai] = 0.0; ++ai; }
                    prev_tok = chosen;
                }
                double br_disc = (bi == 0u) ? 1.0 : 0.88;
                cal_p[bi][sk] = std::clamp(slot_cal(sk) * br_disc * raw_conf[bi][sk], 0.02, 0.99);
            }
            // Exact survival sum from `from_sk`
            double cum = init_reach;
            double ev_add = init_reach; // bonus token at split point (if bi > 0) or guaranteed 1.0 (if bi == 0)
            reach_prob[bi][from_sk] = cum;
            for (uint32_t sk = from_sk; sk < K; ++sk) {
                cum *= cal_p[bi][sk];
                reach_prob[bi][sk + 1u] = cum;
                ev_add += cum;
            }
            return ev_add;
        };

        // Branch 0
        branches[0][0] = anchor_tok;
        double E1 = walk_branch(0u, 0u, 1.0, rng);

        // 3. Recursive Greedy Multi-Level Bayes Tree Construction (BR in {1, 2, 4}, ZERO extra GPU draft!)
        struct TreeCand { double ev; double p_hit; uint32_t parent; uint32_t sk; int32_t tok; bool used; };
        TreeCand pool[64];
        int npool = 0;
        double res_scale = stochastic ? 0.55 : 1.0;

        auto push_branch_cands = [&](uint32_t bi, uint32_t from_sk) {
            for (uint32_t sk = from_sk; sk < K; ++sk) {
                double p_rej = 1.0 - cal_p[bi][sk];
                double denom = std::max(1e-3, 1.0 - chosen_raw_p[bi][sk]);
                // Exact calibrated survival tail estimate for ranking before materialization
                double tail_ev = 1.0, tc = 1.0;
                for (uint32_t m = sk + 1u; m < K; ++m) { tc *= cal_p[bi][m]; tail_ev += tc; }
                for (int r = 0; r < 3; ++r) {
                    int32_t atok = alt_ids[bi][sk][r];
                    if (atok != branches[bi][1u + sk] && alt_probs[bi][sk][r] > 1e-4 && npool < 64) {
                        double p_hit = reach_prob[bi][sk] * p_rej * std::min(1.0, (res_scale * alt_probs[bi][sk][r]) / denom);
                        if (p_hit > 1e-4) {
                            pool[npool++] = {p_hit * tail_ev, p_hit, bi, sk, atok, false};
                        }
                    }
                }
            }
        };

        push_branch_cands(0u, 0u);

        uint32_t mat_br = 1u;
        uint32_t br_split_sk[4] = {0u, 0u, 0u, 0u};
        double   br_p_hit[4]    = {1.0, 0.0, 0.0, 0.0};
        double E_br[5] = {0.0, E1, E1, E1, E1};
        uint64_t br_rng = rng ^ 0xA5A5A5A55A5A5A5Aull;
        // At >=32K context, 1-branch (B=8) hits the NAX Split-KV fast path (1x KV read vs 32x scalar tree SDPA -> ~2x faster!)
        uint32_t max_br = (start >= 32768u) ? 1u : std::min(max_tree_br_, 4u);

        while (mat_br < max_br) {
            int best_i = -1;
            double best_ev = 0.0;
            for (int i = 0; i < npool; ++i) {
                if (!pool[i].used && pool[i].ev > best_ev) {
                    best_ev = pool[i].ev;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            pool[best_i].used = true;
            uint32_t par = pool[best_i].parent;
            uint32_t sp_sk = pool[best_i].sk;
            int32_t  sp_tok = pool[best_i].tok;
            double   p_hit = pool[best_i].p_hit;

            // Deduplicate: skip if an existing branch already has exact same prefix [0..sp_sk-1] + sp_tok
            bool dup = false;
            for (uint32_t eb = 0; eb < mat_br; ++eb) {
                if (branches[eb][1u + sp_sk] != sp_tok) continue;
                bool same = true;
                for (uint32_t j = 0; j < sp_sk; ++j) if (branches[eb][1u + j] != branches[par][1u + j]) { same = false; break; }
                if (same) { dup = true; break; }
            }
            if (dup) continue;

            uint32_t bi = mat_br++;
            br_split_sk[bi] = sp_sk;
            br_p_hit[bi] = p_hit;
            branches[bi][0] = anchor_tok;
            for (uint32_t j = 0; j < sp_sk; ++j) {
                branches[bi][1u + j] = branches[par][1u + j];
                if (stochastic) q_dists[bi][j] = q_dists[par][j];
            }
            branches[bi][1u + sp_sk] = sp_tok;
            // Exact materialized continuation EV from `sp_sk + 1 .. K - 1`!
            double exact_gain = walk_branch(bi, sp_sk + 1u, p_hit, br_rng);
            E_br[mat_br] = E_br[mat_br - 1u] + exact_gain;
            // Allow subsequent branches (bi=2, 3) to split off this newly materialized branch too!
            if (mat_br < max_br) push_branch_cands(bi, sp_sk + 1u);
        }

        // Select Bayes-optimal n_br in {1, 2, 4} maximizing E[emit] / (T_df + T_ver[n_br])
        uint32_t n_br = 1u;
        if (max_br >= 2u && mat_br >= 2u) {
            double t1 = t_df_ema_ + t_ver_1_ema_;
            double t2 = t_df_ema_ + t_ver_2_ema_;
            double t4 = t_df_ema_ + t_ver_4_ema_;
            double r1 = E_br[1] / t1;
            double r2 = E_br[2] / t2;
            double r4 = (mat_br >= 4u) ? (E_br[4] / t4) : 0.0;
            if (max_br >= 4u && mat_br >= 4u && r4 > r2 * 1.012 && r4 > r1 * 1.015) {
                n_br = 4u;
            } else if (r2 > r1 * 1.008) {
                n_br = 2u;
            }
        }

        // 4. Single-pass target verify of n_br * 8 tokens!
        uint32_t ver_topk = (gpu_topk_mode_ >= 2 && stochastic && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
        auto tv0 = std::chrono::steady_clock::now();
        if (n_br == 1u) {
            forward_single_slot(slot, branches[0], BS, start, true, true, true, ver_topk);
        } else {
            uint32_t B_tot = n_br * BS;
            int32_t* tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
            int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
            uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
            for (uint32_t bi = 0; bi < n_br; ++bi) {
                for (uint32_t k = 0; k < BS; ++k) {
                    tk[bi * BS + k] = branches[bi][k];
                    sl[bi * BS + k] = slot;
                    ps[bi * BS + k] = start + k;
                }
            }
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            encode_target_loopres(B_tot, BS, slot, start, true, true, true, true, 0x0Eu, ver_topk);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        auto clamp_ema = [](double& ema, uint32_t& samples, double obs, double& o1, double& o2, bool scale_others) {
            double old = ema;
            if (samples++ == 0u) {
                double c_obs = std::clamp(obs, 0.55 * old, 1.50 * old);
                ema = c_obs;
                if (scale_others && old > 1.0) {
                    double ratio = ema / old;
                    o1 *= ratio;
                    o2 *= ratio;
                }
            } else {
                // Move 37 R7: Cold-spike-proof ±30% winsorized clamp!
                double c_obs = std::clamp(obs, 0.70 * old, 1.30 * old);
                ema = 0.85 * old + 0.15 * c_obs;
            }
        };
        if (start < 16384u) {
            if (n_br == 1u) {
                clamp_ema(t_ver_1_ema_, ver_1_samples_, ver_ms, t_ver_2_ema_, t_ver_4_ema_, true);
            } else if (n_br == 2u) {
                clamp_ema(t_ver_2_ema_, ver_2_samples_, ver_ms, t_ver_1_ema_, t_ver_4_ema_, ver_1_samples_ == 0u);
            } else {
                clamp_ema(t_ver_4_ema_, ver_4_samples_, ver_ms, t_ver_1_ema_, t_ver_2_ema_, ver_1_samples_ == 0u && ver_2_samples_ == 0u);
            }
        }

        // 5. Exact Lossless Multi-Level Tree Verification (bit-identical greedy T=0 & exact Leviathan/Chen T>0!)
        uint32_t win_br = 0u;
        uint32_t acc = 0u;
        uint32_t b0_acc = 0u;
        bool b0_done = false;
        int32_t bonus = 0;
        int32_t emitted_seq[BS];

        auto find_matching_branch = [&](uint32_t cur_br, uint32_t up_to_idx) -> uint32_t {
            for (uint32_t bi = 1u; bi < n_br; ++bi) {
                if (bi == cur_br) continue;
                bool ok = true;
                for (uint32_t j = 0; j <= up_to_idx; ++j) {
                    if (branches[bi][1u + j] != emitted_seq[j]) { ok = false; break; }
                }
                if (ok) return bi;
            }
            return n_br; // none
        };

        if (!stochastic) {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            bool hit_end = true;
            while (acc < K) {
                uint32_t base = win_br * BS;
                if (branches[win_br][1u + acc] == targ[base + acc]) {
                    emitted_seq[acc] = branches[win_br][1u + acc];
                    emitted_out.push_back(emitted_seq[acc]);
                    ++acc;
                } else {
                    if (!b0_done) { b0_acc = acc; b0_done = true; }
                    bonus = targ[base + acc];
                    emitted_seq[acc] = bonus;
                    emitted_out.push_back(bonus);
                    uint32_t next_br = (n_br > 1u) ? find_matching_branch(win_br, acc) : n_br;
                    if (next_br < n_br) {
                        win_br = next_br;
                        ++acc; // `bonus` is already emitted & verified as branches[next_br][1 + old_acc]!
                    } else {
                        hit_end = false;
                        break;
                    }
                }
            }
            if (hit_end) {
                if (!b0_done) { b0_acc = K; b0_done = true; }
                bonus = targ[win_br * BS + K];
                emitted_seq[K] = bonus;
                emitted_out.push_back(bonus);
            }
        } else {
            const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
            bool hit_end = true;
            while (acc < K) {
                uint32_t base = win_br * BS;
                auto p_dist = ver_topk ? build_filtered_dist_from_topk(base + acc, ver_topk, ver_topk, temp, top_p) : build_filtered_dist(last_logits(base + acc), SabiConfig::VOCAB_SIZE, temp, top_k, top_p, targ[base + acc]);
                int32_t dtok = branches[win_br][1u + acc];
                float pv = dist_prob(p_dist, dtok);
                float qv = dist_prob(q_dists[win_br][acc], dtok);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(rng) <= ratio) {
                    emitted_seq[acc] = dtok;
                    emitted_out.push_back(dtok);
                    ++acc;
                } else {
                    if (!b0_done) { b0_acc = acc; b0_done = true; }
                    bonus = sample_residual(p_dist, q_dists[win_br][acc], rng);
                    emitted_seq[acc] = bonus;
                    emitted_out.push_back(bonus);
                    uint32_t next_br = (n_br > 1u) ? find_matching_branch(win_br, acc) : n_br;
                    if (next_br < n_br) {
                        win_br = next_br;
                        ++acc;
                    } else {
                        hit_end = false;
                        break;
                    }
                }
            }
            if (hit_end) {
                if (!b0_done) { b0_acc = K; b0_done = true; }
                auto p_last = ver_topk ? build_filtered_dist_from_topk(win_br * BS + K, ver_topk, ver_topk, temp, top_p) : build_filtered_dist(last_logits(win_br * BS + K), SabiConfig::VOCAB_SIZE, temp, top_k, top_p, targ[win_br * BS + K]);
                bonus = sample_dist(p_last, rng);
                emitted_seq[K] = bonus;
                emitted_out.push_back(bonus);
            }
        }

        // Unbiased Martingale per-slot calibration update on observed Branch 0 slots [0..min(K-1, b0_acc)]
        {
            double* anum = stochastic ? slot_acc_num_t_[slot] : slot_acc_num_g_[slot];
            double* cden = stochastic ? slot_conf_den_t_[slot] : slot_conf_den_g_[slot];
            uint32_t n_obs = std::min(K, b0_acc + 1u);
            for (uint32_t j = 0; j < n_obs; ++j) {
                double accepted_j = (j < b0_acc) ? 1.0 : 0.0;
                anum[j] = 0.94 * anum[j] + accepted_j;
                cden[j] = 0.94 * cden[j] + raw_conf[0][j];
            }
        }

        // 6. Exact State Commit (GPU DMA blit <=8 FA KV rows if win_br > 0, zero-copy GDN swap if win_br==0 && full accept!)
        uint32_t n_commit = acc + 1u;
        if (win_br > 0u) {
            pending_fa_blit_br_[slot]  = win_br;
            pending_fa_blit_pos_[slot] = start;
            pending_fa_blit_cnt_[slot] = n_commit;
            pending_gdn_commit_[slot] = n_commit;
            pending_gdn_row_off_[slot] = win_br * BS;
        } else if (n_commit == BS) {
            gdn_cur_buf_[slot] ^= 1;
            pending_gdn_commit_[slot] = 0;
        } else {
            pending_gdn_commit_[slot] = n_commit;
            pending_gdn_row_off_[slot] = 0u;
        }
        slot_seq_len_[slot] = start + n_commit;
        slot_live_tokens_[slot].push_back(anchor_tok);
        for (uint32_t c = 0u; c + 1u < n_commit; ++c) slot_live_tokens_[slot].push_back(emitted_seq[c]);
        pending_df_row_off_[slot] = win_br * BS;
        pending_df_pos_[slot] = start;
        pending_df_cnt_[slot] = n_commit;
        slot_df_len_[slot] = start + n_commit;

        slot_history_[slot].insert(slot_history_[slot].end(), emitted_out.end() - n_commit, emitted_out.end());
        df_stats_.cycles += 1;
        df_stats_.proposed += K;
        df_stats_.accepted += acc;
        df_stats_.emitted += n_commit;
        return bonus;
    }

    // ========================================================================
    // Wave 2B (Move 37 R3): Batched c2..c4 Lossless DFlash2 + Multi-Stream Adaptive Tree!
    // When B_streams==3: fills the 4th FREE block in B=32 with the hardest stream's alt branch!
    // When B_streams==2: dynamically expands to 4 blocks (2 alt branches across stragglers) when
    // E_sum(4)/T(32) > E_sum(2)/T(16)! Zero extra DFlash2 GPU pass, 100% lossless T=0 & T>0!
    // ========================================================================
    void dflash2_batch_step_k7(
        const int32_t* slots, const int32_t* anchor_toks,
        const float* temps, const int32_t* top_ks, const float* top_ps,
        uint64_t* rngs, uint32_t B_streams,
        int32_t* emitted_flat, int32_t* emitted_counts
    ) {
        constexpr uint32_t OUT_STRIDE = SabiConfig::DF_BLOCK; // 8 (caller stride unchanged!)
        constexpr uint32_t TOPK = SabiConfig::DF_SEL_TOPK;    // 16
        constexpr uint32_t RANK = SabiConfig::DF_SEL_RANK;    // 256
        // Move 37 R10: Adaptive c33..c64 verify depth (BS_ver=4, K=3 -> B_tot<=256 inside 0 MB extra verify scratch!)
        const uint32_t BS = (B_streams > 32u) ? 4u : 8u;
        const uint32_t K  = BS - 1u;

        ensure_worker_qos();
        uint32_t starts[MAX_SLOTS];
        for (uint32_t s = 0; s < B_streams; ++s) starts[s] = slot_seq_len_[slots[s]];

        // 1. ONE fused GPU submit: [3D ragged GDN commits + DFlash2 ingests] + [Batched 5L Q4 DFlash2 + Top16(K)]
        uint32_t df_bs = (B_streams > 32u && df_c64_bs4_) ? 4u : 8u;
        dflash2_draft_batch(slots, anchor_toks, starts, B_streams, K, df_bs);

        const float* tk_vals    = static_cast<const float*>(s_df_topk_val_.cpu_ptr);
        const int32_t* tk_ids   = static_cast<const int32_t*>(s_df_topk_id_.cpu_ptr);
        const uint16_t* g_all   = static_cast<const uint16_t*>(s_df_sel_h_.cpu_ptr);
        const uint16_t* pred_cb = static_cast<const uint16_t*>(weights_.dflash.sel_pred_cb.cpu_ptr);
        const uint16_t* succ_cb = static_cast<const uint16_t*>(weights_.dflash.sel_succ_cb.cpu_ptr);

        auto score_stream_slot = [&](uint32_t s, uint32_t sk, int32_t prev_tok, std::pair<double, int32_t> out_sorted[TOPK]) {
            uint32_t row = s * K + sk;
            neon_score_topk16(pred_cb + (size_t)prev_tok * RANK, g_all + (size_t)row * RANK,
                              succ_cb, tk_vals + row * TOPK, tk_ids + row * TOPK, out_sorted);
        };

        int32_t blk_toks[MAX_SLOTS][8];
        FilteredDist blk_q[MAX_SLOTS][7];
        uint32_t blk_owner[MAX_SLOTS] = {};
        double raw_conf_s[MAX_SLOTS][7];
        double cal_p_s[MAX_SLOTS][7];
        double reach_s[MAX_SLOTS][8];

        struct BatchAlt { double ev; double p_hit; uint32_t s; uint32_t sk; int32_t tok; };
        BatchAlt balts[448];
        int nbalts = 0;
        double E_prim_sum = 0.0;

        for (uint32_t s = 0; s < B_streams; ++s) {
            int slot = slots[s];
            bool stoch = (temps[s] > 0.0f);
            blk_toks[s][0] = anchor_toks[s];
            blk_owner[s] = s;
            int32_t prev_tok = anchor_toks[s];
            int32_t alt_id[7][2];
            double  alt_pr[7][2];
            double  ch_p[7];

            for (uint32_t sk = 0; sk < K; ++sk) {
                std::pair<double, int32_t> sc[TOPK];
                score_stream_slot(s, sk, prev_tok, sc);
                double best_sc = sc[0].first;
                if (!stoch) {
                    double sum_e = 0.0;
                    for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(sc[c].first - best_sc);
                    double inv_e = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    blk_toks[s][1u + sk] = sc[0].second;
                    raw_conf_s[s][sk] = inv_e;
                    ch_p[sk] = inv_e;
                    alt_id[sk][0] = sc[1].second; alt_pr[sk][0] = std::exp(sc[1].first - best_sc) * inv_e;
                    alt_id[sk][1] = sc[2].second; alt_pr[sk][1] = std::exp(sc[2].first - best_sc) * inv_e;
                    prev_tok = sc[0].second;
                } else {
                    double inv_t = 1.0 / std::max((double)temps[s], 1e-4);
                    double sum_p = 0.0;
                    blk_q[s][sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((sc[c].first - best_sc) * inv_t);
                        blk_q[s][sk].items[c] = {sc[c].second, (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    double simpson = 0.0;
                    for (auto& kv : blk_q[s][sk].items) {
                        kv.second *= inv_s;
                        simpson += (double)kv.second * (double)kv.second;
                    }
                    float u = rand_u01(rngs[s]), acc_p = 0.0f;
                    uint32_t pick = TOPK - 1u;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        acc_p += blk_q[s][sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    int32_t chosen = blk_q[s][sk].items[pick].first;
                    blk_toks[s][1u + sk] = chosen;
                    ch_p[sk] = (double)blk_q[s][sk].items[pick].second;
                    raw_conf_s[s][sk] = std::clamp(0.20 + 0.80 * simpson, 0.15, 0.99);
                    int ai = 0;
                    for (uint32_t c = 0; c < TOPK && ai < 2; ++c) {
                        if (blk_q[s][sk].items[c].first != chosen) {
                            alt_id[sk][ai] = blk_q[s][sk].items[c].first;
                            alt_pr[sk][ai] = (double)blk_q[s][sk].items[c].second;
                            ++ai;
                        }
                    }
                    while (ai < 2) { alt_id[sk][ai] = chosen; alt_pr[sk][ai] = 0.0; ++ai; }
                    prev_tok = chosen;
                }
                double num = stoch ? slot_acc_num_t_[slot][sk] : slot_acc_num_g_[slot][sk];
                double den = stoch ? slot_conf_den_t_[slot][sk] : slot_conf_den_g_[slot][sk];
                double cal = std::clamp(num / std::max(0.1, den), 0.35, 1.08);
                cal_p_s[s][sk] = std::clamp(cal * raw_conf_s[s][sk], 0.02, 0.99);
            }
            double cum = 1.0, es = 1.0;
            reach_s[s][0] = 1.0;
            for (uint32_t sk = 0; sk < K; ++sk) {
                cum *= cal_p_s[s][sk];
                reach_s[s][sk + 1u] = cum;
                es += cum;
            }
            E_prim_sum += es;
            if (B_streams < num_slots_ && max_tree_br_ >= 2u) {
                double rsc = stoch ? 0.55 : 1.0;
                for (uint32_t sk = 0; sk < K; ++sk) {
                    double p_rej = 1.0 - cal_p_s[s][sk];
                    double denom = std::max(1e-3, 1.0 - ch_p[sk]);
                    double tail_ev = 1.0, tc = 1.0;
                    for (uint32_t m = sk + 1u; m < K; ++m) { tc *= cal_p_s[s][m]; tail_ev += tc; }
                    for (int r = 0; r < 2; ++r) {
                        if (alt_id[sk][r] != blk_toks[s][1u + sk] && alt_pr[sk][r] > 1e-4 && nbalts < 448) {
                            double p_hit = reach_s[s][sk] * p_rej * std::min(1.0, (rsc * alt_pr[sk][r]) / denom);
                            if (p_hit > 1e-4) balts[nbalts++] = {p_hit * tail_ev, p_hit, s, sk, alt_id[sk][r]};
                        }
                    }
                }
            }
        }

        // 2B. Fill spare blocks (or Bayes-optimal c4->8 expansion on Ultra!) with highest-EV straggler alt branches!
        // Only enabled for B_streams <= 32 (BS=8) where tree scratch & ver_b_cap=256 have room!
        uint32_t n_blks = B_streams;
        uint64_t alt_mask = 0ull;
        uint32_t max_tree_blks = std::min(num_slots_, 32u);
        if (BS == 8u && B_streams < max_tree_blks && max_tree_br_ >= 2u && nbalts > 0) {
            std::sort(balts, balts + nbalts, [](const BatchAlt& a, const BatchAlt& b) { return a.ev > b.ev; });
            uint32_t target_blks = (B_streams < 4u) ? 4u
                                 : ((B_streams < 8u) ? 8u
                                 : ((B_streams < 12u) ? 12u
                                 : ((B_streams < 16u) ? 16u
                                 : ((B_streams < 24u) ? 24u : 32u))));
            if (target_blks > max_tree_blks) target_blks = max_tree_blks;
            uint32_t spare = (target_blks > B_streams) ? (target_blks - B_streams) : 0u;
            bool do_expand = false;
            if (spare > 0u) {
                if (B_streams == 3u || (B_streams >= 5u && B_streams <= 7u)) {
                    // 3->4 (same BM=32 tile) and 5..7->8 (same single-pass 64x64 tile, <2% cost)
                    double ev_add = 0.0;
                    for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) ev_add += balts[ai].ev;
                    do_expand = (B_streams == 3u) || (ev_add > E_prim_sum * 0.02);
                } else if (B_streams >= 8u && B_streams <= 11u) {
                    // Move 37 R8: 9..11->12 stays in the same BM=96 tile (FREE!); on 80C Ultra keep c8 at fast B=64 (115.3ms vs 135.3ms)
                    double ev_add = 0.0;
                    for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) ev_add += balts[ai].ev;
                    do_expand = (B_streams >= 9u && ev_add > E_prim_sum * 0.025) || (!is_ultra_ && B_streams == 8u && ev_add > E_prim_sum * 0.125);
                } else if (B_streams >= 12u && B_streams <= 15u) {
                    // Move 37 R8: 13..15->16 stays in the same BM=128 tile (FREE!); 12->16 costs +6.5% on Ultra (+10% on Max)
                    double ev_add = 0.0;
                    for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) ev_add += balts[ai].ev;
                    double c12_thr = is_ultra_ ? 0.12 : 0.10;
                    do_expand = (B_streams >= 13u && ev_add > E_prim_sum * 0.03) || (B_streams == 12u && ev_add > E_prim_sum * c12_thr);
                } else if (B_streams >= 17u && B_streams <= 31u) {
                    // Move 37 R9: 17..23->24 (same BM=192 tile) and 25..31->32 (same BM=256 tile)!
                    if (B_streams != 24u) {
                        double ev_add = 0.0;
                        for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) ev_add += balts[ai].ev;
                        do_expand = (ev_add > E_prim_sum * 0.035);
                    }
                } else if (B_streams == 2u) {
                    double ev_add = balts[0].ev + ((nbalts >= 2) ? balts[1].ev : 0.0);
                    double t_df_b = t_df_ema_ * 1.4;
                    double r2 = E_prim_sum / (t_df_b + t_ver_2_ema_);
                    double r4 = (E_prim_sum + ev_add) / (t_df_b + t_ver_4_ema_);
                    if (r4 > r2 * 1.01) do_expand = true;
                } else if (B_streams == 4u) {
                    // Move 37 R8: Single-pass 64x64 gy=1 (177ms vs 159ms = +11% on Max, ~112ms on Ultra) -> Bayes-optimal c4->8!
                    double ev_add = 0.0;
                    for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) ev_add += balts[ai].ev;
                    double t_df_b = t_df_ema_ * 1.5;
                    double r4 = E_prim_sum / (t_df_b + t_ver_4_ema_);
                    double r8 = (E_prim_sum + ev_add) / (t_df_b + t_ver_8_ema_);
                    if (r8 > r4 * 1.015) do_expand = true;
                }
            }
            if (do_expand) {
                for (uint32_t ai = 0; ai < spare && (int)ai < nbalts; ++ai) {
                    const auto& ba = balts[ai];
                    uint32_t blk = n_blks++;
                    uint32_t os = ba.s;
                    bool stoch = (temps[os] > 0.0f);
                    blk_owner[blk] = os;
                    alt_mask |= (1ull << blk);
                    blk_toks[blk][0] = anchor_toks[os];
                    for (uint32_t j = 0; j < ba.sk; ++j) {
                        blk_toks[blk][1u + j] = blk_toks[os][1u + j];
                        if (stoch) blk_q[blk][j] = blk_q[os][j];
                    }
                    blk_toks[blk][1u + ba.sk] = ba.tok;
                    int32_t pv = ba.tok;
                    uint64_t arng = rngs[os] ^ (0xA5A5A5A55A5A5A5Aull + blk * 0x9E3779B97F4A7C15ull);
                    for (uint32_t sk = ba.sk + 1u; sk < K; ++sk) {
                        std::pair<double, int32_t> sc[TOPK];
                        score_stream_slot(os, sk, pv, sc);
                        if (!stoch) {
                            blk_toks[blk][1u + sk] = sc[0].second;
                            pv = sc[0].second;
                        } else {
                            double inv_t = 1.0 / std::max((double)temps[os], 1e-4);
                            double best_sc = sc[0].first, sum_p = 0.0;
                            blk_q[blk][sk].items.resize(TOPK);
                            for (uint32_t c = 0; c < TOPK; ++c) {
                                double pr = std::exp((sc[c].first - best_sc) * inv_t);
                                blk_q[blk][sk].items[c] = {sc[c].second, (float)pr};
                                sum_p += pr;
                            }
                            float inv_s = (float)(1.0 / sum_p);
                            for (auto& kv : blk_q[blk][sk].items) kv.second *= inv_s;
                            float u = rand_u01(arng), acc_p = 0.0f;
                            uint32_t pick = TOPK - 1u;
                            for (uint32_t c = 0; c < TOPK; ++c) {
                                acc_p += blk_q[blk][sk].items[c].second;
                                if (u < acc_p) { pick = c; break; }
                            }
                            blk_toks[blk][1u + sk] = blk_q[blk][sk].items[pick].first;
                            pv = blk_toks[blk][1u + sk];
                        }
                    }
                }
            }
        }

        // 3. ONE batched target forward verify of n_blks * 8 tokens!
        uint32_t B_tot = n_blks * BS;
        int32_t* tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
        int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
        uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
        for (uint32_t blk = 0; blk < n_blks; ++blk) {
            uint32_t os = blk_owner[blk];
            for (uint32_t k = 0; k < BS; ++k) {
                tk[blk * BS + k] = blk_toks[blk][k];
                sl[blk * BS + k] = slots[os];
                ps[blk * BS + k] = starts[os] + k;
            }
        }

        bool use_tree = (alt_mask != 0u);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        uint32_t batch_topk = 0u;
        bool batch_topk_ok = (gpu_topk_mode_ >= 1);
        for (uint32_t s = 0; s < B_streams && batch_topk_ok; ++s) {
            if (temps[s] > 0.0f) {
                if (top_ks[s] >= 1 && top_ks[s] <= 64) batch_topk = std::max(batch_topk, (uint32_t)top_ks[s]);
                else batch_topk_ok = false;
            }
        }
        if (!batch_topk_ok) batch_topk = 0u;
        auto tvb0 = std::chrono::steady_clock::now();
        encode_target_loopres(B_tot, BS, 0, 0, true, true, true, use_tree, alt_mask, batch_topk);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        double vb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tvb0).count();
        if (n_blks >= 5u && n_blks <= 8u) {
            double c_obs = std::clamp(vb_ms, 0.70 * t_ver_8_ema_, 1.30 * t_ver_8_ema_);
            t_ver_8_ema_ = 0.85 * t_ver_8_ema_ + 0.15 * c_obs;
        }

        // 4. Exact lossless verification per stream (including alt branches!) + batched GPU FA KV blit!
        const int32_t* targ = static_cast<const int32_t*>(s_out_tok_.cpu_ptr);
        uint32_t win_blks[MAX_SLOTS];
        uint32_t win_commits[MAX_SLOTS];
        bool any_alt_win = false;

        for (uint32_t s = 0; s < B_streams; ++s) {
            int slot = slots[s];
            bool stoch = (temps[s] > 0.0f);
            int32_t* out_s = emitted_flat + s * OUT_STRIDE;
            uint32_t cur_blk = s;
            uint32_t acc = 0u;
            uint32_t b0_acc = 0u;
            bool b0_done = false;

            auto find_stream_alt = [&](uint32_t cur_b, uint32_t up_to) -> uint32_t {
                for (uint32_t b = B_streams; b < n_blks; ++b) {
                    if (b == cur_b || blk_owner[b] != s) continue;
                    bool ok = true;
                    for (uint32_t j = 0; j <= up_to; ++j) if (blk_toks[b][1u + j] != out_s[j]) { ok = false; break; }
                    if (ok) return b;
                }
                return n_blks;
            };

            if (!stoch) {
                bool hit_end = true;
                while (acc < K) {
                    uint32_t base = cur_blk * BS;
                    if (blk_toks[cur_blk][1u + acc] == targ[base + acc]) {
                        out_s[acc] = blk_toks[cur_blk][1u + acc];
                        ++acc;
                    } else {
                        if (!b0_done) { b0_acc = acc; b0_done = true; }
                        out_s[acc] = targ[base + acc];
                        uint32_t nb = use_tree ? find_stream_alt(cur_blk, acc) : n_blks;
                        if (nb < n_blks) { cur_blk = nb; ++acc; }
                        else { hit_end = false; break; }
                    }
                }
                if (hit_end) {
                    if (!b0_done) { b0_acc = K; b0_done = true; }
                    out_s[K] = targ[cur_blk * BS + K];
                }
            } else {
                bool hit_end = true;
                while (acc < K) {
                    uint32_t base = cur_blk * BS;
                    auto p_dist = (batch_topk && top_ks[s] >= 1 && (uint32_t)top_ks[s] <= batch_topk) ? build_filtered_dist_from_topk(base + acc, batch_topk, (uint32_t)top_ks[s], temps[s], top_ps[s]) : build_filtered_dist(last_logits(base + acc), SabiConfig::VOCAB_SIZE, temps[s], top_ks[s], top_ps[s], targ[base + acc]);
                    int32_t dtok = blk_toks[cur_blk][1u + acc];
                    float pv = dist_prob(p_dist, dtok);
                    float qv = dist_prob(blk_q[cur_blk][acc], dtok);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rngs[s]) <= ratio) {
                        out_s[acc++] = dtok;
                    } else {
                        if (!b0_done) { b0_acc = acc; b0_done = true; }
                        out_s[acc] = sample_residual(p_dist, blk_q[cur_blk][acc], rngs[s]);
                        uint32_t nb = use_tree ? find_stream_alt(cur_blk, acc) : n_blks;
                        if (nb < n_blks) { cur_blk = nb; ++acc; }
                        else { hit_end = false; break; }
                    }
                }
                if (hit_end) {
                    if (!b0_done) { b0_acc = K; b0_done = true; }
                    auto p_last = (batch_topk && top_ks[s] >= 1 && (uint32_t)top_ks[s] <= batch_topk) ? build_filtered_dist_from_topk(cur_blk * BS + K, batch_topk, (uint32_t)top_ks[s], temps[s], top_ps[s]) : build_filtered_dist(last_logits(cur_blk * BS + K), SabiConfig::VOCAB_SIZE, temps[s], top_ks[s], top_ps[s], targ[cur_blk * BS + K]);
                    out_s[K] = sample_dist(p_last, rngs[s]);
                }
            }

            // Update per-slot Unbiased Martingale calibration
            {
                double* anum = stoch ? slot_acc_num_t_[slot] : slot_acc_num_g_[slot];
                double* cden = stoch ? slot_conf_den_t_[slot] : slot_conf_den_g_[slot];
                uint32_t n_obs = std::min(K, b0_acc + 1u);
                for (uint32_t j = 0; j < n_obs; ++j) {
                    anum[j] = 0.94 * anum[j] + ((j < b0_acc) ? 1.0 : 0.0);
                    cden[j] = 0.94 * cden[j] + raw_conf_s[s][j];
                }
            }

            uint32_t n_commit = acc + 1u;
            win_blks[s] = cur_blk;
            win_commits[s] = n_commit;
            if (cur_blk != s) any_alt_win = true;

            emitted_counts[s] = (int32_t)n_commit;
            if (cur_blk == s && n_commit == BS) {
                gdn_cur_buf_[slot] ^= 1;
                pending_gdn_commit_[slot] = 0;
            } else {
                pending_gdn_commit_[slot] = n_commit;
                pending_gdn_row_off_[slot] = cur_blk * BS;
            }
            slot_seq_len_[slot] = starts[s] + n_commit;
            slot_live_tokens_[slot].push_back(anchor_toks[s]);
            for (uint32_t c = 0u; c + 1u < n_commit; ++c) slot_live_tokens_[slot].push_back(out_s[c]);
            pending_df_row_off_[slot] = cur_blk * BS;
            pending_df_pos_[slot] = starts[s];
            pending_df_cnt_[slot] = n_commit;
            slot_df_len_[slot] = starts[s] + n_commit;
            slot_history_[slot].insert(slot_history_[slot].end(), out_s, out_s + n_commit);

            df_stats_.cycles += 1;
            df_stats_.proposed += K;
            df_stats_.accepted += acc;
            df_stats_.emitted += n_commit;
        }

        // Defer GPU DMA blit of FA KV rows into next encode_flush_all_pending() (0 extra sync submits!)
        if (any_alt_win) {
            for (uint32_t s = 0; s < B_streams; ++s) {
                if (win_blks[s] == s) continue;
                int slot = slots[s];
                pending_fa_blit_br_[slot]  = win_blks[s];
                pending_fa_blit_pos_[slot] = starts[s];
                pending_fa_blit_cnt_[slot] = win_commits[s];
            }
        }
    }

    // Debug trace matching Control 0's exact layer checkpoints!
    void run_debug_trace(const std::vector<int32_t>& prompt) {
        reset_slot(0);
        uint32_t B = (uint32_t)prompt.size();
        int32_t tok = forward_single_slot(0, prompt.data(), B, 0, false, false, false);
        const float* lg = last_logits(0);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(SabiConfig::VOCAB_SIZE);
        for (uint32_t i = 0; i < SabiConfig::VOCAB_SIZE; ++i) top.emplace_back(lg[i], (int32_t)i);
        std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("DEBUG TRACE top1=%d | top5: ", tok);
        for (int i = 0; i < 5; ++i) printf("%d(%.4f) ", top[i].second, top[i].first);
        printf("\n");
    }

    void profile_breakdown(int slot, int32_t anchor_tok) {
        uint32_t start = slot_seq_len_[slot];
        int32_t toks[8];
        for (int i = 0; i < 8; ++i) toks[i] = anchor_tok + i;
        if (dflash_enabled()) dflash2_draft_block(slot, anchor_tok, start);
        forward_single_slot(slot, toks, 8u, start, true, true, true);

        auto bench_ms = [&](auto fn, int iters) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };
        printf("=== SABI-NOEMA-1.5 PROFILE BREAKDOWN ===\n");
        if (dflash_enabled()) {
            double df_ms = bench_ms([&]() { dflash2_draft_block(slot, anchor_tok, start); }, 5);
            printf("dflash2_draft_block (5L Q8_0 + Q8_0 lm_head, B=8): %.2f ms\n", df_ms);
        }
        int32_t toks256[256]; for (int i = 0; i < 256; ++i) toks256[i] = anchor_tok + (i % 64);
        for (uint32_t B : {8u, 16u, 32u, 48u, 64u, 96u, 128u, 192u, 256u}) {
            if (B > ver_b_cap_) continue;
            double ms = bench_ms([&]() { forward_single_slot(slot, toks256, B, start, (B <= 8u), false, (B <= 8u)); }, 3);
            printf("target forward LoopRes R=2 B=%3u (96 visits): %.2f ms (%.2f tok/s if 100%%)\n", B, ms, B * 1000.0 / ms);
        }
        // Numerical parity verification: B=1 vs B=8 vs B=16 (tree) vs B=32 (tree) row-0 logits!
        {
            std::vector<float> ref(SabiConfig::VOCAB_SIZE);
            forward_single_slot(slot, &anchor_tok, 1u, start, true, false, true);
            std::memcpy(ref.data(), last_logits(0), ref.size() * sizeof(float));
            int32_t ref_top1 = static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[0];
            for (uint32_t TB : {8u, 16u, 32u}) {
                int32_t* tk = static_cast<int32_t*>(s_tok_ids_.cpu_ptr);
                int32_t* sl = static_cast<int32_t*>(s_slot_ids_.cpu_ptr);
                uint32_t* ps = static_cast<uint32_t*>(s_pos_ids_.cpu_ptr);
                for (uint32_t i = 0; i < TB; ++i) { tk[i] = (i % 8u == 0u) ? anchor_tok : (anchor_tok + (int32_t)(i % 8u)); sl[i] = slot; ps[i] = start + (i % 8u); }
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                encode_target_loopres(TB, 8u, slot, start, true, false, true, (TB > 8u), 0x0Eu);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                const float* lg = last_logits(0);
                float max_d = 0.0f;
                for (uint32_t v = 0; v < SabiConfig::VOCAB_SIZE; ++v) max_d = std::max(max_d, std::fabs(lg[v] - ref[v]));
                int32_t top1 = static_cast<const int32_t*>(s_out_tok_.cpu_ptr)[0];
                printf("PARITY B=1 vs B=%2u row0: top1=%d(ref=%d) max_abs_diff=%.6f\n", TB, top1, ref_top1, max_d);
            }
        }

        // Prefill B=1024 per-op breakdown!
        {
            constexpr uint32_t PB = 1024u;
            constexpr uint32_t H = SabiConfig::H;
            constexpr uint32_t I = SabiConfig::INTER;
            const auto& L0 = weights_.layers[0]; // GDN
            const auto& L3 = weights_.layers[3]; // FA
            auto run_gpu = [&](auto fn) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_);
                MMCommitTiming tm{}; mm_cmd_submit_and_wait(ctx_, &tm);
                return (tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
            };
            double t_gdn_in  = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L0.gdn.in_proj_all.gpu_addr, 0, s_proj_.gpu_addr, PB, SabiConfig::GDN_IN_ALL_DIM, H, 1u); });
            GdnParams gp{};
            gp.B = PB; gp.toks_per_slot = PB; gp.slot = 0u; gp.row_off = 0u; gp.max_slots = num_slots_;
            gp.conv_dim = SabiConfig::GDN_CONV_DIM; gp.stride_all = SabiConfig::GDN_IN_ALL_DIM;
            gp.conv_stride = gdn_conv_stride_; gp.ssm_stride = gdn_ssm_stride_; gp.eps = SabiConfig::RMS_EPS;
            double t_gdn_cv  = run_gpu([&]() {
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_conv_);
                mm_argtable_set_addr(at_,0,s_proj_.gpu_addr); mm_argtable_set_addr(at_,1,gdn_conv_[0].gpu_addr);
                mm_argtable_set_addr(at_,2,gdn_conv_[0].gpu_addr); mm_argtable_set_addr(at_,3,L0.gdn.conv_w.gpu_addr);
                mm_argtable_set_addr(at_,4,s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_,5,s_gdn_q_.gpu_addr);
                mm_argtable_set_addr(at_,6,s_gdn_k_.gpu_addr); mm_argtable_set_addr(at_,7,s_gdn_v_.gpu_addr);
                mm_argtable_set_addr(at_,8,gpa); mm_argtable_set_addr(at_,9,ver_conv_x_[0].gpu_addr); mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 80u, 1, 1, 128, 1, 1);
            });
            double t_gdn_rec = run_gpu([&]() {
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(ctx_, p_gdn_rec_);
                mm_argtable_set_addr(at_,0,s_gdn_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_gdn_k_.gpu_addr);
                mm_argtable_set_addr(at_,2,s_gdn_v_.gpu_addr); mm_argtable_set_addr(at_,3,s_gdn_gb_.gpu_addr);
                mm_argtable_set_addr(at_,4,gdn_ssm_[0].gpu_addr); mm_argtable_set_addr(at_,5,gdn_ssm_[0].gpu_addr);
                mm_argtable_set_addr(at_,6,s_slot_ids_.gpu_addr); mm_argtable_set_addr(at_,7,s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_,8,gpa); mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 48u, 32u, 1, 128, 1, 1);
            });
            double t_gdn_out = run_gpu([&]() { enc_bf16_linear(s_attn_out_.gpu_addr, L0.gdn.out_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, H, SabiConfig::GDN_V_DIM, 3u); });
            double t_fa_qkv  = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L3.fa.qkv_proj.gpu_addr, 0, s_proj_.gpu_addr, PB, SabiConfig::FA_QKV_DIM, H, 1u); });
            auto make_pf_ap = [&](uint32_t sp) {
                FaAttnParams ap{};
                ap.B = PB; ap.start_pos = sp; ap.slot = slot_kv_base_[0]; ap.q_heads = SabiConfig::FA_Q_HEADS;
                ap.kv_heads = SabiConfig::FA_KV_HEADS; ap.max_ctx = total_kv_tok_; ap.slot_stride = 256u; ap.scale = 0.0625f;
                std::memcpy(ap.slot_kv_base, slot_kv_base_, sizeof(slot_kv_base_));
                return ap;
            };
            double t_fa_attn = run_gpu([&]() {
                FaAttnParams ap = make_pf_ap(3072u);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_);
                mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (PB+31u)>>5, 1, 128, 1, 1);
            });
            double t_fa_bk128_4k = run_gpu([&]() {
                FaAttnParams ap = make_pf_ap(3072u);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_bk128_);
                mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (PB+31u)>>5, 1, 256, 1, 1);
            });
            double t_fa_bk64_16k = run_gpu([&]() {
                FaAttnParams ap = make_pf_ap(15360u);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_);
                mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (PB+31u)>>5, 1, 128, 1, 1);
            });
            double t_fa_bk128_16k = run_gpu([&]() {
                FaAttnParams ap = make_pf_ap(15360u);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_bk128_);
                mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (PB+31u)>>5, 1, 256, 1, 1);
            });
            double t_fa_gqa30_16k = run_gpu([&]() {
                FaAttnParams ap = make_pf_ap(15360u);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_gqa30_);
                mm_argtable_set_addr(at_,0,s_fa_q_.gpu_addr); mm_argtable_set_addr(at_,1,s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_,2,fa_k_cache_[0].gpu_addr); mm_argtable_set_addr(at_,3,fa_v_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_,4,s_attn_out_.gpu_addr); mm_argtable_set_addr(at_,5,mm_push_constants(ctx_,&ap,sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, SabiConfig::FA_KV_HEADS, (PB+4u)/5u, 1, 128, 1, 1);
            });
            double t_mlp_g   = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L0.gate_proj.gpu_addr, 0, s_mlp_g_.gpu_addr, PB, I, H, 1u); });
            double t_mlp_d   = run_gpu([&]() { enc_bf16_linear(s_mlp_g_.gpu_addr, L0.down_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB, H, I, 3u); });
            double t_lr_rt   = run_gpu([&]() { encode_lr_route(PB, 8u); });
            printf("PREFILL B=1024: gdn_in=%.2f(x72=%.0f) gdn_cv=%.2f(x72=%.0f) gdn_rec=%.2f(x72=%.0f) gdn_out=%.2f(x72=%.0f)\n",
                   t_gdn_in, t_gdn_in*72, t_gdn_cv, t_gdn_cv*72, t_gdn_rec, t_gdn_rec*72, t_gdn_out, t_gdn_out*72);
            printf("PREFILL B=1024: fa_4k_bk64=%.2f(%.0f) fa_4k_bk128=%.2f(%.0f) | fa_16k_bk64=%.2f(%.0f) fa_16k_bk128=%.2f(%.0f) fa_16k_gqa30=%.2f(%.0f)\n",
                   t_fa_attn, t_fa_attn*24, t_fa_bk128_4k, t_fa_bk128_4k*24,
                   t_fa_bk64_16k, t_fa_bk64_16k*24, t_fa_bk128_16k, t_fa_bk128_16k*24, t_fa_gqa30_16k, t_fa_gqa30_16k*24);
            printf("PREFILL B=1024: mlp_g=%.2f(x192=%.0f) mlp_d=%.2f(x96=%.0f) lr_rt=%.2f(x9=%.0f)\n",
                   t_mlp_g, t_mlp_g*192, t_mlp_d, t_mlp_d*96, t_lr_rt, t_lr_rt*9);
            if (dflash_enabled()) {
                dflash2_draft_block(slot, anchor_tok, start);
                double df1 = bench_ms([&]() { dflash2_draft_block(slot, anchor_tok, start); }, 5);
                int32_t s64[64]={}; int32_t a64[64]; uint32_t p64[64]; for(int i=0;i<64;++i){s64[i]=i % (int)num_slots_; a64[i]=anchor_tok; p64[i]=start;}
                dflash2_draft_batch(s64, a64, p64, 4u);
                double df4 = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 4u); }, 5);
                double df8 = 0, df16 = 0, df32 = 0, df64 = 0;
                if (num_slots_ >= 8u)  { dflash2_draft_batch(s64, a64, p64, 8u);  df8  = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 8u);  }, 5); }
                if (num_slots_ >= 16u) { dflash2_draft_batch(s64, a64, p64, 16u); df16 = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 16u); }, 5); }
                if (num_slots_ >= 32u) { dflash2_draft_batch(s64, a64, p64, 32u); df32 = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 32u); }, 5); }
                if (num_slots_ >= 64u) {
                    dflash2_draft_batch(s64, a64, p64, 64u, 3u, 8u);
                    df64 = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 64u, 3u, 8u); }, 5);
                    dflash2_draft_batch(s64, a64, p64, 64u, 3u, 4u);
                    double df64_bs4 = bench_ms([&]() { dflash2_draft_batch(s64, a64, p64, 64u, 3u, 4u); }, 5);
                    printf("R10 HYBRID DFLASH2: c1=%.2fms c4=%.2fms c8=%.2fms c16=%.2fms c32=%.2fms c64(K=3,BS8)=%.2fms c64(K=3,BS4)=%.2fms\n", df1, df4, df8, df16, df32, df64, df64_bs4);
                } else {
                    printf("R10 HYBRID DFLASH2: c1=%.2fms c4=%.2fms c8=%.2fms c16=%.2fms c32=%.2fms\n", df1, df4, df8, df16, df32);
                }
            }
            // Decode B=1 vs B=8 breakdown!
            for (uint32_t DB : {1u, 8u}) {
                double d_in = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L0.gdn.in_proj_all.gpu_addr, 0, s_proj_.gpu_addr, DB, SabiConfig::GDN_IN_ALL_DIM, H, 1u); });
                double d_gu = run_gpu([&]() {
                    Bf16GemvParams p{DB, I, H, 1u};
                    mm_enc_set_pipeline(ctx_, (DB == 8u) ? p_bf16_gu_mb8_ : p_bf16_gu_mb_);
                    mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr); mm_argtable_set_addr(at_, 1, L0.gate_proj.gpu_addr);
                    mm_argtable_set_addr(at_, 2, L0.up_proj.gpu_addr); mm_argtable_set_addr(at_, 3, s_mlp_g_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (I + 3u) >> 2, (DB + 7u) >> 3, 1, 128, 1, 1);
                });
                double d_dn = run_gpu([&]() { enc_bf16_linear(s_mlp_g_.gpu_addr, L0.down_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, DB, H, I, 3u); });
                double d_lm = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, DB, SabiConfig::VOCAB_SIZE, H, 0u); });
                double d_l0 = run_gpu([&]() { encode_one_layer(0, 1, DB, DB, 0, start, false); });
                double d_l3 = run_gpu([&]() { encode_one_layer(3, 1, DB, DB, 0, start, false); });
                double d_p0 = run_gpu([&]() { for (int l=0; l<16; ++l) encode_one_layer(l, 1, DB, DB, 0, start, false); });
                double d_c1 = run_gpu([&]() { for (int l=16; l<48; ++l) encode_one_layer(l, 1, DB, DB, 0, start, false); });
                double d_co = run_gpu([&]() { for (int l=48; l<64; ++l) encode_one_layer(l, 1, DB, DB, 0, start, false); });
                double d_lr = run_gpu([&]() { for (uint32_t s=0; s<9; ++s) { encode_lr_store(DB, s); encode_lr_route(DB, s); } });
                double d_am = run_gpu([&]() { enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, DB); });
                printf("DECODE B=%u: in=%.3f gu=%.3f dn=%.3f lm=%.3f | L0=%.3f L3=%.3f | Pre16=%.1f Core32=%.1f Coda16=%.1f LR9=%.2f Argmax=%.2f\n",
                       DB, d_in, d_gu, d_dn, d_lm, d_l0, d_l3, d_p0, d_c1, d_co, d_lr, d_am);
            }
            // Concise Move 37 R4 Profile (Prefill B=2048 + WY NAX GDN + Split-KV FA)
            {
                constexpr uint32_t PB2 = 2048u;
                double p2_in = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L0.gdn.in_proj_all.gpu_addr, 0, s_proj_.gpu_addr, PB2, SabiConfig::GDN_IN_ALL_DIM, H, 1u); });
                double p2_mg = run_gpu([&]() { enc_bf16_linear(s_norm_.gpu_addr, L0.gate_proj.gpu_addr, 0, s_mlp_g_.gpu_addr, PB2, I, H, 1u); });
                double p2_md = run_gpu([&]() { enc_bf16_linear(s_mlp_g_.gpu_addr, L0.down_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, PB2, H, I, 3u); });
                printf("PREFILL B=2048 (128x128): gdn_in=%.2f(%.1f/1k) mlp_g=%.2f(%.1f/1k) mlp_d=%.2f(%.1f/1k)\n",
                       p2_in, p2_in*0.5, p2_mg, p2_mg*0.5, p2_md, p2_md*0.5);
                std::vector<int32_t> p2048(2048, 100);
                auto tc0 = std::chrono::steady_clock::now();
                forward_single_slot(0, p2048.data(), 2048u, 0u, false, false, false);
                double t_full2k = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                printf("FULL_2048_CHUNK=%.1fms (%.1f tok/s)\n", t_full2k, 2048000.0 / t_full2k);
                double t_zero = run_gpu([&]() { encode_gdn_zero_slot(0); });
                printf("GPU_ZERO_SLOT_72_GDN=%.3fms (220.4 MiB)\n", t_zero);
                if (prefill_chunk_ >= 2560u) {
                    std::vector<int32_t> p2560(2560, 100);
                    auto tc1 = std::chrono::steady_clock::now();
                    forward_single_slot(0, p2560.data(), 2560u, 0u, false, false, false);
                    double t_full2560 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc1).count();
                    printf("FULL_2560_CHUNK=%.1fms (%.1f tok/s)\n", t_full2560, 2560000.0 / t_full2560);
                }
                if (prefill_chunk_ >= 4096u) {
                    std::vector<int32_t> p4096(4096, 100);
                    auto tc2 = std::chrono::steady_clock::now();
                    forward_single_slot(0, p4096.data(), 4096u, 0u, false, false, false);
                    double t_full4096 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc2).count();
                    printf("FULL_4096_CHUNK=%.1fms (%.1f tok/s)\n", t_full4096, 4096000.0 / t_full4096);
                }
            }
        }
    }

private:
    void build_visit_maps() {
        uint32_t gi = 0, fi = 0;
        // Pass 1: physical layers 0..63
        for (int l = 0; l < (int)SabiConfig::NUM_LAYERS; ++l) {
            if (!SabiConfig::is_full_attn(l)) gdn_vid_p1_[l] = gi++;
            else fa_vid_p1_[l] = fi++;
        }
        // Pass 2: physical layers 16..47 -> virtual GDN 48..71, FA 16..23
        for (int l = (int)SabiConfig::LOOP_START; l < (int)SabiConfig::LOOP_END; ++l) {
            if (!SabiConfig::is_full_attn(l)) gdn_vid_p2_[l] = gi++;
            else fa_vid_p2_[l] = fi++;
        }
    }

    void alloc_runtime_buffers(bool has_dflash) {
        constexpr uint32_t H = SabiConfig::H;
        constexpr uint32_t I = SabiConfig::INTER;
        constexpr uint32_t V = SabiConfig::VOCAB_SIZE;
        const uint32_t MAX_B = prefill_chunk_;

        const uint32_t tree_br_cap = std::min(std::max(4u, num_slots_), 32u);
        const uint32_t ver_b_cap   = ver_b_cap_;
        // Move 37 R10: Elastic Contiguous Global KV Pool [4, total_kv_tok_, 256] BF16 (24.0 GiB lazy vs 96.0 GiB!)
        fa_kv_stride_ = SabiConfig::FA_HEAD_DIM;
        for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
            fa_k_cache_[v] = kv_arena_->alloc((size_t)SabiConfig::FA_KV_HEADS * total_kv_tok_ * SabiConfig::FA_HEAD_DIM * 2);
            fa_v_cache_[v] = kv_arena_->alloc((size_t)SabiConfig::FA_KV_HEADS * total_kv_tok_ * SabiConfig::FA_HEAD_DIM * 2);
            s_tree_k_[v]   = s_arena_->alloc((size_t)tree_br_cap * SabiConfig::FA_KV_HEADS * 8u * SabiConfig::FA_HEAD_DIM * 2);
            s_tree_v_[v]   = s_arena_->alloc((size_t)tree_br_cap * SabiConfig::FA_KV_HEADS * 8u * SabiConfig::FA_HEAD_DIM * 2);
        }

        // 72 virtual GDN states (unified [2 * num_slots_] ping-pong for zero-copy per-stream rollback!)
        // Default lazy kv_arena_ (zero boot cost, GPU-zeroed via zero_buf_u4 on first slot use -> natural dual-die striping!).
        MetalArena* gdn_arena = eager_gdn_ ? s_arena_.get() : kv_arena_.get();
        gdn_conv_stride_ = 3u * SabiConfig::GDN_CONV_DIM;
        gdn_ssm_stride_  = SabiConfig::GDN_V_HEADS * SabiConfig::GDN_HEAD_DIM * SabiConfig::GDN_HEAD_DIM;
        for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
            gdn_conv_[v] = gdn_arena->alloc((size_t)(2u * num_slots_) * gdn_conv_stride_ * 2);
            gdn_ssm_[v]  = gdn_arena->alloc((size_t)(2u * num_slots_) * gdn_ssm_stride_ * 4);
            // Per-visit verify save buffers sized to runtime ver_b_cap (<=256)
            ver_conv_x_[v] = s_arena_->alloc((size_t)ver_b_cap * SabiConfig::GDN_CONV_DIM * 2);
            ver_q_[v]      = s_arena_->alloc((size_t)ver_b_cap * SabiConfig::GDN_Q_DIM * 2);
            ver_k_[v]      = s_arena_->alloc((size_t)ver_b_cap * SabiConfig::GDN_K_DIM * 2);
            ver_v_[v]      = s_arena_->alloc((size_t)ver_b_cap * SabiConfig::GDN_V_DIM * 2);
            ver_gb_[v]     = s_arena_->alloc((size_t)ver_b_cap * SabiConfig::GDN_V_HEADS * 8);
        }

        // Main activations (4-slot rotating input ring for MTL4 waitForEvent zero-bubble CB chaining!)
        s_tok_ids_  = s_arena_->alloc(4ull * MAX_B * sizeof(int32_t));
        s_slot_ids_ = s_arena_->alloc(4ull * MAX_B * sizeof(int32_t));
        s_pos_ids_  = s_arena_->alloc(4ull * MAX_B * sizeof(uint32_t));
        s_hidden_   = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_norm_     = s_arena_->alloc((size_t)MAX_B * H * 2);
        s_proj_     = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_IN_ALL_DIM * 2); // covers both GDN 16480 & FA 14336!
        s_gdn_q_    = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_Q_DIM * 2);
        s_gdn_k_    = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_K_DIM * 2);
        s_gdn_v_    = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_V_DIM * 2);
        s_gdn_gb_   = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_V_HEADS * 8);
        s_gdn_y_    = s_arena_->alloc((size_t)MAX_B * SabiConfig::GDN_V_DIM * 2);
        s_attn_out_ = s_arena_->alloc((size_t)MAX_B * SabiConfig::FA_O_IN_DIM * 2);
        s_fa_q_     = s_arena_->alloc((size_t)MAX_B * SabiConfig::FA_O_IN_DIM * 2);
        s_fa_gate_  = s_arena_->alloc((size_t)MAX_B * SabiConfig::FA_O_IN_DIM * 2);
        s_mlp_g_        = s_arena_->alloc((size_t)MAX_B * I * 2);
        s_mlp_u_        = s_arena_->alloc((size_t)MAX_B * I * 2);
        s_sk_part_      = s_arena_->alloc(4ull * 64ull * I * sizeof(float)); // 17.8 MB Split-K partials (covers B=128 Q4 & B=64 BF16!)
        s_sk_part2_     = s_arena_->alloc(4ull * 64ull * I * sizeof(float)); // 17.8 MB for fused Split-K gate+up+SiLU!
        s_gdn_conv_tmp_ = s_arena_->alloc(3ull * SabiConfig::GDN_CONV_DIM * 2);

        // LoopRes R=2 banks (17 sources: pre + 8 pass-1 + 8 pass-2)
        s_lr_bank_      = s_arena_->alloc(17ull * MAX_B * H * 2);
        s_lr_norm_bank_ = s_arena_->alloc(17ull * MAX_B * H * 4);
        s_lr_z_         = s_arena_->alloc((size_t)MAX_B * SabiConfig::LOOPRES_QRANK * 4);

        // Logits + argmax (sized to runtime ver_b_cap = max(32, num_slots_ * 8))
        uint32_t chunks = (V + 1023u) / 1024u;
        s_logits_     = s_arena_->alloc((size_t)ver_b_cap * V * sizeof(float));
        s_part_val_   = s_arena_->alloc((size_t)ver_b_cap * chunks * sizeof(float));
        s_part_val2_  = s_arena_->alloc((size_t)ver_b_cap * chunks * sizeof(float));
        s_part_idx_   = s_arena_->alloc((size_t)ver_b_cap * chunks * sizeof(int32_t));
        s_out_tok_    = s_arena_->alloc((size_t)ver_b_cap * sizeof(int32_t));
        s_out_margin_   = s_arena_->alloc((size_t)ver_b_cap * sizeof(float));
        s_topk_out_val_ = s_arena_->alloc((size_t)ver_b_cap * 64ull * sizeof(float));
        s_topk_out_id_  = s_arena_->alloc((size_t)ver_b_cap * 64ull * sizeof(int32_t));

        // DFlash2 buffers
        if (has_dflash) {
            df_kv_stride_ = DF_RING * SabiConfig::DF_KV_HEADS * SabiConfig::DF_HEAD_DIM;
            for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
                df_k_ring_[l] = gdn_arena->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
                df_v_ring_[l] = gdn_arena->alloc((size_t)num_slots_ * df_kv_stride_ * 2);
            }
            for (int k = 0; k < 5; ++k) s_df_cap_h_[k] = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_concat_   = s_arena_->alloc((size_t)MAX_B * 5u * H * 2);
            s_df_ctx_proj_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_norm_ = s_arena_->alloc((size_t)MAX_B * H * 2);
            s_df_ctx_kv_   = s_arena_->alloc((size_t)MAX_B * SabiConfig::DF_KV_DIM * 2);

            const uint32_t DF_MAX_B = std::max(32u, num_slots_ * SabiConfig::DF_BLOCK);
            const uint32_t DF_MAX_K = std::min(224u, std::max(28u, num_slots_ * (SabiConfig::DF_BLOCK - 1u)));
            s_df_h_            = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_res_          = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_norm_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_cproj_        = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_CONV_PROJ * 2);
            s_df_cout_         = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_branch_       = s_arena_->alloc((size_t)DF_MAX_B * H * 2);
            s_df_q_            = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_Q_DIM * 2);
            s_df_q_rot_        = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_Q_DIM * 2);
            s_df_k_            = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_KV_DIM * 2);
            s_df_k_rot_        = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_KV_DIM * 2);
            s_df_v_            = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_KV_DIM * 2);
            s_df_aout_         = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_Q_DIM * 2);
            s_df_mlp_          = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_INTER * 2);
            s_df_mlp_u_        = s_arena_->alloc((size_t)DF_MAX_B * SabiConfig::DF_INTER * 2);
            s_df_pred_h_       = s_arena_->alloc((size_t)DF_MAX_K * H * 2);
            s_df_pos_ids_      = s_arena_->alloc((size_t)DF_MAX_B * sizeof(uint32_t));
            s_df_stream_slots_ = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(int32_t));
            s_df_ctx_ends_     = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
            s_df_ctx_starts_   = s_arena_->alloc((size_t)MAX_SLOTS * sizeof(uint32_t));
            s_df_ing_rows_     = s_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
            s_df_ing_slots_    = s_arena_->alloc((size_t)MAX_B * sizeof(int32_t));
            s_df_ing_pos_      = s_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
            s_df_logits_       = s_arena_->alloc((size_t)DF_MAX_K * V * sizeof(float));
            s_df_topk_val_     = s_arena_->alloc((size_t)DF_MAX_K * SabiConfig::DF_SEL_TOPK * sizeof(float));
            s_df_topk_id_      = s_arena_->alloc((size_t)DF_MAX_K * SabiConfig::DF_SEL_TOPK * sizeof(int32_t));
            s_df_topk_pv_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(float));
            s_df_topk_pi_      = s_arena_->alloc((size_t)DF_MAX_K * chunks * 16u * sizeof(int32_t));
            s_df_sel_h_        = s_arena_->alloc((size_t)DF_MAX_K * SabiConfig::DF_SEL_RANK * 2);
        }
    }

    // Dispatch helpers
    void enc_rms_norm(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D) {
        RmsNormParams p{B, D, SabiConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm_);
        mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
        mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void enc_bf16_linear(uint64_t x, uint64_t w, uint64_t aux, uint64_t y, uint32_t B, uint32_t N, uint32_t K, uint32_t flags) {
        if (B == 1u) {
            Bf16GemvParams p{1u, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_b1_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, 1, 1, 64, 1, 1);
        } else if (B >= 4u && B <= 8u && N <= 2048u && K >= 4096u && (K & 127u) == 0u && (N & 3u) == 0u) {
            // Move 37 R4: Zero-TG-SRAM Direct Split-K=8 BN=16 BF16 NAX for skinny conv_proj [1280, 5120] (1.74x faster!)
            constexpr uint32_t SK = 8u;
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, SK};
            uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
            mm_enc_set_pipeline(ctx_, p_bf16_dir_sk_m8_n16_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 15u) >> 4, 1, SK, 128, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_bf16_sk_reduce_);
            mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (B * N) >> 2, 1, 1, 256, 1, 1);
        } else if (B <= 8u && (!use_nax_m8_ || B < 4u)) {
            Bf16GemvParams p{B, N, K, flags};
            // R8 A/B: gemv_bf16_mb wins on 80C M5 Ultra (-1.05ms @ B=8); gemv_bf16_mb8 wins on 40C M5 Max (-0.6ms)
            mm_enc_set_pipeline(ctx_, (!is_ultra_ && B == 8u) ? p_bf16_mb8_ : p_bf16_mb_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B <= 8u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m8_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, 1, 1, 128, 1, 1);
        } else if (B <= 16u && (K & 63u) == 0u) {
            if (N <= 6144u && K >= 6144u && (N & 3u) == 0u) {
                uint32_t SK = (K >= 12288u) ? 8u : 6u; // R4+R9: bank-free LDS=72 + hoisted prefetch (-4.2ms @ B=16!)
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, SK};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_bf16_tg_db_sk_m16_r9_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 31u) >> 5, 1, SK, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_bf16_sk_reduce_);
                mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, aux ? aux : y);
                mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (B * N) >> 2, 1, 1, 256, 1, 1);
            } else {
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
                mm_enc_set_pipeline(ctx_, p_bf16_tg_db_m16_r9_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 31u) >> 5, 1, 1, 256, 1, 1);
            }
        } else if (B <= 32u && (K & 63u) == 0u) {
            if (B <= 32u && N <= 6144u && K >= 6144u && (N & 3u) == 0u) {
                uint32_t SK = (K >= 12288u) ? 8u : 6u; // R4+R9: bank-free LDS=72 + hoisted prefetch (sub-100ms @ B=32!)
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, SK};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_bf16_tg_db_sk_m32_r9_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 31u) >> 5, 1, SK, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_bf16_sk_reduce_);
                mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, aux ? aux : y);
                mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (B * N) >> 2, 1, 1, 256, 1, 1);
            } else {
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
                mm_enc_set_pipeline(ctx_, p_bf16_tg_db_m32_r9_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 31u) >> 5, (B + 31u) >> 5, 1, 256, 1, 1);
            }
        } else if (B <= 64u && (K & 127u) == 0u) {
            // Move 37 R8 Hardware-Auto-Scaled B=33..64 Dispatch:
            //   - Narrow N<=6144: 0-KB Direct-Device Split-K dir_sk_m64_n64 (SK=4/2 on 80C Ultra -> 111.7/115.3ms; SK=2 on 40C Max)
            //   - Wide N>6144: M5 Ultra (80C) uses single-pass gy=1 64x64 (1x weight DRAM read, -47ms vs tg_db_m32!),
            //     while M5 Max (40C) uses double-buffered tg_db_m32 (-10..-14ms on 40C!).
            if (N <= 6144u && K >= 6144u && (N & 3u) == 0u) {
                uint32_t SK = is_ultra_ ? ((K >= 12288u) ? 4u : 2u) : 2u;
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, SK};
                uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
                mm_enc_set_pipeline(ctx_, p_bf16_dir_sk_m64_n64_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, 1, SK, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_bf16_sk_reduce_);
                mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, aux ? aux : y);
                mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_threads(ctx_, (B * N) >> 2, 1, 1, 256, 1, 1);
            } else if (is_ultra_) {
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
                MMPipeline* pso = (N <= 6144u) ? p_bf16_nax_64x32_ : p_bf16_nax_64x64_;
                uint32_t bn = (N <= 6144u) ? 32u : 64u;
                mm_enc_set_pipeline(ctx_, pso);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + bn - 1u) / bn, 1, 1, 128, 1, 1);
            } else {
                Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
                mm_enc_set_pipeline(ctx_, p_bf16_tg_db_m32_r9_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (N + 31u) >> 5, (B + 31u) >> 5, 1, 256, 1, 1);
            }
        } else if (B <= 256u) {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
            if (is_ultra_ && B > 128u && N > 6144u) {
                mm_enc_set_pipeline(ctx_, p_bf16_swiz_64x128_);
                mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
                mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
                return;
            }
            MMPipeline* pso; uint32_t bm = 128u, bn = 64u;
            if (is_ultra_ && B > 64u && B <= 256u && N <= 6144u) {
                pso = p_bf16_nax_128x32_; bm = 128u; bn = 32u;
            }
            else if (B <= 64u)  { pso = p_bf16_nax_64x64_;  bm = 64u;  bn = 64u; }
            else if (B <= 96u)  { pso = p_bf16_nax_96x64_;  bm = 96u;  bn = 64u; }
            else if (B <= 128u) { pso = p_bf16_nax_128x64_; bm = 128u; bn = 64u; }
            else if (B <= 192u) { pso = p_bf16_nax_96x64_;  bm = 96u;  bn = 64u; }
            else                { pso = p_bf16_nax_128x64_; bm = 128u; bn = 64u; }
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + bn - 1u) / bn, (B + bm - 1u) / bm, 1, 128, 1, 1);
        } else {
            Bf16NaxParams p{(int32_t)B, (int32_t)N, (int32_t)K, flags, 1u};
            mm_enc_set_pipeline(ctx_, p_bf16_swiz_128x128_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, aux ? aux : y); mm_argtable_set_addr(at_, 3, y);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (B + 127u) >> 7, (N + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_q4_linear(uint64_t x, const Q4Linear& w, uint64_t aux, uint64_t y, uint32_t B, uint32_t flags) {
        Q8GemvParams p{B, w.N, w.K, flags};
        if (B <= 3u || (w.K & 127u) != 0u) {
            mm_enc_set_pipeline(ctx_, p_q4_mb_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (B > 16u && (B > 64u || w.N > 17408u) && (w.N & 3u) == 0u) {
            // Move 37 R9 Pareto Winner: 8.5 KiB 3-TG/core Explicit-SG Q4_0 NAX (c4 -14.5%, c8 -8.7%, c16 -16.9%, c32 17.2ms!)
            mm_enc_set_pipeline(ctx_, p_q4_3tg_r9_);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + 63u) >> 6, 1, 128, 1, 1);
        } else if (B <= 64u && w.N <= 17408u && w.K >= 4096u && (w.N & 3u) == 0u) {
            uint32_t sk = (w.N <= 1024u) ? 8u : ((w.N <= 5120u && w.K >= 12288u) ? ((B <= 32u) ? 8u : 4u) : ((w.N <= 5120u) ? ((B <= 32u) ? 6u : 4u) : 2u));
            Bf16NaxParams sp{(int32_t)B, (int32_t)w.N, (int32_t)w.K, flags, sk};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            MMPipeline* pso = (B <= 8u) ? p_q4_bn32_sk_m8_ : ((B <= 16u) ? p_q4_bn32_sk_m16_ : ((B <= 32u) ? p_q4_bn32_sk_m32_ : p_q4_bn32_sk_m64_));
            uint32_t bm = (B <= 8u) ? 8u : ((B <= 16u) ? 16u : ((B <= 32u) ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, s_sk_part_.gpu_addr);
            mm_argtable_set_addr(at_, 4, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, sk, 128, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_bf16_sk_reduce_);
            mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, aux ? aux : y);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * w.N) >> 2, 1, 1, 256, 1, 1);
        } else {
            MMPipeline* pso = (B <= 8u) ? p_q4_bn32_m8_ : ((B <= 16u) ? p_q4_bn32_m16_ : ((B <= 32u) ? p_q4_bn32_m32_ : p_q4_bn32_m64_));
            uint32_t bm = (B <= 8u) ? 8u : ((B <= 16u) ? 16u : ((B <= 32u) ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, w.s.gpu_addr); mm_argtable_set_addr(at_, 3, aux ? aux : y);
            mm_argtable_set_addr(at_, 4, y); mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (w.N + 31u) >> 5, (B + bm - 1u) / bm, 1, 128, 1, 1);
        }
    }

    void enc_q4_gu_silu(uint64_t x, const Q4Linear& wg, const Q4Linear& wu, uint64_t y, uint32_t B) {
        if (B <= 3u) {
            Q8GemvParams p{B, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_gu_mb_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr); mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr); mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, y); mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, 1, 1, 128, 1, 1);
        } else if (B > 64u && (wg.K & 127u) == 0u && (wg.N & 3u) == 0u) {
            Q8GemvParams p{B, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_gu_3tg_r9_);
            mm_argtable_set_addr(at_, 0, x);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr); mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr); mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, y); mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (wg.N + 15u) >> 4, (B + 63u) >> 6, 1, 128, 1, 1);
        } else if (B <= 64u && (wg.K & 127u) == 0u && (wg.N & 3u) == 0u) {
            constexpr uint32_t sk = 2u;
            Bf16NaxParams sp{(int32_t)B, (int32_t)wg.N, (int32_t)wg.K, 1u, sk};
            uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
            MMPipeline* pso = (B <= 8u) ? p_q4_bn32_sk_m8_ : ((B <= 16u) ? p_q4_bn32_sk_m16_ : ((B <= 32u) ? p_q4_bn32_sk_m32_ : p_q4_bn32_sk_m64_));
            uint32_t bm = (B <= 8u) ? 8u : ((B <= 16u) ? 16u : ((B <= 32u) ? 32u : 64u));
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, wg.s.gpu_addr); mm_argtable_set_addr(at_, 3, s_sk_part_.gpu_addr);
            mm_argtable_set_addr(at_, 4, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (wg.N + 31u) >> 5, (B + bm - 1u) / bm, sk, 128, 1, 1);
            mm_argtable_set_addr(at_, 1, wu.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, wu.s.gpu_addr); mm_argtable_set_addr(at_, 3, s_sk_part2_.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (wg.N + 31u) >> 5, (B + bm - 1u) / bm, sk, 128, 1, 1);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_silu_);
            mm_argtable_set_addr(at_, 0, s_sk_part_.gpu_addr); mm_argtable_set_addr(at_, 1, s_sk_part2_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (B * wg.N) >> 2, 1, 1, 256, 1, 1);
        } else {
            enc_q4_linear(x, wg, 0, y, B, 1u);
            enc_q4_linear(x, wu, 0, s_df_mlp_u_.gpu_addr, B, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * wg.N};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, y);
            mm_argtable_set_addr(at_, 1, s_df_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, y);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits, uint64_t out_tok, uint64_t out_margin, uint32_t B) {
        uint32_t V = SabiConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        ArgmaxParams p{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax1_);
        mm_argtable_set_addr(at_, 0, logits); mm_argtable_set_addr(at_, 1, s_part_val_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_idx_.gpu_addr); mm_argtable_set_addr(at_, 3, s_part_val2_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
        mm_enc_set_pipeline(ctx_, p_argmax2_);
        mm_argtable_set_addr(at_, 0, s_part_val_.gpu_addr); mm_argtable_set_addr(at_, 1, s_part_idx_.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_part_val2_.gpu_addr); mm_argtable_set_addr(at_, 3, out_tok);
        mm_argtable_set_addr(at_, 4, out_margin); mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    // Move 37 R5: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
    // Aliases s_mlp_g_ / s_mlp_u_ (71.3 MB each, idle after lm_head -> 0.00 MB extra RSS!)
    void enc_topk_f32(uint64_t logits, uint32_t B, uint32_t K) {
        uint32_t V = SabiConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) / 1024u;
        struct { uint32_t B, V, K, chunks; } tp{B, V, K, chunks};
        uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
        uint64_t part_v = s_mlp_g_.gpu_addr;
        uint64_t part_i = s_mlp_u_.gpu_addr;
        mm_enc_set_pipeline(ctx_, p_topk_s1_);
        mm_argtable_set_addr(at_, 0, logits);
        mm_argtable_set_addr(at_, 1, part_v);
        mm_argtable_set_addr(at_, 2, part_i);
        mm_argtable_set_addr(at_, 3, tpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_topk_s2_);
        mm_argtable_set_addr(at_, 0, part_v);
        mm_argtable_set_addr(at_, 1, part_i);
        mm_argtable_set_addr(at_, 2, s_topk_out_val_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_topk_out_id_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_out_tok_.gpu_addr);
        mm_argtable_set_addr(at_, 5, tpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

        // Encode one decoder layer (physical layer l, pass_idx=1 or 2)
    // toks_per_slot: B (single-slot prefill/c1), 1 (AR multi-slot), or 8 (batched c2..c4 DFlash2 verify!)
    void encode_one_layer(int l, int pass_idx, uint32_t B, uint32_t toks_per_slot, int slot,
                          uint32_t start_pos, bool verify_mode, bool tree_mode = false, uint64_t alt_mask = 0ull,
                          const VarSlotLayout* var_lay = nullptr, uint64_t inp_row_off = 0ull,
                          PrefixSlot* mid_snap = nullptr, uint32_t mid_len = 0u) {
        constexpr uint32_t H = SabiConfig::H;
        constexpr uint32_t I = SabiConfig::INTER;
        const auto& L = weights_.layers[l];
        bool single_slot = (var_lay == nullptr && toks_per_slot == B);
        if (tree_mode && alt_mask == 0ull) alt_mask = 0x0Eull; // default: blk 0 primary, blk 1..3 alt
        uint64_t sl_addr = s_slot_ids_.gpu_addr + inp_row_off * sizeof(int32_t);
        uint64_t ps_addr = s_pos_ids_.gpu_addr  + inp_row_off * sizeof(uint32_t);

        // 1. Input RMSNorm
        enc_rms_norm(s_hidden_.gpu_addr, L.attn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (!L.is_full) {
            uint32_t vid = (pass_idx == 1) ? gdn_vid_p1_[l] : gdn_vid_p2_[l];
            uint64_t in_mask = 0ull;
            for (uint32_t s = 0; s < num_slots_; ++s) if (gdn_cur_buf_[s]) in_mask |= (1ull << s);
            uint64_t out_mask = verify_mode ? (~in_mask) : in_mask;
            uint32_t gflags = (verify_mode ? 1u : 0u) | (tree_mode ? 2u : 0u);
            uint32_t n_streams = var_lay ? var_lay->n_streams : (B / toks_per_slot);

            // Fused in_proj_all [B, 16480]
            enc_bf16_linear(s_norm_.gpu_addr, L.gdn.in_proj_all.gpu_addr, 0, s_proj_.gpu_addr,
                            B, SabiConfig::GDN_IN_ALL_DIM, H, 1u);
            bool do_mid = (mid_snap != nullptr && single_slot && !verify_mode && mid_len >= 64u && mid_len < B);
            if (do_mid) mm_enc_blit_barrier(ctx_);
            else mm_enc_barrier(ctx_);

            if (do_mid) {
                // Zero-dispatch exact mid-chunk conv_state snapshot: rows [mid_len-3 .. mid_len-1] of s_proj_!
                for (uint32_t k = 0; k < 3u; ++k) {
                    size_t src_r = (size_t)(mid_len - 3u + k) * SabiConfig::GDN_IN_ALL_DIM * 2;
                    size_t dst_r = (size_t)k * SabiConfig::GDN_CONV_DIM * 2;
                    mm_enc_copy_buf(ctx_, s_proj_.buf, s_proj_.offset + src_r,
                                    mid_snap->gdn_conv[vid].buf, mid_snap->gdn_conv[vid].offset + dst_r,
                                    (size_t)SabiConfig::GDN_CONV_DIM * 2);
                }
            }

            GdnParams gp{};
            gp.in_buf_mask = in_mask;
            gp.out_buf_mask = out_mask;
            gp.alt_mask = tree_mode ? alt_mask : 0ull;
            gp.B = B; gp.toks_per_slot = toks_per_slot; gp.slot = (uint32_t)slot; gp.row_off = 0u;
            gp.max_slots = num_slots_; gp.conv_dim = SabiConfig::GDN_CONV_DIM; gp.stride_all = SabiConfig::GDN_IN_ALL_DIM;
            gp.conv_stride = gdn_conv_stride_; gp.ssm_stride = gdn_ssm_stride_; gp.eps = SabiConfig::RMS_EPS;
            gp.gdn_flags = gflags;
            if (var_lay) {
                gp.var_rows = 1u;
                for (uint32_t vi = 0; vi < var_lay->n_streams; ++vi) {
                    gp.stream_off[vi] = var_lay->off[vi];
                    gp.stream_cnt[vi] = var_lay->cnt[vi];
                }
            }
            uint64_t q_dst  = verify_mode ? ver_q_[vid].gpu_addr  : s_gdn_q_.gpu_addr;
            uint64_t k_dst  = verify_mode ? ver_k_[vid].gpu_addr  : s_gdn_k_.gpu_addr;
            uint64_t v_dst  = verify_mode ? ver_v_[vid].gpu_addr  : s_gdn_v_.gpu_addr;
            uint64_t gb_dst = verify_mode ? ver_gb_[vid].gpu_addr : s_gdn_gb_.gpu_addr;
            uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));

            bool use_conv_pf = (single_slot && !verify_mode && B >= 64u);
            if (use_conv_pf) {
                mm_enc_set_pipeline(ctx_, p_gdn_conv_pf_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, s_gdn_conv_tmp_.gpu_addr);
                mm_argtable_set_addr(at_, 3, L.gdn.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, q_dst);
                mm_argtable_set_addr(at_, 5, k_dst);
                mm_argtable_set_addr(at_, 6, v_dst);
                mm_argtable_set_addr(at_, 7, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 80u, (B + 31u) >> 5, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_conv_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, gdn_conv_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, L.gdn.conv_w.gpu_addr);
                mm_argtable_set_addr(at_, 4, sl_addr);
                mm_argtable_set_addr(at_, 5, q_dst);
                mm_argtable_set_addr(at_, 6, k_dst);
                mm_argtable_set_addr(at_, 7, v_dst);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_argtable_set_addr(at_, 9, ver_conv_x_[vid].gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 80u, n_streams, 1, 128, 1, 1);
            }

            mm_enc_set_pipeline(ctx_, p_gdn_gb_);
            mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gdn.A_log.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.dt_bias.gpu_addr);
            mm_argtable_set_addr(at_, 3, gb_dst);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B >= 64u) ? ((B + 7u) >> 3) : B, 1, 1, 64, 1, 1);
            if (use_conv_pf) mm_enc_blit_barrier(ctx_);
            else mm_enc_barrier(ctx_);
            if (use_conv_pf) {
                uint32_t out_slot = (uint32_t)slot + (((out_mask >> slot) & 1ull) ? num_slots_ : 0u);
                mm_enc_copy_buf(ctx_, s_gdn_conv_tmp_.buf, s_gdn_conv_tmp_.offset,
                                gdn_conv_[vid].buf, gdn_conv_[vid].offset + (size_t)out_slot * gdn_conv_stride_ * 2,
                                (size_t)gdn_conv_stride_ * 2);
            }

            // GDN Recurrence: Chunked WY NAX for prefill B >= 64 (0 extra arena bytes, aliases s_mlp_g_/s_mlp_u_!)
            // Move 37 R10: When do_mid is active, run WY on [0..mid_len), snapshot gdn_ssm_[vid], then advance [mid_len..B) via 4dv!
            if (single_slot && !verify_mode && B >= 64u) {
                uint32_t B_wy = do_mid ? mid_len : B;
                uint32_t nch = (B_wy + 31u) >> 5;
                uint64_t tot = (uint64_t)nch * SabiConfig::GDN_V_HEADS;
                uint64_t blk_b = tot * 4096ull * 2ull;
                uint64_t w_addr    = s_mlp_g_.gpu_addr;
                uint64_t u_addr    = w_addr + blk_b;
                uint64_t p_addr    = u_addr + blk_b;
                uint64_t gend_addr = p_addr + tot * 1024ull * 2ull;
                uint64_t qs_addr   = s_mlp_u_.gpu_addr;
                uint64_t ks_addr   = qs_addr + blk_b;
                GdnWyParams wp{in_mask, out_mask, B_wy, nch, (uint32_t)slot, num_slots_, gdn_ssm_stride_, 0u};
                uint64_t wpa = mm_push_constants(ctx_, &wp, sizeof(wp));
                mm_enc_set_pipeline(ctx_, p_gdn_wy1_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, w_addr);
                mm_argtable_set_addr(at_, 5, u_addr);
                mm_argtable_set_addr(at_, 6, qs_addr);
                mm_argtable_set_addr(at_, 7, ks_addr);
                mm_argtable_set_addr(at_, 8, p_addr);
                mm_argtable_set_addr(at_, 9, gend_addr);
                mm_argtable_set_addr(at_, 10, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::GDN_V_HEADS, nch, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_gdn_wy2_);
                mm_argtable_set_addr(at_, 0, w_addr);
                mm_argtable_set_addr(at_, 1, u_addr);
                mm_argtable_set_addr(at_, 2, qs_addr);
                mm_argtable_set_addr(at_, 3, ks_addr);
                mm_argtable_set_addr(at_, 4, p_addr);
                mm_argtable_set_addr(at_, 5, gend_addr);
                mm_argtable_set_addr(at_, 6, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 7, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 9, wpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::GDN_V_HEADS, 4u, 1, 128, 1, 1);
                if (do_mid) {
                    mm_enc_blit_barrier(ctx_);
                    uint32_t out_slot = (uint32_t)slot + (((out_mask >> slot) & 1ull) ? num_slots_ : 0u);
                    mm_enc_copy_buf(ctx_, gdn_ssm_[vid].buf, gdn_ssm_[vid].offset + (size_t)out_slot * gdn_ssm_stride_ * 4,
                                    mid_snap->gdn_ssm[vid].buf, mid_snap->gdn_ssm[vid].offset,
                                    (size_t)gdn_ssm_stride_ * 4);
                    mm_enc_blit_barrier(ctx_);
                    uint32_t tail = B - mid_len;
                    GdnParams gp_t = gp;
                    gp_t.in_buf_mask = out_mask; gp_t.out_buf_mask = out_mask;
                    gp_t.B = tail; gp_t.toks_per_slot = tail; gp_t.row_off = mid_len;
                    uint64_t gpat = mm_push_constants(ctx_, &gp_t, sizeof(gp_t));
                    mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv_);
                    mm_argtable_set_addr(at_, 0, q_dst);
                    mm_argtable_set_addr(at_, 1, k_dst);
                    mm_argtable_set_addr(at_, 2, v_dst);
                    mm_argtable_set_addr(at_, 3, gb_dst);
                    mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                    mm_argtable_set_addr(at_, 5, gdn_ssm_[vid].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sl_addr);
                    mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
                    mm_argtable_set_addr(at_, 8, gpat);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 48u, 8u, 1, 128, 1, 1);
                }
            } else if (var_lay != nullptr || toks_per_slot >= 16u) {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, sl_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 8u, n_streams, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gdn_rec_);
                mm_argtable_set_addr(at_, 0, q_dst);
                mm_argtable_set_addr(at_, 1, k_dst);
                mm_argtable_set_addr(at_, 2, v_dst);
                mm_argtable_set_addr(at_, 3, gb_dst);
                mm_argtable_set_addr(at_, 4, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, gdn_ssm_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, sl_addr);
                mm_argtable_set_addr(at_, 7, s_gdn_y_.gpu_addr);
                mm_argtable_set_addr(at_, 8, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 48u, 32u, n_streams, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);

            // RMSNormGated(y, z, silu) -> s_attn_out_
            mm_enc_set_pipeline(ctx_, p_gdn_norm_gate_);
            mm_argtable_set_addr(at_, 0, s_gdn_y_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_proj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.gdn.norm_w.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
            mm_argtable_set_addr(at_, 4, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 12u, B, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            // out_proj + fused residual add into s_hidden_
            enc_bf16_linear(s_attn_out_.gpu_addr, L.gdn.out_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr,
                            B, H, SabiConfig::GDN_V_DIM, 3u);
            mm_enc_barrier(ctx_);
        } else {
            uint32_t vid = (pass_idx == 1) ? fa_vid_p1_[l] : fa_vid_p2_[l];
            // Short context (<16K): exact baseline dispatch (B>=16 -> NAX, B<16 -> decode SDPA).
            // Long context (>=16K): B>=8 single-slot verify hits NAX Split-KV (shares K/V across 8 tokens!);
            //                       B<=4 decode hits 16-way Split-KV decode SDPA (saturates all 80 M5 Ultra cores!).
            bool use_prefill_nax = (single_slot && !tree_mode && (B >= 16u || (B >= 8u && (start_pos + B) >= 16384u)));

            // Fused qkv_proj [B, 14336]
            enc_bf16_linear(s_norm_.gpu_addr, L.fa.qkv_proj.gpu_addr, 0, s_proj_.gpu_addr,
                            B, SabiConfig::FA_QKV_DIM, H, 1u);
            mm_enc_barrier(ctx_);

            bool use_skv = (use_prefill_nax && B <= 128u && (start_pos + B) >= 2048u);
            bool use_gqa30 = (use_prefill_nax && !use_skv && B >= 64u && fa_pf_mode_ != 0);
            bool use_dec_skv = (!use_prefill_nax && !tree_mode && B <= 4u && start_pos >= 16384u);
            FaPrepParams fp{};
            fp.alt_mask = alt_mask;
            fp.B = B; fp.q_heads = SabiConfig::FA_Q_HEADS; fp.kv_heads = SabiConfig::FA_KV_HEADS;
            fp.head_dim = SabiConfig::FA_HEAD_DIM; fp.qkv_dim = SabiConfig::FA_QKV_DIM;
            fp.max_ctx = total_kv_tok_; fp.q_head_major = use_gqa30 ? 2u : (use_prefill_nax ? 1u : 0u);
            fp.slot_stride = fa_kv_stride_; fp.rope_theta = SabiConfig::ROPE_THETA; fp.eps = SabiConfig::RMS_EPS;
            std::memcpy(fp.slot_kv_base, slot_kv_base_, sizeof(slot_kv_base_));
            if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_prep_tree_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, sl_addr);
                mm_argtable_set_addr(at_, 4, ps_addr);
                mm_argtable_set_addr(at_, 5, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 9, s_tree_k_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 10, s_tree_v_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 11, mm_push_constants(ctx_, &fp, sizeof(fp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS + SabiConfig::FA_KV_HEADS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_prep_);
                mm_argtable_set_addr(at_, 0, s_proj_.gpu_addr);
                mm_argtable_set_addr(at_, 1, L.fa.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, L.fa.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 3, sl_addr);
                mm_argtable_set_addr(at_, 4, ps_addr);
                mm_argtable_set_addr(at_, 5, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 7, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 8, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &fp, sizeof(fp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS + SabiConfig::FA_KV_HEADS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            FaAttnParams ap{};
            ap.alt_mask = alt_mask;
            ap.B = B; ap.start_pos = start_pos; ap.slot = slot_kv_base_[slot];
            ap.q_heads = SabiConfig::FA_Q_HEADS; ap.kv_heads = SabiConfig::FA_KV_HEADS;
            ap.max_ctx = total_kv_tok_; ap.slot_stride = fa_kv_stride_;
            ap.scale = 1.0f / std::sqrt((float)SabiConfig::FA_HEAD_DIM);
            std::memcpy(ap.slot_kv_base, slot_kv_base_, sizeof(slot_kv_base_));
            if (use_prefill_nax && B <= 128u && (start_pos + B) >= 2048u) {
                const uint32_t nk = ((start_pos + B) >= 32768u && B <= 64u) ? 16u : 8u;
                FaAttnParams sap = ap;
                sap.alt_mask = nk;
                uint64_t sapa = mm_push_constants(ctx_, &sap, sizeof(sap));
                mm_enc_set_pipeline(ctx_, p_fa_prefill_skv_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_mlp_g_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_mlp_u_.gpu_addr);
                mm_argtable_set_addr(at_, 5, sapa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (B + 31u) >> 5, nk, 128, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_skv_red_);
                mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, sapa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, B, 1, 128, 1, 1);
            } else if (use_gqa30) {
                mm_enc_set_pipeline(ctx_, p_fa_prefill_gqa30_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_KV_HEADS, (B + 4u) / 5u, 1, 128, 1, 1);
            } else if (use_prefill_nax) {
                bool use_bk128 = (B >= 64u && (start_pos + B) >= 256u);
                mm_enc_set_pipeline(ctx_, use_bk128 ? p_fa_prefill_bk128_r10_ : p_fa_prefill_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, (B + 31u) >> 5, 1, use_bk128 ? 256u : 128u, 1, 1);
            } else if (tree_mode) {
                mm_enc_set_pipeline(ctx_, p_fa_dec_tree_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, s_tree_k_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 5, s_tree_v_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 6, sl_addr);
                mm_argtable_set_addr(at_, 7, ps_addr);
                mm_argtable_set_addr(at_, 8, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, B, 1, 256, 1, 1);
            } else if (use_dec_skv) {
                constexpr uint32_t nk = 16u;
                FaAttnParams sap = ap;
                sap.alt_mask = nk;
                uint64_t sapa = mm_push_constants(ctx_, &sap, sizeof(sap));
                mm_enc_set_pipeline(ctx_, p_fa_dec_skv_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, sl_addr);
                mm_argtable_set_addr(at_, 4, ps_addr);
                mm_argtable_set_addr(at_, 5, s_mlp_g_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_mlp_u_.gpu_addr);
                mm_argtable_set_addr(at_, 7, sapa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, B, nk, 256, 1, 1);
                mm_enc_barrier(ctx_);
                mm_enc_set_pipeline(ctx_, p_fa_prefill_skv_red_);
                mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 4, sapa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, B, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_dec_);
                mm_argtable_set_addr(at_, 0, s_fa_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_fa_gate_.gpu_addr);
                mm_argtable_set_addr(at_, 2, fa_k_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 3, fa_v_cache_[vid].gpu_addr);
                mm_argtable_set_addr(at_, 4, sl_addr);
                mm_argtable_set_addr(at_, 5, ps_addr);
                mm_argtable_set_addr(at_, 6, s_attn_out_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::FA_Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            // o_proj + fused residual add into s_hidden_
            enc_bf16_linear(s_attn_out_.gpu_addr, L.fa.o_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr,
                            B, H, SabiConfig::FA_O_IN_DIM, 3u);
            mm_enc_barrier(ctx_);
        }

        // 2. Post-attention RMSNorm + Dense BF16 SwiGLU MLP + residual add
        enc_rms_norm(s_hidden_.gpu_addr, L.ffn_norm.gpu_addr, s_norm_.gpu_addr, B, H);
        mm_enc_barrier(ctx_);

        if (B == 1u) {
            Bf16GemvParams p{1u, I, H, 1u};
            mm_enc_set_pipeline(ctx_, p_bf16_gu_b1_);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (I + 3u) >> 2, 1, 1, 64, 1, 1);
        } else if (B <= 8u && (!use_nax_m8_ || B < 4u)) {
            Bf16GemvParams p{B, I, H, 1u};
            mm_enc_set_pipeline(ctx_, (B == 8u) ? p_bf16_gu_mb8_ : p_bf16_gu_mb_);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (I + 3u) >> 2, (B + 7u) >> 3, 1, 128, 1, 1);
        } else if (is_ultra_ && B > 32u && B <= 256u) {
            // Move 37 R10: Single-Pass Swizzled Fused gate_up + SiLU BF16 NAX for B=33..256 (gu_swiz_128x64: -19ms @ B=256!)
            Bf16NaxParams p{(int32_t)B, (int32_t)I, (int32_t)H, 1u, 1u};
            MMPipeline* pso; uint32_t bm; bool swiz;
            if (B <= 64u)       { pso = p_bf16_gu_swiz_64x64_;  bm = 64u;  swiz = true; }
            else if (B <= 96u)  { pso = p_bf16_gu_dir_m96_;     bm = 96u;  swiz = false; }
            else if (B <= 128u) { pso = p_bf16_gu_dir_m128_;    bm = 128u; swiz = false; }
            else if (B <= 192u) { pso = p_bf16_gu_swiz_64x64_;  bm = 64u;  swiz = true; }
            else                { pso = p_bf16_gu_swiz_128x64_; bm = 128u; swiz = true; }
            mm_enc_set_pipeline(ctx_, pso);
            mm_argtable_set_addr(at_, 0, s_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            uint32_t gx = swiz ? ((B + bm - 1u) / bm) : ((I + 63u) >> 6);
            uint32_t gy = swiz ? ((I + 63u) >> 6) : ((B + bm - 1u) / bm);
            mm_enc_dispatch_tg(ctx_, gx, gy, 1, 128, 1, 1);
        } else {
            enc_bf16_linear(s_norm_.gpu_addr, L.gate_proj.gpu_addr, 0, s_mlp_g_.gpu_addr, B, I, H, 1u);
            enc_bf16_linear(s_norm_.gpu_addr, L.up_proj.gpu_addr,   0, s_mlp_u_.gpu_addr, B, I, H, 1u);
            mm_enc_barrier(ctx_);
            PairElemParams pp{B * I};
            mm_enc_set_pipeline(ctx_, p_silu_pair_);
            mm_argtable_set_addr(at_, 0, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_mlp_u_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_mlp_g_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (pp.n + 3u) >> 2, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx_);

        enc_bf16_linear(s_mlp_g_.gpu_addr, L.down_proj.gpu_addr, s_hidden_.gpu_addr, s_hidden_.gpu_addr, B, H, I, 3u);
        mm_enc_barrier(ctx_);
    }

    void encode_lr_store(uint32_t B, uint32_t slot_idx) {
        LoopResKeyNormParams p{B, SabiConfig::H, slot_idx, prefill_chunk_, SabiConfig::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_lr_keynorm_);
        mm_argtable_set_addr(at_, 0, s_hidden_.gpu_addr);
        mm_argtable_set_addr(at_, 1, weights_.loopres.norm_key_scale.gpu_addr);
        mm_argtable_set_addr(at_, 2, s_lr_bank_.gpu_addr);
        mm_argtable_set_addr(at_, 3, s_lr_norm_bank_.gpu_addr);
        mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_lr_route(uint32_t B, uint32_t site_idx) {
        const auto& LR = weights_.loopres;
        LoopResRouteParams rp{B, SabiConfig::H, LR.site_K[site_idx], prefill_chunk_,
                              SabiConfig::LOOPRES_HEADS, SabiConfig::LOOPRES_HDIM, SabiConfig::LOOPRES_QRANK,
                              SabiConfig::RMS_EPS, 1.0f / std::sqrt((float)SabiConfig::LOOPRES_HDIM)};
        uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));

        mm_enc_set_pipeline(ctx_, p_lr_q1_);
        mm_argtable_set_addr(at_, 0, s_lr_bank_.gpu_addr);
        mm_argtable_set_addr(at_, 1, LR.norm_query_scale.gpu_addr);
        mm_argtable_set_addr(at_, 2, LR.A_q[site_idx].gpu_addr);
        mm_argtable_set_addr(at_, 3, s_lr_z_.gpu_addr);
        mm_argtable_set_addr(at_, 4, rpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (SabiConfig::LOOPRES_QRANK + 7u) >> 3, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_lr_route_);
        mm_argtable_set_addr(at_, 0, s_lr_z_.gpu_addr);
        mm_argtable_set_addr(at_, 1, LR.B_q[site_idx].gpu_addr);
        mm_argtable_set_addr(at_, 2, LR.w_pseudo[site_idx].gpu_addr);
        mm_argtable_set_addr(at_, 3, s_lr_bank_.gpu_addr);
        mm_argtable_set_addr(at_, 4, s_lr_norm_bank_.gpu_addr);
        mm_argtable_set_addr(at_, 5, LR.k_loop_g[site_idx].gpu_addr);
        mm_argtable_set_addr(at_, 6, LR.rel_bias_g[site_idx].gpu_addr);
        mm_argtable_set_addr(at_, 7, s_hidden_.gpu_addr);
        mm_argtable_set_addr(at_, 8, rpa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, SabiConfig::LOOPRES_HEADS, B, 1, 160, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_capture_tap(uint32_t B, int tap_idx) {
        mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset,
                        s_df_cap_h_[tap_idx].buf, s_df_cap_h_[tap_idx].offset,
                        (size_t)B * SabiConfig::H * 2);
        mm_enc_barrier(ctx_);
    }

    void encode_target_loopres(uint32_t B, uint32_t toks_per_slot, int slot, uint32_t start_pos,
                               bool compute_all_logits, bool capture_dflash_h, bool verify_mode, bool tree_mode = false, uint64_t alt_mask = 0ull, uint32_t gpu_topk_K = 0u,
                               const VarSlotLayout* var_lay = nullptr, bool skip_lm_head = false, uint64_t inp_row_off = 0ull,
                               PrefixSlot* mid_snap = nullptr, uint32_t mid_len = 0u) {
        constexpr uint32_t H = SabiConfig::H;

        // 1. Embed gather
        {
            EmbedParams ep{B, H};
            mm_enc_set_pipeline(ctx_, p_embed_);
            mm_argtable_set_addr(at_, 0, s_tok_ids_.gpu_addr + inp_row_off * sizeof(int32_t));
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_hidden_.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ep, sizeof(ep)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        auto maybe_tap = [&](int l, int pass_idx) {
            if (!capture_dflash_h || !weights_.dflash.loaded) return;
            for (int t = 0; t < 5; ++t) {
                if (SabiConfig::DF_TAPS[t] == l) {
                    bool is_core = (l >= (int)SabiConfig::LOOP_START && l < (int)SabiConfig::LOOP_END);
                    if (!is_core || pass_idx == df_tap_pass_) {
                        encode_capture_tap(B, t);
                    }
                }
            }
        };

        // 2. Prelude: layers 0..15
        for (int l = 0; l < (int)SabiConfig::LOOP_START; ++l) {
            encode_one_layer(l, 1, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode, alt_mask, var_lay, inp_row_off, mid_snap, mid_len);
            maybe_tap(l, 1);
        }
        encode_lr_store(B, 0u); // bank[0] = "pre"

        // 3. Core Pass 1: 8 superblocks (layers 16..47) -> bank[1..8]
        for (uint32_t s = 0; s < SabiConfig::NUM_SB; ++s) {
            int base = (int)(SabiConfig::LOOP_START + 4u * s);
            for (int k = 0; k < 4; ++k) {
                encode_one_layer(base + k, 1, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode, alt_mask, var_lay, inp_row_off, mid_snap, mid_len);
                maybe_tap(base + k, 1);
            }
            encode_lr_store(B, 1u + s);
        }

        // 4. Core Pass 2: 8 superblocks with LoopRes route before each -> bank[9..16]
        for (uint32_t s = 0; s < SabiConfig::NUM_SB; ++s) {
            encode_lr_route(B, s);
            int base = (int)(SabiConfig::LOOP_START + 4u * s);
            for (int k = 0; k < 4; ++k) {
                encode_one_layer(base + k, 2, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode, alt_mask, var_lay, inp_row_off, mid_snap, mid_len);
                maybe_tap(base + k, 2);
            }
            encode_lr_store(B, 9u + s);
        }

        // 5. Exit attention (site 8)
        encode_lr_route(B, SabiConfig::NUM_SB);

        // 6. Coda: layers 48..63
        for (int l = (int)SabiConfig::LOOP_END; l < (int)SabiConfig::NUM_LAYERS; ++l) {
            encode_one_layer(l, 1, B, toks_per_slot, slot, start_pos, verify_mode, tree_mode, alt_mask, var_lay, inp_row_off, mid_snap, mid_len);
            maybe_tap(l, 1);
        }

        // 7. Final RMSNorm + BF16 lm_head + argmax (skip on intermediate prefill chunks -> saves 2.54 GiB read/chunk!)
        if (skip_lm_head) return;
        uint32_t lB = var_lay ? var_lay->n_streams : (compute_all_logits ? B : 1u);
        uint64_t h_src = s_hidden_.gpu_addr + (compute_all_logits ? 0ull : ((uint64_t)(B - 1u) * H * 2));
        if (var_lay) {
            for (uint32_t vi = 0; vi < lB; ++vi) {
                uint32_t last_r = var_lay->off[vi] + var_lay->cnt[vi] - 1u;
                mm_enc_copy_buf(ctx_, s_hidden_.buf, s_hidden_.offset + (size_t)last_r * H * 2,
                                s_mlp_g_.buf, s_mlp_g_.offset + (size_t)vi * H * 2, (size_t)H * 2);
            }
            mm_enc_barrier(ctx_);
            h_src = s_mlp_g_.gpu_addr;
        }
        enc_rms_norm(h_src, weights_.final_norm.gpu_addr, s_norm_.gpu_addr, lB, H);
        mm_enc_barrier(ctx_);
        enc_bf16_linear(s_norm_.gpu_addr, weights_.lm_head.gpu_addr, 0, s_logits_.gpu_addr, lB, SabiConfig::VOCAB_SIZE, H, 0u);
        mm_enc_barrier(ctx_);
        if (gpu_topk_K >= 1u && gpu_topk_K <= 64u) enc_topk_f32(s_logits_.gpu_addr, lB, gpu_topk_K);
        else enc_argmax(s_logits_.gpu_addr, s_out_tok_.gpu_addr, s_out_margin_.gpu_addr, lB);
    }

    // Encode exact GDN prefix commit for slot (when n_commit < eff_B) inside an active encoder!
    void encode_gdn_commit_prefix(int slot, uint32_t n_commit, uint32_t row_off) {
        uint64_t mask = gdn_cur_buf_[slot] ? (1ull << slot) : 0ull;
        GdnParams gp{};
        gp.in_buf_mask = mask; gp.out_buf_mask = mask;
        gp.B = n_commit; gp.toks_per_slot = n_commit; gp.slot = (uint32_t)slot; gp.row_off = row_off;
        gp.max_slots = num_slots_; gp.conv_dim = SabiConfig::GDN_CONV_DIM; gp.stride_all = SabiConfig::GDN_IN_ALL_DIM;
        gp.conv_stride = gdn_conv_stride_; gp.ssm_stride = gdn_ssm_stride_; gp.eps = SabiConfig::RMS_EPS;
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit_);
            mm_argtable_set_addr(at_, 0, ver_conv_x_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 80u, 1, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, p_gdn_rec_);
            mm_argtable_set_addr(at_, 0, ver_q_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_k_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_v_[v].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gb_[v].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull); // y_out = nullptr (state update only!)
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 48u, 32u, 1, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    // Move 37 R10: Zero-Blit 3D Ragged GDN Commit — commits ALL pending slots in ONE 3D grid per visit + 1 barrier!
    void encode_gdn_commit_ragged() {
        GdnParams gp{};
        uint32_t n_com = 0u;
        uint64_t mask = 0ull;
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_gdn_commit_[s] == 0u) continue;
            gp.stream_off[n_com]  = pending_gdn_row_off_[s];
            gp.stream_cnt[n_com]  = pending_gdn_commit_[s];
            gp.stream_slot[n_com] = s;
            if (gdn_cur_buf_[s]) mask |= (1ull << s);
            pending_gdn_commit_[s] = 0u;
            ++n_com;
        }
        if (n_com == 0u) return;
        gp.in_buf_mask = mask; gp.out_buf_mask = mask;
        gp.max_slots = num_slots_; gp.conv_dim = SabiConfig::GDN_CONV_DIM; gp.stride_all = SabiConfig::GDN_IN_ALL_DIM;
        gp.conv_stride = gdn_conv_stride_; gp.ssm_stride = gdn_ssm_stride_; gp.eps = SabiConfig::RMS_EPS;
        gp.var_rows = 1u; gp.gdn_flags = 4u; // use stream_slot[si]
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit_);
            mm_argtable_set_addr(at_, 0, ver_conv_x_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 80u, n_com, 1, 128, 1, 1);

            mm_enc_set_pipeline(ctx_, p_gdn_rec_);
            mm_argtable_set_addr(at_, 0, ver_q_[v].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_k_[v].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_v_[v].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gb_[v].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm_[v].gpu_addr);
            mm_argtable_set_addr(at_, 6, s_slot_ids_.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull);
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 48u, 32u, n_com, 128, 1, 1);
        }
        mm_enc_barrier(ctx_);
    }

    void encode_dflash_ingest(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        constexpr uint32_t H = SabiConfig::H;
        const auto& DF = weights_.dflash;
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
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, count, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, count, H);
        mm_enc_barrier(ctx_);

        for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams hp{count, SabiConfig::DF_KV_HEADS, start_pos, 1u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_ring);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &hp, sizeof(hp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, count, 1u);
            mm_enc_barrier(ctx_);
            {
                DFlash2HeadParams hp{count, SabiConfig::DF_KV_HEADS, start_pos, 1u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_v_ring_);
                mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
                mm_argtable_set_addr(at_, 1, v_ring);
                mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &hp, sizeof(hp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, count, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }
    }

    void dflash_ingest_captured(int slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (count == 0 || !weights_.dflash.loaded) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, row_off, count, start_pos);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_fa_tree_blit(int slot, uint32_t br, uint32_t start_pos, uint32_t n_commit) {
        size_t copy_bytes = (size_t)n_commit * SabiConfig::FA_HEAD_DIM * 2;
        for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
            for (uint32_t h = 0; h < SabiConfig::FA_KV_HEADS; ++h) {
                size_t dst_off = ((size_t)h * total_kv_tok_ + (size_t)slot_kv_base_[slot] + start_pos) * SabiConfig::FA_HEAD_DIM * 2;
                size_t src_off = ((size_t)br * SabiConfig::FA_KV_HEADS + h) * 8u * SabiConfig::FA_HEAD_DIM * 2;
                mm_enc_copy_buf(ctx_, s_tree_k_[v].buf, s_tree_k_[v].offset + src_off,
                                fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, copy_bytes);
                mm_enc_copy_buf(ctx_, s_tree_v_[v].buf, s_tree_v_[v].offset + src_off,
                                fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, copy_bytes);
            }
        }
    }

    void flush_slot_pending(int slot) {
        bool need_pr  = (pending_prefix_restore_[slot] != nullptr);
        bool need_fa  = (pending_fa_blit_cnt_[slot] > 0);
        bool need_gdn = (pending_gdn_commit_[slot] > 0);
        bool need_df  = (pending_df_cnt_[slot] > 0 && weights_.dflash.loaded);
        if (!need_pr && !need_fa && !need_gdn && !need_df) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (need_pr)  { encode_restore_prefix_snapshot(slot, *pending_prefix_restore_[slot], pending_prefix_skip_fa_[slot]); pending_prefix_restore_[slot] = nullptr; pending_prefix_skip_fa_[slot] = false; mm_enc_blit_barrier(ctx_); }
        if (need_fa)  { encode_fa_tree_blit(slot, pending_fa_blit_br_[slot], pending_fa_blit_pos_[slot], pending_fa_blit_cnt_[slot]); pending_fa_blit_cnt_[slot] = 0; }
        if (need_gdn) { encode_gdn_commit_prefix(slot, pending_gdn_commit_[slot], pending_gdn_row_off_[slot]); pending_gdn_commit_[slot] = 0; }
        if (need_df)  { encode_dflash_ingest(slot, pending_df_row_off_[slot], pending_df_cnt_[slot], pending_df_pos_[slot]); pending_df_cnt_[slot] = 0; }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }
    void flush_all_pending() { for (uint32_t s = 0; s < num_slots_; ++s) flush_slot_pending((int)s); }

    void encode_flush_all_pending() {
        bool any_pr = false;
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_prefix_restore_[s]) {
                encode_restore_prefix_snapshot((int)s, *pending_prefix_restore_[s], pending_prefix_skip_fa_[s]);
                pending_prefix_restore_[s] = nullptr;
                pending_prefix_skip_fa_[s] = false;
                any_pr = true;
            }
        }
        if (any_pr) mm_enc_blit_barrier(ctx_);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_fa_blit_cnt_[s] > 0) {
                encode_fa_tree_blit((int)s, pending_fa_blit_br_[s], pending_fa_blit_pos_[s], pending_fa_blit_cnt_[s]);
                pending_fa_blit_cnt_[s] = 0;
            }
        }
        encode_gdn_commit_ragged();
        if (!weights_.dflash.loaded) return;
        // Batched multi-slot DFlash2 context ingest: read fc_w & 5L k/v ONCE for all active slots!
        uint32_t tot_cnt = 0;
        uint32_t* rows_p  = static_cast<uint32_t*>(s_df_ing_rows_.cpu_ptr);
        int32_t*  slots_p = static_cast<int32_t*>(s_df_ing_slots_.cpu_ptr);
        uint32_t* pos_p   = static_cast<uint32_t*>(s_df_ing_pos_.cpu_ptr);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            uint32_t cnt = pending_df_cnt_[s];
            if (cnt == 0) continue;
            for (uint32_t k = 0; k < cnt; ++k) {
                rows_p[tot_cnt]  = pending_df_row_off_[s] + k;
                slots_p[tot_cnt] = (int32_t)s;
                pos_p[tot_cnt]   = pending_df_pos_[s] + k;
                ++tot_cnt;
            }
            pending_df_cnt_[s] = 0;
        }
        if (tot_cnt == 0) return;

        constexpr uint32_t H = SabiConfig::H;
        const auto& DF = weights_.dflash;
        {
            DFlashConcatParams cp{tot_cnt, H};
            mm_enc_set_pipeline(ctx_, p_df_concat5_gather_);
            for (int k = 0; k < 5; ++k) mm_argtable_set_addr(at_, k, s_df_cap_h_[k].gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_ing_rows_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_concat_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tot_cnt, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(s_df_concat_.gpu_addr, DF.fc_w, 0, s_df_ctx_proj_.gpu_addr, tot_cnt, 1u);
        mm_enc_barrier(ctx_);
        enc_rms_norm(s_df_ctx_proj_.gpu_addr, DF.hidden_norm.gpu_addr, s_df_ctx_norm_.gpu_addr, tot_cnt, H);
        mm_enc_barrier(ctx_);

        DFlash2ScatterParams sp{tot_cnt, SabiConfig::DF_KV_HEADS, DF_RING, df_kv_stride_, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.k_proj, 0, s_df_ctx_kv_.gpu_addr, tot_cnt, 1u);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_df_k_scatter_);
            mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_ing_slots_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_ing_pos_.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_k_ring_[l].gpu_addr);
            mm_argtable_set_addr(at_, 5, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, tot_cnt, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            enc_q4_linear(s_df_ctx_norm_.gpu_addr, DL.v_proj, 0, s_df_ctx_kv_.gpu_addr, tot_cnt, 1u);
            mm_enc_barrier(ctx_);
            mm_enc_set_pipeline(ctx_, p_df_v_scatter_);
            mm_argtable_set_addr(at_, 0, s_df_ctx_kv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_ing_slots_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_ing_pos_.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_v_ring_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, tot_cnt, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void dflash2_draft_block(int slot, int32_t anchor_tok, uint32_t start_pos) {
        constexpr uint32_t BS = SabiConfig::DF_BLOCK; // 8
        constexpr uint32_t K  = BS - 1u;              // 7
        constexpr uint32_t H  = SabiConfig::H;
        const auto& DF = weights_.dflash;

        // Build input embeddings [anchor, mask, mask, ..., mask]
        uint8_t* dst = static_cast<uint8_t*>(s_df_res_.cpu_ptr);
        const uint8_t* emb_a = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_tok * H * 2;
        const uint8_t* emb_m = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)SabiConfig::DF_MASK_TOKEN * H * 2;
        std::memcpy(dst, emb_a, H * 2);
        for (uint32_t i = 1; i < BS; ++i) std::memcpy(dst + (size_t)i * H * 2, emb_m, H * 2);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);

        // Fused deferred GDN commit + DFlash2 context ingest (all slots, safe against slot reuse!)
        encode_flush_all_pending();

        for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;
            uint64_t v_ring = df_v_ring_[l].gpu_addr + (uint64_t)slot * df_kv_stride_ * 2;

            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, BS, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{BS, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Attention grouped dynamic conv (side=0)
            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, SabiConfig::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 0u, 0u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Q4_0 Q, K, V projections
            enc_q4_linear(s_df_cout_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, BS, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, BS, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlash2HeadParams qp{BS, SabiConfig::DF_Q_HEADS, start_pos, 0u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_Q_HEADS, BS, 1, 128, 1, 1);

                DFlash2HeadParams kp{BS, SabiConfig::DF_KV_HEADS, start_pos, 0u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_prep_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2AttnParams ap{BS, start_pos, SabiConfig::DF_WINDOW, DF_RING, 1.0f / std::sqrt(128.0f), slot_df_start_[slot]};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_r4_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, k_ring);
                mm_argtable_set_addr(at_, 2, v_ring);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_Q_HEADS, BS >> 2, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);

            // Attention conv finish (side=1) + residual add + post_attention_layernorm
            {
                DraftConvParams cp{BS, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // MLP grouped dynamic conv (side=0) + Q8_0 Gate+Up+SiLU + Q8_0 Down
            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, BS, SabiConfig::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{BS, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 0u, 0u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, BS);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, BS, 1u);
            mm_enc_barrier(ctx_);
        }

        // Final layer MLP conv finish (side=1) + residual add + final_norm
        {
            const auto& LL = DF.layers[SabiConfig::DF_LAYERS - 1];
            DraftConvParams cp{BS, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Rows 1..7: Q4_0 lm_head -> topk16 AND candidate_selector.hidden_projection in parallel!
        uint64_t pred_h = s_df_norm_.gpu_addr + (uint64_t)H * 2;
        enc_q4_linear(pred_h, DF.lm_head_q4, 0, s_df_logits_.gpu_addr, K, 0u);
        enc_bf16_linear(pred_h, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K, SabiConfig::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (SabiConfig::VOCAB_SIZE + 1023u) / 1024u;
            ArgmaxParams tp{K, SabiConfig::VOCAB_SIZE, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, chunks, K, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Batched DFlash2 5L Q4_0 + Q4_0 lm_head + Top-16 for B_streams (1..64) x BS tokens in ONE GPU pass!
    void dflash2_draft_batch(const int32_t* slots, const int32_t* anchor_toks,
                             const uint32_t* start_pos_arr, uint32_t B_streams, uint32_t pred_k = 7u, uint32_t block_sz = 8u) {
        const uint32_t BS = (block_sz == 4u) ? 4u : 8u;
        constexpr uint32_t H  = SabiConfig::H;

        // Fill embeddings [anchor_s, mask x (BS-1)] for each stream + pos_ids + stream metadata
        uint8_t* dst = static_cast<uint8_t*>(s_df_res_.cpu_ptr);
        const uint8_t* emb_m = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)SabiConfig::DF_MASK_TOKEN * H * 2;
        uint32_t* pos_p = static_cast<uint32_t*>(s_df_pos_ids_.cpu_ptr);
        int32_t* sl_p   = static_cast<int32_t*>(s_df_stream_slots_.cpu_ptr);
        uint32_t* ce_p  = static_cast<uint32_t*>(s_df_ctx_ends_.cpu_ptr);
        uint32_t* cs_p  = static_cast<uint32_t*>(s_df_ctx_starts_.cpu_ptr);
        for (uint32_t s = 0; s < B_streams; ++s) {
            sl_p[s] = slots[s];
            ce_p[s] = start_pos_arr[s];
            cs_p[s] = slot_df_start_[slots[s]];
            const uint8_t* emb_a = static_cast<const uint8_t*>(weights_.embed_tokens.cpu_ptr) + (size_t)anchor_toks[s] * H * 2;
            uint8_t* blk_dst = dst + (size_t)(s * BS) * H * 2;
            std::memcpy(blk_dst, emb_a, H * 2);
            pos_p[s * BS] = start_pos_arr[s];
            for (uint32_t i = 1; i < BS; ++i) {
                std::memcpy(blk_dst + (size_t)i * H * 2, emb_m, H * 2);
                pos_p[s * BS + i] = start_pos_arr[s] + i;
            }
        }

        run_dflash2_batch_gpu(B_streams, true, pred_k, BS);
    }

    // Move 37 R8+R10: Batched DFlash-2 GPU pass (adaptive pred_k=7 for c1..c32, pred_k=3 for c33..c64 -> 0 MB extra logits RAM!)
    void run_dflash2_batch_gpu(uint32_t B_streams, bool do_flush, uint32_t pred_k = 7u, uint32_t block_sz = 8u) {
        const uint32_t BS = (block_sz == 4u) ? 4u : 8u;
        const uint32_t K  = std::min(BS - 1u, (pred_k >= 1u && pred_k <= 7u) ? pred_k : 7u);
        constexpr uint32_t H  = SabiConfig::H;
        const auto& DF = weights_.dflash;
        uint32_t B_tot = B_streams * BS;
        uint32_t K_tot = B_streams * K;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (do_flush) encode_flush_all_pending();

        for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (l == 0) {
                enc_rms_norm(s_df_res_.gpu_addr, DL.input_norm.gpu_addr, s_df_norm_.gpu_addr, B_tot, H);
                mm_enc_barrier(ctx_);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvParams cp{B_tot, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Attention grouped dynamic conv (side=0, block-8 isolated via b % 8!)
            enc_bf16_linear(s_df_norm_.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, SabiConfig::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 0u, 0u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // Q4_0 Q, K, V projections
            enc_q4_linear(s_df_cout_.gpu_addr, DL.q_proj, 0, s_df_q_.gpu_addr, B_tot, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.k_proj, 0, s_df_k_.gpu_addr, B_tot, 1u);
            enc_q4_linear(s_df_cout_.gpu_addr, DL.v_proj, 0, s_df_v_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);

            {
                DFlash2HeadParams qp{B_tot, SabiConfig::DF_Q_HEADS, 0u, 0u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_q_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &qp, sizeof(qp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2HeadParams kp{B_tot, SabiConfig::DF_KV_HEADS, 0u, 0u, DF_RING, SabiConfig::RMS_EPS, SabiConfig::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qk_batch_);
                mm_argtable_set_addr(at_, 0, s_df_k_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, s_df_pos_ids_.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &kp, sizeof(kp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                DFlash2BatchAttnParams ap{B_streams, BS, SabiConfig::DF_WINDOW, DF_RING, df_kv_stride_, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_r4_);
                mm_argtable_set_addr(at_, 0, s_df_q_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_k_rot_.gpu_addr);
                mm_argtable_set_addr(at_, 4, s_df_v_.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_stream_slots_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_ctx_ends_.gpu_addr);
                mm_argtable_set_addr(at_, 7, s_df_aout_.gpu_addr);
                mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_argtable_set_addr(at_, 9, s_df_ctx_starts_.gpu_addr);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, SabiConfig::DF_Q_HEADS, B_tot >> 2, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(s_df_aout_.gpu_addr, DL.o_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);

            // Attention conv finish (side=1) + residual add + post_attention_layernorm
            {
                DraftConvParams cp{B_tot, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
                mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr);
                mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
                mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // MLP grouped dynamic conv (side=0) + Q8_0 Gate+Up+SiLU + Q8_0 Down
            enc_bf16_linear(s_df_norm_.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, s_df_cproj_.gpu_addr, B_tot, SabiConfig::DF_CONV_PROJ, H, 1u);
            mm_enc_barrier(ctx_);
            {
                DraftConvParams cp{B_tot, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 0u, 0u, SabiConfig::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep_);
                mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
                mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr);
                mm_argtable_set_addr(at_, 3, s_df_cout_.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(s_df_cout_.gpu_addr, DL.gate_proj, DL.up_proj, s_df_mlp_.gpu_addr, B_tot);
            mm_enc_barrier(ctx_);
            enc_q4_linear(s_df_mlp_.gpu_addr, DL.down_proj, 0, s_df_branch_.gpu_addr, B_tot, 1u);
            mm_enc_barrier(ctx_);
        }

        // Final layer MLP conv finish (side=1) + residual add + final_norm
        {
            const auto& LL = DF.layers[SabiConfig::DF_LAYERS - 1];
            DraftConvParams cp{B_tot, H, SabiConfig::DF_CONV_GROUP, SabiConfig::DF_CONV_GROUPS, BS, 1u, 1u, SabiConfig::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_);
            mm_argtable_set_addr(at_, 0, s_df_branch_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_cproj_.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr);
            mm_argtable_set_addr(at_, 5, s_df_res_.gpu_addr);
            mm_argtable_set_addr(at_, 6, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Gather non-anchor rows [s*BS + 1 .. s*BS + K] -> s_df_pred_h_ [B_streams * K, H]
        {
            GatherPredParams gp{B_streams, H, K, BS};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred_);
            mm_argtable_set_addr(at_, 0, s_df_norm_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_pred_h_.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Batched Q4_0 lm_head -> 2-stage topk16 AND candidate_selector.hidden_projection in parallel!
        enc_q4_linear(s_df_pred_h_.gpu_addr, DF.lm_head_q4, 0, s_df_logits_.gpu_addr, K_tot, 0u);
        enc_bf16_linear(s_df_pred_h_.gpu_addr, DF.sel_hidden_proj.gpu_addr, 0, s_df_sel_h_.gpu_addr, K_tot, SabiConfig::DF_SEL_RANK, H, 1u);
        mm_enc_barrier(ctx_);

        {
            uint32_t chunks = (SabiConfig::VOCAB_SIZE + 1023u) / 1024u;
            ArgmaxParams tp{K_tot, SabiConfig::VOCAB_SIZE, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_1_);
            mm_argtable_set_addr(at_, 0, s_df_logits_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, chunks, K_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_2_);
            mm_argtable_set_addr(at_, 0, s_df_topk_pv_.gpu_addr);
            mm_argtable_set_addr(at_, 1, s_df_topk_pi_.gpu_addr);
            mm_argtable_set_addr(at_, 2, s_df_topk_val_.gpu_addr);
            mm_argtable_set_addr(at_, 3, s_df_topk_id_.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Lazy GPU-Resident Prefix Pool (24 FA + 72 GDN + 5 DFlash2, default 32K cap lazy -> 0 GiB cold RSS!)
    void ensure_prefix_pool(bool has_dflash) {
        if (p_arena_) return;
        uint32_t want_pcap = std::min(max_ctx_, 32768u);
        if (const char* epc = std::getenv("SABI_PREFIX_CAP")) {
            uint32_t v = (uint32_t)std::strtoul(epc, nullptr, 10);
            want_pcap = std::min(max_ctx_, std::min(v, 65536u));
        }
        prefix_cap_ = want_pcap;
        if (prefix_cap_ < 128u) return;
        size_t pf_fa_stride = (size_t)SabiConfig::FA_KV_HEADS * prefix_cap_ * SabiConfig::FA_HEAD_DIM;
        size_t per_slot = (size_t)SabiConfig::NUM_FA_VISITS * 2ull * pf_fa_stride * 2ull
                        + (size_t)SabiConfig::NUM_GDN_VISITS * ((size_t)gdn_conv_stride_ * 2ull + (size_t)gdn_ssm_stride_ * 4ull)
                        + (has_dflash ? ((size_t)SabiConfig::DF_LAYERS * 2ull * df_kv_stride_ * 2ull) : 0ull);
        size_t p_hint = (size_t)MAX_PREFIX_SLOTS * per_slot + (64ull << 20);
        p_arena_ = std::make_unique<MetalArena>(ctx_, 2ull << 30, p_hint, false, false);
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            auto& sp = prefix_pool_[pi];
            for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
                sp.fa_k[v] = p_arena_->alloc(pf_fa_stride * 2);
                sp.fa_v[v] = p_arena_->alloc(pf_fa_stride * 2);
            }
            for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
                sp.gdn_conv[v] = p_arena_->alloc((size_t)gdn_conv_stride_ * 2);
                sp.gdn_ssm[v]  = p_arena_->alloc((size_t)gdn_ssm_stride_ * 4);
            }
            if (has_dflash) {
                for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
                    sp.df_k[l] = p_arena_->alloc((size_t)df_kv_stride_ * 2);
                    sp.df_v[l] = p_arena_->alloc((size_t)df_kv_stride_ * 2);
                }
            }
            sp.allocated = true;
        }
        p_arena_->commit_lazy();
    }

    PrefixSlot* prepare_prefix_snapshot_slot(int slot, bool with_logits = false) {
        uint32_t len = slot_seq_len_[slot];
        if (prefix_cap_ < 128u || len < 128u || len > prefix_cap_) return nullptr;
        for (uint32_t pi = 0; pi < MAX_PREFIX_SLOTS; ++pi) {
            if (prefix_pool_[pi].allocated && prefix_pool_[pi].len == len && prefix_pool_[pi].tokens == slot_tokens_[slot]) {
                prefix_pool_[pi].lru_seq = ++prefix_lru_clock_;
                return nullptr;
            }
        }
        ensure_prefix_pool(weights_.dflash.loaded);
        uint32_t victim = 0;
        for (uint32_t pi = 1; pi < MAX_PREFIX_SLOTS; ++pi) {
            if (prefix_pool_[pi].lru_seq < prefix_pool_[victim].lru_seq) victim = pi;
        }
        auto& snap = prefix_pool_[victim];
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (pending_prefix_restore_[s] == &snap) flush_slot_pending((int)s);
        }
        snap.tokens = slot_tokens_[slot];
        snap.len = len;
        snap.lru_seq = ++prefix_lru_clock_;
        snap.df_len = (weights_.dflash.loaded && slot_df_len_[slot] == len) ? std::min(len, DF_RING) : 0u;
        snap.df_start = slot_df_start_[slot];
        if (with_logits && !slot_last_logits_[slot].empty()) {
            snap.first_argmax = slot_last_argmax_[slot];
            snap.last_logits = slot_last_logits_[slot];
        } else {
            snap.first_argmax = 0;
            snap.last_logits.clear();
        }
        return &snap;
    }

    void encode_save_prefix_snapshot_gpu(int slot, const PrefixSlot& snap, bool skip_gdn = false) {
        size_t head_bytes = (size_t)snap.len * SabiConfig::FA_HEAD_DIM * 2;
        size_t pcap_bytes = (size_t)prefix_cap_ * SabiConfig::FA_HEAD_DIM * 2;
        uint32_t cur_slot = (uint32_t)slot + (gdn_cur_buf_[slot] ? num_slots_ : 0u);
        for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
            for (uint32_t h = 0; h < SabiConfig::FA_KV_HEADS; ++h) {
                size_t src_off = ((size_t)h * total_kv_tok_ + (size_t)slot_kv_base_[slot]) * SabiConfig::FA_HEAD_DIM * 2;
                size_t dst_h = (size_t)h * pcap_bytes;
                mm_enc_copy_buf(ctx_, fa_k_cache_[v].buf, fa_k_cache_[v].offset + src_off,
                                snap.fa_k[v].buf, snap.fa_k[v].offset + dst_h, head_bytes);
                mm_enc_copy_buf(ctx_, fa_v_cache_[v].buf, fa_v_cache_[v].offset + src_off,
                                snap.fa_v[v].buf, snap.fa_v[v].offset + dst_h, head_bytes);
            }
        }
        if (!skip_gdn) {
            for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
                mm_enc_copy_buf(ctx_, gdn_conv_[v].buf, gdn_conv_[v].offset + (size_t)cur_slot * gdn_conv_stride_ * 2,
                                snap.gdn_conv[v].buf, snap.gdn_conv[v].offset, (size_t)gdn_conv_stride_ * 2);
                mm_enc_copy_buf(ctx_, gdn_ssm_[v].buf, gdn_ssm_[v].offset + (size_t)cur_slot * gdn_ssm_stride_ * 4,
                                snap.gdn_ssm[v].buf, snap.gdn_ssm[v].offset, (size_t)gdn_ssm_stride_ * 4);
            }
        }
        if (snap.df_len > 0) {
            for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring_[l].buf, df_k_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                snap.df_k[l].buf, snap.df_k[l].offset, (size_t)df_kv_stride_ * 2);
                mm_enc_copy_buf(ctx_, df_v_ring_[l].buf, df_v_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                snap.df_v[l].buf, snap.df_v[l].offset, (size_t)df_kv_stride_ * 2);
            }
        }
    }

    void save_prefix_snapshot(int slot, bool with_logits = false) {
        PrefixSlot* snap = prepare_prefix_snapshot_slot(slot, with_logits);
        if (!snap) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_save_prefix_snapshot_gpu(slot, *snap);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void encode_gdn_zero_slot(int slot) {
        uint32_t conv_u4 = (uint32_t)(((size_t)gdn_conv_stride_ * 2u) >> 4);
        uint32_t ssm_u4  = (uint32_t)(((size_t)gdn_ssm_stride_ * 4u) >> 4);
        uint64_t pa_conv = mm_push_constants(ctx_, &conv_u4, sizeof(conv_u4));
        uint64_t pa_ssm  = mm_push_constants(ctx_, &ssm_u4, sizeof(ssm_u4));
        uint32_t tg_conv = std::min(16u, (conv_u4 + 255u) >> 8);
        uint32_t tg_ssm  = std::min(256u, (ssm_u4 + 255u) >> 8);
        mm_enc_set_pipeline(ctx_, p_zero_u4_);
        for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
            mm_argtable_set_addr(at_, 0, gdn_conv_[v].gpu_addr + (uint64_t)slot * gdn_conv_stride_ * 2ull);
            mm_argtable_set_addr(at_, 1, pa_conv);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tg_conv, 1, 1, 256, 1, 1);

            mm_argtable_set_addr(at_, 0, gdn_ssm_[v].gpu_addr + (uint64_t)slot * gdn_ssm_stride_ * 4ull);
            mm_argtable_set_addr(at_, 1, pa_ssm);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tg_ssm, 1, 1, 256, 1, 1);
        }
    }

    void encode_restore_prefix_snapshot(int slot, const PrefixSlot& snap, bool skip_fa_kv = false) {
        size_t head_bytes = (size_t)snap.len * SabiConfig::FA_HEAD_DIM * 2;
        size_t pcap_bytes = (size_t)prefix_cap_ * SabiConfig::FA_HEAD_DIM * 2;
        gdn_cur_buf_[slot] = 0;

        if (!skip_fa_kv) {
            for (uint32_t v = 0; v < SabiConfig::NUM_FA_VISITS; ++v) {
                for (uint32_t h = 0; h < SabiConfig::FA_KV_HEADS; ++h) {
                    size_t dst_off = ((size_t)h * total_kv_tok_ + (size_t)slot_kv_base_[slot]) * SabiConfig::FA_HEAD_DIM * 2;
                    size_t src_h = (size_t)h * pcap_bytes;
                    mm_enc_copy_buf(ctx_, snap.fa_k[v].buf, snap.fa_k[v].offset + src_h,
                                    fa_k_cache_[v].buf, fa_k_cache_[v].offset + dst_off, head_bytes);
                    mm_enc_copy_buf(ctx_, snap.fa_v[v].buf, snap.fa_v[v].offset + src_h,
                                    fa_v_cache_[v].buf, fa_v_cache_[v].offset + dst_off, head_bytes);
                }
            }
        }
        for (uint32_t v = 0; v < SabiConfig::NUM_GDN_VISITS; ++v) {
            mm_enc_copy_buf(ctx_, snap.gdn_conv[v].buf, snap.gdn_conv[v].offset,
                            gdn_conv_[v].buf, gdn_conv_[v].offset + (size_t)slot * gdn_conv_stride_ * 2,
                            (size_t)gdn_conv_stride_ * 2);
            mm_enc_copy_buf(ctx_, snap.gdn_ssm[v].buf, snap.gdn_ssm[v].offset,
                            gdn_ssm_[v].buf, gdn_ssm_[v].offset + (size_t)slot * gdn_ssm_stride_ * 4,
                            (size_t)gdn_ssm_stride_ * 4);
        }
        if (weights_.dflash.loaded && snap.df_len > 0) {
            for (uint32_t l = 0; l < SabiConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, snap.df_k[l].buf, snap.df_k[l].offset,
                                df_k_ring_[l].buf, df_k_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                (size_t)df_kv_stride_ * 2);
                mm_enc_copy_buf(ctx_, snap.df_v[l].buf, snap.df_v[l].offset,
                                df_v_ring_[l].buf, df_v_ring_[l].offset + (size_t)slot * df_kv_stride_ * 2,
                                (size_t)df_kv_stride_ * 2);
            }
        }
    }

    void restore_prefix_snapshot(int slot, const PrefixSlot& snap) {
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        encode_restore_prefix_snapshot(slot, snap);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    std::unique_ptr<MetalArena> p_arena_;
    SabiWeights weights_;

    uint32_t max_ctx_ = 262144;
    uint32_t dflash_max_ctx_ = 262144;
    uint32_t num_kv_blocks_ = MAX_KV_BLOCKS;
    uint32_t total_kv_tok_ = 524288;
    uint32_t prefix_cap_ = 32768;
    uint32_t num_slots_ = MAX_SLOTS;
    uint32_t prefill_chunk_ = PREFILL_CHUNK;
    uint32_t ver_b_cap_ = 32u;
    bool     is_ultra_  = false;
    bool     eager_gdn_ = false;
    bool     df_c64_bs4_ = true;
    int      fa_pf_mode_ = 0;
    uint32_t fa_kv_stride_ = 0, gdn_conv_stride_ = 0, gdn_ssm_stride_ = 0, df_kv_stride_ = 0;
    uint32_t slot_kv_base_[MAX_SLOTS] = {};
    uint32_t slot_kv_cap_[MAX_SLOTS] = {};

    uint32_t gdn_vid_p1_[SabiConfig::NUM_LAYERS] = {};
    uint32_t gdn_vid_p2_[SabiConfig::NUM_LAYERS] = {};
    uint32_t fa_vid_p1_[SabiConfig::NUM_LAYERS]  = {};
    uint32_t fa_vid_p2_[SabiConfig::NUM_LAYERS]  = {};

    uint32_t slot_seq_len_[MAX_SLOTS] = {};
    uint32_t slot_df_len_[MAX_SLOTS] = {};
    uint32_t slot_df_start_[MAX_SLOTS] = {};
    int      gdn_cur_buf_[MAX_SLOTS] = {};
    uint32_t pending_gdn_commit_[MAX_SLOTS] = {};
    uint32_t pending_fa_blit_br_[MAX_SLOTS] = {};
    uint32_t pending_fa_blit_pos_[MAX_SLOTS] = {};
    uint32_t pending_fa_blit_cnt_[MAX_SLOTS] = {};
    uint32_t pending_gdn_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_row_off_[MAX_SLOTS] = {};
    uint32_t pending_df_pos_[MAX_SLOTS] = {};
    uint32_t pending_df_cnt_[MAX_SLOTS] = {};
    std::vector<int32_t> slot_tokens_[MAX_SLOTS];
    std::vector<int32_t> slot_live_tokens_[MAX_SLOTS];
    std::vector<int32_t> slot_history_[MAX_SLOTS];
    uint32_t ngram_cooldown_[MAX_SLOTS] = {};
    uint32_t ngram_streak_[MAX_SLOTS] = {};
    int32_t slot_last_argmax_[MAX_SLOTS] = {};
    std::vector<float> slot_last_logits_[MAX_SLOTS];
    bool pending_snap_slot_[MAX_SLOTS] = {};
    bool pending_gdn_zero_[MAX_SLOTS] = {};
    const PrefixSlot* pending_prefix_restore_[MAX_SLOTS] = {};
    bool pending_prefix_skip_fa_[MAX_SLOTS] = {};
    PrefixSlot prefix_pool_[MAX_PREFIX_SLOTS];
    uint64_t prefix_lru_clock_ = 0;

    void reset_martingale_priors(int slot) {
        if (slot < 0 || slot >= (int)MAX_SLOTS) return;
        static constexpr double kInitNum[7] = {2.40, 2.25, 2.15, 2.05, 1.95, 1.85, 1.75};
        for (int k = 0; k < 7; ++k) {
            slot_acc_num_g_[slot][k] = kInitNum[k];
            slot_conf_den_g_[slot][k] = 3.0;
            slot_acc_num_t_[slot][k] = kInitNum[k];
            slot_conf_den_t_[slot][k] = 3.0;
        }
    }

    bool dflash_enabled_ = true;
    bool use_ngram_ = true;
    int gpu_topk_mode_ = 1; // 0=off, 1=hybrid (batch+prefill, lazy CPU NEON c1), 2=all
    bool use_nax_m8_ = false;
    float dflash_tau_ = 0.0f; // tune after verifying exact acceptance!
    int df_tap_pass_ = 2;     // capture core taps {19,33,47} on Pass 2 (A/B testable!)
    uint32_t max_tree_br_ = 4u;
    double cal_alpha_ = 0.72;
    double slot_acc_num_g_[MAX_SLOTS][7] = {};
    double slot_conf_den_g_[MAX_SLOTS][7] = {};
    double slot_acc_num_t_[MAX_SLOTS][7] = {};
    double slot_conf_den_t_[MAX_SLOTS][7] = {};
    double t_df_ema_ = 4.8;
    double t_ver_1_ema_ = 137.2;
    double t_ver_2_ema_ = 145.5;
    double t_ver_4_ema_ = 156.5;
    double t_ver_8_ema_ = 202.0;
    uint32_t ver_1_samples_ = 0, ver_2_samples_ = 0, ver_4_samples_ = 0;
    DFlashStats df_stats_;

    // Pipelines
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_zero_u4_ = nullptr;
    MMPipeline* p_embed_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_silu_pair_ = nullptr;
    MMPipeline* p_bf16_b1_ = nullptr;
    MMPipeline* p_bf16_gu_b1_ = nullptr;
    MMPipeline* p_bf16_mb_ = nullptr;
    MMPipeline* p_bf16_mb8_ = nullptr;
    MMPipeline* p_bf16_gu_mb_ = nullptr;
    MMPipeline* p_bf16_gu_mb8_ = nullptr;
    MMPipeline* p_bf16_mb_b16_ = nullptr;
    MMPipeline* p_bf16_gu_b16_ = nullptr;
    MMPipeline* p_bf16_tg4_db_m16_ = nullptr;
    MMPipeline* p_bf16_tg4_db_m32_ = nullptr;
    MMPipeline* p_bf16_nax_ = nullptr;
    MMPipeline* p_bf16_nax_64x128_ = nullptr;
    MMPipeline* p_bf16_nax_64x64_ = nullptr;
    MMPipeline* p_bf16_nax_128x64_ = nullptr;
    MMPipeline* p_bf16_nax_128x32_ = nullptr;
    MMPipeline* p_bf16_nax_64x32_ = nullptr;
    MMPipeline* p_bf16_nax_96x64_ = nullptr;
    MMPipeline* p_bf16_swiz_128x128_ = nullptr;
    MMPipeline* p_bf16_swiz_64x128_ = nullptr;
    MMPipeline* p_bf16_gu_dir_m96_ = nullptr;
    MMPipeline* p_bf16_gu_dir_m128_ = nullptr;
    MMPipeline* p_bf16_gu_swiz_64x64_ = nullptr;
    MMPipeline* p_bf16_gu_swiz_128x64_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m8_n16_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m8_n32_ = nullptr;
    MMPipeline* p_bf16_nax_m32_ = nullptr;
    MMPipeline* p_bf16_nax_m16_ = nullptr;
    MMPipeline* p_bf16_nax_m8_ = nullptr;
    MMPipeline* p_bf16_nax_m16_n32_ = nullptr;
    MMPipeline* p_bf16_nax_m32_n32_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m16_n32_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m32_n32_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m64_n32_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m64_n64_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m16_n64_ = nullptr;
    MMPipeline* p_bf16_dir_sk_m32_n64_ = nullptr;
    MMPipeline* p_bf16_db_m8_ = nullptr;
    MMPipeline* p_bf16_db_m16_ = nullptr;
    MMPipeline* p_bf16_db_m32_ = nullptr;
    MMPipeline* p_bf16_db_sk_m8_ = nullptr;
    MMPipeline* p_bf16_db_sk_m16_ = nullptr;
    MMPipeline* p_bf16_db_sk_m32_ = nullptr;
    MMPipeline* p_bf16_tg_m16_ = nullptr;
    MMPipeline* p_bf16_tg_m16_sk_ = nullptr;
    MMPipeline* p_bf16_tg_m32_ = nullptr;
    MMPipeline* p_bf16_tg_m32_sk_ = nullptr;
    MMPipeline* p_bf16_sk_reduce_ = nullptr;
    MMPipeline* p_sk_reduce_gu_silu_ = nullptr;
    MMPipeline* p_bf16_tg_gu_m16_ = nullptr;
    MMPipeline* p_bf16_tg_gu_m32_ = nullptr;
    MMPipeline* p_bf16_tg_db_m16_r9_ = nullptr;
    MMPipeline* p_bf16_tg_db_m32_r9_ = nullptr;
    MMPipeline* p_bf16_tg_db_sk_m16_r9_ = nullptr;
    MMPipeline* p_bf16_tg_db_sk_m32_r9_ = nullptr;
    MMPipeline* p_bf16_tg_bk128_m16_ = nullptr;
    MMPipeline* p_bf16_tg_bk128_m32_ = nullptr;
    MMPipeline* p_bf16_tg_gu_db_m16_ = nullptr;
    MMPipeline* p_bf16_tg_gu_db_m32_ = nullptr;
    MMPipeline* p_q8_mb_ = nullptr;
    MMPipeline* p_q8_gu_mb_ = nullptr;
    MMPipeline* p_q4_mb_ = nullptr;
    MMPipeline* p_q4_gu_mb_ = nullptr;
    MMPipeline* p_q4_nax_m8_ = nullptr;
    MMPipeline* p_q4_nax_m16_ = nullptr;
    MMPipeline* p_q4_nax_m32_ = nullptr;
    MMPipeline* p_q4_bn32_m8_ = nullptr;
    MMPipeline* p_q4_bn32_m16_ = nullptr;
    MMPipeline* p_q4_bn32_m32_ = nullptr;
    MMPipeline* p_q4_bn32_m64_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m8_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m16_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m32_ = nullptr;
    MMPipeline* p_q4_bn32_sk_m64_ = nullptr;
    MMPipeline* p_q4_3tg_r9_ = nullptr;
    MMPipeline* p_q4_gu_3tg_r9_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_topk_s1_ = nullptr;
    MMPipeline* p_topk_s2_ = nullptr;
    MMPipeline* p_topk16_1_ = nullptr;
    MMPipeline* p_topk16_2_ = nullptr;
    MMPipeline* p_gdn_conv_ = nullptr;
    MMPipeline* p_gdn_conv_pf_ = nullptr;
    MMPipeline* p_gdn_gb_ = nullptr;
    MMPipeline* p_gdn_rec_ = nullptr;
    MMPipeline* p_gdn_rec_4dv_ = nullptr;
    MMPipeline* p_gdn_wy1_ = nullptr;
    MMPipeline* p_gdn_wy2_ = nullptr;
    MMPipeline* p_gdn_norm_gate_ = nullptr;
    MMPipeline* p_gdn_save_x_ = nullptr;
    MMPipeline* p_gdn_conv_commit_ = nullptr;
    MMPipeline* p_fa_prep_ = nullptr;
    MMPipeline* p_fa_dec_ = nullptr;
    MMPipeline* p_fa_dec_skv_ = nullptr;
    MMPipeline* p_fa_prep_tree_ = nullptr;
    MMPipeline* p_fa_dec_tree_ = nullptr;
    MMPipeline* p_fa_prefill_ = nullptr;
    MMPipeline* p_fa_prefill_bk128_ = nullptr;
    MMPipeline* p_fa_prefill_bk128_r10_ = nullptr;
    MMPipeline* p_fa_prefill_gqa30_ = nullptr;
    MMPipeline* p_fa_prefill_skv_ = nullptr;
    MMPipeline* p_fa_prefill_skv_red_ = nullptr;
    MMPipeline* p_lr_keynorm_ = nullptr;
    MMPipeline* p_lr_q1_ = nullptr;
    MMPipeline* p_lr_route_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_concat5_gather_ = nullptr;
    MMPipeline* p_df_conv_prep_ = nullptr;
    MMPipeline* p_df_conv_fin_ = nullptr;
    MMPipeline* p_df_qk_prep_ = nullptr;
    MMPipeline* p_df_v_ring_ = nullptr;
    MMPipeline* p_df_k_scatter_ = nullptr;
    MMPipeline* p_df_v_scatter_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_qk_batch_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;
    MMPipeline* p_df_sdpa_r4_ = nullptr;
    MMPipeline* p_df_sdpa_batch_r4_ = nullptr;
    MMPipeline* p_df_gather_pred_ = nullptr;

    // KV / GDN / DFlash2 caches & scratch
    Slice fa_k_cache_[SabiConfig::NUM_FA_VISITS], fa_v_cache_[SabiConfig::NUM_FA_VISITS];
    Slice s_tree_k_[SabiConfig::NUM_FA_VISITS], s_tree_v_[SabiConfig::NUM_FA_VISITS];
    Slice gdn_conv_[SabiConfig::NUM_GDN_VISITS], gdn_ssm_[SabiConfig::NUM_GDN_VISITS];
    Slice ver_conv_x_[SabiConfig::NUM_GDN_VISITS], ver_q_[SabiConfig::NUM_GDN_VISITS];
    Slice ver_k_[SabiConfig::NUM_GDN_VISITS], ver_v_[SabiConfig::NUM_GDN_VISITS], ver_gb_[SabiConfig::NUM_GDN_VISITS];
    Slice df_k_ring_[SabiConfig::DF_LAYERS], df_v_ring_[SabiConfig::DF_LAYERS];

    Slice s_tok_ids_, s_slot_ids_, s_pos_ids_;
    Slice s_hidden_, s_norm_, s_proj_;
    Slice s_gdn_q_, s_gdn_k_, s_gdn_v_, s_gdn_gb_, s_gdn_y_;
    Slice s_attn_out_, s_fa_q_, s_fa_gate_, s_mlp_g_, s_mlp_u_, s_sk_part_, s_sk_part2_, s_gdn_conv_tmp_;
    Slice s_lr_bank_, s_lr_norm_bank_, s_lr_z_;
    Slice s_logits_, s_part_val_, s_part_val2_, s_part_idx_, s_out_tok_, s_out_margin_;
    Slice s_topk_out_val_, s_topk_out_id_;

    Slice s_df_cap_h_[5];
    Slice s_df_concat_, s_df_ctx_proj_, s_df_ctx_norm_, s_df_ctx_kv_;
    Slice s_df_h_, s_df_res_, s_df_norm_, s_df_cproj_, s_df_cout_, s_df_branch_;
    Slice s_df_q_, s_df_q_rot_, s_df_k_, s_df_k_rot_, s_df_v_, s_df_aout_, s_df_mlp_, s_df_mlp_u_;
    Slice s_df_pred_h_, s_df_pos_ids_, s_df_stream_slots_, s_df_ctx_ends_, s_df_ctx_starts_;
    Slice s_df_ing_rows_, s_df_ing_slots_, s_df_ing_pos_;
    Slice s_df_logits_, s_df_topk_val_, s_df_topk_id_, s_df_topk_pv_, s_df_topk_pi_, s_df_sel_h_;
};

} // namespace sabi
