#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"

namespace {

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
};

struct SabiHandle {
    sabi::SabiEngine eng;
    SlotRuntime rt[sabi::SabiEngine::MAX_SLOTS];
    uint32_t num_kv_blocks = sabi::SabiEngine::NUM_KV_BLOCKS;
    uint8_t  kv_blk_used[sabi::SabiEngine::MAX_KV_BLOCKS] = {};
    int      slot_kv_blk[sabi::SabiEngine::MAX_SLOTS];
    uint32_t slot_kv_span[sabi::SabiEngine::MAX_SLOTS] = {};

    SabiHandle() {
        for (uint32_t i = 0; i < sabi::SabiEngine::MAX_SLOTS; ++i) slot_kv_blk[i] = -1;
    }

    uint32_t max_slot_span() const {
        uint32_t m = (eng.max_ctx() + sabi::SabiEngine::KV_BLOCK_TOK - 1u) / sabi::SabiEngine::KV_BLOCK_TOK;
        return std::max(1u, std::min(m, num_kv_blocks));
    }

    int find_free_run(uint32_t span) const {
        if (span == 0u || span > num_kv_blocks) return -1;
        uint32_t run = 0u;
        for (uint32_t b = 0; b < num_kv_blocks; ++b) {
            if (!kv_blk_used[b]) {
                if (++run == span) return (int)(b + 1u - span);
            } else {
                run = 0u;
            }
        }
        return -1;
    }

    void free_slot_kv(int slot) {
        if (slot_kv_blk[slot] >= 0) {
            uint32_t b0 = (uint32_t)slot_kv_blk[slot];
            for (uint32_t k = 0; k < slot_kv_span[slot] && b0 + k < num_kv_blocks; ++k) {
                kv_blk_used[b0 + k] = 0u;
            }
            slot_kv_blk[slot] = -1;
            slot_kv_span[slot] = 0u;
        }
    }

    bool alloc_slot_kv(int slot, uint32_t need_toks) {
        uint32_t mspan = max_slot_span();
        uint32_t min_span = std::max(1u, (need_toks + sabi::SabiEngine::KV_BLOCK_TOK - 1u) / sabi::SabiEngine::KV_BLOCK_TOK);
        if (min_span > mspan) return false;
        uint32_t want_span = std::min(mspan, min_span + 1u);

        // Reuse current block run if already allocated and large enough
        if (slot_kv_blk[slot] >= 0 && slot_kv_span[slot] >= min_span) {
            return true;
        }
        free_slot_kv(slot);
        int base = -1;
        uint32_t chosen = want_span;
        while (chosen >= min_span) {
            base = find_free_run(chosen);
            if (base >= 0) break;
            if (chosen == min_span) break;
            --chosen;
        }
        if (base < 0) return false;
        for (uint32_t k = 0; k < chosen; ++k) kv_blk_used[(uint32_t)base + k] = 1u;
        slot_kv_blk[slot] = base;
        slot_kv_span[slot] = chosen;
        eng.set_slot_kv(slot, (uint32_t)base * sabi::SabiEngine::KV_BLOCK_TOK, chosen * sabi::SabiEngine::KV_BLOCK_TOK, true);
        return true;
    }

    bool grow_slot_kv(int slot, uint32_t add_blocks = 2u) {
        if (slot_kv_blk[slot] < 0) return false;
        uint32_t cur_b = (uint32_t)slot_kv_blk[slot];
        uint32_t cur_s = slot_kv_span[slot];
        uint32_t mspan = max_slot_span();
        if (cur_s >= mspan) return false;
        uint32_t want_add = std::min(add_blocks, mspan - cur_s);
        uint32_t avail = 0u;
        while (avail < want_add && (cur_b + cur_s + avail) < num_kv_blocks && !kv_blk_used[cur_b + cur_s + avail]) {
            ++avail;
        }
        if (avail > 0u) {
            for (uint32_t k = 0; k < avail; ++k) kv_blk_used[cur_b + cur_s + k] = 1u;
            slot_kv_span[slot] = cur_s + avail;
            eng.extend_slot_kv_inplace(slot, slot_kv_span[slot] * sabi::SabiEngine::KV_BLOCK_TOK);
            return true;
        }
        for (uint32_t add = want_add; add >= 1u; --add) {
            uint32_t new_s = cur_s + add;
            int nb = find_free_run(new_s);
            if (nb >= 0) {
                for (uint32_t k = 0; k < new_s; ++k) kv_blk_used[(uint32_t)nb + k] = 1u;
                eng.relocate_slot_kv(slot, (uint32_t)nb * sabi::SabiEngine::KV_BLOCK_TOK, new_s * sabi::SabiEngine::KV_BLOCK_TOK);
                for (uint32_t k = 0; k < cur_s; ++k) kv_blk_used[cur_b + k] = 0u;
                slot_kv_blk[slot] = nb;
                slot_kv_span[slot] = new_s;
                return true;
            }
        }
        return false;
    }
};

} // namespace

extern "C" {

void* sabi_create(const char* model_dir, const char* metallib_path, const char* dflash_dir, uint32_t max_ctx) {
    auto* h = new SabiHandle();
    std::string df = (dflash_dir && dflash_dir[0]) ? std::string(dflash_dir) : std::string();
    if (!h->eng.init(model_dir, metallib_path, df, max_ctx, sabi::SabiEngine::MAX_SLOTS)) {
        delete h;
        return nullptr;
    }
    h->num_kv_blocks = h->eng.num_kv_blocks();
    return h;
}

void sabi_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<SabiHandle*>(handle);
}

int32_t sabi_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)sabi::SabiEngine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<SabiHandle*>(handle);
    if (prompt_len >= h->eng.max_ctx()) return -2;
    if (!h->alloc_slot_kv(slot, prompt_len + 64u)) return -4;

    auto& r = h->rt[slot];
    r.active = true; r.temp = temp; r.top_k = top_k; r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    uint32_t cached = 0;
    double pms = 0.0;
    int32_t first_tok = h->eng.prefill_slot_cached(
        slot, prompt, h->eng.dflash_enabled(), temp, top_k, top_p, r.rng, &cached, &pms
    );
    r.cur_tok = first_tok;
    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

void sabi_slot_save_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)sabi::SabiEngine::MAX_SLOTS) return;
    static_cast<SabiHandle*>(handle)->eng.commit_pending_prefix_snapshot(slot);
}

void sabi_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)sabi::SabiEngine::MAX_SLOTS) return;
    auto* h = static_cast<SabiHandle*>(handle);
    h->rt[slot].active = false;
    h->free_slot_kv(slot);
}

int32_t sabi_step_c1(void* handle, int32_t slot, int32_t rem_tokens,
                     int32_t* emitted_out, int32_t* emitted_cnt_out) {
    if (!handle || slot < 0 || slot >= (int32_t)sabi::SabiEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<SabiHandle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;

    uint32_t scap = eng.slot_max_ctx(slot);
    uint32_t slen = eng.seq_len(slot);
    if (slen + 16u >= scap && scap < eng.max_ctx()) {
        h->grow_slot_kv(slot, 2u);
        scap = eng.slot_max_ctx(slot);
    }
    uint32_t room = (slen + 1u < scap) ? (scap - slen - 1u) : 0u;
    if (room == 0u) return -3;

    if (eng.dflash_enabled() && rem_tokens >= 2 && room >= 10u && slen + 16u < eng.dflash_max_ctx()) {
        std::vector<int32_t> em;
        em.reserve(16);
        int32_t bonus = eng.dflash2_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em, (uint32_t)std::min(rem_tokens, 16));
        int cnt = std::min<int>((int)em.size(), std::min(rem_tokens, 16));
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    int32_t sid = slot, nxt = 0;
    eng.forward_batch_decode(&sid, &r.cur_tok, 1u, &nxt);
    if (r.temp > 0.0f) {
        auto dist = sabi::SabiEngine::build_filtered_dist(
            eng.last_logits(0), sabi::SabiConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p, nxt
        );
        nxt = sabi::SabiEngine::sample_dist(dist, r.rng);
    }
    r.cur_tok = nxt;
    emitted_out[0] = nxt;
    *emitted_cnt_out = 1;
    return 0;
}

int32_t sabi_step_batch(void* handle, const int32_t* slot_ids, int32_t B,
                        int32_t* emitted_out, int32_t* cnts_out) {
    if (!handle || B <= 0 || B > (int32_t)sabi::SabiEngine::MAX_SLOTS) return -1;
    auto* h = static_cast<SabiHandle*>(handle);
    auto& eng = h->eng;

    int32_t anchors[sabi::SabiEngine::MAX_SLOTS];
    float temps[sabi::SabiEngine::MAX_SLOTS];
    int32_t top_ks[sabi::SabiEngine::MAX_SLOTS];
    float top_ps[sabi::SabiEngine::MAX_SLOTS];
    uint64_t rngs[sabi::SabiEngine::MAX_SLOTS];
    bool all_df_room = eng.dflash_enabled();

    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        if (s < 0 || s >= (int32_t)sabi::SabiEngine::MAX_SLOTS) return -1;
        uint32_t scap = eng.slot_max_ctx(s);
        uint32_t slen = eng.seq_len(s);
        if (slen + 16u >= scap && scap < eng.max_ctx()) {
            h->grow_slot_kv(s, 2u);
            scap = eng.slot_max_ctx(s);
        }
        if (slen + 1u >= scap) return -3;
        if (slen + 10u >= scap || slen + 16u >= eng.dflash_max_ctx()) all_df_room = false;
        anchors[i] = h->rt[s].cur_tok;
        temps[i]   = h->rt[s].temp;
        top_ks[i]  = h->rt[s].top_k;
        top_ps[i]  = h->rt[s].top_p;
        rngs[i]    = h->rt[s].rng;
    }

    if (all_df_room) {
        eng.dflash2_batch_step_k7(slot_ids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)B, emitted_out, cnts_out);
        for (int i = 0; i < B; ++i) {
            int s = slot_ids[i];
            h->rt[s].rng = rngs[i];
            int cnt = cnts_out[i];
            if (cnt > 0) h->rt[s].cur_tok = emitted_out[i * 8 + (cnt - 1)];
        }
        return 0;
    }

    int32_t argmax_ids[sabi::SabiEngine::MAX_SLOTS] = {};
    eng.forward_batch_decode(slot_ids, anchors, (uint32_t)B, argmax_ids);
    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        auto& r = h->rt[s];
        int32_t nxt = argmax_ids[i];
        if (r.temp > 0.0f) {
            auto dist = sabi::SabiEngine::build_filtered_dist(
                eng.last_logits((uint32_t)i), sabi::SabiConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p, argmax_ids[i]
            );
            nxt = sabi::SabiEngine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[i * 8] = nxt;
        cnts_out[i] = 1;
    }
    return 0;
}

void sabi_get_dflash_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    const auto& st = static_cast<SabiHandle*>(handle)->eng.dflash_stats();
    if (cycles) *cycles = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted) *emitted = st.emitted;
}

} // extern "C"
