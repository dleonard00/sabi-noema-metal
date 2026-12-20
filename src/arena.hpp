#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "metal_bridge.h"

namespace ergo {

struct Slice {
    MMBuffer* buf = nullptr;
    size_t offset = 0;
    size_t size = 0;
    void* cpu_ptr = nullptr;
    uint64_t gpu_addr = 0;
};

// 16 GiB slab allocator with UltraFusion dual-die GPU first-touch page striping.
class MetalArena {
public:
    static constexpr size_t SLAB_SIZE = 16ull * 1024ull * 1024ull * 1024ull; // 16 GiB
    static constexpr size_t ALIGN = 4096ull;

    explicit MetalArena(MMContext* ctx, size_t slab_size = SLAB_SIZE, size_t total_hint = 0,
                        bool per_slab_residency = false, bool split_banks = false)
        : ctx_(ctx), slab_size_(slab_size), total_hint_(total_hint),
          per_slab_residency_(per_slab_residency), split_banks_(split_banks) {}

    void set_total_hint(size_t total_hint) { total_hint_ = total_hint; }
    void set_bank(int bank, size_t bank_hint = 0) {
        cur_bank_ = bank;
        bank_bytes_ = 0;
        bank_hint_ = bank_hint;
    }

    ~MetalArena() { release_all(); }

    void release_all() {
        for (auto* b : slabs_) {
            if (b) mm_buf_free(ctx_, b);
        }
        slabs_.clear();
        offsets_.clear();
        touched_bytes_.clear();
        slab_banks_.clear();
        total_bytes_ = 0;
        total_slab_bytes_ = 0;
        bank_bytes_ = 0;
        bank_hint_ = 0;
    }

    Slice alloc(size_t bytes) {
        size_t aligned = (bytes + ALIGN - 1) & ~(ALIGN - 1);
        if (aligned == 0) aligned = ALIGN;

        int want_bank = split_banks_
                            ? ((cur_bank_ >= 0) ? cur_bank_
                                                : ((total_hint_ > (64ull << 30) && total_bytes_ >= (total_hint_ / 2ull)) ? 1 : 0))
                            : 0;

        // Same-bank first-fit across existing slabs: eliminates 16–33 GiB of tail slab waste!
        for (size_t i = 0; i < slabs_.size(); ++i) {
            if (split_banks_ && slab_banks_[i] != want_bank) continue;
            if (offsets_[i] + aligned <= mm_buf_size(slabs_[i])) {
                size_t off = offsets_[i];
                offsets_[i] += aligned;
                MMBuffer* b = slabs_[i];
                total_bytes_ += aligned;
                bank_bytes_ += aligned;
                return Slice{
                    b, off, bytes,
                    static_cast<uint8_t*>(mm_buf_contents(b)) + off,
                    mm_buf_gpu_addr(b) + off
                };
            }
        }

        size_t new_slab_sz = slab_size_;
        size_t hint_rem = 0;
        if (split_banks_ && bank_hint_ > bank_bytes_) {
            hint_rem = bank_hint_ - bank_bytes_;
        } else if (!split_banks_ && total_hint_ > total_bytes_) {
            hint_rem = total_hint_ - total_bytes_;
        }
        if (hint_rem > 0) {
            constexpr size_t GRAN = 64ull * 1024ull * 1024ull;
            size_t rem_rounded = (hint_rem + GRAN - 1) & ~(GRAN - 1);
            if (rem_rounded < new_slab_sz) new_slab_sz = rem_rounded;
        }
        if (aligned > new_slab_sz) {
            constexpr size_t GRAN = 64ull * 1024ull * 1024ull;
            new_slab_sz = (aligned + GRAN - 1) & ~(GRAN - 1);
        }
        MMBuffer* b = nullptr;
        if (per_slab_residency_) {
            b = mm_buf_alloc_slab(ctx_, new_slab_sz);
        } else if (split_banks_) {
            b = mm_buf_alloc_bank(ctx_, new_slab_sz, want_bank);
        } else {
            b = mm_buf_alloc(ctx_, new_slab_sz);
        }
        if (!b) {
            fprintf(stderr, "[arena] FATAL: mm_buf_alloc(%.2f GiB) failed (total=%.2f GiB)\n",
                    (double)new_slab_sz / (1024.0 * 1024.0 * 1024.0),
                    (double)total_bytes_ / (1024.0 * 1024.0 * 1024.0));
            std::abort();
        }
        slabs_.push_back(b);
        offsets_.push_back(aligned);
        touched_bytes_.push_back(0);
        slab_banks_.push_back(want_bank);
        total_bytes_ += aligned;
        bank_bytes_ += aligned;
        total_slab_bytes_ += new_slab_sz;
        return Slice{
            b, 0, bytes,
            mm_buf_contents(b),
            mm_buf_gpu_addr(b)
        };
    }

    // Commit residency set AND fault every 16 KiB page from the GPU in UltraFusion striped order
    // BEFORE CPU pread touches the pages (prevents single-die NUMA bias on 19x 16 GiB slabs!).
    void commit_lazy() { mm_residency_commit(ctx_); }

    void commit_and_first_touch(MMPipeline* first_touch_pso) {
        mm_residency_commit(ctx_);
        if (!first_touch_pso || slabs_.empty()) return;

        MMArgTable* at = mm_argtable_create(ctx_, 4);
        struct FirstTouchParams {
            uint32_t start_page;
            uint32_t num_pages;
        };
        // Batch all non-split-bank slabs into ONE GPU command buffer (zero per-slab sync overhead!)
        if (!split_banks_ && !per_slab_residency_) {
            bool any = false;
            for (size_t i = 0; i < slabs_.size(); ++i) {
                size_t used = offsets_[i], prev = touched_bytes_[i];
                if (used <= prev) continue;
                uint32_t sp = static_cast<uint32_t>(prev / 16384ull);
                uint32_t ep = static_cast<uint32_t>((used + 16383ull) / 16384ull);
                if (ep <= sp) { touched_bytes_[i] = used; continue; }
                if (!any) {
                    mm_cmd_set_bank(ctx_, 0);
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    mm_enc_set_pipeline(ctx_, first_touch_pso);
                    any = true;
                }
                FirstTouchParams p{sp, ep - sp};
                uint64_t p_addr = mm_push_constants(ctx_, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, mm_buf_gpu_addr(slabs_[i]));
                mm_argtable_set_addr(at, 1, p_addr);
                mm_enc_set_argtable(ctx_, at);
                mm_enc_dispatch_tg(ctx_, ((ep - sp) + 255u) / 256u, 1, 1, 256, 1, 1);
                touched_bytes_[i] = (size_t)ep * 16384ull;
            }
            if (any) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
            }
        } else {
            for (size_t i = 0; i < slabs_.size(); ++i) {
                size_t used = offsets_[i];
                size_t prev = touched_bytes_[i];
                if (used <= prev) continue;
                uint32_t start_page = static_cast<uint32_t>(prev / 16384ull);
                uint32_t end_page   = static_cast<uint32_t>((used + 16383ull) / 16384ull);
                if (end_page <= start_page) { touched_bytes_[i] = used; continue; }
                uint32_t num_pages = end_page - start_page;
                uint32_t num_tgs   = (num_pages + 255u) / 256u;
                FirstTouchParams p{start_page, num_pages};

                mm_cmd_set_bank(ctx_, slab_banks_[i]);
                mm_cmd_begin(ctx_);
                mm_cmd_use_buf(ctx_, slabs_[i]);
                mm_enc_begin(ctx_);
                mm_enc_set_pipeline(ctx_, first_touch_pso);
                uint64_t p_addr = mm_push_constants(ctx_, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, mm_buf_gpu_addr(slabs_[i]));
                mm_argtable_set_addr(at, 1, p_addr);
                mm_enc_set_argtable(ctx_, at);
                mm_enc_dispatch_tg(ctx_, num_tgs, 1, 1, 256, 1, 1);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                touched_bytes_[i] = (size_t)end_page * 16384ull;
            }
            mm_cmd_set_bank(ctx_, 0);
        }
        mm_argtable_destroy(at);
    }

    size_t total_allocated_bytes() const { return total_bytes_; }
    size_t total_slab_bytes() const { return total_slab_bytes_; }
    size_t num_slabs() const { return slabs_.size(); }

private:
    MMContext* ctx_;
    size_t slab_size_;
    size_t total_hint_ = 0;
    bool per_slab_residency_ = false;
    bool split_banks_ = false;
    int cur_bank_ = -1;
    size_t bank_bytes_ = 0;
    size_t bank_hint_ = 0;
    std::vector<MMBuffer*> slabs_;
    std::vector<size_t> offsets_;
    std::vector<size_t> touched_bytes_;
    std::vector<int> slab_banks_;
    size_t total_bytes_ = 0;
    size_t total_slab_bytes_ = 0;
};

} // namespace ergo
