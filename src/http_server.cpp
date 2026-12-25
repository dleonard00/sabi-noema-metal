// ============================================================================
// sabi-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for sabicap/sabi-noema-1.5 + Q4_0 NAX DFlash
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// Byte-Level BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / c1..c8
// Continuous Batching / Zero-RSS GPU Batched Top-K + 4-Branch Caterpillar Tree.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace sabi;

static constexpr int32_t TOK_EOS_1      = 248044; // <|endoftext|>
static constexpr int32_t TOK_EOS_2      = 248046; // <|im_end|>
static constexpr int32_t TOK_TOOL_OPEN  = 248058; // <tool_call>
static constexpr int32_t TOK_TOOL_CLOSE = 248059; // </tool_call>
static constexpr int32_t TOK_THINK_OPEN = 248068; // <think>
static constexpr int32_t TOK_THINK_CLOSE= 248069; // </think>
static constexpr int32_t TOK_SPEC_MIN   = 248044;

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS_1 || t == TOK_EOS_2;
}

static bool dir_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[sabi-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[sabi-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.rfind("{\"error\"", 0) == 0) {
            res.error = resp;
            return res;
        }

        auto find_val_from = [&](const char* key, size_t start_pos) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat, start_pos);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val_from("ids", 0);
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') { if (p < resp.size()) ++p; break; }
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        size_t meta_off = p;
        auto find_val = [&](const char* key) -> size_t {
            size_t q = find_val_from(key, meta_off);
            return (q != std::string::npos) ? q : find_val_from(key, 0);
        };
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Qwen3.5 / MiMo-9B <think>...</think> Channel State Machine
// ============================================================================
struct SabiThinkState {
    bool in_think = false;
    StreamDetok detok;

    explicit SabiThinkState(bool starts_in_think) : in_think(starts_in_think) {}

    template <typename EmitFn>
    void push_token(int32_t tid, const BpeDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_THINK_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = true;
            return;
        }
        if (tid == TOK_THINK_CLOSE) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            in_think = false;
            return;
        }
        if (tid == TOK_TOOL_OPEN) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            emit_fn(std::string("<tool_call>"), in_think);
            return;
        }
        if (tid == TOK_TOOL_CLOSE) {
            std::string tail = detok.flush();
            if (!tail.empty()) emit_fn(tail, in_think);
            detok.clear();
            emit_fn(std::string("</tool_call>"), in_think);
            return;
        }
        if (tid >= TOK_SPEC_MIN) return;
        std::string d = detok.push_bytes(tbl->bytes_of(tid));
        if (!d.empty()) emit_fn(d, in_think);
    }

    template <typename EmitFn>
    void flush_all(EmitFn&& emit_fn) {
        std::string tail = detok.flush();
        if (!tail.empty()) emit_fn(tail, in_think);
    }
};

// ============================================================================
// Request / Event Queue & Dedicated C++ GPU Worker Thread (c1..c8!)
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
};

class NativeEngineWorker {
public:
    SabiEngine* eng = nullptr;
    SlotRuntime rt[SabiEngine::MAX_SLOTS];
    uint32_t max_slots = SabiEngine::MAX_SLOTS;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    // Elastic Contiguous Global KV Pool Allocator (up to 128 x 4K = 524,288 tokens, span=1..64 -> up to 262,144/slot!)
    uint32_t num_kv_blocks_ = SabiEngine::NUM_KV_BLOCKS;
    uint8_t  kv_blk_used_[SabiEngine::MAX_KV_BLOCKS] = {};
    uint64_t kv_blk_gen_[SabiEngine::MAX_KV_BLOCKS] = {};
    uint64_t kv_gen_clock_ = 0ull;
    int      slot_kv_blk_[SabiEngine::MAX_SLOTS];
    uint32_t slot_kv_span_[SabiEngine::MAX_SLOTS] = {};
    uint64_t slot_kv_gen_[SabiEngine::MAX_SLOTS] = {};

    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};
    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};

    void start(SabiEngine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)SabiEngine::MAX_SLOTS);
        num_kv_blocks_ = std::min(eng->num_kv_blocks(), (uint32_t)SabiEngine::MAX_KV_BLOCKS);
        free_slots.clear();
        kv_gen_clock_ = 0ull;
        for (uint32_t i = 0; i < SabiEngine::MAX_KV_BLOCKS; ++i) {
            kv_blk_used_[i] = 0u;
            kv_blk_gen_[i] = 0ull;
        }
        for (uint32_t i = 0; i < SabiEngine::MAX_SLOTS; ++i) {
            slot_kv_blk_[i] = -1;
            slot_kv_span_[i] = 0u;
            slot_kv_gen_[i] = 0ull;
        }
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back(i);
        worker_thread = std::thread([this]() { run(); });
    }

    uint32_t max_slot_span() const {
        uint32_t s = (eng->max_ctx() + SabiEngine::KV_BLOCK_TOK - 1u) / SabiEngine::KV_BLOCK_TOK;
        return std::clamp(s, 1u, num_kv_blocks_);
    }

    uint32_t count_free_kv_blocks() const {
        uint32_t c = 0u;
        for (uint32_t b = 0; b < num_kv_blocks_; ++b) if (!kv_blk_used_[b]) ++c;
        return c;
    }

    uint32_t desired_kv_span(uint32_t plen, int max_toks, uint32_t extra_queue_reserve = 0u) const {
        uint32_t cap = eng->max_ctx();
        uint32_t mspan = max_slot_span();
        uint32_t min_span = std::clamp((plen + 64u + SabiEngine::KV_BLOCK_TOK - 1u) / SabiEngine::KV_BLOCK_TOK, 1u, mspan);
        uint32_t mt = (max_toks > 0) ? (uint32_t)std::min<int64_t>((int64_t)max_toks, (int64_t)cap) : 512u;
        uint32_t need = (uint32_t)std::min<uint64_t>((uint64_t)cap, (uint64_t)plen + (uint64_t)mt + 32ull);
        uint32_t span = std::clamp((need + SabiEngine::KV_BLOCK_TOK - 1u) / SabiEngine::KV_BLOCK_TOK, min_span, mspan);
        // Fair-share headroom cap during concurrent bursts so one request's max_tokens doesn't starve queued slots!
        if (extra_queue_reserve > 0u && span > min_span) {
            uint32_t free_blks = count_free_kv_blocks();
            uint32_t fair_cap = (free_blks > extra_queue_reserve) ? (free_blks - extra_queue_reserve) : min_span;
            if (fair_cap < min_span) fair_cap = min_span;
            if (span > fair_cap) span = fair_cap;
        }
        return span;
    }

    int find_free_kv_run(uint32_t span) const {
        if (span == 0u || span > num_kv_blocks_) return -1;
        uint32_t run = 0u;
        for (uint32_t b = 0; b < num_kv_blocks_; ++b) {
            if (!kv_blk_used_[b]) {
                if (++run == span) return (int)(b + 1u - span);
            } else {
                run = 0u;
            }
        }
        return -1;
    }

    bool alloc_kv_for_slot(uint32_t sid, uint32_t plen, int max_toks, uint32_t extra_queue_reserve = 0u) {
        uint32_t mspan = max_slot_span();
        uint32_t min_span = std::clamp((plen + 64u + SabiEngine::KV_BLOCK_TOK - 1u) / SabiEngine::KV_BLOCK_TOK, 1u, mspan);
        uint32_t span = desired_kv_span(plen, max_toks, extra_queue_reserve);
        // Fast-path: preserve live-slot FA KV if its previous span is still free & untouched (supports in-place trailing growth!)
        if (slot_kv_blk_[sid] >= 0 && slot_kv_span_[sid] > 0u && slot_kv_gen_[sid] > 0ull) {
            uint32_t prev_b = (uint32_t)slot_kv_blk_[sid];
            uint32_t prev_s = slot_kv_span_[sid];
            if (prev_b + span <= num_kv_blocks_) {
                uint32_t check_live = std::min(prev_s, span);
                bool ok = true;
                for (uint32_t k = 0; k < span; ++k) {
                    if (kv_blk_used_[prev_b + k]) { ok = false; break; }
                }
                if (ok) {
                    for (uint32_t k = 0; k < check_live; ++k) {
                        if (kv_blk_gen_[prev_b + k] != slot_kv_gen_[sid]) { ok = false; break; }
                    }
                }
                if (ok) {
                    for (uint32_t k = 0; k < span; ++k) {
                        kv_blk_used_[prev_b + k] = 1u;
                        kv_blk_gen_[prev_b + k] = slot_kv_gen_[sid];
                    }
                    slot_kv_span_[sid] = span;
                    eng->set_slot_kv((int)sid, prev_b * SabiEngine::KV_BLOCK_TOK, span * SabiEngine::KV_BLOCK_TOK, false);
                    return true;
                }
            }
        }
        // Try desired span, gracefully tightening down to min_span under heavy burst pressure
        int base = -1;
        uint32_t chosen_span = span;
        while (chosen_span >= min_span) {
            base = find_free_kv_run(chosen_span);
            if (base >= 0) break;
            if (chosen_span == min_span) break;
            --chosen_span;
        }
        if (base < 0) return false;
        uint64_t g = ++kv_gen_clock_;
        for (uint32_t k = 0; k < chosen_span; ++k) {
            kv_blk_used_[(uint32_t)base + k] = 1u;
            kv_blk_gen_[(uint32_t)base + k] = g;
        }
        slot_kv_blk_[sid] = base;
        slot_kv_span_[sid] = chosen_span;
        slot_kv_gen_[sid] = g;
        eng->set_slot_kv((int)sid, (uint32_t)base * SabiEngine::KV_BLOCK_TOK, chosen_span * SabiEngine::KV_BLOCK_TOK, true);
        return true;
    }

    // Grow an active slot's KV span during long generation (zero-copy in-place if trailing blocks free, else GPU DMA relocate!)
    bool try_grow_kv_for_slot(uint32_t sid, uint32_t add_blocks = 2u) {
        if (slot_kv_blk_[sid] < 0) return false;
        uint32_t cur_b = (uint32_t)slot_kv_blk_[sid];
        uint32_t cur_s = slot_kv_span_[sid];
        uint32_t mspan = max_slot_span();
        if (cur_s >= mspan) return false;
        uint32_t want_add = std::min(add_blocks, mspan - cur_s);
        // 1. Zero-copy in-place trailing growth
        uint32_t avail = 0u;
        while (avail < want_add && (cur_b + cur_s + avail) < num_kv_blocks_ && !kv_blk_used_[cur_b + cur_s + avail]) {
            ++avail;
        }
        if (avail > 0u) {
            for (uint32_t k = 0; k < avail; ++k) {
                kv_blk_used_[cur_b + cur_s + k] = 1u;
                kv_blk_gen_[cur_b + cur_s + k] = slot_kv_gen_[sid];
            }
            slot_kv_span_[sid] = cur_s + avail;
            eng->extend_slot_kv_inplace((int)sid, slot_kv_span_[sid] * SabiEngine::KV_BLOCK_TOK);
            return true;
        }
        // 2. Relocate to a larger non-overlapping contiguous free run via GPU DMA
        uint32_t new_span = cur_s + want_add;
        while (new_span > cur_s) {
            int nb = find_free_kv_run(new_span);
            if (nb >= 0) {
                uint64_t g = ++kv_gen_clock_;
                for (uint32_t k = 0; k < new_span; ++k) {
                    kv_blk_used_[(uint32_t)nb + k] = 1u;
                    kv_blk_gen_[(uint32_t)nb + k] = g;
                }
                eng->relocate_slot_kv((int)sid, (uint32_t)nb * SabiEngine::KV_BLOCK_TOK, new_span * SabiEngine::KV_BLOCK_TOK);
                for (uint32_t k = 0; k < cur_s; ++k) kv_blk_used_[cur_b + k] = 0u;
                slot_kv_blk_[sid] = nb;
                slot_kv_span_[sid] = new_span;
                slot_kv_gen_[sid] = g;
                return true;
            }
            --new_span;
        }
        return false;
    }

    void free_kv_for_slot(uint32_t sid) {
        if (slot_kv_blk_[sid] >= 0 && slot_kv_span_[sid] > 0u) {
            uint32_t b = (uint32_t)slot_kv_blk_[sid];
            for (uint32_t k = 0; k < slot_kv_span_[sid] && (b + k) < num_kv_blocks_; ++k) {
                kv_blk_used_[b + k] = 0u;
            }
        }
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& st = eng->dflash_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        rt[sid].active = false;
        free_kv_for_slot(sid);
        active.erase(sid);
        free_slots.push_back(sid);
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    if (pending.empty() && !stop_flag.load()) {
                        lk.unlock();
                        auto t_spin = std::chrono::steady_clock::now();
                        bool got = false;
                        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin).count() < 15.0) {
                            {
                                std::lock_guard<std::mutex> slk(pend_mu);
                                if (!pending.empty() || stop_flag.load()) { got = true; break; }
                            }
                            std::this_thread::yield();
                        }
                        lk.lock();
                        if (!got && pending.empty() && !stop_flag.load()) {
                            pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                                return !pending.empty() || stop_flag.load();
                            });
                        }
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty burst coalescing: 0.00ms on c1 (open_conns<=1 & inflight_tok==0); packs c2..c32 bursts!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 45 : 4);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    pending.pop_front();
                    if (!req->cancelled.load(std::memory_order_relaxed)) to_admit.push_back(std::move(req));
                }
            }
            if (to_admit.empty()) break;

            std::vector<std::vector<std::shared_ptr<GenRequest>>> bat_waves;
            std::vector<std::shared_ptr<GenRequest>> cur_wave;
            std::vector<std::shared_ptr<GenRequest>> single_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                if (plen <= 256u && !eng->has_prefix_hit(req->prompt_ids)) {
                    if (bat_toks + plen > eng->prefill_chunk() && !cur_wave.empty()) {
                        bat_waves.push_back(std::move(cur_wave));
                        cur_wave.clear();
                        bat_toks = 0u;
                    }
                    cur_wave.push_back(std::move(req));
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(std::move(req));
                }
            }
            if (!cur_wave.empty()) bat_waves.push_back(std::move(cur_wave));
            std::vector<std::shared_ptr<GenRequest>> deferred_reqs;

            for (auto& bat_reqs : bat_waves) {
                if (bat_reqs.size() == 1u) {
                    single_reqs.push_back(std::move(bat_reqs[0]));
                    continue;
                }
                uint32_t n_bat = 0u;
                int32_t  sids[SabiEngine::MAX_SLOTS];
                float    temps[SabiEngine::MAX_SLOTS];
                int32_t  top_ks[SabiEngine::MAX_SLOTS];
                float    top_ps[SabiEngine::MAX_SLOTS];
                uint64_t rngs[SabiEngine::MAX_SLOTS];
                int32_t  first_toks[SabiEngine::MAX_SLOTS];
                std::vector<const std::vector<int32_t>*> prompts;
                std::vector<ActiveSlot> sls;
                prompts.reserve(bat_reqs.size());
                sls.reserve(bat_reqs.size());

                for (size_t i = 0; i < bat_reqs.size(); ++i) {
                    auto& req = bat_reqs[i];
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    if (free_slots.empty()) { deferred_reqs.push_back(std::move(req)); continue; }
                    uint32_t sid = free_slots.front();
                    uint32_t q_res = (uint32_t)((bat_reqs.size() - 1u - i) + single_reqs.size());
                    if (!alloc_kv_for_slot(sid, plen, req->max_tokens, q_res)) {
                        deferred_reqs.push_back(std::move(req));
                        continue;
                    }
                    free_slots.erase(free_slots.begin());
                    auto& r = rt[sid];
                    r.active = true;
                    r.temp = req->temperature;
                    r.top_k = req->top_k;
                    r.top_p = req->top_p;
                    r.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);

                    ActiveSlot sl;
                    sl.slot_id = sid;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.cached_tokens = 0;

                    sids[n_bat] = (int32_t)sid;
                    prompts.push_back(&req->prompt_ids);
                    temps[n_bat] = r.temp;
                    top_ks[n_bat] = r.top_k;
                    top_ps[n_bat] = r.top_p;
                    rngs[n_bat] = r.rng;
                    sls.push_back(std::move(sl));
                    ++n_bat;
                }
                if (n_bat == 0u) continue;

                eng->prefill_batch_cold(sids, prompts, eng->dflash_enabled(), temps, top_ks, top_ps, rngs, first_toks);

                std::vector<uint32_t> snap_sids;
                for (uint32_t i = 0; i < n_bat; ++i) {
                    ActiveSlot& sl = sls[i];
                    uint32_t sid = sl.slot_id;
                    rt[sid].rng = rngs[i];
                    rt[sid].cur_tok = first_toks[i];
                    bool done_now = handle_tokens(sl, &first_toks[i], 1);
                    if (sl.prompt_tokens >= 128u) snap_sids.push_back(sid);
                    if (done_now) {
                        rt[sid].active = false;
                        free_kv_for_slot(sid);
                        free_slots.push_back(sid);
                    } else {
                        active[sid] = std::move(sl);
                    }
                }
                for (uint32_t sid : snap_sids) eng->commit_pending_prefix_snapshot((int)sid);
                sync_stats();
            }

            for (size_t si = 0; si < single_reqs.size(); ++si) {
                auto& req = single_reqs[si];
                if (free_slots.empty()) { deferred_reqs.push_back(std::move(req)); continue; }
                uint32_t sid = eng->pick_best_slot(free_slots, req->prompt_ids);
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                uint32_t q_res = (uint32_t)(single_reqs.size() - 1u - si);
                if (!alloc_kv_for_slot(sid, plen, req->max_tokens, q_res)) {
                    deferred_reqs.push_back(std::move(req));
                    continue;
                }
                auto fit = std::find(free_slots.begin(), free_slots.end(), sid);
                if (fit != free_slots.end()) free_slots.erase(fit);
                else { sid = free_slots.front(); free_slots.erase(free_slots.begin()); }
                auto& r = rt[sid];
                r.active = true;
                r.temp = req->temperature;
                r.top_k = req->top_k;
                r.top_p = req->top_p;
                r.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);

                uint32_t cached = 0;
                double pf_ms = 0.0;
                int32_t first_tok = eng->prefill_slot_cached(
                    (int)sid, req->prompt_ids, eng->dflash_enabled(),
                    r.temp, r.top_k, r.top_p, r.rng, &cached, &pf_ms, &req->cancelled
                );
                if (req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    done.cached_tokens = cached;
                    req->push_event(done);
                    r.active = false;
                    free_kv_for_slot(sid);
                    free_slots.push_back(sid);
                    continue;
                }
                r.cur_tok = first_tok;

                ActiveSlot sl;
                sl.slot_id = sid;
                sl.req = req;
                sl.prompt_tokens = plen;
                sl.cached_tokens = cached;

                bool done_now = handle_tokens(sl, &first_tok, 1);
                if (plen >= 128u) {
                    eng->commit_pending_prefix_snapshot((int)sid);
                }
                sync_stats();
                if (done_now) {
                    r.active = false;
                    free_kv_for_slot(sid);
                    free_slots.push_back(sid);
                } else {
                    active[sid] = std::move(sl);
                }
            }
            if (!deferred_reqs.empty()) {
                std::lock_guard<std::mutex> lk(pend_mu);
                for (auto it = deferred_reqs.rbegin(); it != deferred_reqs.rend(); ++it) {
                    pending.push_front(std::move(*it));
                }
                break; // wait for active slots to free KV blocks
            }
        }
    }

    void run() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        int32_t out_c1[128];
        int32_t cnt_c1 = 0;
        int32_t sids[SabiEngine::MAX_SLOTS];
        int32_t out_batch[SabiEngine::MAX_SLOTS * 16];
        int32_t cnt_batch[SabiEngine::MAX_SLOTS];

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                auto& r = rt[sid];
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                uint32_t slen = eng->seq_len((int)sid);
                uint32_t scap = eng->slot_max_ctx((int)sid);
                if (slen + 10u >= scap && scap < eng->max_ctx()) {
                    try_grow_kv_for_slot(sid, 4u);
                    scap = eng->slot_max_ctx((int)sid);
                }
                uint32_t room = (slen + 1u < scap) ? (scap - slen - 1u) : 0u;
                cnt_c1 = 0;
                if (rem <= 0 || room == 0u) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    release_slot_id(sid);
                    continue;
                }
                if (eng->dflash_enabled() && rem >= 2 && room >= 10u && (slen + 10u <= eng->dflash_max_ctx())) {
                    std::vector<int32_t> em;
                    em.reserve(128);
                    int32_t bonus = eng->dflash2_step_slot((int)sid, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em, (uint32_t)std::min(rem, 128));
                    cnt_c1 = std::min<int>((int)em.size(), std::min(rem, 128));
                    for (int i = 0; i < cnt_c1; ++i) out_c1[i] = em[i];
                    r.cur_tok = bonus;
                } else {
                    int32_t s_id = (int32_t)sid, nxt = 0;
                    uint32_t ar_tk = (eng->gpu_topk_mode() >= 1 && r.temp > 0.0f && r.top_k >= 1 && r.top_k <= 64) ? (uint32_t)r.top_k : 0u;
                    eng->forward_batch_decode(&s_id, &r.cur_tok, 1u, &nxt, ar_tk);
                    if (r.temp > 0.0f) {
                        auto dist = ar_tk
                            ? eng->build_filtered_dist_from_topk(0u, ar_tk, ar_tk, r.temp, r.top_p)
                            : SabiEngine::build_filtered_dist(eng->last_logits(0), SabiConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p, nxt);
                        nxt = SabiEngine::sample_dist(dist, r.rng);
                    }
                    r.cur_tok = nxt;
                    out_c1[0] = nxt;
                    cnt_c1 = 1;
                }
                sync_stats();
                if (cnt_c1 <= 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    release_slot_id(sid);
                } else if (handle_tokens(sl, out_c1, cnt_c1)) {
                    release_slot_id(sid);
                }
            } else {
                // Per-slot room check & dynamic KV growth: only finish slots that actually hit max_ctx/full pool!
                std::vector<uint32_t> full_drop;
                for (auto& kv : active) {
                    uint32_t sid = kv.first;
                    uint32_t slen = eng->seq_len((int)sid);
                    uint32_t scap = eng->slot_max_ctx((int)sid);
                    if (slen + 10u >= scap && scap < eng->max_ctx()) {
                        try_grow_kv_for_slot(sid, 2u);
                        scap = eng->slot_max_ctx((int)sid);
                    }
                    if (slen + 1u >= scap) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = kv.second.prompt_tokens;
                        done.cached_tokens = kv.second.cached_tokens;
                        done.gen_tokens = kv.second.gen_tokens;
                        done.finish_length = true;
                        kv.second.req->push_event(done);
                        full_drop.push_back(sid);
                    }
                }
                for (uint32_t sid : full_drop) release_slot_id(sid);
                if (active.size() <= 1u) continue;

                int32_t n_act = 0;
                for (auto& kv : active) {
                    if (n_act >= (int32_t)max_slots) break;
                    sids[n_act++] = (int32_t)kv.first;
                }
                int32_t anchors[SabiEngine::MAX_SLOTS];
                float temps[SabiEngine::MAX_SLOTS];
                int32_t top_ks[SabiEngine::MAX_SLOTS];
                float top_ps[SabiEngine::MAX_SLOTS];
                uint64_t rngs[SabiEngine::MAX_SLOTS];
                bool all_df_room = eng->dflash_enabled();
                for (int32_t i = 0; i < n_act; ++i) {
                    int s = sids[i];
                    uint32_t slen = eng->seq_len(s);
                    uint32_t scap = eng->slot_max_ctx(s);
                    if (slen + 10u >= scap || slen + 10u > eng->dflash_max_ctx()) all_df_room = false;
                    anchors[i] = rt[s].cur_tok;
                    temps[i]   = rt[s].temp;
                    top_ks[i]  = rt[s].top_k;
                    top_ps[i]  = rt[s].top_p;
                    rngs[i]    = rt[s].rng;
                }
                if (all_df_room) {
                    eng->dflash2_batch_step_k7(sids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)n_act, out_batch, cnt_batch);
                    for (int32_t i = 0; i < n_act; ++i) {
                        int s = sids[i];
                        rt[s].rng = rngs[i];
                        int cnt = cnt_batch[i];
                        if (cnt > 0) rt[s].cur_tok = out_batch[i * 8 + (cnt - 1)];
                    }
                } else {
                    int32_t argmax_ids[SabiEngine::MAX_SLOTS] = {};
                    eng->forward_batch_decode(sids, anchors, (uint32_t)n_act, argmax_ids);
                    for (int32_t i = 0; i < n_act; ++i) {
                        int s = sids[i];
                        auto& r = rt[s];
                        int32_t nxt = argmax_ids[i];
                        if (r.temp > 0.0f) {
                            auto dist = SabiEngine::build_filtered_dist(eng->last_logits((uint32_t)i), SabiConfig::VOCAB_SIZE, r.temp, r.top_k, r.top_p, argmax_ids[i]);
                            nxt = SabiEngine::sample_dist(dist, r.rng);
                        }
                        r.cur_tok = nxt;
                        out_batch[i * 8] = nxt;
                        cnt_batch[i] = 1;
                    }
                }
                sync_stats();
                for (int32_t i = 0; i < n_act; ++i) {
                    uint32_t sid = (uint32_t)sids[i];
                    auto it = active.find(sid);
                    if (it == active.end()) continue;
                    int cnt = cnt_batch[i];
                    if (handle_tokens(it->second, out_batch + i * 8, cnt)) {
                        release_slot_id(sid);
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    SabiEngine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = "sabi-noema-1.5";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    static constexpr size_t MAX_HTTP_BODY = 128ull * 1024 * 1024;
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY) return false;
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY) return false;
        buf.reserve(std::min<size_t>(content_length, (size_t)(64ull * 1024 * 1024)));
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc, bool include_status) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    char buf[640];
    if (include_status) {
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"sabi-noema-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->total_kv_tok(),
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    } else {
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"sabi-noema-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->total_kv_tok(),
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    }
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[640];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"sabi-noema-metal\"},"
        "{\"id\":\"sabicap/sabi-noema-1.5\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"sabi-noema-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now, now);
    return std::string(buf);
}

struct TokGuard {
    std::atomic<uint32_t>& cnt;
    explicit TokGuard(std::atomic<uint32_t>& c) : cnt(c) { cnt.fetch_add(1u, std::memory_order_acq_rel); }
    ~TokGuard() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
};

// ============================================================================
// Qwen-XML & JSON <tool_call> Parser -> OpenAI structured tool_calls
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

static std::string tc_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string tc_strip_edge_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') a += 1;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') b -= 1;
    return s.substr(a, b - a);
}

static void tc_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

static bool tc_parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800u) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            if ((unsigned char)c < 0x20u) return false;
            out.push_back(c);
        }
    }
    return false;
}

static bool tc_validate_json_value(const std::string& s, size_t& p, int depth) {
    if (depth > 64) return false;
    tc_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return tc_parse_json_string(s, p, tmp); }
    if (c == '{') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            tc_skip_ws(s, p);
            std::string k;
            if (!tc_parse_json_string(s, p, k)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (c == '[') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') ++p;
        else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
        else return false;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        return true;
    }
    return false;
}

static bool tc_is_valid_json(const std::string& s) {
    size_t p = 0;
    if (!tc_validate_json_value(s, p, 0)) return false;
    tc_skip_ws(s, p);
    return p == s.size();
}

static std::string tc_encode_param_value(const std::string& raw) {
    if (!raw.empty()) {
        std::string trimmed = tc_trim(raw);
        if (!trimmed.empty() && trimmed[0] != '"' && tc_is_valid_json(trimmed)) return trimmed;
    }
    return "\"" + json_escape(raw) + "\"";
}

static bool tc_parse_function_xml(const std::string& body, bool allow_unclosed, ParsedToolCall& out) {
    size_t fpos = body.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fgt = body.find('>', fpos + 10);
    if (fgt == std::string::npos) return false;
    std::string fname = tc_trim(body.substr(fpos + 10, fgt - (fpos + 10)));
    if (fname.empty()) return false;
    size_t fend = body.find("</function>", fgt + 1);
    if (fend == std::string::npos) {
        if (!allow_unclosed) return false;
        fend = body.size();
    }
    std::string inner = body.substr(fgt + 1, fend - (fgt + 1));
    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t ppos = inner.find("<parameter=", pos);
        if (ppos == std::string::npos) break;
        size_t pgt = inner.find('>', ppos + 11);
        if (pgt == std::string::npos) break;
        std::string key = tc_trim(inner.substr(ppos + 11, pgt - (ppos + 11)));
        size_t pend = inner.find("</parameter>", pgt + 1);
        size_t val_end = (pend != std::string::npos) ? pend : inner.size();
        std::string raw_val = tc_strip_edge_newline(inner.substr(pgt + 1, val_end - (pgt + 1)));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(tc_encode_param_value(raw_val));
        }
        pos = (pend != std::string::npos) ? (pend + 12) : inner.size();
    }
    args.push_back('}');
    out.name = std::move(fname);
    out.arguments_json = std::move(args);
    return true;
}

static bool tc_parse_json_call(const std::string& body, ParsedToolCall& out) {
    std::string s = tc_trim(body);
    if (s.empty() || s[0] != '{') return false;
    size_t p = 1;
    std::string name;
    std::string args = "{}";
    while (p < s.size()) {
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (!tc_parse_json_string(s, p, key)) return false;
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        tc_skip_ws(s, p);
        size_t vstart = p;
        if (!tc_validate_json_value(s, p, 0)) return false;
        size_t vend = p;
        if (key == "name") {
            size_t sp = vstart;
            tc_parse_json_string(s, sp, name);
        } else if (key == "arguments" || key == "args") {
            if (vstart < vend && s[vstart] == '{') {
                args = s.substr(vstart, vend - vstart);
            } else if (vstart < vend && s[vstart] == '"') {
                size_t sp = vstart;
                std::string unesc;
                if (tc_parse_json_string(s, sp, unesc)) {
                    std::string tr = tc_trim(unesc);
                    if (!tr.empty() && tr[0] == '{' && tc_is_valid_json(tr)) args = std::move(tr);
                }
            }
        }
    }
    if (name.empty()) return false;
    out.name = std::move(name);
    out.arguments_json = std::move(args);
    return true;
}

static void extract_qwen_tool_calls(
    const std::string& text,
    std::string& clean_content,
    std::vector<ParsedToolCall>& calls
) {
    calls.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t op = text.find("<tool_call>", pos);
        if (op == std::string::npos) break;
        size_t cl = text.find("</tool_call>", op + 11);
        size_t body_end = (cl != std::string::npos) ? cl : text.size();
        size_t span_end = (cl != std::string::npos) ? (cl + 12) : text.size();
        std::string inner = text.substr(op + 11, body_end - (op + 11));
        ParsedToolCall tc;
        if (tc_parse_function_xml(inner, true, tc) || tc_parse_json_call(inner, tc)) {
            calls.push_back(std::move(tc));
            spans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 11;
        }
    }
    std::string rem;
    rem.reserve(text.size());
    size_t cur = 0;
    for (const auto& sp : spans) {
        if (sp.first > cur) rem.append(text, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < text.size()) rem.append(text, cur, text.size() - cur);

    std::vector<std::pair<size_t, size_t>> fspans;
    pos = 0;
    while (pos < rem.size()) {
        size_t op = rem.find("<function=", pos);
        if (op == std::string::npos) break;
        size_t cl = rem.find("</function>", op + 10);
        if (cl == std::string::npos) break;
        size_t span_end = cl + 11;
        std::string block = rem.substr(op, span_end - op);
        ParsedToolCall tc;
        if (tc_parse_function_xml(block, false, tc)) {
            calls.push_back(std::move(tc));
            fspans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 10;
        }
    }
    if (calls.empty()) { clean_content = text; return; }
    clean_content.clear();
    clean_content.reserve(rem.size());
    cur = 0;
    for (const auto& sp : fspans) {
        if (sp.first > cur) clean_content.append(rem, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < rem.size()) clean_content.append(rem, cur, rem.size() - cur);
    size_t b = clean_content.size();
    while (b > 0 && (clean_content[b - 1] == ' ' || clean_content[b - 1] == '\t' ||
                     clean_content[b - 1] == '\r' || clean_content[b - 1] == '\n')) --b;
    clean_content.resize(b);
    bool all_ws = true;
    for (char c : clean_content) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
    }
    if (all_ws) clean_content.clear();
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool streaming) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (streaming) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"call_").append(std::to_string(i))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct ToolStreamFilter {
    bool in_tool = false;
    bool saw_non_ws = false;
    std::string pending;
    std::string tool_buf;

    static size_t partial_tag_suffix(const std::string& s) {
        static constexpr const char* TAGS[2] = {"<tool_call>", "<function="};
        static constexpr size_t LENS[2] = {11, 10};
        size_t best = 0;
        for (int t = 0; t < 2; ++t) {
            size_t max_k = s.size() < (LENS[t] - 1) ? s.size() : (LENS[t] - 1);
            for (size_t k = max_k; k > best; --k) {
                if (s.compare(s.size() - k, k, TAGS[t], k) == 0) { best = k; break; }
            }
        }
        return best;
    }

    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        if (in_tool) { tool_buf.append(chunk); return {}; }
        pending.append(chunk);
        size_t p1 = pending.find("<tool_call>");
        size_t p2 = pending.find("<function=");
        size_t pos = p1 < p2 ? p1 : p2;
        if (pos != std::string::npos) {
            std::string pre = pending.substr(0, pos);
            tool_buf.append(pending, pos, std::string::npos);
            pending.clear();
            in_tool = true;
            if (!saw_non_ws) {
                bool pre_all_ws = true;
                for (char c : pre) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { pre_all_ws = false; break; }
                }
                if (pre_all_ws) return {};
                saw_non_ws = true;
            }
            return pre;
        }
        if (!saw_non_ws) {
            size_t first_non_ws = 0;
            while (first_non_ws < pending.size() &&
                   (pending[first_non_ws] == ' ' || pending[first_non_ws] == '\t' ||
                    pending[first_non_ws] == '\r' || pending[first_non_ws] == '\n')) ++first_non_ws;
            if (first_non_ws == pending.size()) return {};
            size_t hold = partial_tag_suffix(pending);
            if (pending.size() - hold <= first_non_ws) return {};
            saw_non_ws = true;
        }
        size_t hold = partial_tag_suffix(pending);
        size_t emit_len = pending.size() - hold;
        if (emit_len == 0) return {};
        std::string out = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return out;
    }

    void finish(std::string& tail_content, std::vector<ParsedToolCall>& calls) {
        tail_content.clear();
        calls.clear();
        if (!in_tool) {
            tail_content = std::move(pending);
            pending.clear();
            return;
        }
        extract_qwen_tool_calls(tool_buf, tail_content, calls);
        tool_buf.clear();
    }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "openai"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
    }
    uint32_t mctx = sc->eng->max_ctx();
    if (pp.ids.size() >= mctx) {
        char ebuf[256];
        snprintf(ebuf, sizeof(ebuf),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            pp.ids.size(), mctx);
        return send_http_json(fd, 400, "Bad Request", std::string(ebuf), req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    uint32_t avail_out = mctx - (uint32_t)pp.ids.size();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = std::max(1, std::min<int>(pp.max_tokens, (int)avail_out));
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->in_thinking = pp.in_thinking;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    SabiThinkState ts(greq->in_thinking);
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        ToolStreamFilter tool_filter;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = ts.in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                    std::string emit_d = is_r ? d : tool_filter.push(d);
                    if (emit_d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(emit_d);
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    ts.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                ts.flush_all([&](const std::string& tail, bool is_r) {
                    std::string emit_t = is_r ? tail : tool_filter.push(tail);
                    if (emit_t.empty()) return;
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"")
                        .append(json_escape(emit_t)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        std::string tail_content;
        std::vector<ParsedToolCall> parsed_calls;
        tool_filter.finish(tail_content, parsed_calls);
        if (!tail_content.empty()) {
            std::string tc_c = "data: {\"id\":\"" + req_id +
                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_c.append("\"role\":\"assistant\","); first_delta = false; }
            tc_c.append("\"content\":\"").append(json_escape(tail_content)).append("\"},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_c)) return false;
        }
        if (!parsed_calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id +
                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                ",\"model\":\"" + esc_model + "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
            tc_chunk.append("\"tool_calls\":").append(format_tool_calls_json(parsed_calls, true))
                    .append("},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                ts.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            ts.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string clean_content;
    std::vector<ParsedToolCall> parsed_calls;
    extract_qwen_tool_calls(content_acc, clean_content, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(clean_content.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(clean_content)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "completions"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
    }
    uint32_t mctx = sc->eng->max_ctx();
    if (pp.ids.size() >= mctx) {
        char ebuf[256];
        snprintf(ebuf, sizeof(ebuf),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}",
            pp.ids.size(), mctx);
        return send_http_json(fd, 400, "Bad Request", std::string(ebuf), req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    uint32_t avail_out = mctx - (uint32_t)pp.ids.size();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = std::max(1, std::min<int>(pp.max_tokens, (int)avail_out));
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->in_thinking = false;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= TOK_SPEC_MIN) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= TOK_SPEC_MIN) continue;
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(pp.error) + "\"}}", req.keep_alive);
    }
    uint32_t mctx = sc->eng->max_ctx();
    if (pp.ids.size() >= mctx) {
        char ebuf[256];
        snprintf(ebuf, sizeof(ebuf),
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens).\"}}",
            pp.ids.size(), mctx);
        return send_http_json(fd, 400, "Bad Request", std::string(ebuf), req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    uint32_t avail_out = mctx - (uint32_t)pp.ids.size();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = std::max(1, std::min<int>(pp.max_tokens, (int)avail_out));
    greq->temperature = pp.temperature;
    greq->top_p = pp.top_p;
    greq->top_k = pp.top_k;
    greq->seed = pp.seed;
    greq->in_thinking = pp.in_thinking;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    SabiThinkState ts(greq->in_thinking);
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, 10000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = ts.in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    int bt = is_r ? 0 : 1;
                    if (!cur_delta.empty() && bt != delta_btype) flush_delta();
                    delta_btype = bt;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    ts.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                ts.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            ts.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    TokGuard conn_guard(sc->worker->open_conns);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && req.path == "/health") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, true), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/stats") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, false), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir  = getenv("SABI_MODEL_DIR")  ? getenv("SABI_MODEL_DIR")  : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : "");
    std::string dflash_dir = getenv("SABI_DFLASH_DIR") ? getenv("SABI_DFLASH_DIR") : (getenv("DRAFT_DIR") ? getenv("DRAFT_DIR") : "");
    std::string model_name = getenv("SABI_MODEL_NAME") ? getenv("SABI_MODEL_NAME") : (getenv("MODEL_NAME") ? getenv("MODEL_NAME") : "sabi-noema-1.5");
    std::string host       = getenv("SABI_HOST")       ? getenv("SABI_HOST")       : (getenv("HOST") ? getenv("HOST") : "0.0.0.0");
    int port               = getenv("SABI_PORT")       ? atoi(getenv("SABI_PORT")) : (getenv("PORT") ? atoi(getenv("PORT")) : 8110);
    uint32_t max_ctx       = getenv("SABI_MAX_CTX")    ? (uint32_t)atoi(getenv("SABI_MAX_CTX")) : (getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : 262144u);
    uint32_t slots         = getenv("SABI_SLOTS")      ? (uint32_t)atoi(getenv("SABI_SLOTS"))   : (uint32_t)SabiEngine::MAX_SLOTS;
    std::string shader_path;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--dflash-dir" || a == "--draft-dir") dflash_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--shader" || a == "--metallib") shader_path = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--disable-dflash") { setenv("SABI_NO_DFLASH", "1", 1); setenv("SABI_DISABLE_DFLASH", "1", 1); }
    }

    if (shader_path.empty()) {
        std::string cand_lib = repo_dir + "/build/sabi.metallib";
        std::string cand_src = repo_dir + "/metal/kernels_sabi.metal";
        shader_path = (access(cand_lib.c_str(), R_OK) == 0) ? cand_lib : cand_src;
    }

    std::string eff_df = dir_exists(dflash_dir) ? dflash_dir : "";
    auto t0 = std::chrono::steady_clock::now();

    // Parallel Cold-Start: BPE detokenizer + prompt tokenizer_helper.py CONCURRENTLY with Metal engine load!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("SABI_PYTHON") ? getenv("SABI_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() {
        detok_ok.store(detok.load(model_dir + "/tokenizer.json", SabiConfig::VOCAB_SIZE));
    });
    std::thread tok_thr([&]() {
        tok_ok.store(tok_client.start(py_bin, helper_py, model_dir));
    });

    SabiEngine eng;
    bool eng_ok = eng.init(model_dir, shader_path, eff_df, max_ctx, slots);
    detok_thr.join();
    tok_thr.join();
    tok_ok.store(detok_ok.load() && tok_ok.load());

    if (!eng_ok) {
        fprintf(stderr, "[sabi-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!tok_ok.load()) {
        fprintf(stderr, "[sabi-http] FATAL: tokenizer init failed (model_dir=%s)\n", model_dir.c_str());
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, eng.num_slots());

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[sabi-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, kv_pool=%u, dflash=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, eng.max_ctx(), eng.total_kv_tok(), eng.dflash_enabled() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
