#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model_dir> <metallib> [dflash_dir] [--profile]\n", argv[0]);
        return 1;
    }
    std::string model_dir = argv[1];
    std::string metallib  = argv[2];
    std::string dflash_dir;
    bool do_profile = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else dflash_dir = argv[i];
    }

    uint32_t test_slots = 1u;
    if (const char* es = std::getenv("SABI_TEST_SLOTS")) test_slots = (uint32_t)std::max(1, std::atoi(es));
    uint32_t test_max_ctx = 262144u;
    if (const char* ec = std::getenv("SABI_MAX_CTX")) test_max_ctx = (uint32_t)std::max(4096, std::atoi(ec));
    sabi::SabiEngine eng;
    if (!eng.init(model_dir, metallib, dflash_dir, test_max_ctx, test_slots)) return 1;

    // Exact prompt_ids from Control 0 ("What is 17 * 23? Reply with just the number.")
    std::vector<int32_t> prompt = {
        248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30,
        17308, 440, 1066, 279, 1324, 13, 248046, 198, 248045, 74455, 198,
        248068, 271, 248069, 271
    };
    eng.run_debug_trace(prompt);

    uint64_t rng = 42;
    uint32_t cached = 0;
    double pf_ms = 0;
    int32_t tok = eng.prefill_slot_cached(0, prompt, eng.dflash_enabled(), 0.0f, 0, 1.0f, rng, &cached, &pf_ms);
    printf("PREFILL: len=%zu pf_ms=%.2f first_tok=%d\n", prompt.size(), pf_ms, tok);

    if (do_profile) {
        eng.profile_breakdown(0, tok);
        return 0;
    }

    // Generate 16 tokens with AR vs DFlash2 and compare bit-exactness!
    std::vector<int32_t> ar_toks = {tok};
    int32_t cur = tok;
    int32_t sid = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 15; ++i) {
        int32_t nxt = 0;
        eng.forward_batch_decode(&sid, &cur, 1u, &nxt);
        ar_toks.push_back(nxt);
        cur = nxt;
        if (cur == 248044 || cur == 248046) break;
    }
    double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("AR (%zu toks, %.2f tok/s):", ar_toks.size(), (ar_toks.size() - 1) / ar_s);
    for (auto t : ar_toks) printf(" %d", t);
    printf("\n");

    if (eng.dflash_enabled()) {
        // Test 64-token code prompt with DFlash2!
        std::vector<int32_t> df_toks;
        tok = eng.prefill_slot_cached(0, prompt, true, 0.0f, 0, 1.0f, rng, &cached, &pf_ms);
        df_toks.push_back(tok);
        cur = tok;
        auto td0 = std::chrono::steady_clock::now();
        while (df_toks.size() < 16 && df_toks.back() != 248044 && df_toks.back() != 248046) {
            std::vector<int32_t> em;
            cur = eng.dflash2_step_slot(0, cur, 0.0f, 0, 1.0f, rng, em);
            for (auto x : em) {
                df_toks.push_back(x);
                if (x == 248044 || x == 248046 || df_toks.size() >= 16) break;
            }
        }
        double df_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        const auto& st = eng.dflash_stats();
        printf("DFLASH2 (%zu toks, %.2f tok/s, mean_emit=%.2f, acc=%.1f%%):",
               df_toks.size(), (df_toks.size() - 1) / std::max(df_s, 1e-6),
               st.cycles ? (double)st.emitted / st.cycles : 0.0,
               st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
        for (auto t : df_toks) printf(" %d", t);
        printf("\n");
        bool exact = (ar_toks == df_toks);
        printf("AR vs DFLASH2 BIT-EXACT: %s\n", exact ? "PASS" : "DIFF");
    }
    return 0;
}
