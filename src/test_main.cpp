#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) {
    const char* env_model = std::getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = std::getenv("MIMO_FLASH_MODEL_DIR");
    std::string model_dir = env_model ? std::string(env_model)
        : (std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD");
    std::string metallib = "build/mimo.metallib";
    bool use_dflash = true;
    bool profile = false;
    bool test_c4 = false;
    int max_new = 128;
    std::vector<int32_t> prompt;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (std::strcmp(argv[i], "--no-dflash") == 0) use_dflash = false;
        else if (std::strcmp(argv[i], "--profile") == 0) profile = true;
        else if (std::strcmp(argv[i], "--c4") == 0) test_c4 = true;
        else if (std::strcmp(argv[i], "--max-new") == 0 && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                prompt.push_back(std::atoi(s.substr(p, c - p).c_str()));
                p = c + 1;
            }
        }
    }
    if (prompt.empty()) prompt = {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198};

    mimo::MimoEngine eng;
    if (!eng.init(model_dir, metallib, 32768, use_dflash, test_c4 ? 4u : 1u)) {
        fprintf(stderr, "Init failed\n");
        return 1;
    }
    eng.set_dflash_enabled(use_dflash);

    if (test_c4) {
        std::vector<std::vector<int32_t>> prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        int32_t sids[4] = {0, 1, 2, 3};
        int32_t anchors[4] = {};
        float temps[4] = {0, 0, 0, 0};
        int32_t top_ks[4] = {0, 0, 0, 0};
        float top_ps[4] = {1, 1, 1, 1};
        uint64_t rngs[4] = {42, 43, 44, 45};
        std::vector<int32_t> outs[4];
        for (int i = 0; i < 4; ++i) {
            uint32_t cached = 0; double pms = 0;
            anchors[i] = eng.prefill_slot_cached(i, prompts[i], use_dflash, 0.0f, 0, 1.0f, rngs[i], &cached, &pms);
            outs[i].push_back(anchors[i]);
        }
        auto t0 = std::chrono::steady_clock::now();
        int total_em = 0;
        while (true) {
            bool any = false;
            for (int i = 0; i < 4; ++i) if ((int)outs[i].size() < max_new) any = true;
            if (!any) break;
            if (use_dflash && eng.dflash_enabled()) {
                int32_t em[32] = {};
                int32_t cnts[4] = {};
                int32_t new_a[4] = {};
                eng.dflash_batch_step_k(sids, anchors, temps, top_ks, top_ps, rngs, 4u, em, cnts, new_a);
                for (int i = 0; i < 4; ++i) {
                    anchors[i] = new_a[i];
                    for (int j = 0; j < cnts[i]; ++j) {
                        if ((int)outs[i].size() < max_new) { outs[i].push_back(em[i * 8 + j]); ++total_em; }
                    }
                }
            } else {
                int32_t nxt[4] = {};
                eng.forward_batch_decode(sids, anchors, 4u, nxt);
                for (int i = 0; i < 4; ++i) {
                    anchors[i] = nxt[i];
                    if ((int)outs[i].size() < max_new) { outs[i].push_back(nxt[i]); ++total_em; }
                }
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double dec_s = std::chrono::duration<double>(t1 - t0).count();
        printf("C4_DECODE: %d toks in %.3fs = %.2f agg tok/s\n", total_em, dec_s, (double)total_em / dec_s);
        if (use_dflash) {
            const auto& st = eng.dflash_stats();
            printf("DFLASH: cycles=%llu proposed=%llu accepted=%llu emitted=%llu mean_emit_per_stream=%.3f accept_pct=%.1f%%\n",
                   (unsigned long long)st.cycles, (unsigned long long)st.proposed,
                   (unsigned long long)st.accepted, (unsigned long long)st.emitted,
                   st.cycles ? (double)st.emitted / (st.cycles * 4.0) : 0.0,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
        }
        for (int i = 0; i < 4; ++i) {
            printf("STREAM_%d:", i);
            for (int32_t x : outs[i]) printf(" %d", x);
            printf("\n");
        }
        return 0;
    }

    uint64_t rng = 42;
    uint32_t cached = 0;
    double pf_ms = 0;
    int32_t tok = eng.prefill_slot_cached(0, prompt, use_dflash, 0.0f, 0, 1.0f, rng, &cached, &pf_ms);
    printf("PREFILL: len=%zu cached=%u pf_ms=%.2f first_tok=%d\n", prompt.size(), cached, pf_ms, tok);

    if (profile) {
        eng.profile_breakdown(0, tok);
        return 0;
    }

    std::vector<int32_t> out;
    out.push_back(tok);
    auto t0 = std::chrono::steady_clock::now();
    while ((int)out.size() < max_new) {
        if (use_dflash && eng.dflash_enabled() && (int)out.size() + 1 < max_new) {
            std::vector<int32_t> em;
            tok = eng.dflash_step_slot(0, tok, 0.0f, 0, 1.0f, rng, em);
            for (int32_t x : em) {
                out.push_back(x);
                if ((int)out.size() >= max_new) break;
            }
        } else {
            int32_t sid = 0;
            eng.forward_batch_decode(&sid, &tok, 1u, &tok);
            out.push_back(tok);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(t1 - t0).count();
    printf("DECODE: %zu toks in %.3fs = %.2f tok/s\n", out.size() - 1, dec_s, (double)(out.size() - 1) / dec_s);
    if (use_dflash) {
        const auto& st = eng.dflash_stats();
        printf("DFLASH: cycles=%llu proposed=%llu accepted=%llu emitted=%llu mean_emit=%.3f accept_pct=%.1f%%\n",
               (unsigned long long)st.cycles, (unsigned long long)st.proposed,
               (unsigned long long)st.accepted, (unsigned long long)st.emitted,
               st.cycles ? (double)st.emitted / st.cycles : 0.0,
               st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
    }
    printf("TOKENS:");
    for (int32_t x : out) printf(" %d", x);
    printf("\n");
    return 0;
}
