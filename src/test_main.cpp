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
    bool ab_r3 = false;
    bool sweep_r5 = false;
    bool sweep_r6 = false;
    bool bench_r7 = false;
    bool ab_r8 = false;
    bool prof_r8 = false;
    int max_new = 128;
    std::vector<int32_t> prompt;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) metallib = argv[++i];
        else if (std::strcmp(argv[i], "--no-dflash") == 0) use_dflash = false;
        else if (std::strcmp(argv[i], "--profile") == 0) profile = true;
        else if (std::strcmp(argv[i], "--c4") == 0) test_c4 = true;
        else if (std::strcmp(argv[i], "--ab-r3") == 0) ab_r3 = true;
        else if (std::strcmp(argv[i], "--sweep-r5") == 0) sweep_r5 = true;
        else if (std::strcmp(argv[i], "--sweep-r6") == 0) sweep_r6 = true;
        else if (std::strcmp(argv[i], "--bench-r7") == 0) bench_r7 = true;
        else if (std::strcmp(argv[i], "--ab-r8") == 0) ab_r8 = true;
        else if (std::strcmp(argv[i], "--profile-r8") == 0) prof_r8 = true;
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
    uint32_t req_slots = (ab_r8 || prof_r8) ? 64u : ((sweep_r5 || sweep_r6) ? 16u : (bench_r7 ? 32u : ((test_c4 || ab_r3) ? 4u : 1u)));
    if (!eng.init(model_dir, metallib, 32768, use_dflash, req_slots)) {
        fprintf(stderr, "Init failed\n");
        return 1;
    }
    eng.set_dflash_enabled(use_dflash);

    if (prof_r8) {
        eng.profile_r8_ops();
        // Clean c32 & c64 sweep WITHOUT C1 regression!
        std::vector<std::vector<int32_t>> base_prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        auto run_cn = [&](uint32_t N, bool df, uint32_t max_m, bool fixed_m, const char* lbl) {
            eng.set_dflash_enabled(df);
            eng.set_batch_max_m(max_m, fixed_m);
            eng.reset_dflash_stats();
            std::vector<const std::vector<int32_t>*> ptrs(N);
            int32_t sids[64] = {}, anchors[64] = {}, top_ks[64] = {};
            float temps[64] = {}, top_ps[64];
            uint64_t rngs[64] = {};
            for (uint32_t i = 0; i < N; ++i) {
                eng.invalidate_slot_cache((int)i);
                sids[i] = (int32_t)i; ptrs[i] = &base_prompts[i % 4u];
                temps[i] = 0.0f; top_ks[i] = 0; top_ps[i] = 1.0f; rngs[i] = 42u + i;
            }
            double pf_ms = 0.0;
            bool ok = eng.prefill_batch_cold(sids, ptrs, df, temps, top_ks, top_ps, rngs, anchors, &pf_ms);
            std::vector<std::vector<int32_t>> outs(N);
            for (uint32_t i = 0; i < N; ++i) outs[i].push_back(anchors[i]);
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[64], a_sids[64], a_in[64], a_tk[64];
                float a_t[64], a_tp[64]; uint64_t a_r[64];
                uint32_t n_act = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = (int32_t)i; a_sids[n_act] = (int32_t)i; a_in[n_act] = anchors[i];
                        a_t[n_act] = 0.0f; a_tk[n_act] = 0; a_tp[n_act] = 1.0f; a_r[n_act] = rngs[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0]; std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[64 * 8] = {}, cnts[64] = {}, new_a[64] = {};
                    eng.dflash_batch_step_k(a_sids, a_in, a_t, a_tk, a_tp, a_r, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = new_a[k]; rngs[idx] = a_r[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[64] = {};
                    eng.forward_batch_decode(a_sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("  [CLEAN %-16s] pf=%5.1fms | dec=%7.2f agg tok/s | cyc=%3llu acc=%4.1f%%\n",
                   lbl, pf_ms, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            fflush(stdout);
        };
        run_cn(16u, true,  64u,  true, "c16_DF_M64");
        run_cn(32u, true,  128u, true, "c32_DF_M128");
        run_cn(64u, false, 64u,  true, "c64_AR");
        run_cn(64u, true,  128u, true, "c64_DF_M128");
        run_cn(64u, true,  192u, true, "c64_DF_M192");
        run_cn(64u, true,  256u, true, "c64_DF_M256");
        return 0;
    }

    if (ab_r8) {
        std::vector<std::vector<int32_t>> base_prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        auto chk = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)std::min(a.size(), b.size());
        };

        // Build skewed-routing English-like 4K & 16K prompts + uniform 4K & 16K prompts
        std::vector<int32_t> sk4k(4094), sk16k(16380), un4k(4100), un16k(16387);
        const int32_t eng_vocab[] = {
            279, 264, 315, 311, 304, 323, 389, 369, 438, 419, 429, 374, 525, 572, 614, 1083,
            1495, 198, 11, 13, 7985, 13027, 729, 24098, 16560, 1246, 650, 742, 4299, 3838, 220, 16
        };
        for (size_t i = 0; i < sk4k.size(); ++i)  sk4k[i]  = eng_vocab[(i * 131u + (i >> 4)) % 32u];
        for (size_t i = 0; i < sk16k.size(); ++i) sk16k[i] = eng_vocab[(i * 131u + (i >> 4)) % 32u];
        for (size_t i = 0; i < un4k.size(); ++i)  un4k[i]  = 1000 + (int32_t)((i * 2654435761u >> 16) % 40000u);
        for (size_t i = 0; i < un16k.size(); ++i) un16k[i] = 1000 + (int32_t)((i * 2654435761u >> 16) % 40000u);

        struct Cfg { const char* name; bool pb, gqa; };
        Cfg cfgs[] = {
            {"BASE_R7",          false, false},
            {"R8_FINAL",         true,  true },
        };

        printf("=== 1. R8 Final Prefill Parity & Throughput (4K/16K) ===\n");
        std::vector<float> ref_sk4k, ref_sk16k;
        int32_t ref_t_sk4 = -1, ref_t_sk16 = -1, ref_t_un4 = -1, ref_t_un16 = -1;
        {
            uint64_t r = 42; uint32_t c = 0; double pm = 0;
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            eng.prefill_slot_cached(0, sk16k, false, 0.0f, 0, 1.0f, r, &c, &pm);
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
        }
        for (const auto& cf : cfgs) {
            eng.set_r8_par_bkt(cf.pb);
            eng.set_r8_gqa_grouped(cf.gqa);
            uint64_t r = 42; uint32_t c = 0;
            double ms_s4 = 0, ms_s16 = 0, ms_u4 = 0, ms_u16 = 0;
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t ts4 = eng.prefill_slot_cached(0, sk4k, false, 0.0f, 0, 1.0f, r, &c, &ms_s4);
            float maxd4 = 0.0f;
            if (ref_sk4k.empty()) {
                ref_t_sk4 = ts4;
                ref_sk4k.assign(eng.last_logits(0), eng.last_logits(0) + mimo::MimoConfig::VOCAB_SIZE);
            } else {
                const float* lg = eng.last_logits(0);
                for (uint32_t v = 0; v < mimo::MimoConfig::VOCAB_SIZE; ++v) maxd4 = std::max(maxd4, std::fabs(lg[v] - ref_sk4k[v]));
            }
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t ts16 = eng.prefill_slot_cached(0, sk16k, false, 0.0f, 0, 1.0f, r, &c, &ms_s16);
            float maxd16 = 0.0f;
            if (ref_sk16k.empty()) {
                ref_t_sk16 = ts16;
                ref_sk16k.assign(eng.last_logits(0), eng.last_logits(0) + mimo::MimoConfig::VOCAB_SIZE);
            } else {
                const float* lg = eng.last_logits(0);
                for (uint32_t v = 0; v < mimo::MimoConfig::VOCAB_SIZE; ++v) maxd16 = std::max(maxd16, std::fabs(lg[v] - ref_sk16k[v]));
            }
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t tu4 = eng.prefill_slot_cached(0, un4k, false, 0.0f, 0, 1.0f, r, &c, &ms_u4);
            if (ref_t_un4 < 0) ref_t_un4 = tu4;
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t tu16 = eng.prefill_slot_cached(0, un16k, false, 0.0f, 0, 1.0f, r, &c, &ms_u16);
            if (ref_t_un16 < 0) ref_t_un16 = tu16;
            printf("  [%-16s] sk4K=%6.1f (%6.1f,d=%.4f,eq=%d) | sk16K=%6.1f (%6.1f,d=%.4f,eq=%d) | un4K=%6.1f (%6.1f,eq=%d) | un16K=%6.1f (%6.1f,eq=%d)\n",
                   cf.name,
                   ms_s4, 4094.0 * 1000.0 / ms_s4, maxd4, (ts4 == ref_t_sk4) ? 1 : 0,
                   ms_s16, 16380.0 * 1000.0 / ms_s16, maxd16, (ts16 == ref_t_sk16) ? 1 : 0,
                   ms_u4, 4100.0 * 1000.0 / ms_u4, (tu4 == ref_t_un4) ? 1 : 0,
                   ms_u16, 16387.0 * 1000.0 / ms_u16, (tu16 == ref_t_un16) ? 1 : 0);
            fflush(stdout);
        }

        eng.set_r8_par_bkt(true);
        eng.set_r8_gqa_grouped(true);

        printf("\n=== 2. R8 Warm Prefix Cache (Exact-Repeat + 15-tok Suffix 4K + 20-tok Suffix 16K) ===\n");
        {
            uint64_t r = 42; uint32_t c = 0; double pm = 0;
            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t t4_cold = eng.prefill_slot_cached(0, sk4k, true, 0.0f, 0, 1.0f, r, &c, &pm);
            eng.commit_pending_prefix_snapshot(0);
            eng.reset_slot(0);
            uint32_t ce4 = 0; double pme4 = 0;
            int32_t t4_ex = eng.prefill_slot_cached(0, sk4k, true, 0.0f, 0, 1.0f, r, &ce4, &pme4);
            std::vector<int32_t> sk4k_w = sk4k;
            for (size_t j = sk4k_w.size() - 15; j < sk4k_w.size(); ++j) sk4k_w[j] = 500 + (int32_t)j;
            eng.reset_slot(0);
            uint32_t cw4 = 0; double pmw4 = 0;
            int32_t t4_w = eng.prefill_slot_cached(0, sk4k_w, true, 0.0f, 0, 1.0f, r, &cw4, &pmw4);

            eng.invalidate_slot_cache(0); eng.reset_slot(0);
            int32_t t16_cold = eng.prefill_slot_cached(0, sk16k, true, 0.0f, 0, 1.0f, r, &c, &pm);
            eng.commit_pending_prefix_snapshot(0);
            eng.reset_slot(0);
            uint32_t ce16 = 0; double pme16 = 0;
            int32_t t16_ex = eng.prefill_slot_cached(0, sk16k, true, 0.0f, 0, 1.0f, r, &ce16, &pme16);
            std::vector<int32_t> sk16k_w = sk16k;
            for (size_t j = sk16k_w.size() - 16; j < sk16k_w.size(); ++j) sk16k_w[j] = 500 + (int32_t)j;
            eng.reset_slot(0);
            uint32_t cw16 = 0; double pmw16 = 0;
            int32_t t16_w = eng.prefill_slot_cached(0, sk16k_w, true, 0.0f, 0, 1.0f, r, &cw16, &pmw16);
            printf("  4K exact_warm: %.2fms (c=%u, eq=%d) | 4K 15-tok warm: %.2fms (c=%u, t=%d)\n",
                   pme4, ce4, (t4_ex == t4_cold) ? 1 : 0, pmw4, cw4, t4_w);
            printf("  16K exact_warm: %.2fms (c=%u, eq=%d) | 16K 16-tok warm: %.2fms (c=%u, t=%d)\n",
                   pme16, ce16, (t16_ex == t16_cold) ? 1 : 0, pmw16, cw16, t16_w);
            fflush(stdout);
        }

        printf("\n=== 3. R8 Exact c1 (4/4) & c4 M=8 (4/4) + c16 / c32 / c64 Sweep ===\n");
        int ex_c1 = 0; double sum_c1 = 0.0;
        for (int pi = 0; pi < 4; ++pi) {
            auto run1 = [&](bool df, double* tps_o) {
                eng.invalidate_slot_cache(0); eng.reset_slot(0); eng.set_dflash_enabled(df); eng.reset_dflash_stats();
                uint64_t r = 42; uint32_t c = 0; double pm = 0;
                int32_t t = eng.prefill_slot_cached(0, base_prompts[pi], df, 0.0f, 0, 1.0f, r, &c, &pm);
                std::vector<int32_t> o; o.push_back(t);
                auto t0 = std::chrono::steady_clock::now();
                while ((int)o.size() < max_new) {
                    if (df && (int)o.size() + 1 < max_new) {
                        std::vector<int32_t> em;
                        t = eng.dflash_step_slot(0, t, 0.0f, 0, 1.0f, r, em);
                        for (int32_t x : em) { o.push_back(x); if ((int)o.size() >= max_new) break; }
                    } else {
                        int32_t sid = 0; eng.forward_batch_decode(&sid, &t, 1u, &t); o.push_back(t);
                    }
                }
                *tps_o = (double)(o.size() - 1) / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return o;
            };
            double t_ar = 0, t_df = 0;
            auto ra = run1(false, &t_ar);
            auto rd = run1(true,  &t_df);
            int d = chk(ra, rd);
            if (d == -1) ++ex_c1;
            sum_c1 += t_df;
            printf("  [c1 P%d] AR=%.2f | DF=%.2f | par=%d\n", pi, t_ar, t_df, d);
        }
        printf("  -> c1 SUMMARY: mean=%.2f tok/s | %d/4 EXACT\n", sum_c1 / 4.0, ex_c1);

        auto run_cn = [&](uint32_t N, bool df, uint32_t max_m, bool fixed_m, const char* lbl) {
            eng.set_dflash_enabled(df);
            eng.set_batch_max_m(max_m, fixed_m);
            eng.reset_dflash_stats();
            std::vector<const std::vector<int32_t>*> ptrs(N);
            int32_t sids[64] = {}, anchors[64] = {}, top_ks[64] = {};
            float temps[64] = {}, top_ps[64];
            uint64_t rngs[64] = {};
            for (uint32_t i = 0; i < N; ++i) {
                eng.invalidate_slot_cache((int)i);
                sids[i] = (int32_t)i; ptrs[i] = &base_prompts[i % 4u];
                temps[i] = 0.0f; top_ks[i] = 0; top_ps[i] = 1.0f; rngs[i] = 42u + i;
            }
            double pf_ms = 0.0;
            bool ok = eng.prefill_batch_cold(sids, ptrs, df, temps, top_ks, top_ps, rngs, anchors, &pf_ms);
            std::vector<std::vector<int32_t>> outs(N);
            for (uint32_t i = 0; i < N; ++i) outs[i].push_back(anchors[i]);
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[64], a_sids[64], a_in[64], a_tk[64];
                float a_t[64], a_tp[64]; uint64_t a_r[64];
                uint32_t n_act = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = (int32_t)i; a_sids[n_act] = (int32_t)i; a_in[n_act] = anchors[i];
                        a_t[n_act] = 0.0f; a_tk[n_act] = 0; a_tp[n_act] = 1.0f; a_r[n_act] = rngs[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0]; std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[64 * 8] = {}, cnts[64] = {}, new_a[64] = {};
                    eng.dflash_batch_step_k(a_sids, a_in, a_t, a_tk, a_tp, a_r, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = new_a[k]; rngs[idx] = a_r[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[64] = {};
                    eng.forward_batch_decode(a_sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("  [R8 %-18s] pf_ok=%d pf=%5.1fms | dec=%7.2f agg tok/s | cyc=%3llu acc=%4.1f%%\n",
                   lbl, ok ? 1 : 0, pf_ms, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            fflush(stdout);
            return outs;
        };

        auto ref_c4 = run_cn(4u, false, 8u, true, "c4_AR_ref");
        auto df8_c4 = run_cn(4u, true,  8u, true, "c4_DF_M8");
        int ex_c4 = 0;
        for (int i = 0; i < 4; ++i) if (chk(ref_c4[i], df8_c4[i]) == -1) ++ex_c4;
        printf("  -> c4 M=8 Parity: %d/4 EXACT\n", ex_c4);

        printf("\n=== 4. R8 Final Concurrency Gate (c16/c32/c64: R7 vs R8 + 16/16 Exact Parity!) ===\n");
        eng.set_r8_par_bkt(false); eng.set_r8_gqa_grouped(false);
        auto c16_ref = run_cn(16u, false, 16u, true, "c16_AR_R7");
        run_cn(16u, true,  64u,  true, "c16_DF_M64_R7");
        run_cn(32u, true,  128u, true, "c32_DF_M128_R7");
        run_cn(64u, false, 64u,  true, "c64_AR_R7");
        run_cn(64u, true,  192u, true, "c64_DF_M192_R7");

        eng.set_r8_par_bkt(true); eng.set_r8_gqa_grouped(true);
        auto c16_r8 = run_cn(16u, false, 16u, true, "c16_AR_R8");
        int ex_c16 = 0;
        for (int i = 0; i < 16; ++i) if (chk(c16_ref[i], c16_r8[i]) == -1) ++ex_c16;
        printf("  -> c16 AR Parity (R7 vs R8): %d/16 EXACT\n", ex_c16);
        run_cn(16u, true,  64u,  true, "c16_DF_M64_R8");
        run_cn(32u, true,  128u, true, "c32_DF_M128_R8");
        run_cn(64u, false, 64u,  true, "c64_AR_R8");
        run_cn(64u, true,  192u, true, "c64_DF_M192_R8");
        return 0;
    }

    if (bench_r7) {
        std::vector<std::vector<int32_t>> base_prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        auto chk = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)std::min(a.size(), b.size());
        };
        printf("=== 1. R7 Exact c1 Parity (4/4 AR == DFlash) ===\n");
        int ex_c1 = 0; double sum_c1 = 0.0;
        for (int pi = 0; pi < 4; ++pi) {
            auto run1 = [&](bool df, double* tps_o) {
                eng.invalidate_slot_cache(0); eng.reset_slot(0); eng.set_dflash_enabled(df); eng.reset_dflash_stats();
                uint64_t r = 42; uint32_t c = 0; double pm = 0;
                int32_t t = eng.prefill_slot_cached(0, base_prompts[pi], df, 0.0f, 0, 1.0f, r, &c, &pm);
                std::vector<int32_t> o; o.push_back(t);
                auto t0 = std::chrono::steady_clock::now();
                while ((int)o.size() < max_new) {
                    if (df && (int)o.size() + 1 < max_new) {
                        std::vector<int32_t> em;
                        t = eng.dflash_step_slot(0, t, 0.0f, 0, 1.0f, r, em);
                        for (int32_t x : em) { o.push_back(x); if ((int)o.size() >= max_new) break; }
                    } else {
                        int32_t sid = 0; eng.forward_batch_decode(&sid, &t, 1u, &t); o.push_back(t);
                    }
                }
                *tps_o = (double)(o.size() - 1) / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return o;
            };
            double t_ar = 0, t_df = 0;
            auto ra = run1(false, &t_ar);
            auto rd = run1(true,  &t_df);
            int d = chk(ra, rd);
            if (d == -1) ++ex_c1;
            sum_c1 += t_df;
            printf("  [c1 P%d] AR=%.2f | DF=%.2f | par=%d\n", pi, t_ar, t_df, d);
        }
        printf("  -> c1 SUMMARY: mean=%.2f tok/s | %d/4 EXACT\n", sum_c1 / 4.0, ex_c1);

        auto run_cn = [&](uint32_t N, bool df, uint32_t max_m, bool fixed_m, const char* lbl) {
            eng.set_dflash_enabled(df);
            eng.set_batch_max_m(max_m, fixed_m);
            eng.reset_dflash_stats();
            std::vector<const std::vector<int32_t>*> ptrs(N);
            int32_t sids[32] = {}, anchors[32] = {}, top_ks[32] = {};
            float temps[32] = {}, top_ps[32];
            uint64_t rngs[32] = {};
            for (uint32_t i = 0; i < N; ++i) {
                eng.invalidate_slot_cache((int)i);
                sids[i] = (int32_t)i; ptrs[i] = &base_prompts[i % 4u];
                temps[i] = 0.0f; top_ks[i] = 0; top_ps[i] = 1.0f; rngs[i] = 42u + i;
            }
            double pf_ms = 0.0;
            bool ok = eng.prefill_batch_cold(sids, ptrs, df, temps, top_ks, top_ps, rngs, anchors, &pf_ms);
            std::vector<std::vector<int32_t>> outs(N);
            for (uint32_t i = 0; i < N; ++i) outs[i].push_back(anchors[i]);
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[32], a_sids[32], a_in[32], a_tk[32];
                float a_t[32], a_tp[32]; uint64_t a_r[32];
                uint32_t n_act = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = (int32_t)i; a_sids[n_act] = (int32_t)i; a_in[n_act] = anchors[i];
                        a_t[n_act] = 0.0f; a_tk[n_act] = 0; a_tp[n_act] = 1.0f; a_r[n_act] = rngs[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0]; std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[32 * 8] = {}, cnts[32] = {}, new_a[32] = {};
                    eng.dflash_batch_step_k(a_sids, a_in, a_t, a_tk, a_tp, a_r, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = new_a[k]; rngs[idx] = a_r[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[32] = {};
                    eng.forward_batch_decode(a_sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("  [R7 %-20s] pf_ok=%d pf=%5.1fms | dec=%6.2f agg tok/s | cyc=%3llu acc=%4.1f%%\n",
                   lbl, ok ? 1 : 0, pf_ms, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            fflush(stdout);
            return outs;
        };

        printf("\n=== 2. R7 Exact c4 M=8 Parity + c4/c8/c16/c32 Sweep ===\n");
        auto ref_c4 = run_cn(4u, false, 8u, true, "c4_AR_ref");
        auto df8_c4 = run_cn(4u, true,  8u, true, "c4_DF_M8");
        int ex_c4 = 0;
        for (int i = 0; i < 4; ++i) if (chk(ref_c4[i], df8_c4[i]) == -1) ++ex_c4;
        printf("  -> c4 M=8 Parity: %d/4 EXACT\n", ex_c4);
        run_cn(4u,  true, 24u,  false, "c4_DF_auto");
        run_cn(8u,  true, 40u,  false, "c8_DF_auto");
        run_cn(16u, true, 64u,  true,  "c16_DF_M64");
        run_cn(32u, false, 32u, true,  "c32_AR");
        run_cn(32u, true, 64u,  true,  "c32_DF_M64");
        run_cn(32u, true, 96u,  true,  "c32_DF_M96");
        run_cn(32u, true, 128u, true,  "c32_DF_M128");

        printf("\n=== 3. R7 Prefill 4K & 16K Cold + Zero-Copy Same-Slot Warm ===\n");
        std::vector<int32_t> p4k(4100), p16k(16387);
        for (size_t i = 0; i < p4k.size(); ++i)  p4k[i]  = 1000 + (int32_t)((i * 2654435761u >> 16) % 40000u);
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = 1000 + (int32_t)((i * 2654435761u >> 16) % 40000u);
        uint64_t r0 = 42; uint32_t c0 = 0; double pm = 0;
        eng.invalidate_slot_cache(0); eng.reset_slot(0);
        int32_t t4 = eng.prefill_slot_cached(0, p4k, true, 0.0f, 0, 1.0f, r0, &c0, &pm);
        double pf4 = pm;
        std::vector<int32_t> p4k_w = p4k;
        for (size_t j = p4k_w.size() - 17; j < p4k_w.size(); ++j) p4k_w[j] = 500 + (int32_t)j;
        uint32_t cw4 = 0; double pmw4 = 0;
        eng.reset_slot(0);
        int32_t t4w = eng.prefill_slot_cached(0, p4k_w, true, 0.0f, 0, 1.0f, r0, &cw4, &pmw4);

        eng.invalidate_slot_cache(0); eng.reset_slot(0);
        int32_t t16 = eng.prefill_slot_cached(0, p16k, true, 0.0f, 0, 1.0f, r0, &c0, &pm);
        double pf16 = pm;
        std::vector<int32_t> p16k_w = p16k;
        for (size_t j = p16k_w.size() - 20; j < p16k_w.size(); ++j) p16k_w[j] = 500 + (int32_t)j;
        uint32_t cw16 = 0; double pmw16 = 0;
        eng.reset_slot(0);
        int32_t t16w = eng.prefill_slot_cached(0, p16k_w, true, 0.0f, 0, 1.0f, r0, &cw16, &pmw16);
        printf("  [PF R7] 4K: tok=%d %.1fms (%.1f tok/s) warm=%.1fms(c=%u,t=%d) | 16K: tok=%d %.1fms (%.1f tok/s) warm=%.1fms(c=%u,t=%d)\n",
               t4, pf4, 4100.0*1000.0/pf4, pmw4, cw4, t4w,
               t16, pf16, 16387.0*1000.0/pf16, pmw16, cw16, t16w);
        fflush(stdout);
        return 0;
    }

    if (sweep_r5) {
        std::vector<std::vector<int32_t>> base_prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        auto chk = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)std::min(a.size(), b.size());
        };
        // 1. c1 4/4 exact parity
        auto run_c1 = [&](int pi, bool df, double* tps_out) {
            eng.reset_slot(0); eng.set_dflash_enabled(df); eng.reset_dflash_stats();
            uint64_t r = 42; uint32_t c = 0; double pm = 0;
            int32_t t = eng.prefill_slot_cached(0, base_prompts[pi], df, 0.0f, 0, 1.0f, r, &c, &pm);
            std::vector<int32_t> o; o.push_back(t);
            auto t0 = std::chrono::steady_clock::now();
            while ((int)o.size() < max_new) {
                if (df && (int)o.size() + 1 < max_new) {
                    std::vector<int32_t> em;
                    t = eng.dflash_step_slot(0, t, 0.0f, 0, 1.0f, r, em);
                    for (int32_t x : em) { o.push_back(x); if ((int)o.size() >= max_new) break; }
                } else {
                    int32_t sid = 0; eng.forward_batch_decode(&sid, &t, 1u, &t); o.push_back(t);
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            *tps_out = (double)(o.size() - 1) / s;
            return o;
        };
        double sum_c1 = 0; int ex_c1 = 0;
        std::vector<std::vector<int32_t>> ar_refs(4);
        for (int pi = 0; pi < 4; ++pi) {
            double t_ar = 0, t_df = 0;
            ar_refs[pi] = run_c1(pi, false, &t_ar);
            auto r_df   = run_c1(pi, true,  &t_df);
            int d = chk(ar_refs[pi], r_df);
            if (d == -1) ++ex_c1;
            sum_c1 += t_df;
            printf("[R5 c1 P%d] AR=%.2f | DF=%.2f (par=%d)\n", pi, t_ar, t_df, d);
        }
        printf("[R5 c1 SUMMARY] mean=%.2f tok/s (%d/4 EXACT)\n", sum_c1 / 4.0, ex_c1);

        // 2. Multi-slot c4 / c8 / c16 with prefill_batch_cold + exact parity vs solo AR!
        auto run_cn = [&](uint32_t N, bool use_batch_pf, bool df, uint32_t max_m, bool fixed_m, const char* lbl) {
            eng.set_dflash_enabled(df);
            eng.set_batch_max_m(max_m, fixed_m);
            eng.reset_dflash_stats();
            std::vector<const std::vector<int32_t>*> ptrs(N);
            int32_t sids[16] = {}, anchors[16] = {}, top_ks[16] = {};
            float temps[16] = {}, top_ps[16];
            uint64_t rngs[16] = {};
            for (uint32_t i = 0; i < N; ++i) {
                sids[i] = (int32_t)i; ptrs[i] = &base_prompts[i % 4u];
                temps[i] = 0.0f; top_ks[i] = 0; top_ps[i] = 1.0f; rngs[i] = 42u + i;
            }
            double pf_ms = 0.0;
            auto tp0 = std::chrono::steady_clock::now();
            if (use_batch_pf) {
                bool ok = eng.prefill_batch_cold(sids, ptrs, df, temps, top_ks, top_ps, rngs, anchors, &pf_ms);
                if (!ok) printf("   WARNING: prefill_batch_cold returned false!\n");
            } else {
                for (uint32_t i = 0; i < N; ++i) {
                    uint32_t c = 0; double pm = 0;
                    anchors[i] = eng.prefill_slot_cached((int)i, *ptrs[i], df, 0.0f, 0, 1.0f, rngs[i], &c, &pm);
                }
                pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            }
            std::vector<std::vector<int32_t>> outs(N);
            for (uint32_t i = 0; i < N; ++i) outs[i].push_back(anchors[i]);
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[16], a_sids[16], a_in[16], a_tk[16];
                float a_t[16], a_tp[16]; uint64_t a_r[16];
                uint32_t n_act = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = (int32_t)i; a_sids[n_act] = (int32_t)i; a_in[n_act] = anchors[i];
                        a_t[n_act] = 0.0f; a_tk[n_act] = 0; a_tp[n_act] = 1.0f; a_r[n_act] = rngs[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0]; std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[16 * 8] = {}, cnts[16] = {}, new_a[16] = {};
                    eng.dflash_batch_step_k(a_sids, a_in, a_t, a_tk, a_tp, a_r, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = new_a[k]; rngs[idx] = a_r[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[16] = {};
                    eng.forward_batch_decode(a_sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("[R5 %s] pf=%.1fms | dec=%.2f agg tok/s | cyc=%llu acc=%.1f%%\n",
                   lbl, pf_ms, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            return outs;
        };
        auto c4_ar  = run_cn(4u,  false, false, 8u,  true,  "c4_AR_REF");
        auto c4_m8  = run_cn(4u,  false, true,  8u,  true,  "c4_DF_M8");
        int ex4 = 0;
        for (int i = 0; i < 4; ++i) if (chk(c4_ar[i], c4_m8[i]) == -1) ++ex4;
        printf("   -> c4 M8 parity vs c4 AR_REF: %d/4 EXACT\n", ex4);
        run_cn(4u,  true,  true,  24u, false, "c4_BATCHPF_DF");
        run_cn(8u,  true,  true,  31u, false, "c8_BATCHPF_DF_M31");
        run_cn(16u, true,  false, 16u, true,  "c16_BATCHPF_AR");
        run_cn(16u, true,  true,  31u, false, "c16_BATCHPF_DF_M31_K1");
        run_cn(16u, true,  true,  48u, true,  "c16_BATCHPF_DF_M48");

        // 3. Prefill B=130 exact parity + 4K & 16K cold prefill (exercises R5 BK=128 Full + Direct-Dev SWA!)
        {
            std::vector<int32_t> long_p;
            while (long_p.size() < 130) {
                for (int32_t x : base_prompts[2]) { long_p.push_back(x); if (long_p.size() >= 130) break; }
            }
            eng.reset_slot(0); uint64_t r0 = 42; uint32_t c0 = 0; double pm0 = 0;
            int32_t pf_tok = eng.prefill_slot_cached(0, long_p, false, 0.0f, 0, 1.0f, r0, &c0, &pm0);
            eng.reset_slot(1); int32_t ar_tok = 0;
            for (size_t i = 0; i < long_p.size(); ++i) {
                int32_t sid = 1, tok = long_p[i];
                eng.forward_batch_decode(&sid, &tok, 1u, &ar_tok);
            }
            printf("[R5 PREFILL B=130 PARITY] R5=%d vs AR_1x1=%d -> %s (pf_ms=%.2f)\n",
                   pf_tok, ar_tok, (pf_tok == ar_tok) ? "EXACT PASS" : "MISMATCH!", pm0);

            std::vector<int32_t> p4k(4096);
            for (size_t i = 0; i < 4096; ++i) p4k[i] = base_prompts[2][i % base_prompts[2].size()];
            eng.reset_slot(0); double pm4k = 0;
            int32_t t4k = eng.prefill_slot_cached(0, p4k, true, 0.0f, 0, 1.0f, r0, &c0, &pm4k);
            printf("[R5 PREFILL 4096] tok=%d ms=%.2f (%.1f tok/s)\n", t4k, pm4k, 4096.0 * 1000.0 / pm4k);

            std::vector<int32_t> p16k(16384);
            for (size_t i = 0; i < 16384; ++i) p16k[i] = base_prompts[2][i % base_prompts[2].size()];
            eng.reset_slot(0); double pm16k = 0;
            int32_t t16k = eng.prefill_slot_cached(0, p16k, true, 0.0f, 0, 1.0f, r0, &c0, &pm16k);
            printf("[R5 PREFILL 16384] tok=%d ms=%.2f (%.1f tok/s)\n", t16k, pm16k, 16384.0 * 1000.0 / pm16k);
        }
        return 0;
    }

    if (sweep_r6) {
        std::vector<std::vector<int32_t>> base_prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        auto chk = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)std::min(a.size(), b.size());
        };
        auto run_cn = [&](uint32_t N, bool df, uint32_t max_m, bool fixed_m, uint32_t thresh, bool batch_ing, const char* lbl) {
            eng.set_dflash_enabled(df);
            eng.set_moe_split_thresh(thresh);
            eng.set_batch_df_ingest_r6(batch_ing);
            eng.set_batch_max_m(max_m, fixed_m);
            eng.reset_dflash_stats();
            std::vector<const std::vector<int32_t>*> ptrs(N);
            int32_t sids[16] = {}, anchors[16] = {}, top_ks[16] = {};
            float temps[16] = {}, top_ps[16];
            uint64_t rngs[16] = {};
            for (uint32_t i = 0; i < N; ++i) {
                sids[i] = (int32_t)i; ptrs[i] = &base_prompts[i % 4u];
                temps[i] = 0.0f; top_ks[i] = 0; top_ps[i] = 1.0f; rngs[i] = 42u + i;
            }
            double pf_ms = 0.0;
            eng.prefill_batch_cold(sids, ptrs, df, temps, top_ks, top_ps, rngs, anchors, &pf_ms);
            std::vector<std::vector<int32_t>> outs(N);
            for (uint32_t i = 0; i < N; ++i) outs[i].push_back(anchors[i]);
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[16], a_sids[16], a_in[16], a_tk[16];
                float a_t[16], a_tp[16]; uint64_t a_r[16];
                uint32_t n_act = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = (int32_t)i; a_sids[n_act] = (int32_t)i; a_in[n_act] = anchors[i];
                        a_t[n_act] = 0.0f; a_tk[n_act] = 0; a_tp[n_act] = 1.0f; a_r[n_act] = rngs[i];
                        ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0]; std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[16 * 8] = {}, cnts[16] = {}, new_a[16] = {};
                    eng.dflash_batch_step_k(a_sids, a_in, a_t, a_tk, a_tp, a_r, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = new_a[k]; rngs[idx] = a_r[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[16] = {};
                    eng.forward_batch_decode(a_sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k]; anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("[R6 %-24s] pf=%5.1fms | dec=%6.2f agg tok/s | cyc=%3llu acc=%4.1f%%\n",
                   lbl, pf_ms, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            fflush(stdout);
            return outs;
        };

        printf("=== 1. Exact Parity Check: c1 (4/4) & c4 Count-Split nax16_db vs R5 GEMV ===\n");
        auto ref_c4 = run_cn(4u, false, 8u,  true,  999u, false, "c4_AR_R5_999");
        auto ar2_c4 = run_cn(4u, false, 8u,  true,  2u,   true,  "c4_AR_R6_th2");
        auto t2_c4  = run_cn(4u, true,  24u, false, 2u,   true,  "c4_DF_R6_th2");
        auto t0_c4  = run_cn(4u, true,  24u, false, 0u,   true,  "c4_DF_R6_th0");
        int p_ar2 = 0, p_t2 = 0, p_t0 = 0, p_t2_self = 0;
        for (int i = 0; i < 4; ++i) {
            if (chk(ref_c4[i], ar2_c4[i]) == -1) ++p_ar2;
            if (chk(ref_c4[i], t2_c4[i]) == -1)  ++p_t2;
            if (chk(ref_c4[i], t0_c4[i]) == -1)  ++p_t0;
            if (chk(ar2_c4[i], t2_c4[i]) == -1)  ++p_t2_self;
        }
        printf("   -> Parity: AR_th2_vs_R5=%d/4 | DF_th2_vs_R5=%d/4 | DF_th0_vs_R5=%d/4 | DF_th2_vs_AR_th2=%d/4\n",
               p_ar2, p_t2, p_t0, p_t2_self);

        printf("\n=== 2. Count-Split Threshold Sweep (c4, c8, c16) + Batched DFlash Observe A/B ===\n");
        run_cn(4u, true, 24u, false, 999u, false, "c4_DF_R5_999_ser");
        run_cn(4u, true, 24u, false, 1u,   true,  "c4_DF_R6_th1");
        run_cn(4u, true, 24u, false, 3u,   true,  "c4_DF_R6_th3");

        run_cn(8u, true, 31u, false, 999u, false, "c8_DF_R5_999_ser");
        run_cn(8u, true, 40u, false, 2u,   false, "c8_DF_R6_th2_ser");
        run_cn(8u, true, 40u, false, 2u,   true,  "c8_DF_R6_th2_bat");
        run_cn(8u, true, 40u, false, 1u,   true,  "c8_DF_R6_th1_bat");
        run_cn(8u, true, 40u, false, 0u,   true,  "c8_DF_R6_th0_bat");

        run_cn(16u, false, 16u, true, 999u, false, "c16_AR_R5_999");
        run_cn(16u, false, 16u, true, 2u,   true,  "c16_AR_R6_th2");
        run_cn(16u, false, 16u, true, 1u,   true,  "c16_AR_R6_th1");
        run_cn(16u, false, 16u, true, 0u,   true,  "c16_AR_R6_th0");
        run_cn(16u, true,  48u, true, 2u,   true,  "c16_DF_M48_th2");
        run_cn(16u, true,  64u, true, 2u,   true,  "c16_DF_M64_th2");
        run_cn(16u, true,  48u, true, 1u,   true,  "c16_DF_M48_th1");
        run_cn(16u, true,  64u, true, 1u,   true,  "c16_DF_M64_th1");

        printf("\n=== 3. Prefill 4K (4100 tok) & 16K (16387 tok): SLC-Friendly Balanced Chunk 4224 ===\n");
        std::vector<int32_t> p4k(4100), p16k(16387);
        for (size_t i = 0; i < p4k.size(); ++i)  p4k[i]  = base_prompts[2][i % base_prompts[2].size()];
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = base_prompts[2][i % base_prompts[2].size()];
        uint64_t r0 = 42; uint32_t c0 = 0;
        eng.reset_slot(0); double pm4 = 0;
        int32_t t4 = eng.prefill_slot_cached(0, p4k, true, 0.0f, 0, 1.0f, r0, &c0, &pm4);
        eng.reset_slot(0); double pm16 = 0;
        int32_t t16 = eng.prefill_slot_cached(0, p16k, true, 0.0f, 0, 1.0f, r0, &c0, &pm16);
        printf("[R6 PREFILL CH=4224] 4100tok: tok=%d %.2fms (%.1f tok/s) | 16387tok: tok=%d %.2fms (%.1f tok/s)\n",
               t4, pm4, 4100.0 * 1000.0 / pm4, t16, pm16, 16387.0 * 1000.0 / pm16);
        fflush(stdout);
        return 0;
    }

    if (ab_r3) {
        std::vector<std::vector<int32_t>> prompts = {
            {151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 3838, 374, 220, 16, 22, 353, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 7985, 264, 13027, 729, 369, 24098, 13, 151645, 198, 151644, 77091, 198},
            {151644, 872, 198, 16560, 1246, 264, 650, 742, 4299, 13, 151645, 198, 151644, 77091, 198},
        };
        // 1. Exact c1 AR vs BR=1 vs BR=2 across all 4 prompts (128 toks each!)
        auto chk = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)std::min(a.size(), b.size());
        };
        auto run_c1 = [&](int pidx, bool df, uint32_t br, double* tps_out) {
            eng.reset_slot(0);
            eng.set_dflash_enabled(df);
            eng.set_tree_br(br);
            eng.reset_dflash_stats();
            uint64_t r = 42; uint32_t c = 0; double pm = 0;
            int32_t t = eng.prefill_slot_cached(0, prompts[pidx], df, 0.0f, 0, 1.0f, r, &c, &pm);
            std::vector<int32_t> o; o.push_back(t);
            auto t0 = std::chrono::steady_clock::now();
            while ((int)o.size() < max_new) {
                if (df && (int)o.size() + 1 < max_new) {
                    std::vector<int32_t> em;
                    t = eng.dflash_step_slot(0, t, 0.0f, 0, 1.0f, r, em);
                    for (int32_t x : em) { o.push_back(x); if ((int)o.size() >= max_new) break; }
                } else {
                    int32_t sid = 0; eng.forward_batch_decode(&sid, &t, 1u, &t); o.push_back(t);
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            *tps_out = (double)(o.size() - 1) / s;
            return o;
        };
        double sum_br1 = 0, sum_br2 = 0;
        int ex1 = 0, ex2 = 0;
        for (int pi = 0; pi < 4; ++pi) {
            double t_ar = 0, t_1 = 0, t_2 = 0;
            auto r_ar = run_c1(pi, false, 1u, &t_ar);
            auto r_1  = run_c1(pi, true,  1u, &t_1);
            auto r_2  = run_c1(pi, true,  2u, &t_2);
            int d1 = chk(r_ar, r_1), d2 = chk(r_ar, r_2);
            if (d1 == -1) ++ex1;
            if (d2 == -1) ++ex2;
            sum_br1 += t_1; sum_br2 += t_2;
            printf("[c1 P%d] AR=%.2f | BR1=%.2f (par=%d) | BR2=%.2f (par=%d, delta=%+.1f%%)\n",
                   pi, t_ar, t_1, d1, t_2, d2, 100.0 * (t_2 - t_1) / t_1);
        }
        printf("[c1 SUMMARY] BR1 mean=%.2f (%d/4 EXACT) | BR2 mean=%.2f (%d/4 EXACT, %+.2f%%)\n",
               sum_br1 / 4.0, ex1, sum_br2 / 4.0, ex2, 100.0 * (sum_br2 - sum_br1) / sum_br1);

        // 2. Exact c4 AR reference + M8 verification (retiring finished streams cleanly!)
        auto run_c4 = [&](bool df, uint32_t max_m, const char* label) {
            eng.set_dflash_enabled(df);
            eng.set_df_use_nax_c1(false);
            eng.set_batch_max_m(max_m);
            eng.reset_dflash_stats();
            int32_t anchors[4] = {};
            uint64_t rngs[4] = {42,43,44,45};
            std::vector<int32_t> outs[4];
            for (int i = 0; i < 4; ++i) {
                eng.reset_slot(i);
                uint32_t c = 0; double pm = 0;
                anchors[i] = eng.prefill_slot_cached(i, prompts[i], df, 0.0f, 0, 1.0f, rngs[i], &c, &pm);
                outs[i].push_back(anchors[i]);
            }
            auto t0 = std::chrono::steady_clock::now();
            int total_em = 0;
            while (true) {
                int32_t act_idx[4], sids[4], a_in[4], top_ks[4] = {0,0,0,0};
                float temps[4] = {0,0,0,0}, top_ps[4] = {1,1,1,1};
                uint64_t r_in[4];
                uint32_t n_act = 0;
                for (int i = 0; i < 4; ++i) {
                    if ((int)outs[i].size() < max_new) {
                        act_idx[n_act] = i; sids[n_act] = i; a_in[n_act] = anchors[i]; r_in[n_act] = rngs[i]; ++n_act;
                    }
                }
                if (n_act == 0) break;
                if (df && n_act == 1u) {
                    int idx = act_idx[0];
                    std::vector<int32_t> em;
                    anchors[idx] = eng.dflash_step_slot(idx, anchors[idx], 0.0f, 0, 1.0f, rngs[idx], em);
                    for (int32_t x : em) if ((int)outs[idx].size() < max_new) { outs[idx].push_back(x); ++total_em; }
                } else if (df) {
                    int32_t em[32] = {}, cnts[4] = {}, new_a[4] = {};
                    eng.dflash_batch_step_k(sids, a_in, temps, top_ks, top_ps, r_in, n_act, em, cnts, new_a);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k];
                        anchors[idx] = new_a[k]; rngs[idx] = r_in[k];
                        for (int j = 0; j < cnts[k]; ++j)
                            if ((int)outs[idx].size() < max_new) { outs[idx].push_back(em[k * 8 + j]); ++total_em; }
                    }
                } else {
                    int32_t nxt[4] = {};
                    eng.forward_batch_decode(sids, a_in, n_act, nxt);
                    for (uint32_t k = 0; k < n_act; ++k) {
                        int idx = act_idx[k];
                        anchors[idx] = nxt[k];
                        if ((int)outs[idx].size() < max_new) { outs[idx].push_back(nxt[k]); ++total_em; }
                    }
                }
            }
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const auto& st = eng.dflash_stats();
            printf("[c4 %s] %.2f agg tok/s (cycles=%llu acc=%.1f%%)\n",
                   label, (double)total_em / s, (unsigned long long)st.cycles,
                   st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
            std::vector<std::vector<int32_t>> ret(4);
            for (int i = 0; i < 4; ++i) ret[i] = outs[i];
            return ret;
        };
        auto ref_c4 = run_c4(false, 8u,  "AR_REF");
        auto df_m8  = run_c4(true,  8u,  "DF_M8");
        int exact = 0;
        for (int i = 0; i < 4; ++i) {
            int mm = chk(ref_c4[i], df_m8[i]);
            if (mm == -1) ++exact;
            else printf("   stream %d first diff @ %d\n", i, mm);
        }
        printf("   -> c4 M8 parity vs AR: %d/4 EXACT\n", exact);
        run_c4(true, 24u, "DF_M24");

        // 3. Exact Prefill B=130 (exercises BM=128 FP8 + BM=128 Direct-Gather MoE + BQ=64 Full Attn!) vs 1x1 AR parity!
        {
            std::vector<int32_t> long_p;
            while (long_p.size() < 130) {
                for (int32_t x : prompts[2]) { long_p.push_back(x); if (long_p.size() >= 130) break; }
            }
            eng.reset_slot(0);
            uint64_t r0 = 42; uint32_t c0 = 0; double pm0 = 0;
            int32_t pf_tok = eng.prefill_slot_cached(0, long_p, false, 0.0f, 0, 1.0f, r0, &c0, &pm0);
            eng.reset_slot(1);
            int32_t ar_tok = 0;
            for (size_t i = 0; i < long_p.size(); ++i) {
                int32_t sid = 1, tok = long_p[i];
                eng.forward_batch_decode(&sid, &tok, 1u, &ar_tok);
            }
            printf("[PREFILL B=130 PARITY] R4_NAX=%d vs AR_1x1=%d -> %s (pf_ms=%.2f)\n",
                   pf_tok, ar_tok, (pf_tok == ar_tok) ? "EXACT PASS" : "MISMATCH!", pm0);
            // Also check 4K prefill throughput!
            std::vector<int32_t> p4k(4096);
            for (size_t i = 0; i < 4096; ++i) p4k[i] = prompts[2][i % prompts[2].size()];
            eng.reset_slot(0);
            double pm4k = 0;
            int32_t t4k = eng.prefill_slot_cached(0, p4k, true, 0.0f, 0, 1.0f, r0, &c0, &pm4k);
            printf("[PREFILL 4096] tok=%d ms=%.2f (%.1f tok/s)\n", t4k, pm4k, 4096.0 * 1000.0 / pm4k);
        }
        return 0;
    }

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
