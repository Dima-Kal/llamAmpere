// Bit-exact parity of the indexer kernels for one token (GGML_CUDA_NANO_QSA_T1) and for 2 to 4 tokens (GGML_CUDA_NANO_QSA_MULTI) with k_nano_qsa_decode_imma.
// Each arm has its own graph over the same inputs. The third and later runs replay the captured CUDA graph, unless
// GGML_CUDA_DISABLE_GRAPHS=1 is set. The inputs change in place between checks, so a stale result cannot pass.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

uint64_t ggml_cuda_nano_qsa_t1_launches(); // nano-qsa-imma.cuh
uint64_t ggml_cuda_nano_qsa_multi_launches();

static void set_env(const char * name, const char * value) {
    GGML_ASSERT(setenv(name, value, 1) == 0);
}

static const char * k_check_names[] = { "random", "new inputs", "NaN key scale", "NaN query" };

static bool run_case(ggml_backend_t backend, int64_t n_kv, int64_t n_tok, int n_iters) {
    const char * name     = n_tok > 1 ? "GGML_CUDA_NANO_QSA_MULTI" : "GGML_CUDA_NANO_QSA_T1";
    const auto   n_launch = n_tok > 1 ? ggml_cuda_nano_qsa_multi_launches : ggml_cuda_nano_qsa_t1_launches;
    ggml_init_params params = { ggml_tensor_overhead()*8 + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  128, 4, n_tok, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 1, n_kv, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  4, n_tok, 1, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  n_kv, n_tok, 1, 1);
    ggml_tensor * out[2];
    ggml_cgraph * graph[2];
    for (int on = 0; on < 2; ++on) {
        out[on]   = ggml_lightning_indexer(ctx, q, k, w, m);
        graph[on] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph[on], out[on]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng((uint32_t) (n_kv + n_tok - 1));
    const auto uniform = [&]() { return ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f; };
    const auto compute = [&](const int on) {
        set_env(name, on ? "1" : "0");
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph[on]) == GGML_STATUS_SUCCESS);
    };

    bool ok = true;
    std::vector<double> times[2];
    uint64_t launches[2] = {};
    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, 128); // 4 blocks: half scale, 32 key bytes
    for (int check = 0; check < 4; ++check) {
        std::vector<float> vq(128*4*n_tok), vw(4*n_tok);
        std::vector<uint8_t> vk(ggml_nbytes(k));
        std::vector<ggml_fp16_t> vm(n_kv*n_tok);
        for (auto & v : vq) { v = uniform(); }
        for (auto & v : vw) { v = 0.1f + std::fabs(uniform()); }
        for (size_t i = 0; i < vk.size(); i += 4) {
            const uint32_t v = rng();
            memcpy(&vk[i], &v, 4);
        }
        for (int64_t i = 0; i < n_kv; ++i) {
            for (int b = 0; b < 4; ++b) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.001f + 0.01f*std::fabs(uniform()));
                memcpy(&vk[i*row_size + b*row_size/4], &d, sizeof(d));
            }
        }
        for (int64_t i = 0; i < n_kv*n_tok; ++i) {
            // causal: every token sees one key more than the token before it, the last one sees all keys
            const int64_t kv = i % n_kv, n_vis = n_kv - (n_tok - 1) + i/n_kv;
            const uint32_t r = rng() % 32;
            vm[i] = ggml_fp32_to_fp16((r == 0 || kv >= n_vis) && kv > 0 ? -INFINITY : r < 4 ? uniform() : 0.0f);
        }
        const ggml_fp16_t nan = 0x7E00;
        if (check == 2) {
            memcpy(&vk[(n_kv/2)*row_size + 1*row_size/4], &nan, sizeof(nan));
            memcpy(&vk[(n_kv-1)*row_size + 3*row_size/4], &nan, sizeof(nan));
        }
        if (check == 3) {
            vq[128*4*(n_tok - 1) + 200] = NAN; // the last token only
        }
        ggml_backend_tensor_set(q, vq.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, vk.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(m, vm.data(), 0, ggml_nbytes(m));

        for (int on = 0; on < 2; ++on) {
            const uint64_t n0 = n_launch();
            for (int i = 0; i < 3; ++i) {
                compute(on);
            }
            launches[on] += n_launch() - n0;
        }
        std::vector<float> res[2] = { std::vector<float>(n_kv*n_tok), std::vector<float>(n_kv*n_tok) };
        for (int on = 0; on < 2; ++on) {
            ggml_backend_tensor_get(out[on], res[on].data(), 0, ggml_nbytes(out[on]));
        }
        int64_t n_bad = 0, n_live = 0;
        double max_err = 0.0;
        for (int64_t i = 0; i < n_kv*n_tok; ++i) {
            n_live += std::isfinite(res[0][i]) && res[0][i] != 0.0f;
            if (memcmp(&res[0][i], &res[1][i], sizeof(float)) != 0) {
                n_bad++;
                max_err = std::max(max_err, (double) std::fabs(res[0][i] - res[1][i]));
            }
        }
        const bool pass = n_bad == 0 && (n_kv < 1000 || n_live > n_kv*n_tok/2);
        ok = ok && pass;
        printf("n_kv=%-7lld tokens=%lld %-14s mismatches=%lld/%lld max_abs_err=%g live=%lld %s\n", (long long) n_kv, (long long) n_tok, k_check_names[check],
                (long long) n_bad, (long long) (n_kv*n_tok), max_err, (long long) n_live, pass ? "OK" : "FAIL");

        // timed runs come before the inputs change, so the next check would catch an output that is no longer computed
        for (int i = 0; check == 0 && i < n_iters; ++i) {
            for (int on = 0; on < 2; ++on) {
                const auto t0 = std::chrono::steady_clock::now();
                compute(on);
                ggml_backend_synchronize(backend);
                times[on].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    }
    for (auto & t : times) {
        std::sort(t.begin(), t.end());
    }
    // 12 runs per arm: two launches (eager and capture) if the rest are replays, 12 without CUDA graphs
    const bool engaged = launches[0] == 0 && launches[1] > 0;
    printf("n_kv=%-7lld tokens=%lld launches off=%llu on=%llu, median graph time off=%.1f us on=%.1f us speedup=%.2fx %s\n", (long long) n_kv, (long long) n_tok,
            (unsigned long long) launches[0], (unsigned long long) launches[1],
            times[0][n_iters/2], times[1][n_iters/2], times[0][n_iters/2]/times[1][n_iters/2], engaged ? "OK" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok && engaged;
}

int main() {
    set_env("GGML_CUDA_NANO_QSA_IMMA", "1"); // off by default outside common/arch-defaults.cpp
    if (ggml_backend_cuda_get_device_count() == 0) {
        printf("test-cuda-nano-qsa-t1: no CUDA device, skipped\n");
        return 77;
    }

    bool ok = true;
    for (int64_t n_kv : { 1, 32, 1001, 4864, 24576, 131072, 483328, 491520 }) {
        for (int64_t n_tok = 1; n_tok <= 4; ++n_tok) {
            // a new backend per case: it must not replay a CUDA graph of the case before
            ggml_backend_t backend = ggml_backend_cuda_init(0);
            GGML_ASSERT(backend);
            ok = run_case(backend, n_kv, n_tok, 30) && ok;
            ggml_backend_free(backend);
        }
    }

    printf("test-cuda-nano-qsa-t1: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
