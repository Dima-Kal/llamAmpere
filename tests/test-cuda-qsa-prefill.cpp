// Bit-exact parity of the streaming Q8_0 prefill indexer (GGML_CUDA_QSA_PREFILL_FAST) with qsa_prefill_q8_tc_kernel.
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

uint64_t ggml_cuda_qsa_prefill_fast_launches(); // qsa-prefill-q8-tc.cuh

enum mask_kind { CAUSAL, FULL, MIXED, DENSE }; // the first three are I32 ranges, DENSE is F16

static const char * k_mask_names[]  = { "causal", "full", "mixed", "dense" };
static const char * k_check_names[] = { "random", "new inputs", "NaN key scale", "NaN query" };

static bool run_case(ggml_backend_t backend, const int64_t n_kv, const int64_t n_q, const mask_kind kind, const int64_t n_stream, const int n_iters) {
    ggml_init_params params = { ggml_tensor_overhead()*8 + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  128, 4, n_q, n_stream);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 1, n_kv, n_stream);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  4, n_q, 1, n_stream);
    ggml_tensor * m = kind == DENSE ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, n_stream)
                                    : ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2,    n_q, 1, n_stream);
    ggml_tensor * out[2];
    ggml_cgraph * graph[2];
    for (int on = 0; on < 2; ++on) {
        out[on]   = ggml_lightning_indexer(ctx, q, k, w, m);
        graph[on] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph[on], out[on]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng((uint32_t) (n_kv*31 + n_q*7 + kind));
    const auto uniform = [&]() { return ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f; };
    const auto compute = [&](const int on) {
        GGML_ASSERT(setenv("GGML_CUDA_QSA_PREFILL_FAST", on ? "1" : "0", 1) == 0);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph[on]) == GGML_STATUS_SUCCESS);
    };

    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, 128); // 4 blocks: half scale, 32 key bytes
    std::vector<float>       vq(ggml_nelements(q)), vw(ggml_nelements(w));
    std::vector<uint8_t>     vk(ggml_nbytes(k));
    std::vector<int32_t>     vr(kind == DENSE ? 0 : ggml_nelements(m));
    std::vector<ggml_fp16_t> vm(kind == DENSE ? ggml_nelements(m) : 0);

    bool ok = true;
    std::vector<double> times[2];
    uint64_t launches[2] = {};
    for (int check = 0; check < 4; ++check) {
        for (auto & v : vq) { v = uniform(); }
        for (auto & v : vw) { v = 0.1f + std::fabs(uniform()); }
        for (size_t i = 0; i < vk.size(); i += 4) {
            const uint32_t v = rng();
            memcpy(&vk[i], &v, 4);
        }
        for (size_t i = 0; i < vk.size(); i += row_size/4) {
            const ggml_fp16_t d = 0x1000 + (rng() & 0x07FF); // 0.0005 to 0.002
            memcpy(&vk[i], &d, sizeof(d));
        }
        for (auto & v : vm) {
            const uint32_t r = rng() % 32;
            v = r == 0 ? 0xFC00 : r < 4 ? 0x3800 : 0; // -inf, 0.5, 0
        }
        for (size_t t = 0; t < vr.size()/2; ++t) {
            const int32_t n = (int32_t) n_kv;
            int32_t lo = 0, hi = n;
            if (kind == CAUSAL) {
                hi = std::max<int32_t>(1, n - (int32_t) n_q - 200*check + (int32_t) (t % n_q) + 1);
            }
            if (kind == MIXED) {
                const int32_t a = (int32_t) (rng() % n), b = (int32_t) (rng() % n);
                switch ((t / (t < 64 ? 1 : 16)) % 5) { // later token tiles are uniform: whole CTAs without a visible key
                    case 0:                                       break;
                    case 1: hi = 0;                               break;
                    case 2: lo = std::min(a, b); hi = std::max(a, b); break;
                    case 3: lo = a; hi = std::min(n, a + 70);     break;
                    case 4: lo = n; hi = n + 100;                 break;
                }
            }
            vr[2*t]     = lo;
            vr[2*t + 1] = hi;
        }
        if (check == 2) {
            const ggml_fp16_t nan = 0x7E00;
            memcpy(&vk[(n_kv/2)*row_size + 1*row_size/4], &nan, sizeof(nan));
            memcpy(&vk[(n_kv-1)*row_size + 3*row_size/4], &nan, sizeof(nan));
        }
        if (check == 3) {
            vq[vq.size()/2 + 200] = NAN;
        }
        ggml_backend_tensor_set(q, vq.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, vk.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(m, kind == DENSE ? (const void *) vm.data() : vr.data(), 0, ggml_nbytes(m));

        for (int on = 0; on < 2; ++on) {
            const uint64_t n0 = ggml_cuda_qsa_prefill_fast_launches();
            for (int i = 0; i < 3; ++i) {
                compute(on);
            }
            ggml_backend_synchronize(backend);
            launches[on] += ggml_cuda_qsa_prefill_fast_launches() - n0;
        }

        // 2,048 rows of 491,520 scores are 3.75 GiB per arm: compare in pieces
        const size_t n_total = ggml_nelements(out[0]);
        const size_t n_piece = std::min<size_t>(n_total, 32u << 20);
        std::vector<uint32_t> res[2] = { std::vector<uint32_t>(n_piece), std::vector<uint32_t>(n_piece) };
        size_t n_bad = 0, n_live = 0;
        double max_err = 0.0;
        for (size_t i0 = 0; i0 < n_total; i0 += n_piece) {
            const size_t n = std::min(n_piece, n_total - i0);
            for (int on = 0; on < 2; ++on) {
                ggml_backend_tensor_get(out[on], res[on].data(), i0*sizeof(float), n*sizeof(float));
            }
            for (size_t i = 0; i < n; ++i) {
                n_live += res[0][i] != 0 && (res[0][i] & 0x7F800000u) != 0x7F800000u;
                if (res[0][i] != res[1][i]) {
                    float a, b;
                    memcpy(&a, &res[0][i], sizeof(a));
                    memcpy(&b, &res[1][i], sizeof(b));
                    n_bad++;
                    max_err = std::max(max_err, (double) std::fabs(a - b));
                }
            }
        }
        const bool pass = n_bad == 0 && (kind == MIXED || n_kv < 1000 || n_live > n_total/4);
        ok = ok && pass;
        if (!pass || (check == 0 && n_iters > 0)) {
            printf("n_kv=%-6lld q=%-4lld %-6s streams=%lld %-13s mismatches=%zu/%zu max_abs_err=%g live=%zu %s\n", (long long) n_kv,
                    (long long) n_q, k_mask_names[kind], (long long) n_stream, k_check_names[check], n_bad, n_total, max_err, n_live, pass ? "OK" : "FAIL");
        }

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

    // batches below 8 tokens have kernels of their own, and an odd number of keys takes the old kernel
    const bool engaged = launches[0] == 0 && (launches[1] > 0) == (n_q >= 8 && n_kv % 2 == 0);
    ok = ok && engaged;
    printf("n_kv=%-6lld q=%-4lld %-6s streams=%lld 4 checks, launches off=%llu on=%llu", (long long) n_kv, (long long) n_q,
            k_mask_names[kind], (long long) n_stream, (unsigned long long) launches[0], (unsigned long long) launches[1]);
    if (n_iters > 0) {
        for (auto & t : times) {
            std::sort(t.begin(), t.end());
        }
        printf(", median graph time off=%.1f us on=%.1f us", times[0][n_iters/2], times[1][n_iters/2]);
    }
    printf(" %s\n", ok ? "OK" : "FAIL");
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_get_device_count() > 0 ? ggml_backend_cuda_init(0) : nullptr;
    if (!backend) {
        printf("test-cuda-qsa-prefill: no CUDA device, skipped\n");
        return 77;
    }

    bool ok = true;
    for (int64_t n_kv : { 1, 2, 62, 64, 66, 126, 130, 510, 514, 1001, 1002, 2050, 4864, 16386 }) {
        for (int64_t n_q : { 1, 8, 16, 24, 32, 33, 64 }) {
            for (mask_kind kind : { CAUSAL, FULL, MIXED, DENSE }) {
                ok = run_case(backend, n_kv, n_q, kind, 1, 0) && ok;
            }
        }
        ok = run_case(backend, n_kv, 2048, MIXED, 1, 0) && ok;
        ok = run_case(backend, n_kv, 40, MIXED, 2, 0) && ok;
        ok = run_case(backend, n_kv, 40, DENSE, 2, 0) && ok;
    }
    for (int64_t n_kv : { 4864, 32768, 131072, 266240, 450560, 483328, 491520 }) {
        ok = run_case(backend, n_kv, 32, CAUSAL, 1, 20) && ok;
    }
    for (int64_t n_kv : { 262146, 491520 }) {
        for (int64_t n_q : { 1, 16, 32, 64 }) {
            for (mask_kind kind : { FULL, MIXED, DENSE }) {
                ok = run_case(backend, n_kv, n_q, kind, 1, 0) && ok;
            }
        }
    }
    ok = run_case(backend, 491520, 2048, CAUSAL, 1, 0) && ok;

    ggml_backend_free(backend);
    printf("test-cuda-qsa-prefill: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
