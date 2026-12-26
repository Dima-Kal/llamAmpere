// Exact parity of the block-maximum top-k (GGML_CUDA_TOPK_HIST12_FAST) with the stock histogram kernels and with a CPU
// reference, for up to 32 rows of 491,520 scores. Two sources of scores:
//   - lightning indexer: it writes the block maxima together with the scores. With zero head weights a score is its mask
//     value, so a dense mask gives full control over the scores. Range masks and random keys give realistic ones.
//   - a plain F32 tensor: the top-k scans for the maxima itself.
// All patterns of a shape run through the same two graphs with inputs changed in place, so a stale result cannot pass.
// The third and later runs replay the captured CUDA graph, unless GGML_CUDA_DISABLE_GRAPHS=1 is set.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-top-k-mr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

uint64_t ggml_cuda_topk_hist12_fast_launches(bool from_indexer); // topk-block-max.cuh

enum source_kind { SRC_TENSOR, SRC_DENSE, SRC_RANGE };
static const char * k_source_names[] = { "tensor", "indexer-dense", "indexer-range" };

static const char * k_patterns[] = {
    "random", "random again", "clustered", "ties", "all equal", "+0 and -0", "negative", "mostly zero", "-inf tail", "NaN tail",
    "NaN scattered", "few live", "all -inf", "all NaN", "+inf", "one bin", "ascending", "winners last",
};
static const char * k_range_patterns[] = { "causal", "causal again", "mixed", "few keys", "NaN key scale", "NaN query", "full" };

struct fast_rng {
    uint64_t s;
    explicit fast_rng(uint64_t seed) : s(seed*0x9E3779B97F4A7C15ull + 0x1234567u) {}
    uint32_t operator()() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t) (s >> 16); }
    float unit() { return ((*this)() & 0xFFFFFF)/16777216.0f; }
};

static void for_rows(const int64_t n_row, const std::function<void(int64_t)> & f) {
    std::vector<std::thread> threads;
    const int n_thread = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
    for (int i = 0; i < n_thread; ++i) {
        threads.emplace_back([&, i]() {
            for (int64_t r = i; r < n_row; r += n_thread) {
                f(r);
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
}

static float pattern_score(const int p, const int64_t i, const int64_t n, const int64_t row, fast_rng & rng, float & level) {
    if (i % 100 == 0) {
        level = std::exp(4.0f*rng.unit() - 2.0f);
    }
    const float u = rng.unit();
    switch (p) {
        case 0: case 1: return u;
        case 2:  return level*(0.5f + u);
        case 3:  return (float) (rng() % 7);
        case 4:  return 1.5f;
        case 5:  return rng() & 1 ? 0.0f : -0.0f;
        case 6:  return -1.0f - 100.0f*u;
        case 7:  return rng() % 200 == 0 ? u : 0.0f;
        case 8:  return i >= n - 1000*(row + 1) ? -INFINITY : u;
        case 9:  return i >= n - 1000*(row + 1) ? NAN : u;
        case 10: return rng() % 3 == 0 ? NAN : u;
        case 11: return i % 1000 == row ? u : -INFINITY;  // fewer live scores than k
        case 12: return -INFINITY;
        case 13: return NAN;
        case 14: return rng() % 500 == 0 ? INFINITY : u;
        case 15: return 1.0f + u/16.0f;                   // one 12-bit bin: the boundary buffer overflows
        case 16: return (float) i/n;
        default: return i >= n - 1500 ? 2.0f + u : u*u;
    }
}

static uint32_t ord_key(const float v) {
    if (std::isnan(v)) {
        return 0;
    }
    const float z = v == 0.0f ? 0.0f : v;
    uint32_t b;
    memcpy(&b, &z, sizeof(b));
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// largest scores first, the lower column wins a tie, NaN is the lowest; columns in ascending order
static void reference(const float * s, const int64_t n, const int64_t k, int32_t * out) {
    std::vector<uint64_t> v(n);
    for (int64_t i = 0; i < n; ++i) {
        v[i] = ((uint64_t) ~ord_key(s[i]) << 32) | (uint64_t) i;
    }
    std::nth_element(v.begin(), v.begin() + k - 1, v.end());
    for (int64_t i = 0; i < k; ++i) {
        out[i] = (int32_t) (v[i] & 0xFFFFFFFFu);
    }
    std::sort(out, out + k);
}

static bool run_case(ggml_backend_t backend, const source_kind src, const int64_t n, const int64_t n_q, const int64_t n_stream, const int64_t k, const int n_iters) {
    const int64_t n_row = n_q*n_stream;
    ggml_init_params params = { ggml_tensor_overhead()*16 + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = nullptr, * key = nullptr, * w = nullptr, * m = nullptr, * leaf = nullptr;
    if (src == SRC_TENSOR) {
        leaf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n, n_q, 1, n_stream);
    } else {
        q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  128, 4, n_q, n_stream);
        key = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 128, 1, n, n_stream);
        w   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  4, n_q, 1, n_stream);
        m   = src == SRC_DENSE ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, n_q, 1, n_stream)
                               : ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, n_q, 1, n_stream);
    }
    ggml_tensor * score[2], * top[2];
    ggml_cgraph * graph[2];
    for (int on = 0; on < 2; ++on) {
        score[on] = src == SRC_TENSOR ? leaf : ggml_lightning_indexer(ctx, q, key, w, m);
        top[on]   = ggml_top_k(ctx, score[on], (int) k);
        ggml_top_k_radix_hint(top[on]);
        graph[on] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph[on], top[on]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    const auto compute = [&](const int on) {
        GGML_ASSERT(setenv("GGML_CUDA_TOPK_HIST12_FAST", on ? "1" : "0", 1) == 0);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph[on]) == GGML_STATUS_SUCCESS);
    };

    std::mt19937 rng((uint32_t) (n*31 + n_q*7 + k + src));
    const size_t row_size = ggml_row_size(GGML_TYPE_Q8_0, 128); // 4 blocks: half scale, 32 key bytes
    std::vector<uint8_t> vk;
    if (src != SRC_TENSOR) {
        vk.resize(ggml_nbytes(key));
        for (size_t i = 0; i < vk.size(); i += 4) {
            const uint32_t v = rng();
            memcpy(&vk[i], &v, 4);
        }
        for (size_t i = 0; i < vk.size(); i += row_size/4) {
            const ggml_fp16_t d = 0x1000 + (rng() & 0x07FF); // 0.0005 to 0.002
            memcpy(&vk[i], &d, sizeof(d));
        }
        ggml_backend_tensor_set(key, vk.data(), 0, vk.size());
    }

    std::vector<float>   vs(n*n_row);
    std::vector<int32_t> ref(k*n_row), res[2] = { std::vector<int32_t>(k*n_row), std::vector<int32_t>(k*n_row) };
    std::vector<double>  times[2];
    uint64_t launches[2][2] = {};
    bool ok = true;
    const int n_pattern = (int) (src == SRC_RANGE ? std::size(k_range_patterns) : std::size(k_patterns));
    for (int p = 0; p < n_pattern; ++p) {
        if (src != SRC_TENSOR) {
            std::vector<float> vq(ggml_nelements(q)), vw(ggml_nelements(w), 0.0f);
            for (auto & v : vq) { v = ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f; }
            if (src == SRC_RANGE) {
                for (auto & v : vw) { v = 0.1f + (rng() & 0xFFFF)/65536.0f; }
                if (p == 5) {
                    vq[vq.size()/2 + 200] = NAN;
                }
                if (p == 4 || p == 5) { // NaN scales on in one pattern only
                    for (const int64_t i : { n/2, n - 1 }) {
                        const ggml_fp16_t d = p == 4 ? 0x7E00 : 0x1000;
                        ggml_backend_tensor_set(key, &d, i*row_size + row_size/4, sizeof(d));
                    }
                }
                std::vector<int32_t> vr(2*n_row);
                for (int64_t r = 0; r < n_row; ++r) {
                    const int32_t a = (int32_t) (rng() % n), b = (int32_t) (rng() % n);
                    int32_t lo = 0, hi = (int32_t) (n - n_row - 300*p + r + 1);
                    if (p == 2) {
                        switch (r % 5) {
                            case 0: hi = (int32_t) n;                         break;
                            case 1: hi = 0;                                   break;
                            case 2: lo = std::min(a, b); hi = std::max(a, b); break;
                            case 3: lo = a; hi = (int32_t) n + 100;           break;
                            case 4: lo = (int32_t) n; hi = (int32_t) n + 100; break;
                        }
                    }
                    if (p == 3) { lo = a; hi = a + 70 + (int32_t) r; }
                    if (p == 6) { hi = (int32_t) n; }
                    vr[2*r]     = lo;
                    vr[2*r + 1] = hi;
                }
                ggml_backend_tensor_set(m, vr.data(), 0, ggml_nbytes(m));
            }
            ggml_backend_tensor_set(q, vq.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
        }
        if (src != SRC_RANGE) {
            std::vector<ggml_fp16_t> vm(src == SRC_DENSE ? n*n_row : 0);
            const uint64_t seed = rng();
            for_rows(n_row, [&](const int64_t r) {
                fast_rng gen(seed + r);
                float level = 1.0f;
                for (int64_t i = 0; i < n; ++i) {
                    vs[r*n + i] = pattern_score(p, i, n, r, gen, level);
                }
                if (src == SRC_DENSE) {
                    ggml_fp32_to_fp16_row(&vs[r*n], &vm[r*n], n);
                }
            });
            if (src == SRC_DENSE) {
                ggml_backend_tensor_set(m, vm.data(), 0, ggml_nbytes(m));
            } else {
                ggml_backend_tensor_set(leaf, vs.data(), 0, ggml_nbytes(leaf));
            }
        }

        for (int on = 0; on < 2; ++on) {
            const uint64_t n0 = ggml_cuda_topk_hist12_fast_launches(false), n1 = ggml_cuda_topk_hist12_fast_launches(true);
            for (int i = 0; i < 3; ++i) {
                compute(on);
            }
            ggml_backend_tensor_get(top[on], res[on].data(), 0, ggml_nbytes(top[on]));
            launches[on][0] += ggml_cuda_topk_hist12_fast_launches(false) - n0;
            launches[on][1] += ggml_cuda_topk_hist12_fast_launches(true)  - n1;
        }
        if (src != SRC_TENSOR) {
            ggml_backend_tensor_get(score[1], vs.data(), 0, ggml_nbytes(score[1]));
        }
        for_rows(n_row, [&](const int64_t r) { reference(&vs[r*n], n, k, &ref[r*k]); });

        size_t n_bad = 0, n_bad_ref = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            n_bad     += res[1][i] != res[0][i];
            n_bad_ref += res[1][i] != ref[i];
        }
        if (n_bad != 0 || n_bad_ref != 0) {
            ok = false;
            printf("n=%-6lld rows=%lldx%lld k=%-4lld %-13s %-13s mismatches: stock=%zu reference=%zu of %zu FAIL\n", (long long) n, (long long) n_q,
                    (long long) n_stream, (long long) k, k_source_names[src], src == SRC_RANGE ? k_range_patterns[p] : k_patterns[p], n_bad, n_bad_ref, ref.size());
        }

        // timed runs come before the inputs change, so the next pattern would catch an output that is no longer computed
        for (int i = 0; p == 0 && i < n_iters; ++i) {
            for (int on = 0; on < 2; ++on) {
                const auto t0 = std::chrono::steady_clock::now();
                compute(on);
                ggml_backend_synchronize(backend);
                times[on].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    }

    const bool eligible = n % 4 == 0 && n >= 131072 && n_row >= 8 && n_row <= 32;
    const bool engaged  = launches[0][0] + launches[0][1] == 0 && launches[1][src == SRC_TENSOR] == 0 &&
        (launches[1][src != SRC_TENSOR] > 0) == eligible;
    ok = ok && engaged;
    printf("n=%-6lld rows=%lldx%lld k=%-4lld %-13s %2d patterns, fast launches: scan=%llu indexer=%llu", (long long) n, (long long) n_q, (long long) n_stream,
            (long long) k, k_source_names[src], n_pattern, (unsigned long long) launches[1][0], (unsigned long long) launches[1][1]);
    if (n_iters > 0) {
        for (auto & t : times) {
            std::sort(t.begin(), t.end());
        }
        printf(", median graph time off=%.1f us on=%.1f us", times[0][n_iters/2], times[1][n_iters/2]);
    }
    printf(" %s\n", ok ? "OK" : engaged ? "FAIL" : "FAIL (wrong kernel)");
    fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_get_device_count() > 0 ? ggml_backend_cuda_init(0) : nullptr;
    if (!backend) {
        printf("test-cuda-topk-hist12: no CUDA device, skipped\n");
        return 77;
    }

    bool ok = true;
    for (int64_t n : { 131072, 266240, 450560, 483328, 491520 }) {
        for (source_kind src : { SRC_TENSOR, SRC_DENSE, SRC_RANGE }) {
            ok = run_case(backend, src, n, 32, 1, 2048, 40) && ok;
        }
    }
    // borders of the fast path, and lengths that end inside a block of 32 or a tile of 64 keys
    for (int64_t n : { 131068, 131074, 131076, 131104, 262148, 300012 }) {
        for (source_kind src : { SRC_TENSOR, SRC_DENSE, SRC_RANGE }) {
            ok = run_case(backend, src, n, 32, 1, 2048, 0) && ok;
        }
    }
    for (int64_t n_q : { 1, 7, 8, 17, 31, 33 }) {
        ok = run_case(backend, SRC_TENSOR, 200000, n_q, 1, 2048, 0) && ok;
    }
    for (int64_t n_q : { 8, 17, 31, 33 }) {
        ok = run_case(backend, SRC_DENSE, 200000, n_q, 1, 2048, 0) && ok;
        ok = run_case(backend, SRC_RANGE, 200000, n_q, 1, 2048, 0) && ok;
    }
    for (int64_t k : { 65, 1000, 2047 }) {
        ok = run_case(backend, SRC_DENSE, 200000, 32, 1, k, 0) && ok;
    }
    ok = run_case(backend, SRC_DENSE, 200000, 16, 2, 2048, 0) && ok;
    ok = run_case(backend, SRC_RANGE, 200000, 16, 2, 2048, 0) && ok;

    ggml_backend_free(backend);
    printf("test-cuda-topk-hist12: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
