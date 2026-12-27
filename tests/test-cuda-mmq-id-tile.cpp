// Bit-exact parity of the narrow tile widths of routed experts (GGML_CUDA_MMQ_ID_TILE_FAST, and GGML_CUDA_MMQ_ID_TILE_SHORT
// below 512 tokens) with the stock width.
// Each arm has its own graph over the same inputs. The third and later runs replay the captured CUDA graph, unless
// GGML_CUDA_DISABLE_GRAPHS=1 is set. Activations and routes change in place between checks.
// usage: test-cuda-mmq-id-tile [small | large | sweep]; sweep times the widths below 512 tokens at the size of a real model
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
#include <string>
#include <vector>

uint64_t ggml_cuda_mmq_id_tile_fast_launches(); // mmq.cu

enum route_kind { UNIFORM, SKEWED, FEW, HOLES }; // SKEWED: Zipf, FEW: 3 of 4 experts are empty, HOLES: some ids < 0

static const char * k_route_names[] = { "uniform", "skewed", "few experts", "holes" };

struct test_params {
    ggml_type type;
    int64_t   k;       // columns of the weights
    int64_t   m;       // rows of the weights
    int       n_mats;
    int       n_used;
    int       n;       // tokens
    bool      bcast;   // one activation per token (up), otherwise one per route (down)
    int       n_iters; // timed runs
    bool      fast;    // expected path with the switch on
    int       cols = -1; // GGML_CUDA_MMQ_ID_TILE_SHORT, -1 = unset
};

// random blocks with finite scales: every other bit pattern is valid for these types
static void fill_weights(ggml_tensor * t, std::mt19937_64 & rng) {
    std::vector<uint64_t> buf((ggml_nbytes(t) + 7)/8);
    uint64_t x = rng() | 1;
    for (auto & v : buf) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        v = x;
    }
    const size_t bs = ggml_type_size(t->type);
    uint8_t * p = (uint8_t *) buf.data();
    for (size_t i = 0; i + bs <= ggml_nbytes(t); i += bs) {
        const auto scale = [&](const size_t off) {
            uint16_t h;
            memcpy(&h, p + i + off, 2);
            h = 0x1800 + h % 0x0800; // about 2^-9 to 2^-7
            memcpy(p + i + off, &h, 2);
        };
        if (t->type == GGML_TYPE_Q6_K) {
            scale(bs - 2);
        } else {
            scale(0);
            if (t->type == GGML_TYPE_Q4_K) {
                scale(2);
            }
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
}

static std::vector<int32_t> make_routes(const test_params & p, const route_kind kind, std::mt19937_64 & rng) {
    std::vector<double> cdf(p.n_mats);
    std::vector<int> perm(p.n_mats);
    double sum = 0.0;
    for (int e = 0; e < p.n_mats; ++e) {
        perm[e] = e;
        sum += kind == SKEWED ? 1.0/(e + 4) : kind == FEW && e >= std::max(p.n_used, p.n_mats/4) ? 0.0 : 1.0;
        cdf[e] = sum;
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> ids((size_t) p.n*p.n_used);
    std::uniform_real_distribution<double> dist(0.0, sum);
    for (int t = 0; t < p.n; ++t) {
        int32_t * row = ids.data() + (size_t) t*p.n_used;
        for (int i = 0; i < p.n_used; ) {
            const int e = std::min<int>(p.n_mats - 1, std::upper_bound(cdf.begin(), cdf.end(), dist(rng)) - cdf.begin());
            if (std::find(row, row + i, perm[e]) == row + i) {
                row[i++] = perm[e];
            }
        }
    }
    for (size_t i = 0; kind == HOLES && i < ids.size(); ++i) {
        if (rng() % 5 == 0 || i/p.n_used % 11 == 3) {
            ids[i] = -1;
        }
    }
    return ids;
}

static bool run_case(const test_params & p) {
    // a fresh backend for each case: a CUDA graph captured by an earlier case of the same shape must not be replayed
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    ggml_init_params params = { ggml_tensor_overhead()*8 + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * as  = ggml_new_tensor_3d(ctx, p.type, p.k, p.m, p.n_mats);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, p.k, p.bcast ? 1 : p.n_used, p.n);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, p.n_used, p.n);
    ggml_tensor * out[2];
    ggml_cgraph * graph[2];
    for (int on = 0; on < 2; ++on) {
        out[on]   = ggml_mul_mat_id(ctx, as, b, ids);
        graph[on] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph[on], out[on]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937_64 rng(p.k*31 + p.m*7 + p.n*3 + p.type);
    fill_weights(as, rng);

    GGML_ASSERT((p.cols < 0 ? unsetenv("GGML_CUDA_MMQ_ID_TILE_SHORT") :
                setenv("GGML_CUDA_MMQ_ID_TILE_SHORT", std::to_string(p.cols).c_str(), 1)) == 0);
    const auto compute = [&](const int on) {
        GGML_ASSERT(setenv("GGML_CUDA_MMQ_ID_TILE_FAST", on ? "1" : "0", 1) == 0);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph[on]) == GGML_STATUS_SUCCESS);
    };

    bool ok = true;
    uint64_t launches[2] = {};
    std::string times;
    std::vector<float>    vb(ggml_nelements(b));
    std::vector<uint32_t> res[2] = { std::vector<uint32_t>(ggml_nelements(out[0])), std::vector<uint32_t>(ggml_nelements(out[0])) };
    for (const route_kind kind : { UNIFORM, SKEWED, FEW, HOLES }) {
        for (auto & x : vb) { x = ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f; }
        const std::vector<int32_t> vi = make_routes(p, kind, rng);
        ggml_backend_tensor_set(b,   vb.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, vi.data(), 0, ggml_nbytes(ids));

        for (int on = 0; on < 2; ++on) {
            const uint64_t n0 = ggml_cuda_mmq_id_tile_fast_launches();
            for (int i = 0; i < 3; ++i) {
                compute(on);
            }
            ggml_backend_tensor_get(out[on], res[on].data(), 0, ggml_nbytes(out[on]));
            launches[on] += ggml_cuda_mmq_id_tile_fast_launches() - n0;
        }
        size_t n_bad = 0, n_live = 0, n_wrong_zero = 0;
        double max_err = 0.0;
        for (size_t i = 0; i < res[0].size(); ++i) {
            float x, y;
            memcpy(&x, &res[0][i], 4);
            memcpy(&y, &res[1][i], 4);
            const bool skipped = vi[i/p.m] < 0;
            n_live       += std::isfinite(x) && x != 0.0f;
            n_wrong_zero += skipped && y != 0.0f;
            if (res[0][i] != res[1][i]) {
                n_bad++;
                max_err = std::max(max_err, (double) std::fabs(x - y));
            }
        }
        const bool pass = n_bad == 0 && n_wrong_zero == 0 && n_live > res[0].size()/2;
        ok = ok && pass;
        if (!pass) {
            printf("  %s: mismatches=%zu/%zu max_abs_err=%g live=%zu skipped but not 0=%zu FAIL\n", k_route_names[kind], n_bad,
                    res[0].size(), max_err, n_live, n_wrong_zero);
        }

        // timed runs come before the inputs change, so the next check would catch an output that is no longer computed
        if (p.n_iters > 0) {
            std::vector<double> t[2];
            for (int i = 0; i < p.n_iters; ++i) {
                for (int on = 0; on < 2; ++on) {
                    const auto t0 = std::chrono::steady_clock::now();
                    compute(on);
                    ggml_backend_synchronize(backend);
                    t[on].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
            }
            for (auto & v : t) {
                std::sort(v.begin(), v.end());
            }
            char line[96];
            snprintf(line, sizeof(line), ", %s %.2f to %.2f ms", k_route_names[kind], t[0][p.n_iters/2], t[1][p.n_iters/2]);
            times += line;
        }
    }

    const bool engaged = launches[0] == 0 && (launches[1] > 0) == p.fast;
    ok = ok && engaged;
    printf("%-7s k=%-4d m=%-4d experts=%-3d used=%-2d n=%-4d bcast=%d short=%-2d 4 checks, launches off=%llu on=%llu%s %s\n", ggml_type_name(p.type),
            (int) p.k, (int) p.m, p.n_mats, p.n_used, p.n, p.bcast, p.cols, (unsigned long long) launches[0], (unsigned long long) launches[1],
            times.c_str(), ok ? "OK" : "FAIL");
    fflush(stdout);

    ggml_backend_free(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (ggml_backend_cuda_get_device_count() == 0) {
        printf("test-cuda-mmq-id-tile: no CUDA device, skipped\n");
        return 77;
    }
    char desc[128];
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    const std::string set = argc > 1 ? argv[1] : "all";

    // Q4_K batches with a multiple of 128 rows have their own kernel (moe-prefill-var.cu), unless it is switched off
    const char * var = getenv("GGML_CUDA_MOE_PREFILL_VAR");
    const auto uses_mmq = [&](const ggml_type type) { return type != GGML_TYPE_Q4_K || (var && strcmp(var, "0") == 0); };

    const ggml_type types[] = { GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    std::vector<test_params> cases;
    if (set == "sweep") {
        for (const int n : { 80, 160, 328, 466 }) {
            for (const int cols : { 8, 16, 24, 32, 40 }) {
                cases.push_back({ GGML_TYPE_IQ2_XS,  768,  4096, 512, 10, n, true,  15, true, cols });
                cases.push_back({ GGML_TYPE_IQ2_XXS, 4096, 768,  512, 10, n, false, 15, true, cols });
            }
        }
    }
    if (set != "small" && set != "sweep") {
        // the routed experts of Mistral 5 Nano: up is 768 to 4,096, down is 4,096 to 768
        for (const ggml_type type : types) {
            cases.push_back({ type, 768,  4096, 512, 10, 2048, true,  9, uses_mmq(type) });
            cases.push_back({ type, 4096, 768,  512, 10, 2048, false, 9, uses_mmq(type) });
        }
    }
    if (set != "large" && set != "sweep") {
        for (const ggml_type type : types) {
            for (const int n : { 2047, 1024, 513, 466, 328, 160, 80 }) {
                cases.push_back({ type, 256, 1536, 512, 10, n, true,  0, uses_mmq(type) });
                cases.push_back({ type, 512, 768,  512, 10, n, false, 0, uses_mmq(type) });
            }
            cases.push_back({ type, 256, 1500, 512, 10, 2033, true, 0, true });  // partial row tile
            cases.push_back({ type, 256, 1500, 512, 10, 160,  true, 0, true });
        }
        // every width that GGML_CUDA_MMQ_ID_TILE_SHORT can select; 20 and, with a partial row tile, 24 round up
        for (const int cols : { 8, 16, 20, 24, 32, 40, 128 }) {
            for (const int n : { 64, 80, 466, 511 }) {
                cases.push_back({ GGML_TYPE_IQ2_XS,  256, 1536, 512, 10, n, true,  0, true, cols });
                cases.push_back({ GGML_TYPE_IQ2_XXS, 512, 1500, 512, 10, n, false, 0, true, cols });
            }
        }
        // paths that keep the stock width: short batches, dense routing, few tiles
        cases.push_back({ GGML_TYPE_IQ2_XS,  256, 1536, 512, 10, 160,  true, 0, false, 0 });
        cases.push_back({ GGML_TYPE_IQ2_XS,  256, 1536, 512, 10, 63,   true, 0, false });
        cases.push_back({ GGML_TYPE_IQ2_XS,  256, 1536, 64,  10, 466,  true, 0, false });
        cases.push_back({ GGML_TYPE_IQ2_XXS, 256, 128,  512, 10, 160,  true, 0, false });
        cases.push_back({ GGML_TYPE_IQ2_XXS, 256, 1536, 512, 10, 33,   true, 0, false });
        cases.push_back({ GGML_TYPE_IQ2_XS,  256, 1536, 256, 10, 2048, true, 0, false });
        cases.push_back({ GGML_TYPE_IQ2_XXS, 256, 128,  512, 10, 2048, true, 0, false });
    }
    printf("device: %s, %zu cases\n", desc, cases.size());

    bool ok = true;
    for (const auto & p : cases) {
        ok = run_case(p) && ok;
    }
    printf("test-cuda-mmq-id-tile: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
