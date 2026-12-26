// Bit-exact parity of the packed-record sparse attention prefill (GGML_CUDA_SMQA_PREFILL_FAST) with smqa_tc_prefill_kernel.
// Each arm has its own graph over the same inputs. The third and later runs replay the captured CUDA graph, unless
// GGML_CUDA_DISABLE_GRAPHS=1 is set. The inputs, including the descriptor, change in place between checks, so neither a
// stale result nor a value read on the host at capture time can pass.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../ggml/src/ggml-sjkvarn.h"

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

uint64_t ggml_cuda_smqa_prefill_fast_launches(); // smqa-prefill-tc.cuh

static constexpr int D = 256, H = 16, G = 128;

enum pick_kind { SPREAD, CLUSTER, MESSY }; // MESSY: unsorted, duplicates, -1, picks past the causal bound, few picks

static const char * k_pick_names[]  = { "spread", "cluster", "messy" };
static const char * k_check_names[] = { "random", "new inputs", "NaN body", "NaN query" };

struct test_params {
    int       n_kv;
    int       T;
    int       ns;
    int       topk;
    pick_kind kind;
    int       S;          // sink rows
    int       cap;        // ring rows
    ggml_type type;       // ring type
    bool      f16_sink;
    bool      table;      // page table with a bad entry, otherwise group g is record g
    int       n_iters;
    bool      fast;       // expected path with the switch on
};

static bool run_case(const test_params & p) {
    // a fresh backend for each case: a CUDA graph captured by an earlier case of the same shape must not be replayed
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    const int    n_groups  = std::max(0, (p.n_kv - p.S - p.cap/2)/G);
    const int    n_rec     = std::max(1, n_groups*p.ns);
    const int    desc_len  = GGML_SJKVARN_DESC_N_ENTRIES + (p.table ? n_groups : 0);
    const size_t rec_bytes = ggml_sj_kvarn::make_layout(D, G, 4, 4).bytes;
    const size_t row_bytes = ggml_row_size(p.type, D);
    const int    k_rows    = p.S + p.cap + (p.f16_sink ? (int) ((p.S*D*2 + row_bytes - 1)/row_bytes) : 0);

    ggml_init_params params = { ggml_tensor_overhead()*10 + 2*ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, p.T, p.ns);
    ggml_tensor * k    = ggml_new_tensor_4d(ctx, p.type, D, k_rows, 1, p.ns);
    ggml_tensor * v    = ggml_new_tensor_4d(ctx, p.type, D, k_rows, 1, p.ns);
    ggml_tensor * idx  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, p.topk, p.T, 1, p.ns);
    ggml_tensor * desc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, desc_len, p.ns);
    ggml_tensor * body = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) (n_rec*rec_bytes));
    ggml_tensor * out[2];
    ggml_cgraph * graph[2];
    for (int on = 0; on < 2; ++on) {
        out[on] = ggml_sparse_mqa(ctx, q, k, v, idx, desc, 1.0f/std::sqrt((float) D));
        ggml_sparse_mqa_set_sj_kvarn(out[on], body, 4, 4, G);
        graph[on] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph[on], out[on]);
    }
    GGML_ASSERT(ggml_backend_supports_op(backend, out[0]));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buf);

    std::mt19937 rng((uint32_t) (p.n_kv*31 + p.T*7 + p.topk*3 + p.kind));
    const auto compute = [&](const int on) {
        GGML_ASSERT(setenv("GGML_CUDA_SMQA_PREFILL_FAST", on ? "1" : "0", 1) == 0);
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph[on]) == GGML_STATUS_SUCCESS);
    };
    // fp16 magnitudes in [2^-3, 1): scales stay finite and nonzero
    const auto rand_half = [&]() { const uint32_t r = rng(); return (uint16_t) (0x3000 + r % 0x0C00 + ((r >> 16) & 0x8000)); };

    std::vector<float>    vq(ggml_nelements(q));
    std::vector<uint8_t>  vk(ggml_nbytes(k)), vv(ggml_nbytes(v));
    std::vector<uint32_t> vb(ggml_nbytes(body)/4);
    std::vector<int32_t>  vi(ggml_nelements(idx)), vd(ggml_nelements(desc));
    const size_t payload = D*G; // K and V codes, the fp16 vectors follow
    const size_t nan_q   = vq.size()/2 + 200;

    bool ok = true;
    std::vector<double> times[2];
    uint64_t launches[2] = {};
    for (int check = 0; check < 4; ++check) {
        for (auto & x : vq) { x = ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f; }
        for (auto * r : { &vk, &vv }) {
            for (size_t i = 0; i + 1 < r->size(); i += 2) {
                const uint16_t h = p.type == GGML_TYPE_F16 || i % row_bytes % 34 == 0 ? rand_half() : (uint16_t) rng();
                memcpy(r->data() + i, &h, 2);
            }
            if (p.type != GGML_TYPE_F16) { // Q8_0: small block scales
                for (size_t i = 0; i + 34 <= r->size(); i += 34) {
                    const uint16_t h = 0x1C00 + (rng() & 0x07FF);
                    memcpy(r->data() + i, &h, 2);
                }
            }
            if (p.f16_sink) {
                for (int s = 0; s < p.ns; ++s) {
                    for (int i = 0; i < p.S*D; ++i) {
                        const uint16_t h = rand_half();
                        memcpy(r->data() + s*k->nb[3] + (p.S + p.cap)*row_bytes + 2*i, &h, 2);
                    }
                }
            }
        }
        for (auto & x : vb) { x = rng(); }
        for (int r = 0; r < n_rec; ++r) {
            uint8_t * rec = (uint8_t *) vb.data() + r*rec_bytes;
            for (size_t i = payload; i < rec_bytes; i += 2) {
                const uint16_t h = rand_half();
                memcpy(rec + i, &h, 2);
            }
        }
        for (int s = 0; s < p.ns; ++s) {
            int32_t * dd = vd.data() + (size_t) s*desc_len;
            // later checks seal fewer groups, so the ring wraps at another row and the descriptor differs from the captured one
            const int ng = std::max(0, n_groups - (n_groups > 4 ? check : 0));
            const int B  = p.S + ng*G;
            const int N  = std::min(p.n_kv, B + p.cap);
            dd[GGML_SJKVARN_DESC_S]         = p.S;
            dd[GGML_SJKVARN_DESC_CAP]       = p.cap;
            dd[GGML_SJKVARN_DESC_B]         = B;
            dd[GGML_SJKVARN_DESC_N]         = N;
            dd[GGML_SJKVARN_DESC_QPOS0]     = std::max(0, N - p.T);
            dd[GGML_SJKVARN_DESC_G]         = G;
            dd[GGML_SJKVARN_DESC_D]         = D;
            dd[GGML_SJKVARN_DESC_RECBYTES]  = (int32_t) rec_bytes;
            dd[GGML_SJKVARN_DESC_BODY_TYPE] = 0;
            dd[GGML_SJKVARN_DESC_SINK_TYPE] = p.f16_sink ? GGML_TYPE_F16 : 0;
            dd[GGML_SJKVARN_DESC_TABLE]     = p.table;
            for (int g = 0; p.table && g < n_groups; ++g) {
                dd[GGML_SJKVARN_DESC_N_ENTRIES + g] = g == n_groups/2 ? n_rec + 5 : g == n_groups/3 ? -1 : (g*7 + s*3 + check) % n_rec;
            }
            for (int t = 0; t < p.T; ++t) {
                int32_t * row = vi.data() + ((size_t) s*p.T + t)*p.topk;
                for (int i = 0; i < p.topk; ++i) {
                    if (p.kind == CLUSTER) { // runs of 16 neighbours, as real prompts have
                        row[i] = i % 16 == 0 ? (int32_t) (rng() % N) : std::min(N - 1, row[i - 1] + 1);
                    } else {
                        row[i] = p.kind == SPREAD && p.topk <= N ? (int32_t) (((int64_t) i*N + rng() % N)/p.topk) : (int32_t) (rng() % N);
                    }
                }
                if (p.kind == MESSY) {
                    const int n_live[] = { p.topk, 0, 1, 31, 33, p.topk - 1, 7, 64 };
                    for (int i = 0; i < p.topk; ++i) {
                        if (i >= n_live[t % 8]) { row[i] = i % 3 == 0 ? -1 : N + (int32_t) (rng() % 100); }
                        else if (i % 5 == 1)    { row[i] = row[i - 1]; }
                    }
                }
            }
        }
        if (check == 2) {
            uint16_t nan = 0x7E00;
            uint8_t * rec = (uint8_t *) vb.data() + (size_t) (n_rec/2)*rec_bytes;
            memcpy(rec + payload + 2*77, &nan, 2);                          // one K channel scale
            memcpy(rec + payload + 4*D + 2*5, &nan, 2);                     // one K token scale
            memcpy(rec + payload + 4*D + 2*G + 2*200, &nan, 2);             // one V channel scale
        }
        if (check == 3) {
            vq[nan_q] = NAN;
        }
        ggml_backend_tensor_set(q,    vq.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k,    vk.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v,    vv.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(idx,  vi.data(), 0, ggml_nbytes(idx));
        ggml_backend_tensor_set(desc, vd.data(), 0, ggml_nbytes(desc));
        ggml_backend_tensor_set(body, vb.data(), 0, ggml_nbytes(body));

        std::vector<uint32_t> res[2] = { std::vector<uint32_t>(vq.size()), std::vector<uint32_t>(vq.size()) };
        for (int on = 0; on < 2; ++on) {
            const uint64_t n0 = ggml_cuda_smqa_prefill_fast_launches();
            for (int i = 0; i < 3; ++i) {
                compute(on);
            }
            ggml_backend_tensor_get(out[on], res[on].data(), 0, ggml_nbytes(out[on]));
            launches[on] += ggml_cuda_smqa_prefill_fast_launches() - n0;
        }
        size_t n_bad = 0, n_live = 0, n_nan = 0, n_live_nan_q = 0;
        double max_err = 0.0;
        for (size_t i = 0; i < res[0].size(); ++i) {
            float a, b;
            memcpy(&a, &res[0][i], 4);
            memcpy(&b, &res[1][i], 4);
            const bool nan = (res[0][i] & 0x7FFFFFFFu) > 0x7F800000u;
            n_nan  += nan;
            n_live += !nan && a != 0.0f;
            n_live_nan_q += i/D == nan_q/D && !nan && a != 0.0f;
            if (res[0][i] != res[1][i]) {
                n_bad++;
                max_err = std::max(max_err, (double) std::fabs(a - b));
            }
        }
        // a NaN key or value scale reaches the output; the head of a NaN query has no weights left
        const bool live = check == 2 ? n_nan > 0 || p.topk < 1000 || n_groups == 0 : n_nan == 0 && n_live > res[0].size()/8;
        const bool pass = n_bad == 0 && live && (check != 3 || n_live_nan_q == 0);
        ok = ok && pass;
        if (!pass || p.n_iters > 0) {
            printf("n_kv=%-6d T=%-4d %-7s %-10s mismatches=%zu/%zu max_abs_err=%g live=%zu nan=%zu %s\n", p.n_kv, p.T, k_pick_names[p.kind],
                    k_check_names[check], n_bad, res[0].size(), max_err, n_live, n_nan, pass ? "OK" : "FAIL");
        }

        // timed runs come before the inputs change, so the next check would catch an output that is no longer computed
        for (int i = 0; check == 0 && i < p.n_iters; ++i) {
            for (int on = 0; on < 2; ++on) {
                const auto t0 = std::chrono::steady_clock::now();
                compute(on);
                ggml_backend_synchronize(backend);
                times[on].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    }

    const bool engaged = launches[0] == 0 && (launches[1] > 0) == p.fast;
    ok = ok && engaged;
    printf("n_kv=%-6d T=%-4d ns=%d topk=%-4d %-7s S=%-3d cap=%-4d %s sink=%s table=%d 4 checks, launches off=%llu on=%llu", p.n_kv, p.T, p.ns, p.topk,
            k_pick_names[p.kind], p.S, p.cap, ggml_type_name(p.type), p.f16_sink ? "f16" : "ring", p.table, (unsigned long long) launches[0], (unsigned long long) launches[1]);
    if (p.n_iters > 0) {
        for (auto & t : times) {
            std::sort(t.begin(), t.end());
        }
        printf(", median graph time off=%.2f ms on=%.2f ms", times[0][p.n_iters/2], times[1][p.n_iters/2]);
    }
    printf(" %s\n", ok ? "OK" : "FAIL");
    fflush(stdout);

    ggml_backend_free(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

int main() {
    if (ggml_backend_cuda_get_device_count() == 0) {
        printf("test-cuda-smqa-prefill: no CUDA device, skipped\n");
        return 77;
    }

    const ggml_type Q8 = GGML_TYPE_Q8_0, F16 = GGML_TYPE_F16;
    std::vector<test_params> cases = {
        // production shapes: 2,048 picks, Q8_0 ring of 9,088 rows, 128 sink rows
        { 266240, 2048, 1, 2048, CLUSTER, 128, 9088, Q8,  false, false, 9, true },
        { 450560, 2048, 1, 2048, CLUSTER, 128, 9088, Q8,  false, false, 9, true },
        { 491520, 2048, 1, 2048, CLUSTER, 128, 9088, Q8,  false, false, 9, true },
        { 491520, 2048, 1, 2048, SPREAD,  128, 9088, Q8,  false, false, 9, true },
        { 491520, 2033, 1, 2048, MESSY,   128, 9088, Q8,  true,  false, 0, true },
        { 491520, 2048, 1, 2048, MESSY,   0,   512,  F16, false, false, 0, true },
        // paths that keep the old kernel: few queries, page table, several streams
        { 20000,  9,    1, 2048, CLUSTER, 128, 1024, Q8,  false, false, 0, false },
        { 20000,  33,   1, 2048, MESSY,   128, 1024, Q8,  true,  false, 0, false },
        { 20000,  255,  1, 2048, SPREAD,  128, 1024, F16, true,  false, 0, false },
        { 20000,  512,  1, 2048, MESSY,   128, 1024, Q8,  true,  true,  0, false },
        { 20000,  300,  2, 2048, MESSY,   128, 1024, F16, false, true,  0, false },
    };
    for (int n_kv : { 300, 1000, 1500, 4864, 8200, 32768, 131071 }) {
        for (int T : { 256, 257, 700 }) {
            const int S = T == 700 ? 0 : 128, cap = n_kv < 4000 ? 256 : 1024;
            cases.push_back({ n_kv, T, 1, 2048, MESSY,   S, cap, T == 257 ? F16 : Q8, S > 0 && n_kv % 8 != 0, false, 0, true });
            cases.push_back({ n_kv, T, 1, 2048, CLUSTER, S, cap, T == 257 ? F16 : Q8, S > 0 && n_kv % 8 == 0, false, 0, true });
        }
    }
    for (int topk : { 1, 7, 8, 31, 32, 33, 65, 1000, 2047, 4096 }) {
        for (pick_kind kind : { SPREAD, CLUSTER, MESSY }) {
            cases.push_back({ 32768, 300, 1, topk, kind, 128, 1024, Q8, false, false, 0, true });
        }
    }

    bool ok = true;
    for (const auto & p : cases) {
        ok = run_case(p) && ok;
    }

    printf("test-cuda-smqa-prefill: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
