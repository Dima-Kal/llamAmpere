// Bit-exact parity of the IQ row kernels (GGML_CUDA_IQ_ROWS for 1 token, GGML_CUDA_IQ_ROW_MULTI for 2 to 8, SM86) with the MMVQ kernel: dense shapes, tail rows and experts.
// Every case runs MMVQ, the v1 row kernels (GGML_CUDA_IQ_ROWS_V2=0) and the v2 row kernels. The hot shapes of Mistral 5 Nano are also timed.
// Arguments: "hot" runs only those shapes.
// The row kernels only run on SM86. On any other GPU both runs use MMVQ, so the test ends as skipped if the 2 to 8 token kernel never ran.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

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

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    GGML_ASSERT(setenv(name, value, 1) == 0);
#endif
}

static int64_t n_launches(ggml_backend_t backend, const char * counter) {
    const auto fusion_count = (int64_t (*)(ggml_backend_t, const char *)) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)), "ggml_backend_cuda_fusion_count");
    GGML_ASSERT(fusion_count);
    return fusion_count(backend, counter);
}

static int n_engaged = 0, n_not_engaged = 0; // cases with 2 to 8 tokens
static int n_v2 = 0, n_v2_missing = 0;       // cases that ran v2, cases that must run it and did not

enum run_mode { MODE_MMVQ, MODE_V1, MODE_V2, N_MODES };

// experts == 0: MUL_MAT, otherwise MUL_MAT_ID where every token uses 10 experts
// routed: every expert has its own activation row, and the last token skips one route (id < 0)
// n_iters: timed runs per kernel
// tiles: GGML_CUDA_IQ_ROWS_V2_TILES, 0 keeps the value of the caller
static bool run_case(ggml_backend_t backend, ggml_type type, int64_t k, int64_t rows, int64_t experts, bool routed = false, int64_t n_tok = 1, int n_iters = 0, int tiles = 0) {
    const int64_t n_act = (routed ? 10 : 1)*n_tok;
    const char *  name  = n_tok > 1 ? "GGML_CUDA_IQ_ROW_MULTI" : "GGML_CUDA_IQ_ROWS";
    std::mt19937 rng((uint32_t) (type*7919 + k*31 + rows + experts + (n_tok - 1)*101));

    // real quantized rows from a small bank, repeated to fill the tensor
    const int64_t n_bank = 64;
    std::vector<float> bank(k*n_bank);
    for (auto & v : bank) {
        v = 0.05f*((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f;
    }
    const auto set_mode = [&](int mode) {
        set_env(name, mode == MODE_MMVQ ? "0" : "1");
        set_env("GGML_CUDA_IQ_ROWS_V2", mode == MODE_V2 ? "1" : "0");
    };
    static const char * env_tiles = getenv("GGML_CUDA_IQ_ROWS_V2_TILES");
    static const std::string default_tiles = env_tiles ? env_tiles : "";
    set_env("GGML_CUDA_IQ_ROWS_V2_TILES", tiles ? std::to_string(tiles).c_str() : default_tiles.c_str());
    const std::vector<float> imatrix(k, 1.0f);
    const size_t row_size = ggml_row_size(type, k);
    std::vector<uint8_t> bank_q(row_size*n_bank);
    ggml_quantize_init(type);
    GGML_ASSERT(ggml_quantize_chunk(type, bank.data(), bank_q.data(), 0, n_bank, k, imatrix.data()) == bank_q.size());

    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(params);
    ggml_context * ctx   = ggml_init(params);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx_w, type, k, rows, experts ? experts : 1);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, k, experts ? n_act/n_tok : n_act, experts ? n_tok : 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, 10, n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    GGML_ASSERT(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> packed(ggml_nbytes(w));
    for (size_t r = 0; r < packed.size()/row_size; ++r) {
        memcpy(packed.data() + r*row_size, bank_q.data() + rng() % n_bank*row_size, row_size);
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    if (experts) {
        std::vector<int32_t> v(10*n_tok);
        for (int64_t i = 0; i < 10*n_tok; ++i) {
            // the first 3 experts are the same for every token
            v[i] = (int32_t) (((i % 10)*7 + 3 + (i % 10 < 3 ? 0 : i/10*5)) % experts);
        }
        if (routed) {
            v[10*(n_tok - 1) + 4] = -1;
        }
        ggml_backend_tensor_set(ids, v.data(), 0, ggml_nbytes(ids));
    }

    ggml_tensor * out = experts ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));

    size_t n_bad[N_MODES] = {}, n_zero = 0, n = ggml_nelements(out);
    int64_t launches[N_MODES] = {}, launches_v2[N_MODES] = {};
    for (int pattern = 0; pattern < 4; ++pattern) {
        std::vector<float> act(k*n_act);
        for (int64_t i = 0; i < k*n_act; ++i) {
            const float v = ((int32_t) (rng() & 0xFFFF) - 32768)/32768.0f;
            act[i] = pattern == 0 ? v : pattern == 1 ? std::ldexp(v, (int) ((i/32) % 9) - 7) : pattern == 2 ? (i & 1 ? -1.0f : 1.0f) : 0.0f; // all zero: signs of zero
        }
        ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));
        std::vector<float> res[N_MODES];
        for (int mode = 0; mode < N_MODES; ++mode) {
            const int64_t n0 = n_launches(backend, "iq_rows_multi"), n0_v2 = n_launches(backend, "iq_rows_v2");
            set_mode(mode);
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            launches[mode]    += n_launches(backend, "iq_rows_multi") - n0;
            launches_v2[mode] += n_launches(backend, "iq_rows_v2") - n0_v2;
            res[mode].resize(n);
            ggml_backend_tensor_get(out, res[mode].data(), 0, ggml_nbytes(out));
        }
        for (size_t i = 0; i < n; ++i) {
            for (int mode = 0; mode < N_MODES; ++mode) {
                n_bad[mode] += memcmp(&res[MODE_MMVQ][i], &res[mode][i], sizeof(float)) != 0 || !std::isfinite(res[mode][i]);
            }
            n_zero += pattern < 3 && res[MODE_MMVQ][i] == 0.0f;
        }
    }

    if (n_tok > 1) {
        (launches[MODE_V1] == 4 && launches[MODE_V2] == 4 ? n_engaged : n_not_engaged)++;
    }
    n_v2 += launches_v2[MODE_V2] > 0;
    // K = 768 with one column per launch is always packed, and types without stored signs always gain
    const bool stored_signs = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S;
    const bool v2_missing = launches_v2[MODE_V2] != 4 && (!stored_signs || (k == 768 && (experts || n_tok == 1)) || tiles > 1);
    n_v2_missing += v2_missing;
    bool ok = n_bad[MODE_MMVQ] + n_bad[MODE_V1] + n_bad[MODE_V2] == 0 && n_zero < n/2 && launches[MODE_MMVQ] == 0 && launches_v2[MODE_MMVQ] + launches_v2[MODE_V1] == 0;
    printf("%-8s k=%-5lld rows=%-6lld experts=%-3lld routed=%d tokens=%lld tiles=%d launches multi=%lld v2=%lld mismatches v1=%zu v2=%zu of %zu %s%s\n", ggml_type_name(type), (long long) k,
            (long long) rows, (long long) experts, (int) routed, (long long) n_tok, tiles, (long long) launches[MODE_V2], (long long) launches_v2[MODE_V2],
            n_bad[MODE_V1], n_bad[MODE_V2], 4*n, ok ? "OK" : "FAIL", v2_missing ? " (v2 did not run)" : "");

    if (n_iters > 0) {
        // the product 32 times in one graph, so the launch, the sync and the q8_1 activation weigh less against the kernel
        // each time with other weights (other experts, or copies of a dense matrix up to 64 MB), so they come from VRAM and not from the L2 cache
        const int n_rep = 32;
        const int n_w   = experts ? 0 : (int) std::min<size_t>(n_rep, (64u << 20)/packed.size()); // copies of a small dense matrix
        ggml_init_params params_rep = { ggml_tensor_overhead()*(n_rep + 1) + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(params_rep);
        std::vector<ggml_tensor *> w_rep(n_rep, w), ids_rep(n_rep, ids);
        for (int i = 0; i < (experts ? n_rep : n_w); ++i) {
            (experts ? ids_rep : w_rep)[i] = ggml_dup_tensor(ctx_in, experts ? ids : w);
        }
        ggml_backend_buffer_t buf_in = nullptr;
        if (experts || n_w > 0) {
            buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
            GGML_ASSERT(buf_in);
            ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        std::vector<int32_t> v(10*n_tok);
        for (int i = 0; i < n_rep; ++i) {
            if (experts) {
                ggml_backend_tensor_get(ids, v.data(), 0, ggml_nbytes(ids));
                for (auto & id : v) {
                    id = id < 0 ? id : (int32_t) ((id + i*11) % experts);
                }
                ggml_backend_tensor_set(ids_rep[i], v.data(), 0, ggml_nbytes(ids));
            } else if (i < n_w) {
                ggml_backend_tensor_set(w_rep[i], packed.data(), 0, packed.size());
            } else if (n_w > 0) {
                w_rep[i] = w_rep[i % n_w];
            }
        }
        ggml_context * ctx_rep = ggml_init(params_rep);
        ggml_cgraph  * g_rep   = ggml_new_graph(ctx_rep);
        for (int i = 0; i < n_rep; ++i) {
            ggml_build_forward_expand(g_rep, experts ? ggml_mul_mat_id(ctx_rep, w, x, ids_rep[i]) : ggml_mul_mat(ctx_rep, w_rep[i], x));
        }
        ggml_gallocr_t alloc_rep = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc_rep, g_rep));
        std::vector<double> times[N_MODES];
        for (int i = 0; i < N_MODES*(n_iters + 1); ++i) {
            const int mode = i % N_MODES;
            const int64_t n0 = n_launches(backend, "iq_rows_multi"), n0_v2 = n_launches(backend, "iq_rows_v2");
            set_mode(mode);
            const auto t0 = std::chrono::steady_clock::now();
            GGML_ASSERT(ggml_backend_graph_compute(backend, g_rep) == GGML_STATUS_SUCCESS);
            if (i >= N_MODES) { // the first run of each kernel is a warm-up
                times[mode].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/n_rep);
            } else if (4*(n_launches(backend, "iq_rows_multi") - n0) != n_rep*launches[mode] || 4*(n_launches(backend, "iq_rows_v2") - n0_v2) != n_rep*launches_v2[mode]) {
                printf("    FAIL: the timed graph does not run the kernel of the single product (mode %d)\n", mode);
                ok = false;
            }
        }
        for (auto & t : times) {
            std::sort(t.begin(), t.end());
        }
        // weight bytes a launch reads: one pass for a dense product, one expert per route (a skipped route reads none)
        const double bytes = (double) row_size*rows*(experts ? 10*n_tok - (routed ? 1 : 0) : 1);
        const double t_off = times[MODE_MMVQ][n_iters/2], t_v1 = times[MODE_V1][n_iters/2], t_v2 = times[MODE_V2][n_iters/2];
        printf("    us per product (upper bound, with launch and activation): MMVQ %.1f, v1 %.1f -> v2 %.1f us (%.2fx), v1 %.0f -> v2 %.0f GB/s\n",
                t_off, t_v1, t_v2, t_v1/t_v2, bytes/t_v1*1e-3, bytes/t_v2*1e-3);
        ggml_gallocr_free(alloc_rep);
        ggml_free(ctx_rep);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
    }
    set_mode(MODE_V2);

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx_w);
    return ok;
}

// the products of Mistral 5 Nano that take the most GPU time in decode (1 token) and in MTP verify (2 tokens)
static bool run_hot_shapes(ggml_backend_t backend) {
    bool ok = true;
    for (int64_t n_tok = 1; n_tok <= 2; ++n_tok) {
        for (ggml_type type : { GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS }) {
            ok = run_case(backend, type,  768, 4096, 64, true, n_tok, 30) && ok;
            ok = run_case(backend, type, 4096,  768, 64, true, n_tok, 30) && ok;
        }
        for (int64_t rows : { 3072, 12288, 262144 }) {
            ok = run_case(backend, GGML_TYPE_IQ3_S, 3072, rows, 0, false, n_tok, 30) && ok;
        }
    }
    return ok;
}

static int finish(ggml_backend_t backend, bool ok) {
    if (n_engaged > 0 && n_not_engaged > 0) {
        printf("test-cuda-iq-rows: %d cases with 2 to 8 tokens did not use the row kernel\n", n_not_engaged);
        ok = false;
    }
    if (n_engaged > 0 && (n_v2 == 0 || n_v2_missing > 0)) {
        printf("test-cuda-iq-rows: v2 ran in %d cases and did not run in %d cases that need it\n", n_v2, n_v2_missing);
        ok = false;
    }

    ggml_backend_free(backend);
    ggml_quantize_free();
    if (ok && n_engaged == 0) {
        printf("test-cuda-iq-rows: the row kernel for 2 to 8 tokens never ran (needs SM86), skipped\n");
        return 77;
    }
    printf("test-cuda-iq-rows: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    // the switch is read at each launch, so both kernels run on the same graph
    set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
    set_env("GGML_CUDA_MMQ_FEW", "0");    // few-row MMQ would take IQ3_S at 5 or more tokens
    set_env("GGML_CUDA_QC4_NW1", "0");    // another summation order, where the row kernel stands back
    set_env("GGML_CUDA_IQ_ROWS", "1");
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !backend; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (strncmp(ggml_backend_dev_name(dev), "CUDA", 4) == 0) {
            backend = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (!backend) {
        printf("test-cuda-iq-rows: no CUDA device, skipped\n");
        return 77;
    }

    bool ok = run_hot_shapes(backend);
    if (argc > 1 && strcmp(argv[1], "hot") == 0) {
        return finish(backend, ok);
    }
    for (ggml_type type : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        ok = run_case(backend, type, 3072, 9216, 0)  && ok;
        ok = run_case(backend, type, 3072, 1541, 0)  && ok; // tail rows inside a warp
        ok = run_case(backend, type, 1536, 3072, 0)  && ok;
        ok = run_case(backend, type, 4096, 3075, 0)  && ok;
        ok = run_case(backend, type,  768, 4096, 16) && ok;
        ok = run_case(backend, type, 4096,  768, 16) && ok;
        ok = run_case(backend, type,  768, 1541, 0)  && ok; // tail rows with 4 rows per warp
        ok = run_case(backend, type,  768, 1541, 16, true) && ok;
        // several groups of rows per CUDA block: tail rows and a skipped route, packed and not
        for (int tiles : { 2, 4 }) {
            ok = run_case(backend, type,  768, 4093, 16, true,  1, 0, tiles) && ok;
            ok = run_case(backend, type,  768, 4093, 16, true,  2, 0, tiles) && ok;
            ok = run_case(backend, type,  768, 1541, 0,  false, 1, 0, tiles) && ok;
            ok = run_case(backend, type,  768, 1541, 0,  false, 2, 0, tiles) && ok;
            ok = run_case(backend, type, 1024, 1541, 16, true,  1, 0, tiles) && ok;
            ok = run_case(backend, type, 4096,  771, 16, true,  1, 0, tiles) && ok;
            ok = run_case(backend, type, 4096,  771, 16, true,  2, 0, tiles) && ok;
            ok = run_case(backend, type, 3072, 1541, 0,  false, 1, 0, tiles) && ok;
            ok = run_case(backend, type, 3072, 1541, 0,  false, 2, 0, tiles) && ok;
            ok = run_case(backend, type, 3072, 1541, 0,  false, 5, 0, tiles) && ok;
        }
        // K > 4096: a lane adds more than one block to each partial sum
        for (int64_t k : { 5120, 8192 }) {
            ok = run_case(backend, type, k, 1541, 0)        && ok;
            ok = run_case(backend, type, k,  771, 16, true) && ok;
        }
    }
    ok = run_case(backend, GGML_TYPE_IQ3_S, 3072, 65536, 0) && ok; // head-sized

    for (ggml_type type : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
        // MUL_MAT_ID goes to MMQ above these widths
        const int64_t max_routed = type == GGML_TYPE_IQ3_S ? 6 : type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS ? 7 : 8;
        for (int64_t n_tok = 2; n_tok <= 8; ++n_tok) {
            const int n_iters = n_tok <= 4 ? 30 : 0;
            ok = run_case(backend, type, 3072, 9216, 0, false, n_tok, n_iters) && ok;
            ok = run_case(backend, type,  768, 1541, 0, false, n_tok) && ok; // tail rows
            ok = run_case(backend, type, 5120,  771, 0, false, n_tok) && ok;
            if (n_tok > max_routed) {
                continue;
            }
            ok = run_case(backend, type,  768, 4096, 16, true,  n_tok, n_iters) && ok;
            ok = run_case(backend, type, 4096,  768, 16, true,  n_tok, n_iters) && ok;
            ok = run_case(backend, type, 3072,  771, 16, true,  n_tok) && ok; // tail rows
            ok = run_case(backend, type,  768, 1541, 16, false, n_tok) && ok; // one activation row for all experts of a token
        }
    }
    for (int64_t n_tok = 2; n_tok <= 4; ++n_tok) {
        ok = run_case(backend, GGML_TYPE_IQ3_S, 3072, 65536, 0, false, n_tok, 30) && ok; // head-sized
    }
    return finish(backend, ok);
}
