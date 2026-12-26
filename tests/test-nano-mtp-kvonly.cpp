// Wide store-only MTP catch-up on Nano B1 (LLAMA_NANO_MTP_KVONLY_MAX):
//  1. sizing rules: only calls without outputs go wide, rungs step down to the memory that is there, kill switches.
//  2. synthetic Nano MTP model, SJ-KVaRN 4/4 and F16 caches: wide catch-up against the <= 16-row chunks, same calls.
//     Draft-0 logits and the full sequence state (K/V, sealed records, indexer keys) after it must match bit for bit.
//  3. a rung that does not fit: measuring it leaves the compute buffers, their sharing and the next results alone.
//  4. compute bytes of the store-only graph at Nano width (n_embd 3072, 16 x 256 heads) and 512K cells.

#include "../src/llama-arch.h"
#include "../src/llama-context.h"
#include "../src/llama-moe-cache.h"
#include "../src/llama-moe-reserve.h"
#include "test-moe-og-nemochonk-fixture.h"

#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <new>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); } else { unsetenv(name); }
#endif
}

static const char * const ENV_MAX = "LLAMA_NANO_MTP_KVONLY_MAX";

// A CPU context has no MoE cache, so the test marks its target as a Nano B1 target with one. Explicit instantiation may name
// private members; the draft context only tests these two fields.
template <typename Tag, typename Tag::type M>
struct private_member {
    friend typename Tag::type get(Tag) { return M; }
};
struct tag_b1_cap  { typedef bool llama_context::* type;                friend type get(tag_b1_cap); };
struct tag_moe     { typedef llama_moe_cache_ptr llama_context::* type; friend type get(tag_moe); };
template struct private_member<tag_b1_cap, &llama_context::nano_b1_cap>;
template struct private_member<tag_moe,    &llama_context::moe_cache>;

struct fake_b1_target {
    llama_context * ctx;
    alignas(16) unsigned char bytes[64] = {};
    explicit fake_b1_target(llama_context * ctx) : ctx(ctx) {
        ctx->*get(tag_b1_cap()) = true;
        (ctx->*get(tag_moe())).reset(reinterpret_cast<llama_moe_cache *>(bytes));
    }
    ~fake_b1_target() {
        ctx->*get(tag_b1_cap()) = false;
        (void) (ctx->*get(tag_moe())).release();
    }
};

static void test_sizing() {
    using namespace llama_moe_reserve;
    set_env("LLAMA_DEFAULTS", nullptr);
    set_env(ENV_MAX, nullptr);
    CHECK(nano_mtp_kvonly_max() == 512, "default 512 rows");
    set_env(ENV_MAX, "0");
    CHECK(nano_mtp_kvonly_max() == 0, "=0 turns it off");
    set_env(ENV_MAX, "16");
    CHECK(nano_mtp_kvonly_max() == 0, "<= 16 rows is the stock cap");
    set_env(ENV_MAX, "256");
    CHECK(nano_mtp_kvonly_max() == 256, "=256");
    set_env(ENV_MAX, nullptr);
    set_env("LLAMA_DEFAULTS", "legacy");
    CHECK(nano_mtp_kvonly_max() == 0, "legacy turns it off");
    set_env("LLAMA_DEFAULTS", nullptr);

    CHECK(nano_mtp_kvonly_fit(512, [](uint32_t)   { return true;     }) == 512, "all fit");
    CHECK(nano_mtp_kvonly_fit(512, [](uint32_t n) { return n <= 200; }) == 128, "steps down to the rung that fits");
    CHECK(nano_mtp_kvonly_fit(512, [](uint32_t n) { return n <= 16;  }) == 0,   "nothing above 16 rows fits");

    const uint32_t norm_cap = nano_norm_cap(524288, true, true);
    CHECK(norm_cap == 16, "nano_norm_cap at 512K");
    for (uint32_t base : { 8u, norm_cap }) {
        CHECK(nano_mtp_kvonly_lead(1024, 1024, base, 512) == 1024 - 2*base, "no outputs: all but the last two stock ubatches go wide");
        CHECK(nano_mtp_kvonly_lead(1024, 1024, base, 0) == 0, "off: stock split");
        for (uint32_t n = 1; n <= 100; ++n) {
            const uint32_t lead = nano_mtp_kvonly_lead(n, n - 1, base, 512);
            CHECK(lead % base == 0 && lead < n && (lead > 0 ? n - lead > base && n - lead <= 2*base : n <= 2*base),
                    "the output rides in the last stock ubatch");
            CHECK(nano_mtp_kvonly_lead(n, 0, base, 512) == 0, "output on the first row: stock split");
        }
        CHECK(nano_mtp_kvonly_lead(41, 10, base, 512) == 0, "output in a leading row: stock split");
    }
    printf("sizing rules: OK\n");
}

struct shape {
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_ctx;
    uint32_t top_k;
};

static llama_model_ptr make_model(nemochonk_fixture_cfg & cfg, const shape & s) {
    cfg.n_ctx = s.n_ctx;
    cfg.n_embd = s.n_embd;
    cfg.n_head = s.n_head;
    cfg.n_expert = 8;
    cfg.indexer_d_head = 128;
    cfg.mxfp4_experts = false;
    gguf_context_ptr gguf(nemochonk_fixture_make_gguf(cfg));
    const auto key = [](llm_kv k) { return llama_arch_kv_name(LLM_ARCH_NEMOCHONK, k); };
    const auto arr = [&](llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(gguf.get(), key(k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    };
    // a third block: the MTP layer (sparse attention + experts)
    gguf_set_val_u32(gguf.get(), key(LLM_KV_BLOCK_COUNT).c_str(), 3);
    gguf_set_val_u32(gguf.get(), key(LLM_KV_NEXTN_PREDICT_LAYERS).c_str(), 1);
    gguf_set_val_u32(gguf.get(), key(LLM_KV_ATTENTION_KEY_LENGTH).c_str(), 256);
    gguf_set_val_u32(gguf.get(), key(LLM_KV_ATTENTION_VALUE_LENGTH).c_str(), 256);
    gguf_set_val_u32(gguf.get(), key(LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), s.top_k);
    arr(LLM_KV_ATTENTION_HEAD_COUNT_KV,    { 0, 1, 1 });
    arr(LLM_KV_FEED_FORWARD_LENGTH,        { cfg.n_ff, 0, 0 });
    arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, { 0, cfg.n_ff, cfg.n_ff });

    ggml_backend_dev_t devs[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices  = devs;
    mp.load_mtp = true;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), nemochonk_fixture_set_tensor_data, &cfg, mp));
    CHECK(model != nullptr, "model");
    return model;
}

static llama_context_params ctx_params(uint32_t n_ctx, uint32_t n_ubatch) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 2048;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    return cp;
}

static void set_sj_kvarn(llama_context_params & cp) {
    // as common/speculative.cpp sets the MTP context: fixed tail
    cp.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.sj_kvarn_bits_k       = 4;
    cp.sj_kvarn_bits_v       = 4;
    cp.sj_kvarn_sink         = 64;
    cp.sj_kvarn_tail         = 128;
    cp.sj_kvarn_tail_max     = 0;
    cp.sj_kvarn_body_type    = GGML_TYPE_F32;
    cp.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
    cp.sj_kvarn_sink_type    = GGML_TYPE_COUNT;
}

struct run_result {
    std::vector<float>                logits;  // of every draft-0 step
    std::vector<std::vector<uint8_t>> states;  // sequence state after every catch-up call and every draft-0 step
    std::vector<std::vector<int64_t>> ubatches; // rows of every ubatch, per call
};

static bool record_rows(ggml_tensor * t, bool ask, void * user) {
    const bool hit = std::strncmp(t->name, "mtp_eh_proj", 11) == 0;
    if (!ask && hit) {
        static_cast<run_result *>(user)->ubatches.back().push_back(t->ne[1]);
    }
    return ask ? hit : true;
}

static run_result run(llama_model * model, llama_context * target, const nemochonk_fixture_cfg & cfg, bool sj, const char * max_rows) {
    set_env(ENV_MAX, max_rows);
    run_result out;
    llama_context_params cp = ctx_params(cfg.n_ctx, 512);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target;
    cp.cb_eval = record_rows;
    cp.cb_eval_user_data = &out;
    if (sj) {
        set_sj_kvarn(cp);
    }
    llama_context_ptr draft;
    fake_b1_target b1(target); // gone before the draft: ~llama_context synchronizes the target
    draft.reset(llama_init_from_model(model, cp));
    CHECK(draft != nullptr, "draft context");
    llama_set_embeddings_nextn(draft.get(), true, /*masked*/ true);
    llama_set_decode_phase(draft.get(), LLAMA_DECODE_PHASE_GENERATION); // back to the writing-sized reserve, as the server does
    llama_set_decode_phase(draft.get(), LLAMA_DECODE_PHASE_AUTOMATIC);

    std::vector<float> h(cfg.n_embd);
    auto decode = [&](uint32_t p0, uint32_t n, bool last_output) {
        llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
        for (uint32_t p = p0; p < p0 + n; ++p) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, (llama_token) ((p*37 + 11) % cfg.n_vocab));
            const llama_pos pos = (llama_pos) p;
            for (uint32_t i = 0; i < cfg.n_embd; ++i) {
                h[i] = std::sin(0.37f*(float) (p % 977) + 0.11f*(float) i) + 0.25f*(float) ((p*31 + i*7) % 13);
            }
            CHECK(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos), "batch row");
            CHECK(llama_batch_ext_set_embd_state(batch.get(), idx, { h.data(), 1, cfg.n_embd }), "hidden row");
            llama_batch_ext_set_output_logits(batch.get(), idx, last_output && p + 1 == p0 + n);
        }
        out.ubatches.emplace_back();
        CHECK(llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    };
    auto state = [&]() {
        std::vector<uint8_t> data(llama_state_seq_get_size(draft.get(), 0));
        CHECK(!data.empty() && llama_state_seq_get_data(draft.get(), data.data(), data.size(), 0) == data.size(), "state");
        return data;
    };
    uint32_t n_past = 0;
    // catch-up rows, then draft step 0, then its row is dropped, as in a round without an accepted token
    for (uint32_t n : { 1024u, 1u, 700u, 40u, 2u, 333u, 17u, 64u, 5u }) {
        if (n > 64) {
            decode(n_past, n, false);
            out.states.push_back(state()); // what a checkpoint after the catch-up saves
            decode(n_past + n, 1, true);
        } else {
            decode(n_past, n + 1, true); // short catch-ups ride with draft step 0
        }
        n_past += n;
        const float * l = llama_get_logits_ith(draft.get(), -1);
        CHECK(l != nullptr, "draft logits");
        out.logits.insert(out.logits.end(), l, l + cfg.n_vocab);
        out.states.push_back(state());
        CHECK(llama_memory_seq_rm(llama_get_memory(draft.get()), 0, (llama_pos) n_past, -1), "drop the draft row");
    }
    set_env(ENV_MAX, nullptr);
    return out;
}

static void test_exact(bool sj, uint32_t top_k) {
    nemochonk_fixture_cfg cfg;
    llama_model_ptr model = make_model(cfg, { 256, 2, 4096, top_k });
    llama_context_ptr target(llama_init_from_model(model.get(), ctx_params(cfg.n_ctx, 512)));
    CHECK(target != nullptr, "target context");

    // rows of the largest ubatch and number of ubatches over all calls
    const auto stats = [](const run_result & r) {
        std::pair<int64_t, size_t> res { 0, 0 };
        for (const auto & call : r.ubatches) {
            res.first = std::max(res.first, *std::max_element(call.begin(), call.end()));
            res.second += call.size();
        }
        return res;
    };
    const run_result base = run(model.get(), target.get(), cfg, sj, "0");
    CHECK(stats(base).first <= 16, "=0 keeps the <= 16-row chunks");
    for (float x : base.logits) {
        CHECK(std::isfinite(x), "finite logits");
    }
    for (const char * rows : { "128", "256", "512", (const char *) nullptr }) {
        const run_result wide = run(model.get(), target.get(), cfg, sj, rows);
        const int64_t want = rows ? atoi(rows) : 512;
        size_t bad_state = 0, bad_last = 0;
        CHECK(base.states.size() == wide.states.size() && base.ubatches.size() == wide.ubatches.size(), "same calls");
        for (size_t i = 0; i < base.states.size(); ++i) {
            bad_state += base.states[i] != wide.states[i];
        }
        for (size_t i = 0; i < base.ubatches.size(); ++i) {
            bad_last += base.ubatches[i].back() != wide.ubatches[i].back();
        }
        const bool same = base.logits.size() == wide.logits.size() &&
                std::memcmp(base.logits.data(), wide.logits.data(), base.logits.size()*sizeof(float)) == 0;
        printf("%s top_k=%u max=%s: ubatches %zu -> %zu, largest %" PRId64 " -> %" PRId64 " rows, draft-0 logits %s, "
               "%zu of %zu states differ, %zu of %zu calls end in another ubatch\n", sj ? "sjkvarn44" : "f16", top_k,
               rows ? rows : "default", stats(base).second, stats(wide).second, stats(base).first, stats(wide).first,
               same ? "identical" : "DIFFER", bad_state, base.states.size(), bad_last, base.ubatches.size());
        CHECK(stats(wide).first == want, "store-only ubatches run wide");
        CHECK(bad_last == 0, "the last ubatch (with the output) keeps the stock rows, <= nano_norm_cap");
        CHECK(same, "draft-0 logits");
        CHECK(bad_state == 0, "sequence states");
    }
}

static void test_rung_too_large() {
    nemochonk_fixture_cfg cfg;
    llama_model_ptr model = make_model(cfg, { 3072, 16, 1024, 8 });
    llama_context_ptr target(llama_init_from_model(model.get(), ctx_params(cfg.n_ctx, 8)));
    llama_context_params cp = ctx_params(cfg.n_ctx, 8);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target.get();
    llama_context_ptr draft(llama_init_from_model(model.get(), cp));
    CHECK(target != nullptr && draft != nullptr, "contexts");
    llama_set_embeddings_nextn(draft.get(), true, true);

    const auto total = [](llama_context * ctx) {
        ggml_backend_sched_t sched = ctx->get_sched();
        size_t sum = 0;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            sum += ggml_backend_sched_get_buffer_size(sched, ggml_backend_sched_get_backend(sched, i));
        }
        return sum;
    };
    const auto step = [&]() {
        std::vector<float> h(cfg.n_embd, 0.5f);
        llama_batch_ext_ptr batch(llama_batch_ext_init(draft.get()));
        const llama_pos pos = 0;
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, 11);
        CHECK(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos), "batch row");
        CHECK(llama_batch_ext_set_embd_state(batch.get(), idx, { h.data(), 1, cfg.n_embd }), "hidden row");
        llama_batch_ext_set_output_logits(batch.get(), idx, true);
        CHECK(llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
        const float * l = llama_get_logits_ith(draft.get(), -1);
        std::vector<float> res(l, l + cfg.n_vocab);
        CHECK(llama_memory_seq_rm(llama_get_memory(draft.get()), 0, 0, -1), "drop the row");
        return res;
    };
    const std::vector<float> before = step();
    const size_t draft_bytes = total(draft.get()), target_bytes = total(target.get());
    size_t sizes[8] = {};
    const auto mctx = llama_get_memory(draft.get())->init_full();
    CHECK(draft->graph_reserve(512, 1, 0, mctx.get(), true, sizes) != nullptr, "measure");
    size_t need = 0;
    for (size_t s : sizes) { need += s; }
    printf("rung too large: 512 rows need %zu bytes, the shared buffer has %zu\n", need, draft_bytes);
    CHECK(need > draft_bytes, "the rung does not fit");
    CHECK(total(draft.get()) == draft_bytes && total(target.get()) == target_bytes, "measuring allocates and frees nothing");
    const std::vector<float> after = step();
    CHECK(total(draft.get()) == draft_bytes && total(target.get()) == target_bytes, "the next decode uses the same buffers");
    CHECK(std::memcmp(before.data(), after.data(), before.size()*sizeof(float)) == 0, "same logits after the measurement");
}

static void test_compute_bytes() {
    size_t at_512[2] = {};
    int k = 0;
    for (uint32_t n_ctx : { 8192u, 524288u }) {
        nemochonk_fixture_cfg cfg;
        cfg.n_expert_used = 4;
        cfg.moe_latent = 768;
        llama_model_ptr model = make_model(cfg, { 3072, 16, n_ctx, 2048 });
        llama_context_params cp = ctx_params(n_ctx, 512);
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        set_sj_kvarn(cp);
        // boot at a small reserve: only the measured sizes below matter
        cp.n_ubatch = 512;
        llama_context_ptr draft(llama_init_from_model(model.get(), cp));
        CHECK(draft != nullptr, "draft context");
        llama_set_embeddings_nextn(draft.get(), true, true);
        const auto mctx = llama_get_memory(draft.get())->init_full();
        const auto bytes = [&](uint32_t rows, uint32_t n_out) {
            size_t sizes[8] = {};
            CHECK(draft->graph_reserve(rows, 1, n_out, mctx.get(), true, sizes) != nullptr, "measure");
            size_t sum = 0;
            for (size_t s : sizes) { sum += s; }
            return sum;
        };
        const size_t full8 = bytes(8, 1);
        const size_t full16 = bytes(16, 1);
        printf("compute bytes at n_ctx %u: with output 8 rows %zu, 16 rows %zu; store-only", n_ctx, full8, full16);
        size_t prev = 0;
        for (uint32_t rows : { 16u, 64u, 128u, 256u, 512u }) {
            const size_t b = bytes(rows, 0);
            printf(" %u: %zu", rows, b);
            CHECK(b > prev && b <= (size_t) rows * 3072 * sizeof(float) * 8, "store-only graph: at most 8 hidden rows per token");
            prev = b;
        }
        printf("\n");
        at_512[k++] = prev;
    }
    CHECK(at_512[0] == at_512[1], "store-only compute bytes do not depend on the context size");
}

int main() {
    llama_backend_init();
    test_sizing();
    test_exact(true, 8);
    test_exact(false, 8);
    test_exact(false, 8192);
    test_rung_too_large();
    test_compute_bytes();
    llama_backend_free();
    printf("OK\n");
    return 0;
}
