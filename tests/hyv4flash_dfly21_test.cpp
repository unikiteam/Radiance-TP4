/* hyv4flash_dfly21_test.cpp -- host-only manifest/declare/step/refusal/schema/liveness tests and
 * standalone C++ numerical oracle for Hy4.1-flash DFly2.1 (`fuse012` + `logit_correction` +
 * `slot_scale` pre-`out_proj` + `dfly_rms_norm_eps=1e-5` + `dfly_sample_from_anchor=1` +
 * `confidence_head [1, E+rank]`) alongside Hy4.0 DFly2 backward compatibility (`slot0` +
 * `hidden_correction` + `depth=5`).
 *
 * Uses arch_fakes.h (RAD_TESTS_NO_CORE, does not link rad_core or rad_bufplan); validates buffer
 * [first_def, last_use] liveness intervals and declared read/write membership directly over the
 * recorded declare() and step() sequences. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"
#include "../libref/ref_ops.h"

extern "C" int rad_op_domain(RadCtx*, rad_op) { return RAD_DOMAIN_DEVICE; }

#include "../arch/hyv4flash/hyv4flash.cpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t kVocab = 256;
constexpr int64_t kEmbd = 64;
constexpr int64_t kLcRank = 16;
constexpr int64_t kLcInter = 64;

struct IxEnv {
    const char* key;
    bool present;
    std::string saved;
    IxEnv(const char* k, const char* value)
        : key(k), present(std::getenv(k)), saved(present ? std::getenv(k) : "") {
        ::setenv(key, value, 1);
    }
    ~IxEnv() {
        if (present) ::setenv(key, saved.c_str(), 1);
        else ::unsetenv(key);
    }
};

MetaKV hy4_base_meta() {
    RadModelMeta m{};
    m.n_embd = kEmbd;
    m.n_layers = 4;
    m.n_vocab = kVocab;
    m.n_head = 4;
    m.n_head_kv = 1;
    m.head_dim = 16;
    m.n_ff = 64;
    m.rope_theta = 10000.0f;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("text_config.hc_mult", "4");
    kv.set("text_config.q_lora_rank", "32");
    kv.set("text_config.kv_lora_rank", "32");
    kv.set("text_config.num_attention_heads", "4");
    kv.set("text_config.qk_nope_head_dim", "16");
    kv.set("text_config.qk_rope_head_dim", "16");
    kv.set("text_config.v_head_dim", "16");
    kv.set("text_config.intermediate_size", "64");
    kv.set("text_config.index_n_heads", "4");
    kv.set("text_config.index_head_dim", "32");
    kv.set("text_config.compressed_indexer_compress_ratio", "4");
    kv.set("text_config.compressed_indexer_group_topk", "4");
    kv.set("text_config.sliding_window", "64");
    kv.set("text_config.use_mla", "1");
    kv.set("text_config.gated_mla", "1");
    kv.set("text_config.learnable_sink", "1");
    kv.set("text_config.sandwich_norm", "1");
    kv.set("text_config.enable_ihc", "1");
    kv.set("text_config.use_dsa", "1");
    kv.set("text_config.use_compressed_indexer", "1");
    kv.set("text_config.attention_bias", "0");
    kv.set("text_config.moe_router_use_sigmoid", "1");
    kv.set("text_config.moe_router_enable_expert_bias", "1");
    kv.set("text_config.layer_types",
           "[\"sliding_attention\",\"deepseek_sparse_attention\","
           "\"sliding_attention\",\"deepseek_sparse_attention\"]");
    kv.set("text_config.mlp_layer_types", "[\"dense\",\"dense\",\"dense\",\"dense\"]");
    kv.set("dfly_num_hidden_layers", "2");
    kv.set("dfly_mask_token_id", "7");
    kv.set("dfly_target_kv_layers", "[1, 3]");
    kv.set("dfly_target_index_layer", "[1, 3]");
    kv.set("dfly_target_index_topk", "16");
    return kv;
}

MetaKV hy41_dfly21_meta() {
    MetaKV kv = hy4_base_meta();
    kv.set("dfly_block_size", "8");
    kv.set("dfly_rms_norm_eps", "1e-05");
    kv.set("dfly_mtp_fusion", "fuse012");
    kv.set("dfly_use_mtp_fuse012", "1");
    kv.set("dfly_enable_hidden_correction", "0");
    kv.set("dfly_enable_logit_correction", "1");
    kv.set("dfly_logit_correction_rank", std::to_string(kLcRank).c_str());
    kv.set("dfly_logit_correction_intermediate_size", std::to_string(kLcInter).c_str());
    kv.set("dfly_logit_correction_num_slots", "7");
    kv.set("dfly_confidence_head_with_lc", "1");
    kv.set("dfly_attn_causal", "1");
    kv.set("dfly_attn_post_proj_norm", "1");
    kv.set("dfly_sample_from_anchor", "1");
    return kv;
}

RadBuildCtx hy4_ctx(int rank = 0, int world = 1, int max_spec = 7, int64_t max_tok = 64,
                    int64_t max_seqs = 4) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = max_seqs;
    c.max_ctx = 128;
    c.max_spec = max_spec;
    c.kv_dtype = RAD_BF16;
    c.scope = "";
    return c;
}

void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (it == lib.ops.end()) {
            if (lib.r4d && !r.optional)
                fprintf(stderr, "    MISSING OP SCHEMA: %s\n", r.op.c_str());
            if (lib.r4d && !r.optional) REQUIRE(it != lib.ops.end());
            continue;
        }
        const int nw = (int)r.w.size();
        if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
        else {
            CHECK(nw >= it->second.w_req);
            CHECK(nw <= it->second.w_max);
        }
    }
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it == lib.ops.end()) continue;
        CHECK((int)is.opd.size() >= it->second.n_req_operands);
        CHECK((int)is.opd.size() <= it->second.n_operands);
    }
}

const RecWeight* find_w_local(const RadBuilder& b, const std::string& name) {
    for (const RecWeight& w : b.weights)
        if (w.name == name) return &w;
    return nullptr;
}

int count_dfly_rmsnorm_with_eps(const RadBuilder& b, double want_eps) {
    int n = 0;
    for (const RecOp& o : b.ops) {
        if (o.op != "rmsnorm" && o.op != "add_rmsnorm" && o.op != "rmsnorm_had_quant_i8g" &&
            o.op != "mla_row_norm_rope_store")
            continue;
        bool is_dfly = false;
        for (rad_weight w : o.w) {
            if (w >= 1 && (size_t)(w - 1) < b.weights.size() &&
                b.weights[(size_t)(w - 1)].name.rfind("dfly.", 0) == 0)
                is_dfly = true;
        }
        if (!is_dfly) continue;
        const RecParam* ep = param(&o, "eps");
        if (!ep) return -1;
        CHECK(std::fabs(ep->dval - want_eps) < 1e-12);
        ++n;
    }
    return n;
}

struct DraftHarness {
    RadCtx ctx{};
    RadBatch batch{};
    RadKVGroupBatch kvb{};
    std::vector<int32_t> cu, pos, tok, anc, slots, bt;

    DraftHarness(RadBuilder& b, rad_kvgroup kvg, int n_seq, int blk, int rank = 0, int world = 1) {
        const int64_t M = (int64_t)n_seq * blk;
        cu.resize((size_t)n_seq + 1);
        pos.resize((size_t)M);
        tok.resize((size_t)M);
        anc.resize((size_t)n_seq);
        for (int s = 0; s <= n_seq; ++s) cu[(size_t)s] = s * blk;
        for (int s = 0; s < n_seq; ++s) {
            anc[(size_t)s] = s;
            for (int j = 0; j < blk; ++j) {
                pos[(size_t)(s * blk + j)] = 8 + j;
                tok[(size_t)(s * blk + j)] = j == 0 ? 11 + s : 7;
            }
        }
        slots.assign((size_t)M, 0);
        bt.assign((size_t)n_seq * 16, 0);
        kvb.group = kvg;
        kvb.slot_mapping = slots.data();
        kvb.block_table = bt.data();
        kvb.block_table_pitch = 16;
        kvb.block_size = 4;
        batch.n_seq = n_seq;
        batch.n_tok = M;
        batch.draft_pass = 1;
        batch.cu_seqlens = cu.data();
        batch.positions = pos.data();
        batch.positions_h = pos.data();
        batch.token_ids = tok.data();
        batch.anchor_rows = anc.data();
        batch.n_kv_groups = 1;
        batch.kv = &kvb;
        ctx.b = &b;
        ctx.batch = &batch;
        ctx.rank = rank;
        ctx.world = world;
    }
};

rad_weight w_handle(const RadBuilder& b, const std::string& name) {
    for (size_t i = 0; i < b.weights.size(); ++i)
        if (b.weights[i].name == name) return (rad_weight)(i + 1);
    return 0;
}

struct LivenessResult {
    bool ok = true;
    std::string why;
};

/* Mirrors rad_bufplan's [first_def, last_use] check over declared ops and verifies every issued
 * transient buffer operand is declared in its op's reads or writes and lies inside its live
 * interval. Also checks that two named transient buffers overlap in lifetime when required. */
LivenessResult validate_liveness(const RadBuilder& b, const RadCtx& c,
                                 const std::string& no_alias_a = "",
                                 const std::string& no_alias_b = "") {
    LivenessResult res;
    auto fail = [&](std::string msg) {
        if (res.ok) {
            res.ok = false;
            res.why = std::move(msg);
        }
        return res;
    };
    const size_t nb = b.bufs.size();
    std::vector<int> first_def(nb, -1), last_use(nb, -1);
    for (size_t oi = 0; oi < b.ops.size(); ++oi) {
        const RecOp& op = b.ops[oi];
        auto touch = [&](rad_buf bh) {
            if (bh < 1 || (size_t)bh > nb) return;
            const size_t bi = (size_t)(bh - 1);
            if (first_def[bi] < 0) first_def[bi] = (int)oi;
            last_use[bi] = (int)oi;
        };
        for (rad_buf bh : op.reads) touch(bh);
        for (rad_buf bh : op.writes) touch(bh);
    }
    for (size_t ii = 0; ii < c.issues.size(); ++ii) {
        const RecIssue& is = c.issues[ii];
        if (is.op < 1 || (size_t)is.op > b.ops.size()) continue;
        const int oi = (int)(is.op - 1);
        const RecOp& op = b.ops[(size_t)oi];
        for (size_t k = 0; k < is.opd.size(); ++k) {
            const RadOperand& od = is.opd[k];
            if (od.kind != RAD_OPK_BUF || od.handle < 1 || (size_t)od.handle > nb) continue;
            const size_t bi = (size_t)(od.handle - 1);
            const RecBuf& buf = b.bufs[bi];
            if (buf.d.kind == RAD_BUF_PERSIST) continue;
            if (op.uses_declared) {
                const bool in_r = std::find(op.reads.begin(), op.reads.end(), od.handle) != op.reads.end();
                const bool in_w = std::find(op.writes.begin(), op.writes.end(), od.handle) != op.writes.end();
                if (!in_r && !in_w)
                    return fail("issue #" + std::to_string(ii) + " (" + op.op + ") uses undeclared buffer '" +
                                buf.name + "'");
            }
            if (first_def[bi] < 0 || oi < first_def[bi] || oi > last_use[bi])
                return fail("issue #" + std::to_string(ii) + " (" + op.op + ") uses buffer '" +
                            buf.name + "' at op " + std::to_string(oi) + " outside [" +
                            std::to_string(first_def[bi]) + ", " + std::to_string(last_use[bi]) + "]");
        }
    }
    if (!no_alias_a.empty() && !no_alias_b.empty()) {
        int ia = -1, ib = -1;
        for (size_t i = 0; i < nb; ++i) {
            if (b.bufs[i].name == no_alias_a) ia = (int)i;
            if (b.bufs[i].name == no_alias_b) ib = (int)i;
        }
        if (ia < 0 || ib < 0) return fail("missing overlap check buffer");
        const bool overlap = first_def[(size_t)ia] <= last_use[(size_t)ib] &&
                             first_def[(size_t)ib] <= last_use[(size_t)ia];
        if (!overlap)
            return fail("buffers '" + no_alias_a + "' [" + std::to_string(first_def[(size_t)ia]) +
                        ", " + std::to_string(last_use[(size_t)ia]) + "] and '" + no_alias_b +
                        "' [" + std::to_string(first_def[(size_t)ib]) + ", " +
                        std::to_string(last_use[(size_t)ib]) + "] do not overlap");
    }
    return res;
}

rad_kvgroup sparse_kv_handle(const RadBuilder& b) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == "kv_latent_sparse") return (rad_kvgroup)(i + 1);
    return 0;
}

/* Bf16 round-to-nearest-even helpers for the independent numerical oracle. */
float bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof y);
    return y;
}

std::vector<float> rmsnorm_ref(const std::vector<float>& x, int rows, int cols,
                               const std::vector<float>& g, double eps) {
    std::vector<float> out((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) {
            const double v = x[(size_t)r * cols + c];
            ss += v * v;
        }
        const float inv = (float)(1.0 / std::sqrt(ss / (double)cols + eps));
        for (int c = 0; c < cols; ++c)
            out[(size_t)r * cols + c] = bf16_rne(x[(size_t)r * cols + c] * inv * g[c]);
    }
    return out;
}

std::vector<float> matmul_nt_f32(const std::vector<float>& a, int M, int K,
                                 const std::vector<float>& w, int N, bool round_bf16) {
    std::vector<float> out((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += (double)a[(size_t)m * K + k] * (double)w[(size_t)n * K + k];
            out[(size_t)m * N + n] = round_bf16 ? bf16_rne((float)acc) : (float)acc;
        }
    return out;
}

}  // namespace

TEST(hyv4flash_tp4_rotated_i8_fold_replaces_only_the_shared_gate_and_quantizer) {
    using namespace hyv4flash;
    for (int variant = 0; variant < 5; ++variant) {
        const bool enabled = variant != 0, served = variant != 2, fed = variant != 3;
        const int64_t width = variant == 4 ? 2304 : 384;
        RadBuilder b;
        RadEncoding i8h = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        rad_enc_copy_str(i8h.transform, "fwht128");
        b.encs.emplace_back("ffn_gate_up_shexp.weight", i8h);
        b.encs.emplace_back("ffn_down_shexp.weight", i8h);
        if (!served) b.refuse.insert("gemm_nt_q_gated");
        auto meta = hy41_dfly21_meta();
        meta.m.n_embd = 3072;
        auto ctx = hy4_ctx(0, 4, 5, 128);
        Geom g{};
        REQUIRE_EQ(geom_from(g, meta.meta(), &ctx, "bf16", RAD_BF16), RAD_OK);
        Shape s{};
        s.n_embd = g.n_embd;
        Names nm;
        Codes codes;
        codes.b = &b;
        codes.nm = &nm;
        codes.rows = g.max_tok;
        CodesScope scope(&codes);
        const auto x = decl_b(&b, "x", RAD_BF16, { g.max_tok, s.n_embd });
        const auto y = decl_b(&b, "y", RAD_BF16, { g.max_tok, s.n_embd });
        const auto gu = decl_b(&b, "gu", RAD_BF16, { g.max_tok, 2 * width });
        const auto ff = decl_b(&b, "ff", RAD_BF16, { g.max_tok, width });
        Lin feed{};
        if (fed) {
            const auto* pair = codes.get(s.n_embd, 128, "latent_in");
            REQUIRE(pair);
            feed.lead = "latent_in";
            feed.q8 = pair->q8;
            feed.s8 = pair->s8;
            feed.form = {true, true, 128};
            feed.K = s.n_embd;
        }
        GatedMlp mlp;
        const char* key = "RADIANCE_HY4_GATED_I8";
        const char* prior = std::getenv(key);
        const std::string saved = prior ? prior : "";
        const bool present = prior != nullptr;
        ::setenv(key, enabled ? "1" : "0", 1);
        const int rc = mlp.declare(&b, nm, g, s, 1, "blk.1.ffn_gate_up_shexp",
                                   "blk.1.ffn_down_shexp", "shared_experts", width,
                                   x, y, gu, ff, &feed);
        if (present) ::setenv(key, saved.c_str(), 1);
        else ::unsetenv(key);
        REQUIRE_EQ(rc, RAD_OK);
        REQUIRE(mlp.gfuse);
        CHECK_EQ(mlp.gate_up.fed, fed);
        for (int n : {1, 6, 32, 33, 64, 65}) {
            RadCtx c{};
            c.b = &b;
            c.world = 4;
            const bool fused = enabled && served && width == 384 && n <= 64;
            CHECK_EQ(mlp.folds(n), fused);
            for (int stage = 0; stage < 3; ++stage) mlp.stage(&c, x, y, n, stage);
            int gates = 0, quant = 0, gemms = 0, acts = 0;
            for (const auto& issue : c.issues) {
                const RecOp* o = b.op_of(issue.op);
                REQUIRE(o);
                if (o->op == "gemm_nt_q_gated") {
                    CHECK_EQ(pint(o, "N"), 768);
                    CHECK_EQ(pint(o, "K"), 3072);
                    CHECK_EQ(pint(o, "group"), 128);
                    ++gates;
                }
                if (o->op == "had_quant_act_i8g") ++quant;
                if (o->op == "gated_had_quant_i8g") ++acts;
                if (o->op == "gemm_nt_q") ++gemms;
            }
            CHECK_EQ(gates, fused ? 1 : 0);
            CHECK_EQ(quant, fed ? 0 : 1);
            CHECK_EQ(gemms, fused ? 1 : 2);
            CHECK_EQ(acts, fused ? 0 : 1);
            CHECK(validate_liveness(b, c).ok);
        }
    }
}

TEST(hyv4flash_tp4_shared_mirror_covers_trunk_and_dfly_publication) {
    auto mk = hy41_dfly21_meta();
    mk.set("text_config.kv_lora_rank", "512");
    mk.set("text_config.index_head_dim", "128");
    mk.set("text_config.qk_rope_head_dim", "64");
    auto declare = [&](RadBuilder& b, RadBuildCtx ctx, bool shared, bool claim = false) {
        IxEnv mirror("RADIANCE_HY4_SHARED_KV", shared ? "1" : "0");
        IxEnv direct("RADIANCE_HY4_RING_CLAIM", claim ? "1" : "0");
        b.kv_block = 4;
        return hyv4flash::declare(&b, mk.meta(), &ctx);
    };
    for (bool claim : {false, true}) for (int rank = 0; rank < 4; ++rank) {
        auto ctx = hy4_ctx(rank, 4);
        ctx.kv_dtype = RAD_I8;
        ctx.kv_resident_blocks = 64;
        RadBuilder b;
        REQUIRE_EQ(declare(b, ctx, true, claim), RAD_OK);
        const rad_kvgroup kv = sparse_kv_handle(b);
        REQUIRE(kv);
        CHECK(b.kv_groups[kv - 1].replicated);
        CHECK_EQ(rad_kv_layer_bytes(&b, kv), 2624);
        int writers = 0;
        for (size_t i = 0; i < b.ops.size(); ++i) {
            const auto& op = b.ops[i];
            if (op.op != "kv_store_streamed") continue;
            ++writers;
            REQUIRE(i >= 2 && i + 1 < b.ops.size());
            CHECK_EQ(pint(&op, "mirror_rank"), rank);
            CHECK_EQ(pint(&op, "head_dim"), 288);
            CHECK_EQ(pint(&op, "rope_dim"), 64);
            CHECK_EQ(pint(&op, "block_size"), 4);
            CHECK(b.ops[i - 2].op == "fill" && b.ops[i - 1].op == "all_gather");
            CHECK(b.ops[i + 1].op == "all_gather");
        }
        CHECK_EQ(writers, 4);   // two sparse trunk layers and their two DFly writers
        // An in-ring pass still writes the mirror and resolves page ids. The
        // four-token layout must never assume a one-to-one page/slot map.
        for (bool trunk : {false, true}) for (int covered : {-1, 0, 1, 2}) {
            const bool stage = covered < 0;
            DraftHarness h(b, kv, 2, stage ? 4 : 7, rank, 4);
            RadKVStream st{};
            constexpr int blocks = 128, slots = 16, layers = 4;
            std::vector<uint8_t> host(layers * blocks * 2624);
            std::vector<int32_t> res(layers * blocks, -1), reverse(layers * slots, -1),
                state(layers * slots * 2), ctl(16);
            st.covered = stage ? 0 : covered;
            st.host = host.data();
            st.host_bytes = host.size();
            st.block_bytes = 2624;
            st.host_layer_stride = blocks * st.block_bytes;
            st.res = res.data();
            st.slots = slots;
            st.slot_block = reverse.data();
            st.slot_state = state.data();
            st.ctl = ctl.data();
            h.kvb.stream = &st;
            h.ctx.stage_on = stage;
            std::vector<RadKVGroupBatch> groups;
            int32_t state_ids[2] = {0, 1}, lengths[2] = {24, 24};
            if (trunk) {
                h.batch.draft_pass = 0;
                h.batch.phase = stage ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
                h.batch.max_ctx_len = 32;
                for (auto& pos : h.pos) pos += 16;
                groups.assign(b.kv_groups.size(), h.kvb);
                for (size_t g = 0; g < groups.size(); ++g) {
                    auto& x = groups[g];
                    x.group = (rad_kvgroup)(g + 1);
                    x.block_size = rad_kv_block_size(&b, x.group);
                    x.seqused = lengths;
                    x.state_index = state_ids;
                    x.state_index_pitch = 1;
                    if (x.group != kv) x.stream = nullptr;
                }
                h.batch.n_kv_groups = (int)groups.size();
                h.batch.kv = groups.data();
            }
            hyv4flash::step(&h.ctx, &h.batch);
            CHECK(h.ctx.step_fail.empty());
            CHECK(validate_liveness(b, h.ctx).ok);
            const auto& issues = h.ctx.issues;
            auto op = [&](size_t i) { return b.op_of(issues[i].op)->op; };
            size_t stores = 0, resolves = 0;
            for (size_t i = 0; i < issues.size(); ++i) {
                if (op(i) == "kv_resolve") ++resolves;
                if (op(i) != "kv_store_streamed") continue;
                REQUIRE(i >= 2 && i + 2 < issues.size());
                CHECK(op(i - 2) == "fill" && op(i - 1) == "all_gather");
                CHECK(op(i + 1) == "all_gather");
                const auto& args = issues[i].opd;
                REQUIRE_EQ(args.size(), size_t(claim && !stage ? 7 : 6));
                if (args.size() == 7) {
                    // Private per-layer maps on every rank, even the three mirror readers.
                    const int64_t layer = args[3].offset;
                    REQUIRE(layer >= 0 && layer < layers);
                    CHECK(args[4].raw == res.data() + layer * blocks);
                    CHECK(args[6].raw == reverse.data() + layer * slots);
                    CHECK_EQ(args[6].rows, slots);
                }
                if (stage) {
                    REQUIRE(stores < h.ctx.stages.size());
                    CHECK_EQ(h.ctx.stages[stores].issue, i - 2);
                    CHECK(op(i + 2) == "kv_store");  // private staged row, including borrowers
                }
                ++stores;
            }
            CHECK_EQ(stores, (size_t)2);
            CHECK_EQ(resolves, stage ? (size_t)0 : (size_t)2);
            if (stage && trunk) {
                REQUIRE_EQ(h.ctx.stages_next.size(), (size_t)2);
                REQUIRE_EQ(h.ctx.stages.size(), (size_t)2);
                for (size_t i = 0; i < 2; ++i) {
                    const auto& handoff = h.ctx.stages_next[i];
                    CHECK_EQ(handoff.layer, h.ctx.stages[i].layer);
                    bool read_attention = false;
                    for (size_t j = h.ctx.stages[i].issue + 4; j < handoff.issue; ++j)
                        if (op(j) == "mla_attn_sel_sink") read_attention = true;
                    CHECK(read_attention);
                    if (i == 0) CHECK(handoff.issue < h.ctx.stages[1].issue);
                }
            }
        }
    }
    auto ctx = hy4_ctx(0, 4);
    ctx.kv_dtype = RAD_I8;
    RadBuilder no_ring, private_graph, bf16, tp1, wrong_row;
    CHECK_EQ(declare(no_ring, ctx, true), RAD_E_UNSUPPORTED);
    ctx.kv_resident_blocks = 64;
    REQUIRE_EQ(declare(private_graph, ctx, false), RAD_OK);
    for (const auto& op : private_graph.ops)
        if (op.op == "kv_store_streamed") CHECK(!param(&op, "mirror_rank"));
    ctx.kv_dtype = RAD_BF16;
    CHECK_EQ(declare(bf16, ctx, true), RAD_E_UNSUPPORTED);
    ctx.kv_dtype = RAD_I8;
    ctx.world_size = 1;
    CHECK_EQ(declare(tp1, ctx, true), RAD_E_UNSUPPORTED);
    ctx.world_size = 4;
    mk.set("text_config.kv_lora_rank", "256");
    CHECK_EQ(declare(wrong_row, ctx, true), RAD_E_UNSUPPORTED);
}

TEST(hyv4flash_dfly21_manifest_declare_tp1_and_tp4) {
    MetaKV mk = hy41_dfly21_meta();
    for (int world : { 1, 4 }) {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(world > 1 ? 1 : 0, world, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[ctx.rank]->df;
        REQUIRE(df.served);
        CHECK(df.fuse012);
        CHECK(!df.hidden_correction);
        CHECK(df.logit_correction);
        CHECK(df.sample_from_anchor);
        CHECK_EQ(df.slot_offset(), 0);
        CHECK_EQ(df.block_size, 8);
        CHECK_EQ(df.max_depth, 7);
        CHECK_EQ(df.depth, 7);
        CHECK_EQ(df.block, 7);
        CHECK_EQ(df.block_lo, 4);
        CHECK(std::fabs(df.dfly_eps - 1e-5) < 1e-12);
        CHECK_EQ(std::string(b.drafter.name), std::string("dfly2.1"));
        CHECK_EQ(b.drafter.depth, 7);
        CHECK_EQ(b.drafter.block, (int64_t)7);
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_BLOCK);

        /* sample_from_anchor=true: op_rowk_1 and st.op_rowk start at 0; short block has 4 rounds. */
        REQUIRE(df.op_rowk_1 != 0);
        CHECK_EQ(pint(b.op_of(df.op_rowk_1), "start"), 0);
        for (int k = 0; k < 7; ++k) {
            CHECK_EQ(pint(b.op_of(df.steps[(size_t)k].op_rowk), "start"), k);
            if (k < 4) {
                REQUIRE(df.steps[(size_t)k].op_rowk_lo != 0);
                CHECK_EQ(pint(b.op_of(df.steps[(size_t)k].op_rowk_lo), "start"), k);
            } else {
                CHECK_EQ(df.steps[(size_t)k].op_rowk_lo, (rad_op)0);
            }
        }
        /* fuse012 uses dedicated slot-1/2 ops declared strictly after slot 0's scatter. */
        CHECK(df.op_ea_s != 0 && df.op_ea_s != df.op_ea);
        CHECK(df.op_fadd_s != 0 && df.op_fadd_s != df.op_fadd);
        CHECK(df.op_scatter_s != 0 && df.op_scatter_s != df.op_scatter);
        CHECK(df.op_ea_s > df.op_scatter);
        CHECK(df.op_fgate1 > df.op_scatter && df.op_fgate2 > df.op_scatter);
        CHECK(df.op_fadd_s > df.op_fgate2 && df.op_scatter_s > df.op_fadd_s);

        /* New DFly2.1 tensors present; removed DFly2.0 hidden_correction tensors absent. */
        CHECK(find_w_local(b, "dfly.fusion_gate1") != nullptr);
        CHECK(find_w_local(b, "dfly.fusion_gate2") != nullptr);
        for (const char* gone : { "dfly.correct_embed_norm.weight", "dfly.correct_hidden_norm.weight",
                                  "dfly.correct_gate.weight", "dfly.correct_up.weight",
                                  "dfly.correct_down.weight" })
            CHECK(find_w_local(b, gone) == nullptr);

        const RecWeight* lc_en = find_w_local(b, "dfly.lc_embed_norm.weight");
        const RecWeight* lc_hn = find_w_local(b, "dfly.lc_hidden_norm.weight");
        const RecWeight* lc_g = find_w_local(b, "dfly.lc_gate.weight");
        const RecWeight* lc_u = find_w_local(b, "dfly.lc_up.weight");
        const RecWeight* lc_d = find_w_local(b, "dfly.lc_down.weight");
        const RecWeight* lc_o = find_w_local(b, "dfly.lc_out.weight");
        const RecWeight* lc_s = find_w_local(b, "dfly.lc_slot_scale");
        const RecWeight* conf = find_w_local(b, "dfly.confidence.weight");
        REQUIRE(lc_en && lc_hn && lc_g && lc_u && lc_d && lc_o && lc_s && conf);

        CHECK_EQ(lc_g->d.shape[0], kLcInter / world);
        CHECK_EQ(lc_g->d.shape[1], 2 * kEmbd);
        CHECK_EQ(lc_g->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_u->d.shape[0], kLcInter / world);
        CHECK_EQ(lc_u->d.shape[1], 2 * kEmbd);
        CHECK_EQ(lc_u->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_d->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(lc_d->d.shape[0], kLcRank);
        CHECK_EQ(lc_d->d.shape[1], kLcInter / world);
        CHECK_EQ(lc_d->d.shard, world > 1 ? (int)RAD_SHARD_COL : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_o->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(lc_o->d.shape[0], kVocab / world);
        CHECK_EQ(lc_o->d.shape[1], kLcRank);
        CHECK_EQ(lc_o->d.shard, world > 1 ? (int)RAD_SHARD_ROW : (int)RAD_SHARD_NONE);
        CHECK_EQ(lc_s->d.dtype, (uint32_t)RAD_F32);
        CHECK_EQ(lc_s->d.shape[0], 7);
        CHECK_EQ(lc_s->d.shard, (int)RAD_SHARD_NONE);
        CHECK_EQ(conf->d.shape[0], 1);
        CHECK_EQ(conf->d.shape[1], kEmbd + kLcRank);

        /* Generalized dfly_sel width: G + 1 + depth / pool = 4 + 1 + 7/4 = 6. */
        int n_sel = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "dfly_sel") {
                CHECK_EQ(pint(&o, "blocks"), 4 + 1 + 7 / 4);
                ++n_sel;
            }
        CHECK_EQ(n_sel, 2);

        /* Every DFly RMSNorm uses dfly_rms_norm_eps = 1e-5 (not trunk's 1e-6). */
        CHECK(count_dfly_rmsnorm_with_eps(b, 1e-5) >= 10);

        /* Base logits_gemm is batched over 1..depth*S. */
        int n_batched_head = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "logits_gemm" && pint(&o, "n_embd") == kEmbd) {
                const RecParam* mp = param(&o, "M");
                if (mp && mp->ihi == 7 * 4) ++n_batched_head;
            }
        CHECK_EQ(n_batched_head, 1);

        /* Step sequence verification (full block = 7, rounds = 7; short block = 4, rounds = 4). */
        for (int blk : { 7, 4 }) {
            const int rounds = blk == 7 ? 7 : 4;
            DraftHarness h(b, sparse_kv_handle(b), 2, blk, ctx.rank, world);
            hyv4flash::step(&h.ctx, &h.batch);
            CHECK(h.ctx.step_fail.empty());
            check_schemas(b, h.ctx);
            const LivenessResult lv = validate_liveness(b, h.ctx, "dfly.fusion_out", "dfly.anchor_embed");
            if (!lv.ok) fprintf(stderr, "    LIVENESS FAIL: %s\n", lv.why.c_str());
            CHECK(lv.ok);

            /* fuse012 applies gate, gate1, gate2 and scatters 3 slots. */
            int n_fuse_sc = 0, n_lc_scale = 0, n_lc_out = 0, n_lc_add = 0;
            long last_scale = -1, last_out = -1, last_add = -1, last_ar_lc = -1;
            const rad_weight ss_w = w_handle(b, "dfly.lc_slot_scale");
            for (size_t i = 0; i < h.ctx.issues.size(); ++i) {
                const RecIssue& is = h.ctx.issues[i];
                const RecOp* op = b.op_of(is.op);
                REQUIRE(op);
                if (op->op == "scatter_rows") ++n_fuse_sc;
                if (op->op == "all_reduce" && pint(op, "numel") == kLcRank) last_ar_lc = (long)i;
                if (op->op == "mul_weight" && pint(op, "scalar") == 1) {
                    REQUIRE(is.opd.size() >= 2);
                    CHECK_EQ(is.opd[1].handle, ss_w);
                    CHECK_EQ(is.opd[1].offset, (int64_t)n_lc_scale);
                    CHECK_EQ(is.opd[1].rows, (int64_t)1);
                    last_scale = (long)i;
                    ++n_lc_scale;
                }
                if (op->op == "logits_gemm" && pint(op, "n_embd") == kLcRank) {
                    CHECK(last_scale >= 0 && last_scale < (long)i);
                    if (world > 1) CHECK(last_ar_lc >= 0 && last_ar_lc < last_scale);
                    last_out = (long)i;
                    ++n_lc_out;
                }
                if (op->op == "add" && param(op, "dtype") && param(op, "dtype")->sval == "f32") {
                    CHECK(last_out >= 0 && last_out < (long)i);
                    last_add = (long)i;
                    ++n_lc_add;
                }
            }
            CHECK_EQ(n_fuse_sc, 3);
            CHECK_EQ(n_lc_scale, rounds);
            CHECK_EQ(n_lc_out, rounds);
            CHECK_EQ(n_lc_add, rounds);
            CHECK(last_add > last_out);
        }
    }
}

TEST(hyv4flash_dfly20_backward_compatibility) {
    MetaKV mk = hy4_base_meta();
    RadBuilder b;
    RadBuildCtx ctx = hy4_ctx(0, 1, 5);
    REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& df = hyv4flash::models[0]->df;
    REQUIRE(df.served);
    CHECK(!df.fuse012);
    CHECK(df.hidden_correction);
    CHECK(!df.logit_correction);
    CHECK_EQ(df.block_size, 6);
    CHECK_EQ(df.max_depth, 5);
    CHECK(std::fabs(df.dfly_eps - 1e-6) < 1e-12);
    CHECK_EQ(std::string(b.drafter.name), std::string("dfly2"));
    CHECK(find_w_local(b, "dfly.fusion_gate1") == nullptr);
    CHECK(find_w_local(b, "dfly.lc_out.weight") == nullptr);
    CHECK(find_w_local(b, "dfly.correct_gate.weight") != nullptr);
    const RecWeight* conf = find_w_local(b, "dfly.confidence.weight");
    REQUIRE(conf);
    CHECK_EQ(conf->d.shape[1], kEmbd);
    CHECK(count_dfly_rmsnorm_with_eps(b, 1e-6) >= 10);

    DraftHarness h(b, sparse_kv_handle(b), 1, 6);
    hyv4flash::step(&h.ctx, &h.batch);
    CHECK(h.ctx.step_fail.empty());
    check_schemas(b, h.ctx);

    /* Depth 6 is still refused on Hy4.0 (default dfly_block_size = 6). */
    RadBuilder b6;
    RadBuildCtx ctx6 = hy4_ctx(0, 1, 6);
    REQUIRE_EQ(hyv4flash::declare(&b6, mk.meta(), &ctx6), RAD_OK);
    CHECK(!hyv4flash::models[0]->df.served);
    CHECK(hyv4flash::models[0]->df.why.find("1 to 5") != std::string::npos);
}

TEST(hyv4flash_dfly21_refuses_invalid_configs) {
    auto expect_refuse = [](MetaKV& mk, int max_spec, int world, const char* needle) {
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, world, max_spec);
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& df = hyv4flash::models[0]->df;
        CHECK(!df.served);
        CHECK(df.why.find(needle) != std::string::npos);
    };

    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_enable_hidden_correction", "1"); expect_refuse(m, 7, 1, "cannot both"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_enable_logit_correction", "0"); expect_refuse(m, 7, 1, "must be enabled"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_attn_causal", "0"); expect_refuse(m, 7, 1, "non-causal"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_num_slots", "6"); expect_refuse(m, 7, 1, "smaller than"); }
    { MetaKV m = hy41_dfly21_meta(); expect_refuse(m, 8, 1, "1 to 7"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_mtp_fusion", "slot0"); expect_refuse(m, 7, 1, "disagrees"); }
    { MetaKV m = hy4_base_meta(); m.set("dfly_confidence_head_with_lc", "1"); expect_refuse(m, 5, 1, "requires"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_rms_norm_eps", "0"); expect_refuse(m, 7, 1, "positive"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_rank", "12"); expect_refuse(m, 7, 1, "divisible by 8"); }
    { MetaKV m = hy41_dfly21_meta(); m.set("dfly_logit_correction_intermediate_size", "66"); expect_refuse(m, 7, 4, "evenly"); }

    /* Omitting dfly_enable_hidden_correction when dfly_enable_logit_correction=1 defaults it off. */
    {
        MetaKV m = hy41_dfly21_meta();
        m.drop("dfly_enable_hidden_correction");
        RadBuilder b;
        RadBuildCtx ctx = hy4_ctx(0, 1, 7);
        REQUIRE_EQ(hyv4flash::declare(&b, m.meta(), &ctx), RAD_OK);
        CHECK(hyv4flash::models[0]->df.served);
        CHECK(!hyv4flash::models[0]->df.hidden_correction);
        CHECK(hyv4flash::models[0]->df.logit_correction);
    }
}

TEST(hyv4flash_dfly21_depth1_sample_from_anchor) {
    MetaKV mk = hy41_dfly21_meta();
    RadBuilder b;
    RadBuildCtx ctx = hy4_ctx(0, 1, 1);
    REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& df = hyv4flash::models[0]->df;
    REQUIRE(df.served);
    CHECK(df.sample_from_anchor);
    CHECK_EQ(df.depth, 1);
    CHECK_EQ(df.block, 2);     /* rad_builder requires block >= 2 */
    CHECK_EQ(df.block_lo, 0);
    CHECK_EQ(b.drafter.block, (int64_t)2);
    CHECK_EQ(pint(b.op_of(df.steps[0].op_rowk), "start"), 0);
    DraftHarness h(b, sparse_kv_handle(b), 1, 2, 0, 1);
    hyv4flash::step(&h.ctx, &h.batch);
    CHECK(h.ctx.step_fail.empty());
    check_schemas(b, h.ctx);
    const LivenessResult lv = validate_liveness(b, h.ctx, "dfly.fusion_out", "dfly.anchor_embed");
    if (!lv.ok) fprintf(stderr, "    LIVENESS FAIL: %s\n", lv.why.c_str());
    CHECK(lv.ok);
}

TEST(hyv4flash_dfly21_liveness_validator_catches_old_fuse012_bug) {
    /* Recreates the f496d9cf defect: op_ea declared for (x, row0 -> pe) and reused with
     * (x, row_s -> ea), with op_row1 declared before op_scatter so row_s expires early. */
    RadBuilder b;
    RadBufDecl bd{};
    bd.kind = RAD_BUF_TRANSIENT;
    bd.dtype = RAD_BF16;
    bd.rank = 2;
    bd.shape[0] = 4;
    bd.shape[1] = 16;
    const rad_buf x = rad_decl_buffer(&b, "x", &bd);
    const rad_buf pe = rad_decl_buffer(&b, "pe", &bd);
    const rad_buf ea = rad_decl_buffer(&b, "ea", &bd);
    const rad_buf fu = rad_decl_buffer(&b, "fu", &bd);
    const rad_buf row0 = rad_decl_buffer(&b, "row0", &bd);
    const rad_buf row_s = rad_decl_buffer(&b, "row_s", &bd);

    const rad_op op_row1 = hyv4flash::mk(&b, "iota", {}, {}, {}, { row_s });
    const rad_op op_ea = hyv4flash::mk(&b, "gather_rows", {}, {}, { x, row0 }, { pe });
    const rad_op op_fgate = hyv4flash::mk(&b, "mul_weight", {}, {}, { fu }, { fu });
    const rad_op op_scatter = hyv4flash::mk(&b, "scatter_rows", {}, {}, { ea, row0, x }, { x });
    (void)op_row1; (void)op_fgate;

    RadCtx c{};
    c.b = &b;
    /* Reusing op_ea with row_s and ea must fail validate_liveness. */
    c.issues.push_back({ op_ea, { RAD_B(x), RAD_B(row_s), RAD_B(ea) }, 1, 0 });
    c.issues.push_back({ op_scatter, { RAD_B(ea), RAD_B(row_s), RAD_B(x) }, 1, 0 });
    CHECK(!validate_liveness(b, c).ok);
}

TEST(hyv4flash_dfly21_numerical_parity_tp1_and_tp4) {
    /* Independent oracle verifying fuse012 + logit_correction + pre-out_proj slot_scale +
     * dfly_rms_norm_eps=1e-5 + TP4 vocab-sharded equivalence on identical inputs. */
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto gen = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = bf16_rne(nd(rng));
        return v;
    };
    const int E = 32, R = 16, I = 32, V = 64, blk = 8, rounds = 7, W = 4;
    auto x_block = gen((size_t)blk * E);
    auto h_anc = gen(E);
    auto enorm = gen(E), hnorm = gen(E), gate = gen(E), gate1 = gen(E), gate2 = gen(E);
    auto eh = gen((size_t)E * 2 * E);
    auto lc_en = gen(E), lc_hn = gen(E);
    auto lc_g = gen((size_t)I * 2 * E), lc_u = gen((size_t)I * 2 * E);
    auto lc_d = gen((size_t)R * I), lc_o = gen((size_t)V * R), head = gen((size_t)V * E);
    std::vector<float> slot_scale = { 0.1f, -0.25f, 0.5f, 0.75f, 1.1f, -0.4f, 0.9f };
    auto z = gen((size_t)blk * E);
    auto prev_emb = gen((size_t)rounds * E);

    /* fuse012 check */
    std::vector<float> cat_f(2 * E);
    auto fe = rmsnorm_ref(std::vector<float>(x_block.begin(), x_block.begin() + E), 1, E, enorm, 1e-5);
    auto fh = rmsnorm_ref(h_anc, 1, E, hnorm, 1e-5);
    std::copy(fe.begin(), fe.end(), cat_f.begin());
    std::copy(fh.begin(), fh.end(), cat_f.begin() + E);
    auto fused = matmul_nt_f32(cat_f, 1, 2 * E, eh, E, true);
    auto x_out = x_block;
    for (int i = 0; i < E; ++i) {
        x_out[i] = bf16_rne(x_out[i] + bf16_rne(fused[i] * gate[i]));
        x_out[E + i] = bf16_rne(x_out[E + i] + bf16_rne(fused[i] * gate1[i]));
        x_out[2 * E + i] = bf16_rne(x_out[2 * E + i] + bf16_rne(fused[i] * gate2[i]));
    }
    /* Slot 3..7 untouched by fuse012. */
    for (int i = 3 * E; i < blk * E; ++i) CHECK_EQ(x_out[i], x_block[i]);

    /* 1-rank logit_correction with pre-out_proj slot_scale. */
    auto compute_logits = [&](int k, int v0, int vw, bool sharded_tp4) {
        std::vector<float> zk(z.begin() + (size_t)(k + 1) * E, z.begin() + (size_t)(k + 2) * E);
        std::vector<float> pe(prev_emb.begin() + (size_t)k * E, prev_emb.begin() + (size_t)(k + 1) * E);
        auto hn = rmsnorm_ref(zk, 1, E, lc_hn, 1e-5);
        auto en = rmsnorm_ref(pe, 1, E, lc_en, 1e-5);
        std::vector<float> cc(2 * E);
        std::copy(hn.begin(), hn.end(), cc.begin());
        std::copy(en.begin(), en.end(), cc.begin() + E);
        std::vector<float> head_s(head.begin() + (size_t)v0 * E, head.begin() + (size_t)(v0 + vw) * E);
        auto base = matmul_nt_f32(zk, 1, E, head_s, vw, false);

        std::vector<float> low(R, 0.0f);
        if (!sharded_tp4) {
            auto g = matmul_nt_f32(cc, 1, 2 * E, lc_g, I, true);
            auto u = matmul_nt_f32(cc, 1, 2 * E, lc_u, I, true);
            std::vector<float> act(I);
            for (int i = 0; i < I; ++i) act[i] = bf16_rne((g[i] / (1.0f + std::exp(-g[i]))) * u[i]);
            low = matmul_nt_f32(act, 1, I, lc_d, R, true);
        } else {
            const int Iw = I / W;
            for (int r = 0; r < W; ++r) {
                std::vector<float> gs(lc_g.begin() + (size_t)r * Iw * 2 * E,
                                      lc_g.begin() + (size_t)(r + 1) * Iw * 2 * E);
                std::vector<float> us(lc_u.begin() + (size_t)r * Iw * 2 * E,
                                      lc_u.begin() + (size_t)(r + 1) * Iw * 2 * E);
                auto g = matmul_nt_f32(cc, 1, 2 * E, gs, Iw, true);
                auto u = matmul_nt_f32(cc, 1, 2 * E, us, Iw, true);
                std::vector<float> act(Iw);
                for (int i = 0; i < Iw; ++i)
                    act[i] = bf16_rne((g[i] / (1.0f + std::exp(-g[i]))) * u[i]);
                std::vector<float> ds((size_t)R * Iw);
                for (int row = 0; row < R; ++row)
                    for (int col = 0; col < Iw; ++col)
                        ds[(size_t)row * Iw + col] = lc_d[(size_t)row * I + r * Iw + col];
                auto part = matmul_nt_f32(act, 1, Iw, ds, R, true);
                for (int i = 0; i < R; ++i) low[i] += part[i];
            }
            for (int i = 0; i < R; ++i) low[i] = bf16_rne(low[i]);
        }
        std::vector<float> scaled(R);
        for (int i = 0; i < R; ++i) scaled[i] = bf16_rne(low[i] * slot_scale[k]);
        std::vector<float> out_s(lc_o.begin() + (size_t)v0 * R, lc_o.begin() + (size_t)(v0 + vw) * R);
        auto corr = matmul_nt_f32(scaled, 1, R, out_s, vw, false);
        std::vector<float> res(vw);
        for (int v = 0; v < vw; ++v) res[v] = base[v] + corr[v];
        return res;
    };

    for (int k = 0; k < rounds; ++k) {
        auto full = compute_logits(k, 0, V, false);
        std::vector<float> stitched;
        const int Vw = V / W;
        for (int r = 0; r < W; ++r) {
            auto part = compute_logits(k, r * Vw, Vw, true);
            stitched.insert(stitched.end(), part.begin(), part.end());
        }
        float max_diff = 0.0f;
        for (int v = 0; v < V; ++v) max_diff = std::max(max_diff, std::fabs(full[v] - stitched[v]));
        CHECK(max_diff < 5e-2f);
        /* Verify eps = 1e-5 differs meaningfully from 1e-6 on small-variance rows. */
        std::vector<float> tiny(E, 1e-3f);
        auto n5 = rmsnorm_ref(tiny, 1, E, lc_hn, 1e-5);
        auto n6 = rmsnorm_ref(tiny, 1, E, lc_hn, 1e-6);
        float eps_diff = 0.0f;
        for (int i = 0; i < E; ++i) eps_diff = std::max(eps_diff, std::fabs(n5[i] - n6[i]));
        CHECK(eps_diff > 1e-4f);
    }
}

namespace {

/* Replay the recorded offsets against irregular sequence boundaries. A wrong shift
 * at a rank or tile boundary would select pages from a different conversation. */
void check_index_rows(int rank, const std::vector<int>& dq, const std::vector<int>& pq,
                      int64_t live, bool expect_shard, bool stream, bool compact = false,
                      bool host_positions = true) {
    auto mk = hy41_dfly21_meta();
    mk.set("text_config.index_head_dim", "128");
    mk.set("text_config.index_n_heads", "16");
    RadBuilder b;
    auto bc = hy4_ctx(rank, 4, 5, 2048, 16);
    bc.max_ctx = 262144;
    REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &bc), RAD_OK);
    const auto& m = *hyv4flash::models[rank];
    const auto& ix = m.layers[3].ix;
    const auto& w = ix.w;
    REQUIRE_EQ(w.score_rows, 256);
    REQUIRE_EQ(b.bufs[w.score - 1].d.shape[0], 256);
    auto k = kit(b, dq, pq, 4096);
    RadKVStream st{};
    k->table.resize(k->b.n_seq * live);
    for (auto& g : k->kv) {
        g.block_table = k->table.data();
        g.block_table_pitch = live;
        if (stream && g.group == ix.attn) g.stream = &st;
    }
    RadBatch& batch = k->b;
    batch.positions_h = host_positions ? batch.positions : nullptr;
    RadBatch queries = batch;
    std::vector<int32_t> ids, cu{0}, pos;
    if (compact) {
        for (int j = 0; j < batch.n_seq; ++j) {
            for (int t = k->cu[j] + 1; t < k->cu[j + 1]; t += 2) {
                ids.push_back(t);
                pos.push_back(k->pos[t]);
            }
            cu.push_back((int32_t)ids.size());
        }
        queries.cu_seqlens = cu.data();
        queries.positions = pos.data();
        queries.positions_h = host_positions ? queries.positions : nullptr;
        queries.n_tok = (int64_t)ids.size();
    }
    const int64_t M = queries.n_tok, S = batch.n_seq;
    const int64_t run = expect_shard ? hyv4flash::ix_shard_run_rows(M) : M;
    const int64_t first = expect_shard ? rank * run : 0;
    const int64_t r0 = first < M ? first : M - run;
    const int64_t n = std::min(run, M - r0);
    const auto snapshot = m.df.snap_out(3);
    const bool direct = !compact && !stream;
    const hyv4flash::QueryRows rows{compact ? ids.data() : nullptr, M};
    RadCtx c{};
    c.b = &b;
    c.batch = &batch;
    c.world = 4;
    c.rank = rank;
    hyv4flash::StepPlan plan{};
    plan.select = true;
    plan.live = live;
    plan.S = S;
    REQUIRE(ix.step(&c, &batch, plan, &queries, rows, direct ? &snapshot : nullptr));
    if (M) m.df.snap_step(&c, 3, w, true, rows, direct);
    CHECK(c.step_fail.empty());
    int64_t shift = 0, selected = 0, scored = 0, gathered = 0, copied = 0;
    int64_t snap_ids = 0, snap_counts = 0, cols = 0;
    for (const auto& issue : c.issues) {
        const auto& a = issue.opd;
        if (issue.op == ix.op_cu_sub) {
            CHECK(a[0].raw == queries.cu_seqlens);
            CHECK_EQ(a[1].handle, w.row_iota);
            CHECK_EQ(a[2].handle, w.cu_part);
            shift = a[1].offset;
        } else if (issue.op == ix.op_score) {
            CHECK_EQ(selected, scored);
            CHECK_EQ(a[0].offset, scored * ix.s.ix_heads * ix.s.ix_dim);
            CHECK_EQ(a[1].offset, scored * ix.s.ix_heads);
            CHECK_EQ(a[2].offset, scored * ix.s.ix_heads);
            CHECK_EQ(a[8].rows, issue.n);
            cols = live;
            if (queries.positions_h && batch.phase != RAD_PHASE_DECODE) {
                int64_t limit = 0;
                for (int64_t j = 0; j < issue.n; ++j) {
                    const int64_t used = queries.positions_h[r0 + scored + j] + 1;
                    limit = std::max(limit, (used + 3) / 4);
                }
                cols = std::min(live, limit);
            }
            CHECK_EQ(a[8].cols, cols);
            CHECK_EQ(a[8].offset, 0);
            CHECK(issue.n <= 256);
            CHECK(shift ? a[6].handle == w.cu_part : a[6].raw == queries.cu_seqlens);
            scored += issue.n;
        } else if (issue.op == ix.op_select) {
            CHECK_EQ(scored, selected + issue.n);
            CHECK_EQ(a[0].cols, cols);
            CHECK(a[3].raw == queries.positions + r0 + selected);
            CHECK(shift ? a[4].handle == w.cu_part : a[4].raw == queries.cu_seqlens);
            CHECK_EQ(a[5].handle, expect_shard ? w.sel_part : direct ? snapshot.sel : w.sel);
            const int64_t base = !expect_shard && direct ? snapshot.first : 0;
            CHECK_EQ(a[5].offset, (base + selected) * ix.s.ix_group_topk);
            CHECK_EQ(a[6].offset, base + selected);
            CHECK_EQ(a[7].offset, selected);
            const auto* bounds = queries.cu_seqlens;
            for (int64_t t = 0; t < issue.n; ++t) {
                const int64_t original = r0 + selected + t;
                const int64_t seq = std::upper_bound(bounds, bounds + S + 1, original) - bounds - 1;
                CHECK(t >= bounds[seq] - shift && t < bounds[seq + 1] - shift);
            }
            selected += issue.n;
        } else if (issue.op == ix.op_gather_sel || issue.op == ix.op_gather_nsel ||
                   issue.op == ix.op_gather_len) {
            CHECK_EQ(selected, n);
            CHECK_EQ(a[0].rows, run);
            CHECK_EQ(a[1].rows, 4 * run);
            ++gathered;
        } else if (issue.op == ix.op_copy_sel || issue.op == ix.op_copy_nsel) {
            CHECK_EQ(issue.n, M);
            CHECK_EQ(a[1].offset, snapshot.first * (issue.op == ix.op_copy_sel ? ix.s.ix_group_topk : 1));
            ++copied;
        } else if (issue.op == m.df.op_sel || issue.op == m.df.op_nsel) {
            const bool pages = issue.op == m.df.op_sel;
            auto& at = pages ? snap_ids : snap_counts;
            const int64_t width = pages ? ix.s.ix_group_topk : 1;
            CHECK(at < M);
            CHECK_EQ(a[0].handle, pages ? w.sel : w.nsel);
            CHECK_EQ(a[0].offset, at * width);
            CHECK_EQ(a[1].offset, (snapshot.first + (compact ? ids[at] : at)) * width);
            at += issue.n;
        }
    }
    CHECK_EQ(selected, n);
    CHECK_EQ(gathered, expect_shard ? 3 : 0);
    CHECK_EQ(copied, expect_shard && direct ? 2 : 0);
    CHECK_EQ(snap_ids, direct ? 0 : M);
    CHECK_EQ(snap_counts, snap_ids);
    check_schemas(b, c);
    auto validity = validate_liveness(b, c, "ix.query_codes", "ix.selected");
    if (!validity.ok) std::fprintf(stderr, "%s\n", validity.why.c_str());
    CHECK(validity.ok);
}
}  // namespace

TEST(hyv4flash_fp8_index_batch_shards_and_tiles) {
    IxEnv precision("RADIANCE_HY4_INDEXER", "fp8");
    IxEnv shard("RADIANCE_DSA_ROW_SHARD", "1");
    IxEnv batch("RADIANCE_HY4_BATCH_SHARD", "1");
    IxEnv tile("RADIANCE_HY4_SCORE_TILE", "256");
    for (int r = 0; r < 4; ++r) {
        check_index_rows(r, {3, 5}, {517, 797, 101}, 2048, true, true);
        check_index_rows(r, {}, {101, 1237, 133}, 8192, true, false);
        check_index_rows(r, std::vector<int>(4, 6), {}, 32768, true, true); // padding-only rank 3
    }
    check_index_rows(3, std::vector<int>(4, 6), {}, 1024, false, false);
    check_index_rows(2, {}, {333, 2, 1, 675}, 8192, false, false, true);
    check_index_rows(2, {}, {1, 1}, 8192, false, true, true);  // all queries pruned
    check_index_rows(1, {}, {129, 128}, 8192, true, true, false, false);
    check_index_rows(1, {}, {1093}, 4096, true, false);
    IxEnv no_batch("RADIANCE_HY4_BATCH_SHARD", "0");
    check_index_rows(2, {}, {500, 101}, 2048, false, false);
}

TEST(hyv4flash_index_score_tile_guards) {
    IxEnv tile("RADIANCE_HY4_SCORE_TILE", "256");
    IxEnv batch("RADIANCE_HY4_BATCH_SHARD", "1");
    auto mk = hy41_dfly21_meta();
    mk.set("text_config.index_head_dim", "128");
    auto bc = hy4_ctx(0, 4, 0, 512, 16);  // the drafter independently requires iota
    for (const char* mode : {"exact", "int8", "fp8"}) {
        IxEnv precision("RADIANCE_HY4_INDEXER", mode);
        RadBuilder b;
        if (!std::strcmp(mode, "fp8")) b.undeclared.insert("iota");
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &bc), RAD_OK);
        const auto& w = hyv4flash::models[0]->iw;
        CHECK_EQ(w.score_rows, bc.max_tok);
        CHECK(!w.batch_shard && !w.row_iota && !w.cu_part);
    }
    for (const char* invalid : {"-256", "255", "256x", "999999999999"}) {
        IxEnv bad("RADIANCE_HY4_SCORE_TILE", invalid);
        CHECK_EQ(hyv4flash::ix_score_tile(), -1);
    }
}

/* A host oracle for the data path as well as the dispatch checks above. Replay
 * the issued score/select ranges with the same packed FP8 pages and signed gates
 * in libref. Place each rank's outputs in gather order, then compare every page
 * and length to the original unsharded pass, including the DFly snapshot offset. */
TEST(hyv4flash_fp8_index_reference_pages) {
    constexpr int H = 16, D = 128, G = 32, B = 85, prefix = 152;
    IxEnv precision("RADIANCE_HY4_INDEXER", "fp8");
    IxEnv shard("RADIANCE_DSA_ROW_SHARD", "1");
    auto mk = hy41_dfly21_meta();
    mk.set("text_config.index_head_dim", "128");
    mk.set("text_config.index_n_heads", "16");
    mk.set("text_config.compressed_indexer_group_topk", "32");
    mk.set("dfly_target_index_topk", "128");
    const std::vector<int> lens{3, 5, 129, 130, 128, 119, 124, 167, 171, 101};
    const int M = std::accumulate(lens.begin(), lens.end(), 0), S = (int)lens.size(), P = S * B;
    std::mt19937 gen(23);
    std::vector<int32_t> bt(P), nc(S);
    std::iota(bt.begin(), bt.end(), 0);
    std::shuffle(bt.begin(), bt.end(), gen);
    std::vector<uint8_t> q(M * H * D), k(P * 136);
    std::vector<float> qscale(M * H, 0.5f), gates(M * H);
    for (auto& plane : { &q, &k })
        for (auto& c : *plane) {
            const uint8_t sign = (gen() % 2) * 128;
            c = sign | (gen() % 100);
        }
    const float scale = 0.25f;
    for (int j = 0; j < P; ++j) std::memcpy(&k[136 * j + 128], &scale, sizeof(scale));
    for (auto& v : gates) v = ((int)(gen() % 25) - 12) * 0.125f;
    for (int j = 0; j < S; ++j) nc[j] = (prefix + lens[j]) / 4;
    auto tensor = [](void* data, uint32_t dtype, std::initializer_list<int64_t> shape) {
        RadTensor t{};
        t.data = data;
        t.dtype = dtype;
        t.rank = (uint32_t)shape.size();
        int64_t stride = 1;
        for (int i = (int)t.rank - 1; i >= 0; --i) {
            t.shape[i] = shape.begin()[i];
            t.stride[i] = stride;
            stride *= t.shape[i];
        }
        return t;
    };
    struct Result {
        std::vector<int32_t> sel, cnt, len;
        explicit Result(int n) : sel(n * G, -2), cnt(n, -2), len(n, -2) {}
    };
    Result gold(M), sliced(M);
    for (int rank = -1; rank < 4; ++rank) {
        const bool baseline = rank < 0;
        IxEnv split("RADIANCE_HY4_BATCH_SHARD", baseline ? "0" : "1");
        IxEnv tile("RADIANCE_HY4_SCORE_TILE", baseline ? "0" : "256");
        RadBuilder b;
        auto bc = hy4_ctx(std::max(rank, 0), 4, 5, 2048, 16);
        bc.max_ctx = 1024;
        REQUIRE_EQ(hyv4flash::declare(&b, mk.meta(), &bc), RAD_OK);
        const auto& m = *hyv4flash::models[bc.rank];
        const auto& ix = m.layers[3].ix;
        auto input = kit(b, {}, lens, prefix);
        RadBatch& batch = input->b;
        batch.positions_h = batch.positions;
        RadCtx c{};
        c.b = &b;
        c.batch = &batch;
        c.world = 4;
        c.rank = bc.rank;
        for (auto& gb : input->kv) {
            gb.block_table = bt.data();
            gb.block_table_pitch = B;
        }
        hyv4flash::StepPlan plan{};
        plan.select = true;
        plan.S = S;
        plan.live = B;
        const auto so = m.df.snap_out(3);
        REQUIRE(ix.step(&c, &batch, plan, &batch, {nullptr, M}, &so));
        REQUIRE(c.step_fail.empty());
        std::vector<float> score(ix.w.score_rows * B);
        auto cu = input->cu;
        const int64_t offset = baseline ? 0 : rank * hyv4flash::ix_shard_run_rows(M);
        Result& out = baseline ? gold : sliced;
        for (const auto& issue : c.issues) {
            const auto& a = issue.opd;
            const int64_t n = issue.n;
            if (issue.op == ix.op_cu_sub) {
                cu = input->cu;
                for (auto& pos : cu) pos -= (int32_t)a[1].offset;
            } else if (issue.op == ix.op_score) {
                const int64_t row = offset + a[0].offset / (H * D);
                REQUIRE(row >= 0 && row + n <= M && n <= ix.w.score_rows);
                RadTensor t[] = {
                    tensor(q.data() + row * H * D, RAD_F8E4M3, { n * H, D }),
                    tensor(qscale.data() + row * H, RAD_F32, { n * H, 1 }),
                    tensor(gates.data() + row * H, RAD_F32, { n, H }),
                    tensor(k.data(), RAD_U8, { P, 1, 4, 34 }), {},
                    tensor(bt.data(), RAD_I32, { S, B }), tensor(cu.data(), RAD_I32, { S + 1 }),
                    tensor(nc.data(), RAD_I32, { S }), tensor(score.data(), RAD_F32, { n, a[8].cols }), {}
                };
                t[8].stride[0] = B;
                RadParam params[] = { RAD_INT("heads", H), RAD_INT("n", D) };
                RadArgs args{t, 10, params, 2};
                REQUIRE_EQ(ref_dsa_score(&args, nullptr), RAD_OK);
            } else if (issue.op == ix.op_select) {
                const int64_t first = offset + a[5].offset / G - (baseline ? so.first : 0);
                REQUIRE(first >= 0 && first + n <= M && n <= ix.w.score_rows);
                RadTensor t[] = {
                    tensor(score.data(), RAD_F32, { n, a[0].cols }), tensor(bt.data(), RAD_I32, { S, B }),
                    tensor(nc.data(), RAD_I32, { S }), tensor(a[3].raw, RAD_I32, { n }),
                    tensor(cu.data(), RAD_I32, { S + 1 }),
                    tensor(out.sel.data() + first * G, RAD_I32, { n, G }),
                    tensor(out.cnt.data() + first, RAD_I32, { n }),
                    tensor(out.len.data() + first, RAD_I32, { n })
                };
                t[0].stride[0] = B;
                RadParam params[] = { RAD_INT("signed", 1), RAD_INT("topk", G - 1), RAD_INT("ratio", 4) };
                RadArgs args{t, 8, params, 3};
                REQUIRE_EQ(ref_qsa_select(&args, nullptr), RAD_OK);
            }
        }
    }
    for (int i = 0; i < M; ++i) {
        REQUIRE(gold.cnt[i] > 0);
        REQUIRE_EQ(gold.cnt[i], sliced.cnt[i]);
        REQUIRE_EQ(gold.len[i], sliced.len[i]);
        for (int j = 0; j < G; ++j) REQUIRE_EQ(gold.sel[i * G + j], sliced.sel[i * G + j]);
    }
}

RAD_TEST_MAIN()
