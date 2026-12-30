/* mistrallarge5_sdsa_test.cpp -- static declare/step tests for NemoChonk's sparse attention block
 * (arch/mistrallarge5/rad_block_sdsa.h): which ops it declares with which parameters, which checkpoint
 * tensors it reads, its two caches, and that a step issues a lint-clean stream. The numerics of its
 * ops are tests/ref_test.cpp's (sdsa_layer_*). */
#include "arch_fakes.h"
#include "plugin_loader.h"
#include "rad_op_schemas.h"

#include "../arch/mistrallarge5/rad_block_sdsa.h"

#include <string>
#include <vector>

namespace {
using namespace rad::arch;

void sdsa_encs(RadBuilder& b, bool iq8r, int64_t group = 256) {
    const auto bf16 = rad_enc_plain(RAD_BF16);
    RadEncoding trunk = bf16;
    if (iq8r) {
        if (group == 256) {
            trunk = rad_enc_iq8r(256);
        } else {
            trunk = rad_enc_affine(RAD_I8, RAD_BF16, 1, group);
            rad_enc_copy_str(trunk.transform, "fwht128");
        }
    }
    b.encs = {
        { "attn_idx_wkw", bf16 },
        { "attn_qkv", trunk },
        { "attn_idx_wq_b", trunk },
        { "attn_output", trunk },
    };
}

Geom sdsa_geom(bool iq8r, int world = 1, int rank = 0, int64_t max_tok = 256,
               int64_t max_ctx = 8192) {
    Geom g{};
    g.n_layer = 72;
    g.n_embd = 3072;
    g.head_dim = 256;
    g.n_head = g.n_head_all = 16;
    g.n_head_kv = g.n_head_kv_all = 1;
    g.world = world;
    g.rank = rank;
    g.attn_world = world;
    g.attn_rank = rank;
    g.max_tok = max_tok;
    g.max_seqs = 8;
    g.max_ctx = max_ctx;
    g.eps = 1e-5f;
    g.kv_dtype = "bf16";
    g.wire_exact = 1;
    g.dtype = "bf16";
    if (iq8r) g.i8_group = RAD_I8_GROUP_WIDE;
    else g.w_bf16 = true;
    return g;
}

/* The block's input as the model's attention_norm would leave it: the bf16 plane, and the trunk's
 * codes for a quantised trunk. */
struct In {
    ActQ   a{};
    rad_op op_fill = 0, op_q = 0;
    void issue(RadCtx* c, int64_t T) const {
        RAD_ISSUE_N(c, op_fill, T, brows(a.x, T));
        if (op_q) RAD_ISSUE_N(c, op_q, T, brows(a.x, T), brows(a.cq(), T), brows(a.cs(), T));
    }
};

In make_in(RadBuilder& b, Names& nm, const Geom& g) {
    In in{};
    in.a.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    in.op_fill = rw(&b, RAD_OP(&b, "fill",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", Sdsa::kEmbd),
                                          RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                               RAD_NOWEIGHTS),
                    {}, { in.a.x });
    if (!g.w_bf16) {
        CHECK_EQ(in.a.declare_trunk(&b, nm, g, "in", Sdsa::kEmbd), RAD_OK);
        in.op_q = decl_trunk_quant(&b, g.max_tok, Sdsa::kEmbd, in.a);
    }
    return in;
}

/* Each issued op's operand count within its loaded schema's (libref's vocabulary, when the
 * plugin is on $RADIANCE_HOME). */
void check_schemas(const RadBuilder& b, const RadCtx& c) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecIssue& is : c.issues) {
        const RecOp* op = b.op_of(is.op);
        REQUIRE(op);
        auto it = lib.ops.find(op->op);
        if (it == lib.ops.end()) continue;
        CHECK((int)is.opd.size() >= it->second.n_req_operands);
        CHECK((int)is.opd.size() <= it->second.n_operands);
    }
}

struct Built {
    RadBuilder b;
    Names nm{""};
    In in{};
    Sdsa::Wire w{};
    Sdsa blk[2]{};
    Sdsa::Caches caches{};
};

/* Two `*` layers (sublayers 5 and 12) over one wire and one pair of caches. */
std::unique_ptr<Built> build(const Geom& g, bool iq8r, Sdsa::Config cfg = {}) {
    auto x = std::make_unique<Built>();
    sdsa_encs(x->b, iq8r, g.i8_group ? g.i8_group : 256);
    x->in = make_in(x->b, x->nm, g);
    x->w.in = x->in.a;
    x->w.out = decl_b(&x->b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    int rc = Sdsa::declare_wire(&x->b, x->nm, g, &x->w);
    if (rc == RAD_OK)
        rc = x->blk[0].declare(&x->b, x->nm, g, 5, x->w, "layers.5.attention", &x->caches, cfg);
    if (rc == RAD_OK)
        rc = x->blk[1].declare(&x->b, x->nm, g, 12, x->w, "layers.12.attention", &x->caches, cfg);
    CHECK_EQ(rc, RAD_OK);
    return rc == RAD_OK ? std::move(x) : nullptr;
}

/* Each group's block table spans the same token range in its own page units (the engine's pitch
 * math, core/sched/batch.cpp): the indexer at kKvBlock, the core at its resolved block size --
 * one token on the streamed path, so its table is kKvBlock times as long. The tables live in
 * `tables` (the caller keeps them); rad_kv_block_size reads back each group's first consumer op's
 * declared block_size. */
void set_group_pitches(Built& x, Kit* k, std::vector<std::vector<int32_t>>& tables) {
    const int64_t need_pitch =
        std::max<int64_t>(16, (k->b.max_ctx_len + Sdsa::kKvBlock - 1) / Sdsa::kKvBlock);
    tables.assign(k->kv.size(), {});
    for (size_t gi = 0; gi < k->kv.size(); ++gi) {
        const int64_t bs = rad_kv_block_size(&x.b, k->kv[gi].group);
        const int64_t pitch = bs > 0 && bs < Sdsa::kKvBlock
            ? need_pitch * Sdsa::kKvBlock / bs : need_pitch;
        tables[gi].assign((size_t)(k->b.n_seq * pitch), 0);
        for (size_t i = 0; i < tables[gi].size(); ++i) tables[gi][i] = (int32_t)i;
        k->kv[gi].block_table = tables[gi].data();
        k->kv[gi].block_table_pitch = pitch;
        k->kv[gi].max_blocks = pitch;
        k->kv[gi].block_size = bs;
    }
}

void run_step(Built& x, const std::vector<int>& dq, const std::vector<int>& pq, int64_t T,
              std::vector<std::string>* ops_out = nullptr, int32_t prefill_ctx = 0) {
    auto k = kit(x.b, dq, pq, prefill_ctx);
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(x, k.get(), tables);
    RadCtx c;
    c.b = &x.b;
    c.batch = &k->b;
    x.in.issue(&c, T);
    x.blk[0].step(&c, &k->b);
    x.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(x.b, &c);
    check_schemas(x.b, c);
    if (ops_out) *ops_out = issued_ops(x.b, c);
}

}  // namespace

/* The bf16 model at TP1: names, caches, the indexer's parameters, the attention's. */
TEST(sdsa_declares_indexer_and_sparse_mqa_at_tp1) {
    const Geom g = sdsa_geom(false);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;

    /* Fused q|k|v from the three checkpoint tensors; the indexer's [wk; weights_proj] fused and
     * bf16; q_input_norm and k_norm with their biases. */
    const RecMap* mqkv = find_map(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(mqkv);
    REQUIRE_EQ((int)mqkv->src.size(), 3);
    CHECK(mqkv->src[0] == "layers.5.attention.wq.weight");
    CHECK(mqkv->src[1] == "layers.5.attention.wk.weight");
    CHECK(mqkv->src[2] == "layers.5.attention.wv.weight");
    const RecMap* mkw = find_map(B.b, "blk.12.attn_idx_wkw.weight");
    REQUIRE(mkw);
    REQUIRE_EQ((int)mkw->src.size(), 2);
    CHECK(mkw->src[0] == "layers.12.attention.indexer.wk.weight");
    CHECK(mkw->src[1] == "layers.12.attention.indexer.weights_proj.weight");
    const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
    REQUIRE(wqkv);
    CHECK_EQ(wqkv->d.shape[0], 4096 + 512);
    CHECK_EQ(wqkv->d.shape[1], 3072);
    const RecWeight* wkw = find_w(B.b, "blk.5.attn_idx_wkw.weight");
    REQUIRE(wkw);
    CHECK_EQ(wkw->d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(wkw->d.shape[0], 132);
    for (const char* n : { "blk.5.attn_idx_qnorm.weight", "blk.5.attn_idx_qnorm.bias",
                           "blk.5.attn_idx_knorm.weight", "blk.5.attn_idx_knorm.bias" })
        CHECK(find_w(B.b, n) != nullptr);
    const RecMap* mqn = find_map(B.b, "blk.5.attn_idx_qnorm.bias");
    REQUIRE(mqn);
    CHECK(mqn->src[0] == "layers.5.attention.indexer.q_input_norm.bias");

    /* One bf16 [K | V] group and one U8 index group, shared by both layers, paged at 16. */
    REQUIRE(B.caches.core && B.caches.index);
    CHECK_EQ((int)B.b.kv_groups.size(), 2);
    const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
    CHECK_EQ(kc.d.dtype, (uint32_t)RAD_BF16);
    CHECK_EQ(kc.d.n_head_kv, 1);
    CHECK_EQ(kc.d.head_dim, 256);
    CHECK(!kc.replicated);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 16);
    const RecKV& ki = B.b.kv_groups[B.caches.index - 1];
    CHECK_EQ(ki.d.dtype, (uint32_t)RAD_U8);
    CHECK_EQ(ki.d.head_dim, 66);
    CHECK(ki.dense);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);

    /* No rope anywhere; the indexer's constants. */
    CHECK_EQ(count_op(B.b, "rope"), 0);
    CHECK_EQ(count_op(B.b, "dsa_query"), 0);
    CHECK_EQ(count_op(B.b, "dsa_quant"), 2);
    CHECK_EQ(count_op(B.b, "layernorm"), 2);
    const RecOp* score = find_op(B.b, "dsa_token_score");
    REQUIRE(score);
    CHECK_EQ(pint(score, "heads"), 4);
    CHECK_EQ(pint(score, "n"), 128);
    CHECK_EQ(pint(score, "window"), 0);
    const RecOp* sel = find_op(B.b, "dsa_token_select");
    REQUIRE(sel);
    CHECK_EQ(pint(sel, "topk"), 2048);
    CHECK_EQ(pint(sel, "window"), 0);
    const RecOp* ln = find_op(B.b, "layernorm");
    REQUIRE(ln);
    CHECK_NEAR(pflt(ln, "eps"), 1e-6, 1e-12);
    const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
    REQUIRE(attn);
    CHECK_EQ(pint(attn, "heads"), 16);
    CHECK_EQ(pint(attn, "head_dim"), 256);
    CHECK_NEAR(pflt(attn, "scale"), 0.0625, 0.0);
    CHECK(pstr(attn, "kv_dtype") == "bf16");
    CHECK_EQ(count_op(B.b, "kv_store"), 2);
    /* No ring requested (Geom::kv_resident is 0): the streamed rows are not declared, and the
     * resident store, select, and attention keep the 16-token pages. */
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 0);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 0);
    CHECK_EQ(pint(find_op(B.b, "kv_store"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 16);
    CHECK_EQ(count_op(B.b, "all_reduce"), 0);

    /* Short context (live_cols <= 2048): indexer keys are stored, scoring is bypassed. */
    std::vector<std::string> ops_short;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops_short);
    int s_store = -1, s_istore = -1, s_scr = -1, s_sel = -1, s_att = -1;
    for (int i = 0; i < (int)ops_short.size(); ++i) {
        if (ops_short[i] == "kv_store" && s_store < 0) s_store = i;
        if (ops_short[i] == "dsa_index_store" && s_istore < 0) s_istore = i;
        if (ops_short[i] == "dsa_token_score" && s_scr < 0) s_scr = i;
        if (ops_short[i] == "dsa_token_select" && s_sel < 0) s_sel = i;
        if (ops_short[i] == "mqa_attn_sparse" && s_att < 0) s_att = i;
    }
    CHECK(s_store >= 0 && s_att > s_store);
    CHECK(s_istore >= 0 && s_scr < 0 && s_sel > s_istore && s_att > s_sel);

    /* Past topk (2048): indexer key is stored before its score, K/V before the attention. */
    std::vector<std::string> ops;
    run_step(B, { 1, 1 }, { 30 }, 32, &ops, 2500);
    int store = -1, istore = -1, scr = -1, att = -1;
    for (int i = 0; i < (int)ops.size(); ++i) {
        if (ops[i] == "kv_store" && store < 0) store = i;
        if (ops[i] == "dsa_index_store" && istore < 0) istore = i;
        if (ops[i] == "dsa_token_score" && scr < 0) scr = i;
        if (ops[i] == "mqa_attn_sparse" && att < 0) att = i;
    }
    CHECK(store >= 0 && att > store);
    CHECK(istore >= 0 && scr > istore && att > scr);
}

/* The FP8 528-byte row, an IQ8R trunk at TP2: the heads split, the K/V head, indexer and caches
 * replicated, wo reduced. */
TEST(sdsa_fp8_row_iq8r_tp2) {
    for (int rank : { 0, 1 }) {
        const Geom g = sdsa_geom(true, 2, rank);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, true, cfg);
        REQUIRE(x);
        Built& B = *x;
        const RecKV& kc = B.b.kv_groups[B.caches.core - 1];
        CHECK_EQ(kc.d.dtype, (uint32_t)RAD_U8);
        CHECK_EQ(kc.d.head_dim, 264);
        CHECK(kc.replicated);
        CHECK(B.b.kv_groups[B.caches.index - 1].replicated);
        CHECK_EQ(count_op(B.b, "kv_store_fp8ds"), 2);
        CHECK_EQ(count_op(B.b, "kv_store"), 0);
        const RecOp* attn = find_op(B.b, "mqa_attn_sparse");
        REQUIRE(attn);
        CHECK_EQ(pint(attn, "heads"), 8);
        CHECK(pstr(attn, "kv_dtype") == "fp8_ds");
        CHECK_EQ(count_op(B.b, "all_reduce"), 2);
        /* IQ8R (group 256) fuses both post-attention had_quant_act_i8g ops into mqa_attn_sparse. */
        CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
        const RecWeight* wqkv = find_w(B.b, "blk.5.attn_qkv.weight");
        REQUIRE(wqkv);
        CHECK_EQ(wqkv->d.shape[0], 2048 + 512);
        run_step(B, { 1 }, { 63 }, 64);
    }
}

/* At group 128 rotated int8, mqa_attn_sparse fuses the post-attention FWHT-128 quantisation
 * directly (no standalone had_quant_act_i8g on sdsa.attn). */
TEST(sdsa_fp8_row_i8g128_fuses_attn_quant) {
    Geom g = sdsa_geom(true, 2, 0);
    g.i8_group = RAD_SCALE_GROUP;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, true, cfg);
    REQUIRE(x);
    Built& B = *x;
    /* Only the input quantiser + the two qin_quant ops remain; both attn_quant ops are fused. */
    CHECK_EQ(count_op(B.b, "had_quant_act_i8g"), 3);
    std::vector<std::string> ops;
    run_step(B, { 1 }, { 63 }, 64, &ops);
    int n_had = 0;
    for (const auto& o : ops) n_had += o == "had_quant_act_i8g";
    /* Short context bypasses q_input_norm too, so only the caller's input quantiser runs. */
    CHECK_EQ(n_had, 1);
    std::vector<std::string> ops_long;
    run_step(B, { 1 }, { 63 }, 64, &ops_long, 2500);
    int n_had_long = 0;
    for (const auto& o : ops_long) n_had_long += o == "had_quant_act_i8g";
    /* Past topk: caller input quantiser + two qin_quant ops; both attn_quant ops remain fused. */
    CHECK_EQ(n_had_long, 3);
}

/* The score buffer is flat 1D (256 MiB = 128 * 524288 floats at 524288 max_ctx) and packs rows
 * against live_cols: short contexts fit in one slice, while full-context steps slice at 128 rows. */
TEST(sdsa_slices_scoring_past_the_plane) {
    const Geom g = sdsa_geom(false, 1, 0, 512, 524288);
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecBuf* sbuf = find_b(B.b, "sdsa.scores");
    REQUIRE(sbuf);
    CHECK_EQ(sbuf->d.rank, 1);
    CHECK_EQ(sbuf->d.shape[0], (int64_t)128 * 524288);
    std::vector<std::string> ops;
    run_step(B, {}, { 256, 256 }, 512, &ops, 2500);
    int n_score = 0;
    for (const auto& o : ops) n_score += o == "dsa_token_score";
    CHECK_EQ(n_score, 2 * 1);
}

/* A world that does not divide the 16 heads, or attention-zero ranks, is refused by name. */
TEST(sdsa_refuses_uneven_heads) {
    Geom g = sdsa_geom(false, 3, 0);
    RadBuilder b;
    sdsa_encs(b, false);
    Names nm("");
    Sdsa::Wire w{};
    In in = make_in(b, nm, sdsa_geom(false));
    w.in = in.a;
    w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
    CHECK_EQ(stderr_of_rc([&] { return Sdsa::declare_wire(&b, nm, g, &w); }), RAD_E_INVAL);
    Sdsa s{};
    Sdsa::Caches c{};
    CHECK_EQ(stderr_of_rc([&] { return s.declare(&b, nm, g, 5, w, "layers.5.attention", &c, {}); }),
             RAD_E_UNSUPPORTED);
}

/* Flash 422B SDSA geometry at TP4: 5632 hidden, 32 query heads (8 per rank), 8 indexer heads. */
TEST(sdsa_flash_8_head_indexer_tp4) {
    for (int rank = 0; rank < 4; ++rank) {
        Geom g = sdsa_geom(true, 4, rank);
        g.n_embd = 5632;
        g.n_head = g.n_head_all = 32;
        RadBuilder b;
        sdsa_encs(b, true);
        Names nm("");
        Sdsa::Wire w{};
        w.in.x = decl_b(&b, nm.f("in.x"), RAD_BF16, { g.max_tok, g.n_embd });
        rad_op op_fill = rw(&b, RAD_OP(&b, "fill",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                  RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                                       RAD_NOWEIGHTS),
                            {}, { w.in.x });
        REQUIRE_EQ(w.in.declare_trunk(&b, nm, g, "in", g.n_embd), RAD_OK);
        rad_op op_q = decl_trunk_quant(&b, g.max_tok, g.n_embd, w.in);
        w.out = decl_b(&b, "out", RAD_BF16, { g.max_tok, g.n_embd });
        REQUIRE_EQ(Sdsa::declare_wire(&b, nm, g, &w, 8), RAD_OK);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.idx_heads = 8;
        Sdsa blk{};
        Sdsa::Caches caches{};
        REQUIRE_EQ(blk.declare(&b, nm, g, 5, w, "layers.5.attention", &caches, cfg), RAD_OK);
        const RecOp* score = find_op(b, "dsa_token_score");
        REQUIRE(score);
        CHECK_EQ(pint(score, "heads"), 8);
        const RecOp* attn = find_op(b, "mqa_attn_sparse");
        REQUIRE(attn);
        CHECK_EQ(pint(attn, "heads"), 8);
        auto k = kit(b, { 1 }, { 15 });
        RadCtx c;
        c.b = &b;
        c.batch = &k->b;
        RAD_ISSUE_N(&c, op_fill, 16, brows(w.in.x, 16));
        RAD_ISSUE_N(&c, op_q, 16, brows(w.in.x, 16), brows(w.in.cq(), 16), brows(w.in.cs(), 16));
        blk.step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(b, &c);
    }
}

/* The streamed BF16 core when a ring is asked for (Geom::kv_resident): the core pages at one
 * token, the indexer stays resident at 16, and the streamed store and resolve are declared beside
 * the resident rows (rad_block_ernie_dsa.h is the precedent). */
TEST(sdsa_streams_bf16_core_at_one_token) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;

    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 1);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);
    CHECK_EQ(count_op(B.b, "kv_store"), 2);
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 2);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 2);
    const RecOp* sst = find_op(B.b, "kv_store_streamed");
    REQUIRE(sst);
    CHECK(pstr(sst, "kv_dtype") == "bf16");
    CHECK_EQ(pint(sst, "block_size"), 1);
    CHECK_EQ(pint(sst, "head_dim"), 256);
    CHECK_EQ(pint(sst, "n_head_kv"), 1);
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    CHECK_EQ(pint(res, "sel_pitch"), 2048);
    CHECK(pint(res, "blocks") > 0);
    CHECK(pint(res, "slots") > 0);
    CHECK_EQ(pint(res, "block_bytes"), rad_kv_layer_bytes(&B.b, B.caches.core));
    CHECK_EQ(pint(find_op(B.b, "kv_store"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "dsa_index_store"), "block_size"), 16);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_score"), "block_size"), 16);
    run_step(B, { 1 }, { 30 }, 32);
    run_step(B, { 1 }, { 30 }, 32, nullptr, 2500);
}

/* The FP8 core joins the same one-token paging when a ring is requested. The resident 528-byte
 * store is declared at the streamed page size, while the row itself keeps the same quantization. */
TEST(sdsa_streams_fp8ds_core_at_one_token) {
    Geom g = sdsa_geom(true);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, true, cfg);
    REQUIRE(x);
    Built& B = *x;

    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.core), 1);
    CHECK_EQ(rad_kv_block_size(&B.b, B.caches.index), 16);
    CHECK_EQ(count_op(B.b, "kv_store_fp8ds"), 2);
    CHECK_EQ(count_op(B.b, "kv_store"), 0);
    CHECK_EQ(count_op(B.b, "kv_store_streamed"), 2);
    CHECK_EQ(count_op(B.b, "kv_resolve"), 2);
    const RecOp* sst = find_op(B.b, "kv_store_streamed");
    REQUIRE(sst);
    CHECK(pstr(sst, "kv_dtype") == "fp8_ds");
    CHECK_EQ(pint(sst, "block_size"), 1);
    CHECK_EQ(pint(sst, "head_dim"), 256);
    CHECK_EQ(pint(sst, "n_head_kv"), 1);
    CHECK_EQ(pint(find_op(B.b, "kv_store_fp8ds"), "block_size"), 1);
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    CHECK_EQ(pint(res, "sel_pitch"), 2048);
    CHECK(pint(res, "slots") > 0);
    CHECK_EQ(pint(find_op(B.b, "dsa_token_select"), "block_size"), 1);
    CHECK_EQ(pint(find_op(B.b, "mqa_attn_sparse"), "block_size"), 1);
    run_step(B, { 1 }, { 30 }, 32);
    run_step(B, { 1 }, { 30 }, 32, nullptr, 2500);
}

struct StreamRig {
    std::vector<int32_t> res, slot_block, slot_state, ctl;
    RadKVStream st{};
    int64_t blocks = 0, slots = 0, bbytes = 0;
    void size_for(const RecOp* resolve, int64_t rows) {
        blocks = pint(resolve, "blocks");
        slots  = pint(resolve, "slots");
        bbytes = pint(resolve, "block_bytes");
        res.assign((size_t)(rows * blocks), -1);
        slot_block.assign((size_t)(rows * slots), -1);
        slot_state.assign((size_t)(rows * slots * 2), 0);
        ctl.assign(16, 0);
        st.host              = (uint8_t*)res.data();
        st.res               = res.data();
        st.slot_block        = slot_block.data();
        st.slot_state        = slot_state.data();
        st.ctl               = ctl.data();
        st.block_bytes       = bbytes;
        st.host_layer_stride = blocks * bbytes;
        st.slots             = slots;
        st.host_bytes        = blocks * bbytes * 2;
    }
};

std::unique_ptr<Kit> streamed_kit(Built& B, StreamRig& rig) {
    auto k = kit(B.b, {}, { 32 }, 2500);
    std::vector<std::vector<int32_t>> tables;
    set_group_pitches(B, k.get(), tables);
    k->kv[B.caches.core - 1].stream = &rig.st;
    return k;
}

TEST(sdsa_streamed_step_ring_pass_order) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step(&c, &k->b);
    B.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);

    int stores = 0, resolves = 0, selects = 0, attns = 0, resident = 0, idx = 0;
    size_t last_store = 0, last_select = 0, last_resolve = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores; last_store = i;
            CHECK_EQ(c.issues[i].opd[4].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[4].dtype, (uint32_t)RAD_I32);
            CHECK_EQ(c.issues[i].opd[4].rows, rig.blocks);
            CHECK_EQ(c.issues[i].opd[5].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[5].dtype, (uint32_t)RAD_U8);
            CHECK_EQ(c.issues[i].opd[5].rows, rig.blocks);
            CHECK_EQ(c.issues[i].opd[5].cols, rig.bbytes);
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_RAW);
            CHECK_EQ(c.issues[i].opd[6].rows, rig.slots);
        } else if (name == "dsa_token_select") {
            ++selects; last_select = i;
        } else if (name == "kv_resolve") {
            ++resolves; last_resolve = i;
            CHECK(last_store < i);
            CHECK(last_select < i);
            CHECK_EQ(c.issues[i].opd[0].handle, c.issues[last_select].opd[4].handle);
            CHECK_EQ(c.issues[i].opd[0].offset, c.issues[last_select].opd[4].offset);
        } else if (name == "mqa_attn_sparse") {
            ++attns;
            CHECK(last_resolve < i);
            CHECK_EQ(c.issues[i].opd[2].handle, c.issues[last_resolve].opd[0].handle);
        } else if (name == "kv_store") ++resident;
        else if (name == "dsa_index_store") ++idx;
    }
    CHECK_EQ(stores, 2);
    CHECK_EQ(resolves, 2);
    CHECK_EQ(selects, 2);
    CHECK_EQ(attns, 2);
    CHECK_EQ(resident, 0);
    CHECK_EQ(idx, 2);
}

TEST(sdsa_streamed_step_staged_pass) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    c.stage_on = true;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step(&c, &k->b);
    B.blk[1].step(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);
    CHECK_EQ((int)c.stages.size(), 2);

    int stores = 0, resolves = 0, resident = 0, attns = 0;
    size_t last_store = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores; last_store = i;
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_NONE);
        } else if (name == "kv_store") {
            ++resident;
            CHECK(last_store < i);
        } else if (name == "kv_resolve") ++resolves;
        else if (name == "mqa_attn_sparse") ++attns;
    }
    CHECK_EQ(stores, 2);
    CHECK_EQ(resident, 2);
    CHECK_EQ(resolves, 0);
    CHECK_EQ(attns, 2);
    CHECK_EQ((int)c.stages_next.size(), 2);
}

TEST(sdsa_streamed_cache_only_pass_writes_mirror_only) {
    Geom g = sdsa_geom(false);
    g.kv_resident = 4096;
    g.kv_host_tokens = 8192;
    auto x = build(g, false);
    REQUIRE(x);
    Built& B = *x;
    const RecOp* res = find_op(B.b, "kv_resolve");
    REQUIRE(res);
    StreamRig rig;
    rig.size_for(res, 13);

    auto k = streamed_kit(B, rig);
    RadCtx c;
    c.b = &B.b;
    c.batch = &k->b;
    c.stage_on = true;
    B.in.issue(&c, k->b.n_tok);
    B.blk[0].step_kv_only(&c, &k->b);
    CHECK(c.step_fail.empty());
    CHECK_LINT(B.b, &c);

    int stores = 0, resolves = 0, resident = 0, idx = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecOp* o = B.b.op_of(c.issues[i].op);
        if (!o) continue;
        const std::string& name = o->op;
        if (name == "kv_store_streamed") {
            ++stores;
            CHECK_EQ(c.issues[i].opd[6].kind, (int)RAD_OPK_NONE);
        } else if (name == "kv_store") ++resident;
        else if (name == "kv_resolve") ++resolves;
        else if (name == "dsa_index_store") ++idx;
    }
    CHECK_EQ(stores, 1);
    CHECK_EQ(resident, 0);
    CHECK_EQ(resolves, 0);
    CHECK_EQ(idx, 1);
}

namespace {
struct Tp4Options {
    const char* shard = "RAD_NEMO_INDEX_SHARD";
    const char* mirror = "RAD_NEMO_SHARED_MIRROR";
    bool had_shard = std::getenv(shard), had_mirror = std::getenv(mirror);
    std::string old_shard = had_shard ? std::getenv(shard) : "";
    std::string old_mirror = had_mirror ? std::getenv(mirror) : "";
    const char* distributed = "RAD_NEMO_DISTRIBUTED";
    bool had_distributed = std::getenv(distributed);
    std::string old_distributed = had_distributed ? std::getenv(distributed) : "";
    const char* rows = "RADIANCE_DSA_ROW_SHARD";
    bool had_rows = std::getenv(rows);
    std::string old_rows = had_rows ? std::getenv(rows) : "";
    const char* decode = "RADIANCE_NEMO_DECODE_ROWS";
    bool had_decode = std::getenv(decode);
    std::string old_decode = had_decode ? std::getenv(decode) : "";
    const char* mtp_rows = "RADIANCE_NEMO_MTP_ROWS";
    bool had_mtp_rows = std::getenv(mtp_rows);
    std::string old_mtp_rows = had_mtp_rows ? std::getenv(mtp_rows) : "";
    const char* balanced = "RADIANCE_NEMO_BALANCED_ROWS";
    bool had_balanced = std::getenv(balanced);
    std::string old_balanced = had_balanced ? std::getenv(balanced) : "";
    const char* stream_keys = "RADIANCE_NEMO_STREAM_KEYS";
    bool had_stream_keys = std::getenv(stream_keys);
    std::string old_stream_keys = had_stream_keys ? std::getenv(stream_keys) : "";
    const char* wide = "RADIANCE_NEMO_STREAM_KEYS_WIDE";
    bool had_wide = std::getenv(wide);
    std::string old_wide = had_wide ? std::getenv(wide) : "";
    const char* medium = "RADIANCE_NEMO_STREAM_KEYS_32K";
    bool had_medium = std::getenv(medium);
    std::string old_medium = had_medium ? std::getenv(medium) : "";
    Tp4Options(bool stripe, bool share, bool split = false) {
        unsetenv(wide);
        unsetenv(medium);
        unsetenv(stream_keys);
        unsetenv(balanced);
        unsetenv(mtp_rows);
        unsetenv(decode);
        unsetenv(rows);  // Exercise the TP4 Lab default alongside the explicit Nano modes.
        setenv(distributed, split ? "1" : "0", 1);
        setenv(shard, stripe ? "1" : "0", 1);
        setenv(mirror, share ? "1" : "0", 1);
    }
    ~Tp4Options() {
        if (had_medium) setenv(medium, old_medium.c_str(), 1);
        else unsetenv(medium);
        if (had_wide) setenv(wide, old_wide.c_str(), 1);
        else unsetenv(wide);
        if (had_stream_keys) setenv(stream_keys, old_stream_keys.c_str(), 1);
        else unsetenv(stream_keys);
        if (had_balanced) setenv(balanced, old_balanced.c_str(), 1);
        else unsetenv(balanced);
        if (had_mtp_rows) setenv(mtp_rows, old_mtp_rows.c_str(), 1);
        else unsetenv(mtp_rows);
        if (had_decode) setenv(decode, old_decode.c_str(), 1);
        else unsetenv(decode);
        if (had_rows) setenv(rows, old_rows.c_str(), 1);
        else unsetenv(rows);
        if (had_distributed) setenv(distributed, old_distributed.c_str(), 1);
        else unsetenv(distributed);
        if (had_shard) setenv(shard, old_shard.c_str(), 1);
        else unsetenv(shard);
        if (had_mirror) setenv(mirror, old_mirror.c_str(), 1);
        else unsetenv(mirror);
    }
};
} // namespace

TEST(nemo_tp4_row_sharding_gathers_padded_prefill_only_with_a_replicated_index) {
    Tp4Options options(false, false);
    // 513 rows put a partial final slice on rank 3. Two layers gather ids and lengths.
    const Geom g = sdsa_geom(false, 4, 3, 513, 262144);
    for (bool enabled : { true, false }) {
        if (!enabled) setenv(options.rows, "0", 1);
        auto x = build(g, false);
        REQUIRE(x);
        CHECK_EQ(x->w.slots_part != 0, enabled);
        std::vector<std::string> ops;
        run_step(*x, {1}, {512}, 513, &ops, 65536);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), enabled ? 4 : 0);
        run_step(*x, {}, {127}, 127, &ops, 65536);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 0);
        run_step(*x, {}, {256}, 256, &ops, 0);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 0);
    }
}

/* A gathered slot row is always aligned. Only the lengths need padding, which
 * the strided i32 copy must strip before the resolver sees the vector. */
static void check_row_gather(const Sdsa& b, const RecIssue& issue, int R, bool balanced) {
    const auto& a = issue.opd;
    if (issue.op == b.op_gather_slots) {
        CHECK_EQ(issue.n, R * Sdsa::kTopk);
        CHECK_EQ(a[1].rows, 4 * R);
        CHECK_EQ(a[1].handle, b.w.slots);
    } else if (issue.op == b.op_gather_len) {
        CHECK_EQ(issue.n, balanced ? R + 2 : R);
        CHECK_EQ(issue.n % 4, 0);
        CHECK_EQ(a[0].rows, issue.n);
        CHECK_EQ(a[1].rows, balanced ? 4 : 4 * R);
        CHECK_EQ(a[1].handle, balanced ? (R == 2 ? b.w.lengths4 : b.w.lengths8) : b.w.length);
    } else {
        CHECK(balanced);
        CHECK_EQ(issue.op, R == 2 ? b.op_pack2 : b.op_pack6);
        CHECK_EQ(issue.n, 4);
        CHECK_EQ(a[0].handle, R == 2 ? b.w.lengths4 : b.w.lengths8);
        CHECK_EQ(a[0].rows, 4);
        CHECK_EQ(a[0].cols, R);
        CHECK_EQ(a[1].handle, b.w.length);
        CHECK_EQ(a[1].rows, 4 * R);
    }
}

TEST(nemo_tp4_decode_rows_gathers_only_long_queries_before_resolve) {
    for (int rank = 0; rank < 4; ++rank) {
        Tp4Options options(false, true);
        Geom g = sdsa_geom(false, 4, rank, 4096, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        for (int mode : {0, 1, 2}) {
            const bool enabled = mode > 0;
            setenv(options.balanced, mode == 2 ? "1" : "0", 1);
            setenv(options.decode, enabled ? "1" : "0", 1);
            auto x = build(g, false, cfg);
            REQUIRE(x);
            CHECK_EQ(x->w.decode_rows, enabled);
            StreamRig rig;
            rig.size_for(find_op(x->b, "kv_resolve"), 13);
            for (int rows : {7, 8, 9, 15, 16, 17, 24, 25, 32}) {
                const int S = std::min(rows, 8);
                std::vector<int> qlens(S, rows / S);
                for (int j = 0; j < rows % S; ++j) ++qlens[j];
                auto k = kit(x->b, qlens, {});
                for (auto& p : k->pos) p += 252000;
                for (auto& v : k->used) v += 252000;
                for (auto& v : k->ctxl) v += 252000;
                k->b.max_ctx_len += 252000;
                std::vector<std::vector<int32_t>> tables;
                set_group_pitches(*x, k.get(), tables);
                k->kv[x->caches.core - 1].stream = &rig.st;
                RadCtx c;
                c.b = &x->b;
                c.batch = &k->b;
                x->in.issue(&c, rows);
                auto& b = x->blk[0];
                b.step(&c, &k->b);
                CHECK(c.step_fail.empty());
                CHECK_LINT(x->b, &c);
                check_schemas(x->b, c);
                const bool split = enabled && rows >= 8;
                const bool balanced = mode == 2 && (rows == 8 || rows == 24);
                const int R = balanced ? rows / 4 : split ? Sdsa::shard_run_rows(rows) : rows;
                const int start = !split ? 0 : rank * R < rows ? rank * R : rows - R;
                const int local = std::min(R, rows - start);
                int scores = 0, selects = 0, gathers = 0, resolves = 0, attns = 0;
                for (const auto& issue : c.issues) {
                    if (issue.op == b.op_score) {
                        CHECK_EQ(issue.n, local);
                        CHECK(issue.opd[5].raw == k->b.positions + start);
                        ++scores;
                    } else if (issue.op == b.op_select) {
                        CHECK_EQ(issue.n, local);
                        CHECK(issue.opd[2].raw == k->b.positions + start);
                        ++selects;
                    } else if (issue.op == b.op_gather_slots || issue.op == b.op_gather_len) {
                        CHECK_EQ(selects, 1);
                        check_row_gather(b, issue, R, balanced);
                        ++gathers;
                    } else if (issue.op == b.op_pack2 || issue.op == b.op_pack6) {
                        CHECK_EQ(gathers, 2);
                        check_row_gather(b, issue, R, balanced);
                        ++gathers;
                    } else if (issue.op == b.op_resolve) {
                        CHECK_EQ(gathers, balanced ? 3 : split ? 2 : 0);
                        CHECK_EQ(issue.opd[0].rows, rows);
                        CHECK_EQ(issue.opd[1].rows, rows);
                        ++resolves;
                    } else if (issue.op == b.op_attn) {
                        CHECK_EQ(resolves, 1);
                        CHECK_EQ(issue.opd[2].rows, rows);
                        CHECK_EQ(issue.opd[3].rows, rows);
                        ++attns;
                    }
                }
                CHECK_EQ(scores, 1);
                CHECK_EQ(selects, 1);
                CHECK_EQ(attns, 1);
            }
            std::vector<std::string> ops;
            run_step(*x, std::vector<int>(8, 3), {}, 24, &ops);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 0);
            run_step(*x, {}, {12, 12}, 24, &ops, 65536);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 0);
        }
    }
}

TEST(nemo_tp4_stripes_own_one_quarter_index_and_merge_every_slice) {
    for (int rank = 0; rank < 4; ++rank) {
        const bool shared = rank % 2 == 0;
        Tp4Options options(true, shared);
        const bool q8 = rank >= 2;
        Geom g = sdsa_geom(q8, 4, rank, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, q8, cfg);
        REQUIRE(x);
        CHECK(!x->w.slots_part && !x->w.len_part);
        const auto& index = x->b.kv_groups[x->caches.index - 1];
        CHECK(!index.replicated);
        CHECK(index.dense);
        CHECK_EQ(rad_kv_group_row_elems(&index.d), 33);
        CHECK_EQ(rad_kv_block_size(&x->b, x->caches.index), 16);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_index_store"), "stripe"), rank);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_candidates"), "stripe"), rank);
        if (shared) CHECK_EQ(pint(find_op(x->b, "kv_store_streamed"), "mirror_rank"), rank);
        std::vector<std::string> ops;
        run_step(*x, { 1 }, { 258 }, 260, &ops, 5000);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_index_store"), 2);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 4);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_merge_plane"), 4);
        for (size_t i = 0; i < ops.size(); ++i) {
            if (ops[i] != "nemo_tp4_candidates") continue;
            REQUIRE(i + 3 < ops.size());
            CHECK(ops[i+1] == "all_gather");
            CHECK(ops[i+2] == "nemo_tp4_merge_plane");
            CHECK(ops[i+3] == "dsa_token_select");
        }
        run_step(*x, {}, { 3 }, 3, &ops);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_index_store"), 2);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 0);
    }
}

TEST(nemo_tp4_publishes_fp8_before_resolve_and_cache_only_return) {
    for (bool stripe : { false, true }) {
        Tp4Options options(stripe, true);
        Geom g = sdsa_geom(false, 4, 1, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        auto x = build(g, false, cfg);
        REQUIRE(x);
        StreamRig rig;
        rig.size_for(find_op(x->b, "kv_resolve"), 13);
        for (int pass = 0; pass < 4; ++pass) {
            const bool pruned = pass == 3;
            auto k = kit(x->b, {}, pruned ? std::vector<int>{7, 9} : std::vector<int>{16}, 3000);
            std::vector<std::vector<int32_t>> tables;
            set_group_pitches(*x, k.get(), tables);
            k->kv[x->caches.core - 1].stream = &rig.st;
            RadCtx c;
            c.b = &x->b;
            c.batch = &k->b;
            c.stage_on = pass == 1;
            x->in.issue(&c, k->b.n_tok);
            if (pass == 0) x->blk[0].step(&c, &k->b);
            if (pass == 1) x->blk[0].step_kv_only(&c, &k->b);
            if (pass == 2) x->blk[0].step_history_tail1(&c, &k->b);
            if (pruned) {
                int32_t ids[] = { 6, 15 };
                k->b.draft_out_ids = ids;
                k->b.n_draft_out = 2;
                k->b.draft_pass = -1;
                REQUIRE(x->blk[0].can_prune_history(&k->b));
                x->blk[0].step_history_pruned(&c, &k->b);
            }
            CHECK(c.step_fail.empty());
            CHECK_LINT(x->b, &c);
            const auto ops = issued_ops(x->b, c);
            const auto it = std::find(ops.begin(), ops.end(), "kv_store_streamed");
            REQUIRE(it != ops.begin() && it != ops.end() && it+1 != ops.end());
            CHECK(*(it-1) == "all_gather");
            CHECK(*(it+1) == "all_gather");
            CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), stripe && pass != 1 ? 1 : 0);
            CHECK_EQ(std::count(ops.begin(), ops.end(), "kv_resolve"), pass == 1 ? 0 : 1);
        }
    }
}

TEST(nemo_tp4_resident_core_has_sixteen_token_pages_with_a_sharded_index) {
    Tp4Options options(true, false);
    for (bool fp8 : { false, true }) {
        Geom g = sdsa_geom(true, 4, 3, 2048, 262144);
        Sdsa::Config cfg{};
        cfg.fp8_kv = fp8;
        auto x = build(g, true, cfg);
        REQUIRE(x);
        CHECK_EQ(rad_kv_block_size(&x->b, x->caches.core), 16);
        CHECK_EQ(pint(find_op(x->b, "dsa_token_select"), "block_size"), 16);
        CHECK_EQ(count_op(x->b, "kv_store_streamed"), 0);
        std::vector<std::string> ops;
        run_step(*x, {}, { 32 }, 32, &ops, 65536);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_candidates"), 2);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "all_gather"), 2);
    }
}

TEST(nemo_tp4_rejects_incompatible_mtp_groups) {
    Tp4Options options(true, true);
    Geom g = sdsa_geom(false, 4, 0, 2048, 262144);
    g.kv_resident = 4096;
    g.kv_host_tokens = 262144;
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    auto x = build(g, false, cfg);
    REQUIRE(x);
    Sdsa head;
    cfg.idx_heads = 8;
    CHECK_EQ(head.declare(&x->b, x->nm, g, 13, x->w, "mtp", &x->caches, cfg), RAD_E_UNSUPPORTED);
    cfg.idx_heads = 4;
    cfg.fp8_kv = false;
    CHECK_EQ(head.declare(&x->b, x->nm, g, 13, x->w, "mtp", &x->caches, cfg), RAD_E_UNSUPPORTED);
}

TEST(nemo_tp4_rejects_an_unsupported_topology_or_missing_kernel) {
    Tp4Options options(true, true);
    for (int world : { 2, 4 }) {
        Geom g = sdsa_geom(false, world, 0, 2048, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Built x;
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        if (world == 4) x.b.undeclared.insert("nemo_tp4_candidates");
        CHECK_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_E_UNSUPPORTED);
    }
}

RAD_TEST_MAIN()

TEST(nemo_tp4_distributes_long_rows_and_keys_with_replicated_storage) {
    Tp4Options options(false, false, true);
    for (int rank = 0; rank < 4; ++rank) {
        const bool q8 = rank >= 2;
        Geom g = sdsa_geom(q8, 4, rank, 2048, 262144);
        if (q8) g.i8_group = 128;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        auto x = build(g, q8, cfg);
        REQUIRE(x);
        CHECK(!x->w.slots_part && !x->w.len_part);
        const auto& index = x->b.kv_groups[x->caches.index - 1];
        CHECK(index.replicated);
        CHECK(x->b.kv_groups[x->caches.core - 1].replicated);
        CHECK_EQ(rad_kv_group_row_elems(&index.d), 132);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_key_candidates"), "stripe"), rank);
        CHECK_EQ(pint(find_op(x->b, "dsa_token_score"), "row_part"), rank);
        std::vector<std::string> ops;
        auto count = [&](const char* op) { return std::count(ops.begin(), ops.end(), op); };
        run_step(*x, {1}, {512}, 513, &ops, 65536);
        CHECK_EQ(count("all_gather"), 8);  // two full slices x 2 gathers x 2 layers
        CHECK_EQ(count("dsa_token_score"), 6);  // partial tail uses stock score and select
        CHECK_EQ(count("dsa_token_select"), 6);
        CHECK_EQ(count("nemo_tp4_key_candidates"), 0);
        run_step(*x, {}, {256}, 256, &ops, 16384 - 256);
        CHECK_EQ(count("all_gather"), 4);
        run_step(*x, {}, {256}, 256, &ops, 8192);
        CHECK_EQ(count("all_gather"), 0);
        run_step(*x, {}, {7, 9}, 16, &ops, 65536 - 9);
        CHECK_EQ(count("nemo_tp4_key_candidates"), 2);
        CHECK_EQ(count("nemo_tp4_key_merge"), 2);
        CHECK_EQ(count("all_gather"), 2);
        CHECK_EQ(count("dsa_token_score"), 0);
        CHECK_EQ(count("dsa_token_select"), 0);
        for (auto [rows, cols] : { std::pair{17, 65536}, {16, 65552}, {2, 65472} }) {
            run_step(*x, {}, {rows}, rows, &ops, cols - rows);
            CHECK_EQ(count("all_gather"), 0);
            CHECK_EQ(count("dsa_token_score"), 2);
            CHECK_EQ(count("dsa_token_select"), 2);
        }
    }
}

TEST(nemo_tp4_pruned_mtp_slices_both_tables_and_reassembles_proposals) {
    for (int rank = 0; rank < 4; ++rank) {
        Tp4Options options(false, true);
        Geom g = sdsa_geom(false, 4, rank, 4096, 262144);
        g.max_seqs = 48;
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        for (int mode : {0, 1, 2, 3}) {
            setenv(options.balanced, mode == 3 ? "1" : "0", 1);
            setenv(options.decode, mode != 0 ? "1" : "0", 1);
            setenv(options.mtp_rows, mode != 1 ? "1" : "0", 1);
            auto x = build(g, false, cfg);
            REQUIRE(x);
            CHECK_EQ(x->w.mtp_rows, mode >= 2);
            StreamRig rig;
            rig.size_for(find_op(x->b, "kv_resolve"), 13);
            for (int S : {7, 8, 9, 15, 16, 17, 24, 48}) {
                for (int history : {4096, 65536}) {
                    std::vector<int> qlens(S, 2);
                    for (int j = 0; j < S; ++j) qlens[j] += j % 3;
                    auto k = kit(x->b, {}, qlens, history);
                    std::vector<std::vector<int32_t>> tables;
                    set_group_pitches(*x, k.get(), tables);
                    auto& core = k->kv[x->caches.core - 1];
                    auto& index = k->kv[x->caches.index - 1];
                    core.stream = &rig.st;
                    k->b.draft_out_ids = k->dout.data();
                    k->b.n_draft_out = S;
                    k->b.draft_pass = -1;
                    RadCtx c;
                    c.b = &x->b;
                    c.batch = &k->b;
                    x->in.issue(&c, k->b.n_tok);
                    auto& b = x->blk[0];
                    REQUIRE(b.can_prune_history(&k->b));
                    b.step_history_pruned(&c, &k->b);
                    CHECK(c.step_fail.empty());
                    CHECK_LINT(x->b, &c);
                    check_schemas(x->b, c);
                    const bool split = mode >= 2 && S >= 8 && history >= 65536;
                    const bool balanced = split && mode == 3 && (S == 8 || S == 24);
                    const int R = balanced ? S / 4 : split ? Sdsa::shard_run_rows(S) : S;
                    const int start = !split ? 0 : rank * R < S ? rank * R : S - R;
                    const int n = std::min(R, S - start);
                    int scores = 0, selects = 0, gathers = 0, resolves = 0, attns = 0;
                    for (const auto& issue : c.issues) {
                        auto& a = issue.opd;
                        if (issue.op == b.op_score) {
                            CHECK_EQ(issue.n, n);
                            CHECK_EQ(a[0].offset, start * Sdsa::kIdxHeads * Sdsa::kIdxDim);
                            CHECK_EQ(a[1].offset, start * Sdsa::kIdxHeads);
                            CHECK_EQ(a[2].offset, start * Sdsa::kIdxHeads);
                            CHECK(a[4].raw == index.block_table + start * index.block_table_pitch);
                            CHECK_EQ(a[4].rows, n);
                            CHECK_EQ(a[5].offset, start);
                            CHECK_EQ(a[5].rows, n);
                            CHECK_EQ(a[6].rows, n + 1);
                            CHECK_EQ(a[6].offset, 0);
                            ++scores;
                        } else if (issue.op == b.op_select) {
                            CHECK_EQ(issue.n, n);
                            CHECK(a[1].raw == core.block_table + start * core.block_table_pitch);
                            CHECK_EQ(a[1].rows, n);
                            CHECK_EQ(a[2].offset, start);
                            CHECK_EQ(a[3].rows, n + 1);
                            CHECK_EQ(a[4].handle, split ? x->w.slots_part : x->w.slots);
                            CHECK_EQ(a[5].handle, split ? x->w.len_part : x->w.length);
                            ++selects;
                        } else if (issue.op == b.op_gather_slots || issue.op == b.op_gather_len) {
                            CHECK_EQ(selects, 1);
                            check_row_gather(b, issue, R, balanced);
                            ++gathers;
                        } else if (issue.op == b.op_pack2 || issue.op == b.op_pack6) {
                            CHECK_EQ(gathers, 2);
                            check_row_gather(b, issue, R, balanced);
                            ++gathers;
                        } else if (issue.op == b.op_resolve) {
                            CHECK_EQ(gathers, balanced ? 3 : split ? 2 : 0);
                            CHECK_EQ(a[0].rows, S);
                            CHECK_EQ(a[1].rows, S);
                            ++resolves;
                        } else if (issue.op == b.op_attn) {
                            CHECK_EQ(resolves, 1);
                            CHECK_EQ(a[2].rows, S);
                            CHECK_EQ(a[3].rows, S);
                            ++attns;
                        }
                    }
                    CHECK_EQ(scores, 1);
                    CHECK_EQ(selects, 1);
                    CHECK_EQ(attns, 1);
                }
            }
        }
    }
}

// The host fakes accept declared names directly. Real plugins find their rows by
// binary search, so a misplaced entry can break the previous selector as well.
TEST(nemo_tp4_selectors_are_discoverable_in_the_canonical_registry) {
    for (const auto& schema : kRadOpSchemas)
        CHECK(rad_op_schema_find(schema.op) == &schema);
    for (const char* name : {"nemo_tp4_key_candidates", "nemo_tp4_key_merge",
                             "nemo_tp4_merge_plane", "nemo_tp4_stream_key_merge"})
        CHECK(rad_op_schema_find(name) != nullptr);
}

TEST(nemo_tp4_stream_keys_gathers_small_queries_and_merges_before_resolving) {
    for (int rank = 0; rank < 4; ++rank) {
        Tp4Options options(false, true);
        setenv(options.stream_keys, "1", 1);
        setenv(options.decode, "1", 1);
        setenv(options.mtp_rows, "1", 1);
        setenv(options.balanced, "1", 1);
        Geom g = sdsa_geom(false, 4, rank, 4096, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        auto x = build(g, false, cfg);
        REQUIRE(x);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_key_candidates"), "stripe"), rank);
        CHECK_EQ(pint(find_op(x->b, "nemo_tp4_stream_key_merge"), "block_size"), 1);
        CHECK(!find_op(x->b, "nemo_tp4_key_merge"));
        StreamRig rig;
        rig.size_for(find_op(x->b, "kv_resolve"), 13);
        for (int mode : {0, 1, 2}) { // decode/verify, MTP history, ordinary prefill
            for (int S : {1, 2, 3, 4, 8}) {
                for (int cols : {32768, 65536, 65552, 252032, 262144}) {
                    auto k = kit(x->b, {}, std::vector<int>(S, 3), cols - 3);
                    std::vector<std::vector<int32_t>> tables;
                    set_group_pitches(*x, k.get(), tables);
                    auto& core = k->kv[x->caches.core - 1];
                    auto& index = k->kv[x->caches.index - 1];
                    core.stream = &rig.st;
                    RadCtx c;
                    c.b = &x->b;
                    c.batch = &k->b;
                    x->in.issue(&c, k->b.n_tok);
                    auto& block = x->blk[0];
                    if (mode == 1) {
                        k->b.draft_out_ids = k->dout.data();
                        k->b.n_draft_out = S;
                        k->b.draft_pass = -1;
                        if (S == 1) block.step_history_tail1(&c, &k->b);
                        else {
                            REQUIRE(block.can_prune_history(&k->b));
                            block.step_history_pruned(&c, &k->b);
                        }
                    } else {
                        if (mode == 0) k->b.phase = RAD_PHASE_DECODE;
                        block.step(&c, &k->b);
                    }
                    CHECK(c.step_fail.empty());
                    CHECK_LINT(x->b, &c);
                    check_schemas(x->b, c);
                    const bool split = mode != 2 && S <= 3 && cols >= 65536 && cols % 64 == 0;
                    const int rows = mode == 1 ? S : 3 * S;
                    int candidates = 0, gathers = 0, merges = 0, resolves = 0;
                    for (const auto& issue : c.issues) {
                        const auto& a = issue.opd;
                        if (issue.op == block.op_candidates) {
                            CHECK_EQ(issue.n, rows);
                            CHECK(a[4].raw == index.block_table);
                            CHECK_EQ(a[4].cols, cols / 16);
                            CHECK_EQ(a[7].rows, rows * (cols / 4));
                            CHECK_EQ(a[11].cols, cols / 64);
                            ++candidates;
                        } else if (issue.op == block.op_gather) {
                            CHECK_EQ(candidates, 1);
                            CHECK_EQ(issue.n, rows * 2 * Sdsa::kTopk);
                            CHECK_EQ(a[1].rows, 4 * rows);
                            ++gathers;
                        } else if (issue.op == block.op_merge) {
                            CHECK_EQ(gathers, 1);
                            CHECK_EQ(issue.n, rows);
                            CHECK(a[1].raw == core.block_table);
                            CHECK_EQ(a[1].cols, cols);
                            CHECK_EQ(a[4].handle, x->w.slots);
                            CHECK_EQ(a[5].handle, x->w.length);
                            ++merges;
                        } else if (issue.op == block.op_resolve) {
                            CHECK_EQ(merges, split ? 1 : 0);
                            CHECK_EQ(a[0].rows, rows);
                            ++resolves;
                        }
                    }
                    CHECK_EQ(candidates, split ? 1 : 0);
                    CHECK_EQ(gathers, split ? 1 : 0);
                    CHECK_EQ(resolves, 1);
                }
            }
        }
    }
}

TEST(nemo_tp4_stream_keys_crossovers_keep_verify_and_draft_limits_independent) {
    struct Case { int seqs, width, cols; bool history, prefill, wide, medium, eligible; };
    const Case trials[] = {
        // A 32k table has 8192 candidate keys per rank. Check both boundaries and alignment.
        {1, 3, 32704, false, false, false, true, false},
        {1, 3, 32768, false, false, false, true, true},
        {3, 5, 32784, false, false, false, true, false},
        {3, 5, 65472, false, false, false, true, true},
        {4, 3, 32768, false, false, true, true, true},
        {4, 3, 65536, false, false, true, false, true},
        {4, 3, 252032, false, false, true, false, true},
        {5, 3, 252032, false, false, true, false, true},
        {5, 3, 252048, false, false, true, false, false},
        {6, 1, 252032, false, false, true, false, false},
        // 4 x MTP3 fits exactly, 5 x MTP3 and 4 x MTP4 only fit the pruned draft pass.
        {4, 4, 252032, false, false, true, false, true},
        {5, 4, 252032, false, false, true, false, false},
        {5, 4, 252032, true, false, true, false, true},
        {4, 5, 252032, false, false, true, false, false},
        {4, 5, 252032, true, false, true, false, true},
        {5, 3, 252032, false, true, true, false, false}
    };
    for (int rank = 0; rank < 4; ++rank) {
        Tp4Options options(false, true);
        setenv(options.decode, "1", 1);
        Geom g = sdsa_geom(false, 4, rank, 4096, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        for (int flags : {0, 1, 2, 3, 4}) {
            const bool enabled = flags != 4, wide = flags == 4 || (flags & 1), medium = flags >= 2;
            setenv(options.stream_keys, enabled ? "1" : "0", 1);
            setenv(options.wide, wide ? "1" : "0", 1);
            setenv(options.medium, medium ? "1" : "0", 1);
            auto x = build(g, false, cfg);
            REQUIRE(x);
            StreamRig rig;
            rig.size_for(find_op(x->b, "kv_resolve"), 13);
            auto& block = x->blk[0];
            for (const auto& trial : trials) {
                const int S = trial.seqs, T = S * trial.width;
                auto k = kit(x->b, {}, std::vector<int>(S, trial.width), trial.cols - trial.width);
                std::vector<std::vector<int32_t>> tables;
                set_group_pitches(*x, k.get(), tables);
                k->kv[x->caches.core - 1].stream = &rig.st;
                RadCtx c;
                c.b = &x->b;
                c.batch = &k->b;
                x->in.issue(&c, T);
                if (!trial.prefill) k->b.phase = RAD_PHASE_DECODE;
                if (trial.history) {
                    k->b.draft_out_ids = k->dout.data();
                    k->b.n_draft_out = S;
                    k->b.draft_pass = -1;
                    REQUIRE(block.can_prune_history(&k->b));
                    block.step_history_pruned(&c, &k->b);
                } else {
                    block.step(&c, &k->b);
                }
                CHECK(c.step_fail.empty());
                CHECK_LINT(x->b, &c);
                check_schemas(x->b, c);
                const bool split = enabled && trial.eligible && (!trial.wide || wide) &&
                                   (!trial.medium || medium);
                const int rows = trial.history ? S : T;
                int merges = 0, selected = 0, resolved = 0;
                for (const auto& issue : c.issues) {
                    if (issue.op == block.op_merge) {
                        CHECK_EQ(issue.n, rows);
                        CHECK_EQ(issue.opd[0].rows, 4 * rows);
                        CHECK_EQ(issue.opd[1].rows, S);
                        CHECK_EQ(issue.opd[1].cols, trial.cols);
                        ++merges;
                    } else if (issue.op == block.op_select) {
                        ++selected;
                    } else if (issue.op == block.op_resolve) {
                        CHECK_EQ(merges, split ? 1 : 0);
                        CHECK_EQ(selected, split ? 0 : 1);
                        CHECK_EQ(issue.opd[0].rows, rows);
                        ++resolved;
                    }
                }
                CHECK_EQ(resolved, 1);
            }
        }
    }
}

TEST(nemo_tp4_stream_keys_rejects_incompatible_or_legacy_plugins) {
    for (int mode : {0, 1, 2, 3}) {
        Tp4Options options(mode == 0, mode != 1);
        setenv(options.stream_keys, "1", 1);
        Geom g = sdsa_geom(false, 4, 0, 4096, 262144);
        g.kv_resident = 4096;
        g.kv_host_tokens = 262144;
        Built x;
        if (mode == 2) x.b.undeclared.insert("nemo_tp4_key_candidates");
        if (mode == 3) x.b.undeclared.insert("nemo_tp4_stream_key_merge");
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        CHECK_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_E_UNSUPPORTED);
    }
}

TEST(nemo_tp4_distributed_mtp_history_splits_live_queries) {
    Tp4Options options(false, false, true);
    Geom g = sdsa_geom(false, 4, 3, 2048, 262144);
    Sdsa::Config cfg{};
    cfg.fp8_kv = true;
    cfg.prune_history = true;
    auto x = build(g, false, cfg);
    REQUIRE(x);
    for (bool pruned : { false, true }) {
        auto k = kit(x->b, {}, pruned ? std::vector<int>{7, 9} : std::vector<int>{9}, 65536 - 9);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(*x, k.get(), tables);
        RadCtx c;
        c.b = &x->b;
        c.batch = &k->b;
        x->in.issue(&c, k->b.n_tok);
        if (pruned) {
            k->b.draft_out_ids = k->dout.data();
            k->b.n_draft_out = 2;
            k->b.draft_pass = -1;
            REQUIRE(x->blk[0].can_prune_history(&k->b));
            x->blk[0].step_history_pruned(&c, &k->b);
        } else {
            x->blk[0].step_history_tail1(&c, &k->b);
        }
        CHECK(c.step_fail.empty());
        CHECK_LINT(x->b, &c);
        check_schemas(x->b, c);
        const auto ops = issued_ops(x->b, c);
        CHECK_EQ(std::count(ops.begin(), ops.end(), "nemo_tp4_key_merge"), 1);
    }
}

TEST(nemo_tp4_distributed_requires_resident_replicas) {
    for (int mode = 0; mode < 4; ++mode) {
        Tp4Options options(mode == 0, false, true);
        Geom g = sdsa_geom(false, 4, 0, mode == 1 ? 128 : 2048, 262144);
        if (mode == 2) g.kv_resident = 4096;
        Built x;
        if (mode == 3) x.b.undeclared.insert("nemo_tp4_key_merge");
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        CHECK_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_E_UNSUPPORTED);
    }
}

TEST(nemo_tp4_single_layer_scratch_cannot_overlap_previous_slices) {
    // MTP may own its own wire. A second layer sharing the same buffers
    // would extend every lifetime and hide an alias inside this loop.
    for (bool stripe : { false, true }) {
        Tp4Options options(stripe, false, !stripe);
        Geom g = sdsa_geom(false, 4, 3, 2048, 262144);
        Sdsa::Config cfg{};
        cfg.fp8_kv = true;
        cfg.prune_history = true;
        Built x;
        sdsa_encs(x.b, false);
        x.in = make_in(x.b, x.nm, g);
        x.w.in = x.in.a;
        x.w.out = decl_b(&x.b, "out", RAD_BF16, { g.max_tok, Sdsa::kEmbd });
        REQUIRE_EQ(Sdsa::declare_wire(&x.b, x.nm, g, &x.w), RAD_OK);
        REQUIRE_EQ(x.blk[0].declare(&x.b, x.nm, g, 5, x.w, "layers.5.attention", &x.caches, cfg), RAD_OK);
        const auto ranges = rad_fake::liveness(x.b);
        // The lint tracks one last write per whole buffer. Check the slices
        // explicitly: earlier rows must survive later writes to scratch.
        const auto scratch = stripe ?
            std::vector<rad_buf>{x.w.local_map, x.w.logical_bt, x.w.local_len, x.w.pairs, x.w.gathered} :
            std::vector<rad_buf>{x.w.row_cu, x.w.row_slots, x.w.row_lengths};
        for (auto buf : scratch) {
            REQUIRE(buf);
            CHECK(ranges[buf].hi >= ranges[x.w.slots].lo);
            CHECK(ranges[buf].hi >= ranges[x.w.length].lo);
        }
        auto k = kit(x.b, {1}, {512}, 65536);
        std::vector<std::vector<int32_t>> tables;
        set_group_pitches(x, k.get(), tables);
        RadCtx c;
        c.b = &x.b;
        c.batch = &k->b;
        x.in.issue(&c, k->b.n_tok);
        x.blk[0].step(&c, &k->b);
        CHECK(c.step_fail.empty());
        CHECK_LINT(x.b, &c);
    }
}
