#include "tp-internal.h"

namespace kunlun_backend {

// Match complete decode graphs, Layer segments and Row graphs with a one-token output.

struct SingleM1LayerPlan {
    int layer_idx = -1;
    // Attention block
    ggml_tensor * attn_add_t = nullptr;     // nullptr for layer 0
    ggml_tensor * attn_res_t = nullptr;     // residual input (embd for layer 0, prev ffn_add for layer l>0)
    const ggml_tensor * attn_norm_w = nullptr;
    float attn_eps = 0.0f;
    const kunlun::CommonQ4Weight * wq = nullptr;
    const kunlun::CommonQ4Weight * wk = nullptr;
    const kunlun::CommonQ4Weight * wv = nullptr;
    const kunlun::CommonQ4Weight * wwo = nullptr;
    const ggml_tensor * k_cache_t = nullptr;
    const ggml_tensor * v_cache_t = nullptr;
    const ggml_tensor * pos_t = nullptr;
    const ggml_tensor * kv_slot_t = nullptr;
    const ggml_tensor * v_slot_t = nullptr;
    const ggml_tensor * mask_t = nullptr;
    const ggml_tensor * fa_k_t = nullptr;
    float scale = 0.0f, freq_base = 0.0f, freq_scale = 0.0f;
    // FFN block
    ggml_tensor * ffn_add_t = nullptr;
    const ggml_tensor * ffn_norm_w = nullptr;
    float ffn_eps = 0.0f;
    const kunlun::CommonQ4Weight * wg = nullptr;
    const kunlun::CommonQ4Weight * wu = nullptr;
    const kunlun::CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
};

struct SingleM1GraphPlan {
    bool valid = false;
    int n_nodes = 0;
    std::vector<ggml_tensor *> key_nodes;
    std::vector<void *> key_ptrs;
    bool row = false;
    std::vector<const tensor_parts *> projections;
    const tensor_parts * output = nullptr;
    const ggml_tensor * out_ids = nullptr;
    bool gather_embedding = false;
    ggml_tensor * embd_t = nullptr;
    std::vector<SingleM1LayerPlan> layers;
    // Final norm + lm_head
    ggml_tensor * final_add_t = nullptr;
    ggml_tensor * final_norm_t = nullptr;
    const ggml_tensor * final_norm_w = nullptr;
    float final_eps = 0.0f;
    ggml_tensor * logits_t = nullptr;
    const kunlun::Q6KWeight * w_out = nullptr;
    // Optional post-norm GET_ROWS (row selection before lm_head)
    ggml_tensor * post_norm_get_rows = nullptr;
};

static bool single_m1_enabled() { return current().backend.fast_m1; }

static bool single_m1_debug() {
    return kunlun::device_config().trace >= 2;
}

bool single_m1_meta_op(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

const ggml_tensor * single_m1_root(const ggml_tensor * t) {
    while (t && t->view_src) t = t->view_src;
    return t;
}

bool single_m1_plain_f32(const ggml_tensor * t, int id) {
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    auto * buf = buffer_of(t);
    return buf && !buf->type->split && buf->type->id == id;
}

static bool single_m1_compile(backend_context * c, ggml_cgraph * graph, SingleM1GraphPlan & out, bool tail = false) {
    out = {};
    const int n_nodes = ggml_graph_n_nodes(graph);
    if (n_nodes < 20) return false;
    const int id = c->id;
    out.row = current().backend.row_graph;
    if (out.row && id != 0) return false;

    std::vector<int> cidx;
    cidx.reserve(n_nodes);
    for (int i = 0; i < n_nodes; ++i) {
        auto * t = ggml_graph_node(graph, i);
        if (single_m1_meta_op(t)) continue;
        if (t->op == GGML_OP_GET_ROWS && !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        cidx.push_back(i);
    }
    if (cidx.size() < 20) return false;

    auto fail = [&](const char * msg, size_t at) -> bool {
        if (single_m1_debug()) {
            const char * op = (at < cidx.size()) ? ggml_op_name(ggml_graph_node(graph, cidx[at])->op) : "EOF";
            const char * nm = (at < cidx.size()) ? ggml_graph_node(graph, cidx[at])->name : "";
            std::fprintf(stderr, "KUNLUN 1PD M1 decline at cidx[%zu/%zu] (%s %s): %s\n", at, cidx.size(), op, nm, msg);
            if (at >= 590) {
                for (size_t j = (at > 4 ? at - 4 : 0); j < cidx.size(); ++j) {
                    auto * nd = ggml_graph_node(graph, cidx[j]);
                    std::fprintf(stderr, "  cidx[%zu]: op=%s name=%s ne=[%lld,%lld] src0=%s src1=%s\n",
                        j, ggml_op_name(nd->op), nd->name, (long long)nd->ne[0], (long long)nd->ne[1],
                        nd->src[0]?nd->src[0]->name:"null", nd->src[1]?nd->src[1]->name:"null");
                }
            }
        }
        return false;
    };

    auto get_q4 = [&](const ggml_tensor * mm, int64_t exp_k, int64_t exp_n) -> const kunlun::CommonQ4Weight * {
        const auto * w = mm->src[0];
        if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
        auto * parts = static_cast<const tensor_parts *>(w->extra);
        if (out.row) {
            if (parts->rows[0] != exp_n / 2 || parts->rows[1] != exp_n / 2 ||
                !parts->common_weight[0] || !parts->common_weight[1]) return nullptr;
            out.projections.push_back(parts);
            return parts->common_weight[0].get();
        }
        if (parts->rows[id] != exp_n || !parts->common_weight[id]) return nullptr;
        // Validate the three FFN projections as a group below.
        if (exp_k == 4096 && exp_n == 4096 && !kunlun::m1_v7_weight_ready(*parts->common_weight[id])) return nullptr;
        return parts->common_weight[id].get();
    };

    size_t pos = 0;
    ggml_tensor * embd = ggml_graph_node(graph, cidx[pos]);
    out.gather_embedding = embd->op == GGML_OP_GET_ROWS;
    if (out.gather_embedding) {
        ++pos;
    } else if (embd->op == GGML_OP_RMS_NORM && current().backend.layer_graph) {
        embd = embd->src[0];
    } else {
        return fail("expected embedding or layer input", pos);
    }
    if (!embd || (embd->ne[1] != 1 && !tail && !(out.row && current().backend.fast_pp &&
        (embd->ne[1] == 128 || embd->ne[1] == 256 || embd->ne[1] == 512)))) return fail("batch size", pos);
    if (tail && (embd->ne[1] < 16 || embd->ne[1] > 512)) return false;
    const int M = (int)embd->ne[1];
    if (!single_m1_plain_f32(embd, id) || embd->ne[0] != 4096 ||
        embd->ne[2] != 1 || embd->ne[3] != 1) return fail("layer input layout", pos);
    out.embd_t = embd;

    ggml_tensor * prev_res = embd;
    ggml_tensor * prev_down = nullptr;
    int layer_idx = 0;

    while (pos + 11 < cidx.size()) {
        // Check if we reached final norm + logits (remaining <= 6 compute nodes)
        if (cidx.size() - pos <= 6) break;

        SingleM1LayerPlan lp{};
        lp.layer_idx = layer_idx;

        // 1. Attention Norm (Layer 0: RMS + MUL; Layer >0: ADD + RMS + MUL)
        ggml_tensor * rms = nullptr;
        ggml_tensor * mul = nullptr;
        if (layer_idx == 0) {
            rms = ggml_graph_node(graph, cidx[pos]);
            mul = ggml_graph_node(graph, cidx[pos + 1]);
            if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) return fail("L0 rms+mul", pos);
            if (rms->src[0] != prev_res) return fail("L0 rms src", pos);
            lp.attn_add_t = nullptr;
            lp.attn_res_t = prev_res;
            pos += 2;
        } else {
            ggml_tensor * add = ggml_graph_node(graph, cidx[pos]);
            rms = ggml_graph_node(graph, cidx[pos + 1]);
            mul = ggml_graph_node(graph, cidx[pos + 2]);
            if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) return fail("L>0 add+rms+mul", pos);
            if (!((add->src[0] == prev_down && add->src[1] == prev_res) || (add->src[1] == prev_down && add->src[0] == prev_res)))
                return fail("L>0 add inputs", pos);
            if (rms->src[0] != add) return fail("L>0 rms src", pos + 1);
            if (!single_m1_plain_f32(add, id) || ggml_nelements(add) != 4096 * M || add->view_src) return fail("L>0 add layout", pos);
            lp.attn_add_t = add;
            lp.attn_res_t = prev_res;
            prev_res = add;
            pos += 3;
        }
        const ggml_tensor * anw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!anw || !single_m1_plain_f32(anw, id) || ggml_nelements(anw) != 4096) return fail("attn norm_w", pos);
        if (ggml_nelements(rms) != 4096 * M || ggml_nelements(mul) != 4096 * M || rms->view_src || mul->view_src) return fail("attn norm shape", pos);
        lp.attn_norm_w = anw;
        std::memcpy(&lp.attn_eps, rms->op_params, sizeof(lp.attn_eps));

        // 2. QKV (3 MUL_MAT) + 2 ROPE + 2 SET_ROWS + FLASH_ATTN_EXT + WO MUL_MAT = 9 compute nodes
        if (pos + 9 > cidx.size()) return fail("attn body len", pos);
        ggml_tensor * mms[3] = {}, * ropes[2] = {}, * sets[2] = {};
        int n_mm = 0, n_rope = 0, n_set = 0;
        for (int k = 0; k < 7; ++k) {
            auto * nd = ggml_graph_node(graph, cidx[pos + k]);
            if (nd->op == GGML_OP_MUL_MAT) { if (n_mm >= 3) return fail("too many mm", pos + k); mms[n_mm++] = nd; }
            else if (nd->op == GGML_OP_ROPE) { if (n_rope >= 2) return fail("too many rope", pos + k); ropes[n_rope++] = nd; }
            else if (nd->op == GGML_OP_SET_ROWS) { if (n_set >= 2) return fail("too many set_rows", pos + k); sets[n_set++] = nd; }
            else return fail("unexpected op in QKV/RoPE/KV", pos + k);
        }
        if (n_mm != 3 || n_rope != 2 || n_set != 2) return fail("QKV/RoPE/KV counts", pos);
        ggml_tensor * fa = ggml_graph_node(graph, cidx[pos + 7]);
        ggml_tensor * wo = ggml_graph_node(graph, cidx[pos + 8]);
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || wo->op != GGML_OP_MUL_MAT) return fail("expected FA + WO", pos + 7);
        pos += 9;

        const ggml_tensor * fa_q_root = single_m1_root(fa->src[0]);
        ggml_tensor * rope_q = (fa_q_root == ropes[0]) ? ropes[0] : (fa_q_root == ropes[1] ? ropes[1] : nullptr);
        ggml_tensor * rope_k = (rope_q == ropes[0]) ? ropes[1] : ropes[0];
        if (!rope_q) return fail("rope_q match", pos);
        ggml_tensor * set_k = (single_m1_root(sets[0]->src[0]) == rope_k) ? sets[0] :
                              (single_m1_root(sets[1]->src[0]) == rope_k ? sets[1] : nullptr);
        ggml_tensor * set_v = (set_k == sets[0]) ? sets[1] : sets[0];
        if (!set_k) return fail("set_k match", pos);

        ggml_tensor * mm_q = nullptr, * mm_k = nullptr, * mm_v = nullptr;
        const ggml_tensor * rq_s = single_m1_root(rope_q->src[0]);
        const ggml_tensor * rk_s = single_m1_root(rope_k->src[0]);
        const ggml_tensor * sv_s = single_m1_root(set_v->src[0]);
        for (int m = 0; m < 3; ++m) {
            if (mms[m] == rq_s) mm_q = mms[m];
            else if (mms[m] == rk_s) mm_k = mms[m];
            else if (mms[m] == sv_s) mm_v = mms[m];
        }
        if (!mm_q || !mm_k || !mm_v) return fail("QKV root match", pos);
        if (mm_q->src[1] != mul || mm_k->src[1] != mul || mm_v->src[1] != mul) return fail("QKV input match", pos);
        if (single_m1_root(wo->src[1]) != fa) return fail("WO input match", pos);
        if (!single_m1_plain_f32(wo, id) || wo->ne[0] != 4096 || wo->ne[1] != M) return fail("WO shape", pos);

        lp.wq = get_q4(mm_q, 4096, 4096);
        lp.wk = get_q4(mm_k, 4096, 4096);
        lp.wv = get_q4(mm_v, 4096, 4096);
        lp.wwo = get_q4(wo, 4096, 4096);
        if (!lp.wq || !lp.wk || !lp.wv || !lp.wwo) return fail("QKV/WO V7 weight", pos);

        const auto * pos_t = rope_q->src[1];
        if (!pos_t || rope_k->src[1] != pos_t || pos_t->type != GGML_TYPE_I32 || pos_t->ne[0] != M) return fail("pos_t", pos);
        if (rope_q->src[2] || rope_k->src[2] || rope_q->op_params[1] != 128 || rope_q->op_params[2] != 0 || rope_q->op_params[15] != 0)
            return fail("rope params", pos);
        float ext = 0.0f, mb = 0.0f, cap = 0.0f;
        std::memcpy(&lp.freq_base, rope_q->op_params + 5, 4);
        std::memcpy(&lp.freq_scale, rope_q->op_params + 6, 4);
        std::memcpy(&ext, rope_q->op_params + 7, 4);
        if (ext != 0.0f) return fail("rope YaRN", pos);

        const auto * kc = set_k, * vc = set_v;
        const auto * ks = set_k->src[1], * vs = set_v->src[1];
        if (!kc || !vc || !ks || !vs || ks->type != vs->type || ks->ne[0] != M || vs->ne[0] != M ||
            kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 ||
            kc->ne[0] != 4096 || vc->ne[0] != 4096) return fail("kv cache shape", pos);
        if (fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4]) return fail("fa kv match", pos);
        if (fa->ne[0] != 128 || fa->ne[1] != 32 || fa->ne[2] != M || fa->ne[3] != 1) return fail("fa shape H=32", pos);
        std::memcpy(&lp.scale, fa->op_params, 4);
        std::memcpy(&mb, (const char *)fa->op_params + 4, 4);
        std::memcpy(&cap, (const char *)fa->op_params + 8, 4);
        if (mb != 0.0f || cap != 0.0f) return fail("fa alibi/softcap", pos);
        lp.k_cache_t = kc;
        lp.v_cache_t = vc;
        lp.pos_t = pos_t;
        lp.kv_slot_t = ks;
        lp.v_slot_t = vs;
        lp.mask_t = fa->src[3];
        lp.fa_k_t = fa->src[1];

        // 3. FFN block: [optional 2 identity GET_ROWS on last layer when M=1] + ADD + RMS_NORM + MUL + Gate + Up + GLU + Down
        ggml_tensor * exp_wo = wo;
        ggml_tensor * exp_res = prev_res;
        if (pos + 9 <= cidx.size() &&
            ggml_graph_node(graph, cidx[pos])->op == GGML_OP_GET_ROWS &&
            ggml_graph_node(graph, cidx[pos + 1])->op == GGML_OP_GET_ROWS) {
            ggml_tensor * g0 = ggml_graph_node(graph, cidx[pos]);
            ggml_tensor * g1 = ggml_graph_node(graph, cidx[pos + 1]);
            if (g0->ne[0] == 4096 && g0->ne[1] == 1 && g1->ne[0] == 4096 && g1->ne[1] == 1 &&
                ((g0->src[0] == wo && g1->src[0] == prev_res) || (g0->src[0] == prev_res && g1->src[0] == wo))) {
                if (out.row || tail) {
                    if ((out.row && layer_idx != 31) || !g0->src[1] || g0->src[1] != g1->src[1]) return fail("output ids", pos);
                    out.out_ids = g0->src[1];
                }
                exp_wo  = (g0->src[0] == wo) ? g0 : g1;
                exp_res = (g0->src[0] == wo) ? g1 : g0;
                pos += 2;
            }
        }
        if (pos + 7 > cidx.size()) return fail("ffn len", pos);
        ggml_tensor * fadd = ggml_graph_node(graph, cidx[pos]);
        ggml_tensor * frms = ggml_graph_node(graph, cidx[pos + 1]);
        ggml_tensor * fmul = ggml_graph_node(graph, cidx[pos + 2]);
        ggml_tensor * fm0  = ggml_graph_node(graph, cidx[pos + 3]);
        ggml_tensor * fm1  = ggml_graph_node(graph, cidx[pos + 4]);
        ggml_tensor * fglu = ggml_graph_node(graph, cidx[pos + 5]);
        ggml_tensor * fdn  = ggml_graph_node(graph, cidx[pos + 6]);
        if (fadd->op != GGML_OP_ADD || frms->op != GGML_OP_RMS_NORM || fmul->op != GGML_OP_MUL ||
            fm0->op != GGML_OP_MUL_MAT || fm1->op != GGML_OP_MUL_MAT ||
            fglu->op != GGML_OP_GLU || fdn->op != GGML_OP_MUL_MAT) return fail("ffn op seq", pos);
        if (!((fadd->src[0] == exp_wo && fadd->src[1] == exp_res) || (fadd->src[1] == exp_wo && fadd->src[0] == exp_res)))
            return fail("ffn add inputs", pos);
        if (frms->src[0] != fadd) return fail("ffn rms src", pos + 1);
        const ggml_tensor * fnw = (fmul->src[0] == frms) ? fmul->src[1] : (fmul->src[1] == frms ? fmul->src[0] : nullptr);
        if (!fnw || !single_m1_plain_f32(fnw, id) || ggml_nelements(fnw) != 4096) return fail("ffn norm_w", pos + 2);
        const int rows = out.out_ids ? 1 : M;
        if (!single_m1_plain_f32(fadd, id) || ggml_nelements(fadd) != 4096 * rows || fadd->view_src) return fail("ffn add layout", pos);
        if (*glu_reason(fglu) || fglu->view_src || fglu->ne[0] != 11008 || fglu->ne[1] != rows) return fail("ffn glu shape", pos + 5);
        if (fm0->src[1] != fmul || fm1->src[1] != fmul || fdn->src[1] != fglu) return fail("ffn wire", pos + 3);
        bool sw = (fglu->src[0] == fm1);
        if (fglu->src[0] != (sw ? fm1 : fm0) || fglu->src[1] != (sw ? fm0 : fm1)) return fail("ffn glu inputs", pos + 5);
        lp.wg = get_q4(fm0, 4096, 11008);
        lp.wu = get_q4(fm1, 4096, 11008);
        lp.wd = get_q4(fdn, 11008, 4096);
        if (!lp.wg || !lp.wu || !lp.wd || (!out.row && !kunlun::m1_1pd_ffn_ready(*lp.wg, *lp.wu, *lp.wd)))
            return fail("ffn decode layout", pos + 3);
        if (!single_m1_plain_f32(fdn, id) || fdn->ne[0] != 4096 || fdn->ne[1] != rows) return fail("down shape", pos + 6);

        lp.ffn_add_t = fadd;
        lp.ffn_norm_w = fnw;
        std::memcpy(&lp.ffn_eps, frms->op_params, sizeof(lp.ffn_eps));
        lp.swap_glu = sw;

        out.layers.push_back(lp);
        prev_res = fadd;
        prev_down = fdn;
        ++layer_idx;
        pos += 7;
        if (layer_idx >= 64) return fail("too many layers", pos);
    }

    if (out.layers.empty()) return fail("no layers matched", pos);
    if (tail && (!out.out_ids || out.layers.back().ffn_add_t->ne[1] != 1)) return false;

    // 4. Final ADD + RMS_NORM + MUL + [optional GET_ROWS] + Q6_K MUL_MAT
    if (pos + 1 == cidx.size() && current().backend.layer_graph && out.gather_embedding && layer_idx < 32) {
        auto * add = ggml_graph_node(graph, cidx[pos]);
        if (add->op != GGML_OP_ADD || !single_m1_plain_f32(add, id) || ggml_nelements(add) != 4096 ||
            !((add->src[0] == prev_down && add->src[1] == prev_res) ||
              (add->src[1] == prev_down && add->src[0] == prev_res))) return fail("layer boundary", pos);
        out.final_add_t = add;
        out.valid = true;
        return true;
    }
    if (pos + 4 > cidx.size()) return fail("final block len", pos);
    ggml_tensor * ladd = ggml_graph_node(graph, cidx[pos]);
    ggml_tensor * lrms = ggml_graph_node(graph, cidx[pos + 1]);
    ggml_tensor * lmul = ggml_graph_node(graph, cidx[pos + 2]);
    if (ladd->op != GGML_OP_ADD || lrms->op != GGML_OP_RMS_NORM || lmul->op != GGML_OP_MUL) return fail("final add+rms+mul", pos);
    if (!((ladd->src[0] == prev_down && ladd->src[1] == prev_res) || (ladd->src[1] == prev_down && ladd->src[0] == prev_res)))
        return fail("final add inputs", pos);
    if (lrms->src[0] != ladd) return fail("final rms src", pos + 1);
    const ggml_tensor * lnw = (lmul->src[0] == lrms) ? lmul->src[1] : (lmul->src[1] == lrms ? lmul->src[0] : nullptr);
    if (!lnw || !single_m1_plain_f32(lnw, id) || ggml_nelements(lnw) != 4096) return fail("final norm_w", pos + 2);
    if (!single_m1_plain_f32(ladd, id) || !single_m1_plain_f32(lmul, id) || ggml_nelements(ladd) != 4096) return fail("final layout", pos);
    pos += 3;

    ggml_tensor * logits_in = lmul;
    if (pos < cidx.size() && ggml_graph_node(graph, cidx[pos])->op == GGML_OP_GET_ROWS) {
        // Rare case: output row gather on final_norm
        ggml_tensor * gr = ggml_graph_node(graph, cidx[pos]);
        if (gr->src[0] != lmul || gr->ne[0] != 4096 || gr->ne[1] != 1) return fail("post-norm get_rows", pos);
        out.post_norm_get_rows = gr;
        logits_in = gr;
        ++pos;
    }
    if (pos + 1 != cidx.size()) return fail("extra trailing nodes", pos);
    ggml_tensor * logits = ggml_graph_node(graph, cidx[pos]);
    if (logits->op != GGML_OP_MUL_MAT || logits->src[1] != logits_in) return fail("logits mm", pos);
    const auto * w_out_t = logits->src[0];
    if (!w_out_t || !use_q6(w_out_t) || !w_out_t->extra || w_out_t->ne[0] != 4096 || w_out_t->ne[1] != 32000)
        return fail("logits Q6_K weight", pos);
    auto * out_parts = static_cast<const tensor_parts *>(w_out_t->extra);
    if (!out_parts->q6 || !out_parts->q6_weight[id]) return fail("logits q6_weight missing", pos);
    if (!single_m1_plain_f32(logits, id) || (uintptr_t)logits->data % 256 != 0 || logits->ne[0] != 32000 || logits->ne[1] != 1)
        return fail("logits output layout", pos);

    out.final_add_t = ladd;
    out.final_norm_t = lmul;
    out.final_norm_w = lnw;
    std::memcpy(&out.final_eps, lrms->op_params, sizeof(out.final_eps));
    out.logits_t = logits;
    if (out.row) {
        if (layer_idx != 32 || out.projections.size() != 224 || (M > 1 && !out.out_ids) ||
            out.post_norm_get_rows || out_parts->rows[0] != 16128 || out_parts->rows[1] != 15872 ||
            !out_parts->q6_weight[1]) return fail("row graph layout", pos);
        out.output = out_parts;
    }
    out.w_out = out_parts->q6_weight[id].get();
    out.n_nodes = n_nodes;
    out.key_nodes = {embd, out.layers[0].ffn_add_t, out.layers.back().ffn_add_t, ladd, logits};
    out.key_ptrs = {embd->data, out.layers[0].ffn_add_t->data, out.layers.back().ffn_add_t->data, ladd->data, logits->data,
                    out.layers[0].k_cache_t->data, out.layers[0].v_cache_t->data, out.layers[0].pos_t->data, out.layers[0].kv_slot_t->data};
    out.valid = true;
    return true;
}

static bool single_m1_cache_matches(const SingleM1GraphPlan & p, ggml_cgraph * graph) {
    if (!p.valid || current().backend.layer_graph || p.row || !p.gather_embedding || !p.logits_t || ggml_graph_n_nodes(graph) != p.n_nodes) return false;
    // Graph arenas can be recycled across a prompt and a decode step.
    if (p.embd_t->op != GGML_OP_GET_ROWS || ggml_nelements(p.embd_t) != 4096) return false;
    if (p.embd_t->data != p.key_ptrs[0] ||
        p.layers[0].ffn_add_t->data != p.key_ptrs[1] ||
        p.layers.back().ffn_add_t->data != p.key_ptrs[2] ||
        p.final_add_t->data != p.key_ptrs[3] ||
        p.logits_t->data != p.key_ptrs[4] ||
        p.layers[0].k_cache_t->data != p.key_ptrs[5] ||
        p.layers[0].v_cache_t->data != p.key_ptrs[6] ||
        p.layers[0].pos_t->data != p.key_ptrs[7] ||
        p.layers[0].kv_slot_t->data != p.key_ptrs[8]) return false;
    // Spot-check first & last compute nodes in graph still equal compiled pointers
    if (ggml_graph_node(graph, p.n_nodes - 1) != p.logits_t) return false;
    return true;
}


// Row weights remain available to the ordinary executor. Pack the two reductions
// by input columns once so the head and SwiGLU results stay on their owning PD.
struct RowGraph {
    TPGroupExecutor exec{};
    ggml_tensor embed[2]{}, norms[65]{}, kv[2][64]{};
    std::unique_ptr<kunlun::Buffer> remote_embed, remote_norm, cache[2], staging;
    std::unique_ptr<kunlun::CommonQ4Weight> reduction[2][64];
    uint64_t generation[224][2]{};
    const void * norm_src[65]{};
    void * cache_src[64]{};
    buffer_context * owner = nullptr;
    kernel scatter;
    int dirty_end = 0;
    int next = 0;
    size_t invalidations = 0;
    bool prepared = false;

    static const ggml_tensor * norm(const SingleM1GraphPlan & p, int i) {
        if (i == 64) return p.final_norm_w;
        return i % 2 ? p.layers[i/2].ffn_norm_w : p.layers[i/2].attn_norm_w;
    }

    bool matches(const SingleM1GraphPlan & p) const {
        for (int i = 0; i < 224; ++i) {
            for (int d = 0; d < 2; ++d) {
                if (generation[i][d] != p.projections[i]->common_weight[d]->generation()) return false;
            }
        }
        for (int i = 0; i < 65; ++i) if (norm_src[i] != norm(p, i)->data) return false;
        return true;
    }

    bool prepare(const SingleM1GraphPlan & p) {
        remote_embed.reset(new kunlun::Buffer(1, 512 * 16384));
        remote_norm.reset(new kunlun::Buffer(1, 65 * 16384));
        staging.reset(new kunlun::Buffer(0, 512 * 4096));
        for (int i = 0; i < 65; ++i) {
            norm_src[i] = norm(p, i)->data;
            norms[i].data = (char *)remote_norm->data() + i * 16384;
            kunlun::peer_completed(1, norms[i].data, 0, norm_src[i], 16384);
        }
        for (int d = 0; d < 2; ++d) {
            cache[d].reset(new kunlun::Buffer(d, 64ULL * 1024 * 4096));
            for (int i = 0; i < 64; ++i) kv[d][i].data = (char *)cache[d]->data() + i * 1024 * 4096;
            for (int i = 0; i < 224; ++i) {
                const auto & w = *p.projections[i];
                generation[i][d] = w.common_weight[d]->generation();
                if (i % 7 != 3 && i % 7 != 6) {
                    if (!w.common_weight[d]->v7_wave60()) return false;
                    continue;
                }
                const int k = w.k / 2;
                const size_t stride = ggml_row_size(GGML_TYPE_Q4_0, k);
                if (w.original.size() != 4096 * 2 * stride) return false;
                std::vector<char> shard(4096 * stride);
                for (int r = 0; r < 4096; ++r) {
                    std::memcpy(shard.data() + r * stride, w.original.data() + (2*r + d) * stride, stride);
                }
                auto & packed = reduction[d][2*(i/7) + (i%7 == 6)];
                const std::string name = "blk." + std::to_string(i/7) +
                    (i%7 == 6 ? ".ffn_down.weight" : ".attn_output.weight");
                packed.reset(new kunlun::CommonQ4Weight(d, k, 4096, nullptr, 0, name.c_str()));
                packed->upload(shard.data(), shard.size());
                if (!packed->v7_wave60()) return false;
            }
        }
        return true;
    }

    void bind(const SingleM1GraphPlan & p) {
        auto & fp = exec.full_decode;
        fp.n_subgraphs = 65;
        fp.groups.resize(65);
        for (int d = 0; d < 2; ++d) {
            embed[d].data = d ? remote_embed->data() : p.embd_t->data;
            for (int i = 0; i < 65; ++i) fp.groups[i].norm_w_t[d] = d ? &norms[i] : norm(p, i);
            for (int l = 0; l < 32; ++l) {
                auto & a = fp.groups[2*l];
                auto & f = fp.groups[2*l+1];
                const auto & lp = p.layers[l];
                auto w = [&](int j) { return p.projections[7*l+j]->common_weight[d].get(); };
                a.embd_t[d] = &embed[d];
                a.layer_idx = f.ffn_layer_idx = l;
                a.wq[d] = w(0);
                a.wk[d] = w(1);
                a.wv[d] = w(2);
                a.wwo[d] = reduction[d][2*l].get();
                a.k_cache_t[d] = &kv[d][2*l];
                a.v_cache_t[d] = &kv[d][2*l+1];
                a.scale = lp.scale;
                a.freq_base = lp.freq_base;
                a.freq_scale = lp.freq_scale;
                a.eps = lp.attn_eps;
                f.wg[d] = w(4);
                f.wu[d] = w(5);
                f.wd[d] = reduction[d][2*l+1].get();
                f.swap_glu = lp.swap_glu;
                f.eps = lp.ffn_eps;
                if (!prepared && p.embd_t->ne[1] == 1) {
                    kunlun::m1_prepare_qkv1_tp(exec.m1[d], d, l, a.wq[d], a.wk[d], a.wv[d]);
                }
            }
            auto & lm = fp.groups.back();
            lm.logits_t = p.logits_t;
            lm.w_out[d] = p.output->q6_weight[d].get();
            lm.eps = p.final_eps;
            if (!prepared && p.embd_t->ne[1] == 1) kunlun::m1_prepare_tp_lmhead(exec.m1[d], d, *lm.w_out[d]);
        }
        if (p.embd_t->ne[1] == 1) prepared = true;
    }

    void prefill(int m, int out_row) {
        kunlun::TPPPrefillRunSpec run{};
        kunlun::PPPrefillLayerSpec layers[2][32]{};
        auto & groups = exec.full_decode.groups;
        run.M = m;
        run.attn_scale = groups[0].scale;
        run.n_layers = 32;
        for (int d = 0; d < 2; ++d) {
            run.embd_f32[d] = embed[d].data;
            run.layers[d] = layers[d];
            for (int l = 0; l < 32; ++l) {
                const auto & a = groups[2*l];
                const auto & f = groups[2*l+1];
                auto & sp = layers[d][l];
                sp.attn_norm_w = a.norm_w_t[d]->data;
                sp.attn_eps = a.eps;
                sp.wq = a.wq[d];
                sp.wk = a.wk[d];
                sp.wv = a.wv[d];
                sp.wwo = a.wwo[d];
                sp.k_cache = a.k_cache_t[d]->data;
                sp.v_cache = a.v_cache_t[d]->data;
                sp.ffn_norm_w = f.norm_w_t[d]->data;
                sp.ffn_eps = f.eps;
                sp.wg = f.wg[d];
                sp.wu = f.wu[d];
                sp.wd = f.wd[d];
                sp.swap_glu = f.swap_glu;
                sp.attn_only = l == 31;
            }
        }
        kunlun::tp_pp_prefill_execute(exec.pp[0], exec.pp[1], run);
        auto & f = groups[63];
        auto & lm = groups[64];
        tp_run_pp_tail(&exec, run, out_row, f.norm_w_t, f.eps, f.wg, f.wu, f.swap_glu,
                       f.wd, lm.norm_w_t, lm.eps, lm.w_out, lm.logits_t, true);
    }
};

bool v7_indices(const ggml_tensor * t, int start, int m) {
    if (m < 1 || m > 512 || start < 0 || start > INT_MAX - m) return false;
    if (!t || !ggml_is_contiguous(t) || ggml_nelements(t) != m ||
        (t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_I64)) return false;
    int64_t raw[512]{};
    ggml_backend_tensor_get(t, raw, 0, ggml_nbytes(t));
    for (int i = 0; i < m; ++i) {
        int32_t v;
        std::memcpy(&v, (char *)raw + 4*i, 4);
        if ((t->type == GGML_TYPE_I32 ? v : raw[i]) != start + i) return false;
    }
    return true;
}

bool v7_causal_mask(const ggml_tensor * mask, int pos, int m) {
    if (m < 1 || m > 512 || pos < 0 || pos > 4096 - m) return false;
    if (!mask || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
        mask->ne[0] < pos + m || mask->ne[0] > 4096 || mask->ne[1] < m ||
        mask->ne[2] != 1 || mask->ne[3] != 1) return false;
    std::vector<uint16_t> values(mask->ne[0] * m);
    ggml_backend_tensor_get(mask, values.data(), 0, values.size()*2);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < mask->ne[0]; ++j) {
            if (values[r*mask->ne[0]+j] != (j <= pos + r ? 0 : 0xfc00)) return false;
        }
    }
    return true;
}

static bool v7_layer_inputs(const SingleM1GraphPlan & p, int pos, int m) {
    const auto & first = p.layers.front();
    const auto * mask = first.mask_t;
    if (!v7_causal_mask(mask, pos, m)) return false;
    for (const auto & l : p.layers) {
        if (l.mask_t != mask || l.pos_t != first.pos_t || l.kv_slot_t != first.kv_slot_t ||
            l.v_slot_t != first.v_slot_t || l.freq_base != 10000.f || l.freq_scale != 1.f ||
            l.scale != first.scale || l.fa_k_t->ne[1] != mask->ne[0]) return false;
        for (auto * t : {l.k_cache_t, l.v_cache_t}) {
            if (t->nb[1] != 8192 || t->ne[1] < pos+m || t->ne[2] != 1 || t->ne[3] != 1)
                return false;
        }
    }
    return true;
}

// The two F16 shards are the live cache. Reassemble their prefix only at
// a buffer boundary (state export, copy, restore or an ordinary graph).
// The buffer owns a reference until materialization or an explicit clear.
void row_kv_release(buffer_context * buffer, bool discard) {
    if (!buffer || !buffer->row_kv) return;
    auto & row = *buffer->row_kv;
    if (!discard) {
        for (int i = 0; i < 64; ++i) {
            for (int start = 0; start < row.dirty_end; start += 512) {
                const int count = std::min(512, row.dirty_end - start);
                auto * dst = (char *)row.cache_src[i] + start * 8192;
                auto * local = (char *)row.kv[0][i].data + start * 4096;
                auto * peer = (char *)row.kv[1][i].data + start * 4096;
                kunlun::copy_rows(row.scatter, 0, dst, local, 1024, count, 2048, 0);
                kunlun::peer_completed(0, row.staging->data(), 1, peer, count * 4096);
                kunlun::copy_rows(row.scatter, 0, dst, row.staging->data(), 1024, count, 2048, 1024);
                kunlun::m1_wait_device(0);
                kunlun::kv_max_invalidate(0, dst, count * 8192);
            }
        }
    }
    row.owner = nullptr;
    row.next = row.dirty_end = 0;
    buffer->row_kv.reset();
}

bool row_try_execute(backend_context * c, ggml_cgraph * graph) {
    if (!current().backend.fast_m1 || !current().backend.row_graph) return false;
    std::unique_lock<std::recursive_mutex> lock(runtime_mutex);
    SingleM1GraphPlan p;
    if (!single_m1_compile(c, graph, p) || !p.row || !p.output) return false;
    const int m = (int)p.embd_t->ne[1];
    const auto & first = p.layers.front();
    auto fail = [&](const char * why) {
        if (single_m1_debug()) std::fprintf(stderr, "KUNLUN Row decline: %s\n", why);
        return false;
    };
    int32_t pos = 0, out_row = 0;
    if (m == 1) {
        // Reuse scalar inputs uploaded to PD0, as in Tensor decode.
        auto scalar = [](const ggml_tensor * t, int64_t & value) {
            if (!t || (t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_I64) ||
                ggml_nelements(t) != 1 || !ggml_is_contiguous(t)) return false;
            const size_t bytes = ggml_nbytes(t);
            auto * buffer = buffer_of(t);
            if (buffer && buffer->type->id == 0 && (t->flags & GGML_TENSOR_FLAG_INPUT) &&
                g_pd0_small_h2d.lookup(t->data, bytes, value)) return true;
            value = 0;
            ggml_backend_tensor_get(t, &value, 0, bytes);
            return true;
        };
        int64_t p0, k, v;
        if (!scalar(first.pos_t, p0) || !scalar(first.kv_slot_t, k) || !scalar(first.v_slot_t, v) ||
            p0 < 0 || p0 >= 1024 || k != p0 || v != p0) return fail("positions");
        pos = (int32_t)p0;
    } else if (!v7_indices(first.pos_t, pos, m) || !v7_indices(first.kv_slot_t, pos, m) ||
               !v7_indices(first.v_slot_t, pos, m)) return fail("positions");
    if (p.out_ids) {
        if (p.out_ids->type != GGML_TYPE_I32 || ggml_nelements(p.out_ids) != 1) return false;
        ggml_backend_tensor_get(p.out_ids, &out_row, 0, 4);
        if (out_row < 0 || out_row >= m) return false;
    }
    if (!v7_layer_inputs(p, pos, m)) return fail("layer inputs");
    auto * owner = current().weights.pp_w4() ? buffer_of(first.k_cache_t) : nullptr;
    if (owner) {
        for (const auto & l : p.layers) {
            if (buffer_of(l.k_cache_t) != owner || buffer_of(l.v_cache_t) != owner) return fail("KV buffers");
        }
        if (pos && owner->row_kv != c->row_graph) return fail("KV owner");
        if (owner->row_kv != c->row_graph) row_kv_release(owner);
    }
    if (pos && (!c->row_graph || c->row_graph->next != pos ||
        c->row_graph->invalidations != kunlun::kv_max_statistics(0).invalidations)) return fail("discontinuous KV");
    if (!c->row_graph || !c->row_graph->matches(p)) {
        if (pos) return false;
        if (c->row_graph) row_kv_release(c->row_graph->owner);
        c->row_graph.reset();
        try {
            auto fresh = std::make_shared<RowGraph>();
            if (!fresh->prepare(p)) return fail("row weight layout");
            c->row_graph = std::move(fresh);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "KUNLUN Row workspace unavailable: %s\n", e.what());
            return false;
        }
    }
    auto & row = *c->row_graph;
    if (row.owner && row.owner != owner) row_kv_release(row.owner);
    for (int i = 0; i < 64; ++i) {
        const auto & l = p.layers[i/2];
        void * addr = (i%2 ? l.v_cache_t : l.k_cache_t)->data;
        if (row.cache_src[i] != addr) {
            if (pos) return fail("cache changed");
            if (row.owner) row_kv_release(row.owner);
        }
        row.cache_src[i] = addr;
    }
    row.bind(p);
    get_rows_compute(c, p.embd_t);
    kunlun::peer_completed(1, row.embed[1].data, 0, p.embd_t->data, m * 16384);
    if (single_m1_debug()) std::fprintf(stderr, "KUNLUN Row fused M=%d pos=%d\n", m, pos);
    if (m > 1) {
        lock.unlock();
        row.prefill(m, out_row);
        lock.lock();
    } else {
        // PD1 may acquire runtime_mutex while seeding attention peaks.
        lock.unlock();
        tp_run_decode(&row.exec, pos, true);
        lock.lock();
    }

    if (owner) {
        owner->row_kv = c->row_graph;
        row.owner = owner;
        row.next = pos + m;
        row.dirty_end = std::max(row.dirty_end, row.next);
        row.invalidations = kunlun::kv_max_statistics(0).invalidations;
        return true;
    }
    // Keep the ordinary Row KV tensors coherent for state export and fallback.
    const int64_t slot = pos;
    for (int i = 0; i < 64; ++i) {
        const auto & l = p.layers[i/2];
        void * base = (i%2 ? l.v_cache_t : l.k_cache_t)->data;
        char * dst = (char *)base + pos * 8192;
        const char * local = (char *)row.kv[0][i].data + pos * 4096;
        const char * remote = (char *)row.kv[1][i].data + pos * 4096;
        kunlun::copy_rows(c->gather, 0, dst, local, 1024, m, 2048, 0);
        if (m == 1) {
            kunlun::m1_peer_copy_direct(0, dst + 4096, 1, remote, 4096);
            kunlun::kv_max_mark_rows(0, base, &slot, 1);
        } else {
            kunlun::peer_completed(0, row.staging->data(), 1, remote, m * 4096);
            kunlun::copy_rows(c->gather, 0, dst, row.staging->data(), 1024, m, 2048, 1024);
            kunlun::m1_wait_device(0);
            kunlun::kv_max_invalidate(0, base, m * 8192);
        }
    }
    kunlun::m1_wait_device(0);
    row.next = pos + m;
    row.invalidations = kunlun::kv_max_statistics(0).invalidations;
    return true;
}

bool layer_pp_tail(backend_context * c, ggml_cgraph * graph, const ggml_tensor * wo, const ggml_tensor * res) {
    SingleM1GraphPlan p;
    if (current().backend.row_graph || !single_m1_enabled() || !single_m1_compile(c, graph, p, true) ||
        !p.logits_t || p.post_norm_get_rows || !p.out_ids || p.out_ids->type != GGML_TYPE_I32 ||
        ggml_nelements(p.out_ids) != 1) return false;
    const auto & last = p.layers.back();
    const auto * add = last.ffn_add_t;
    if (add->src[0]->op != GGML_OP_GET_ROWS || add->src[1]->op != GGML_OP_GET_ROWS ||
        !((add->src[0]->src[0] == wo && add->src[1]->src[0] == res) ||
          (add->src[1]->src[0] == wo && add->src[0]->src[0] == res))) return false;
    int32_t row;
    ggml_backend_tensor_get(p.out_ids, &row, 0, sizeof(row));
    if (row < 0 || row >= wo->ne[1] || row >= res->ne[1]) return false;
    const auto * partial = (const float *)wo->data + row * 4096;
    const auto * residual = (const float *)res->data + row * 4096;
    void * down = kunlun::m1_partial_buf(c->m1, c->id);
    kunlun::m1_submit_1pd_ffn(c->m1, c->id, last.layer_idx, add->data, partial, residual,
        kunlun::m1_cache_norm_w(c->m1, c->id, 2 * last.layer_idx + 1, last.ffn_norm_w->data),
        last.ffn_eps, last.wg, last.wu, last.swap_glu, down, last.wd);
    kunlun::m1_submit_1pd_final_lmhead(c->m1, c->id, nullptr, nullptr, down, add->data,
        kunlun::m1_cache_norm_w(c->m1, c->id, 64, p.final_norm_w->data),
        p.final_eps, p.logits_t->data, *p.w_out);
    kunlun::m1_wait_device(c->id);
    if (single_m1_debug()) std::fprintf(stderr, "KUNLUN Layer fused tail row=%d\n", row);
    return true;
}

void single_m1_destroy(backend_context * c) {
    delete c->m1_plan_ptr;
    c->m1_plan_ptr = nullptr;
    c->m1_plan_graph = nullptr;
}

bool single_m1_try_execute(backend_context * c, ggml_cgraph * graph) {
    if (!single_m1_enabled()) return false;
    if (!c->m1_plan_ptr) c->m1_plan_ptr = new SingleM1GraphPlan{};
    if (c->m1_plan_graph != graph || !single_m1_cache_matches((*c->m1_plan_ptr), graph)) {
        c->m1_plan_graph = graph;
        if (!single_m1_compile(c, graph, (*c->m1_plan_ptr))) {
            return false;
        }
        if (single_m1_debug()) {
            std::fprintf(stderr, "KUNLUN 1PD M1 compiled %zu layers on PD%d (post_gr=%d)\n",
                         (*c->m1_plan_ptr).layers.size(), c->id, int((*c->m1_plan_ptr).post_norm_get_rows != nullptr));
        }
    }
    const auto & p = (*c->m1_plan_ptr);
    if (!p.valid) return false;

    // Read current pos (I32) and kv_slot (I64 or I32) ONCE from device (12 bytes total!)
    int32_t pos_host = -1;
    int64_t kv_slot_host = -1;
    ggml_backend_tensor_get(p.layers[0].pos_t, &pos_host, 0, sizeof(pos_host));
    if (p.layers[0].kv_slot_t->type == GGML_TYPE_I64) {
        ggml_backend_tensor_get(p.layers[0].kv_slot_t, &kv_slot_host, 0, sizeof(kv_slot_host));
    } else if (p.layers[0].kv_slot_t->type == GGML_TYPE_I32) {
        int32_t s32 = -1;
        ggml_backend_tensor_get(p.layers[0].kv_slot_t, &s32, 0, sizeof(s32));
        kv_slot_host = s32;
    } else {
        return false;
    }
    if (pos_host < 0 || pos_host >= 4096 || kv_slot_host != (int64_t)pos_host) return false;
    if (pos_host + 1 > p.layers[0].fa_k_t->ne[1]) return false;
    if (current().backend.layer_graph && (!v7_layer_inputs(p, pos_host, 1) ||
        !v7_indices(p.layers[0].v_slot_t, pos_host, 1))) return false;

    const int id = c->id;
    // 1. Token embedding GET_ROWS asynchronously on XPU (zero mid-token xpu_wait/status_D2H!)
    bool embd_done = false;
    if (p.gather_embedding && p.embd_t->src[0]->extra) {
        auto * ep = static_cast<const tensor_parts *>(p.embd_t->src[0]->extra);
        if (ep->common && ep->common_weight[id]) {
            embd_done = kunlun::common_q4_get_rows_async(
                c->embedding, id, p.embd_t->data, ggml_nbytes(p.embd_t),
                *ep->common_weight[id], static_cast<const int32_t *>(p.embd_t->src[1]->data),
                ggml_nbytes(p.embd_t->src[1]), 1);
        }
    }
    if (p.gather_embedding && !embd_done) get_rows_compute(c, p.embd_t);

    void * partial_buf = kunlun::m1_partial_buf(c->m1, id);

    // 2. Submit ALL layers completely asynchronously (ZERO mid-graph xpu_wait!)
    for (size_t li = 0; li < p.layers.size(); ++li) {
        const auto & lp = p.layers[li];
        const void * attn_partial = (li == 0) ? nullptr : partial_buf;
        void * attn_res_out = (li == 0) ? nullptr : lp.attn_add_t->data;
        const void * attn_res_in = lp.attn_res_t->data;
        auto norm = [&](int slot, const ggml_tensor * w) -> const void * {
            return kunlun::m1_cache_norm_w(c->m1, id, slot, w->data);
        };

        kunlun::m1_submit_1pd_attn(
            c->m1, id, lp.layer_idx,
            attn_res_out, attn_partial, attn_res_in, norm(2*li, lp.attn_norm_w), lp.attn_eps,
            lp.wq, lp.wk, lp.wv,
            lp.k_cache_t->data, lp.v_cache_t->data, lp.pos_t->data, pos_host, 4096,
            lp.scale, lp.freq_base, lp.freq_scale,
            partial_buf, lp.wwo);

        const void * ffn_res_in = (li == 0) ? lp.attn_res_t->data : lp.attn_add_t->data;
        kunlun::m1_submit_1pd_ffn(
            c->m1, id, lp.layer_idx,
            lp.ffn_add_t->data, partial_buf, ffn_res_in, norm(2*li + 1, lp.ffn_norm_w), lp.ffn_eps,
            lp.wg, lp.wu, lp.swap_glu,
            partial_buf, lp.wd);
    }

    // 3. Final Residual ADD + RMSNorm + Mul + Q8_0 + full 32000x4096 W8 lm_head!
    const void * last_res_in = p.layers.back().ffn_add_t->data;
    const int64_t kv_row = pos_host;
    auto mark_kv = [&]() {
        for (const auto & lp : p.layers) {
            kunlun::kv_max_mark_rows(id, lp.k_cache_t->data, &kv_row, 1);
            kunlun::kv_max_mark_rows(id, lp.v_cache_t->data, &kv_row, 1);
        }
    };
    if (!p.logits_t) {
        // Flush the pending down projection and materialize the L3 residual for the next PD.
        const auto & last = p.layers.back();
        kunlun::m1_sum_res_rms_mul_q8_submit(c->m1, id, p.final_add_t->data, nullptr,
            partial_buf, nullptr, last_res_in, last.ffn_norm_w->data, last.ffn_eps, false);
        mark_kv();
        kunlun::m1_wait_device(id);
    } else if (!p.post_norm_get_rows) {
        kunlun::m1_submit_1pd_final_lmhead(
            c->m1, id,
            nullptr, nullptr,
            partial_buf, last_res_in, kunlun::m1_cache_norm_w(c->m1, id, 64, p.final_norm_w->data), p.final_eps,
            p.logits_t->data, *p.w_out);
        mark_kv();
        kunlun::m1_wait_device(id);
    } else {
        // Rare case with post-norm GET_ROWS
        kunlun::m1_sum_res_rms_mul_q8_submit(
            c->m1, id, p.final_add_t->data, p.final_norm_t->data,
            partial_buf, nullptr, last_res_in, p.final_norm_w->data, p.final_eps, false, 0);
        mark_kv();
        kunlun::m1_wait_device(id);
        get_rows_compute(c, p.post_norm_get_rows);
        kunlun::q6_k_matmul(c->q6[id], id, p.logits_t->data, *p.w_out, p.post_norm_get_rows->data, 1);
    }
    return true;
}

} // namespace kunlun_backend
