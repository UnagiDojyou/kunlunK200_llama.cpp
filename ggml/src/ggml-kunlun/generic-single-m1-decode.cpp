#include "ggml-kunlun-internal.h"

namespace kunlun_backend {

// Generic fused async M=1 Decode execution for Kunlun K200 Single-PD (-sm none).
// Supports arbitrary Llama-family Q4_0 models with Wave60 weights, GQA (H_q=32, H_kv in {4,8,16,32}),
// head_dim in {64, 128}, optional rope_freqs, and arbitrary lm_head (Q6_K, F16, Q4_0).

struct GenericSingleM1LayerPlan {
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
    const ggml_tensor * fa_k_t = nullptr;
    const ggml_tensor * rope_ff_t = nullptr;
    float scale = 0.0f, freq_base = 0.0f, freq_scale = 0.0f;
    bool rope_neox = false;

    ggml_tensor * ffn_add_t = nullptr;
    const ggml_tensor * ffn_norm_w = nullptr;
    float ffn_eps = 0.0f;
    const kunlun::CommonQ4Weight * wg = nullptr;
    const kunlun::CommonQ4Weight * wu = nullptr;
    const kunlun::CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
};

struct GenericSingleM1GraphPlan {
    bool valid = false;
    int n_nodes = 0;
    int n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    std::vector<void *> key_ptrs;
    std::vector<float> rope_ff_host;
    ggml_tensor * embd_t = nullptr;
    bool run_embd = false;
    std::vector<GenericSingleM1LayerPlan> layers;
    ggml_tensor * final_add_t = nullptr;
    ggml_tensor * final_norm_t = nullptr;
    const ggml_tensor * final_norm_w = nullptr;
    float final_eps = 0.0f;
    ggml_tensor * post_norm_get_rows = nullptr;
    ggml_tensor * logits_t = nullptr;
};

static bool gen_m1_debug() { return kunlun::device_config().trace >= 2; }

static bool gen_m1_compile(backend_context * c, ggml_cgraph * graph, GenericSingleM1GraphPlan & out) {
    out = {};
    const int n_nodes = ggml_graph_n_nodes(graph);
    if (n_nodes < 20) return false;
    const int id = c->id;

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
        if (gen_m1_debug()) {
            const char * op = (at < cidx.size()) ? ggml_op_name(ggml_graph_node(graph, cidx[at])->op) : "EOF";
            const char * nm = (at < cidx.size()) ? ggml_graph_node(graph, cidx[at])->name : "";
            std::fprintf(stderr, "KUNLUN Generic 1PD M1 decline at cidx[%zu/%zu] (%s %s): %s\n", at, cidx.size(), op, nm, msg);
        }
        return false;
    };

    auto get_w60 = [&](const ggml_tensor * mm, int exp_k, int exp_n) -> const kunlun::CommonQ4Weight * {
        if (!mm || mm->op != GGML_OP_MUL_MAT) return nullptr;
        const auto * w = mm->src[0];
        if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
        auto * parts = static_cast<const tensor_parts *>(w->extra);
        if (!parts->common_weight[id] || !parts->common_weight[id]->v7_wave60()) return nullptr;
        return parts->common_weight[id].get();
    };

    size_t pos = 0;
    ggml_tensor * first_nd = ggml_graph_node(graph, cidx[pos]);
    ggml_tensor * embd = nullptr;
    if (first_nd->op == GGML_OP_GET_ROWS) {
        embd = first_nd;
        out.run_embd = true;
        ++pos;
    } else if (first_nd->op == GGML_OP_RMS_NORM && first_nd->src[0]) {
        embd = first_nd->src[0];
        out.run_embd = false;
    } else {
        return fail("expected GET_ROWS or RMS_NORM embd", pos);
    }
    if (!single_m1_plain_f32(embd, id) || embd->ne[1] != 1 || embd->ne[2] != 1 || embd->ne[3] != 1)
        return fail("embd shape/M!=1", pos);
    const int n_embd = (int)embd->ne[0];
    if (n_embd < 1920 || n_embd > 8192 || (n_embd % 256) != 0)
        return fail("n_embd unsupported", pos);
    out.embd_t = embd;
    out.n_embd = n_embd;

    ggml_tensor * prev_res = embd;
    ggml_tensor * prev_down = nullptr;
    int layer_idx = 0;

    while (pos < cidx.size()) {
        if (pos + 4 <= cidx.size() && layer_idx > 0) {
            auto * n0 = ggml_graph_node(graph, cidx[pos]);
            auto * n1 = ggml_graph_node(graph, cidx[pos + 1]);
            auto * n2 = ggml_graph_node(graph, cidx[pos + 2]);
            auto * n3 = ggml_graph_node(graph, cidx[pos + 3]);
            if (n0->op == GGML_OP_ADD && n1->op == GGML_OP_RMS_NORM && n2->op == GGML_OP_MUL &&
                (n3->op == GGML_OP_MUL_MAT || n3->op == GGML_OP_GET_ROWS)) {
                if ((pos + 4 == cidx.size() && n3->op == GGML_OP_MUL_MAT) ||
                    (pos + 5 == cidx.size() && n3->op == GGML_OP_GET_ROWS &&
                     ggml_graph_node(graph, cidx[pos + 4])->op == GGML_OP_MUL_MAT)) {
                    break;
                }
            }
        }

        GenericSingleM1LayerPlan lp{};
        ggml_tensor * rms = nullptr, * mul = nullptr;
        if (layer_idx == 0) {
            if (pos + 2 > cidx.size()) return fail("L0 rms len", pos);
            rms = ggml_graph_node(graph, cidx[pos]);
            mul = ggml_graph_node(graph, cidx[pos + 1]);
            if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != embd)
                return fail("L0 rms/mul", pos);
            pos += 2;
        } else {
            if (pos + 3 > cidx.size()) return fail("L>0 add+rms len", pos);
            ggml_tensor * add = ggml_graph_node(graph, cidx[pos]);
            rms = ggml_graph_node(graph, cidx[pos + 1]);
            mul = ggml_graph_node(graph, cidx[pos + 2]);
            if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL)
                return fail("L>0 add+rms+mul", pos);
            if (!((add->src[0] == prev_down && add->src[1] == prev_res) ||
                  (add->src[1] == prev_down && add->src[0] == prev_res)))
                return fail("L>0 add inputs", pos);
            if (rms->src[0] != add) return fail("L>0 rms src", pos);
            if (!single_m1_plain_f32(add, id) || ggml_nelements(add) != n_embd) return fail("L>0 add layout", pos);
            prev_res = add;
            pos += 3;
        }
        const ggml_tensor * anw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!anw || !single_m1_plain_f32(anw, id) || ggml_nelements(anw) != n_embd) return fail("attn norm_w", pos);
        if (ggml_nelements(rms) != n_embd || ggml_nelements(mul) != n_embd || rms->view_src || mul->view_src)
            return fail("attn norm shape", pos);
        lp.attn_norm_w = anw;
        std::memcpy(&lp.attn_eps, rms->op_params, sizeof(lp.attn_eps));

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
        if (!single_m1_plain_f32(wo, id) || wo->ne[0] != n_embd || wo->ne[1] != 1) return fail("WO shape", pos);

        const int head_dim = rope_q->op_params[1];
        const int rope_mode = rope_q->op_params[2];
        if ((head_dim != 64 && head_dim != 128) || (rope_mode != 0 && rope_mode != 2) || rope_q->op_params[15] != 0)
            return fail("rope head_dim/mode", pos);
        if (rope_k->op_params[1] != head_dim || rope_k->op_params[2] != rope_mode)
            return fail("rope_k params mismatch", pos);
        const int n_head = n_embd / head_dim;
        const int kv_dim = (int)mm_k->ne[0];
        if (n_head != 32 || (kv_dim % head_dim) != 0 || (int)mm_v->ne[0] != kv_dim)
            return fail("n_head!=32 or kv_dim mismatch", pos);
        const int n_head_kv = kv_dim / head_dim;
        if (n_head_kv != 4 && n_head_kv != 8 && n_head_kv != 16 && n_head_kv != 32)
            return fail("n_head_kv unsupported", pos);

        if (layer_idx == 0) {
            out.n_head = n_head;
            out.n_head_kv = n_head_kv;
            out.head_dim = head_dim;
        } else if (out.n_head != n_head || out.n_head_kv != n_head_kv || out.head_dim != head_dim) {
            return fail("heterogeneous layer heads", pos);
        }

        lp.wq  = get_w60(mm_q, n_embd, n_embd);
        lp.wk  = get_w60(mm_k, n_embd, kv_dim);
        lp.wv  = get_w60(mm_v, n_embd, kv_dim);
        lp.wwo = get_w60(wo,   n_embd, n_embd);
        if (!lp.wq || !lp.wk || !lp.wv || !lp.wwo) return fail("QKV/WO Wave60 weight", pos);

        const auto * pos_t = rope_q->src[1];
        if (!pos_t || rope_k->src[1] != pos_t || pos_t->type != GGML_TYPE_I32 || pos_t->ne[0] != 1)
            return fail("pos_t", pos);
        if (rope_q->src[2] != rope_k->src[2]) return fail("rope_ff mismatch", pos);
        const auto * ff_t = rope_q->src[2];
        if (ff_t && (ff_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff_t) || ff_t->ne[0] < head_dim / 2))
            return fail("rope_ff layout", pos);
        lp.rope_ff_t = ff_t;
        lp.rope_neox = (rope_mode == 2);

        float ext = 0.0f, mb = 0.0f, cap = 0.0f;
        std::memcpy(&lp.freq_base,  rope_q->op_params + 5, 4);
        std::memcpy(&lp.freq_scale, rope_q->op_params + 6, 4);
        std::memcpy(&ext,           rope_q->op_params + 7, 4);
        if (ext != 0.0f) return fail("rope YaRN", pos);

        const auto * kc = set_k, * vc = set_v;
        const auto * ks = set_k->src[1], * vs = set_v->src[1];
        if (!kc || !vc || !ks || !vs || ks->type != vs->type || ks->ne[0] != 1 || vs->ne[0] != 1 ||
            kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 ||
            kc->ne[0] != kv_dim || vc->ne[0] != kv_dim ||
            kc->nb[1] != (size_t)kv_dim * 2 || vc->nb[1] != (size_t)kv_dim * 2)
            return fail("KV cache layout", pos);
        if (fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4])
            return fail("FA KV/sinks", pos);
        std::memcpy(&lp.scale, fa->op_params, 4);
        std::memcpy(&mb,       fa->op_params + 1, 4);
        std::memcpy(&cap,      fa->op_params + 2, 4);
        if (mb != 0.0f || cap != 0.0f) return fail("FA ALiBi/logit_softcap", pos);
        lp.k_cache_t = kc;
        lp.v_cache_t = vc;
        lp.pos_t = pos_t;
        lp.kv_slot_t = ks;
        lp.fa_k_t = fa->src[1];

        // Optional output-row GET_ROWS pair on final layer
        ggml_tensor * exp_wo = wo;
        ggml_tensor * exp_res = prev_res;
        if (pos + 2 < cidx.size() &&
            ggml_graph_node(graph, cidx[pos])->op == GGML_OP_GET_ROWS &&
            ggml_graph_node(graph, cidx[pos + 1])->op == GGML_OP_GET_ROWS) {
            ggml_tensor * g0 = ggml_graph_node(graph, cidx[pos]);
            ggml_tensor * g1 = ggml_graph_node(graph, cidx[pos + 1]);
            if (g0->ne[0] == n_embd && g0->ne[1] == 1 && g1->ne[0] == n_embd && g1->ne[1] == 1 &&
                ((g0->src[0] == wo && g1->src[0] == prev_res) || (g0->src[0] == prev_res && g1->src[0] == wo))) {
                exp_wo  = (g0->src[0] == wo) ? g0 : g1;
                exp_res = (g0->src[0] == wo) ? g1 : g0;
                pos += 2;
            }
        }

        // FFN block: ADD + RMS_NORM + MUL + GATE + UP + GLU + DOWN
        if (pos + 7 > cidx.size()) return fail("FFN body len", pos);
        ggml_tensor * fadd = ggml_graph_node(graph, cidx[pos]);
        ggml_tensor * frms = ggml_graph_node(graph, cidx[pos + 1]);
        ggml_tensor * fmul = ggml_graph_node(graph, cidx[pos + 2]);
        ggml_tensor * fm0  = ggml_graph_node(graph, cidx[pos + 3]);
        ggml_tensor * fm1  = ggml_graph_node(graph, cidx[pos + 4]);
        ggml_tensor * fglu = ggml_graph_node(graph, cidx[pos + 5]);
        ggml_tensor * fdn  = ggml_graph_node(graph, cidx[pos + 6]);
        pos += 7;

        if (fadd->op != GGML_OP_ADD || frms->op != GGML_OP_RMS_NORM || fmul->op != GGML_OP_MUL ||
            fm0->op != GGML_OP_MUL_MAT || fm1->op != GGML_OP_MUL_MAT ||
            fglu->op != GGML_OP_GLU || fdn->op != GGML_OP_MUL_MAT)
            return fail("FFN op sequence", pos - 7);
        if (!((fadd->src[0] == exp_wo && fadd->src[1] == exp_res) ||
              (fadd->src[1] == exp_wo && fadd->src[0] == exp_res)))
            return fail("FFN add inputs", pos - 7);
        if (frms->src[0] != fadd) return fail("FFN rms src", pos - 6);
        const ggml_tensor * fnw = (fmul->src[0] == frms) ? fmul->src[1] : (fmul->src[1] == frms ? fmul->src[0] : nullptr);
        if (!fnw || !single_m1_plain_f32(fnw, id) || ggml_nelements(fnw) != n_embd) return fail("FFN norm_w", pos - 5);
        if (!single_m1_plain_f32(fadd, id) || ggml_nelements(fadd) != n_embd) return fail("FFN add layout", pos - 7);
        if (ggml_get_glu_op(fglu) != GGML_GLU_OP_SWIGLU || fglu->view_src) return fail("FFN SwiGLU op", pos - 2);
        const int n_ff = (int)fglu->ne[0];
        if (n_ff < 256 || n_ff > 15872 || (n_ff % 256) != 0 || fglu->ne[1] != 1)
            return fail("n_ff unsupported", pos - 2);
        if (layer_idx == 0) out.n_ff = n_ff;
        else if (out.n_ff != n_ff) return fail("heterogeneous n_ff", pos - 2);
        if (fm0->src[1] != fmul || fm1->src[1] != fmul || fdn->src[1] != fglu) return fail("FFN wiring", pos - 4);
        if (!((fglu->src[0] == fm0 && fglu->src[1] == fm1) || (fglu->src[0] == fm1 && fglu->src[1] == fm0)))
            return fail("FFN glu wiring", pos - 2);
        if (!single_m1_plain_f32(fdn, id) || fdn->ne[0] != n_embd || fdn->ne[1] != 1) return fail("FFN down shape", pos - 1);

        lp.ffn_add_t = fadd;
        lp.ffn_norm_w = fnw;
        std::memcpy(&lp.ffn_eps, frms->op_params, sizeof(lp.ffn_eps));
        lp.wg = get_w60(fm0, n_embd, n_ff);
        lp.wu = get_w60(fm1, n_embd, n_ff);
        lp.wd = get_w60(fdn, n_ff, n_embd);
        lp.swap_glu = (fglu->src[0] == fm1);
        if (!lp.wg || !lp.wu || !lp.wd) return fail("FFN Wave60 weight", pos - 1);

        out.layers.push_back(lp);
        prev_res = fadd;
        prev_down = fdn;
        ++layer_idx;
        if (layer_idx > 64) return fail("too many layers", pos);
    }

    if (out.layers.empty()) return fail("no layers matched", pos);

    // Final ADD + RMS_NORM + MUL + [optional GET_ROWS] + lm_head MUL_MAT
    if (pos + 4 > cidx.size()) return fail("final block len", pos);
    ggml_tensor * ladd = ggml_graph_node(graph, cidx[pos]);
    ggml_tensor * lrms = ggml_graph_node(graph, cidx[pos + 1]);
    ggml_tensor * lmul = ggml_graph_node(graph, cidx[pos + 2]);
    if (ladd->op != GGML_OP_ADD || lrms->op != GGML_OP_RMS_NORM || lmul->op != GGML_OP_MUL)
        return fail("final add+rms+mul", pos);
    if (!((ladd->src[0] == prev_down && ladd->src[1] == prev_res) ||
          (ladd->src[1] == prev_down && ladd->src[0] == prev_res)))
        return fail("final add inputs", pos);
    if (lrms->src[0] != ladd) return fail("final rms src", pos + 1);
    const ggml_tensor * lnw = (lmul->src[0] == lrms) ? lmul->src[1] : (lmul->src[1] == lrms ? lmul->src[0] : nullptr);
    if (!lnw || !single_m1_plain_f32(lnw, id) || ggml_nelements(lnw) != n_embd) return fail("final norm_w", pos + 2);
    if (!single_m1_plain_f32(ladd, id) || !single_m1_plain_f32(lmul, id) || ggml_nelements(ladd) != n_embd)
        return fail("final layout", pos);
    pos += 3;

    ggml_tensor * logits_in = lmul;
    if (pos < cidx.size() && ggml_graph_node(graph, cidx[pos])->op == GGML_OP_GET_ROWS) {
        ggml_tensor * gr = ggml_graph_node(graph, cidx[pos]);
        if (gr->src[0] != lmul || gr->ne[0] != n_embd || gr->ne[1] != 1) return fail("post-norm get_rows", pos);
        out.post_norm_get_rows = gr;
        logits_in = gr;
        ++pos;
    }
    if (pos + 1 != cidx.size()) return fail("extra trailing nodes", pos);
    ggml_tensor * logits = ggml_graph_node(graph, cidx[pos]);
    if (logits->op != GGML_OP_MUL_MAT || logits->src[1] != logits_in) return fail("logits mm", pos);
    if (!single_m1_plain_f32(logits, id) || logits->ne[1] != 1) return fail("logits output layout", pos);

    // Cache rope_freqs host copy once if present
    if (out.layers[0].rope_ff_t) {
        const auto * ff_t = out.layers[0].rope_ff_t;
        out.rope_ff_host.resize((size_t)(out.head_dim / 2));
        ggml_backend_tensor_get(ff_t, out.rope_ff_host.data(), 0, out.rope_ff_host.size() * sizeof(float));
    }

    out.final_add_t = ladd;
    out.final_norm_t = lmul;
    out.final_norm_w = lnw;
    std::memcpy(&out.final_eps, lrms->op_params, sizeof(out.final_eps));
    out.logits_t = logits;
    out.n_nodes = n_nodes;
    out.key_ptrs = {embd->data, out.layers[0].ffn_add_t->data, out.layers.back().ffn_add_t->data, ladd->data, logits->data,
                    out.layers[0].k_cache_t->data, out.layers[0].v_cache_t->data, out.layers[0].pos_t->data, out.layers[0].kv_slot_t->data};
    out.valid = true;
    return true;
}

static bool gen_m1_cache_matches(const GenericSingleM1GraphPlan & p, ggml_cgraph * graph) {
    if (!p.valid || ggml_graph_n_nodes(graph) != p.n_nodes) return false;
    if ((p.run_embd && p.embd_t->op != GGML_OP_GET_ROWS) || ggml_nelements(p.embd_t) != p.n_embd) return false;
    if (p.embd_t->data != p.key_ptrs[0] ||
        p.layers[0].ffn_add_t->data != p.key_ptrs[1] ||
        p.layers.back().ffn_add_t->data != p.key_ptrs[2] ||
        p.final_add_t->data != p.key_ptrs[3] ||
        p.logits_t->data != p.key_ptrs[4] ||
        p.layers[0].k_cache_t->data != p.key_ptrs[5] ||
        p.layers[0].v_cache_t->data != p.key_ptrs[6] ||
        p.layers[0].pos_t->data != p.key_ptrs[7] ||
        p.layers[0].kv_slot_t->data != p.key_ptrs[8]) return false;
    if (ggml_graph_node(graph, p.n_nodes - 1) != p.logits_t) return false;
    return true;
}

void generic_single_m1_destroy(backend_context * c) {
    delete c->gen_m1_plan_ptr;
    c->gen_m1_plan_ptr = nullptr;
    c->gen_m1_plan_graph = nullptr;
}

bool generic_single_m1_try_execute(backend_context * c, ggml_cgraph * graph) {
    if (!current().backend.fast_m1) return false;
    if (!c->gen_m1_plan_ptr) c->gen_m1_plan_ptr = new GenericSingleM1GraphPlan{};
    if (c->gen_m1_plan_graph != graph || !gen_m1_cache_matches(*c->gen_m1_plan_ptr, graph)) {
        c->gen_m1_plan_graph = graph;
        if (!gen_m1_compile(c, graph, *c->gen_m1_plan_ptr)) return false;
        if (gen_m1_debug()) {
            const auto & pl = *c->gen_m1_plan_ptr;
            std::fprintf(stderr, "KUNLUN Generic 1PD M1 compiled %zu layers on PD%d (E=%d FF=%d H=%d/%d D=%d)\n",
                         pl.layers.size(), c->id, pl.n_embd, pl.n_ff, pl.n_head, pl.n_head_kv, pl.head_dim);
        }
    }
    const auto & p = *c->gen_m1_plan_ptr;
    if (!p.valid) return false;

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
    if (pos_host < 0 || pos_host >= 1024 || kv_slot_host != (int64_t)pos_host) return false;
    if (pos_host + 1 > p.layers[0].fa_k_t->ne[1]) return false;

    const int id = c->id;

    // 1. Token embedding GET_ROWS if present in this split (async for Q4_0, sync for F32)
    if (p.run_embd) {
        bool embd_done = false;
        if (p.embd_t->src[0]->extra) {
            auto * ep = static_cast<const tensor_parts *>(p.embd_t->src[0]->extra);
            if (ep->common && ep->common_weight[id]) {
                embd_done = kunlun::common_q4_get_rows_async(
                    c->embedding, id, p.embd_t->data, ggml_nbytes(p.embd_t),
                    *ep->common_weight[id], static_cast<const int32_t *>(p.embd_t->src[1]->data),
                    ggml_nbytes(p.embd_t->src[1]), 1);
            }
        }
        if (!embd_done) get_rows_compute(c, p.embd_t);
    }

    // 2. Submit ALL layers + final RMSNorm asynchronously (ZERO mid-graph xpu_wait!)
    std::vector<kunlun::GenericM1LayerSpec> lspecs(p.layers.size());
    for (size_t i = 0; i < p.layers.size(); ++i) {
        const auto & lp = p.layers[i];
        auto & sp = lspecs[i];
        sp.attn_norm_w = lp.attn_norm_w->data;
        sp.attn_eps    = lp.attn_eps;
        sp.wq          = lp.wq;
        sp.wk          = lp.wk;
        sp.wv          = lp.wv;
        sp.wwo         = lp.wwo;
        sp.k_cache     = lp.k_cache_t->data;
        sp.v_cache     = lp.v_cache_t->data;
        sp.ffn_norm_w  = lp.ffn_norm_w->data;
        sp.ffn_eps     = lp.ffn_eps;
        sp.wg          = lp.wg;
        sp.wu          = lp.wu;
        sp.wd          = lp.wd;
        sp.swap_glu    = lp.swap_glu;
    }

    kunlun::GenericM1RunSpec run{};
    run.device            = id;
    run.n_embd            = p.n_embd;
    run.n_ff              = p.n_ff;
    run.n_head            = p.n_head;
    run.n_head_kv         = p.n_head_kv;
    run.head_dim          = p.head_dim;
    run.pos_host          = pos_host;
    run.pos_ptr           = p.layers[0].pos_t->data;
    run.attn_scale        = p.layers[0].scale;
    run.rope_freq_base    = p.layers[0].freq_base;
    run.rope_freq_scale   = p.layers[0].freq_scale;
    run.rope_neox         = p.layers[0].rope_neox;
    run.rope_freq_factors = p.rope_ff_host.empty() ? nullptr : p.rope_ff_host.data();
    run.embd_f32          = p.embd_t->data;
    run.layers            = lspecs.data();
    run.n_layers          = (int)lspecs.size();
    run.final_norm_w      = p.final_norm_w->data;
    run.final_eps         = p.final_eps;
    run.final_norm_f32    = p.final_norm_t->data;
    run.final_add_out     = nullptr;

    kunlun::generic_m1_execute(c->gen_m1, run);

    // 3. Optional post-norm GET_ROWS + lm_head (submits in same stream and waits once)
    if (p.post_norm_get_rows) {
        kunlun::m1_wait_device(id);
        get_rows_compute(c, p.post_norm_get_rows);
    }
    matmul(c, p.logits_t);

    const int64_t kv_row = pos_host;
    for (const auto & lp : p.layers) {
        kunlun::kv_max_mark_rows(id, lp.k_cache_t->data, &kv_row, 1);
        kunlun::kv_max_mark_rows(id, lp.v_cache_t->data, &kv_row, 1);
    }
    return true;
}

} // namespace kunlun_backend
