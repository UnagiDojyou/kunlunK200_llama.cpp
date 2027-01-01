#include "ggml-kunlun-internal.h"

namespace kunlun_backend {

// Generic V7 Wave60 Prefill execution for Kunlun K200 Single-PD (-sm none).
// Matches full-M Llama-family layers (M in [64..512], M % 4 == 0, pos0 == 0) + optional
// attn-only last layer (for llama-bench pp512 where FFN is pruned to last token) on Wave60 weights.

struct GenericSinglePPLayerPlan {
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
    const ggml_tensor * rope_ff_t = nullptr;
    float scale = 0.0f, freq_base = 0.0f, freq_scale = 0.0f;
    bool rope_neox = false;

    const ggml_tensor * ffn_norm_w = nullptr;
    float ffn_eps = 0.0f;
    const kunlun::CommonQ4Weight * wg = nullptr;
    const kunlun::CommonQ4Weight * wu = nullptr;
    const kunlun::CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
    bool attn_only = false;
    ggml_tensor * wo_out_t = nullptr;
};

struct GenericSinglePPGraphPlan {
    bool valid = false;
    int M = 0;
    int n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    int start_after_node = 0;
    ggml_tensor * embd_t = nullptr;
    bool run_embd = false;
    std::vector<float> rope_ff_host;
    std::vector<GenericSinglePPLayerPlan> layers;
    ggml_tensor * final_add_t = nullptr;
    ggml_tensor * final_norm_t = nullptr;
    const ggml_tensor * final_norm_w = nullptr;
    float final_eps = 0.0f;
};

static bool gen_pp_debug() { return kunlun::device_config().trace >= 2; }

static bool gen_pp_compile(backend_context * c, ggml_cgraph * graph, GenericSinglePPGraphPlan & out) {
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
        if (ggml_is_empty(t)) continue;
        cidx.push_back(i);
    }
    if (cidx.size() < 20) return false;

    auto fail = [&](const char * msg, size_t at) -> bool {
        if (gen_pp_debug()) {
            const char * op = (at < cidx.size()) ? ggml_op_name(ggml_graph_node(graph, cidx[at])->op) : "EOF";
            const char * nm = (at < cidx.size()) ? ggml_graph_node(graph, cidx[at])->name : "";
            std::fprintf(stderr, "KUNLUN Generic 1PD PP decline at cidx[%zu/%zu] (%s %s): %s\n", at, cidx.size(), op, nm, msg);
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
    if (!single_m1_plain_f32(embd, id) || embd->ne[2] != 1 || embd->ne[3] != 1)
        return fail("embd layout", pos);
    const int n_embd = (int)embd->ne[0];
    const int M = (int)embd->ne[1];
    if (n_embd < 1920 || n_embd > 4096 || (n_embd % 256) != 0)
        return fail("n_embd unsupported", pos);
    if (M < 64 || M > 512 || (M % 4) != 0)
        return fail("M unsupported", pos);
    out.embd_t = embd;
    out.n_embd = n_embd;
    out.M = M;

    ggml_tensor * prev_res = embd;
    ggml_tensor * prev_down = nullptr;
    int layer_idx = 0;
    bool ended_with_attn_only = false;

    while (pos < cidx.size()) {
        if (pos + 3 <= cidx.size() && layer_idx > 0) {
            auto * n0 = ggml_graph_node(graph, cidx[pos]);
            auto * n1 = ggml_graph_node(graph, cidx[pos + 1]);
            auto * n2 = ggml_graph_node(graph, cidx[pos + 2]);
            if (n0->op == GGML_OP_ADD && n1->op == GGML_OP_RMS_NORM && n2->op == GGML_OP_MUL) {
                if (pos + 3 == cidx.size() ||
                    ggml_graph_node(graph, cidx[pos + 3])->op == GGML_OP_GET_ROWS ||
                    (pos + 4 == cidx.size() && ggml_graph_node(graph, cidx[pos + 3])->op == GGML_OP_MUL_MAT)) {
                    break;
                }
            }
        }

        GenericSinglePPLayerPlan lp{};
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
            if (!single_m1_plain_f32(add, id) || add->ne[0] != n_embd || add->ne[1] != M)
                return fail("L>0 add shape", pos);
            prev_res = add;
            pos += 3;
        }

        const ggml_tensor * anw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!anw || !single_m1_plain_f32(anw, id) || ggml_nelements(anw) != n_embd) return fail("attn norm_w", pos);
        if (rms->ne[0] != n_embd || rms->ne[1] != M || mul->ne[0] != n_embd || mul->ne[1] != M || rms->view_src || mul->view_src)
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
        if (!single_m1_plain_f32(wo, id) || wo->ne[0] != n_embd || wo->ne[1] != M) return fail("WO shape", pos);

        const int head_dim = rope_q->op_params[1];
        const int rope_mode = rope_q->op_params[2];
        if ((head_dim != 64 && head_dim != 128) || (rope_mode != 0 && rope_mode != 2) || rope_q->op_params[15] != 0)
            return fail("rope head_dim/mode", pos);
        const int n_head = n_embd / head_dim;
        const int kv_dim = (int)mm_k->ne[0];
        if (n_head != 32 || (kv_dim % head_dim) != 0 || (int)mm_v->ne[0] != kv_dim)
            return fail("n_head/kv_dim", pos);
        const int n_head_kv = kv_dim / head_dim;
        if (n_head_kv != 4 && n_head_kv != 8 && n_head_kv != 16 && n_head_kv != 32)
            return fail("n_head_kv unsupported", pos);

        if (layer_idx == 0) {
            out.n_head = n_head; out.n_head_kv = n_head_kv; out.head_dim = head_dim;
        } else if (out.n_head != n_head || out.n_head_kv != n_head_kv || out.head_dim != head_dim) {
            return fail("heterogeneous heads", pos);
        }

        lp.wq  = get_w60(mm_q, n_embd, n_embd);
        lp.wk  = get_w60(mm_k, n_embd, kv_dim);
        lp.wv  = get_w60(mm_v, n_embd, kv_dim);
        lp.wwo = get_w60(wo,   n_embd, n_embd);
        if (!lp.wq || !lp.wk || !lp.wv || !lp.wwo) return fail("QKV/WO Wave60 weight", pos);

        const auto * pos_t = rope_q->src[1];
        if (!pos_t || rope_k->src[1] != pos_t || pos_t->type != GGML_TYPE_I32 || pos_t->ne[0] != M)
            return fail("pos_t", pos);
        const auto * ff_t = rope_q->src[2];
        if (rope_k->src[2] != ff_t) return fail("rope_ff mismatch", pos);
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
        if (!kc || !vc || !ks || !vs || ks->type != vs->type || ks->ne[0] != M || vs->ne[0] != M ||
            kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 ||
            kc->ne[0] != kv_dim || vc->ne[0] != kv_dim ||
            kc->nb[1] != (size_t)kv_dim * 2 || vc->nb[1] != (size_t)kv_dim * 2)
            return fail("KV cache layout", pos);
        if (fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4])
            return fail("FA KV/sinks", pos);
        std::memcpy(&lp.scale, fa->op_params, 4);
        std::memcpy(&mb,       fa->op_params + 1, 4);
        std::memcpy(&cap,      fa->op_params + 2, 4);
        if (mb != 0.0f || cap != 0.0f) return fail("FA ALiBi/softcap", pos);
        lp.k_cache_t = kc;
        lp.v_cache_t = vc;
        lp.pos_t = pos_t;
        lp.kv_slot_t = ks;

        // Check for output-row GET_ROWS pair on final layer (llama-bench pp512 attn-only last layer!)
        if (pos + 2 <= cidx.size() &&
            ggml_graph_node(graph, cidx[pos])->op == GGML_OP_GET_ROWS &&
            ggml_graph_node(graph, cidx[pos + 1])->op == GGML_OP_GET_ROWS) {
            ggml_tensor * g0 = ggml_graph_node(graph, cidx[pos]);
            ggml_tensor * g1 = ggml_graph_node(graph, cidx[pos + 1]);
            if ((g0->src[0] == wo && g1->src[0] == prev_res) || (g0->src[0] == prev_res && g1->src[0] == wo)) {
                lp.attn_only = true;
                lp.wo_out_t  = wo;
                out.final_add_t = prev_res;
                out.layers.push_back(lp);
                out.start_after_node = cidx[pos];
                ended_with_attn_only = true;
                break;
            }
        }

        // Full FFN block: ADD + RMS_NORM + MUL + GATE + UP + GLU + DOWN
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
        if (!((fadd->src[0] == wo && fadd->src[1] == prev_res) ||
              (fadd->src[1] == wo && fadd->src[0] == prev_res)))
            return fail("FFN add inputs", pos - 7);
        if (frms->src[0] != fadd) return fail("FFN rms src", pos - 6);
        const ggml_tensor * fnw = (fmul->src[0] == frms) ? fmul->src[1] : (fmul->src[1] == frms ? fmul->src[0] : nullptr);
        if (!fnw || !single_m1_plain_f32(fnw, id) || ggml_nelements(fnw) != n_embd) return fail("FFN norm_w", pos - 5);
        if (!single_m1_plain_f32(fadd, id) || fadd->ne[0] != n_embd || fadd->ne[1] != M) return fail("FFN add shape", pos - 7);
        if (ggml_get_glu_op(fglu) != GGML_GLU_OP_SWIGLU || fglu->view_src) return fail("FFN SwiGLU op", pos - 2);
        const int n_ff = (int)fglu->ne[0];
        if (n_ff < 256 || n_ff > 16384 || (n_ff % 256) != 0 || fglu->ne[1] != M)
            return fail("n_ff unsupported", pos - 2);
        if (n_embd != 4096 && n_ff > 8192)
            return fail("n_ff > 8192 with K!=4096", pos - 2);
        if (layer_idx == 0) out.n_ff = n_ff;
        else if (out.n_ff != n_ff) return fail("heterogeneous n_ff", pos - 2);
        if (fm0->src[1] != fmul || fm1->src[1] != fmul || fdn->src[1] != fglu) return fail("FFN wiring", pos - 4);
        if (!((fglu->src[0] == fm0 && fglu->src[1] == fm1) || (fglu->src[0] == fm1 && fglu->src[1] == fm0)))
            return fail("FFN glu wiring", pos - 2);
        if (!single_m1_plain_f32(fdn, id) || fdn->ne[0] != n_embd || fdn->ne[1] != M) return fail("FFN down shape", pos - 1);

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

    if (out.layers.empty() || out.n_ff == 0) return fail("no full layers matched", pos);

    if (!ended_with_attn_only) {
        if (pos >= cidx.size()) return fail("missing final block", pos);
        ggml_tensor * ladd = ggml_graph_node(graph, cidx[pos]);
        if (ladd->op != GGML_OP_ADD) return fail("expected final ADD", pos);
        if (!((ladd->src[0] == prev_down && ladd->src[1] == prev_res) ||
              (ladd->src[1] == prev_down && ladd->src[0] == prev_res)))
            return fail("final ADD inputs", pos);
        if (!single_m1_plain_f32(ladd, id) || ladd->ne[0] != n_embd || ladd->ne[1] != M)
            return fail("final ADD shape", pos);

        bool matched_norm = false;
        if (pos + 3 <= cidx.size()) {
            ggml_tensor * lrms = ggml_graph_node(graph, cidx[pos + 1]);
            ggml_tensor * lmul = ggml_graph_node(graph, cidx[pos + 2]);
            if (lrms->op == GGML_OP_RMS_NORM && lmul->op == GGML_OP_MUL && lrms->src[0] == ladd) {
                const ggml_tensor * lnw = (lmul->src[0] == lrms) ? lmul->src[1] : (lmul->src[1] == lrms ? lmul->src[0] : nullptr);
                if (lnw && single_m1_plain_f32(lnw, id) && ggml_nelements(lnw) == n_embd &&
                    single_m1_plain_f32(lmul, id) && lmul->ne[0] == n_embd && lmul->ne[1] == M) {
                    out.final_add_t = ladd;
                    out.final_norm_t = lmul;
                    out.final_norm_w = lnw;
                    std::memcpy(&out.final_eps, lrms->op_params, sizeof(out.final_eps));
                    out.start_after_node = cidx[pos + 2] + 1;
                    matched_norm = true;
                }
            }
        }
        if (!matched_norm) {
            out.final_add_t = ladd;
            out.start_after_node = cidx[pos] + 1;
        }
    }

    if (out.layers[0].rope_ff_t) {
        const auto * ff_t = out.layers[0].rope_ff_t;
        out.rope_ff_host.resize((size_t)(out.head_dim / 2));
        ggml_backend_tensor_get(ff_t, out.rope_ff_host.data(), 0, out.rope_ff_host.size() * sizeof(float));
    }

    out.valid = true;
    if (gen_pp_debug()) {
        std::fprintf(stderr, "KUNLUN Generic 1PD PP compiled: M=%d L=%zu E=%d FF=%d H=%d/%d D=%d attn_only_last=%d start_after=%d/%d\n",
                     M, out.layers.size(), out.n_embd, out.n_ff, out.n_head, out.n_head_kv, out.head_dim,
                     ended_with_attn_only ? 1 : 0, out.start_after_node, n_nodes);
    }
    return true;
}

bool generic_single_pp_try_execute(backend_context * c, ggml_cgraph * graph, int & start_node_out) {
    start_node_out = 0;
    if (!current().backend.fast_pp) return false;
    const int id = c->id;

    GenericSinglePPGraphPlan plan;
    if (!gen_pp_compile(c, graph, plan)) return false;

    const int M = plan.M;
    const auto & L0 = plan.layers[0];

    std::vector<int32_t> pos_h(M);
    std::vector<int64_t> sl64;
    std::vector<int32_t> sl32;
    {
        std::lock_guard<std::recursive_mutex> lock(runtime_mutex);
        kunlun::select(id);
        check(kunlun::copy(pos_h.data(), L0.pos_t->data, (size_t)M * sizeof(int32_t), kunlun::CopyKind::device_to_host));
        check(kunlun::wait());
        if (L0.kv_slot_t->type == GGML_TYPE_I64) {
            sl64.resize(M);
            check(kunlun::copy(sl64.data(), L0.kv_slot_t->data, (size_t)M * sizeof(int64_t), kunlun::CopyKind::device_to_host));
            check(kunlun::wait());
        } else if (L0.kv_slot_t->type == GGML_TYPE_I32) {
            sl32.resize(M);
            check(kunlun::copy(sl32.data(), L0.kv_slot_t->data, (size_t)M * sizeof(int32_t), kunlun::CopyKind::device_to_host));
            check(kunlun::wait());
        } else {
            return false;
        }
    }
    const int pos0 = pos_h[0];
    if (pos0 != 0) return false;
    for (int r = 0; r < M; ++r) {
        if (pos_h[r] != pos0 + r) return false;
    }
    if (!sl64.empty()) {
        for (int r = 0; r < M; ++r) if (sl64[r] != (int64_t)(pos0 + r)) return false;
    } else {
        for (int r = 0; r < M; ++r) if (sl32[r] != (pos0 + r)) return false;
    }

    if (plan.run_embd) {
        get_rows_compute(c, plan.embd_t);
    }

    std::vector<kunlun::GenericPPLayerSpec> specs(plan.layers.size());
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto & lp = plan.layers[i];
        auto & sp = specs[i];
        sp.attn_norm_w = lp.attn_norm_w->data;
        sp.attn_eps    = lp.attn_eps;
        sp.wq          = lp.wq;
        sp.wk          = lp.wk;
        sp.wv          = lp.wv;
        sp.wwo         = lp.wwo;
        sp.k_cache     = lp.k_cache_t->data;
        sp.v_cache     = lp.v_cache_t->data;
        sp.ffn_norm_w  = lp.ffn_norm_w ? lp.ffn_norm_w->data : nullptr;
        sp.ffn_eps     = lp.ffn_eps;
        sp.wg          = lp.wg;
        sp.wu          = lp.wu;
        sp.wd          = lp.wd;
        sp.swap_glu    = lp.swap_glu;
        sp.attn_only   = lp.attn_only;
        sp.wo_out_f32  = lp.wo_out_t ? lp.wo_out_t->data : nullptr;
    }

    kunlun::GenericPPRunSpec run{};
    run.device            = id;
    run.M                 = M;
    run.n_embd            = plan.n_embd;
    run.n_ff              = plan.n_ff;
    run.n_head            = plan.n_head;
    run.n_head_kv         = plan.n_head_kv;
    run.head_dim          = plan.head_dim;
    run.pos0              = pos0;
    run.slot0             = pos0;
    run.rope_freq_base    = L0.freq_base;
    run.rope_freq_scale   = L0.freq_scale;
    run.rope_neox         = L0.rope_neox;
    run.rope_freq_factors = plan.rope_ff_host.empty() ? nullptr : plan.rope_ff_host.data();
    run.attn_scale        = L0.scale;
    run.embd_f32          = plan.embd_t->data;
    run.layers            = specs.data();
    run.n_layers          = (int)specs.size();
    run.final_norm_w      = plan.final_norm_w ? plan.final_norm_w->data : nullptr;
    run.final_eps         = plan.final_eps;
    run.final_norm_out    = plan.final_norm_t ? plan.final_norm_t->data : nullptr;
    run.last_res_out      = plan.final_add_t  ? plan.final_add_t->data  : nullptr;

    kunlun::generic_pp_prefill_execute(c->gen_pp, run);

    for (const auto & lp : plan.layers) {
        kunlun::kv_max_invalidate(id, lp.k_cache_t->data, ggml_nbytes(lp.k_cache_t));
        kunlun::kv_max_invalidate(id, lp.v_cache_t->data, ggml_nbytes(lp.v_cache_t));
    }

    start_node_out = plan.start_after_node;
    return true;
}

} // namespace kunlun_backend
