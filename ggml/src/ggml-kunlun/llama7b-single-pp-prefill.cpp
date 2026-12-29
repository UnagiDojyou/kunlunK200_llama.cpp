#include "ggml-kunlun-internal.h"

namespace kunlun_backend {

// Fast fused async Prefill execution for Kunlun K200 Single-PD (-sm none)
// Matches full-M Llama 7B layers (M >= 16) + optional attn-only last layer on resident
// 8-port interleaved W8 weights and executes asynchronously via kunlun::pp_prefill_execute().

struct SinglePPLayerPlan {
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
    float scale = 0.0f, freq_base = 0.0f, freq_scale = 0.0f;
    const ggml_tensor * ffn_norm_w = nullptr;
    float ffn_eps = 0.0f;
    const kunlun::CommonQ4Weight * wg = nullptr;
    const kunlun::CommonQ4Weight * wu = nullptr;
    const kunlun::CommonQ4Weight * wd = nullptr;
    bool swap_glu = false;
    bool attn_only = false;
    ggml_tensor * wo_out_t = nullptr;
};

struct SinglePPGraphPlan {
    bool valid = false;
    int n_nodes = 0;
    int M = 0;
    int start_after_node = 0;
    bool gather_embedding = false;
    ggml_tensor * embd_t = nullptr;
    std::vector<SinglePPLayerPlan> layers;
    ggml_tensor * final_add_t = nullptr;
    ggml_tensor * final_norm_t = nullptr;
    const ggml_tensor * final_norm_w = nullptr;
    float final_eps = 0.0f;
};

static bool single_pp_enabled() { return current().backend.fast_pp; }

static bool single_pp_debug() {
    return kunlun::device_config().trace >= 2;
}

static bool single_pp_compile(backend_context * c, ggml_cgraph * graph, SinglePPGraphPlan & out) {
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
        if (single_pp_debug()) {
            const char * op = (at < cidx.size()) ? ggml_op_name(ggml_graph_node(graph, cidx[at])->op) : "EOF";
            const char * nm = (at < cidx.size()) ? ggml_graph_node(graph, cidx[at])->name : "";
            std::fprintf(stderr, "KUNLUN 1PD PP decline at cidx[%zu/%zu] (%s %s): %s\n", at, cidx.size(), op, nm, msg);
        }
        return false;
    };

    auto get_pp_w8 = [&](const ggml_tensor * mm, int64_t exp_k, int64_t exp_n) -> const kunlun::CommonQ4Weight * {
        const auto * w = mm->src[0];
        if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
        auto * parts = static_cast<const tensor_parts *>(w->extra);
        if (parts->rows[id] != exp_n || !parts->common_weight[id] || (!parts->common_weight[id]->pp_w8_ready() && !parts->common_weight[id]->v7_wave60())) return nullptr;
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
    if (!single_m1_plain_f32(embd, id) || embd->ne[0] != 4096 || embd->ne[1] < 16 ||
        embd->ne[2] != 1 || embd->ne[3] != 1) return fail("layer input layout", pos);
    out.embd_t = embd;
    const int M = out.M = (int)embd->ne[1];

    ggml_tensor * prev_res = embd;
    ggml_tensor * prev_down = nullptr;
    int layer_idx = 0;
    bool ended_with_attn_only = false;

    while (pos < cidx.size()) {
        size_t layer_start = pos;
        const size_t min_attn = (layer_idx == 0) ? 11 : 12;
        if (pos + min_attn > cidx.size()) break;

        SinglePPLayerPlan lp{};
        ggml_tensor * rms = nullptr, * mul = nullptr;
        ggml_tensor * exp_res = nullptr;
        if (layer_idx == 0) {
            rms = ggml_graph_node(graph, cidx[pos]);
            mul = ggml_graph_node(graph, cidx[pos + 1]);
            if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != embd)
                return fail("L0 rms/mul", pos);
            exp_res = embd;
            pos += 2;
        } else {
            ggml_tensor * add = ggml_graph_node(graph, cidx[pos]);
            rms = ggml_graph_node(graph, cidx[pos + 1]);
            mul = ggml_graph_node(graph, cidx[pos + 2]);
            if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
                pos = layer_start; break;
            }
            if (!((add->src[0] == prev_down && add->src[1] == prev_res) || (add->src[1] == prev_down && add->src[0] == prev_res))) {
                pos = layer_start; break;
            }
            if (rms->src[0] != add) { pos = layer_start; break; }
            exp_res = add;
            pos += 3;
        }
        const ggml_tensor * anw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!anw || !single_m1_plain_f32(anw, id) || ggml_nelements(anw) != 4096) { pos = layer_start; break; }
        if (rms->ne[0] != 4096 || rms->ne[1] != M || mul->ne[0] != 4096 || mul->ne[1] != M) { pos = layer_start; break; }
        lp.attn_norm_w = anw;
        std::memcpy(&lp.attn_eps, rms->op_params, sizeof(lp.attn_eps));

        // Attention body: 3 MUL_MAT (QKV) + 2 ROPE + 2 SET_ROWS + FLASH_ATTN_EXT + WO MUL_MAT = 9 compute ops
        if (pos + 9 > cidx.size()) { pos = layer_start; break; }
        ggml_tensor * mms[3] = {}, * ropes[2] = {}, * sets[2] = {};
        int n_mm = 0, n_rope = 0, n_set = 0;
        bool attn_ok = true;
        for (int k = 0; k < 7; ++k) {
            auto * nd = ggml_graph_node(graph, cidx[pos + k]);
            if (nd->op == GGML_OP_MUL_MAT && n_mm < 3) mms[n_mm++] = nd;
            else if (nd->op == GGML_OP_ROPE && n_rope < 2) ropes[n_rope++] = nd;
            else if (nd->op == GGML_OP_SET_ROWS && n_set < 2) sets[n_set++] = nd;
            else { attn_ok = false; break; }
        }
        if (!attn_ok || n_mm != 3 || n_rope != 2 || n_set != 2) { pos = layer_start; break; }
        ggml_tensor * fa = ggml_graph_node(graph, cidx[pos + 7]);
        ggml_tensor * wo = ggml_graph_node(graph, cidx[pos + 8]);
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || wo->op != GGML_OP_MUL_MAT) { pos = layer_start; break; }
        pos += 9;

        const ggml_tensor * fa_q_root = single_m1_root(fa->src[0]);
        ggml_tensor * rope_q = (fa_q_root == ropes[0]) ? ropes[0] : (fa_q_root == ropes[1] ? ropes[1] : nullptr);
        ggml_tensor * rope_k = (rope_q == ropes[0]) ? ropes[1] : ropes[0];
        if (!rope_q) { pos = layer_start; break; }
        ggml_tensor * set_k = (single_m1_root(sets[0]->src[0]) == rope_k) ? sets[0] :
                              (single_m1_root(sets[1]->src[0]) == rope_k ? sets[1] : nullptr);
        ggml_tensor * set_v = (set_k == sets[0]) ? sets[1] : sets[0];
        if (!set_k) { pos = layer_start; break; }

        ggml_tensor * mm_q = nullptr, * mm_k = nullptr, * mm_v = nullptr;
        const ggml_tensor * rq_s = single_m1_root(rope_q->src[0]);
        const ggml_tensor * rk_s = single_m1_root(rope_k->src[0]);
        const ggml_tensor * sv_s = single_m1_root(set_v->src[0]);
        for (int m = 0; m < 3; ++m) {
            if (mms[m] == rq_s) mm_q = mms[m];
            else if (mms[m] == rk_s) mm_k = mms[m];
            else if (mms[m] == sv_s) mm_v = mms[m];
        }
        if (!mm_q || !mm_k || !mm_v) { pos = layer_start; break; }
        if (mm_q->src[1] != mul || mm_k->src[1] != mul || mm_v->src[1] != mul) { pos = layer_start; break; }
        if (single_m1_root(wo->src[1]) != fa) { pos = layer_start; break; }
        if (!single_m1_plain_f32(wo, id) || wo->ne[0] != 4096 || wo->ne[1] != M) { pos = layer_start; break; }

        float ext = 0.0f; std::memcpy(&ext, rope_q->op_params + 7, 4);
        if (rope_q->op_params[1] != 128 || rope_q->op_params[2] != 0 || rope_q->op_params[15] != 0 || ext != 0.0f) {
            pos = layer_start; break;
        }
        std::memcpy(&lp.freq_base,  rope_q->op_params + 5, 4);
        std::memcpy(&lp.freq_scale, rope_q->op_params + 6, 4);
        std::memcpy(&lp.scale,      fa->op_params,         4);
        if (rope_q->src[1] != rope_k->src[1] || !rope_q->src[1] || rope_q->src[1]->type != GGML_TYPE_I32) {
            pos = layer_start; break;
        }
        lp.pos_t = rope_q->src[1];
        const auto * ks = set_k->src[1], * vs = set_v->src[1];
        if (!ks || !vs || ks->type != vs->type || ks->ne[0] != M || vs->ne[0] != M) {
            pos = layer_start; break;
        }
        lp.kv_slot_t = ks;
        lp.v_slot_t = vs;
        lp.mask_t = fa->src[3];

        const ggml_tensor * kc = set_k;
        const ggml_tensor * vc = set_v;
        if (!kc || !vc || kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 ||
            kc->ne[0] != 4096 || vc->ne[0] != 4096 || kc->nb[1] != 4096 * 2 || vc->nb[1] != 4096 * 2 ||
            fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4]) {
            pos = layer_start; break;
        }
        lp.k_cache_t = kc;
        lp.v_cache_t = vc;

        lp.wq  = get_pp_w8(mm_q, 4096, 4096);
        lp.wk  = get_pp_w8(mm_k, 4096, 4096);
        lp.wv  = get_pp_w8(mm_v, 4096, 4096);
        lp.wwo = get_pp_w8(wo,   4096, 4096);
        if (!lp.wq || !lp.wk || !lp.wv || !lp.wwo) {
            pos = layer_start; break;
        }
        if (lp.wq->pp_w8_ready() && (!lp.wq->pp_w8_neox() || !lp.wk->pp_w8_neox())) {
            pos = layer_start; break;
        }

        // Try matching full-M FFN (7 compute ops); if not full-M FFN (e.g. llama-bench layer 31 ends at WO or slices M=1!),
        // accept this layer as attn_only and finish!
        bool matched_ffn = false;
        if (pos + 7 <= cidx.size()) {
            ggml_tensor * fadd = ggml_graph_node(graph, cidx[pos]);
            ggml_tensor * frms = ggml_graph_node(graph, cidx[pos + 1]);
            ggml_tensor * fmul = ggml_graph_node(graph, cidx[pos + 2]);
            ggml_tensor * fm0  = ggml_graph_node(graph, cidx[pos + 3]);
            ggml_tensor * fm1  = ggml_graph_node(graph, cidx[pos + 4]);
            ggml_tensor * fglu = ggml_graph_node(graph, cidx[pos + 5]);
            ggml_tensor * fdn  = ggml_graph_node(graph, cidx[pos + 6]);
            if (fadd->op == GGML_OP_ADD && frms->op == GGML_OP_RMS_NORM && fmul->op == GGML_OP_MUL &&
                fm0->op == GGML_OP_MUL_MAT && fm1->op == GGML_OP_MUL_MAT &&
                fglu->op == GGML_OP_GLU && fdn->op == GGML_OP_MUL_MAT &&
                ((fadd->src[0] == wo && fadd->src[1] == exp_res) || (fadd->src[1] == wo && fadd->src[0] == exp_res)) &&
                frms->src[0] == fadd && single_m1_plain_f32(fadd, id) && fadd->ne[0] == 4096 && fadd->ne[1] == M &&
                !*glu_reason(fglu) && !fglu->view_src && fglu->ne[0] == 11008 && fglu->ne[1] == M &&
                fm0->src[1] == fmul && fm1->src[1] == fmul && fdn->src[1] == fglu &&
                single_m1_plain_f32(fdn, id) && fdn->ne[0] == 4096 && fdn->ne[1] == M) {
                const ggml_tensor * fnw = (fmul->src[0] == frms) ? fmul->src[1] : (fmul->src[1] == frms ? fmul->src[0] : nullptr);
                bool sw = (fglu->src[0] == fm1);
                if (fnw && single_m1_plain_f32(fnw, id) && ggml_nelements(fnw) == 4096 &&
                    fglu->src[0] == (sw ? fm1 : fm0) && fglu->src[1] == (sw ? fm0 : fm1)) {
                    lp.wg = get_pp_w8(fm0, 4096, 11008);
                    lp.wu = get_pp_w8(fm1, 4096, 11008);
                    lp.wd = get_pp_w8(fdn, 11008, 4096);
                    if (lp.wg && lp.wu && lp.wd) {
                        lp.ffn_norm_w = fnw;
                        std::memcpy(&lp.ffn_eps, frms->op_params, sizeof(lp.ffn_eps));
                        lp.swap_glu = sw;
                        out.layers.push_back(lp);
                        prev_res = fadd;
                        prev_down = fdn;
                        ++layer_idx;
                        pos += 7;
                        matched_ffn = true;
                    }
                }
            }
        }
        if (!matched_ffn) {
            if (layer_idx == 0) { pos = layer_start; break; }
            lp.attn_only = true;
            lp.wo_out_t = wo;
            out.layers.push_back(lp);
            out.final_add_t = exp_res; // exp_res is l_out-(L-1) (needed by GET_ROWS if M=1 FFN follows!)
            out.start_after_node = (pos == cidx.size()) ? n_nodes : (cidx[pos - 1] + 1);
            ended_with_attn_only = true;
            ++layer_idx;
            break;
        }
        if (layer_idx >= 64) break;
    }

    if (out.layers.empty()) return fail("no full layers matched", pos);

    if (!ended_with_attn_only) {
        if (pos == cidx.size()) return fail("ended without trailing add", pos);
        ggml_tensor * ladd = ggml_graph_node(graph, cidx[pos]);
        if (ladd->op != GGML_OP_ADD || !single_m1_plain_f32(ladd, id) || ladd->ne[0] != 4096 || ladd->ne[1] != M ||
            !((ladd->src[0] == prev_down && ladd->src[1] == prev_res) || (ladd->src[1] == prev_down && ladd->src[0] == prev_res))) {
            return fail("expected trailing ADD(prev_down, prev_res)", pos);
        }
        bool matched_final_norm = false;
        if (pos + 3 <= cidx.size()) {
            ggml_tensor * lrms = ggml_graph_node(graph, cidx[pos + 1]);
            ggml_tensor * lmul = ggml_graph_node(graph, cidx[pos + 2]);
            if (lrms->op == GGML_OP_RMS_NORM && lmul->op == GGML_OP_MUL && lrms->src[0] == ladd &&
                single_m1_plain_f32(lmul, id) && lmul->ne[0] == 4096 && lmul->ne[1] == M) {
                const ggml_tensor * lnw = (lmul->src[0] == lrms) ? lmul->src[1] : (lmul->src[1] == lrms ? lmul->src[0] : nullptr);
                if (lnw && single_m1_plain_f32(lnw, id) && ggml_nelements(lnw) == 4096) {
                    out.final_add_t = ladd;
                    out.final_norm_t = lmul;
                    out.final_norm_w = lnw;
                    std::memcpy(&out.final_eps, lrms->op_params, sizeof(out.final_eps));
                    out.start_after_node = cidx[pos + 2] + 1;
                    matched_final_norm = true;
                }
            }
        }
        if (!matched_final_norm) {
            out.final_add_t = ladd;
            out.start_after_node = cidx[pos] + 1;
        }
    }

    for (const auto & lp : out.layers) {
        if (lp.wg && lp.wu && lp.wg->pp_w4_ready() != lp.wu->pp_w4_ready())
            return fail("mixed W4/W8 gate/up", pos);
    }
    if (out.layers.size() != 32) {
        if (!current().backend.layer_graph || out.layers.size() < 2 || out.layers.size() > 31 ||
            (out.gather_embedding && (ended_with_attn_only || out.start_after_node != n_nodes)))
            return fail("unsupported layer boundary", pos);
    }
    if (ended_with_attn_only && out.start_after_node < n_nodes) {
        auto used_after = [&](const ggml_tensor * t) {
            if (!t) return false;
            for (int i = out.start_after_node; i < n_nodes; ++i) {
                const auto * node = ggml_graph_node(graph, i);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (node->src[s] && single_m1_root(node->src[s]) == t) return true;
                }
            }
            return false;
        };
        if (!used_after(out.layers.back().wo_out_t) || !used_after(out.final_add_t))
            return fail("attn-only outputs not consumed", pos);
    }

    out.n_nodes = n_nodes;
    out.valid = true;
    if (single_pp_debug()) {
        std::fprintf(stderr, "KUNLUN 1PD PP compiled: M=%d layers=%zu attn_only_last=%d start_after=%d/%d\n",
                     M, out.layers.size(), ended_with_attn_only ? 1 : 0, out.start_after_node, n_nodes);
    }
    return true;
}

bool single_pp_try_execute(backend_context * c, ggml_cgraph * graph, int & start_node_out) {
    start_node_out = 0;
    if (!single_pp_enabled() || current().backend.row_graph) return false;
    const int id = c->id;

    SinglePPGraphPlan plan;
    if (!single_pp_compile(c, graph, plan)) return false;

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
    if (pos0 < 0 || pos0 > INT_MAX - M) return false;
    if (current().backend.layer_graph) {
        if (!v7_causal_mask(L0.mask_t, pos0, M) || !v7_indices(L0.v_slot_t, pos0, M)) return false;
        for (const auto & lp : plan.layers) {
            if (lp.pos_t != L0.pos_t || lp.kv_slot_t != L0.kv_slot_t || lp.v_slot_t != L0.v_slot_t ||
                lp.mask_t != L0.mask_t || lp.k_cache_t->ne[1] < pos0 + M || lp.v_cache_t->ne[1] < pos0 + M ||
                lp.scale != L0.scale || lp.freq_base != L0.freq_base || lp.freq_scale != L0.freq_scale) return false;
        }
    }
    for (int r = 0; r < M; ++r) {
        if (pos_h[r] != pos0 + r) return false;
    }
    if (!sl64.empty()) {
        for (int r = 0; r < M; ++r) {
            if (sl64[r] != (int64_t)(pos0 + r)) return false;
        }
    } else {
        for (int r = 0; r < M; ++r) {
            if (sl32[r] != (pos0 + r)) return false;
        }
    }

    if (plan.gather_embedding) get_rows_compute(c, plan.embd_t);

    std::vector<kunlun::PPPrefillLayerSpec> specs(plan.layers.size());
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

    kunlun::PPPrefillRunSpec run{};
    run.device          = id;
    run.M               = M;
    run.pos0            = pos0;
    run.slot0           = pos0;
    run.rope_freq_base  = L0.freq_base;
    run.rope_freq_scale = L0.freq_scale;
    run.attn_scale      = L0.scale;
    run.embd_f32        = plan.embd_t->data;
    run.layers          = specs.data();
    run.n_layers        = (int)specs.size();
    run.final_norm_w    = plan.final_norm_w ? plan.final_norm_w->data : nullptr;
    run.final_eps       = plan.final_eps;
    run.final_norm_out  = plan.final_norm_t ? plan.final_norm_t->data : nullptr;
    run.last_res_out    = plan.final_add_t  ? plan.final_add_t->data  : nullptr;

    kunlun::pp_prefill_execute(c->pp, run);

    for (const auto & lp : plan.layers) {
        kunlun::kv_max_invalidate(id, lp.k_cache_t->data, ggml_nbytes(lp.k_cache_t));
        kunlun::kv_max_invalidate(id, lp.v_cache_t->data, ggml_nbytes(lp.v_cache_t));
    }

    start_node_out = plan.start_after_node;
    if (plan.layers.back().attn_only && layer_pp_tail(c, graph, plan.layers.back().wo_out_t, plan.final_add_t)) {
        start_node_out = plan.n_nodes;
    }
    return true;
}

} // namespace kunlun_backend
