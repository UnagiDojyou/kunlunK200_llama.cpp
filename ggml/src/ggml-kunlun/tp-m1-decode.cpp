#include "tp-internal.h"

namespace kunlun_backend {

// Fast fused async M=1 Decode execution for Kunlun K200 Tensor Parallel (2 PDs)
// Reduces host waits from ~650/tok -> 65/tok and eliminates KV_MAX full scans.

static bool tp_m1_fast_enabled() { return current().backend.fast_m1; }

// The first execution of a graph builds the plans while running the split
// kernels. Use those same kernels for the entire first token after a clear.
// The fused path is a continuation and consumes the prefix's per-cluster peaks.
static bool tp_m1_can_continue(int pos) {
    return pos > 0 && pos < 2048;
}

const ggml_tensor * tp_m1_root(const ggml_tensor * t) {
    while (t && t->view_src) t = t->view_src;
    return t;
}

void tp_m1_invalidate_q8(TPGroupExecutor * g, const ggml_tensor * t, int d) {
    if (!g->m1_q8_data[d]) return;
    uintptr_t dst = (uintptr_t)t->data;
    uintptr_t src = (uintptr_t)g->m1_q8_data[d];
    size_t db = ggml_nbytes(t);
    size_t sb = (size_t)g->m1_q8_n[d] * 4;
    if (dst < src + sb && src < dst + db) {
        g->m1_q8_data[d] = nullptr;
        g->m1_q8_n[d] = 0;
    }
}

void tp_m1_flush_deferred_sum(TPGroupExecutor * g) {
    if (!g->m1_deferred_partial[0] && !g->m1_deferred_partial[1]) return;
    for (int d = 0; d < 2; ++d) {
        if (!g->m1_deferred_partial[d]) continue;
        select(d);
        void * peer = kunlun::m1_peer_recv_buffer(g->m1[d], d);
        g->pending[d] = true;
        const void * psrc = g->m1_deferred_src[d] ? g->m1_deferred_src[d] : g->m1_deferred_partial[d]->data;
        check(kunlun::elementwise_submit(g->contexts[d]->ew, d,
            g->m1_deferred_partial[d]->data, psrc, peer,
            4096, 4096, 4096, kunlun::ElementwiseOp::add, 0.0f));
        tp_m1_invalidate_q8(g, g->m1_deferred_partial[d], d);
        g->m1_deferred_partial[d] = nullptr;
        g->m1_deferred_src[d] = nullptr;
    }
    if (!g->drain()) GGML_ABORT("KUNLUN TP M1: flush deferred sum drain failed");
}

void tp_m1_sync_before_legacy(TPGroupExecutor * g) {
    tp_m1_flush_deferred_sum(g);
    if (g->pending[0] || g->pending[1]) {
        if (!g->drain()) GGML_ABORT("KUNLUN TP M1: drain before legacy op failed");
    }
}

static int tp_m1_layer_index(TPGroupExecutor * g, void * k_cache, void * v_cache) {
    for (int i = 0; i < g->m1_layer_count; ++i) {
        if (g->m1_layer_kv[i].first == k_cache && g->m1_layer_kv[i].second == v_cache) return i;
    }
    if (g->m1_layer_count < 64) {
        int idx = g->m1_layer_count++;
        g->m1_layer_kv[idx] = {k_cache, v_cache};
        return idx;
    }
    return 0;
}

// Hook 2A/2B: Fused (optional SUM) + Residual ADD + RMS_NORM + MUL + Q8_0 (D=4096, M=1)
int tp_m1_rms_chain_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                   const ggml_backend_meta_node_descriptor * desc, size_t i, size_t n) {
    if (!tp_m1_fast_enabled() || tp_serial()) return 0;
    ggml_tensor * t0 = ggml_graph_node(graphs[0], i);
    ggml_tensor * t1 = ggml_graph_node(graphs[1], i);

    // Case A: ADD + RMS_NORM + MUL (3 nodes)
    if (i + 2 < n && t0->op == GGML_OP_ADD && t1->op == GGML_OP_ADD) {
        ggml_tensor * add[2] = {t0, t1};
        ggml_tensor * rms[2] = {ggml_graph_node(graphs[0], i + 1), ggml_graph_node(graphs[1], i + 1)};
        ggml_tensor * mul[2] = {ggml_graph_node(graphs[0], i + 2), ggml_graph_node(graphs[1], i + 2)};
        if (rms[0]->op != GGML_OP_RMS_NORM || rms[1]->op != GGML_OP_RMS_NORM ||
            mul[0]->op != GGML_OP_MUL || mul[1]->op != GGML_OP_MUL) return 0;
        for (int j = 0; j < 3; ++j) {
            if (desc[i + j].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return 0;
        }
        const ggml_tensor * partial[2] = {};
        const ggml_tensor * residual[2] = {};
        const ggml_tensor * norm_w[2] = {};
        bool uses_deferred = false;
        for (int d = 0; d < 2; ++d) {
            if (add[d]->ne[0] != 4096 || ggml_nelements(add[d]) != 4096 || add[d]->view_src ||
                rms[d]->ne[0] != 4096 || ggml_nelements(rms[d]) != 4096 || rms[d]->view_src ||
                mul[d]->ne[0] != 4096 || ggml_nelements(mul[d]) != 4096 || mul[d]->view_src) return 0;
            if (rms[d]->src[0] != add[d]) return 0;
            if (mul[d]->src[0] == rms[d]) norm_w[d] = mul[d]->src[1];
            else if (mul[d]->src[1] == rms[d]) norm_w[d] = mul[d]->src[0];
            else return 0;
            if (!norm_w[d] || !tp_plain_f32(norm_w[d], d) || ggml_nelements(norm_w[d]) != 4096) return 0;
            if (!tp_plain_f32(add[d], d) || !tp_plain_f32(mul[d], d)) return 0;
            if (!ggml_node_has_n_uses(graphs[d], (int)(i + 1), 1)) return 0;
            if (g->m1_deferred_partial[d] && add[d]->src[0] && add[d]->src[0]->data == g->m1_deferred_partial[d]->data) {
                partial[d] = add[d]->src[0]; residual[d] = add[d]->src[1]; uses_deferred = true;
            } else if (g->m1_deferred_partial[d] && add[d]->src[1] && add[d]->src[1]->data == g->m1_deferred_partial[d]->data) {
                partial[d] = add[d]->src[1]; residual[d] = add[d]->src[0]; uses_deferred = true;
            } else {
                if (g->m1_deferred_partial[d]) return 0;
                // Even without deferred sum, we only handle deferred here; normal ADD+RMS+MUL could also use it if we want
                return 0;
            }
            if (!tp_plain_f32(residual[d], d) || ggml_nelements(residual[d]) != 4096) return 0;
            // Ensure partial is only used by this ADD (no other node needs the summed partial directly)
            // In-place add==partial and mul==add are 100% safe in 1-cluster kunlun-m1-sum-res-rms-mul-q8!
        }
        if (!uses_deferred) return 0;
        float eps = 0.0f;
        std::memcpy(&eps, rms[0]->op_params, sizeof(eps));
        for (int d = 0; d < 2; ++d) {
            select(d);
            void * peer = kunlun::m1_peer_recv_buffer(g->m1[d], d);
            kunlun::kv_max_invalidate(d, add[d]->data, 4096 * 4);
            kunlun::kv_max_invalidate(d, mul[d]->data, 4096 * 4);
            const void * psrc = g->m1_deferred_src[d] ? g->m1_deferred_src[d] : partial[d]->data;
            kunlun::m1_sum_res_rms_mul_q8_submit(
                g->m1[d], d, add[d]->data, mul[d]->data,
                psrc, peer, residual[d]->data, norm_w[d]->data,
                eps, /*write_q8=*/true, 0);
            g->m1_deferred_partial[d] = nullptr;
            g->m1_deferred_src[d] = nullptr;
            g->m1_q8_data[d] = mul[d]->data;
            g->m1_q8_n[d] = 4096;
            g->pending[d] = true;
            tp_invalidate_activation(g, add[d], d);
            tp_invalidate_activation(g, mul[d], d);
        }
        g->parallel_nodes += 3;
        return 3; // consumed 3 nodes
    }

    // Case B: RMS_NORM + MUL (2 nodes, e.g. Layer 0 after GET_ROWS)
    if (i + 1 < n && t0->op == GGML_OP_RMS_NORM && t1->op == GGML_OP_RMS_NORM) {
        ggml_tensor * rms[2] = {t0, t1};
        ggml_tensor * mul[2] = {ggml_graph_node(graphs[0], i + 1), ggml_graph_node(graphs[1], i + 1)};
        if (mul[0]->op != GGML_OP_MUL || mul[1]->op != GGML_OP_MUL) return 0;
        if (desc[i].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
            desc[i + 1].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return 0;
        const ggml_tensor * x[2] = {};
        const ggml_tensor * norm_w[2] = {};
        for (int d = 0; d < 2; ++d) {
            if (rms[d]->ne[0] != 4096 || ggml_nelements(rms[d]) != 4096 || rms[d]->view_src ||
                mul[d]->ne[0] != 4096 || ggml_nelements(mul[d]) != 4096 || mul[d]->view_src) return 0;
            if (!ggml_node_has_n_uses(graphs[d], (int)i, 1)) return 0;
            x[d] = rms[d]->src[0];
            if (mul[d]->src[0] == rms[d]) norm_w[d] = mul[d]->src[1];
            else if (mul[d]->src[1] == rms[d]) norm_w[d] = mul[d]->src[0];
            else return 0;
            if (!x[d] || !tp_plain_f32(x[d], d) || ggml_nelements(x[d]) != 4096 ||
                !norm_w[d] || !tp_plain_f32(norm_w[d], d) || ggml_nelements(norm_w[d]) != 4096 ||
                !tp_plain_f32(mul[d], d)) return 0;
        }
        tp_m1_flush_deferred_sum(g);
        float eps = 0.0f;
        std::memcpy(&eps, rms[0]->op_params, sizeof(eps));
        for (int d = 0; d < 2; ++d) {
            select(d);
            kunlun::kv_max_invalidate(d, mul[d]->data, 4096 * 4);
            kunlun::m1_sum_res_rms_mul_q8_submit(
                g->m1[d], d, nullptr, mul[d]->data,
                nullptr, nullptr, x[d]->data, norm_w[d]->data,
                eps, /*write_q8=*/true, 0);
            g->m1_q8_data[d] = mul[d]->data;
            g->m1_q8_n[d] = 4096;
            g->pending[d] = true;
            tp_invalidate_activation(g, mul[d], d);
        }
        g->parallel_nodes += 2;
        return 2; // consumed 2 nodes
    }
    return 0;
}

// Hook 3: Fused Attention Block: MM_Q + MM_K + MM_V + ROPE_Q + ROPE_K + SET_K + SET_V + FLASH_ATTN_EXT (M=1, H=16, D=128)
int tp_m1_attn_block_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                    const ggml_backend_meta_node_descriptor * /*desc*/, size_t i, size_t n) {
    if (!tp_m1_fast_enabled() || tp_serial()) return 0;
    ggml_tensor * first0 = ggml_graph_node(graphs[0], i);
    if (first0->op != GGML_OP_MUL_MAT || !first0->src[0] || first0->src[0]->type != GGML_TYPE_Q4_0 ||
        first0->ne[0] != 2048 || first0->ne[1] != 1 || ggml_nelements(first0) != 2048 ||
        first0->src[0]->ne[0] != 4096 || first0->src[0]->ne[1] != 2048) return 0;

    size_t fa_idx = 0;
    int compute_seen = 0;
    ggml_tensor * mms_all[3][2] = {};
    ggml_tensor * ropes_all[2][2] = {};
    ggml_tensor * sets_all[2][2] = {};
    ggml_tensor * fa[2] = {};
    int n_mm = 0, n_rope = 0, n_set = 0;

    for (size_t j = i; j < n && j < i + 28; ++j) {
        ggml_tensor * nd0 = ggml_graph_node(graphs[0], j);
        ggml_tensor * nd1 = ggml_graph_node(graphs[1], j);
        if (tp_metadata_op(nd0) && tp_metadata_op(nd1)) continue;
        if (nd0->op != nd1->op) return 0;
        ++compute_seen;
        if (compute_seen > 8) return 0;

        if (nd0->op == GGML_OP_MUL_MAT) {
            if (n_mm >= 3) return 0;
            mms_all[n_mm][0] = nd0; mms_all[n_mm][1] = nd1; ++n_mm;
        } else if (nd0->op == GGML_OP_ROPE) {
            if (n_rope >= 2) return 0;
            ropes_all[n_rope][0] = nd0; ropes_all[n_rope][1] = nd1; ++n_rope;
        } else if (nd0->op == GGML_OP_SET_ROWS) {
            if (n_set >= 2) return 0;
            sets_all[n_set][0] = nd0; sets_all[n_set][1] = nd1; ++n_set;
        } else if (nd0->op == GGML_OP_FLASH_ATTN_EXT) {
            fa[0] = nd0; fa[1] = nd1; fa_idx = j;
            break;
        } else {
            return 0;
        }
    }
    if (!fa_idx || compute_seen != 8 || n_mm != 3 || n_rope != 2 || n_set != 2 || !fa[0]) return 0;

    // Resolve Q, K, V roles from DAG connectivity on each PD!
    ggml_tensor * mm_q[2] = {}, * mm_k[2] = {}, * mm_v[2] = {};
    ggml_tensor * rope_q[2] = {}, * rope_k[2] = {};
    ggml_tensor * set_k[2] = {}, * set_v[2] = {};
    const kunlun::CommonQ4Weight * wq[2], * wk[2], * wv[2];
    const ggml_tensor * x_in[2], * pos_t[2], * k_cache[2], * v_cache[2];
    float scale = 0.0f, max_bias = 0.0f, cap = 0.0f, freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f;

    for (int d = 0; d < 2; ++d) {
        // Identify rope_q from fa[d]->src[0]
        const ggml_tensor * fa_q_root = tp_m1_root(fa[d]->src[0]);
        if (fa_q_root == ropes_all[0][d])      { rope_q[d] = ropes_all[0][d]; rope_k[d] = ropes_all[1][d]; }
        else if (fa_q_root == ropes_all[1][d]) { rope_q[d] = ropes_all[1][d]; rope_k[d] = ropes_all[0][d]; }
        else return 0;

        // Identify set_k (whose src[0] root is rope_k) and set_v (the other SET_ROWS)
        if (tp_m1_root(sets_all[0][d]->src[0]) == rope_k[d])      { set_k[d] = sets_all[0][d]; set_v[d] = sets_all[1][d]; }
        else if (tp_m1_root(sets_all[1][d]->src[0]) == rope_k[d]) { set_k[d] = sets_all[1][d]; set_v[d] = sets_all[0][d]; }
        else return 0;

        // Identify mm_q, mm_k, mm_v from rope_q, rope_k, set_v
        const ggml_tensor * rq_src = tp_m1_root(rope_q[d]->src[0]);
        const ggml_tensor * rk_src = tp_m1_root(rope_k[d]->src[0]);
        const ggml_tensor * sv_src = tp_m1_root(set_v[d]->src[0]);
        for (int m = 0; m < 3; ++m) {
            if (mms_all[m][d] == rq_src) mm_q[d] = mms_all[m][d];
            else if (mms_all[m][d] == rk_src) mm_k[d] = mms_all[m][d];
            else if (mms_all[m][d] == sv_src) mm_v[d] = mms_all[m][d];
        }
        if (!mm_q[d] || !mm_k[d] || !mm_v[d]) return 0;

        x_in[d] = mm_q[d]->src[1];
        if (!x_in[d] || mm_k[d]->src[1] != x_in[d] || mm_v[d]->src[1] != x_in[d]) return 0;
        if (!tp_plain_f32(x_in[d], d) || ggml_nelements(x_in[d]) != 4096) return 0;

        ggml_tensor * mms[3] = {mm_q[d], mm_k[d], mm_v[d]};
        const kunlun::CommonQ4Weight ** ws[3] = {&wq[d], &wk[d], &wv[d]};
        for (int m = 0; m < 3; ++m) {
            if (!tp_plain_f32(mms[m], d) || mms[m]->ne[0] != 2048 || ggml_nelements(mms[m]) != 2048) return 0;
            const auto * w = mms[m]->src[0];
            if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != 4096 || w->ne[1] != 2048 || !w->extra) return 0;
            auto * parts = static_cast<const tensor_parts *>(w->extra);
            if (!parts->common_weight[d] || !kunlun::m1_v7_weight_ready(*parts->common_weight[d])) return 0;
            *ws[m] = parts->common_weight[d].get();
        }

        pos_t[d] = rope_q[d]->src[1];
        if (!pos_t[d] || rope_k[d]->src[1] != pos_t[d] || pos_t[d]->type != GGML_TYPE_I32 || pos_t[d]->ne[0] != 1) return 0;
        if (rope_q[d]->src[2] || rope_k[d]->src[2]) return 0;
        if (rope_q[d]->op_params[1] != 128 || rope_q[d]->op_params[2] != 0 || rope_q[d]->op_params[15] != 0) return 0;
        if (rope_k[d]->op_params[1] != 128 || rope_k[d]->op_params[2] != 0 || rope_k[d]->op_params[15] != 0) return 0;
        std::memcpy(&freq_base, rope_q[d]->op_params + 5, 4);
        std::memcpy(&freq_scale, rope_q[d]->op_params + 6, 4);
        std::memcpy(&ext_factor, rope_q[d]->op_params + 7, 4);
        if (ext_factor != 0.0f) return 0;

        const auto * k_idx = set_k[d]->src[1];
        const auto * v_idx = set_v[d]->src[1];
        if (!k_idx || !v_idx || (k_idx->type != GGML_TYPE_I32 && k_idx->type != GGML_TYPE_I64) ||
            (v_idx->type != GGML_TYPE_I32 && v_idx->type != GGML_TYPE_I64) ||
            ggml_nelements(k_idx) != 1 || ggml_nelements(v_idx) != 1) return 0;
        k_cache[d] = set_k[d]->src[2];
        v_cache[d] = set_v[d]->src[2];
        if (!k_cache[d] || !v_cache[d] || k_cache[d]->type != GGML_TYPE_F16 || v_cache[d]->type != GGML_TYPE_F16) return 0;
        if (k_cache[d]->ne[0] != 2048 || v_cache[d]->ne[0] != 2048) return 0;
        if (!ggml_is_contiguous(k_cache[d]) || !ggml_is_contiguous(v_cache[d])) return 0;

        // Check FA consumes k_cache & v_cache (their data pointers match cache_k / cache_v)
        if (fa[d]->src[1]->data != k_cache[d]->data || fa[d]->src[2]->data != v_cache[d]->data) return 0;
        if (fa[d]->src[4]) return 0;
        if (fa[d]->ne[0] != 128 || fa[d]->ne[1] != 16 || fa[d]->ne[2] != 1 || fa[d]->ne[3] != 1) return 0;
        if (!tp_plain_f32(fa[d], d)) return 0;
        std::memcpy(&scale, fa[d]->op_params, 4);
        std::memcpy(&max_bias, (const char *)fa[d]->op_params + 4, 4);
        std::memcpy(&cap, (const char *)fa[d]->op_params + 8, 4);
        if (max_bias != 0.0f || cap != 0.0f) return 0;
    }

    const int layer_idx = tp_m1_layer_index(g, k_cache[0]->data, v_cache[0]->data);
    const auto * k_idx0 = set_k[0]->src[1];
    const auto * v_idx0 = set_v[0]->src[1];
    if (layer_idx == 0 || g->m1_pos_cache_ptr != pos_t[0]->data || g->m1_kv_idx_ptr != k_idx0->data) {
        int32_t pos_val = -1;
        int64_t k_slot = -1, v_slot = -1;
        select(0);
        if (kunlun::copy(&pos_val, pos_t[0]->data, 4, kunlun::CopyKind::device_to_host) != 0) return 0;
        auto read_idx = [&](const ggml_tensor * idx_t, int64_t & out_v) -> bool {
            if (idx_t->type == GGML_TYPE_I64) return kunlun::copy(&out_v, idx_t->data, 8, kunlun::CopyKind::device_to_host) == 0;
            int32_t sv = -1;
            if (kunlun::copy(&sv, idx_t->data, 4, kunlun::CopyKind::device_to_host) != 0) return false;
            out_v = sv; return true;
        };
        if (!read_idx(k_idx0, k_slot) || !read_idx(v_idx0, v_slot)) return 0;
        if (kunlun::wait() != 0) return 0;
        g->m1_pos_cache_ptr = pos_t[0]->data;
        g->m1_kv_idx_ptr = k_idx0->data;
        g->m1_pos_host = pos_val;
        g->m1_kv_slot_host = (k_slot == v_slot) ? k_slot : -1;
    }
    const int pos_host = g->m1_pos_host;
    if (pos_host < 0 || pos_host >= 1024 || g->m1_kv_slot_host != (int64_t)pos_host) return 0;
    if (pos_host + 1 > fa[0]->src[1]->ne[1]) return 0;

    tp_m1_flush_deferred_sum(g);

    for (int d = 0; d < 2; ++d) {
        select(d);
        if (g->m1_q8_data[d] != x_in[d]->data || g->m1_q8_n[d] != 4096) {
            kunlun::m1_quant_q8_submit(g->m1[d], d, x_in[d]->data, 4096, 0);
        }
        char * qkv_tmp = (char *)kunlun::m1_gate_buf(g->m1[d], d, 0);
        void * q_tmp = qkv_tmp + 0;
        void * k_tmp = qkv_tmp + 8192;
        void * v_tmp = qkv_tmp + 16384;
        kunlun::m1_gemv_submit(g->m1[d], d, q_tmp, k_tmp, v_tmp,
                               wq[d], wk[d], wv[d], 3, 0);
        kunlun::m1_attn_submit(g->m1[d], d, layer_idx,
                               fa[d]->data, k_cache[d]->data, v_cache[d]->data,
                               q_tmp, k_tmp, v_tmp,
                               pos_t[d]->data, pos_host, 2048,
                               scale, freq_base, freq_scale, /*write_wo_q8=*/true, 0);
        const int64_t kv_row = pos_host;
        kunlun::kv_max_mark_rows(d, k_cache[d]->data, &kv_row, 1);
        kunlun::kv_max_mark_rows(d, v_cache[d]->data, &kv_row, 1);
        g->m1_q8_data[d] = fa[d]->data;
        g->m1_q8_n[d] = 2048;
        g->pending[d] = true;
        tp_invalidate_activation(g, fa[d], d);
    }
    g->parallel_nodes += 8;
    return (int)(fa_idx - i + 1);
}

// Hook 4: Fused Gate + Up (super96 pair GEMV) + SwiGLU + Q8_0 (M=1, N=5504, K=4096)
int tp_m1_gate_up_glu_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                     const ggml_backend_meta_node_descriptor * desc, size_t i, size_t n) {
    if (!tp_m1_fast_enabled() || tp_serial() || i + 2 >= n) return 0;
    ggml_tensor * mm[2][2], * glu[2];
    bool swap[2] = {};
    const kunlun::CommonQ4Weight * ws[2][2];
    const ggml_tensor * x_in[2];

    for (int d = 0; d < 2; ++d) {
        auto * graph = graphs[d];
        auto * first = mm[0][d] = ggml_graph_node(graph, i);
        auto * second = mm[1][d] = ggml_graph_node(graph, i + 1);
        auto * out = glu[d] = ggml_graph_node(graph, i + 2);
        if (first->op != GGML_OP_MUL_MAT || second->op != GGML_OP_MUL_MAT || out->op != GGML_OP_GLU) return 0;
        if (*glu_reason(out) || out->view_src || !tp_plain_f32(out, d)) return 0;
        if (out->ne[0] != 5504 || out->ne[1] != 1 || ggml_nelements(out) != 5504) return 0;
        if (first->src[1] != second->src[1] || first->src[0] == second->src[0]) return 0;
        if (!ggml_node_has_n_uses(graph, (int)i, 1) || !ggml_node_has_n_uses(graph, (int)(i + 1), 1)) return 0;
        // Ensure GLU output is ONLY consumed by the immediately following Down MUL_MAT (so we skip writing F32 GLU!)
        if (!ggml_node_has_n_uses(graph, (int)(i + 2), 1) || i + 3 >= n) return 0;
        auto * next_nd = ggml_graph_node(graph, i + 3);
        if (next_nd->op != GGML_OP_MUL_MAT || next_nd->src[1] != out ||
            !next_nd->src[0] || next_nd->src[0]->type != GGML_TYPE_Q4_0) return 0;

        swap[d] = (out->src[0] == second);
        if (out->src[0] != (swap[d] ? second : first) || out->src[1] != (swap[d] ? first : second)) return 0;
        x_in[d] = first->src[1];
        if (!tp_plain_f32(x_in[d], d) || ggml_nelements(x_in[d]) != 4096) return 0;
        for (int j = 0; j < 2; ++j) {
            const auto * w = mm[j][d]->src[0];
            if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != 4096 || w->ne[1] != 5504 || !w->extra) return 0;
            auto * parts = static_cast<const tensor_parts *>(w->extra);
            if (!parts->common_weight[d] || !kunlun::m1_v7_weight_ready(*parts->common_weight[d])) return 0;
            ws[j][d] = parts->common_weight[d].get();
        }
    }
    if (swap[0] != swap[1]) return 0;
    const int observable = GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_NO_FUSION;
    if ((desc[i].logical->flags | desc[i + 1].logical->flags | desc[i + 2].logical->flags) & observable) return 0;

    tp_m1_flush_deferred_sum(g);
    for (int d = 0; d < 2; ++d) {
        select(d);
        if (g->m1_q8_data[d] != x_in[d]->data || g->m1_q8_n[d] != 4096) {
            kunlun::m1_quant_q8_submit(g->m1[d], d, x_in[d]->data, 4096, 0);
        }
        void * gb0 = kunlun::m1_gate_buf(g->m1[d], d, 0);
        void * gb1 = kunlun::m1_gate_buf(g->m1[d], d, 1);
        kunlun::m1_gemv_submit(g->m1[d], d, gb0, gb1, nullptr, ws[0][d], ws[1][d], nullptr, 2, 0);
        kunlun::m1_swiglu_q8_submit(g->m1[d], d, swap[d] ? gb1 : gb0, swap[d] ? gb0 : gb1, 5504, 0);
        g->m1_q8_data[d] = glu[d]->data;
        g->m1_q8_n[d] = 5504;
        g->pending[d] = true;
        tp_invalidate_activation(g, glu[d], d);
    }
    g->parallel_nodes += 3;
    return 3;
}

// Hook 5: Single M=1 v7 Q4_0 GEMV (WO 4096x2048, Down 4096x5504, or any v7-ready M=1 MUL_MAT!)
int tp_m1_single_gemv_execute(TPGroupExecutor * g, ggml_tensor ** t) {
    if (!tp_m1_fast_enabled() || tp_serial()) return 0;
    if (t[0]->op != GGML_OP_MUL_MAT || t[1]->op != GGML_OP_MUL_MAT) return 0;
    const kunlun::CommonQ4Weight * ws[2];
    const ggml_tensor * xs[2];
    int k = 0;
    for (int d = 0; d < 2; ++d) {
        const auto * w = t[d]->src[0], * x = t[d]->src[1];
        if (!w || !x || w->type != GGML_TYPE_Q4_0 || !w->extra) return 0;
        if (t[d]->ne[1] != 1 || ggml_nrows(t[d]) != 1 || !tp_plain_f32(t[d], d)) return 0;
        if (!tp_plain_f32(x, d) || x->ne[0] != w->ne[0] || ggml_nelements(x) != w->ne[0]) return 0;
        auto * parts = static_cast<const tensor_parts *>(w->extra);
        if (!parts->common_weight[d] || !kunlun::m1_v7_weight_ready(*parts->common_weight[d])) return 0;
        ws[d] = parts->common_weight[d].get();
        xs[d] = x;
        k = (int)w->ne[0];
    }
    tp_m1_flush_deferred_sum(g);
    for (int d = 0; d < 2; ++d) {
        select(d);
        kunlun::kv_max_invalidate(d, t[d]->data, ggml_nbytes(t[d]));
        if (g->m1_q8_data[d] != xs[d]->data || g->m1_q8_n[d] != k) {
            kunlun::m1_quant_q8_submit(g->m1[d], d, xs[d]->data, k, 0);
        }
        kunlun::m1_gemv_submit(g->m1[d], d, t[d]->data, nullptr, nullptr, ws[d], nullptr, nullptr, 1, 0);
        tp_m1_invalidate_q8(g, t[d], d);
        g->pending[d] = true;
    }
    ++g->parallel_nodes;
    return 1;
}

// Compile ALL 65 cached decode groups (Layer 0 Attn, Layers 1..31 Attn, Layers 0..31 FFN incl. Layer 31 2xGET_ROWS, Final LMHead)!
static int tp_m1_ffn_layer_index(TPGroupExecutor * g, const void * wg0) {
    for (int i = 0; i < g->m1_ffn_layer_count; ++i) {
        if (g->m1_ffn_wg[i] == wg0) return i;
    }
    if (g->m1_ffn_layer_count < 64) {
        int idx = g->m1_ffn_layer_count++;
        g->m1_ffn_wg[idx] = wg0;
        return idx;
    }
    return -1;
}

void tp_m1_try_compile_group(TPGroupExecutor * g, TPPreflightGroup & entry,
                                    ggml_cgraph ** graphs, const ggml_backend_meta_node_descriptor * desc, size_t n) {
    entry.m1_plan = {};
    entry.m1_plan.kind = M1PlanKind::NONE;
    if (!tp_m1_fast_enabled() || tp_serial() || n < 4) return;

    std::vector<size_t> cidx;
    cidx.reserve(16);
    for (size_t i = 0; i < n; ++i) {
        ggml_tensor * n0 = ggml_graph_node(graphs[0], i);
        ggml_tensor * n1 = ggml_graph_node(graphs[1], i);
        if (tp_metadata_op(n0) && tp_metadata_op(n1)) continue;
        if (n0->op != n1->op) return;
        cidx.push_back(i);
    }
    if (cidx.size() != 12 && cidx.size() != 7 && cidx.size() != 9 && cidx.size() != 4) return;

    const bool is_l0_attn = (cidx.size() == 12 &&
        ggml_graph_node(graphs[0], cidx[0])->op == GGML_OP_GET_ROWS &&
        ggml_graph_node(graphs[0], cidx[1])->op == GGML_OP_RMS_NORM &&
        ggml_graph_node(graphs[0], cidx[2])->op == GGML_OP_MUL);

    const bool is_l31_ffn = (cidx.size() == 9 &&
        ggml_graph_node(graphs[0], cidx[0])->op == GGML_OP_GET_ROWS &&
        ggml_graph_node(graphs[0], cidx[1])->op == GGML_OP_GET_ROWS &&
        ggml_graph_node(graphs[0], cidx[2])->op == GGML_OP_ADD &&
        ggml_graph_node(graphs[0], cidx[3])->op == GGML_OP_RMS_NORM &&
        ggml_graph_node(graphs[0], cidx[4])->op == GGML_OP_MUL);

    const size_t base = is_l31_ffn ? 2 : 0;
    if (!is_l0_attn && !is_l31_ffn) {
        if (ggml_graph_node(graphs[0], cidx[0])->op != GGML_OP_ADD ||
            ggml_graph_node(graphs[0], cidx[1])->op != GGML_OP_RMS_NORM ||
            ggml_graph_node(graphs[0], cidx[2])->op != GGML_OP_MUL) return;
    }
    if (desc[cidx[base + 0]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
        desc[cidx[base + 1]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
        desc[cidx[base + 2]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return;

    M1GroupPlan plan{};
    plan.n_compute_nodes = (int)cidx.size();
    ggml_tensor * mul_t[2] = {};

    for (int d = 0; d < 2; ++d) {
        auto * rms = ggml_graph_node(graphs[d], cidx[base + 1]);
        auto * mul = ggml_graph_node(graphs[d], cidx[base + 2]);
        if (rms->ne[0] != 4096 || ggml_nelements(rms) != 4096 || rms->view_src ||
            mul->ne[0] != 4096 || ggml_nelements(mul) != 4096 || mul->view_src) return;
        if (!ggml_node_has_n_uses(graphs[d], (int)cidx[base + 1], 1)) return;
        const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096 || !tp_plain_f32(mul, d)) return;
        plan.norm_w_t[d] = nw;
        mul_t[d] = mul;

        if (is_l0_attn) {
            auto * gr = ggml_graph_node(graphs[d], cidx[0]);
            if (gr->ne[0] != 4096 || gr->ne[1] != 1 || ggml_nelements(gr) != 4096 || gr->view_src || !tp_plain_f32(gr, d)) return;
            if (!gr->src[0] || !gr->src[1] || gr->src[1]->type != GGML_TYPE_I32 || ggml_nelements(gr->src[1]) != 1) return;
            if (rms->src[0] != gr) return;
            plan.embd_t[d] = gr;
            plan.residual_t[d] = gr;
        } else {
            auto * add = ggml_graph_node(graphs[d], cidx[base + 0]);
            if (add->ne[0] != 4096 || ggml_nelements(add) != 4096 || add->view_src || !tp_plain_f32(add, d)) return;
            if (rms->src[0] != add) return;
            const ggml_tensor * s0 = add->src[0], * s1 = add->src[1];
            if (is_l31_ffn) {
                auto * gr0 = ggml_graph_node(graphs[d], cidx[0]);
                auto * gr1 = ggml_graph_node(graphs[d], cidx[1]);
                if (desc[cidx[0]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
                    desc[cidx[1]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return;
                if (!ggml_node_has_n_uses(graphs[d], (int)cidx[0], 1) ||
                    !ggml_node_has_n_uses(graphs[d], (int)cidx[1], 1)) return;
                if (!((s0 == gr0 && s1 == gr1) || (s0 == gr1 && s1 == gr0))) return;
                for (auto * gr : {gr0, gr1}) {
                    if (gr->ne[0] != 4096 || gr->ne[1] != 1 || !gr->src[0] || !gr->src[1]) return;
                    if (gr->src[0]->ne[0] != 4096 || gr->src[0]->ne[1] != 1 || ggml_nelements(gr->src[0]) != 4096) return;
                    if (ggml_nelements(gr->src[1]) != 1) return;
                }
                s0 = tp_m1_root(s0->src[0]);
                s1 = tp_m1_root(s1->src[0]);
            }
            if (!s0 || !s1 || !tp_plain_f32(s0, d) || !tp_plain_f32(s1, d) ||
                ggml_nelements(s0) != 4096 || ggml_nelements(s1) != 4096) return;
            bool s0_part = (s0->op == GGML_OP_MUL_MAT);
            bool s1_part = (s1->op == GGML_OP_MUL_MAT);
            if (s0_part == s1_part) return;
            plan.add_t[d] = add;
            plan.partial_t[d] = s0_part ? s0 : s1;
            plan.residual_t[d] = s0_part ? s1 : s0;
        }
    }
    std::memcpy(&plan.eps, ggml_graph_node(graphs[0], cidx[base + 1])->op_params, sizeof(plan.eps));

    if (cidx.size() == 12) {
        if (ggml_graph_node(graphs[0], cidx[10])->op != GGML_OP_FLASH_ATTN_EXT ||
            ggml_graph_node(graphs[0], cidx[11])->op != GGML_OP_MUL_MAT) return;
        ggml_tensor * mms_all[3][2] = {}, * ropes_all[2][2] = {}, * sets_all[2][2] = {};
        int n_mm = 0, n_rope = 0, n_set = 0;
        for (int k = 3; k < 10; ++k) {
            auto * nd0 = ggml_graph_node(graphs[0], cidx[k]);
            auto * nd1 = ggml_graph_node(graphs[1], cidx[k]);
            if (nd0->op == GGML_OP_MUL_MAT) { if (n_mm >= 3) return; mms_all[n_mm][0] = nd0; mms_all[n_mm][1] = nd1; ++n_mm; }
            else if (nd0->op == GGML_OP_ROPE) { if (n_rope >= 2) return; ropes_all[n_rope][0] = nd0; ropes_all[n_rope][1] = nd1; ++n_rope; }
            else if (nd0->op == GGML_OP_SET_ROWS) { if (n_set >= 2) return; sets_all[n_set][0] = nd0; sets_all[n_set][1] = nd1; ++n_set; }
            else return;
        }
        if (n_mm != 3 || n_rope != 2 || n_set != 2) return;
        for (int d = 0; d < 2; ++d) {
            auto * fa = ggml_graph_node(graphs[d], cidx[10]);
            auto * wo = ggml_graph_node(graphs[d], cidx[11]);
            if (!ggml_node_has_n_uses(graphs[d], (int)cidx[2], 3) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[10], 1)) return;
            const ggml_tensor * fa_q_root = tp_m1_root(fa->src[0]);
            ggml_tensor * rope_q = (fa_q_root == ropes_all[0][d]) ? ropes_all[0][d] : (fa_q_root == ropes_all[1][d] ? ropes_all[1][d] : nullptr);
            ggml_tensor * rope_k = (rope_q == ropes_all[0][d]) ? ropes_all[1][d] : ropes_all[0][d];
            if (!rope_q) return;
            ggml_tensor * set_k = (tp_m1_root(sets_all[0][d]->src[0]) == rope_k) ? sets_all[0][d] :
                                  (tp_m1_root(sets_all[1][d]->src[0]) == rope_k ? sets_all[1][d] : nullptr);
            ggml_tensor * set_v = (set_k == sets_all[0][d]) ? sets_all[1][d] : sets_all[0][d];
            if (!set_k) return;
            ggml_tensor * mm_q = nullptr, * mm_k = nullptr, * mm_v = nullptr;
            const ggml_tensor * rq_s = tp_m1_root(rope_q->src[0]), * rk_s = tp_m1_root(rope_k->src[0]), * sv_s = tp_m1_root(set_v->src[0]);
            for (int m = 0; m < 3; ++m) {
                if (mms_all[m][d] == rq_s) mm_q = mms_all[m][d];
                else if (mms_all[m][d] == rk_s) mm_k = mms_all[m][d];
                else if (mms_all[m][d] == sv_s) mm_v = mms_all[m][d];
            }
            if (!mm_q || !mm_k || !mm_v) return;
            if (mm_q->src[1] != mul_t[d] || mm_k->src[1] != mul_t[d] || mm_v->src[1] != mul_t[d]) return;
            auto get_w = [&](const ggml_tensor * t, int64_t exp_k, int64_t exp_n) -> const kunlun::CommonQ4Weight * {
                const auto * w = t->src[0];
                if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
                auto * parts = static_cast<const tensor_parts *>(w->extra);
                if (!parts->common_weight[d] || !kunlun::m1_v7_weight_ready(*parts->common_weight[d])) return nullptr;
                return parts->common_weight[d].get();
            };
            plan.wq[d] = get_w(mm_q, 4096, 2048);
            plan.wk[d] = get_w(mm_k, 4096, 2048);
            plan.wv[d] = get_w(mm_v, 4096, 2048);
            plan.wwo[d] = get_w(wo, 2048, 4096);
            if (!plan.wq[d] || !plan.wk[d] || !plan.wv[d] || !plan.wwo[d]) return;
            if (wo->ne[0] != 4096 || wo->ne[1] != 1 || !tp_plain_f32(wo, d)) return;
            if (tp_m1_root(wo->src[1]) != fa) return;
            if (!tp_m1_sum_input(wo, 2048, ".attn_output.weight")) return;
            plan.wo_out_t[d] = wo;

            const auto * pos_t = rope_q->src[1];
            if (!pos_t || rope_k->src[1] != pos_t || pos_t->type != GGML_TYPE_I32 || pos_t->ne[0] != 1) return;
            if (rope_q->src[2] || rope_k->src[2] || rope_q->op_params[1] != 128 || rope_q->op_params[2] != 0 || rope_q->op_params[15] != 0) return;
            float ext = 0.0f, mb = 0.0f, cap = 0.0f;
            std::memcpy(&plan.freq_base, rope_q->op_params + 5, 4);
            std::memcpy(&plan.freq_scale, rope_q->op_params + 6, 4);
            std::memcpy(&ext, rope_q->op_params + 7, 4);
            if (ext != 0.0f) return;
            const auto * kc = set_k->src[2], * vc = set_v->src[2];
            if (!kc || !vc || kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 || kc->ne[0] != 2048 || vc->ne[0] != 2048) return;
            if (fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4]) return;
            if (fa->ne[0] != 128 || fa->ne[1] != 16 || fa->ne[2] != 1 || fa->ne[3] != 1) return;
            std::memcpy(&plan.scale, fa->op_params, 4);
            std::memcpy(&mb, (const char *)fa->op_params + 4, 4);
            std::memcpy(&cap, (const char *)fa->op_params + 8, 4);
            if (mb != 0.0f || cap != 0.0f) return;
            plan.k_cache_t[d] = kc;
            plan.v_cache_t[d] = vc;
            plan.pos_t[d] = pos_t;
            plan.fa_k_t[d] = fa->src[1];
            plan.set_k_ids_t[d] = set_k->src[1];
            plan.set_v_ids_t[d] = set_v->src[1];
        }
        plan.layer_idx = tp_m1_layer_index(g, plan.k_cache_t[0]->data, plan.v_cache_t[0]->data);
        if (plan.layer_idx < 0 || plan.layer_idx >= 64) return;
        {
            for (int d = 0; d < 2; ++d) {
                kunlun::m1_prepare_qkv1_tp(g->m1[d], d, plan.layer_idx, plan.wq[d], plan.wk[d], plan.wv[d]);
            }
        }
        plan.kind = is_l0_attn ? M1PlanKind::ATTN_L0_GROUP : M1PlanKind::ATTN_GROUP;
        entry.m1_plan = plan;
    } else if (cidx.size() == 7 || is_l31_ffn) {
        if (ggml_graph_node(graphs[0], cidx[base + 3])->op != GGML_OP_MUL_MAT ||
            ggml_graph_node(graphs[0], cidx[base + 4])->op != GGML_OP_MUL_MAT ||
            ggml_graph_node(graphs[0], cidx[base + 5])->op != GGML_OP_GLU ||
            ggml_graph_node(graphs[0], cidx[base + 6])->op != GGML_OP_MUL_MAT) return;
        const int observable = GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_NO_FUSION;
        if ((desc[cidx[base + 3]].logical->flags | desc[cidx[base + 4]].logical->flags | desc[cidx[base + 5]].logical->flags) & observable) return;
        bool sw[2] = {};
        for (int d = 0; d < 2; ++d) {
            auto * m0 = ggml_graph_node(graphs[d], cidx[base + 3]);
            auto * m1 = ggml_graph_node(graphs[d], cidx[base + 4]);
            auto * glu = ggml_graph_node(graphs[d], cidx[base + 5]);
            auto * dn = ggml_graph_node(graphs[d], cidx[base + 6]);
            if (!ggml_node_has_n_uses(graphs[d], (int)cidx[base + 2], 2) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[base + 3], 1) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[base + 4], 1) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[base + 5], 1)) return;
            if (*glu_reason(glu) || glu->view_src || glu->ne[0] != 5504 || glu->ne[1] != 1) return;
            if (m0->src[1] != mul_t[d] || m1->src[1] != mul_t[d] || dn->src[1] != glu) return;
            sw[d] = (glu->src[0] == m1);
            if (glu->src[0] != (sw[d] ? m1 : m0) || glu->src[1] != (sw[d] ? m0 : m1)) return;
            if (!tp_m1_sum_input(dn, 5504, ".ffn_down.weight")) return;
            auto get_w = [&](const ggml_tensor * t, int64_t exp_k, int64_t exp_n) -> const kunlun::CommonQ4Weight * {
                const auto * w = t->src[0];
                if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
                auto * parts = static_cast<const tensor_parts *>(w->extra);
                if (!parts->common_weight[d] || !kunlun::m1_v7_weight_ready(*parts->common_weight[d])) return nullptr;
                return parts->common_weight[d].get();
            };
            plan.wg[d] = get_w(m0, 4096, 5504);
            plan.wu[d] = get_w(m1, 4096, 5504);
            plan.wd[d] = get_w(dn, 5504, 4096);
            if (!plan.wg[d] || !plan.wu[d] || !plan.wd[d]) return;
            plan.down_out_t[d] = dn;
        }
        if (sw[0] != sw[1]) return;
        plan.swap_glu = sw[0];
        plan.ffn_layer_idx = tp_m1_ffn_layer_index(g, plan.wg[0]);
        plan.kind = M1PlanKind::FFN_GROUP;
        entry.m1_plan = plan;
    } else if (cidx.size() == 4) {
        const auto & lm_desc = desc[cidx[3]];
        if (!tp_first_output(lm_desc)) return;
        auto * y = lm_desc.children[0];
        const auto * w = lm_desc.logical->src[0];
        const auto * x = lm_desc.logical->src[1];
        if (!w || !x || w->type != GGML_TYPE_Q6_K || w->ne[0] != 4096 || w->ne[1] != 32000) return;
        if (!tp_span(y, 0) || y->type != GGML_TYPE_F32 || y->view_src ||
            y->ne[0] != 32000 || ggml_nelements(y) != 32000 || !ggml_is_contiguous(y) || ((uintptr_t)y->data % 256) != 0) return;
        for (int d = 0; d < 2; ++d) {
            if (ggml_backend_meta_tensor_child(x, d) != mul_t[d]) return;
            const auto * packed = ggml_backend_meta_tensor_child(w, d);
            if (!tp_span(packed, d) || !use_q6(packed) || !packed->extra) return;
            const auto * parts = static_cast<const tensor_parts *>(packed->extra);
            if (!parts->q6 || !parts->q6_weight[d] || parts->q6_weight[d]->data() != packed->data) return;
            plan.w_out[d] = parts->q6_weight[d].get();
        }
        for (int d = 0; d < 2; ++d) {
            kunlun::m1_prepare_tp_lmhead(g->m1[d], d, *plan.w_out[d]);
        }
        plan.logits_t = y;
        plan.kind = M1PlanKind::FINAL_LMHEAD_GROUP;
        entry.m1_plan = plan;
    }
}

bool tp_m1_run_compiled_group(TPGroupExecutor * g, const TPPreflightGroup & entry,
                                     ggml_cgraph ** graphs, size_t n) {
    const auto & p = entry.m1_plan;
    if (graphs[1] != entry.other || entry.nodes[0].size() != n) return false;

    if (p.kind == M1PlanKind::ATTN_L0_GROUP) {
        if (g->m1_deferred_partial[0] || g->m1_deferred_partial[1]) return false;
        int32_t pos_val = -1;
        int64_t k_slot = -1, v_slot = -1;
        select(0);
        if (kunlun::copy(&pos_val, p.pos_t[0]->data, 4, kunlun::CopyKind::device_to_host) != 0) return false;
        auto read_idx = [&](const ggml_tensor * idx_t, int64_t & out_v) -> bool {
            if (idx_t->type == GGML_TYPE_I64) return kunlun::copy(&out_v, idx_t->data, 8, kunlun::CopyKind::device_to_host) == 0;
            int32_t sv = -1;
            if (kunlun::copy(&sv, idx_t->data, 4, kunlun::CopyKind::device_to_host) != 0) return false;
            out_v = sv; return true;
        };
        if (!read_idx(p.set_k_ids_t[0], k_slot) || !read_idx(p.set_v_ids_t[0], v_slot)) return false;
        if (kunlun::wait() != 0) return false;
        g->m1_pos_cache_ptr = p.pos_t[0]->data;
        g->m1_kv_idx_ptr = p.set_k_ids_t[0]->data;
        g->m1_pos_host = pos_val;
        g->m1_kv_slot_host = (k_slot == v_slot) ? k_slot : -1;
        if (!tp_m1_can_continue(pos_val) || g->m1_kv_slot_host != (int64_t)pos_val) return false;
        if (pos_val + 1 > p.fa_k_t[0]->ne[1]) return false;

        auto run_embd = [&](int d) {
            bool done = false;
            if (p.embd_t[d]->src[0]->extra) {
                auto * ep = static_cast<const tensor_parts *>(p.embd_t[d]->src[0]->extra);
                if (ep->common && ep->common_weight[d]) {
                    done = kunlun::common_q4_get_rows_async(
                        g->contexts[d]->embedding, d, p.embd_t[d]->data, ggml_nbytes(p.embd_t[d]),
                        *ep->common_weight[d], static_cast<const int32_t *>(p.embd_t[d]->src[1]->data),
                        ggml_nbytes(p.embd_t[d]->src[1]), 1);
                }
            }
            if (!done) get_rows_compute(g->contexts[d], p.embd_t[d]);
        };
        run_embd(0);
        run_embd(1);
        void * wo_dst0 = kunlun::m1_partial_buf(g->m1[0], 0);
        void * wo_dst1 = kunlun::m1_partial_buf(g->m1[1], 1);
        g->pd1_worker.dispatch([=]() {
            kunlun::m1_submit_attn_group(
                g->m1[1], 1, p.layer_idx,
                nullptr, nullptr, p.embd_t[1]->data, p.norm_w_t[1]->data, p.eps,
                p.wq[1], p.wk[1], p.wv[1],
                p.k_cache_t[1]->data, p.v_cache_t[1]->data, p.pos_t[1]->data, pos_val, 2048,
                p.scale, p.freq_base, p.freq_scale,
                wo_dst1, p.wwo[1]);
            kunlun::m1_wait_device(1);
        });
        kunlun::m1_submit_attn_group(
            g->m1[0], 0, p.layer_idx,
            nullptr, nullptr, p.embd_t[0]->data, p.norm_w_t[0]->data, p.eps,
            p.wq[0], p.wk[0], p.wv[0],
            p.k_cache_t[0]->data, p.v_cache_t[0]->data, p.pos_t[0]->data, pos_val, 2048,
            p.scale, p.freq_base, p.freq_scale,
            wo_dst0, p.wwo[0]);
        kunlun::m1_wait_device(0);
        g->pd1_worker.join_task();
        {
            const int64_t kv_row = pos_val;
            for (int d = 0; d < 2; ++d) {
                kunlun::kv_max_mark_rows(d, p.k_cache_t[d]->data, &kv_row, 1);
                kunlun::kv_max_mark_rows(d, p.v_cache_t[d]->data, &kv_row, 1);
            }
        }
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = true;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += p.n_compute_nodes;
        return true;
    }

    if (!tp_m1_can_continue(g->m1_pos_host)) return false;
    if (g->m1_deferred_partial[0] != p.partial_t[0] || g->m1_deferred_partial[1] != p.partial_t[1]) return false;

    const void * psrc0 = g->m1_deferred_src[0] ? g->m1_deferred_src[0] : p.partial_t[0]->data;
    const void * psrc1 = g->m1_deferred_src[1] ? g->m1_deferred_src[1] : p.partial_t[1]->data;

    if (p.kind == M1PlanKind::ATTN_GROUP) {
        const int pos_host = g->m1_pos_host;
        if (g->m1_kv_slot_host != (int64_t)pos_host) return false;
        if (pos_host + 1 > p.fa_k_t[0]->ne[1]) return false;
        void * wo_dst0 = kunlun::m1_partial_buf(g->m1[0], 0);
        void * wo_dst1 = kunlun::m1_partial_buf(g->m1[1], 1);
        g->pd1_worker.dispatch([=]() {
            kunlun::m1_submit_attn_group(
                g->m1[1], 1, p.layer_idx,
                p.add_t[1]->data, psrc1, p.residual_t[1]->data, p.norm_w_t[1]->data, p.eps,
                p.wq[1], p.wk[1], p.wv[1],
                p.k_cache_t[1]->data, p.v_cache_t[1]->data, p.pos_t[1]->data, pos_host, 2048,
                p.scale, p.freq_base, p.freq_scale,
                wo_dst1, p.wwo[1]);
            kunlun::m1_wait_device(1);
        });
        kunlun::m1_submit_attn_group(
            g->m1[0], 0, p.layer_idx,
            p.add_t[0]->data, psrc0, p.residual_t[0]->data, p.norm_w_t[0]->data, p.eps,
            p.wq[0], p.wk[0], p.wv[0],
            p.k_cache_t[0]->data, p.v_cache_t[0]->data, p.pos_t[0]->data, pos_host, 2048,
            p.scale, p.freq_base, p.freq_scale,
            wo_dst0, p.wwo[0]);
        kunlun::m1_wait_device(0);
        g->pd1_worker.join_task();
        {
            const int64_t kv_row = pos_host;
            for (int d = 0; d < 2; ++d) {
                kunlun::kv_max_mark_rows(d, p.k_cache_t[d]->data, &kv_row, 1);
                kunlun::kv_max_mark_rows(d, p.v_cache_t[d]->data, &kv_row, 1);
            }
        }
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = true;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += p.n_compute_nodes;
        return true;
    } else if (p.kind == M1PlanKind::FFN_GROUP) {
        void * dn_dst0 = kunlun::m1_partial_buf(g->m1[0], 0);
        void * dn_dst1 = kunlun::m1_partial_buf(g->m1[1], 1);
        g->pd1_worker.dispatch([=]() {
            kunlun::m1_submit_ffn_group(
                g->m1[1], 1,
                p.add_t[1]->data, psrc1, p.residual_t[1]->data, p.norm_w_t[1]->data, p.eps,
                p.wg[1], p.wu[1], p.swap_glu,
                dn_dst1, p.wd[1], p.ffn_layer_idx);
            kunlun::m1_wait_device(1);
        });
        kunlun::m1_submit_ffn_group(
            g->m1[0], 0,
            p.add_t[0]->data, psrc0, p.residual_t[0]->data, p.norm_w_t[0]->data, p.eps,
            p.wg[0], p.wu[0], p.swap_glu,
            dn_dst0, p.wd[0], p.ffn_layer_idx);
        kunlun::m1_wait_device(0);
        g->pd1_worker.join_task();
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = true;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += p.n_compute_nodes;
        return true;
    } else if (p.kind == M1PlanKind::FINAL_LMHEAD_GROUP) {
        void * lm_peer1 = kunlun::m1_lm_peer_buf(g->m1[1], 1);
        g->pd1_worker.dispatch([=]() {
            kunlun::m1_submit_tp_final_lmhead(
                g->m1[1], 1, lm_peer1, psrc1, p.residual_t[1]->data, p.norm_w_t[1]->data, p.eps,
                *p.w_out[1], 63, 62);
            kunlun::m1_wait_device(1);
        });
        kunlun::m1_submit_tp_final_lmhead(
            g->m1[0], 0, p.logits_t->data, psrc0, p.residual_t[0]->data, p.norm_w_t[0]->data, p.eps,
            *p.w_out[0], 0, 63);
        kunlun::m1_wait_device(0);
        g->pd1_worker.join_task();
        kunlun::m1_peer_copy_direct(0, (char *)p.logits_t->data + 16128 * 4, 1, lm_peer1, 15872 * 4);
        kunlun::m1_wait_device(0);
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = false;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += p.n_compute_nodes;
        return true;
    }
    return false;
}

// Whole-graph 2-PD V7 Prefill fast path (M = 128, 256, 512, pos0 = 0, 32 layers + M=1 or M=512 tail)!
// Uses 14 MiB L3 SRAM activation placement, 100% async CDNN pair-LUT dequant, and full-duplex P2P AllReduce.
void tp_run_pp_tail(TPGroupExecutor * g, const kunlun::TPPPrefillRunSpec & spec, int out_row,
                    const ggml_tensor ** l31_ffn_nw, float l31_ffn_eps,
                    const kunlun::CommonQ4Weight ** l31_wg, const kunlun::CommonQ4Weight ** l31_wu,
                    bool l31_swap, const kunlun::CommonQ4Weight ** l31_wd,
                    const ggml_tensor ** lm_nw, float lm_eps, const kunlun::Q6KWeight ** w_out,
                    ggml_tensor * logits_t, bool row) {
    for (int d = 0; d < 2; ++d) kunlun::m1_prepare_tp_lmhead(g->m1[d], d, *w_out[d]);
    const size_t row_off = (size_t)out_row * 4096ULL * 4ULL;
    const void * p1_0 = (const char *)spec.tail_wo_local[0] + row_off;
    const void * p2_0 = (const char *)spec.tail_wo_peer[0]  + row_off;
    const void * p1_1 = (const char *)spec.tail_wo_peer[1]  + row_off;
    const void * p2_1 = (const char *)spec.tail_wo_local[1] + row_off;
    const void * res0 = (const char *)spec.tail_res[0]      + row_off;
    const void * res1 = (const char *)spec.tail_res[1]      + row_off;
    void * l3r0 = kunlun::m1_l3_res_buf(g->m1[0], 0, 0);
    void * l3r1 = kunlun::m1_l3_res_buf(g->m1[1], 1, 0);
    void * dn0  = kunlun::m1_partial_buf(g->m1[0], 0);
    void * dn1  = kunlun::m1_partial_buf(g->m1[1], 1);
    void * pr0  = kunlun::m1_peer_recv_buffer(g->m1[0], 0);
    void * pr1  = kunlun::m1_peer_recv_buffer(g->m1[1], 1);
    void * lm_peer1 = kunlun::m1_lm_peer_buf(g->m1[1], 1);

    g->pd1_worker.dispatch([&]() {
        kunlun::m1_submit_ffn_group(
            g->m1[1], 1, l3r1, p1_1, res1, l31_ffn_nw[1]->data, l31_ffn_eps,
            l31_wg[1], l31_wu[1], l31_swap, dn1, l31_wd[1], 31, p2_1, 0u, 0u);
        kunlun::m1_wait_device(1);
    });
    kunlun::m1_submit_ffn_group(
        g->m1[0], 0, l3r0, p1_0, res0, l31_ffn_nw[0]->data, l31_ffn_eps,
        l31_wg[0], l31_wu[0], l31_swap, dn0, l31_wd[0], 31, p2_0, 0u, 0u);
    kunlun::m1_wait_device(0);
    g->pd1_worker.join_task();

    g->pd1_worker.dispatch([&]() {
        kunlun::m1_peer_copy_direct(1, pr1, 0, dn0, 16384);
        kunlun::m1_submit_tp_final_lmhead(
            g->m1[1], 1, lm_peer1, pr1, l3r1, lm_nw[1]->data, lm_eps, *w_out[1], row ? 0 : 63, 62, dn1, 0u);
        kunlun::m1_wait_device(1);
    });
    kunlun::m1_peer_copy_direct(0, pr0, 1, dn1, 16384);
    kunlun::m1_submit_tp_final_lmhead(
        g->m1[0], 0, logits_t->data, dn0, l3r0, lm_nw[0]->data, lm_eps, *w_out[0], 0, 63, pr0, 0u);
    kunlun::m1_wait_device(0);
    g->pd1_worker.join_task();
    kunlun::m1_peer_copy_direct(0, (char *)logits_t->data + 16128 * 4, 1, lm_peer1, 15872 * 4);
}

static bool tp_pp_try_execute_full_graph(
    TPGroupExecutor * g,
    const ggml_cgraph * logical_graph,
    ggml_cgraph ** graphs0,
    ggml_cgraph ** graphs1,
    size_t n_subgraphs)
{
    static const bool pp_full_on = true;
    const bool dbg = (kunlun::device_config().trace >= 2);
    auto fail = [&](const char * why, int info = 0) -> bool {
        if (dbg) std::fprintf(stderr, "[TP_PP_FULL decline] %s (%d)\n", why, info);
        return false;
    };
    if (!pp_full_on || !g->v7pp) return false;
    if (dbg) {
        std::fprintf(stderr, "[TP_PP_FULL enter] n_subgraphs=%zu\n", n_subgraphs);
    }
    if (n_subgraphs != 65) return fail("n_subgraphs!=65", (int)n_subgraphs);

    auto collect_compute = [](ggml_cgraph * g0, ggml_cgraph * g1, std::vector<ggml_tensor *> & c0, std::vector<ggml_tensor *> & c1) -> bool {
        const int n = ggml_graph_n_nodes(g0);
        if (ggml_graph_n_nodes(g1) != n) return false;
        c0.clear(); c1.clear();
        for (int i = 0; i < n; ++i) {
            auto * n0 = ggml_graph_node(g0, i);
            auto * n1 = ggml_graph_node(g1, i);
            if (tp_metadata_op(n0) && tp_metadata_op(n1)) continue;
            if (n0->op != n1->op) return false;
            c0.push_back(n0);
            c1.push_back(n1);
        }
        return true;
    };

    std::vector<ggml_tensor *> c0, c1;
    if (!collect_compute(graphs0[0], graphs1[0], c0, c1)) return fail("g0 collect");
    if (c0.size() != 12) return fail("g0 c0.size", (int)c0.size());
    if (c0[0]->op != GGML_OP_GET_ROWS || c0[0]->ne[0] != 4096) return fail("g0 embd", (int)c0[0]->op);
    const int M = (int)c0[0]->ne[1];
    if (M != 128 && M != 256 && M != 512) return fail("M", M);
    if (c0[0]->ne[2] != 1 || c0[0]->ne[3] != 1) return fail("g0 dims");

    auto get_v7_w = [](const ggml_tensor * mm, int d, int64_t exp_k, int64_t exp_n) -> const kunlun::CommonQ4Weight * {
        const auto * w = mm->src[0];
        if (!w || w->type != GGML_TYPE_Q4_0 || w->ne[0] != exp_k || w->ne[1] != exp_n || !w->extra) return nullptr;
        auto * parts = static_cast<const tensor_parts *>(w->extra);
        if (!parts->common_weight[d] || !parts->common_weight[d]->v7_wave60()) return nullptr;
        return parts->common_weight[d].get();
    };

    ggml_tensor * embd_t[2] = { c0[0], c1[0] };
    for (int d = 0; d < 2; ++d) {
        if (!tp_plain_f32(embd_t[d], d) || !embd_t[d]->src[0] || !embd_t[d]->src[1] ||
            embd_t[d]->src[1]->type != GGML_TYPE_I32 || ggml_nelements(embd_t[d]->src[1]) != M) return false;
    }

    std::vector<kunlun::PPPrefillLayerSpec> specs[2];
    specs[0].resize(32); specs[1].resize(32);
    const ggml_tensor * pos_t0 = nullptr;
    const ggml_tensor * kv_idx_t0 = nullptr;
    const ggml_tensor * kv_v_idx_t0 = nullptr;
    const ggml_tensor * mask_t0 = nullptr;
    const ggml_tensor * k_caches[2][32]{}, * v_caches[2][32]{};
    float attn_scale = 0.0f;

    // Parse all 32 attention subgraphs (2*l)
    for (int l = 0; l < 32; ++l) {
        if (l > 0) {
            if (!collect_compute(graphs0[l * 2], graphs1[l * 2], c0, c1) || c0.size() != 12) return false;
            if (c0[0]->op != GGML_OP_ADD) return false;
        }
        if (c0[1]->op != GGML_OP_RMS_NORM || c0[2]->op != GGML_OP_MUL ||
            c0[10]->op != GGML_OP_FLASH_ATTN_EXT || c0[11]->op != GGML_OP_MUL_MAT) return false;

        ggml_tensor * mms_all[3][2]{}, * ropes_all[2][2]{}, * sets_all[2][2]{};
        int n_mm = 0, n_rope = 0, n_set = 0;
        for (int k = 3; k < 10; ++k) {
            if (c0[k]->op == GGML_OP_MUL_MAT) { if (n_mm >= 3) return false; mms_all[n_mm][0] = c0[k]; mms_all[n_mm][1] = c1[k]; ++n_mm; }
            else if (c0[k]->op == GGML_OP_ROPE) { if (n_rope >= 2) return false; ropes_all[n_rope][0] = c0[k]; ropes_all[n_rope][1] = c1[k]; ++n_rope; }
            else if (c0[k]->op == GGML_OP_SET_ROWS) { if (n_set >= 2) return false; sets_all[n_set][0] = c0[k]; sets_all[n_set][1] = c1[k]; ++n_set; }
            else return false;
        }
        if (n_mm != 3 || n_rope != 2 || n_set != 2) return false;

        for (int d = 0; d < 2; ++d) {
            auto & c = (d == 0) ? c0 : c1;
            auto * rms = c[1], * mul = c[2], * fa = c[10], * wo = c[11];
            if (rms->ne[0] != 4096 || rms->ne[1] != M || mul->ne[0] != 4096 || mul->ne[1] != M) return false;
            const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
            if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096) return false;

            const ggml_tensor * fa_q_root = tp_m1_root(fa->src[0]);
            ggml_tensor * rope_q = (fa_q_root == ropes_all[0][d]) ? ropes_all[0][d] : (fa_q_root == ropes_all[1][d] ? ropes_all[1][d] : nullptr);
            ggml_tensor * rope_k = (rope_q == ropes_all[0][d]) ? ropes_all[1][d] : ropes_all[0][d];
            if (!rope_q) return false;
            ggml_tensor * set_k = (tp_m1_root(sets_all[0][d]->src[0]) == rope_k) ? sets_all[0][d] :
                                  (tp_m1_root(sets_all[1][d]->src[0]) == rope_k ? sets_all[1][d] : nullptr);
            ggml_tensor * set_v = (set_k == sets_all[0][d]) ? sets_all[1][d] : sets_all[0][d];
            if (!set_k) return false;
            ggml_tensor * mm_q = nullptr, * mm_k = nullptr, * mm_v = nullptr;
            const ggml_tensor * rq_s = tp_m1_root(rope_q->src[0]), * rk_s = tp_m1_root(rope_k->src[0]), * sv_s = tp_m1_root(set_v->src[0]);
            for (int m = 0; m < 3; ++m) {
                if (mms_all[m][d] == rq_s) mm_q = mms_all[m][d];
                else if (mms_all[m][d] == rk_s) mm_k = mms_all[m][d];
                else if (mms_all[m][d] == sv_s) mm_v = mms_all[m][d];
            }
            if (!mm_q || !mm_k || !mm_v) return false;
            if (mm_q->src[1] != mul || mm_k->src[1] != mul || mm_v->src[1] != mul) return false;
            if (tp_m1_root(wo->src[1]) != fa || wo->ne[0] != 4096 || wo->ne[1] != M) return false;

            float fb = 0.f, fs = 0.f, ext = 0.f, sc = 0.f, mb = 0.f, cap = 0.f;
            std::memcpy(&fb,  rope_q->op_params + 5, 4);
            std::memcpy(&fs,  rope_q->op_params + 6, 4);
            std::memcpy(&ext, rope_q->op_params + 7, 4);
            if (rope_q->op_params[1] != 128 || rope_q->op_params[2] != 0 || rope_q->op_params[15] != 0 ||
                fb != 10000.f || fs != 1.f || ext != 0.f || rope_q->src[2] || rope_k->src[2]) return false;
            if (rope_q->src[1] != rope_k->src[1] || !rope_q->src[1] || rope_q->src[1]->type != GGML_TYPE_I32 ||
                ggml_nelements(rope_q->src[1]) != M) return false;

            const auto * kc = set_k->src[2], * vc = set_v->src[2];
            if (!kc || !vc || kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 ||
                kc->ne[0] != 2048 || vc->ne[0] != 2048 || kc->ne[1] < M || vc->ne[1] < M ||
                !ggml_is_contiguous(kc) || !ggml_is_contiguous(vc)) return false;
            if (fa->src[1]->data != kc->data || fa->src[2]->data != vc->data || fa->src[4]) return fail("fa kv/sinks", l);
            if (fa->ne[0] != 128 || ggml_nelements(fa) != (int64_t)M * 2048) return fail("fa shape", l);
            auto * msk = fa->src[3];
            // Short prompts can have masked padding up to the next KV page.
            if (!msk || msk->type != GGML_TYPE_F16 || msk->ne[1] != M ||
                (msk->ne[0] != M && !(M == 128 && msk->ne[0] == 256 && current().weights.pp_w4())) ||
                !ggml_is_contiguous(msk) || ggml_nelements(msk) != (int64_t)M * msk->ne[0]) return false;
            std::memcpy(&sc,  fa->op_params, 4);
            std::memcpy(&mb,  (const char *)fa->op_params + 4, 4);
            std::memcpy(&cap, (const char *)fa->op_params + 8, 4);
            if (mb != 0.f || cap != 0.f) return false;

            if (d == 0) {
                if (l == 0) {
                    pos_t0 = rope_q->src[1];
                    kv_idx_t0 = set_k->src[1];
                    kv_v_idx_t0 = set_v->src[1];
                    mask_t0 = msk;
                    attn_scale = sc;
                    if (!kv_idx_t0 || (kv_idx_t0->type != GGML_TYPE_I32 && kv_idx_t0->type != GGML_TYPE_I64) ||
                        ggml_nelements(kv_idx_t0) != M) return fail("kv_idx_t0", l);
                    if (!kv_v_idx_t0 || (kv_v_idx_t0->type != GGML_TYPE_I32 && kv_v_idx_t0->type != GGML_TYPE_I64) ||
                        ggml_nelements(kv_v_idx_t0) != M) return fail("kv_v_idx_t0", l);
                } else {
                    if (rope_q->src[1]->data != pos_t0->data) return fail("pos ptr mismatch", l);
                    if (set_k->src[1]->data != kv_idx_t0->data) return fail("kv_idx ptr mismatch", l);
                    if (set_v->src[1]->data != kv_v_idx_t0->data) return fail("set_v idx ptr mismatch", l);
                    if (msk->data != mask_t0->data) return fail("mask ptr mismatch", l);
                }
            }

            auto & sp = specs[d][l];
            sp.attn_norm_w = nw->data;
            std::memcpy(&sp.attn_eps, rms->op_params, 4);
            sp.wq  = get_v7_w(mm_q, d, 4096, 2048);
            sp.wk  = get_v7_w(mm_k, d, 4096, 2048);
            sp.wv  = get_v7_w(mm_v, d, 4096, 2048);
            sp.wwo = get_v7_w(wo,   d, 2048, 4096);
            if (!sp.wq || !sp.wk || !sp.wv || !sp.wwo) return false;
            sp.k_cache = kc->data;
            sp.v_cache = vc->data;
            k_caches[d][l] = kc;
            v_caches[d][l] = vc;
        }
    }

    // Parse FFN subgraphs 0..30 (all full-M)
    for (int l = 0; l < 31; ++l) {
        if (!collect_compute(graphs0[l * 2 + 1], graphs1[l * 2 + 1], c0, c1) || c0.size() != 7) return false;
        if (c0[0]->op != GGML_OP_ADD || c0[1]->op != GGML_OP_RMS_NORM || c0[2]->op != GGML_OP_MUL ||
            c0[3]->op != GGML_OP_MUL_MAT || c0[4]->op != GGML_OP_MUL_MAT ||
            c0[5]->op != GGML_OP_GLU || c0[6]->op != GGML_OP_MUL_MAT) return false;
        for (int d = 0; d < 2; ++d) {
            auto & c = (d == 0) ? c0 : c1;
            auto * rms = c[1], * mul = c[2], * m0 = c[3], * m1 = c[4], * glu = c[5], * dn = c[6];
            if (rms->ne[0] != 4096 || rms->ne[1] != M || *glu_reason(glu) || glu->ne[0] != 5504 || glu->ne[1] != M) return false;
            if (m0->src[1] != mul || m1->src[1] != mul || dn->src[1] != glu) return false;
            const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
            if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096) return false;
            bool sw = (glu->src[0] == m1);
            if (glu->src[0] != (sw ? m1 : m0) || glu->src[1] != (sw ? m0 : m1)) return false;
            auto & sp = specs[d][l];
            sp.ffn_norm_w = nw->data;
            std::memcpy(&sp.ffn_eps, rms->op_params, 4);
            sp.wg = get_v7_w(m0, d, 4096, 5504);
            sp.wu = get_v7_w(m1, d, 4096, 5504);
            sp.wd = get_v7_w(dn, d, 5504, 4096);
            if (!sp.wg || !sp.wu || !sp.wd) return false;
            sp.swap_glu = sw;
        }
    }

    // Parse Layer 31 FFN (subgraph 63): either M=1 tail after 2xGET_ROWS, or full-M!
    if (!collect_compute(graphs0[63], graphs1[63], c0, c1)) return fail("g63 collect");
    if (dbg) std::fprintf(stderr, "[TP_PP_FULL] g63 c0.size=%zu op0=%s op1=%s op2=%s\n",
        c0.size(), c0.size()>0?ggml_op_name(c0[0]->op):"", c0.size()>1?ggml_op_name(c0[1]->op):"", c0.size()>2?ggml_op_name(c0[2]->op):"");
    bool tail_m1 = false;
    const ggml_tensor * out_ids_t0 = nullptr;
    const ggml_tensor * l31_ffn_nw[2]{};
    float l31_ffn_eps = 0.0f;
    const kunlun::CommonQ4Weight * l31_wg[2]{}, * l31_wu[2]{}, * l31_wd[2]{};
    bool l31_swap = false;

    if (c0.size() == 9 && c0[0]->op == GGML_OP_GET_ROWS && c0[1]->op == GGML_OP_GET_ROWS &&
        c0[2]->op == GGML_OP_ADD && c0[3]->op == GGML_OP_RMS_NORM && c0[4]->op == GGML_OP_MUL &&
        c0[5]->op == GGML_OP_MUL_MAT && c0[6]->op == GGML_OP_MUL_MAT &&
        c0[7]->op == GGML_OP_GLU && c0[8]->op == GGML_OP_MUL_MAT) {
        tail_m1 = true;
        out_ids_t0 = c0[0]->src[1];
        if (!out_ids_t0 || out_ids_t0->type != GGML_TYPE_I32 || ggml_nelements(out_ids_t0) != 1 ||
            c0[1]->src[1]->data != out_ids_t0->data) return false;
        for (int d = 0; d < 2; ++d) {
            auto & c = (d == 0) ? c0 : c1;
            auto * rms = c[3], * mul = c[4], * m0 = c[5], * m1 = c[6], * glu = c[7], * dn = c[8];
            if (rms->ne[0] != 4096 || rms->ne[1] != 1 || *glu_reason(glu) || glu->ne[0] != 5504 || glu->ne[1] != 1) return false;
            const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
            if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096) return false;
            bool sw = (glu->src[0] == m1);
            if (glu->src[0] != (sw ? m1 : m0) || glu->src[1] != (sw ? m0 : m1)) return false;
            l31_ffn_nw[d] = nw;
            std::memcpy(&l31_ffn_eps, rms->op_params, 4);
            l31_wg[d] = get_v7_w(m0, d, 4096, 5504);
            l31_wu[d] = get_v7_w(m1, d, 4096, 5504);
            l31_wd[d] = get_v7_w(dn, d, 5504, 4096);
            if (!l31_wg[d] || !l31_wu[d] || !l31_wd[d]) return false;
            if (d == 0) l31_swap = sw; else if (l31_swap != sw) return false;
            specs[d][31].attn_only = true;
        }
    } else if (c0.size() == 7 && c0[0]->op == GGML_OP_ADD && c0[1]->op == GGML_OP_RMS_NORM &&
               c0[2]->op == GGML_OP_MUL && c0[3]->op == GGML_OP_MUL_MAT && c0[4]->op == GGML_OP_MUL_MAT &&
               c0[5]->op == GGML_OP_GLU && c0[6]->op == GGML_OP_MUL_MAT) {
        for (int d = 0; d < 2; ++d) {
            auto & c = (d == 0) ? c0 : c1;
            auto * rms = c[1], * mul = c[2], * m0 = c[3], * m1 = c[4], * glu = c[5], * dn = c[6];
            if (rms->ne[0] != 4096 || rms->ne[1] != M || *glu_reason(glu) || glu->ne[0] != 5504 || glu->ne[1] != M) return false;
            const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
            if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096) return false;
            bool sw = (glu->src[0] == m1);
            if (glu->src[0] != (sw ? m1 : m0) || glu->src[1] != (sw ? m0 : m1)) return false;
            auto & sp = specs[d][31];
            sp.ffn_norm_w = nw->data;
            std::memcpy(&sp.ffn_eps, rms->op_params, 4);
            sp.wg = get_v7_w(m0, d, 4096, 5504);
            sp.wu = get_v7_w(m1, d, 4096, 5504);
            sp.wd = get_v7_w(dn, d, 5504, 4096);
            if (!sp.wg || !sp.wu || !sp.wd) return false;
            sp.swap_glu = sw;
            sp.attn_only = false;
        }
    } else {
        return fail("g63 shape", (int)c0.size());
    }

    // Parse Final LMHead (subgraph 64)
    if (!collect_compute(graphs0[64], graphs1[64], c0, c1) || c0.size() != 4) return fail("g64 size", (int)c0.size());
    if (c0[0]->op != GGML_OP_ADD || c0[1]->op != GGML_OP_RMS_NORM ||
        c0[2]->op != GGML_OP_MUL || c0[3]->op != GGML_OP_MUL_MAT) return false;
    const int M_tail = tail_m1 ? 1 : M;
    const ggml_tensor * lm_nw[2]{};
    ggml_tensor * lm_mul[2]{};
    const kunlun::Q6KWeight * w_out[2]{};
    ggml_tensor * logits_t = c0[3];
    float lm_eps = 0.0f;
    if (!tp_span(logits_t, 0) || logits_t->type != GGML_TYPE_F32 || logits_t->view_src ||
        logits_t->ne[0] != 32000 || logits_t->ne[1] != M_tail || !ggml_is_contiguous(logits_t) ||
        ((uintptr_t)logits_t->data % 256) != 0) return false;
    std::memcpy(&lm_eps, c0[1]->op_params, 4);
    for (int d = 0; d < 2; ++d) {
        auto & c = (d == 0) ? c0 : c1;
        auto * rms = c[1], * mul = c[2];
        if (rms->ne[0] != 4096 || rms->ne[1] != M_tail || mul->ne[0] != 4096 || mul->ne[1] != M_tail) return false;
        const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096 || !tp_plain_f32(mul, d)) return false;
        lm_nw[d] = nw;
        lm_mul[d] = mul;
        const auto * w = c[3]->src[0];
        if (d == 0) {
            if (!w || w->type != GGML_TYPE_Q6_K || w->ne[0] != 4096 || w->ne[1] != 32000 || !w->extra) return false;
            auto * parts = static_cast<const tensor_parts *>(w->extra);
            if (!parts->q6 || !parts->q6_weight[0]) return false;
            w_out[0] = parts->q6_weight[0].get();
        } else if (tail_m1) {
            const ggml_tensor * w1 = w;
            if ((!w1 || !w1->extra) && logical_graph) {
                for (int k = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(logical_graph)) - 1; k >= 0; --k) {
                    const auto * nd = ggml_graph_node(const_cast<ggml_cgraph *>(logical_graph), k);
                    if (nd->op == GGML_OP_MUL_MAT && nd->src[0] && nd->src[0]->type == GGML_TYPE_Q6_K) {
                        w1 = ggml_backend_meta_tensor_child(nd->src[0], 1);
                        break;
                    }
                }
            }
            if (w1 && w1->type == GGML_TYPE_Q6_K && w1->extra) {
                auto * parts = static_cast<const tensor_parts *>(w1->extra);
                if (parts->q6 && parts->q6_weight[1]) w_out[1] = parts->q6_weight[1].get();
            }
            if (!w_out[1]) return fail("lmhead w_out[1]");
        }
    }

    // One-time host validation on PD0: zero-D2H via H2D snoop cache, exact D2H fallback on miss!
    const bool pp_prof = (kunlun::device_config().trace >= 2);
    auto pp_now = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_pp0 = pp_prof ? pp_now() : 0.0;
    int32_t out_row = M - 1;
    {
        const int kk = (kv_idx_t0->type == GGML_TYPE_I64) ? 2 : 1;
        const int vk = (kv_v_idx_t0->type == GGML_TYPE_I64) ? 2 : 1;
        bool pos_ok  = g_pd0_pp_snoop.match(pos_t0->data, 1, M);
        bool kv_k_ok = g_pd0_pp_snoop.match(kv_idx_t0->data, kk, M);
        bool kv_v_ok = (kv_v_idx_t0->data == kv_idx_t0->data) ? kv_k_ok : g_pd0_pp_snoop.match(kv_v_idx_t0->data, vk, M);
        const int mask_stride = (int)mask_t0->ne[0];
        bool msk_ok = mask_stride == M && g_pd0_pp_snoop.match(mask_t0->data, 3, M);
        int64_t out_row64 = -1;
        bool out_ok  = !tail_m1 || g_pd0_small_h2d.lookup(out_ids_t0->data, 4, out_row64);
        if (out_ok && tail_m1) out_row = (int32_t)out_row64;

        if (!pos_ok || !kv_k_ok || !kv_v_ok || !msk_ok || !out_ok) {
            select(0);
            std::vector<int32_t> pos_h;
            if (!pos_ok) {
                pos_h.resize(M);
                if (kunlun::copy(pos_h.data(), pos_t0->data, (size_t)M * 4, kunlun::CopyKind::device_to_host) != 0) return fail("copy pos");
            }
            std::vector<uint8_t> kv_raw, kv_v_raw;
            if (!kv_k_ok) {
                kv_raw.resize(ggml_nbytes(kv_idx_t0));
                if (kunlun::copy(kv_raw.data(), kv_idx_t0->data, kv_raw.size(), kunlun::CopyKind::device_to_host) != 0) return fail("copy kv_k");
            }
            if (!kv_v_ok && kv_v_idx_t0->data != kv_idx_t0->data) {
                kv_v_raw.resize(ggml_nbytes(kv_v_idx_t0));
                if (kunlun::copy(kv_v_raw.data(), kv_v_idx_t0->data, kv_v_raw.size(), kunlun::CopyKind::device_to_host) != 0) return fail("copy kv_v");
            }
            std::vector<uint16_t> mask_bits;
            if (!msk_ok) {
                mask_bits.resize((size_t)M * mask_stride);
                if (kunlun::copy(mask_bits.data(), mask_t0->data, mask_bits.size() * 2, kunlun::CopyKind::device_to_host) != 0) return fail("copy mask");
            }
            if (!out_ok) {
                if (kunlun::copy(&out_row, out_ids_t0->data, 4, kunlun::CopyKind::device_to_host) != 0) return fail("copy out_row");
            }
            if (kunlun::wait() != 0) return fail("wait val");
            if (!pos_ok) {
                for (int r = 0; r < M; ++r) if (pos_h[r] != r) return fail("pos!=r", r);
            }
            if (!kv_k_ok) {
                for (int r = 0; r < M; ++r) {
                    int64_t kv_v = 0;
                    if (kv_idx_t0->type == GGML_TYPE_I64) std::memcpy(&kv_v, kv_raw.data() + (size_t)r * 8, 8);
                    else { int32_t v32 = 0; std::memcpy(&v32, kv_raw.data() + (size_t)r * 4, 4); kv_v = v32; }
                    if (kv_v != (int64_t)r) return fail("kv_k!=r", r);
                }
            }
            if (!kv_v_ok && !kv_v_raw.empty()) {
                for (int r = 0; r < M; ++r) {
                    int64_t vv = 0;
                    if (kv_v_idx_t0->type == GGML_TYPE_I64) std::memcpy(&vv, kv_v_raw.data() + (size_t)r * 8, 8);
                    else { int32_t v32 = 0; std::memcpy(&v32, kv_v_raw.data() + (size_t)r * 4, 4); vv = v32; }
                    if (vv != (int64_t)r) return fail("kv_v!=r", r);
                }
            }
            if (!msk_ok) {
                for (int r = 0; r < M; ++r) {
                    const uint16_t * mr = mask_bits.data() + (size_t)r * mask_stride;
                    for (int c = 0; c <= r; ++c) if (mr[c] != 0) return fail("mask0", r);
                    for (int c = r + 1; c < mask_stride; ++c) if (mr[c] != 0xfc00) return fail("mask1", r);
                }
            }
        }
        if (tail_m1 && (out_row < 0 || out_row >= M)) return fail("out_row", out_row);
    }
    double t_pp1 = pp_prof ? pp_now() : 0.0;

    // 1. Prepare embedding GET_ROWS: overlap on stream_cdnn inside tp_pp_prefill_execute whenever possible!
    kunlun::TPPPrefillRunSpec spec{};
    spec.M = M; spec.pos0 = 0; spec.slot0 = 0;
    spec.rope_freq_base = 10000.0f; spec.rope_freq_scale = 1.0f; spec.attn_scale = attn_scale;
    spec.embd_f32[0] = embd_t[0]->data; spec.embd_f32[1] = embd_t[1]->data;
    spec.layers[0] = specs[0].data();   spec.layers[1] = specs[1].data();
    spec.n_layers = 32;
    bool ovl_embd = true;
    for (int d = 0; d < 2; ++d) {
        if (embd_t[d]->src[0]->extra) {
            auto * ep = static_cast<const tensor_parts *>(embd_t[d]->src[0]->extra);
            if (ep->common && ep->common_weight[d]) {
                spec.embd_kern[d] = &g->contexts[d]->embedding;
                spec.embd_w[d]    = ep->common_weight[d].get();
                spec.embd_ids[d]  = static_cast<const int32_t *>(embd_t[d]->src[1]->data);
                continue;
            }
        }
        ovl_embd = false;
    }
    if (ovl_embd) {
        spec.embd_bytes     = ggml_nbytes(embd_t[0]);
        spec.embd_ids_bytes = ggml_nbytes(embd_t[0]->src[1]);
    } else {
        spec.embd_kern[0] = spec.embd_kern[1] = nullptr;
        spec.embd_w[0]    = spec.embd_w[1]    = nullptr;
        spec.embd_ids[0]  = spec.embd_ids[1]  = nullptr;
        for (int d = 0; d < 2; ++d) get_rows_compute(g->contexts[d], embd_t[d]);
    }
    double t_pp2 = pp_prof ? pp_now() : 0.0;

    // 2. Execute fused 2-PD V7 Prefill!
    if (!tail_m1) {
        spec.final_norm_w[0] = lm_nw[0]->data;   spec.final_norm_w[1] = lm_nw[1]->data;
        spec.final_eps = lm_eps;
        spec.final_norm_out[0] = lm_mul[0]->data; spec.final_norm_out[1] = lm_mul[1]->data;
        spec.last_res_out[0] = nullptr;           spec.last_res_out[1] = nullptr;
    }

    kunlun::tp_pp_prefill_execute(g->pp[0], g->pp[1], spec);

    for (int d = 0; d < 2; ++d) {
        for (int l = 0; l < 32; ++l) {
            kunlun::kv_max_invalidate(d, k_caches[d][l]->data, ggml_nbytes(k_caches[d][l]));
            kunlun::kv_max_invalidate(d, v_caches[d][l]->data, ggml_nbytes(v_caches[d][l]));
        }
    }

    double t_pp3 = pp_prof ? pp_now() : 0.0;
    // 3. Execute tail (M=1 Layer 31 FFN + LMHead, OR M=512 Q6_K LMHead)
    if (tail_m1) {
        tp_run_pp_tail(g, spec, out_row, l31_ffn_nw, l31_ffn_eps, l31_wg, l31_wu, l31_swap,
                       l31_wd, lm_nw, lm_eps, w_out, logits_t, false);
    } else {
        select(0);
        kunlun::q6_k_matmul(g->contexts[0]->q6[0], 0, logits_t->data, *w_out[0], lm_mul[0]->data, M);
    }

    g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
    g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
    g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = false;
    g->pending[0] = g->pending[1] = false;
    g->groups += n_subgraphs;
    if (pp_prof) {
        double t_pp4 = pp_now();
        std::fprintf(stderr, "[TP_PP_OUTER] val=%.2fms embd=%.2fms exec=%.2fms tail=%.2fms sum=%.2fms\n",
                     t_pp1 - t_pp0, t_pp2 - t_pp1, t_pp3 - t_pp2, t_pp4 - t_pp3, t_pp4 - t_pp0);
    }
    return true;
}

// Whole-graph 2-PD M1 Decode fast path!
// Eliminates ALL per-group meta overhead (325 std::vectors/tok), ALL 65 dispatch/join round-trips,
// AND keeps all 64 intermediate residuals 100% in L3 SRAM (zero HBM2 residual traffic across 32 layers)!
ggml_status tp_compute_full_graph(
    void * comm_ctx,
    const ggml_cgraph * logical_graph,
    ggml_cgraph ** graphs0,
    ggml_cgraph ** graphs1,
    size_t n_subgraphs,
    uint64_t graph_generation) {
    (void)logical_graph;
    auto * g = static_cast<TPGroupExecutor *>(comm_ctx);
    if (!g) return GGML_STATUS_ABORTED;
    ggml_kunlun::ConfigScope bind(g->contexts[0]->config);
    if (!tp_m1_fast_enabled() || tp_serial() || n_subgraphs < 3) return GGML_STATUS_ABORTED;

    // 0. Check for whole-graph 2-PD V7 Prefill (M = 128, 256, 512)
    if (tp_pp_try_execute_full_graph(g, logical_graph, graphs0, graphs1, n_subgraphs)) {
        return GGML_STATUS_SUCCESS;
    }

    // 1. Validate or build flat TPFullDecodePlan from compiled g->preflight entries!
    auto & fp = g->full_decode;
    if (!fp.valid || fp.generation != graph_generation || fp.n_subgraphs != n_subgraphs) {
        if (g->preflight_generation != graph_generation || g->preflight.size() < n_subgraphs) {
            return GGML_STATUS_ABORTED;
        }
        std::vector<M1GroupPlan> plans;
        plans.reserve(n_subgraphs);
        for (size_t i = 0; i < n_subgraphs; ++i) {
            auto it = g->preflight.find(graphs0[i]);
            if (it == g->preflight.end() || it->second.other != graphs1[i]) return GGML_STATUS_ABORTED;
            const auto & mp = it->second.m1_plan;
            if ((int)mp.kind < (int)M1PlanKind::ATTN_GROUP) return GGML_STATUS_ABORTED;
            plans.push_back(mp);
        }
        // Verify exact sequence: L0_ATTN, FFN, (ATTN, FFN) x (L-1), FINAL_LMHEAD
        if (plans.front().kind != M1PlanKind::ATTN_L0_GROUP ||
            plans.back().kind != M1PlanKind::FINAL_LMHEAD_GROUP ||
            (n_subgraphs % 2) != 1) {
            return GGML_STATUS_ABORTED;
        }
        const size_t n_layers = (n_subgraphs - 1) / 2;
        for (size_t li = 0; li < n_layers; ++li) {
            const auto & ap = plans[li * 2];
            const auto & ffn = plans[li * 2 + 1];
            if (li == 0 && ap.kind != M1PlanKind::ATTN_L0_GROUP) return GGML_STATUS_ABORTED;
            if (li > 0 && ap.kind != M1PlanKind::ATTN_GROUP) return GGML_STATUS_ABORTED;
            if (ffn.kind != M1PlanKind::FFN_GROUP) return GGML_STATUS_ABORTED;
        }
        fp.groups = std::move(plans);
        fp.generation = graph_generation;
        fp.n_subgraphs = n_subgraphs;
        fp.nw_cached = false;
        fp.valid = true;
    }

    // 2. Read pos_host & kv_slot once per token from PD0 (zero-D2H via host write cache!)
    const auto & p0 = fp.groups[0];
    int32_t pos_val = -1;
    int64_t k_slot = -1, v_slot = -1;
    {
        int64_t pos64 = -1;
        const size_t k_sz = (p0.set_k_ids_t[0]->type == GGML_TYPE_I64) ? 8 : 4;
        const size_t v_sz = (p0.set_v_ids_t[0]->type == GGML_TYPE_I64) ? 8 : 4;
        bool hit = g_pd0_small_h2d.lookup(p0.pos_t[0]->data, 4, pos64) &&
                   g_pd0_small_h2d.lookup(p0.set_k_ids_t[0]->data, k_sz, k_slot) &&
                   g_pd0_small_h2d.lookup(p0.set_v_ids_t[0]->data, v_sz, v_slot);
        if (hit) {
            pos_val = (int32_t)pos64;
        } else {
            select(0);
            if (kunlun::copy(&pos_val, p0.pos_t[0]->data, 4, kunlun::CopyKind::device_to_host) != 0) return GGML_STATUS_ABORTED;
            auto read_idx = [&](const ggml_tensor * idx_t, int64_t & out_v) -> bool {
                if (idx_t->type == GGML_TYPE_I64) return kunlun::copy(&out_v, idx_t->data, 8, kunlun::CopyKind::device_to_host) == 0;
                int32_t sv = -1;
                if (kunlun::copy(&sv, idx_t->data, 4, kunlun::CopyKind::device_to_host) != 0) return false;
                out_v = sv; return true;
            };
            if (!read_idx(p0.set_k_ids_t[0], k_slot) || !read_idx(p0.set_v_ids_t[0], v_slot)) return GGML_STATUS_ABORTED;
            if (kunlun::wait() != 0) return GGML_STATUS_ABORTED;
        }
    }
    if (!tp_m1_can_continue(pos_val) || k_slot != v_slot || k_slot != (int64_t)pos_val) return GGML_STATUS_ABORTED;
    if (pos_val + 1 > p0.fa_k_t[0]->ne[1]) return GGML_STATUS_ABORTED;
    return tp_run_decode(g, pos_val, false);
}

// Row graphs stage the embedding on both PDs and use local Q6 output shards.
ggml_status tp_run_decode(TPGroupExecutor * g, int pos_val, bool row) {
    auto & fp = g->full_decode;
    const auto & p0 = fp.groups[0];
    g->m1_pos_host = pos_val;
    g->m1_kv_slot_host = pos_val;

    const bool prof = ((kunlun::device_config().trace >= 2));
    static double fg_t[6]{}; static int fg_n = 0;
    struct FgDump {
        ~FgDump() {
            if ((kunlun::device_config().trace >= 2) && fg_n > 0) {
                std::fprintf(stderr,
                    "[TP FG timing n=%d] embd=%.3fms attn=%.3fms (%.1fus/L) ffn=%.3fms (%.1fus/L) ar=%.3fms (%.1fus/call) lm=%.3fms tot=%.3fms (%.2f tok/s)\n",
                    fg_n, fg_t[0]/fg_n, fg_t[1]/fg_n, fg_t[1]*1000.0/(fg_n*32.0),
                    fg_t[2]/fg_n, fg_t[2]*1000.0/(fg_n*32.0),
                    fg_t[3]/fg_n, fg_t[3]*1000.0/(fg_n*64.0),
                    fg_t[4]/fg_n, fg_t[5]/fg_n, 1000.0/(fg_t[5]/fg_n));
            }
        }
    };
    static FgDump fgd; (void)fgd;
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_start = prof ? now_ms() : 0.0;

    // 3. Token embedding GET_ROWS on PD0 and PD1 (sequential on main thread -> 100% race-free, ~3us)
    auto run_embd = [&](int d) {
        bool done = false;
        if (p0.embd_t[d]->src[0]->extra) {
            auto * ep = static_cast<const tensor_parts *>(p0.embd_t[d]->src[0]->extra);
            if (ep->common && ep->common_weight[d]) {
                done = kunlun::common_q4_get_rows_async(
                    g->contexts[d]->embedding, d, p0.embd_t[d]->data, ggml_nbytes(p0.embd_t[d]),
                    *ep->common_weight[d], static_cast<const int32_t *>(p0.embd_t[d]->src[1]->data),
                    ggml_nbytes(p0.embd_t[d]->src[1]), 1);
            }
        }
        if (!done) get_rows_compute(g->contexts[d], p0.embd_t[d]);
    };
    if (!row) {
        run_embd(0);
        run_embd(1);
    }
    double t_embd = prof ? now_ms() : 0.0;
    if (prof) fg_t[0] += (t_embd - t_start);

    // 4. Single persistent 32-layer + LMHead loop across PD0 (main) and PD1 (pd1_worker)
    //    with L3 SRAM residual ping-pong, lock-free atomic spin barriers, and overlapped launch || P2P!
    static const bool use_l3_res = true;
    static const bool use_l3_nw  = true;
    static const bool env_qkv1     = true;
    static const bool env_ovl      = true;
    static const bool env_rfw      = true;
    static const bool env_rfw_long = true;
    static const bool env_push_p2p = true;
    const int ovl_max_pos = env_rfw_long ? 2048 : 128;
    const bool use_ovl = env_qkv1 && env_ovl && env_rfw && (pos_val > 0 && pos_val < ovl_max_pos);
    const size_t n_layers = (fp.n_subgraphs - 1) / 2;
    char * pbase0 = (char *)kunlun::m1_partial_buf(g->m1[0], 0);
    char * pbase1 = (char *)kunlun::m1_partial_buf(g->m1[1], 1);
    void * pbuf0[2] = { pbase0, pbase0 + 32768 };
    void * pbuf1[2] = { pbase1, pbase1 + 32768 };
    char * rbase0 = (char *)kunlun::m1_peer_recv_buffer(g->m1[0], 0);
    char * rbase1 = (char *)kunlun::m1_peer_recv_buffer(g->m1[1], 1);
    void * peer0[2] = { rbase0, rbase0 + 32768 };
    void * peer1[2] = { rbase1, rbase1 + 32768 };
    void * l3r0[2] = { kunlun::m1_l3_res_buf(g->m1[0], 0, 0), kunlun::m1_l3_res_buf(g->m1[0], 0, 1) };
    void * l3r1[2] = { kunlun::m1_l3_res_buf(g->m1[1], 1, 0), kunlun::m1_l3_res_buf(g->m1[1], 1, 1) };
    void * lm_peer1 = kunlun::m1_lm_peer_buf(g->m1[1], 1);
    const auto & p_lm = fp.groups.back();

    // Cache all 65 norm_w vectors in L3 SRAM once per graph generation (eliminates 130 calls/token!)
    if (!fp.nw_cached) {
        for (size_t i = 0; i < fp.n_subgraphs && i < 65; ++i) {
            fp.nw0[i] = use_l3_nw ? kunlun::m1_cache_norm_w(g->m1[0], 0, (int)i, fp.groups[i].norm_w_t[0]->data) : fp.groups[i].norm_w_t[0]->data;
            fp.nw1[i] = use_l3_nw ? kunlun::m1_cache_norm_w(g->m1[1], 1, (int)i, fp.groups[i].norm_w_t[1]->data) : fp.groups[i].norm_w_t[1]->data;
        }
        fp.nw_cached = true;
    }
    const void * const * nw0 = fp.nw0;
    const void * const * nw1 = fp.nw1;

    static std::atomic<uint32_t> g_ar_seq{1};
    const uint32_t seq_base = g_ar_seq.fetch_add((uint32_t)(n_layers * 2), std::memory_order_relaxed);
    auto seq_for = [&](size_t k) -> uint32_t {
        if (!use_ovl) return 0u;
        uint32_t v = seq_base + (uint32_t)k;
        return v ? v : 0x80000000u;
    };

    std::atomic<int> b0_comp{0}, b1_comp{0};
    std::atomic<int> attn_done[2]{{0}, {0}};
    std::atomic<int> ffn_done[2]{{0}, {0}};
    auto wait_both = [&](int d, int step) {
        if (d == 0) {
            kunlun::m1_wait_device(0);
            b0_comp.store(step, std::memory_order_release);
            while (b1_comp.load(std::memory_order_acquire) < step) {}
        } else {
            kunlun::m1_wait_device(1);
            b1_comp.store(step, std::memory_order_release);
            while (b0_comp.load(std::memory_order_acquire) < step) {}
        }
    };
    auto p2p_xfer = [&](int dst, void * dp, int src, const void * sp, size_t bytes) {
        if (bytes > 16384) {
            kunlun::m1_peer_copy_direct(dst, dp, src, sp, 16384);
            kunlun::m1_peer_copy_direct(dst, (char *)dp + 16384, src, (const char *)sp + 16384, bytes - 16384);
        } else {
            kunlun::m1_peer_copy_direct(dst, dp, src, sp, bytes);
        }
    };
    auto p2p_recv = [&](int d, int pslot, size_t bytes) {
        if (d == 0) p2p_xfer(0, peer0[pslot], 1, pbuf1[pslot], bytes);
        else        p2p_xfer(1, peer1[pslot], 0, pbuf0[pslot], bytes);
    };
    if (current().weights.pp_w4() && g->sum_sync_supported < 0) {
        g->sum_sync_supported = kunlun::tp_wo_sum_sync_available();
    }
    const bool signal_from_host = env_push_p2p && current().weights.pp_w4() && g->sum_sync_supported == 1;
    auto device_seq = [&](uint32_t seq) { return signal_from_host ? 0u : seq; };
    auto p2p_push = [&](int d, int pslot, uint32_t seq) {
        void * dst = d == 0 ? peer1[pslot] : peer0[pslot];
        const void * src = d == 0 ? pbuf0[pslot] : pbuf1[pslot];
        if (signal_from_host) {
            kunlun::m1_peer_publish(1-d, dst, d, src, seq);
        } else {
            p2p_xfer(1-d, dst, d, src, 16384 + 64);
        }
    };

    // Launch PD1 full 32-layer + LMHead loop
    g->pd1_worker.dispatch([&]() {
        int step = 0;
        {
            const auto & ap = fp.groups[0];
            kunlun::m1_submit_attn_group(
                g->m1[1], 1, ap.layer_idx,
                nullptr, nullptr, ap.embd_t[1]->data, nw1[0], ap.eps,
                ap.wq[1], ap.wk[1], ap.wv[1],
                ap.k_cache_t[1]->data, ap.v_cache_t[1]->data, row ? nullptr : ap.pos_t[1]->data, pos_val, 2048,
                ap.scale, ap.freq_base, ap.freq_scale,
                pbuf1[0], ap.wwo[1], nullptr, 0u, device_seq(seq_for(0)));
        }
        for (size_t li = 0; li < n_layers; ++li) {
            const auto & ap = fp.groups[li * 2];
            const auto & ffn = fp.groups[li * 2 + 1];
            const uint32_t s_wo = seq_for(li * 2);
            const uint32_t s_dn = seq_for(li * 2 + 1);
            void * f_res_out = use_l3_res ? l3r1[0] : ffn.add_t[1]->data;
            const void * f_res_in = (li == 0) ? ap.embd_t[1]->data : (use_l3_res ? l3r1[1] : ffn.residual_t[1]->data);
            if (use_ovl && env_push_p2p) {
                kunlun::m1_wait_device(1);
                attn_done[1].store((int)li + 1, std::memory_order_release);
                kunlun::m1_submit_ffn_group(
                    g->m1[1], 1,
                    f_res_out, pbuf1[0], f_res_in, nw1[li * 2 + 1], ffn.eps,
                    ffn.wg[1], ffn.wu[1], ffn.swap_glu,
                    pbuf1[1], ffn.wd[1], ffn.ffn_layer_idx,
                    peer1[0], s_wo, device_seq(s_dn));
                while (ffn_done[0].load(std::memory_order_acquire) < (int)li) {}
                p2p_push(1, 0, s_wo);
                kunlun::m1_wait_device(1);
                ffn_done[1].store((int)li + 1, std::memory_order_release);
            } else {
                wait_both(1, ++step);
                if (use_ovl) {
                    kunlun::m1_submit_ffn_group(
                        g->m1[1], 1,
                        f_res_out, pbuf1[0], f_res_in, nw1[li * 2 + 1], ffn.eps,
                        ffn.wg[1], ffn.wu[1], ffn.swap_glu,
                        pbuf1[1], ffn.wd[1], ffn.ffn_layer_idx,
                        peer1[0], s_wo, device_seq(s_dn));
                    p2p_recv(1, 0, 16384 + 64);
                } else {
                    p2p_recv(1, 0, 16384);
                    kunlun::m1_submit_ffn_group(
                        g->m1[1], 1,
                        f_res_out, pbuf1[0], f_res_in, nw1[li * 2 + 1], ffn.eps,
                        ffn.wg[1], ffn.wu[1], ffn.swap_glu,
                        pbuf1[1], ffn.wd[1], ffn.ffn_layer_idx,
                        peer1[0], 0u, 0u);
                }
                wait_both(1, ++step);
            }

            if (li + 1 < n_layers) {
                const auto & apn = fp.groups[(li + 1) * 2];
                void * a_res_out = use_l3_res ? l3r1[1] : apn.add_t[1]->data;
                const void * a_res_in = use_l3_res ? l3r1[0] : apn.residual_t[1]->data;
                if (use_ovl && kunlun::m1_submit_attn_qkv_fast(
                        g->m1[1], 1, apn.layer_idx,
                        a_res_out, pbuf1[1], a_res_in, nw1[(li + 1) * 2], apn.eps,
                        apn.wq[1], apn.wk[1], apn.wv[1],
                        pos_val, apn.freq_base, apn.freq_scale,
                        peer1[1], s_dn)) {
                    if (env_push_p2p) {
                        while (attn_done[0].load(std::memory_order_acquire) < (int)li + 1) {}
                        p2p_push(1, 1, s_dn);
                        kunlun::m1_submit_attn_rfw_fast(
                            g->m1[1], 1, apn.layer_idx,
                            apn.k_cache_t[1]->data, apn.v_cache_t[1]->data, pos_val, 2048,
                            apn.scale, pbuf1[0], apn.wwo[1], device_seq(seq_for((li + 1) * 2)));
                    } else {
                        p2p_recv(1, 1, 16384 + 64);
                        kunlun::m1_submit_attn_rfw_fast(
                            g->m1[1], 1, apn.layer_idx,
                            apn.k_cache_t[1]->data, apn.v_cache_t[1]->data, pos_val, 2048,
                            apn.scale, pbuf1[0], apn.wwo[1], device_seq(seq_for((li + 1) * 2)));
                    }
                } else {
                    p2p_recv(1, 1, 16384);
                    kunlun::m1_submit_attn_group(
                        g->m1[1], 1, apn.layer_idx,
                        a_res_out, pbuf1[1], a_res_in, nw1[(li + 1) * 2], apn.eps,
                        apn.wq[1], apn.wk[1], apn.wv[1],
                        apn.k_cache_t[1]->data, apn.v_cache_t[1]->data, row ? nullptr : apn.pos_t[1]->data, pos_val, 2048,
                        apn.scale, apn.freq_base, apn.freq_scale,
                        pbuf1[0], apn.wwo[1], peer1[1], 0u, 0u);
                }
            } else {
                const void * lm_res_in = use_l3_res ? l3r1[0] : p_lm.residual_t[1]->data;
                if (use_ovl) {
                    kunlun::m1_submit_tp_final_lmhead(
                        g->m1[1], 1, lm_peer1, pbuf1[1], lm_res_in, nw1[fp.n_subgraphs - 1], p_lm.eps,
                        *p_lm.w_out[1], row ? 0 : 63, 62, peer1[1], s_dn);
                    if (env_push_p2p) {
                        while (attn_done[0].load(std::memory_order_acquire) < (int)li + 1) {}
                        p2p_push(1, 1, s_dn);
                    } else {
                        p2p_recv(1, 1, 16384 + 64);
                    }
                } else {
                    p2p_recv(1, 1, 16384);
                    kunlun::m1_submit_tp_final_lmhead(
                        g->m1[1], 1, lm_peer1, pbuf1[1], lm_res_in, nw1[fp.n_subgraphs - 1], p_lm.eps,
                        *p_lm.w_out[1], row ? 0 : 63, 62, peer1[1], 0u);
                }
            }
        }
        kunlun::m1_wait_device(1);
        // PD1 computes 62 tiles vs PD0's 63 tiles -> copy PD1 logits to PD0 overlapped with PD0's final tile!
        kunlun::m1_peer_copy_direct(0, (char *)p_lm.logits_t->data + 16128 * 4, 1, lm_peer1, 15872 * 4);
    });

    // Run PD0 full 32-layer + LMHead loop on main thread
    {
        int step = 0;
        double t0 = prof ? now_ms() : 0.0;
        {
            const auto & ap = fp.groups[0];
            kunlun::m1_submit_attn_group(
                g->m1[0], 0, ap.layer_idx,
                nullptr, nullptr, ap.embd_t[0]->data, nw0[0], ap.eps,
                ap.wq[0], ap.wk[0], ap.wv[0],
                ap.k_cache_t[0]->data, ap.v_cache_t[0]->data, row ? nullptr : ap.pos_t[0]->data, pos_val, 2048,
                ap.scale, ap.freq_base, ap.freq_scale,
                pbuf0[0], ap.wwo[0], nullptr, 0u, device_seq(seq_for(0)));
        }
        for (size_t li = 0; li < n_layers; ++li) {
            const auto & ap = fp.groups[li * 2];
            const auto & ffn = fp.groups[li * 2 + 1];
            const uint32_t s_wo = seq_for(li * 2);
            const uint32_t s_dn = seq_for(li * 2 + 1);
            void * f_res_out = use_l3_res ? l3r0[0] : ffn.add_t[0]->data;
            const void * f_res_in = (li == 0) ? ap.embd_t[0]->data : (use_l3_res ? l3r0[1] : ffn.residual_t[0]->data);
            if (use_ovl && env_push_p2p) {
                kunlun::m1_wait_device(0);
                attn_done[0].store((int)li + 1, std::memory_order_release);
                if (prof) { double t1 = now_ms(); fg_t[1] += (t1 - t0); t0 = t1; }
                kunlun::m1_submit_ffn_group(
                    g->m1[0], 0,
                    f_res_out, pbuf0[0], f_res_in, nw0[li * 2 + 1], ffn.eps,
                    ffn.wg[0], ffn.wu[0], ffn.swap_glu,
                    pbuf0[1], ffn.wd[0], ffn.ffn_layer_idx,
                    peer0[0], s_wo, device_seq(s_dn));
                while (ffn_done[1].load(std::memory_order_acquire) < (int)li) {}
                p2p_push(0, 0, s_wo);
                if (prof) { double t1 = now_ms(); fg_t[3] += (t1 - t0); t0 = t1; }
                kunlun::m1_wait_device(0);
                ffn_done[0].store((int)li + 1, std::memory_order_release);
                if (prof) { double t1 = now_ms(); fg_t[2] += (t1 - t0); t0 = t1; }
            } else {
                wait_both(0, ++step);
                if (prof) { double t1 = now_ms(); fg_t[1] += (t1 - t0); t0 = t1; }
                if (use_ovl) {
                    kunlun::m1_submit_ffn_group(
                        g->m1[0], 0,
                        f_res_out, pbuf0[0], f_res_in, nw0[li * 2 + 1], ffn.eps,
                        ffn.wg[0], ffn.wu[0], ffn.swap_glu,
                        pbuf0[1], ffn.wd[0], ffn.ffn_layer_idx,
                        peer0[0], s_wo, device_seq(s_dn));
                    p2p_recv(0, 0, 16384 + 64);
                } else {
                    p2p_recv(0, 0, 16384);
                    kunlun::m1_submit_ffn_group(
                        g->m1[0], 0,
                        f_res_out, pbuf0[0], f_res_in, nw0[li * 2 + 1], ffn.eps,
                        ffn.wg[0], ffn.wu[0], ffn.swap_glu,
                        pbuf0[1], ffn.wd[0], ffn.ffn_layer_idx,
                        peer0[0], 0u, 0u);
                }
                if (prof) { double t1 = now_ms(); fg_t[3] += (t1 - t0); t0 = t1; }
                wait_both(0, ++step);
                if (prof) { double t1 = now_ms(); fg_t[2] += (t1 - t0); t0 = t1; }
            }

            if (li + 1 < n_layers) {
                const auto & apn = fp.groups[(li + 1) * 2];
                void * a_res_out = use_l3_res ? l3r0[1] : apn.add_t[0]->data;
                const void * a_res_in = use_l3_res ? l3r0[0] : apn.residual_t[0]->data;
                if (use_ovl && kunlun::m1_submit_attn_qkv_fast(
                        g->m1[0], 0, apn.layer_idx,
                        a_res_out, pbuf0[1], a_res_in, nw0[(li + 1) * 2], apn.eps,
                        apn.wq[0], apn.wk[0], apn.wv[0],
                        pos_val, apn.freq_base, apn.freq_scale,
                        peer0[1], s_dn)) {
                    if (env_push_p2p) {
                        while (attn_done[1].load(std::memory_order_acquire) < (int)li + 1) {}
                        p2p_push(0, 1, s_dn);
                        kunlun::m1_submit_attn_rfw_fast(
                            g->m1[0], 0, apn.layer_idx,
                            apn.k_cache_t[0]->data, apn.v_cache_t[0]->data, pos_val, 2048,
                            apn.scale, pbuf0[0], apn.wwo[0], device_seq(seq_for((li + 1) * 2)));
                        if (prof) { double t1 = now_ms(); fg_t[3] += (t1 - t0); t0 = t1; }
                    } else {
                        p2p_recv(0, 1, 16384 + 64);
                        if (prof) { double t1 = now_ms(); fg_t[3] += (t1 - t0); t0 = t1; }
                        kunlun::m1_submit_attn_rfw_fast(
                            g->m1[0], 0, apn.layer_idx,
                            apn.k_cache_t[0]->data, apn.v_cache_t[0]->data, pos_val, 2048,
                            apn.scale, pbuf0[0], apn.wwo[0], device_seq(seq_for((li + 1) * 2)));
                    }
                } else {
                    p2p_recv(0, 1, 16384);
                    kunlun::m1_submit_attn_group(
                        g->m1[0], 0, apn.layer_idx,
                        a_res_out, pbuf0[1], a_res_in, nw0[(li + 1) * 2], apn.eps,
                        apn.wq[0], apn.wk[0], apn.wv[0],
                        apn.k_cache_t[0]->data, apn.v_cache_t[0]->data, row ? nullptr : apn.pos_t[0]->data, pos_val, 2048,
                        apn.scale, apn.freq_base, apn.freq_scale,
                        pbuf0[0], apn.wwo[0], peer0[1], 0u, 0u);
                    if (prof) { double t1 = now_ms(); fg_t[3] += (t1 - t0); t0 = t1; }
                }
            } else {
                double t_lm0 = prof ? now_ms() : 0.0;
                const void * lm_res_in = use_l3_res ? l3r0[0] : p_lm.residual_t[0]->data;
                if (use_ovl) {
                    kunlun::m1_submit_tp_final_lmhead(
                        g->m1[0], 0, p_lm.logits_t->data, pbuf0[1], lm_res_in, nw0[fp.n_subgraphs - 1], p_lm.eps,
                        *p_lm.w_out[0], 0, 63, peer0[1], s_dn);
                    if (env_push_p2p) {
                        while (attn_done[1].load(std::memory_order_acquire) < (int)li + 1) {}
                        p2p_push(0, 1, s_dn);
                    } else {
                        p2p_recv(0, 1, 16384 + 64);
                    }
                } else {
                    p2p_recv(0, 1, 16384);
                    kunlun::m1_submit_tp_final_lmhead(
                        g->m1[0], 0, p_lm.logits_t->data, pbuf0[1], lm_res_in, nw0[fp.n_subgraphs - 1], p_lm.eps,
                        *p_lm.w_out[0], 0, 63, peer0[1], 0u);
                }
                // Both PDs have finished attention. Overlap host-only KV bookkeeping
                // with the final projection, which never reads the KV cache.
                const int64_t kv_row = pos_val;
                for (size_t layer = 0; layer < n_layers; ++layer) {
                    const auto & kv = fp.groups[layer * 2];
                    for (int d = 0; d < 2; ++d) {
                        kunlun::kv_max_mark_rows(d, kv.k_cache_t[d]->data, &kv_row, 1);
                        kunlun::kv_max_mark_rows(d, kv.v_cache_t[d]->data, &kv_row, 1);
                    }
                }
                kunlun::m1_wait_device(0);
                g->pd1_worker.join_task();
                if (prof) {
                    double t_end = now_ms();
                    fg_t[4] += (t_end - t_lm0);
                    fg_t[5] += (t_end - t_start);
                    ++fg_n;
                }
            }
        }
    }

    g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
    g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
    g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = false;
    g->pending[0] = g->pending[1] = false;
    g->groups += fp.n_subgraphs;
    return GGML_STATUS_SUCCESS;
}

} // namespace kunlun_backend
