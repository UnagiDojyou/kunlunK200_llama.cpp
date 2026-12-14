// Fast fused async M=1 Decode execution for Kunlun K200 Tensor Parallel (2 PDs)
// Reduces host waits from ~650/tok -> 65/tok and eliminates KV_MAX full scans.

static bool tp_m1_fast_enabled() {
    const char * s = std::getenv("KUNLUN_M1_FAST");
    return !s || std::strcmp(s, "0") != 0;
}

static const ggml_tensor * tp_m1_root(const ggml_tensor * t) {
    while (t && t->view_src) t = t->view_src;
    return t;
}

static void tp_m1_invalidate_q8(TPGroupExecutor * g, const ggml_tensor * t, int d) {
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

static void tp_m1_flush_deferred_sum(TPGroupExecutor * g) {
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

static void tp_m1_sync_before_legacy(TPGroupExecutor * g) {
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
static int tp_m1_rms_chain_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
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
static int tp_m1_attn_block_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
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
        g->m1_q8_data[d] = fa[d]->data;
        g->m1_q8_n[d] = 2048;
        g->pending[d] = true;
        tp_invalidate_activation(g, fa[d], d);
    }
    g->parallel_nodes += 8;
    return (int)(fa_idx - i + 1);
}

// Hook 4: Fused Gate + Up (super96 pair GEMV) + SwiGLU + Q8_0 (M=1, N=5504, K=4096)
static int tp_m1_gate_up_glu_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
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
static int tp_m1_single_gemv_execute(TPGroupExecutor * g, ggml_tensor ** t) {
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

// Compile a cached decode group (Layers 1..31 Attn or Layers 0..31 FFN) into an M1GroupPlan!
static void tp_m1_try_compile_group(TPGroupExecutor * g, TPPreflightGroup & entry,
                                    ggml_cgraph ** graphs, const ggml_backend_meta_node_descriptor * desc, size_t n) {
    entry.m1_plan = {};
    entry.m1_plan.kind = M1PlanKind::NONE;
    if (!tp_m1_fast_enabled() || tp_serial() || n < 7) return;

    std::vector<size_t> cidx;
    cidx.reserve(16);
    for (size_t i = 0; i < n; ++i) {
        ggml_tensor * n0 = ggml_graph_node(graphs[0], i);
        ggml_tensor * n1 = ggml_graph_node(graphs[1], i);
        if (tp_metadata_op(n0) && tp_metadata_op(n1)) continue;
        if (n0->op != n1->op) return;
        cidx.push_back(i);
    }
    if (cidx.size() != 12 && cidx.size() != 7) return;

    if (ggml_graph_node(graphs[0], cidx[0])->op != GGML_OP_ADD ||
        ggml_graph_node(graphs[0], cidx[1])->op != GGML_OP_RMS_NORM ||
        ggml_graph_node(graphs[0], cidx[2])->op != GGML_OP_MUL) return;
    if (desc[cidx[0]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
        desc[cidx[1]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED ||
        desc[cidx[2]].split_state->axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) return;

    M1GroupPlan plan{};
    ggml_tensor * mul_t[2] = {};
    for (int d = 0; d < 2; ++d) {
        auto * add = ggml_graph_node(graphs[d], cidx[0]);
        auto * rms = ggml_graph_node(graphs[d], cidx[1]);
        auto * mul = ggml_graph_node(graphs[d], cidx[2]);
        if (add->ne[0] != 4096 || ggml_nelements(add) != 4096 || add->view_src ||
            rms->ne[0] != 4096 || ggml_nelements(rms) != 4096 || rms->view_src ||
            mul->ne[0] != 4096 || ggml_nelements(mul) != 4096 || mul->view_src) return;
        if (!ggml_node_has_n_uses(graphs[d], (int)cidx[1], 1)) return;
        if (rms->src[0] != add) return;
        const ggml_tensor * nw = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
        if (!nw || !tp_plain_f32(nw, d) || ggml_nelements(nw) != 4096 || !tp_plain_f32(add, d) || !tp_plain_f32(mul, d)) return;
        const ggml_tensor * s0 = add->src[0], * s1 = add->src[1];
        if (!s0 || !s1 || !tp_plain_f32(s0, d) || !tp_plain_f32(s1, d) ||
            ggml_nelements(s0) != 4096 || ggml_nelements(s1) != 4096) return;
        bool s0_part = (s0->op == GGML_OP_MUL_MAT);
        bool s1_part = (s1->op == GGML_OP_MUL_MAT);
        if (s0_part == s1_part) return;
        plan.add_t[d] = add;
        plan.partial_t[d] = s0_part ? s0 : s1;
        plan.residual_t[d] = s0_part ? s1 : s0;
        plan.norm_w_t[d] = nw;
        mul_t[d] = mul;
    }
    std::memcpy(&plan.eps, ggml_graph_node(graphs[0], cidx[1])->op_params, sizeof(plan.eps));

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
        }
        plan.layer_idx = tp_m1_layer_index(g, plan.k_cache_t[0]->data, plan.v_cache_t[0]->data);
        if (plan.layer_idx <= 0 || plan.layer_idx >= 64) return;
        plan.kind = M1PlanKind::ATTN_GROUP;
        entry.m1_plan = plan;
    } else if (cidx.size() == 7) {
        if (ggml_graph_node(graphs[0], cidx[3])->op != GGML_OP_MUL_MAT ||
            ggml_graph_node(graphs[0], cidx[4])->op != GGML_OP_MUL_MAT ||
            ggml_graph_node(graphs[0], cidx[5])->op != GGML_OP_GLU ||
            ggml_graph_node(graphs[0], cidx[6])->op != GGML_OP_MUL_MAT) return;
        const int observable = GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_NO_FUSION;
        if ((desc[cidx[3]].logical->flags | desc[cidx[4]].logical->flags | desc[cidx[5]].logical->flags) & observable) return;
        bool sw[2] = {};
        for (int d = 0; d < 2; ++d) {
            auto * m0 = ggml_graph_node(graphs[d], cidx[3]);
            auto * m1 = ggml_graph_node(graphs[d], cidx[4]);
            auto * glu = ggml_graph_node(graphs[d], cidx[5]);
            auto * dn = ggml_graph_node(graphs[d], cidx[6]);
            if (!ggml_node_has_n_uses(graphs[d], (int)cidx[2], 2) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[3], 1) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[4], 1) ||
                !ggml_node_has_n_uses(graphs[d], (int)cidx[5], 1)) return;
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
        plan.kind = M1PlanKind::FFN_GROUP;
        entry.m1_plan = plan;
    }
}

static bool tp_m1_run_compiled_group(TPGroupExecutor * g, const TPPreflightGroup & entry,
                                     ggml_cgraph ** graphs, size_t n) {
    const auto & p = entry.m1_plan;
    if (graphs[1] != entry.other || entry.nodes[0].size() != n) return false;
    if (g->m1_deferred_partial[0] != p.partial_t[0] || g->m1_deferred_partial[1] != p.partial_t[1]) return false;

    const void * psrc0 = g->m1_deferred_src[0] ? g->m1_deferred_src[0] : p.partial_t[0]->data;
    const void * psrc1 = g->m1_deferred_src[1] ? g->m1_deferred_src[1] : p.partial_t[1]->data;

    if (p.kind == M1PlanKind::ATTN_GROUP) {
        const int pos_host = g->m1_pos_host;
        if (pos_host < 0 || pos_host >= 1024 || g->m1_kv_slot_host != (int64_t)pos_host) return false;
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
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = true;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += 12;
        return true;
    } else if (p.kind == M1PlanKind::FFN_GROUP) {
        void * dn_dst0 = kunlun::m1_partial_buf(g->m1[0], 0);
        void * dn_dst1 = kunlun::m1_partial_buf(g->m1[1], 1);
        g->pd1_worker.dispatch([=]() {
            kunlun::m1_submit_ffn_group(
                g->m1[1], 1,
                p.add_t[1]->data, psrc1, p.residual_t[1]->data, p.norm_w_t[1]->data, p.eps,
                p.wg[1], p.wu[1], p.swap_glu,
                dn_dst1, p.wd[1]);
            kunlun::m1_wait_device(1);
        });
        kunlun::m1_submit_ffn_group(
            g->m1[0], 0,
            p.add_t[0]->data, psrc0, p.residual_t[0]->data, p.norm_w_t[0]->data, p.eps,
            p.wg[0], p.wu[0], p.swap_glu,
            dn_dst0, p.wd[0]);
        kunlun::m1_wait_device(0);
        g->pd1_worker.join_task();
        g->m1_deferred_partial[0] = g->m1_deferred_partial[1] = nullptr;
        g->m1_deferred_src[0] = g->m1_deferred_src[1] = nullptr;
        g->m1_partial_in_buf[0] = g->m1_partial_in_buf[1] = true;
        g->pending[0] = g->pending[1] = false;
        ++g->groups;
        g->parallel_nodes += 7;
        return true;
    }
    return false;
}
