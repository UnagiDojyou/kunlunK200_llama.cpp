#pragma once

#include "ggml-kunlun-internal.h"

namespace kunlun_backend {

bool tp_enabled();
bool tp_trace();
bool tp_group_enabled();
bool tp_use_child_probe(ggml_backend_dev_t);
bool tp_span(const ggml_tensor * t, int id);
bool tp_plain_f32(const ggml_tensor * t,int id);
struct TPPreflightLayout {
    const ggml_tensor * tensor;
    const ggml_tensor * view;
    size_t view_offset;
    ggml_type type;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];

    explicit TPPreflightLayout(const ggml_tensor * t) : tensor(t),view(t->view_src),view_offset(t->view_offs),type(t->type) {
        std::memcpy(ne,t->ne,sizeof(ne));
        std::memcpy(nb,t->nb,sizeof(nb));
    }
    bool matches() const {
        return tensor->view_src==view && tensor->view_offs==view_offset && tensor->type==type &&
            std::memcmp(ne,tensor->ne,sizeof(ne))==0 && std::memcmp(nb,tensor->nb,sizeof(nb))==0;
    }
};
struct TPPreflightNode {
    const ggml_tensor * logical;
    ggml_backend_meta_split_axis axis;
    const ggml_tensor * child;
    const ggml_tensor * src[GGML_MAX_SRC];
    ggml_op op;
    int32_t parameter;
    bool first_output;
};
enum class M1PlanKind : int { UNCHECKED = 0, NONE = 1, ATTN_GROUP = 2, FFN_GROUP = 3, ATTN_L0_GROUP = 4, FINAL_LMHEAD_GROUP = 5 };
struct M1GroupPlan {
    M1PlanKind kind = M1PlanKind::UNCHECKED;
    int n_compute_nodes = 0;
    // RMS chain (ADD + RMS + MUL)
    ggml_tensor * add_t[2] = {};
    const ggml_tensor * partial_t[2] = {};
    const ggml_tensor * residual_t[2] = {};
    const ggml_tensor * norm_w_t[2] = {};
    float eps = 0.0f;
    // Layer 0 GET_ROWS embedding
    ggml_tensor * embd_t[2] = {};
    const ggml_tensor * set_k_ids_t[2] = {};
    const ggml_tensor * set_v_ids_t[2] = {};
    // Attn group fields
    int layer_idx = -1;
    const kunlun::CommonQ4Weight * wq[2] = {};
    const kunlun::CommonQ4Weight * wk[2] = {};
    const kunlun::CommonQ4Weight * wv[2] = {};
    const kunlun::CommonQ4Weight * wwo[2] = {};
    const ggml_tensor * k_cache_t[2] = {};
    const ggml_tensor * v_cache_t[2] = {};
    const ggml_tensor * pos_t[2] = {};
    const ggml_tensor * fa_k_t[2] = {};
    ggml_tensor * wo_out_t[2] = {};
    float scale = 0.0f, freq_base = 10000.0f, freq_scale = 1.0f;
    // FFN group fields
    int ffn_layer_idx = -1;
    const kunlun::CommonQ4Weight * wg[2] = {};
    const kunlun::CommonQ4Weight * wu[2] = {};
    const kunlun::CommonQ4Weight * wd[2] = {};
    bool swap_glu = false;
    ggml_tensor * down_out_t[2] = {};
    // Final LMHead group fields
    const kunlun::Q6KWeight * w_out[2] = {};
    ggml_tensor * logits_t = nullptr;
};
struct TPFullDecodePlan {
    bool valid = false;
    uint64_t generation = 0;
    size_t n_subgraphs = 0;
    std::vector<M1GroupPlan> groups;
    const void * nw0[65] = {};
    const void * nw1[65] = {};
    bool nw_cached = false;
};
struct TPPreflightGroup {
    const ggml_cgraph * other = nullptr;
    std::vector<TPPreflightLayout> layouts[2];
    std::vector<TPPreflightNode> nodes[2];
    M1GroupPlan m1_plan{};
};
struct TPPd1Worker {
    std::thread th;
    std::atomic<uint64_t> seq{0};
    std::atomic<uint64_t> done{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> sleeping{false};
    std::function<void()> task;
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;

    void ensure_started() {
        if (started) return;
        started = true;
        th = std::thread([this]() {
            uint64_t next = 1;
            for (;;) {
                int spins = 0;
                while (seq.load(std::memory_order_acquire) < next) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    if (++spins > 2000000) {
                        std::unique_lock<std::mutex> lk(mu);
                        sleeping.store(true, std::memory_order_seq_cst);
                        if (seq.load(std::memory_order_seq_cst) < next && !stop.load(std::memory_order_seq_cst)) {
                            cv.wait(lk, [&]() {
                                return seq.load(std::memory_order_acquire) >= next || stop.load(std::memory_order_relaxed);
                            });
                        }
                        sleeping.store(false, std::memory_order_relaxed);
                        if (stop.load(std::memory_order_relaxed)) return;
                        spins = 0;
                    }
                }
                task();
                done.store(next, std::memory_order_release);
                ++next;
            }
        });
    }
    void dispatch(std::function<void()> fn) {
        ensure_started();
        task = std::move(fn);
        uint64_t target = seq.load(std::memory_order_relaxed) + 1;
        seq.store(target, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }
    void join_task() {
        uint64_t target = seq.load(std::memory_order_relaxed);
        while (done.load(std::memory_order_acquire) < target) {}
    }
    ~TPPd1Worker() {
        if (!started) return;
        stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
        if (th.joinable()) th.join();
    }
};
struct TPProfSlot {
    static constexpr int N = 16;
    static int64_t & ns(int k) { static int64_t v[N]{}; return v[k]; }
    static int64_t & cnt(int k) { static int64_t v[N]{}; return v[k]; }
    static const char * name(int k) {
        static const char * nm[N] = {
            "pp_allreduce", "tg_allreduce", "tg_attn_grp", "tg_ffn_grp",
            "lm_head", "group_total", "pp_attn_match", "pp_attn_run",
            "pp_wo", "pp_gu", "pp_dn", "ew_rms_mul", "ew_add", "other13", "other14", "other15"
        };
        return nm[k];
    }
    struct Dumper {
        ~Dumper() {
            if (!(kunlun::device_config().trace >= 2)) return;
            for (int k = 0; k < N; ++k) if (cnt(k))
                std::fprintf(stderr, "[TP timing] %-14s cnt=%6lld avg=%8.1fus total=%8.2fms\n",
                             name(k), (long long)cnt(k), ns(k)/1000.0/cnt(k), ns(k)/1e6);
        }
    };
    int slot; int64_t t0;
    static int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    TPProfSlot(int k) : slot((kunlun::device_config().trace >= 2) ? k : -1), t0(slot >= 0 ? now() : 0) { static Dumper d; (void)d; }
    ~TPProfSlot() { if (slot >= 0) { ns(slot) += now() - t0; ++cnt(slot); } }
};
struct TPGroupExecutor {
    ggml_backend_t backends[2];
    backend_context * contexts[2];
    std::unique_ptr<kunlun::Buffer> receive;
    int sum_sync_supported = -1;
    std::unique_ptr<kunlun::Buffer> gate_up[2];
    size_t gate_glu_calls[2]={}, gate_glu_fused_calls=0;
    kunlun::CommonQ4ActivationLease leases[2];
    const ggml_tensor * inputs[2]={};
    uint64_t invocation=0;
    size_t groups=0, parallel_nodes=0, serial_nodes=0, reductions=0, bytes=0;
    bool pending[2]={};
    kunlun::M1DecodeWorkspace m1[2];
    kunlun::TPV7Prefill pp[2];
    const bool v7pp = current().backend.fast_pp && current().weights.v7();
    const void * m1_q8_data[2] = {};
    int m1_q8_n[2] = {};
    ggml_tensor * m1_deferred_partial[2] = {};
    const void * m1_deferred_src[2] = {};
    bool m1_partial_in_buf[2] = {};
    TPPd1Worker pd1_worker{};
    std::pair<void *, void *> m1_layer_kv[64] = {};
    int m1_layer_count = 0;
    const void * m1_ffn_wg[64] = {};
    int m1_ffn_layer_count = 0;
    TPFullDecodePlan full_decode;
    const void * m1_pos_cache_ptr = nullptr;
    const void * m1_kv_idx_ptr = nullptr;
    int m1_pos_host = -1;
    int64_t m1_kv_slot_host = -1;
    std::vector<int64_t> last_kv_targets;
    bool kv_pos_identity=false;
    uint64_t preflight_generation=0;
    bool preflight_ffn=false, preflight_attention=false;
    std::map<const ggml_cgraph *,TPPreflightGroup> preflight;
    size_t preflight_hits=0, preflight_misses=0, preflight_rebuilds=0;
    size_t preflight_bytes=0, preflight_peak_bytes=0;
    bool drain() {
        bool ok=true;
        for (int d=0;d<2;++d) if (pending[d]) {
            select(d);
            const int status=kunlun::wait();
            // A failed wait is not proof of completion. Keep the pending bit.
            if (status) ok=false; else pending[d]=false;
        }
        return ok;
    }
};
void * tp_comm_init(ggml_backend_t * backends,size_t n);
void tp_comm_free(void * opaque);
bool tp_m1_sum_input(const ggml_tensor * t, int64_t shard_k, const char * suffix);
bool tp_allreduce_impl(void * opaque,ggml_tensor ** t,bool group_complete);
bool tp_allreduce(void * opaque,ggml_tensor ** t);
bool tp_metadata_op(const ggml_tensor * t);
uint64_t tp_now();
void tp_record(TPGroupExecutor * g,ggml_kunlun_tp_phase phase,uint64_t begin);
constexpr bool tp_serial() { return false; }
bool tp_ffn_enabled();
bool tp_q4_binding(const ggml_tensor * w,int d);
bool tp_q4_tensor(const ggml_tensor * t,int d);
void tp_q4_finish(TPGroupExecutor * g);
bool tp_prepare_inputs(TPGroupExecutor * g,ggml_tensor ** t);
bool tp_pp_run(TPGroupExecutor *g,ggml_tensor **out,ggml_tensor **src,
        const kunlun::CommonQ4Weight **w,const kunlun::CommonQ4Weight **up=nullptr);
int tp_q4_execute(TPGroupExecutor * g,ggml_tensor ** t);
int tp_glu_execute(TPGroupExecutor * g,ggml_tensor ** t);
kunlun::CommonQ4Quantization tp_quantization(ggml_backend_t b);
kunlun::CommonQ4TPStatistics tp_quant_statistics(ggml_backend_t b);
kunlun::CommonQ4Info tp_weight_info(const ggml_tensor * t);
const kunlun::CommonQ4Weight * tp_weight_handle(const ggml_tensor * t);
kunlun::CommonQ4Statistics tp_common_statistics(ggml_backend_t b);
int tp_pair_execute(TPGroupExecutor * g,ggml_tensor ** a,ggml_tensor ** b);
bool tp_gate_glu_execute(TPGroupExecutor * g,ggml_cgraph ** graphs,
        const ggml_backend_meta_node_descriptor * desc,size_t i);
bool tp_allreduce_profile(void * opaque,ggml_tensor ** tensors);
bool tp_allreduce_ready(void * opaque,ggml_tensor ** t);
ggml_kunlun_tp_profile tp_profile_query(ggml_backend_t b);
kunlun::CommonQ4ActivationStatistics tp_activation_statistics(ggml_backend_t b);
bool tp_attention_enabled();
bool tp_attention_supported(const ggml_tensor * t);
int tp_attention_execute(TPGroupExecutor * g,ggml_tensor ** t);
kunlun::FlashInspection tp_flash_inspection(ggml_backend_t b);
void tp_invalidate_activation(TPGroupExecutor * g, const ggml_tensor * t, int d);
bool tp_first_output(const ggml_backend_meta_node_descriptor & desc);
const ggml_tensor * tp_m1_root(const ggml_tensor * t);
void tp_m1_invalidate_q8(TPGroupExecutor * g, const ggml_tensor * t, int d);
void tp_m1_flush_deferred_sum(TPGroupExecutor * g);
void tp_m1_sync_before_legacy(TPGroupExecutor * g);
int tp_m1_rms_chain_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                   const ggml_backend_meta_node_descriptor * desc, size_t i, size_t n);
int tp_m1_attn_block_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                    const ggml_backend_meta_node_descriptor * /*desc*/, size_t i, size_t n);
int tp_m1_gate_up_glu_execute(TPGroupExecutor * g, ggml_cgraph ** graphs,
                                     const ggml_backend_meta_node_descriptor * desc, size_t i, size_t n);
int tp_m1_single_gemv_execute(TPGroupExecutor * g, ggml_tensor ** t);
void tp_m1_try_compile_group(TPGroupExecutor * g, TPPreflightGroup & entry,
                                    ggml_cgraph ** graphs, const ggml_backend_meta_node_descriptor * desc, size_t n);
bool tp_m1_run_compiled_group(TPGroupExecutor * g, const TPPreflightGroup & entry,
                                     ggml_cgraph ** graphs, size_t n);
void tp_run_pp_tail(TPGroupExecutor * g, const kunlun::TPPPrefillRunSpec & spec, int out_row,
                    const ggml_tensor ** l31_ffn_nw, float l31_ffn_eps,
                    const kunlun::CommonQ4Weight ** l31_wg, const kunlun::CommonQ4Weight ** l31_wu,
                    bool l31_swap, const kunlun::CommonQ4Weight ** l31_wd,
                    const ggml_tensor ** lm_nw, float lm_eps, const kunlun::Q6KWeight ** w_out,
                    ggml_tensor * logits_t, bool row);
ggml_status tp_run_decode(TPGroupExecutor * g, int pos_val, bool row);
ggml_status tp_compute_full_graph(
    void * comm_ctx,
    const ggml_cgraph * logical_graph,
    ggml_cgraph ** graphs0,
    ggml_cgraph ** graphs1,
    size_t n_subgraphs,
    uint64_t graph_generation);
bool tp_v7_attn(TPGroupExecutor *g,ggml_cgraph **graphs,const ggml_backend_meta_node_descriptor *desc,size_t i,size_t n);
ggml_status tp_compute_group(void * opaque,ggml_cgraph ** graphs,
        const ggml_backend_meta_node_descriptor * descriptors,size_t n,uint64_t graph_generation);

} // namespace kunlun_backend
