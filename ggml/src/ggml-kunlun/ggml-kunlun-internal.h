#pragma once

#include <chrono>
#include <map>
#include <functional>
#include <condition_variable>
#include <thread>
#include "k200-diag.h"
#include "../ggml-backend-policy.h"
#include "config.h"
#include <stdexcept>
#include <tuple>
#include "tp-profile.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <kunlun/k200.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <sys/mman.h>


namespace ggml_kunlun {

const Config & current();

} // namespace ggml_kunlun

namespace kunlun_backend {

using ggml_kunlun::current;
extern std::recursive_mutex & runtime_mutex;
extern std::atomic<size_t> common_paths[2][8];
extern std::map<int,size_t> common_m[2];
extern std::map<std::string,std::array<size_t,8>> common_phase[2];
constexpr bool common_enabled() { return true; }
using kunlun::check;
using kunlun::select;
using kunlun::allocate;
using kunlun::release;
using kunlun::peer;
using kernel = kunlun::Kernel;
struct type_context { int id; bool split; double fraction; std::string name; };
struct tensor_parts {
    void * ptr[2] = {};
    size_t bytes[2] = {}, physical[2] = {};
    int rows[2] = {}, k = 0;
    bool packed = false, native = false, common = false, q6 = false, neox_rope_perm = false;
    std::unique_ptr<kunlun::Q6KWeight> q6_weight[2];
    std::shared_ptr<const kunlun::Q4Plan> plan[2];
    std::unique_ptr<kunlun::CommonQ4Weight> pending[2], common_weight[2];
    void reserve() {
        for (int d = 0; d < 2; ++d) {
            if (!rows[d]) continue;
            if (q6) q6_weight[d].reset(new kunlun::Q6KWeight(d,k,rows[d],ptr[d],physical[d]));
            if (common) pending[d].reset(new kunlun::CommonQ4Weight(d,*plan[d],ptr[d],physical[d]));
        }
    }
    std::vector<char> original;
};
struct buffer_context {
    type_context * type;
    void * base;
    size_t size;
    std::vector<std::shared_ptr<tensor_parts>> tensors;
    std::vector<std::unique_ptr<kunlun::KVMaxCache>> kv_maxima;
    const kunlun::WeightConfig weights = current().weights;
    std::shared_ptr<struct RowGraph> row_kv{};
};
inline bool valid_blocked_kv(int id, const ggml_tensor * k, const ggml_tensor * v, int end) {
    if (k->ne[1] < end || k->ne[1] > 65536 || v->ne[1] != k->ne[1]) return false;
    for (const auto * t : {k, v}) {
        if (t->ne[0] != 4096 || t->nb[1] != 8192 || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->type != GGML_TYPE_F16 || !ggml_is_contiguous(t)) return false;
    }
    return kunlun::kv_1pd_supported(id, k->data, v->data, int(k->ne[1]));
}

void row_kv_release(buffer_context * buffer, bool discard = false);
extern ggml_backend_device devices[2];
const char * validate_group(const ggml_backend_dev_t * devs, size_t count);
struct ActivationShare {
    bool enabled=false,use=false;
#ifdef K200_DIAGNOSTIC_HOOKS
    bool profile=false;
    std::map<std::string,kunlun::CommonQ4ActivationStatistics> phase_quant[2];
#endif
    const ggml_tensor * input=nullptr;
    const void * data=nullptr;
    ggml_backend_buffer_t buffer=nullptr;
    ggml_type type=GGML_TYPE_F32;
    int64_t ne[4]={};size_t nb[4]={},bytes=0;
    uint64_t generation=0,peer_generation=0;
    const void * peer_pointer=nullptr;size_t peer_extent=0;
    kunlun::CommonQ4ActivationLease lease[2];
    std::map<const ggml_tensor *,size_t> remaining;
    size_t graphs=0,groups=0,write_invalidations=0;
    size_t prepares[2]={},hits[2]={},fallback[2]={},peer_saved_bytes=0,peer_saved_calls=0;
};
struct backend_context {
    const ggml_kunlun::Config config = current();
    ggml_kunlun_tp_profile tp_profile{};
    size_t w8_pp = 0, w8_m1 = 0, w8_prefill = 0;
    ActivationShare activation;
    size_t pair_calls=0,pair_candidates=0,pair_fallbacks=0;
    bool pair_diagnostics=(kunlun::device_config().trace >= 2);
    unsigned pair_modes_seen=0;
    size_t pair_skips[6]={},pair_reasons[9]={};
    uint64_t pair_generation=0,row_generation=0;
    size_t row_parallel=0,row_declined=0,row_pair_calls=0,row_glu_calls=0;
    kunlun::Kernel row_glu[2];
    size_t row_chunk_waves=0;
    void * row_pair_output[2]={};size_t row_pair_size[2]={};
    int id;
    kernel mv[2], ew, gather, kv, glu, attention, embedding, row_select;
    size_t row_select_calls=0,row_select_bytes=0;
    std::map<std::string,size_t> row_select_shapes;
    size_t embedding_calls=0,embedding_tokens=0;
    std::map<int,size_t> embedding_rows;
    std::map<std::string,size_t> attention_phases,attention_shapes;
    size_t glu_calls=0, glu_elements=0;
    std::map<std::string,size_t> glu_phases;
    std::map<int,size_t> glu_rows;
    kunlun::Q6KWorkspace q6[2];
    size_t q6_calls[2]={};
    std::shared_ptr<struct RowGraph> row_graph;
    kunlun::M1DecodeWorkspace m1;
    kunlun::PPPrefillWorkspace pp;
    ggml_cgraph * m1_plan_graph = nullptr;
    struct SingleM1GraphPlan * m1_plan_ptr = nullptr;
    kunlun::NativeQ4Workspace native[2];
    kunlun::CommonQ4Workspace common[2];
    size_t i8_mm[2] = {}, q4_mm[2] = {};
    bool native_logged[2] = {}, fallback_logged[2] = {};
    void * split_x = nullptr;
    void * split_y = nullptr;
    void * local_y = nullptr;
    void * peer_y = nullptr;
    size_t split_x_size = 0, split_y_size = 0;
    size_t local_y_size = 0;
    size_t peer_y_size = 0;
};
buffer_context * buffer_of(const ggml_tensor * t);
bool use_q6(const ggml_tensor*t);
struct SmallH2DCache {
    struct Entry { const void * ptr = nullptr; size_t size = 0; int64_t val = 0; };
    Entry entries[16];
    int next = 0;
    void record(const void * ptr, const void * host, size_t size) {
        if (size != 4 && size != 8) { invalidate_range(ptr, size); return; }
        int64_t v = 0;
        if (size == 4) { int32_t v32 = 0; std::memcpy(&v32, host, 4); v = v32; }
        else           { std::memcpy(&v, host, 8); }
        for (auto & e : entries) {
            if (e.ptr == ptr) { e.size = size; e.val = v; return; }
        }
        entries[next] = {ptr, size, v};
        next = (next + 1) & 15;
    }
    void invalidate_range(const void * ptr, size_t size) {
        uintptr_t a = (uintptr_t)ptr, b = a + size;
        for (auto & e : entries) {
            if (e.ptr) {
                uintptr_t ea = (uintptr_t)e.ptr, eb = ea + e.size;
                if (a < eb && ea < b) e.ptr = nullptr;
            }
        }
    }
    void clear() { for (auto & e : entries) e.ptr = nullptr; }
    bool lookup(const void * ptr, size_t size, int64_t & out) const {
        for (const auto & e : entries) {
            if (e.ptr == ptr && e.size == size) { out = e.val; return true; }
        }
        return false;
    }
};
extern SmallH2DCache g_pd0_small_h2d;
struct PPInputSnoopCache {
    struct Entry { const void * ptr = nullptr; size_t size = 0; int kind = 0; int M = 0; };
    // kind: 1=i32 identity 0..M-1, 2=i64 identity 0..M-1, 3=f16 causal mask MxM
    Entry entries[16];
    int next = 0;
    static bool is_causal_f16(const void * host, int M) {
        const uint16_t * p = static_cast<const uint16_t *>(host);
        constexpr uint64_t Z64 = 0ULL;
        constexpr uint64_t N64 = 0xfc00fc00fc00fc00ULL;
        for (int r = 0; r < M; ++r) {
            const uint16_t * row = p + (size_t)r * M;
            int c = 0;
            for (; c + 3 <= r; c += 4) {
                uint64_t v; std::memcpy(&v, row + c, 8);
                if (v != Z64) return false;
            }
            for (; c <= r; ++c) if (row[c] != 0) return false;
            for (; c < M && (c & 3); ++c) if (row[c] != 0xfc00) return false;
            for (; c + 4 <= M; c += 4) {
                uint64_t v; std::memcpy(&v, row + c, 8);
                if (v != N64) return false;
            }
            for (; c < M; ++c) if (row[c] != 0xfc00) return false;
        }
        return true;
    }
    void record(const void * ptr, const void * host, size_t size) {
        invalidate_range(ptr, size);
        int kind = 0, M = 0;
        if (size == 128*4 || size == 256*4 || size == 512*4) {
            M = (int)(size / 4);
            const int32_t * p = static_cast<const int32_t *>(host);
            bool ok = true;
            for (int i = 0; i < M; ++i) if (p[i] != i) { ok = false; break; }
            if (ok) kind = 1;
        } else if (size == 128*8 || size == 256*8 || size == 512*8) {
            M = (int)(size / 8);
            const int64_t * p = static_cast<const int64_t *>(host);
            bool ok = true;
            for (int i = 0; i < M; ++i) if (p[i] != (int64_t)i) { ok = false; break; }
            if (ok) kind = 2;
        } else if (size == 128ULL*128*2 || size == 256ULL*256*2 || size == 512ULL*512*2) {
            M = (size == 128ULL*128*2) ? 128 : (size == 256ULL*256*2 ? 256 : 512);
            if (is_causal_f16(host, M)) kind = 3;
        }
        if (!kind) return;
        entries[next] = {ptr, size, kind, M};
        next = (next + 1) & 15;
    }
    void invalidate_range(const void * ptr, size_t size) {
        uintptr_t a = (uintptr_t)ptr, b = a + size;
        for (auto & e : entries) {
            if (e.ptr) {
                uintptr_t ea = (uintptr_t)e.ptr, eb = ea + e.size;
                if (a < eb && ea < b) e.ptr = nullptr;
            }
        }
    }
    bool match(const void * ptr, int kind, int M) const {
        for (const auto & e : entries) {
            if (e.ptr == ptr && e.kind == kind && e.M == M) return true;
        }
        return false;
    }
};
extern PPInputSnoopCache g_pd0_pp_snoop;
void transfer(ggml_backend_buffer_t buf, const ggml_tensor * t, void * data, size_t off, size_t size, bool put);
bool activation_share_enabled();
bool activation_candidate(backend_context * c, const ggml_tensor * t);
void activation_clear(backend_context * c);
void activation_begin(backend_context * c,ggml_tensor * t);
void activation_end(backend_context * c,const ggml_tensor * t);
void activation_write(backend_context * c,const ggml_tensor * t);
bool activation_ready(backend_context * c,int id,int k,int m);
bool activation_matmul(backend_context * c,int id,void * y,const kunlun::CommonQ4Weight & w,const void * x,int k,int m);
struct ActivationGraphScope {
    backend_context * c;
#ifdef K200_DIAGNOSTIC_HOOKS
    kunlun::CommonQ4ActivationStatistics before[2]{};
    std::string phase;
#endif
    explicit ActivationGraphScope(backend_context * owner,ggml_cgraph * graph):c(owner) {
        K200_DIAG_SCOPE(activation_diag,"xpu.activation","plan","");
        auto & a=c->activation;
#ifdef K200_DIAGNOSTIC_HOOKS
        if(a.profile) {
            const char * p=kunlun::execution_option(kunlun::ExecutionOption::profile_phase);phase=p?p:"other";
            for(int id=0;id<2;++id)before[id]=c->common[id].activation_statistics();
        }
#endif
        if(!a.enabled)return;
        activation_clear(c);a.remaining.clear();
        ++a.graphs;
        for(int i=0;i<ggml_graph_n_nodes(graph);++i) {
            auto * t=ggml_graph_node(graph,i);
            if(activation_candidate(c,t))++a.remaining[t->src[1]];
        }
    }
    ~ActivationGraphScope(){
#ifdef K200_DIAGNOSTIC_HOOKS
        if(c->activation.profile)for(int id=0;id<2;++id) {
            auto after=c->common[id].activation_statistics();auto & total=c->activation.phase_quant[id][phase];
            total.prepare_calls+=after.prepare_calls-before[id].prepare_calls;
            total.quantized_chunks+=after.quantized_chunks-before[id].quantized_chunks;
            total.quant_kernel_launches+=after.quant_kernel_launches-before[id].quant_kernel_launches;
            total.prepared_matmuls+=after.prepared_matmuls-before[id].prepared_matmuls;
            total.quantization_ns+=after.quantization_ns-before[id].quantization_ns;
            total.preparation_ns+=after.preparation_ns-before[id].preparation_ns;
            total.hbm_activation_bytes=std::max(total.hbm_activation_bytes,after.hbm_activation_bytes);
        }
#endif
        K200_DIAG_SCOPE(activation_diag,"xpu.activation","graph_release","");
        if(c->activation.enabled){activation_clear(c);c->activation.remaining.clear();}
    }
};
struct ActivationMatmulScope {
    backend_context * c;const ggml_tensor * t;
    ActivationMatmulScope(backend_context * owner,ggml_tensor * node):c(owner),t(node){activation_begin(c,node);}
    ~ActivationMatmulScope(){activation_end(c,t);}
};
const char * glu_reason(const ggml_tensor *);
bool row_gate_pair(backend_context *,ggml_tensor *,ggml_tensor *,ggml_tensor *);
bool gate_up_enabled();
bool gate_up_tensor(backend_context *c,const ggml_tensor *t);
struct GateUpGraphScope {
    backend_context *c;
    std::map<const ggml_tensor*,ggml_tensor*> plan,glu_plan;
    int extra_skip=1;
    GateUpGraphScope(backend_context *owner,ggml_cgraph *graph):c(owner) {
        const bool enabled=gate_up_enabled();
        if(c->pair_diagnostics)c->pair_modes_seen|=enabled?2:1;
        if(!enabled)return;
        auto skip=[&](size_t reason){if(c->pair_diagnostics)++c->pair_skips[reason];};
        std::map<const ggml_tensor*,int> uses;
        for(int i=0;i<ggml_graph_n_nodes(graph);++i)for(auto *x:ggml_graph_node(graph,i)->src)if(x)++uses[x];
        for(int i=0;i+2<ggml_graph_n_nodes(graph);++i){
            auto *a=ggml_graph_node(graph,i),*b=ggml_graph_node(graph,i+1),*glu=ggml_graph_node(graph,i+2);
            if(a->op!=GGML_OP_MUL_MAT || b->op!=GGML_OP_MUL_MAT)continue;
            if(!gate_up_tensor(c,a) || !gate_up_tensor(c,b)){skip(0);continue;}
            if(a->src[1]!=b->src[1]){skip(1);continue;}
            if(uses[a]!=1 || uses[b]!=1){skip(2);continue;}
            if(glu->op!=GGML_OP_GLU || ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU ||
               !((glu->src[0]==a && glu->src[1]==b)||(glu->src[0]==b && glu->src[1]==a))){skip(3);continue;}
            if(!ggml_are_same_shape(a,b) || a->src[0]==b->src[0]){skip(4);continue;}
            plan.emplace(a,b);glu_plan.emplace(a,glu);++c->pair_candidates;
        }
        if(plan.empty())skip(5);
    }
    bool decline(size_t reason) {
        ++c->pair_fallbacks;
        if(c->pair_diagnostics && reason<9)++c->pair_reasons[reason];
        return false;
    }
    bool execute(ggml_tensor *a) {
        extra_skip=1;
        auto at=plan.find(a);if(at==plan.end())return false;
        K200_DIAG_SCOPE(pair_diag,"op.matmul","q4_pair",a->src[0]->name);
        auto *b=at->second,*x=a->src[1];int id=c->id,k=(int)x->ne[0];
        if(buffer_of(a->src[0])->type->split) {
            auto * glu=glu_plan[a];
            bool fuse=glu->type==GGML_TYPE_F32 && ggml_nrows(glu)==1 && !*glu_reason(glu);
            auto * out=buffer_of(glu);fuse=fuse && out && !out->type->split && out->type->id==c->id;
            bool ok=row_gate_pair(c,a,b,fuse?glu:nullptr);if(ok && fuse)extra_skip=2;return ok;
        }
        auto *wa=((tensor_parts*)a->src[0]->extra)->common_weight[id].get();
        auto *wb=((tensor_parts*)b->src[0]->extra)->common_weight[id].get();
        // Both tensors are adjacent and have no consumer before this pair completes.
        activation_write(c,a);activation_write(c,b);
        kunlun::CommonQ4ActivationLease local;
        kunlun::CommonQ4ActivationLease *lease=&local;
        uint64_t generation=0;
        auto &share=c->activation;
        if(share.enabled){
            activation_begin(c,a);if(!share.use)return decline(6);
            lease=&share.lease[id];generation=share.generation;
        }else{GGML_ASSERT(++c->pair_generation!=0);generation=c->pair_generation;}
        if(!lease->matches(id,k,1,kunlun::InputType::f32,generation)){
            if(!kunlun::common_q4_prepare(c->common[id],id,x->data,k,1,kunlun::InputType::f32,generation,*lease)){
                share.use=false;return decline(6);
            }
            if(share.enabled)++share.prepares[id];
        }
        kunlun::kv_max_invalidate(id,a->data,ggml_nbytes(a));kunlun::kv_max_invalidate(id,b->data,ggml_nbytes(b));
        if(!kunlun::common_q4_matmul_pair(c->common[id],id,a->data,b->data,*wa,*wb,*lease,generation)){
            share.use=false;
            return decline(c->pair_diagnostics?(size_t)kunlun::common_q4_pair_last_status(c->common[id]):0);
        }
        if(share.enabled){activation_end(c,a);activation_end(c,b);}
        common_paths[id][0]+=2;common_m[id][1]+=2;
        const char *phase=kunlun::execution_option(kunlun::ExecutionOption::profile_phase);common_phase[id][phase?phase:"other"][0]+=2;
        ++c->pair_calls;return true;
    }
};
void matmul(backend_context * ctx, ggml_tensor * dst);
bool row_gate_pair(backend_context * c,ggml_tensor * a,ggml_tensor * b,ggml_tensor * glu);
bool attention_enabled();
bool attention_matrix_candidate(const ggml_tensor *t);
const char * flash_parameters(const ggml_tensor *t,kunlun::Flash4Layout &p);
void flash_compute(backend_context *ctx,ggml_tensor *t);
const char * attention_parameters(const ggml_tensor *t,kunlun::Matmul4Layout &p);
const char * attention_parameters(const ggml_tensor *t,kunlun::Softmax4Layout &p);
const char * attention_parameters(const ggml_tensor *t,kunlun::Rope4Layout &p);
const char * attention_reason(const ggml_tensor *t);
void attention_compute(backend_context *ctx,ggml_tensor *t);
const char * glu_reason(const ggml_tensor *t);
void elementwise(backend_context * ctx, ggml_tensor * dst);
bool set_rows_layout_supported(const ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * idx);
void set_rows(backend_context * ctx, ggml_tensor * dst);
void get_rows_compute(backend_context *ctx,ggml_tensor *t);
bool single_m1_meta_op(const ggml_tensor * t);
const ggml_tensor * single_m1_root(const ggml_tensor * t);
bool single_m1_plain_f32(const ggml_tensor * t, int id);
void single_m1_destroy(backend_context * c);
bool v7_indices(const ggml_tensor * t, int start, int m);
bool v7_causal_mask(const ggml_tensor * mask, int pos, int m);
bool layer_pp_tail(backend_context * c, ggml_cgraph * graph, const ggml_tensor * wo, const ggml_tensor * res);
bool row_try_execute(backend_context * c, ggml_cgraph * graph);
bool single_m1_try_execute(backend_context * c, ggml_cgraph * graph);
bool single_pp_try_execute(backend_context * c, ggml_cgraph * graph, int & start_node_out);
bool supports_op(ggml_backend_dev_t, const ggml_tensor * t);

} // namespace kunlun_backend
