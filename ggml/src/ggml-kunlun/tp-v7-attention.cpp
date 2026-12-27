#include "tp-internal.h"

namespace kunlun_backend {

// Llama 2 first chunk. Reject arbitrary position layouts and noncausal masks.
bool tp_v7_attn(TPGroupExecutor *g,ggml_cgraph **graphs,const ggml_backend_meta_node_descriptor *desc,size_t i,size_t n) {
    if(!g->v7pp || tp_serial() || !tp_attention_enabled() || i+18>=n)return false;
    auto *first=ggml_graph_node(graphs[0],i);
    const int m=first->ne[1];
    if(first->op!=GGML_OP_MUL_MAT || first->ne[0]!=2048 || (m!=512 && m!=256 && m!=128))return false;
    const kunlun::CommonQ4Weight *weights[2][3];
    ggml_tensor *out[2], *in[2], *kc[2], *vc[2];
    float scale[2];
    const kunlun::CommonQ4Weight *wo[2]{};
    auto identity=[&](ggml_tensor *idx){
        if(!idx || !ggml_is_contiguous(idx) || ggml_nelements(idx)!=m ||
            (idx->type!=GGML_TYPE_I32 && idx->type!=GGML_TYPE_I64))return false;
        alignas(8) unsigned char raw[4096];
        check(kunlun::copy(raw,idx->data,ggml_nbytes(idx),kunlun::CopyKind::device_to_host));
        for(int j=0;j<m;++j){
            int64_t v=0;
            std::memcpy(&v,raw+j*idx->nb[0],idx->nb[0]);
            if(v!=j)return false;
        }
        return true;
    };
    TPProfSlot prof_am(6);
    if(!g->drain())GGML_ABORT("TP attention drain failed");
    for(int d=0;d<2;d++){
        select(d);
        auto at=[&](int j){return ggml_graph_node(graphs[d],i+j);};
        for(int j=0;j<=18;j++){
            if(desc[i+j].logical->flags&GGML_TENSOR_FLAG_NO_FUSION)return false;
            if(j<18 && (desc[i+j].logical->flags&GGML_TENSOR_FLAG_OUTPUT))return false;
            if(j!=0 && j!=2 && j!=3 && j!=5 && j!=7 && j!=9 && j!=11 && j!=18 && !tp_metadata_op(at(j)))return false;
        }
        auto *q=at(0),*k=at(5),*v=at(3),*qr=at(2),*kr=at(7),*sk=at(9),*sv=at(11),*fa=at(18);
        if(qr->op!=GGML_OP_ROPE || kr->op!=GGML_OP_ROPE || sk->op!=GGML_OP_SET_ROWS || sv->op!=GGML_OP_SET_ROWS ||
           fa->op!=GGML_OP_FLASH_ATTN_EXT || !tp_attention_supported(fa) || !tp_attention_supported(qr) ||
           !tp_attention_supported(kr) || !ggml_is_contiguous(fa) || fa->type!=GGML_TYPE_F32 || ggml_nelements(fa)!=m*2048)return false;
        int j=0;
        for(auto *mm:{q,k,v}){
            if(!tp_q4_tensor(mm,d) || mm->ne[1]!=m || mm->ne[0]!=2048 || mm->src[1]!=q->src[1] ||
               mm->src[0]->ne[0]!=4096)return false;
            auto *w=((tensor_parts*)mm->src[0]->extra)->common_weight[d].get();
            if(!w->v7_wave60())return false;
            weights[d][j++]=w;
        }
        for(auto *r:{qr,kr}){
            float base,freq,ext;
            std::memcpy(&base,r->op_params+5,4);std::memcpy(&freq,r->op_params+6,4);std::memcpy(&ext,r->op_params+7,4);
            if(base!=10000.f || freq!=1.f || ext!=0.f || r->op_params[15] || r->src[2])return false;
        }
        if(qr->src[1]!=kr->src[1] || tp_m1_root(qr->src[0])!=q || tp_m1_root(kr->src[0])!=k ||
           tp_m1_root(sk->src[0])!=kr || tp_m1_root(sv->src[0])!=v || tp_m1_root(fa->src[0])!=qr)return false;
        for(auto *set:{sk,sv}){
            if(!ggml_is_contiguous(set) || set->ne[0]!=2048 || set->ne[1]<m || set->type!=GGML_TYPE_F16 ||
               set->data!=fa->src[set==sk?1:2]->data)return false;
        }
        if(!identity(qr->src[1]) || !identity(sk->src[1]) || (sk->src[1]!=sv->src[1] && !identity(sv->src[1])))return false;
        auto *mask=fa->src[3];
        if(!mask || mask->type!=GGML_TYPE_F16 || mask->ne[0]!=m || mask->ne[1]!=m ||
           !ggml_is_contiguous(mask) || ggml_nelements(mask)!=m*m)return false;
        std::vector<uint16_t> bits(m*m);
        check(kunlun::copy(bits.data(),mask->data,2*m*m,kunlun::CopyKind::device_to_host));
        for(int r=0;r<m;r++)for(int c=0;c<m;c++)if(bits[r*m+c]!=(c>r?0xfc00:0))return false;
        std::memcpy(scale+d,fa->op_params,4);
        if(i+20<n && tp_q4_tensor(at(20),d) && at(20)->src[0]->ne[0]==2048)
            wo[d]=((tensor_parts*)at(20)->src[0]->extra)->common_weight[d].get();
        out[d]=fa;in[d]=q->src[1];kc[d]=sk;vc[d]=sv;
    }
    for(int d=0;d<2;d++){
        g->pp[d].prepare(d);
        for(auto *obj:{kc[d],vc[d],out[d]})kunlun::kv_max_invalidate(d,obj->data,ggml_nbytes(obj));
        g->inputs[d]=nullptr;
    }
    TPProfSlot prof_arun(7);
    auto work=[&](int d){g->pp[d].attention(d,out[d]->data,in[d]->data,m,weights[d],kc[d]->data,vc[d]->data,scale[d],wo[d]);};
    g->pd1_worker.dispatch([&](){work(1);});
    work(0);
    g->pd1_worker.join_task();
    g->parallel_nodes+=19;
    return true;
}

} // namespace kunlun_backend
