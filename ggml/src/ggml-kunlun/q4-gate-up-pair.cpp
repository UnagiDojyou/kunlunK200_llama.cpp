#include "ggml-kunlun-internal.h"

namespace kunlun_backend {

bool gate_up_enabled() {
    return common_enabled();
}
bool gate_up_tensor(backend_context *c,const ggml_tensor *t) {
    if(!activation_candidate(c,t) || t->type!=GGML_TYPE_F32 || t->view_src || t->src[1]->view_src ||
       !ggml_is_contiguous(t) || ggml_nrows(t)!=1 || t->src[0]->type!=GGML_TYPE_Q4_0)return false;
    auto *b=buffer_of(t),*w=buffer_of(t->src[0]);auto *parts=(tensor_parts*)t->src[0]->extra;
    if(w && w->type->split && b && !b->type->split && b->type->id==c->id && w->type->id==c->id && parts && parts->common && parts->rows[0]>0 && parts->rows[1]>0) {
        for(int id=0;id<2;++id) {
            if(!parts->common_weight[id])return false;auto a=parts->common_weight[id]->info();
            if(!((a.k==4096 && a.n==5504 && a.np==5632) || (a.k==2048 && a.n==2816 && a.np==2816)))return false;
        }
        return true;
    }
    if(!b || b->type->split || b->type->id!=c->id || !w || w->type->split || w->type->id!=c->id ||
       !parts || !parts->common_weight[c->id])return false;
    auto a=parts->common_weight[c->id]->info();
    return a.k==a.kp && a.n==a.np && ((a.k==4096 && a.n==11008) || (a.k==2048 && a.n==5632));
}

} // namespace kunlun_backend
