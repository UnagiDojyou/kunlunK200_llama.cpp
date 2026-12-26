#include "llama-backend-policy.h"
#include "llama-model.h"
#include "llama-model-loader.h"

const char * llama_backend_policy::prepare_group(const ggml_backend_dev_t * devices, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const auto * policy = ggml_device_policy(devices[i]);
        if (!policy || policy == hooks) {
            continue;
        }
        if (const auto * error = policy->validate_group(devices, count)) {
            return error;
        }
        if (hooks) {
            return "Tensor split has incompatible device policies";
        }
        hooks = policy;
    }
    cooperative = hooks != nullptr;
    return nullptr;
}

llama_backend_policy::scope llama_backend_policy::begin_load(const llama_model & model, llama_model_loader & loader) {
    if (!cooperative && !model.devices.empty() && model.n_gpu_layers() > 0) {
        hooks = ggml_device_policy(model.devices.front().dev);
    }
    if (!hooks) {
        return {nullptr, nullptr};
    }
    const auto & h = model.hparams;
    const auto type = loader.ftype_name();
    const ggml_model_metadata info = {
        llm_arch_name(model.arch), llm_type_name(model.type), type.c_str(),
        h.n_layer(), h.n_embd, model.n_gpu_layers(), model.devices.size(),
        model.split_mode() == LLAMA_SPLIT_MODE_NONE, model.split_mode() == LLAMA_SPLIT_MODE_ROW,
        cooperative, model.tensor_split(), &h,
        [](const void * ptr, int layer) -> ggml_model_head_shape {
            const auto & hp = *static_cast<const llama_hparams *>(ptr);
            return {hp.n_head(layer), hp.n_head_kv(layer), hp.n_embd_head_k(layer), hp.n_embd_head_v(layer)};
        },
        &loader,
        [](void * ptr, const char * name) -> const ggml_tensor * {
            return static_cast<llama_model_loader *>(ptr)->get_tensor_meta(name);
        },
    };
    snapshot.reset(hooks->snapshot(info, caps), hooks->release);
    return {hooks->begin_load(snapshot.get()), hooks->end_load};
}

llama_backend_policy::scope llama_backend_policy::bind() const {
    if (!snapshot) {
        return {nullptr, nullptr};
    }
    return {hooks->bind(snapshot.get()), hooks->unbind};
}

const char * llama_backend_policy::validate(llama_context_params & p) const {
    if (!cooperative) {
        return nullptr;
    }
    ggml_execution_limits limits = {p.n_ctx, p.n_seq_max, p.n_batch, p.n_ubatch,
                                    p.type_k, p.type_v, p.offload_kqv, p.embeddings};
    const char * error = hooks->validate_context(limits);
    if (!error) {
        p.n_ctx = limits.context;
    }
    return error;
}
