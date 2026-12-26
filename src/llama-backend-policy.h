#pragma once

#include "../ggml/src/ggml-backend-policy.h"
#include "llama.h"
#include <memory>

struct llama_model;
struct llama_model_loader;

// Bridge between model metadata and an optional device policy. Hooks have
// registry lifetime. The snapshot belongs to the model, scopes to the caller.
struct llama_backend_policy {
    using scope = std::unique_ptr<void, void (*)(void *)>;
    const ggml_execution_policy * hooks = nullptr;
    ggml_model_capabilities caps;
    std::shared_ptr<void> snapshot;
    bool cooperative = false;

    const char * prepare_group(const ggml_backend_dev_t * devices, size_t count);
    scope begin_load(const llama_model & model, llama_model_loader & loader);
    scope bind() const;
    const char * validate(llama_context_params & params) const;
    bool timing() const { return cooperative && hooks->trace() == 2; }
};
