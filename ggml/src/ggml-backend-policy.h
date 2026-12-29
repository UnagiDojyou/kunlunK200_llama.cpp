#pragma once

#include "ggml-backend.h"

// Private, versioned registry extension. No change to the device vtable.
// Descriptors and callbacks borrow their inputs only for the duration of a call.
struct ggml_model_head_shape {
    uint32_t heads, kv_heads, key_width, value_width;
};

struct ggml_model_metadata {
    const char * architecture;
    const char * size_class;
    const char * file_type;
    uint32_t layers, width;
    uint32_t gpu_layers;
    size_t devices;
    bool single, row, tensor;
    const float * split;
    const void * params;
    ggml_model_head_shape (*heads)(const void *, int);
    void * loader;
    const ggml_tensor * (*weight)(void *, const char *);
};

struct ggml_execution_limits {
    uint32_t context, sequences, batch, microbatch;
    ggml_type key, value;
    bool offload_kv, embeddings;
};

struct ggml_model_capabilities {
    bool exclusive_placement = false;
    bool batch_placement = false;
    bool primary_row_graph = false;
    uint32_t prefill_multiple = 1;
};

// Optional extension, returned by ggml_backend_execution_policy_v1.
// Registration is per device. An unrelated backend never inherits a policy.
struct ggml_execution_policy {
    int (*trace)();
    bool (*skip_inactive_copy)(const ggml_tensor *);
    bool (*reuse_probes)(const ggml_backend_dev_t *, size_t);
    const char * (*validate_group)(const ggml_backend_dev_t *, size_t);
    const char * (*validate_context)(ggml_execution_limits &);
    bool (*prefer_embedding)(const ggml_tensor *);
    bool (*prune_mixed)();
    void * (*snapshot)(const ggml_model_metadata &, ggml_model_capabilities &);
    void (*release)(void *);
    void * (*bind)(const void *);
    void (*unbind)(void *);
    void * (*begin_load)(const void *);
    void (*reserve)(void *);
    void (*end_load)(void *);
};

inline const ggml_execution_policy * ggml_device_policy(ggml_backend_dev_t dev) {
    auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using query = const ggml_execution_policy * (*)();
    const auto get = reg ? (query) ggml_backend_reg_get_proc_address(reg, "ggml_backend_execution_policy_v1") : nullptr;
    return get ? get() : nullptr;
}

// Internal to ggml-base. A Meta device traces only its participating children.
bool ggml_meta_trace_enabled(ggml_backend_t backend);
