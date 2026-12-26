#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
// Installed at backend registration. No SDK dependency in the core.
typedef const char * (*ggml_kunlun_reader)(const char *);
struct ggml_kunlun_policy {
    bool v7, pp4, pp8;
};
struct ggml_kunlun_hooks {
    int (*trace)(void);
    bool (*prune_mixed)(void);
    void * (*snapshot)(bool single, struct ggml_kunlun_policy *);
    void (*release)(void *);
    void * (*bind)(const void *);
    void (*unbind)(void *);
    void * (*begin_load)(const void *);
    void (*reserve)(void *);
    void (*end_load)(void *);
};
GGML_API void ggml_kunlun_set_hooks(const struct ggml_kunlun_hooks * hooks);
GGML_API const struct ggml_kunlun_hooks * ggml_kunlun_get_hooks(void);
GGML_API int ggml_kunlun_trace(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_kunlun_reg(void);
#ifdef __cplusplus
}
#endif
