#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef const char * (*ggml_kunlun_reader)(const char *);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_kunlun_reg(void);
#ifdef __cplusplus
}
#endif
