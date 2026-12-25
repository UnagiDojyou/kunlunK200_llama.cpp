#pragma once
#include "ggml-kunlun.h"
#include <kunlun/k200.h>

namespace ggml_kunlun {
struct BackendConfig {
    bool attention = true, attention_tg = false, flash = true, rope = true, swiglu = true, swiglu_pp = false;
    bool row_pipeline = true, row_chunks = true, row_overlap = true;
    bool tp = true, tp_group = true, tp_ffn = true, tp_attention = true;
    bool fast_m1 = true, fast_pp = true;
    static __attribute__((visibility("default"))) BackendConfig parse(ggml_kunlun_reader read);
};

struct Config {
    kunlun::WeightConfig weights = kunlun::default_weights();
    BackendConfig backend = BackendConfig::parse(kunlun::process_option);
};

// Test/bench override. Nested scopes restore their caller, even on load failure.
class __attribute__((visibility("default"))) ConfigScope {
    const Config frozen;
    kunlun::WeightScope weights;
    const Config * previous;
public:
    explicit ConfigScope(const Config & config);
    ~ConfigScope();
    ConfigScope(const ConfigScope &) = delete;
    ConfigScope & operator=(const ConfigScope &) = delete;
};
}
