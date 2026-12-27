#include "ggml-backend.h"
#include <cstdio>

int main() {
    ggml_backend_load_all();
    auto * reg = ggml_backend_reg_by_name("KUNLUN");
    if (!reg) {
        return 1;
    }
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
        auto * dev = ggml_backend_reg_dev_get(reg, i);
        std::printf("%s %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }
}
