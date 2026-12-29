#include "config.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "TP prefill: %s\n", message);
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    check(argc == 2, "expected a Llama 2 7B Q4_0 model");
    // Make the 14 MiB prefill allocation fail deterministically, independently
    // of how the driver places the preceding M=1 and generic Flash buffers.
    kunlun::DeviceConfig device;
    device.l3_limit = 12ULL << 20;
    device.trace = 2;
    check(kunlun::device_config(&device).l3_limit == device.l3_limit, "L3 limit not applied");
    ggml_kunlun::Config config;
    ggml_kunlun::ConfigScope scope(config);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {
        ggml_backend_dev_by_name("KUNLUN0"), ggml_backend_dev_by_name("KUNLUN1"), nullptr
    };
    check(devices[0] && devices[1], "missing device");
    float split[] = {1, 1};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.tensor_split = split;
    mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    check(model, "model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, cp);
    check(ctx, "context creation failed");
    auto * batch = llama_batch_ext_init(ctx);
    check(batch, "batch creation failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto decode = [&](llama_pos pos, int rows) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < rows; ++i) {
            llama_pos p = pos + i;
            int slot = llama_batch_ext_add_token(batch, 0, (p * 173 + 1) % vocab);
            check(slot == i && llama_batch_ext_set_pos(batch, slot, &p), "invalid token position");
        }
        check(llama_batch_ext_set_output_logits(batch, rows - 1, true), "output selection failed");
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
        auto * logits = llama_get_logits_ith(ctx, -1);
        check(logits, "missing logits");
        for (int i = 0; i < vocab; ++i) {
            check(std::isfinite(logits[i]), "non-finite logit");
        }
        return std::vector<float>(logits, logits + vocab);
    };

    // Compare every vocabulary entry with the first decode in this context.
    // Repeating only warm runs can hide a stale device state on the first token.
    std::vector<std::vector<float>> fresh;
    for (int pos = 0; pos <= 128; ++pos) {
        fresh.push_back(decode(pos, 1));
    }
    auto replay = [&](int count) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int pos = 0; pos < count; ++pos) {
            const auto result = decode(pos, 1);
            if (std::memcmp(result.data(), fresh[pos].data(), vocab * sizeof(float)) != 0) {
                std::fprintf(stderr, "TP decode after clear differs at position %d\n", pos);
                std::exit(1);
            }
        }
    };
    replay(5);
    replay(129);
    llama_memory_clear(llama_get_memory(ctx), true);
    decode(0, 128);
    replay(5);

    std::vector<std::vector<float>> reference;
    for (int pass = 0; pass < 2; ++pass) {
        size_t index = 0;
        for (int rows : {128, 256, 512}) {
            llama_memory_clear(llama_get_memory(ctx), true);
            for (int step = 0; step < 2; ++step) {
                auto result = step == 0 ? decode(0, rows) : decode(rows, 1);
                if (pass == 0) {
                    reference.push_back(result);
                } else if (std::memcmp(result.data(), reference[index].data(), vocab * sizeof(float)) != 0) {
                    std::fprintf(stderr, "TP prefill logits changed for %d rows, step %d\n", rows, step);
                    std::exit(1);
                }
                ++index;
            }
        }
        replay(129);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::puts("TP_PREFILL_PASS");
}
