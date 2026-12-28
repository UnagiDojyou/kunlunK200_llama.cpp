#include "ggml-backend.h"
#include "llama.h"
#include "config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "KV restore: %s\n", message);
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    check(argc == 2, "expected a Llama 2 7B Q4_0 model");
    ggml_kunlun::Config config;
    config.backend.fast_m1 = true;
    ggml_kunlun::ConfigScope scope(config);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("KUNLUN0"), nullptr};
    check(devices[0], "missing KUNLUN0");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    check(model, "model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 512; // enable tracked fused writes on the generic path
    cp.n_batch = cp.n_ubatch = 128;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, cp);
    check(ctx, "context creation failed");
    auto * batch = llama_batch_ext_init(ctx);
    check(batch, "batch creation failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t matrices = 2 * llama_model_n_layer(model);
    llama_pos pos = 0;
    auto decode = [&](int count, llama_token first) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            int slot = llama_batch_ext_add_token(batch, 0, first + i);
            llama_pos p = pos + i;
            check(slot >= 0 && llama_batch_ext_set_pos(batch, slot, &p), "invalid token position");
        }
        check(llama_batch_ext_set_output_logits(batch, count - 1, true), "output selection failed");
        const auto before = kunlun::kv_max_statistics(0);
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
        auto * logits = llama_get_logits_ith(ctx, -1);
        check(logits, "missing logits");
        const auto after = kunlun::kv_max_statistics(0);
        std::printf("pos=%d rows=%d writers=%zu invalidations=%zu\n", pos, count,
                    after.writer_calls - before.writer_calls, after.invalidations - before.invalidations);
        if (count == 1) {
            check(after.writer_calls == before.writer_calls, "fast M=1 was bypassed");
            check(after.invalidations - before.invalidations >= matrices, "missing fast M=1 row marks");
        } else if (count == 2) {
            check(after.writer_calls - before.writer_calls >= matrices, "generic KV writer was bypassed");
        }
        pos += count;
        for (int i = 0; i < vocab; ++i) {
            check(std::isfinite(logits[i]), "non-finite logit");
        }
        return std::vector<float>(logits, logits + vocab);
    };

    // Two-token batches update KV without running the M=1 peak accumulator.
    decode(8, 1);
    decode(1, 17);
    decode(1, 18);
    decode(1, 18);
    for (int first = 19; first < 29; first += 2) {
        decode(2, first);
    }
    const llama_pos saved_pos = pos;
    std::vector<uint8_t> state(llama_state_get_size(ctx));
    const size_t saved = llama_state_get_data(ctx, state.data(), state.size());
    check(saved > 0 && saved <= state.size(), "save failed");
    auto expected = decode(1, 29);
    check(llama_state_set_data(ctx, state.data(), saved) == saved, "restore failed");
    pos = saved_pos;
    auto restored = decode(1, 29);
    check(std::memcmp(expected.data(), restored.data(), vocab * sizeof(float)) == 0, "KV logits mismatch");

    // Restart without zeroing device memory. The same sequence must reproduce
    // its second token even after an unrelated prefix has changed the peaks.
    auto restart = [&]() {
        llama_memory_clear(llama_get_memory(ctx), false);
        pos = 0;
        decode(1, 1);
        return decode(1, 2);
    };
    auto initial = restart();
    for (int token = 30; token < 38; ++token) {
        decode(1, token);
    }
    auto replay = restart();
    check(std::memcmp(initial.data(), replay.data(), vocab * sizeof(float)) == 0, "position-zero restart mismatch");

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::puts("KV_RESTORE_PASS");
}
