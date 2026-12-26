#pragma once
#include <kunlun/k200.h>
#include <cstdlib>

// Bench-only adapter. The library sees typed selectors, never environment keys.
inline const char * k200_experiment(kunlun::ExecutionOption key) {
    using E = kunlun::ExecutionOption;
    switch (key) {
        case E::get_rows: return std::getenv("K200_TEST_GET_ROWS");
        case E::get_rows_f32: return std::getenv("K200_TEST_GET_ROWS_F32");
        case E::prune_inactive_mixed: return std::getenv("K200_TEST_PRUNE_INACTIVE_MIXED");
        case E::q4_act_share: return std::getenv("K200_TEST_Q4_ACT_SHARE");
        case E::q4_gate_up_pair: return std::getenv("K200_TEST_Q4_GATE_UP_PAIR");
        case E::profile_phase: return std::getenv("K200_TEST_PROFILE_PHASE");
        case E::flash_decoding: return std::getenv("K200_TEST_FLASH_DECODING");
        case E::flash_decoding_chunks: return std::getenv("K200_TEST_FLASH_DECODING_CHUNKS");
        case E::flash_decoding_fixed_keys: return std::getenv("K200_TEST_FLASH_DECODING_FIXED_KEYS");
        case E::flash_decoding_work: return std::getenv("K200_TEST_FLASH_DECODING_WORK");
        case E::flash_kv: return std::getenv("K200_TEST_FLASH_KV");
        case E::flash_kv_max: return std::getenv("K200_TEST_FLASH_KV_MAX");
        case E::q6_k_sdnn: return std::getenv("K200_TEST_Q6_K_SDNN");
        default: return nullptr;
    }
}
