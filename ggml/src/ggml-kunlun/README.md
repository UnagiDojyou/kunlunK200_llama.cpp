# ggml-kunlun Backend Implementation Notes

`ggml-kunlun` is the GGML backend adapter that connects the standalone C++ device library `KunlunK200::kunlunk200` (`0.8.0`) to `llama.cpp`. For user-facing documentation, the five-profile matrix, and the runtime environment-variable allowlist, see [docs/backend/kunlun/README.md](../../../docs/backend/kunlun/README.md) and [docs/backend/kunlun/DEFAULTS.md](../../../docs/backend/kunlun/DEFAULTS.md). For the core boundary contract, see [FORK-DELTA.md](../../../FORK-DELTA.md).

## Source Layout (Independent `.cpp` Translation Units)

- `ggml-kunlun.cpp` / `ggml-kunlun-internal.h` / `config.h`: device and buffer registration, one-time startup `Config::defaults()`, per-model pre-size-query freeze, and execution policy hook (`ggml_backend_execution_policy_v1`).
- `q4-activation-share.cpp` / `q4-gate-up-pair.cpp` / `attention.cpp`: common Q4 activation sharing, Gate/Up pairing, and single-PD resident Attention / FlashAttention.
- `llama7b-single-m1-decode.cpp` / `llama7b-single-pp-prefill.cpp`: validated Llama 2 7B single-PD fast paths (explicitly isolating 7B shape assumptions).
- `tp-executor.cpp` / `tp-internal.h` / `tp-q4.cpp` / `tp-pair.cpp` / `tp-attention.cpp` / `tp-v7-attention.cpp` / `tp-m1-decode.cpp` / `tp-profile.h`: 2-PD Tensor Split cooperative execution, communication, and decode.
- `k200-diag.h`: diagnostic macros restricted to the backend and dedicated profiling/validation tools (never included from core).

## Build and Implementation Constraints

- By default, `CMakeLists.txt` adds the `vendor/KunlunK200` submodule via `add_subdirectory`. When `-DKUNLUN_USE_SYSTEM_LIBRARY=ON` is set, it resolves `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)`. The adapter itself contains no vendor SDK headers or XPU kernel sources.
- Within this directory, only `ggml-kunlun.cpp` may call `getenv` (limited to the 6 backend allowlist variables). Reading `K200_TEST_*` or legacy environment variables is prohibited and enforced by `tests/kunlun/test-env.py`.
- Unit, integration, and hardware CTests live in `tests/kunlun/` (12 required tests under `k200-required`), and standalone validation utilities live in `tools/kunlun-validation/`.
