# Kunlun K200 Runtime Defaults and Environment Variables (0.8.0)

This document is the canonical reference for the Kunlun K200 backend runtime environment-variable allowlist in `kunlunK200_llama.cpp`, matching the 7 `runtime` entries in [examples/kunlun/env-vars.csv](../../../examples/kunlun/env-vars.csv) one-to-one.

Backend defaults are read once at startup (device registration), and per-model weight profiles are frozen before the first buffer-size query. Set all variables before launching the application.

## Runtime Environment-Variable Allowlist (7 Variables)

| Variable | Default | Values and Scope | Single Reader |
|---|---|---|---|
| `GGML_KUNLUN_WEIGHT_PROFILE` | `v7` | `v7` / `ref` / `w8` / `gu` / `gud`. Frozen per model before size queries. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`Config::parse`) |
| `GGML_KUNLUN_TRACE` | `0` | `0`: normal operation; `1`: placement plan and W8 dispatch counters; `2`: resolved kernel load paths and detailed timings. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`Config::parse`) |
| `GGML_KUNLUN_ATTENTION` | `1` | `0` / `1` / `tg`. Controls resident Attention. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`BackendConfig::parse`) |
| `GGML_KUNLUN_FLASH` | `1` | `0` / `1`. Controls FlashAttention. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`BackendConfig::parse`) |
| `GGML_KUNLUN_ROPE` | `1` | `0` / `1`. Controls device RoPE. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`BackendConfig::parse`) |
| `GGML_KUNLUN_SWIGLU` | `1` | `0` / `1` / `pp`. Controls device SwiGLU. | `ggml/src/ggml-kunlun/ggml-kunlun.cpp` (`BackendConfig::parse`) |
| `KUNLUN_KERNEL_DIR` | `kunlunk200/kernels` relative to the shared library | Optional kernel directory override (read once by `KunlunK200` at initialization). | `vendor/KunlunK200/src/k200.cpp` (`device_config`) |

## Benchmark-Only Main-Thread Affinity (`LLAMA_BENCH_MAIN_CPU`)

`LLAMA_BENCH_MAIN_CPU` is an explicit opt-in setting strictly for `llama-bench` and is not part of normal inference backend configuration (migrated from the legacy `RUNTIME_DEFAULTS.md`).

- Unset, `off`, or `none` leaves affinity unchanged. A numeric CPU ID (e.g., `LLAMA_BENCH_MAIN_CPU=2` on the validated i7-8700 host) pins only the calling main thread without modifying worker threads, OS IRQ affinity, or CPU governors.
- See [BENCH_AFFINITY.md](../../../tools/llama-bench/BENCH_AFFINITY.md) for full details, the auto-discovery helper (`bench_affinity.py`), and the guarded runner.

## Separation of Build and Test Variables

- **Build variables**: `XRE` (default `/usr/local/xpu-4.33.0`), `XDNN`, `XTDK_DIR`, and optional `KUNLUN_PREBUILT_KERNELS` are used only during CMake configuration.
- **Test and benchmark variables**: All test controls are isolated under the `K200_TEST_*` prefix (e.g., `K200_TEST_LOG_DIR` for 80 °C thermal guard logs and the `THERMAL_ABORT` latch). Production code never reads `K200_TEST_*`.
- **Numerical comparison switches**: Fine-grained legacy environment variables have been removed. Numerical comparison tests use thread-local C++ `kunlun::OptionScope` exclusively.

For the full retirement ledger, ownership mapping, and test IDs, see [examples/kunlun/env-vars.csv](../../../examples/kunlun/env-vars.csv). For configuration structs and verification commands, see [examples/kunlun/CONFIGURATION.md](../../../examples/kunlun/CONFIGURATION.md).
