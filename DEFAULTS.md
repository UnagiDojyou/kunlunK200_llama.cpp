# Kunlun K200 defaults (0.8.0)

The canonical documents are [docs/backend/kunlun/DEFAULTS.md](docs/backend/kunlun/DEFAULTS.md) and [docs/backend/kunlun/README.md](docs/backend/kunlun/README.md).

Use the pinned `KunlunK200` 0.8.0 submodule (or an installed `KunlunK200 0.8.0` package) and rebuild both components together. The K200 backend reads its process defaults once at registration; set these before starting the application.

| Variable | Default | Values and scope |
|---|---|---|
| `GGML_KUNLUN_WEIGHT_PROFILE` | `v7` | `v7`, `ref`, `w8`, `gu` or `gud`. Frozen per model before size queries. |
| `GGML_KUNLUN_TRACE` | `0` | `0` for normal operation, `1` for placement and counters, `2` for kernel load paths and detailed timings. |
| `GGML_KUNLUN_ATTENTION` | `1` | `0`, `1` or `tg` |
| `GGML_KUNLUN_FLASH` | `1` | `0` or `1` |
| `GGML_KUNLUN_ROPE` | `1` | `0` or `1` |
| `GGML_KUNLUN_SWIGLU` | `1` | `0`, `1` or `pp` |
| `KUNLUN_KERNEL_DIR` | relative to the loaded library | Optional kernel path read once by `KunlunK200`. |

For `llama-bench` main-thread CPU pinning (`LLAMA_BENCH_MAIN_CPU`, opt-in benchmark setting only), see [docs/backend/kunlun/DEFAULTS.md](docs/backend/kunlun/DEFAULTS.md) and [tools/llama-bench/BENCH_AFFINITY.md](tools/llama-bench/BENCH_AFFINITY.md).

## Split support

| Profile | Single (`none`) | Layer | Row | Tensor |
|---|---|---|---|---|
| `v7` | yes | yes | yes | yes |
| `ref` | yes | yes | yes | reject |
| `w8` | yes | yes | reject | reject |
| `gu`, `gud` | yes | reject | reject | reject |

For full profile rules, `w8` split behavior, NMSE `0.02` contract, and validation scope, see [docs/backend/kunlun/README.md](docs/backend/kunlun/README.md), [examples/kunlun/env-vars.csv](examples/kunlun/env-vars.csv), and [examples/kunlun/CONFIGURATION.md](examples/kunlun/CONFIGURATION.md).
