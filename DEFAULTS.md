# Kunlun K200 defaults (Step 1b)

Use the pinned KunlunK200 submodule and rebuild both components together. The K200 backend reads its process defaults once at registration. Set these before starting the application.

| Variable | Default | Values and scope |
|---|---|---|
| `GGML_KUNLUN_WEIGHT_PROFILE` | `v7` | `v7`, `ref`, `w8`, `gu` or `gud`. Frozen per model before size queries. |
| `GGML_KUNLUN_TRACE` | `0` | `0` for normal operation, `1` for placement and counters, `2` for detailed timings and diagnostics. |
| `GGML_KUNLUN_ATTENTION` | `1` | `0`, `1` or `tg` |
| `GGML_KUNLUN_FLASH` | `1` | `0` or `1` |
| `GGML_KUNLUN_ROPE` | `1` | `0` or `1` |
| `GGML_KUNLUN_SWIGLU` | `1` | `0`, `1` or `pp` |
| `KUNLUN_KERNEL_DIR` | relative to the loaded library | Optional kernel path read once by KunlunK200. |

## Split support

| Profile | Single (`none`) | Layer | Row | Tensor |
|---|---|---|---|---|
| `v7` | yes | yes | yes | yes |
| `ref` | yes | yes | yes | reject |
| `w8` | yes | yes | reject | reject |
| `gu`, `gud` | yes | reject | reject | reject |

Single uses one PD. Select `-dev KUNLUN0 -sm none` explicitly. For two PDs, use `-dev KUNLUN0/KUNLUN1 -ts 1/1` and the appropriate split. Tensor uses the validated 7B layout, grouped execution and global quantization. Unsupported profile/split combinations fail before weight transfer.

- `v7` uses Wave60 or Wave102 for matching shapes and the normal path elsewhere.
- `ref` uses Micro32Bank. Single omits the secondary W8 prefill copy to fit HBM.
- `w8` retains PP W8 for prefill and decode. After splitting, eligible K×N pairs are 4096×4096, 4096×11008 and 11008×4096. Other weights use the default path. At least one eligible projection is required.
- `gu` and `gud` require the fully offloaded 32-layer Llama 2 7B Q4_0 model with Q6_K output. Both apply W4 to gate and up projections in layers 2 through 28 inclusive. `gud` also includes down. Other weights use `v7`. The default rejects NMSE above 0.02 during upload. W8 fallback is disabled for both profiles.

Previous fine-grained environment switches have been retired. See the [migration ledger](examples/kunlun/env-vars.csv), [Japanese test guide](examples/kunlun/CONFIGURATION.ja.md) and [backend notes](ggml/src/ggml-kunlun/DEFAULTS.md).
