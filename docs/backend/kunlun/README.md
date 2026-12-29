# Kunlun K200 Backend Specification, Profiles, and Validation Scope (0.8.0)

This document is the canonical specification for the Kunlun K200 (KL1) backend in `kunlunK200_llama.cpp`, covering the five weight profiles, `w8` split support, NMSE quality checks, and validation scope. See [DEFAULTS.md](DEFAULTS.md) for runtime environment variables and [FORK-DELTA.md](../../../FORK-DELTA.md) for core boundary differences.

## 1. Five-Profile Matrix (`GGML_KUNLUN_WEIGHT_PROFILE`)

The requested profile is frozen per model before the first buffer-size query, and the same decision is shared across size queries, handle creation, and weight upload. The outcome of upload-time quality checks (NMSE validation) is stored separately as the **effective placement**, which execution paths consult.

| Profile | Effective Placement for Target Weights | Non-Target Weights | Supported Models and Splits | Behavior on Unsupported Conditions (Unambiguous) |
|---|---|---|---|---|
| `v7` (default) | V7 (Wave60 / Wave102, including PP conversion) | Standard path | Single (`none`) / Layer / Row / Tensor | Unsupported shapes fall back to the standard path or CPU |
| `ref` | Common Q4 reference (`Micro32Bank`); omits auxiliary W8 PP copies on Single to fit in HBM | Standard path | Single (`none`) / Layer / Row | Tensor split fails with a **pre-load error** |
| `w8` | **Current PP W8 placement** (retains current effective paths for both PP and M=1) | Default path (`v7`) | Single (`none`) / Layer only (see §2) | Row / Tensor split or zero target weights fails with a **pre-load error**; unsupported weight shapes use the default path |
| `gu` | PP4 W4 (`gu_2_28`) for `ffn_gate` / `ffn_up` in `blk.2..28` | `v7` | **Validated 32-layer Llama 2 7B Q4_0 (Q6_K output, full offload), single PD (`-sm none`) or two PDs with equal Layer, Row or Tensor split** | Non-32-layer models, mismatched shapes, missing tensor names, or uneven splits fail with a **pre-load error** |
| `gud` | PP4 W4 (`gud_2_28`) for `ffn_gate` / `ffn_up` / `ffn_down` in `blk.2..28` | `v7` | Same as above | Same as above |

## 2. `w8` Profile Split Support and Effective Paths

`w8` targets weights whose post-split `K×N` shape is `4096×4096`, `4096×11008`, or `11008×4096`, and requires at least one matching target weight.

| Split Mode | Support | Post-Split W8 Targets (Llama 2 7B) | PP Effective Path | M=1 Effective Path | Behavior When Unsupported |
|---|---|---|---|---|---|
| Single (`-dev KUNLUN0 -sm none`) | Allowed | PD0: 224 (`> 0`) | Fused PP W8 (`fused_pp`) | PP W8 M=1 path (bypasses shared activation preparation) | — |
| Layer (`-dev KUNLUN0/KUNLUN1 -sm layer -ts 1/1`) | Allowed | PD0: 119 / PD1: 105 (total 224, `> 0`) | Standard PP W8 (`pp`) | PP W8 M=1 path | — |
| Row (`-sm row`) | Rejected | 0 (post-split shapes ineligible) | — | — | Pre-load error (`no supported weights after Row/Tensor split`) |
| Tensor (`-sm tensor`) | Rejected | 0 (post-split shapes ineligible) | — | — | Pre-load error (`no supported weights after Row/Tensor split`) |

Set `GGML_KUNLUN_TRACE=1` to inspect per-PD `KUNLUN Q4 plan` target counts and `KUNLUN W8 dispatch` counters (`pp` / `m1` / `fused_pp`).

## 3. `gu` / `gud` NMSE Quality Contract and Negative-Case Validation

Use `-dev KUNLUN0/KUNLUN1 -ts 1/1 -ngl 99` with `-sm layer`, `-sm tensor` or `-sm row`.
For the fused two-PD path use one sequence, F16 K/V, FlashAttention and a context of at most 1024.
Layer keeps complete projections. Tensor and Row use 5504-wide FFN shards, with a separate
Wave60 representation for operations outside the fused path. Row prepares the Down reduction
shards at first graph execution. The Row KV cache is assembled on demand for ordinary graphs
and state export. Prefill reuses converted non-target projections when HBM permits.
Trace level 1 reports 54/81 W4 projections for Layer and 108/162 for Tensor (gu/gud).
Row reports 108 at placement for both profiles. Its fused trace reports 27 Gate/Up pairs
per PD and 0 or 27 Down projections after reduction packing.
Build `llama-bench` and run `ctest --test-dir build -L K200_PP4 -V` for the six
guarded runs. Each uses five repetitions after warm-up. Model load and the
first weight conversion are outside the timed samples.

- **Pre-load structural checks**: Non-32-layer models, 32-layer models with mismatched shapes, missing tensor names, partial offload, or uneven splits are rejected with an explicit reason before any weight upload begins.
- **Upload-time data-dependent NMSE check (limit `0.02`)**:
  - `NMSE <= 0.02` (strictly below or equal): effective placement is **W4**.
  - `NMSE > 0.02` for an unsplit weight and `WeightConfig::allow_w8_fallback = true` was set before `Q4Plan` creation with W8 capacity reserved: effective placement falls back to **W8**.
  - Otherwise (the default `gu` / `gud` profiles have `allow_w8_fallback = false`): `upload()` returns an error with a reason (e.g., `exceeds limit 0.02, W8 fallback disabled`). **It never aborts (`std::abort()`) and never publishes an incomplete handle.**
- **Sequential reload isolation**: `pp_w8_neox_active` is stored as per-model state rather than PD-global state, so sequential `W8 -> release -> V7` and `V7 -> release -> W8` reloads on the same PD leave no RoPE mode contamination.

## 4. Three Build Paths and CTest Validation Scope

### Build Paths

1. **SDK-less CPU build (`-DGGML_KUNLUN=OFF`)**: Builds without XRE, XDNN, or XTDK. Zero K200 tests are registered in CTest; CPU tests and CPU inference run normally.
2. **Submodule build (`-DGGML_KUNLUN=ON`)**: Default path that builds and links `vendor/KunlunK200` (`KunlunK200 0.8.0`) together with `llama.cpp`.
3. **Installed package build (`-DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON`)**: Resolves an externally installed `libkunlunk200.so` and its kernels via `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)`. Uses the installed kernel directory when `KUNLUN_KERNEL_DIR` is unset, and honors an explicit `KUNLUN_KERNEL_DIR` override.

### Hardware Validation Scope and CTest

- **Validated environment and model**: x86_64 Ubuntu, Kunlun K200 with 2 PDs (PD0 / PD1), Llama 2 7B Q4_0 (Q6_K output, F16 KV, FlashAttention ON).
- **Required hardware CTest target (`k200-required`, 12 tests)**: Configured with `-DK200_REQUIRE_DEVICE=ON -DK200_MODEL=<GGUF>`, using `K200必須` / `K200_REQUIRED` / `1PD` / `2PD` labels and `RESOURCE_LOCK` (`k200_pd0` for 1PD; `k200_pd0;k200_pd1` for 2PD) to guarantee exclusive per-PD execution. Missing registrations, skipped tests, or missing models are treated as failures.
- **Host and static checks**: `tests/kunlun/test-core-boundary.py` (core boundary), `tests/kunlun/test-env.py` (env-var ledger and single ownership), `kunlun-config-host` (config parsing and freeze), `tests/kunlun/test-required.py` (fail-closed required gate), `tests/kunlun/test-profiles.py` (19 negative cases), `tests/kunlun/test-w8-paths.py` (W8 effective paths), and `tests/kunlun/test-package.py` (installed package, `.so`, and kernel path resolution).
- **Thermal safety guard**: All hardware tests run under `k200-thermal-guard` (`vendor/KunlunK200/tools/thermal-guard.py`), which creates `K200_TEST_LOG_DIR/THERMAL_ABORT` above 80 °C to abort and block subsequent runs.

## 5. Historical Reports

Pre-cleanup evaluations, reviews, and profiling reports are archived under `reports/`, with each file annotated at the top with its target commit SHA. Legacy environment variable names appearing in archived reports are historical records and do not apply to the current release.
