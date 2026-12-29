# K200 Configuration and Regression Testing (Step 2b)

Runtime settings, defaults, and split support are summarized in [DEFAULTS.md](../../DEFAULTS.md). No aliases for legacy variables are provided. Invalid profile names or trace levels are rejected before model loading.

## Freeze Points

1. Process defaults are read once during backend registration. On the first `device_config`, the library fixes the kernel path, memory limits, and supplied trace level.
2. The model saves its requested profile before the first size query. The same `Q4Plan`—built from canonical tensor names and post-split `K`, `N` dimensions—is shared across size queries, allocation, and upload. Model type, layer count, head count, weight names, shapes, placement, and capacity are validated before upload.
3. Context creation inherits the model's configuration, and feature toggles are frozen before graph construction. Execution uses the effective placement of handles whose upload succeeded.

`gu` corresponds to the legacy `gu_2_28` mode, and `gud` to `gud_2_28`. During W4 conversion, matrix-wide NMSE is computed from per-row errors. Values `<= 0.02` select W4; values above `0.02` return an error with a reason. Both profiles disallow W8 fallback by default. Only when explicitly enabled via the configuration struct is W8 space reserved at the size-query stage; if reservation fails, upload does not start, and handles that fail upload are never published.

## Hardware CTest

With `GGML_KUNLUN_TRACE=2`, sequenced TP transfers are timed at the graph level. Per-kernel timers would stall the host thread that submits the matching peer copy.

For a standard build, pass `-DGGML_KUNLUN=ON -DLLAMA_BUILD_TESTS=ON -DK200_MODEL=/path/to/llama2-7b-q4_0.gguf`. Without a K200 device, standard CTest treats exit code 77 as skipped; without a model, only model-dependent tests are skipped. For required hardware runs, add `-DK200_REQUIRE_DEVICE=ON` and run `cmake --build "$B" --target k200-required`. Set `XRE` for the XRE location and `K200_TEST_LOG_DIR` for thermal guard logs.

- Run `ctest --test-dir "$B" --show-only=json-v1 -L K200_REQUIRED` to inspect the 12 test invocations and labels. 1PD tests hold `k200_pd0` exclusively, and 2PD tests hold both `k200_pd0` and `k200_pd1`. Do not run concurrent CTest processes against the same PD.
- `tests/kunlun/required.py` validates test registration, command arguments, resource locks, and JUnit results. Any missing, disabled, skipped, or failed test fails the required target. Negative cases for standard builds can be reproduced without hardware via `python3 tests/kunlun/test-required.py "$B"`.
- The 1PD `kunlun-kv-restore` test switches between fast M=1 and standard multi-row KV writes under V7, verifying bit-exact logits across state restore and restart from position 0.
- The 2PD `kunlun-tp-prefill` test sets the L3 limit to 12 MiB within the test and switches across M=1 and 128/256/512-row prefill to verify logit reproducibility. After clearing the same context, it compares every logit against the first decode through position 128, including the switch between attention kernels. Position zero always uses the same split K200 kernels as a fresh graph. The fused decoder continues at position one using the per-cluster KV peaks written by those kernels. When TP fast prefill cannot allocate a contiguous 14 MiB L3 region, it allocates and reuses an equal-sized workspace in each PD's HBM.
- The FFN and Layer unit tests configure `Micro32Bank` directly to match the original scale/nibble checks. This serves as a standalone GGML component reference; Tensor split for `ref` models remains rejected as before. Default V7 effective paths are verified separately via full-model PP512/TG128 and quality tests.
- Examples reside in `examples/kunlun`, hardware validation and quality tools in `tools/kunlun-validation`, and CTest/regression scripts in `tests/kunlun`. Standalone library builds allow toggling `KUNLUN_BUILD_TESTS` and `KUNLUN_BUILD_BENCHMARKS` independently.

## Installed Package Path

Configure vendor SDK paths and point each variable to an unused directory. The system-library CTest setup uses the installed thermal guard.

```sh
cmake -S vendor/KunlunK200 -B "$LIB_B" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$LIB_B" -j8
cmake --install "$LIB_B"
cmake -S . -B "$SYS" -DCMAKE_BUILD_TYPE=Release -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DCMAKE_PREFIX_PATH="$PREFIX" -DLLAMA_BUILD_TESTS=ON -DK200_MODEL="$MODEL" -DK200_REQUIRE_DEVICE=ON
export GGML_KUNLUN_TRACE=2
unset KUNLUN_KERNEL_DIR
cmake --build "$SYS" --target k200-required
log="$SYS/Testing/Temporary/LastTest.log"
python3 tests/kunlun/test-package.py "$SYS" "$PREFIX" "$log"
cp "$log" "$OUT/installed.log"
cp -r "$PREFIX/lib/kunlunk200/kernels" "$ALTERNATE"
KUNLUN_KERNEL_DIR="$ALTERNATE" cmake --build "$SYS" --target k200-required
python3 tests/kunlun/test-package.py "$SYS" "$PREFIX" "$log" --override "$ALTERNATE"
cp "$log" "$OUT/override.log"
```

## Additional Tests

Let `B` be the in-tree build directory, `MODEL` the target GGUF, `PROMPT` the Step 0 free-generation prompt, and `OUT` the validation output directory. Run hardware tests sequentially using the same thermal log directory.

```sh
export K200_TEST_LOG_DIR="$OUT/thermal"
export KUNLUN_KERNEL_DIR="$B/kunlunk200/lib/kunlunk200/kernels"
guard=vendor/KunlunK200/tools/thermal-guard.py
python3 tests/kunlun/test-env.py
ctest --test-dir "$B" -R '^kunlun-config-host$' --output-on-failure
python3 "$guard" --name device --seconds 300 -- "$B/bin/kunlun-config-test" --device
python3 "$guard" --name capacity --seconds 300 -- "$B/bin/kunlun-config-test" --capacity "$MODEL"
python3 tests/kunlun/test-profiles.py --bench "$B/bin/llama-bench" --model "$MODEL" --output "$OUT"
python3 tests/kunlun/test-reload.py "$OUT/reload" --check-w8-decode --smoke "$B/bin/kunlun-llm-smoke" --model "$MODEL" --prompt "$PROMPT"
```

Host tests verify `gate`, `up`, and `down` on layers 1, 2, 28, and 29, as well as NMSE values just below, equal to, and just above `0.02`. Device tests upload Q4 blocks containing outliers without altering the threshold. Sequential reload tests compare standalone runs against both reload orders on the same PD. Phase tags are supplied by `K200_TEST_PROFILE_PHASE` inside test binaries and are not needed for normal operation.

## Supplemental Performance and Quality Checks

Save `GGML_KUNLUN_TRACE=1` logs for PP512/TG128 as `perf-w8-single.log` and `perf-w8-layer.log`, then pass their directory to `test-w8-paths.py` to check placement counts, non-target counts, fused single-PD PP, standard Layer PP, and M=1 call counts on both paths.

For Tensor split quality evaluation, feed each 512-token document as 512 rows (including the final real token) with a causal mask. Do not store or score the final output; compare the first 511 positions of each document against the CPU reference. Other splits use their standard row counts.

## Ledger

The first 8 columns of [env-vars.csv](env-vars.csv) preserve the original audit record; current status is tracked from the decision and current-category columns onward, together with the new name and single reader. The 260 v4 rows and subsequent additions are distinguished by their origin column. Each runtime variable has exactly one reader; the test column lists individual test executables. Paths starting with `L/` refer to the submodule. Build counts include CMake-derived and setup variables. [env-history.csv](env-history.csv) tracks historical references from Step 1a separately. Archived reports and historical experiment scripts are excluded from migration.

Test IDs denote: `ENV` (static check), `BUILD` (build), `HOST` (config and boundaries), `NEG` (rejection), `TRACE` (diagnostics), `TEST` (test inputs), and `MATRIX` (hardware speed/quality matrix). They do not imply exhaustive coverage of every test-variable value. The legacy `BASELINE` variable was fixed to the standard 16 and removed.

## Numerical Comparisons and Static Checks

Standard `llama-bench` does not inject test settings. Dedicated numerical-comparison binaries set values directly via `OptionScope::set` on thread-local `kunlun::OptionScope`. The ledger marks those original class-B rows as `cpp-test` and records their enumerator, implementation site, and test site without providing an environment-variable mapping. Callbacks accept only the diagnostic `K200_TEST_PROFILE_PHASE`. `test-env.py` scans both repositories and `tools/` to cross-check owning repositories, enumerators, test sites, and environment-variable readers. Standalone test inputs for TP transfer checks, accuracy comparisons, and Q4 measurements are checked only within their dedicated files.

In the device freeze-point test, after querying sizes and allocating under `gu`, another scope switches to `v7`, changes the environment variable to `v7`, and flips W8 fallback permission—verifying either upload-time rejection with no handle publication, or W8 fallback and handle/effective-placement stability after the scope exits.
