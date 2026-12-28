# Benchmark Main-Thread Affinity

CPU affinity pinning is an explicit opt-in feature for benchmarking and is never applied during normal inference. Existing `--cpu-mask` controls worker threads and serves a separate purpose.

## Explicit Pinning

```bash
LLAMA_BENCH_MAIN_CPU=2 GGML_KUNLUN_Q4_GATE_UP_PAIR=0 \
  ./llama-bench -m <GGUF> -p 512 -n 128 -r 3 \
  -t 6 -b 512 -ub 128 -ctk f16 -ctv f16 -fa on \
  -ngl 99 -sm none -dev KUNLUN0 -mg 0 -o json
```

In a separate process, toggle the compared option as needed. On the validated i7-8700 host, CPU 2 is used as the baseline, but CPU 2 is never hardcoded in the implementation. Leaving `LLAMA_BENCH_MAIN_CPU` unset, or setting it to `off` or `none`, disables pinning. The value `0` selects CPU 0 and does not disable pinning. On Linux, allowed CPUs below `CPU_SETSIZE` are supported, and an invalid explicit specification fails before timing begins.

Only the calling main thread is pinned, after worker creation and standard warmup (including full warmup of both modes in same-context paired comparisons). IRQ affinity, CPU governors, thread priorities, and system-wide OS settings are untouched. The original affinity mask is restored after timing; restoration restores the mask rather than guaranteeing return to the exact previous CPU. Existing workers are not modified, though newly created threads after pinning follow OS affinity inheritance rules.

## Topology / IRQ Inspection and `auto`

```bash
python3 tools/llama-bench/bench_affinity.py --main-cpu auto --inspect \
  --json-output <new-topology.json>
python3 tools/llama-bench/bench_affinity.py --main-cpu 2 -- \
  <llama-bench> <same-args>
```

The Python helper does not pin the launcher itself. It inspects the allowed CPU mask, online CPUs, package/core topology, SMT siblings, and effective XPU IRQ affinity, then passes the chosen CPU to the benchmark. In `auto` mode, it excludes entire physical cores handling XPU IRQs and selects the lowest CPU ID among representatives of the remaining allowed physical cores (excluding siblings even if the IRQ CPU lies outside the allowed mask). If IRQ or topology data is unavailable or no safe candidate exists, it reports the reason and falls back to unpinned execution. Explicit CPU choices warn on incomplete discovery or IRQ-core sharing while honoring any CPU in the allowed mask.

`/proc/interrupts` entries matching `klN_devN`, `Kunlun`, or `XPU` are identified. Requested IRQ masks are not equated with effective masks. Unrecognized driver names fall back to unpinned in `auto` mode, so inspect the recorded topology and specify a CPU explicitly when needed. Do not assume IRQ numbers or placement stay identical across reboots.

`BENCH_AFFINITY_*` logs the affinity mask and running CPU before pinning, after pinning, and after restoration, along with topology and IRQ layout outside the timed region. `bench_affinity.prepare(policy, environment)` can be integrated into existing runners. The guarded runner accepts `LLAMA_BENCH_MAIN_CPU_POLICY=2|auto|off`, writes `*-affinity.json` per process, and passes the same policy to both OFF and ON runs.

For standard performance runs, disable detailed Pair stats, SDK timers, and allocation traces. Keep CPU/PD/thermal guards active, and do not treat repetitions within the same process as independent samples.

## Benchmark-Only Diagnostics

- `K200_BENCH_SWITCH=GGML_KUNLUN_Q4_GATE_UP_PAIR`, `K200_BENCH_SEQUENCE=0110` (or `1001`), and `-r 4` run a same-context paired comparison after prewarming both modes. Use the dedicated per-trial records rather than mixed-mode JSON averages.
- `-p 0 -n 0 -pg 512,128` keeps KV after a real prefill and continues into token generation, which is a distinct workload from independent `-p 512 -n 128`.
- `LLAMA_BENCH_SPLIT_TIMING=1` adds a host clock between PP and TG to record split timings during continuous runs. Keep it OFF for standard independent runs, and do not double-count total and split breakdowns.

## Reuse and Installation

`bench-main-affinity.h` is an SDK-independent RAII helper for benchmarks. In standalone GEMV/GEMM benchmarks, call `bench_main_affinity scope; scope.apply_from_env();` after worker creation and warmup, and `scope.restore();` after timing, checking the return values. Do not embed this helper into the inference backend.

When `LLAMA_TOOLS_INSTALL` is enabled, installation places `llama-bench-affinity` in `bin/`, the header in `include/llama-bench/`, and this guide in `share/doc/llama-bench/`. Python is required only for the `auto`/discovery launcher, not for direct numeric pinning. In private builds, the helper can also be used directly from the source tree. Verify with a staging install prefix rather than overwriting an existing install.

### Reusing the Guarded Runner

Call `kunlun_guarded_runner.configure(workspace, results, source_roots, check_users=...)` first, then execute via `run(name, command, environment, seconds)`. It requires the existing 80 °C thermal guard and other-user checker, verifies pre/in-flight state, `errinfo`/`errtask`, and persistent latch on both PDs, and refuses to overwrite existing run-name logs. On anomaly, it saves the latch, state, binary, image, and diffs before stopping. Roots and output directories are configured explicitly without hardcoding CPU/IRQ numbers or usernames.

Add this directory (from source) or `share/llama-bench` (after install) to Python's import path. Pass `environment['LLAMA_BENCH_MAIN_CPU_POLICY']='2'` (etc.) for normal benchmarks, pass the helper-enabled binary directly without prepending `taskset` or wrappers to `argv`, and point `source_roots` to the actual worktree whose diffs should be recorded. Do not mutate `configure()` concurrently within the same process.

## Verification Tests

Run `python3 -m unittest discover -s tools/llama-bench/tests -p "test_*.py" -v` for fail-closed policy and guard unit tests. On Linux, build and run `c++ -std=c++17 tools/llama-bench/tests/test-main-affinity.cpp -pthread -o <test>` to verify worker immutability and affinity restoration without launching any GPU kernels.

## Gate/Up Auto Reference

Gate/Up Pair runs automatically on supported graphs when unset or set to `auto` (same as `1`), falls back to legacy GEMV on `0`, and rejects empty or invalid values. CPU affinity remains an explicit benchmark-only opt-in and is never auto-pinned during normal inference. See `results/gate-up-auto-20261103/final-state.json` for the Auto baseline identifiers.
