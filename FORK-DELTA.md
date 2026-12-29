# llama.cpp / GGML Fork Delta

This document lists the core changes introduced for Kunlun K200 integration. The comparison range is from the upstream branch point `f3363593f457169cdfbdfe22ea399b1cc139ba18` to `d09db011b339d55908654663db06d8d9c32e7120` (immediately before core boundary restoration). Unrelated model additions, changes to other accelerators, and benchmark logs are out of scope.

## Boundary Design

Core queries an optional extension function `ggml_backend_execution_policy_v1` from each device's registry. When absent, default placement behavior is preserved. Process-wide hook registration has been removed. Core does not link against the vendor SDK and never selects execution paths by backend name or environment variables. Existing device vtables are unchanged. The extension is an internal C++ contract built from the same source tree; binary compatibility with earlier experimental hooks is not guaranteed.

| Location | Reason | Scope of Impact |
|---|---|---|
| `ggml/CMakeLists.txt`, `ggml/src/CMakeLists.txt`, `examples/CMakeLists.txt`, `tests/CMakeLists.txt`, `ggml/src/ggml-backend-reg.cpp` | Standard backend build toggle, static registration, dynamic loader candidate listing, and conditional registration of K200 tests | Registration files contain only `GGML_USE_KUNLUN`, public headers, registration functions, and dynamic loader candidate names. No device-name comparisons remain. Standard `-DGGML_KUNLUN=OFF` builds include neither the SDK nor K200-specific tests |
| `ggml/src/ggml-backend-policy.h` | Single-location definition of per-device capability query and borrowed metadata types | Active only when explicitly provided by a backend registry. Model metadata is valid only during the query |
| `ggml/include/ggml-backend.h`, `ggml/include/ggml.h`, `ggml/src/ggml-backend-impl.h` | Common interfaces for synchronized reduction, group/graph execution, child device support checks, output placement, and fusion opt-out | Meta backend and evaluation callbacks. Node descriptors are borrowed only during execution |
| `ggml/src/ggml-backend.cpp` | Only the scheduler manages the lifetimes of dependency waits, input copies, evaluation callbacks, and placement checks | Inactive input copy suppression runs only when permitted by the device. Releases temporary child graphs before splitting and disables fusion on observed targets |
| `ggml/src/ggml-backend-meta.cpp` | Owns child buffers, split metadata, provisional placement checks, graph UIDs, and execution order | Reuses scratch space for child capability queries; supports group execution and head output placement when hooks are present; records timing according to participating devices' diagnostic level |
| `src/llama-backend-policy.{h,cpp}`, `src/CMakeLists.txt` | Translates model and loader metadata into SDK-independent structures and manages hook lifetimes | Selected-device validation, per-model frozen snapshots, load/context scopes, and passing context constraints |
| `src/llama.cpp`, `src/llama-model.{h,cpp}` | Validates device groups before Meta creation for both explicit and automatic selection, and validates the model before size queries | Output replication in cooperative execution, embedding placement hints, exclusive placement checks, and extra reservation after primary buffer allocation and before upload. Returns a reason on rejection |
| `src/llama-graph.{h,cpp}`, `src/models/llama.cpp` | Reusable graph topology depends on input form | Switches between token-only and mixed inputs; verifies build-time configuration and input form before graph reuse; executes through the final KV write when cooperative execution has zero outputs |
| `src/llama-context.{h,cpp}` | `llama` owns graph placement/reuse, samplers, adapters, and input batches | Bulk placement for supported models with rebuild on failure, head output specification; rejects non-Meta ops, unsupported inputs, and state output in cooperative execution |
| `src/llama-kv-cache.cpp` | Sequence operations and batch splitting belong to the KV cache | Prevents unsupported copy/shift/div/state I/O in cooperative execution, and processes trailing batches smaller than the device's minimum prefill rows as single tokens |

The optional `primary_row_graph` capability in `ggml/src/ggml-backend-policy.h` lets `src/llama-model.cpp` keep activations and KV on the first device. Row buffer selection still uses the requested weight fractions. The default is disabled.

## Backend-Contained Responsibilities

- `ordered_pair` and `validate_group` in `ggml/src/ggml-kunlun/ggml-kunlun.cpp` verify registered device pointers and ordering, as well as TP, Attention, FFN, group, and `GLOBAL` quantization requirements. `tp-executor.cpp` uses the same functions during communication setup. No legacy environment variables have been reintroduced.
- `snapshot_model`, `validate_model`, and `validate_context` verify profile/split compatibility, validated model layer/head counts, all target tensors, full offload, uniform splitting, and KV/context limits. Data-dependent NMSE continues to be checked during upload.
- The diagnostic header resides at `ggml/src/ggml-kunlun/k200-diag.h`. Because hooks were removed from the six generic core files, per-CPU-node and generic-scheduler diagnostic events are no longer emitted; the header remains available to the backend and dedicated validation tools. `ggml/src/ggml-cpu/ggml-cpu.c` is identical to the `f336359` comparison point.

## Verification

- `python3 tests/kunlun/test-core-boundary.py`: static boundary check (distinguishes registry plumbing and standard model size strings from backend leakage).
- `python3 tests/kunlun/test-env.py`: verifies the environment-variable ledger, single ownership, test-variable isolation, and zero `GGML_KUNLUN_*` references in the library.
- On hardware, run the `k200-required` target (12 required CTests with `RESOURCE_LOCK` exclusion) and `tests/kunlun/test-{profiles,w8-paths,package,required}.py`. Verify `-DGGML_KUNLUN=OFF` in a separate build directory without SDK variables and confirm that `ctest -N` registers zero K200 tests.
