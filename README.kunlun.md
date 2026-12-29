# Kunlun K200 fork

Repository: [UnagiDojyou/kunlunK200_llama.cpp](https://github.com/UnagiDojyou/kunlunK200_llama.cpp).

This fork adds the Kunlun K200 (KL1) GGML backend. The independent userspace device library is pinned as the Git submodule [`vendor/KunlunK200`](vendor/KunlunK200) (`KunlunK200` 0.8.0, pinned SHA `77aa30ed633dc3082981e7d8d01dd66ec62431ca`, repository `UnagiDojyou/kunlunK200_lib`). The kernel driver belongs to the separate `UnagiDojyou/kunlunK200_Driver` repository.

## Build paths

1. **Submodule build (`-DGGML_KUNLUN=ON`; default library source when Kunlun is enabled, while `GGML_KUNLUN` itself defaults to `OFF`)**

```bash
git submodule update --init --recursive
export XRE=/path/to/xpu-4.33.0
export XDNN=/path/to/xdnn
export XTDK_DIR=/path/to/xtdk-llvm15-ubuntu1604_x86_64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_KUNLUN=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON \
  -DK200_REQUIRE_DEVICE=ON -DK200_MODEL=/path/to/llama2-7b-q4_0.gguf
cmake --build build -j4
```

2. **Installed package build (`-DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON`)**

Install `KunlunK200` 0.8.0 into a prefix first, then configure with `-DKUNLUN_USE_SYSTEM_LIBRARY=ON -DCMAKE_PREFIX_PATH=/path/to/prefix`. CMake resolves `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)` without requiring the submodule or `XTDK_DIR` at adapter build time.

3. **CPU-only build without SDK (`-DGGML_KUNLUN=OFF`)**

Configures and builds without `XRE`, `XDNN`, or `XTDK_DIR`; no K200 targets or CTest jobs are registered.

## Weight profiles and runtime defaults

The backend exposes a single weight-profile selector (`GGML_KUNLUN_WEIGHT_PROFILE=v7|ref|w8|gu|gud`, default `v7`), `GGML_KUNLUN_TRACE=0|1|2`, four backend feature toggles (`GGML_KUNLUN_ATTENTION`, `GGML_KUNLUN_FLASH`, `GGML_KUNLUN_ROPE`, `GGML_KUNLUN_SWIGLU`), and the library's `KUNLUN_KERNEL_DIR` override.

- Single PD: `-dev KUNLUN0 -sm none -ngl 99`
- Layer / Row / Tensor Split (2 PD): `-dev KUNLUN0/KUNLUN1 -sm layer|row|tensor -ts 1/1 -ngl 99`

## Documentation

- [docs/backend/kunlun/README.md](docs/backend/kunlun/README.md): five-profile matrix, `w8` split support, NMSE `0.02` specification, and hardware validation scope.
- [docs/backend/kunlun/DEFAULTS.md](docs/backend/kunlun/DEFAULTS.md) (and [DEFAULTS.md](DEFAULTS.md)): runtime allowlist (1-to-1 with [examples/kunlun/env-vars.csv](examples/kunlun/env-vars.csv)) and `LLAMA_BENCH_MAIN_CPU`.
- [FORK-DELTA.md](FORK-DELTA.md): minimal core boundary differences against upstream `llama.cpp` / GGML.
- [ggml/src/ggml-kunlun/README.md](ggml/src/ggml-kunlun/README.md): concise implementer guide for the backend source directory.
- [examples/kunlun/CONFIGURATION.md](examples/kunlun/CONFIGURATION.md): configuration structs, test injection, and verification commands.
- `docs/backend/kunlun/reports/`: archived historical reports (each annotated with its target commit SHA).
