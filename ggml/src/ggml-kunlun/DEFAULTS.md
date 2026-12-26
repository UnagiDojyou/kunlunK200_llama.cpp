# K200 backend configuration

The [runtime table and split matrix](../../../DEFAULTS.md) apply to this backend. Historical experiment notes from earlier revisions may refer to retired switches.

`Config::defaults()` reads the six backend keys once. Device initialization passes the trace level to KunlunK200. `ConfigScope` injects a copy for a test or benchmark. The model owns a snapshot used for size queries, allocation, transfer and context initialization. Execution uses the uploaded layout. PP W8 M=1 projections bypass shared activation preparation because the W8 kernel quantizes its input directly.

Use trace level 1 to compare `KUNLUN Q4 plan` counts with `KUNLUN W8 dispatch` counters per PD. `pp` and `m1` count ordinary projection calls, while `fused_pp` counts fused graph executions. A fused prefill can also leave a few M=1 projections for the ordinary executor. Level 2 adds instrumentation and may affect timing.

Only dedicated numerical comparisons set C++ options inside a thread-local scope. The standard llama-bench tool installs no scope. Production kernels and backend code never read the test namespace. See [configuration tests](../../../examples/kunlun/CONFIGURATION.ja.md).
