# Kunlun K200 ランタイム既定値と環境変数（0.8.0）

本ドキュメントは `kunlunK200_llama.cpp` における Kunlun K200 バックエンドのランタイム環境変数 allowlist の正本であり、[環境変数台帳](../../../examples/kunlun/env-vars.csv)（`現行区分=runtime` 7 件）と 1 対 1 で一致する。

バックエンド設定は起動時（デバイス登録時）に 1 回だけ読み取られ、モデルごとの重みプロファイルは最初のサイズ照会前に固定（freeze）される。すべての変数はアプリ起動前に設定すること。

## ランタイム環境変数 allowlist（全 7 変数）

| 変数名 | 既定値 | 設定値と適用範囲 | 唯一の読取元 |
|---|---|---|---|
| `GGML_KUNLUN_WEIGHT_PROFILE` | `v7` | `v7` / `ref` / `w8` / `gu` / `gud`。モデル単位で最初のサイズ照会前に固定。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`Config::parse`） |
| `GGML_KUNLUN_TRACE` | `0` | `0`: 通常運用、`1`: 配置計画・W8 ディスパッチ集計、`2`: カーネルロード実パス・詳細計時。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`Config::parse`） |
| `GGML_KUNLUN_ATTENTION` | `1` | `0` / `1` / `tg`。レジデント Attention の制御。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`BackendConfig::parse`） |
| `GGML_KUNLUN_FLASH` | `1` | `0` / `1`。FlashAttention の制御。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`BackendConfig::parse`） |
| `GGML_KUNLUN_ROPE` | `1` | `0` / `1`。デバイス RoPE の制御。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`BackendConfig::parse`） |
| `GGML_KUNLUN_SWIGLU` | `1` | `0` / `1` / `pp`。デバイス SwiGLU の制御。 | `ggml/src/ggml-kunlun/ggml-kunlun.cpp`（`BackendConfig::parse`） |
| `KUNLUN_KERNEL_DIR` | 共有ライブラリ基準 `kunlunk200/kernels` | 任意のカーネルディレクトリ上書き（`KunlunK200` ライブラリが初期化時に 1 回だけ読取）。 | `vendor/KunlunK200/src/k200.cpp`（`device_config`） |

## ベンチマーク専用のメインスレッド Affinity（`LLAMA_BENCH_MAIN_CPU`）

`LLAMA_BENCH_MAIN_CPU` は `llama-bench` 専用の明示的オプトイン変数であり、通常の推論バックエンド設定には含まれない（旧 `RUNTIME_DEFAULTS.md` から移行）。

- 未設定 / `off` / `none` で無固定。数値指定（例: 検証済み i7-8700 ホストでの `LLAMA_BENCH_MAIN_CPU=2`）は呼び出し元メインスレッドのみを固定し、ワーカースレッドや OS の IRQ / CPU ガバナ設定は変更しない。
- 詳細仕様・自動探索ヘルパー（`bench_affinity.py`）および安全ガード付きランナーについては [BENCH_AFFINITY.ja.md](../../../tools/llama-bench/BENCH_AFFINITY.ja.md) を参照。

## ビルド・テスト変数の分離方針

- **ビルド変数**: `XRE`（既定 `/usr/local/xpu-4.33.0`）、`XDNN`、`XTDK_DIR`、および任意の `KUNLUN_PREBUILT_KERNELS` は CMake 構成時のみ使用する。
- **テスト・ベンチマーク変数**: すべて `K200_TEST_*` プレフィックスに隔離されている（例: 80 °C 温度ガードのログ出力・`THERMAL_ABORT` ラッチ保存先である `K200_TEST_LOG_DIR`）。本番コードは `K200_TEST_*` を一切読み取らない。
- **数値比較用スイッチ**: 細粒度の旧環境変数は一括廃止された。数値比較試験はスレッドローカルな C++ `kunlun::OptionScope` のみを使用する。

全変数の廃止履歴・移行対応・単一所有権の台帳は [examples/kunlun/env-vars.csv](../../../examples/kunlun/env-vars.csv)、設定構造体と試験手順は [examples/kunlun/CONFIGURATION.ja.md](../../../examples/kunlun/CONFIGURATION.ja.md) を参照。
