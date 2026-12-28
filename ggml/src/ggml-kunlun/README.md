# ggml-kunlun バックエンド実装メモ

`ggml-kunlun` は独立 C++ デバイスライブラリ `KunlunK200::kunlunk200`（`0.8.0`）を GGML バックエンドとして接続するアダプタ層である。利用者向けガイド・5 プロファイル仕様・環境変数 allowlist は [docs/backend/kunlun/README.md](../../../docs/backend/kunlun/README.md) と [docs/backend/kunlun/DEFAULTS.md](../../../docs/backend/kunlun/DEFAULTS.md)、コア境界契約は [FORK-DELTA.md](../../../FORK-DELTA.md) を参照。

## ソース構成（独立 `.cpp` 翻訳単位）

- `ggml-kunlun.cpp` / `ggml-kunlun-internal.h` / `config.h`: デバイス・バッファ登録、起動時 1 回読取の `Config::defaults()`、モデルごとのサイズ照会前 freeze、実行ポリシーフック（`ggml_backend_execution_policy_v1`）。
- `q4-activation-share.cpp` / `q4-gate-up-pair.cpp` / `attention.cpp`: 共通 Q4 活性化共有、Gate/Up ペア、単一 PD レジデント Attention / FlashAttention。
- `llama7b-single-m1-decode.cpp` / `llama7b-single-pp-prefill.cpp`: 検証済み Llama 2 7B 単一 PD ファストパス（7B 形状前提を明示隔離）。
- `tp-executor.cpp` / `tp-internal.h` / `tp-q4.cpp` / `tp-pair.cpp` / `tp-attention.cpp` / `tp-v7-attention.cpp` / `tp-m1-decode.cpp` / `tp-profile.h`: 2 PD Tensor Split 協調実行・通信・デコード。
- `k200-diag.h`: バックエンドおよび専用計測ツール限定の診断マクロ（コア側からは include しない）。

## ビルドと実装制約

- `CMakeLists.txt` は既定で `vendor/KunlunK200` サブモジュールを `add_subdirectory` し、`-DKUNLUN_USE_SYSTEM_LIBRARY=ON` 時は `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)` を使用する。アダプタ内にベンダー SDK ヘッダーや XPU カーネルソースは持たない。
- 本ディレクトリ内で `getenv` を呼べるのは `ggml-kunlun.cpp`（allowlist 6 変数）のみ。テスト用 `K200_TEST_*` や旧環境変数の読取は禁止（`tests/kunlun/test-env.py` で強制）。
- 単体・結合・実機 CTest は `tests/kunlun/`（必須 12 件、`k200-required`）、検証ツールは `tools/kunlun-validation/` に配置する。
