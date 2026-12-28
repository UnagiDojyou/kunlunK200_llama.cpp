# Kunlun 2PD Tensor Split V7 高速化の llama.cpp レビュー

> 対象コミット SHA: `3d52a47aac21aa71b73da0b69a46227aad2b372b`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-24。worktree `results/tp-v7-opt/llama` の 2PD TP 変更を `master` に統合し、追加修正を **0.7.24** として適用した。検証ログは `results/k200-tp-default-20261224.pR1i5n/` (0.7.24) と `results/k200-tp-verify-20261224.T4UydV/` (0.7.23) に保存した。

## 変更

- `tp-m1-decode.inc` に 2PD M=1 decode の最適化、`tp-executor.inc` に TP prefill/collective、`tp-v7-attention.inc` に TP V7 attention を追加。
- `ggml-backend.h` / `ggml-backend-meta.cpp` に TP メタデータ対応、`ggml-kunlun.cpp` に TP グラフ選択を追加。
- **0.7.24 修正**: 未設定の `KUNLUN_TP_DUPLEX`, `KUNLUN_TP_LOOKAHEAD`, `KUNLUN_TP_FA`, `KUNLUN_TP_RMS`, `KUNLUN_TP_W60`, `KUNLUN_TP_PP`, `KUNLUN_TP_HYBRID` を既定 ON にし、明示 `0` で無効化。`KUNLUN_TP_PP`・`tp_v7_opt` の判定を `kunlun_default_on` 相当に変更。DEFAULTS を更新。
- llama.cpp の CMake 要求を 0.7.24 に更新し、submodule pin を更新。

## 検証結果

- 2PD Tensor Split (`-dev KUNLUN0/KUNLUN1 -sm tensor`)、TP 環境変数なしの既定:
  - r=50: PP512 **3020.4** / TG128 **79.29** / PG512+128 **305.8** tok/s。最高 68 C、タイムアウトなし。
  - r=20: PP3021.2 / TG79.3 / PG305.8。r=1: PP3030.2 / TG79.76 / PG308.3 (0.7.23 明示 fast の値)。
- 単一PD 既定: PP512 1675.5 / TG45.05 / PG173.8 (r=1)。
- `verify.sh` は TP フラグ未設定の既定で rc=0 (single/layer/row)。ライブラリ標準検証 30/30 PASS、q4-defaults / common-q4-bench / q6-reupload PASS。
- 512 トークン teacher-forced logits は開発者の `tp512.bin` と一致する実行がある一方、同一設定の再実行で差が出る場合がある。
- `/tmp/ppl_test.txt` が存在しないため PPL は再実行していない。

## 問題点

1. **解決済み: TP 環境変数未設定の 2PD ハング**。7 個のスイッチを既定 ON にし、未設定の 2PD が generation を含めて完走するようにした。明示 `0` の旧経路組み合わせは未再検証。
2. **解決済み: TP フラグの文書化不足**。DEFAULTS に既定 ON / 明示 0 を記載。
3. **高: TP 出力の非決定性**。明示 fast でも再実行で logits が変化した (4 回中 1 回、2 行、max_abs 0.368、top1 512/512)。既定では 5 回中 2 回が基準値と一致し、他は 43〜340 行が変化、top1 は最大 9 トークン低下。TP の並行処理・P2P 同期・ワーカーの競合調査が必要。既定化とは独立した問題。
4. **中: V7 との数値差**。N=128 で PPL +1.0%、top1 125/128、N=512 で top1 501/512、KL 0.0041。bitwise 一致ではない。
5. **中: テスト不足と検証ハーネス**。新しい TP カーネル/経路の単体テストがなく、tensor mode のカスタム `smoke.cpp`/`smk` は結果ディレクトリにある。リポジトリの `examples/kunlun/llm-smoke` に tensor mode がない。HBM 使用量も未測定。
6. **中: コード規模と環境依存**。多数の環境変数で経路が切り替わり、初回 init 時に読む値もある。互換性のためホスト/カーネル/llama.cpp の同時再ビルドが必要。
7. **既知の残課題**。CDNN ストリーム必須化、V7/PP 混在時の K_hsd 同期境界、PP4 W4 の品質とフォールバックのメモリ計画、64 トークンの初回不安定性、`/proc/xpu` 依存の `pp_same_queue`。
