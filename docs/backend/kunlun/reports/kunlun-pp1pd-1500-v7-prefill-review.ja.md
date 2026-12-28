# Kunlun single-PD V7 prefill 高速化の llama.cpp レビュー

> 対象コミット SHA: `27477a240fce3d9c4122d9c2c102965916e1415e`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-22。worktree `k200-pp1pd-1500-llama` にはソース変更がなく、ライブラリ 0.7.20 への要求と submodule pin を更新した。検証ログは `results/k200-v7-fast-20261222.mbYdDs/` に保存した。

## 変更

- `ggml/src/ggml-kunlun/CMakeLists.txt` の `find_package(KunlunK200)` を 0.7.20 に更新。
- `vendor/KunlunK200` をライブラリ 0.7.20 のコミットに更新。
- llama.cpp 側のソース・グラフマッチング・M1 decode 経路は変更なし。

## 検証結果

- 既定 V7 `llama-bench` ub512: PP512 **1470.1**、TG128 **45.51**、PG **190.1** tok/s、HBM 6184 MB、最高 62 C。
- PP50 回: 完走、PP 1470.1 tok/s。PP/TG/PG 20 回: 完走、PP 1469.1 / TG 45.45 / PG 189.4 tok/s。
- 既定 V7 `verify.sh`: rc=0、single/layer NMSE 0.000230 / mean KL 0.000755。
- 既定 V7 `llama-perplexity` c512: 2 回とも 4.4925。teacher-forced logits は 0.7.19 と完全一致。
- p1024: 1085.7 tok/s。
- 101 トークン / batch64 の状態・KV ライフサイクル: PASS。
- PP W4/W8 opt-in の PPL c512: 4.6191。

## 問題点

1. **高: 既知のランダム TG タイムアウトは未解決**。0.7.19 の 50 回ストレスで TG 36/50、TG 単独 41/50 で PD0 カーネルタイムアウトが再現している。今回の変更は V7 prefill の dequant/K cache 経路だけで、M1/FFN カーネルの未適用バックオフは残っている。今回の検証は PP50/PG20 までで、50 回 TG ストレスは再実行していない。
2. **中: CDNN ストリーム必須化**。ストリーム作成失敗時に中断し、`KUNLUN_PP_CDNN_DQ=0`/`KC=0` でもストリームは作成・使用される。フォールバックがない。
3. **中: 混在レイアウトの同期境界**。V7 と PP W4/W8 が層単位で混在し、`use_fa=false` (`pos0>0`) の場合の K_hsd 共有の同期が暗黙的。既定 V7 と pure PP は確認したが、混在設定の長時間検証は未実施。
4. **中: 新カーネルの単体テストなし**。CDNN dequant、K_hsd 変換、`KUNLUN_PP_CDNN_WV` の境界値、DQ/KC 無効時のフォールバックは未網羅。
5. **残課題**: PP W4 opt-in の精度、W4 フォールバックのメモリ計画、tensor 名依存ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理。

詳細はライブラリ側 `docs/pp1pd-1500-v7-prefill-review.ja.md` を参照。
