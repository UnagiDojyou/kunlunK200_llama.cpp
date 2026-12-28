# Kunlun single-PD PP4/V7 prefill 高速化の llama.cpp レビュー

> 対象コミット SHA: `f68cd9fffdbb8fa995ef0b912da33eeaafba004e`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-23。worktree `k200-pp1pd-1500-llama` に `results/pp-bit-1223/pp-llama.patch` を適用し、ライブラリ 0.7.22 への要求と submodule pin を更新した。検証ログは `results/k200-ppbit-20261223.F4nC4F/` に保存した。

## 変更

- `ggml/src/ggml-kunlun/single-m1-decode.inc` に以下の変更を適用。
  - 単一PD FFN の 3 射影を `kunlun::m1_1pd_ffn_ready()` でまとめて検証し、PP4 W4 FFN を M1 decode で受理。
  - QKV/WO は従来どおり V7 重みを要求。
  - `single_m1_cache_matches()` に `embd_t->op == GET_ROWS && nelements == 4096` の検証を追加 (Graph arena 再利用時の誤ヒット防止)。
- `ggml/src/ggml-kunlun/CMakeLists.txt` の要求を 0.7.22 に更新し、`vendor/KunlunK200` を更新。

## 検証結果

- 既定 V7 `llama-bench`: pp64 247.9、pp128 542.6、pp256 1002.3、pp384 1349.6、pp512 1670.0、pp1024 1200.8、TG128 45.40 tok/s。PG は既定 174.3、`KUNLUN_M1_FA_1024=1` で 189.4 tok/s。
- PP4 W4 `gud_2_28` (r=1): PP512 2231.2、TG128 46.4、PG 196.8 tok/s。M1 融合 decode が compile。
- 既定 V7 PPL c512: 4.4925。512+128 teacher-forced logits は `KUNLUN_M1_FA_1024=1` で開発者検証データと完全一致。
- `verify.sh`: rc=0。ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload PASS。
- 状態・KV ライフサイクル (M=64/37 prefill): PASS。
- TG 単独 50 回、PP/TG/PG 50 回 (`KUNLUN_M1_FA_1024=1`): タイムアウトなし。最高 64 C。

## 問題点

1. **中: `KUNLUN_M1_FA_1024` が opt-in**。未設定だと PG が 174.3 tok/s (設定時 189.4、0.7.21 は 189.9) に低下し、512 以降の logits も設定時と異なる。開発者の run-pp は 1 を設定するが、llama.cpp/lib の既定では無効。既定を 1 にするか、性能・検証条件を明確に文書化する必要がある。
2. **中: PP4 W4 の品質**。`gu_2_28` PPL 4.5461、`gud_2_28` 4.6246 (V7 4.4925)。M1 融合 PP4 decode と generic decode は NMSE 0.00425、greedy 1 トークン差で、bitwise 一致ではない。
3. **中: 64 トークンの初回不安定性**。開発者レポートの旧 V7 の既知問題を新コードは解消していない (64 トークンは旧経路)。
4. **中: 非同期/PP4 カーネルの検証範囲**。pair dequant、早い Q/WO prefetch、3 スロット循環、PP4 M1 融合の同期は複雑で単体テストがない。今回の stress と 512+128 一致で確認した範囲では問題ないが、混在レイアウトや長時間の保証は限定的。
5. **中: ホスト/カーネル同時更新**。PP4 の W4 メモリ配置と QKV1/Q6 パックはホストライブラリとカーネルの同時再ビルドが必要。0.7.22 でバージョンを分離した。
6. **既知の残課題**。CDNN ストリーム必須化、`/proc/xpu/dev*/sessions` 依存の `pp_same_queue`、V7/PP 混在時の K_hsd 同期境界、PP W4 フォールバックのメモリ計画、tensor 名依存ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理。

詳細はライブラリ側 `docs/pp1pd-1500-pp-bit-review.ja.md` を参照。
