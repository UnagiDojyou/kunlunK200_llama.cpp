# Kunlun single-PD PP/TG 安定性修正の llama.cpp レビュー

> 対象コミット SHA: `55094f13a74102596063c48b1f83045996e509a3`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-22。worktree `k200-pp1pd-1500-llama` にはソース変更がなく、ライブラリ 0.7.19 への要求と submodule pin を更新した。検証ログは `results/k200-pp1pd-pptg-20261222.Sh24yV/` に保存した。

## 変更

- `ggml/src/ggml-kunlun/CMakeLists.txt` の `find_package(KunlunK200)` を 0.7.19 に更新。
- `vendor/KunlunK200` をライブラリ 0.7.19 のコミットに更新。
- llama.cpp のソースコード・グラフマッチング・M1 decode 経路は変更なし。V7 既定、mixed Gate/Up 拒否、pos/kv 同期は 0.7.18 のまま。

## 検証結果

- 既定 V7 `verify.sh`: rc=0、single/layer NMSE 0.000230 / mean KL 0.000755。
- 既定 V7 `llama-bench` ub512: PP512 **1187.7**、TG128 **45.53**、PG512+128 **190.2** tok/s、HBM 6151 MB、最高 63 C。
- 既定 V7 `llama-perplexity` c512: 2 回とも PPL 4.4925。
- 既定 V7 の 2 チャンク prefill (p1024): 935.2 tok/s。101 トークン/batch64 の状態・KV ライフサイクル検証も PASS。
- PP/TG 20 回反復は完走したが、**50 回反復では TG 36/50**、**TG 単独 50 回では generation 41/50** で PD0 が `Kernel execution timed out` になった。
- 失敗後は soft reset 0 で復旧。最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 問題点

1. **高: ランダムタイムアウトは未解決**。llama.cpp 側の変更ではないが、ライブラリのバックオフ追加 5 カーネルでは TG のタイムアウトを防げなかった。M1 経路が使う `q4-q8-gemv-wave60`, `gu-swiglu-q8-wave60`, `m1-flash-attn-fused-h32`, `m1-sum-res-rms-mul-q8` など 11 カーネルにバックオフが未適用。PP 側の `pp-rms-quant` / `pp-flash-attn` / `pp-attn-out-quant` の直接 SM2LM も未適用。
2. **中: V7 scratch FA の適用条件**。`pos0==0` かつ `mc%64==0` かつ `mc<=512` のみ。`pos0>0` は非 FA 経路で速度が落ちる。PP W8/W4 の永続 FA シャドウは外部 KV 更新の世代管理が残る。
3. **中: 検証範囲**。短時間の PPL/verify/20 回ストレスは通るが、50 回ストレスで必ず再現するわけではなく、ランダム性がある。長時間の TG/PP ストレス回帰テストを CI 相当に組み込む必要がある。

詳細はライブラリ側 `docs/pp1pd-1500-pptg-stability-review.ja.md` を参照。
