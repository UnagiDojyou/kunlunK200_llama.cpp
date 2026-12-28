# Kunlun single-PD prefill W8 融合経路の統合レビュー

> 対象コミット SHA: `d81f53f38d66dcf1f91984d7bb887fd40e086fdf`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-20。worktree `k200-pp1pd-1500-llama` の未コミット差分 (`574332e` 基点) を確認し、`master` に統合した。`vendor/KunlunK200` はライブラリ側 `main` の統合コミットに更新した。検証ログは `results/k200-pp1pd-1500-verify-20261220.tGWu0a/` に保存した。

> 2026-12-20 追記: 項目 5 のグラフマッチング前提と未検証条件に対して、32 層完全グラフ限定、attn-only 出力消費検証、状態/KV ライフサイクル検証を追加した。詳細は `docs/backend/kunlun-pp1pd-1500-fix-report.ja.md`。プラン再コンパイルと PP W8 レイアウト波及は残課題。

## 変更概要

- `ggml/src/ggml-kunlun/single-pp-prefill.inc` を追加。単一PD の Llama 7B Q4_0 prefill グラフ (M>=16) をパターンマッチし、`kunlun::pp_prefill_execute()` で層を融合実行する。最後の層は full-M FFN が無い場合 attn-only として WO 出力を書き、残りのグラフノードを通常ループへ引き継ぐ。
- `ggml-kunlun.cpp`: Q/K の 4096x4096 Common Q4 重みに `neox_rope_perm` を付けてアップロード。`pp_w8_neox_active[2]` を立て、新しい空テンソル対応を追加。
- `attention.inc`: `pp_w8_neox_active` のとき RoPE mode 0 を mode 2 に変更。
- 既定で有効 (`KUNLUN_PP_FAST`)。デバッグは `KUNLUN_PP_DEBUG=1`。

## 適用条件 (コード上)

- 単一PD、Llama 7B Q4_0 相当のグラフ (hidden 4096、FFN 11008、32 heads x128、Q6_K 出力)
- M>=16、F16 KV、FlashAttention、pos が連続、kv_slot == pos
- Q/K/QKV/WO と FFN の重みが PP W8 レイアウトで、Q/K が NeoX 並べ替え済み
- 最後の層が full-M FFN を持たない場合は attn-only として部分実行

## 検証結果

- `examples/kunlun/verify.sh`: rc=0 (single/layer/row)。single/layer の teacher-forced logits は NMSE 0.003143、mean KL 0.007881 (row は従来同等の 0.000211 / 0.000622)。従来の single/layer は 0.000230 / 0.000755 だったため、PP W8 により誤差が増えるがリポジトリ基準内。
- 長いプロンプト (26 tokens, ctx512, FA on) の 33 位置 teacher-forced:
  - 既定 PP fusion: NMSE 0.004904、mean KL 0.003636、greedy 33/33 一致。
  - `KUNLUN_PP_FAST=0`: NMSE 0.005469、mean KL 0.004802、33/33 一致。
  - `KUNLUN_PP_W8=0`: NMSE 0.002654、mean KL 0.001640、33/33 一致。
  - `KUNLUN_PP_FA=0` でも既定と同じ logits (mean KL 0.003636) で完走。
- 境界: M=15 は decline、M=16 は PP fusion が compile して実行、M=17 (ub16) は分割して完走。
- ベンチマーク (7B Q4_0, ub512, r=3):
  - 既定 PP fusion: PP512 3359.6、TG128 13.68、PG512+128 63.09 tok/s。
  - `KUNLUN_PP_FAST=0`: PP512 599.1 (PP のみ)。
  - `KUNLUN_PP_W8=0`: PP512 416.1、TG128 45.43。
  - 2PD Tensor Split: PP 419.8、TG 51.96、PG 164.56 (従来同等)。
- HBM: 既定 ub512 で 7985/8064 MB。ctx1024 の smoke は Q6 W8 フルパック 125 MB の確保で失敗 (失敗前 7963 MB)。`KUNLUN_PP_FA=0` では 7898 MB で ctx1024 が完走。
- 最高温度 63 C、`THERMAL_ABORT` なし。検証中に `test-backend-ops` が未ビルドだったため、ビルド設定を `LLAMA_BUILD_TESTS=ON` にして verify を完走させた。

## コード上の問題点

### 1. 高: 既定の PP W8 が decode を退行させる

PP W8 重みは `v7_ready` が false になるため、既存の単一PD M=1 融合経路が `QKV/WO V7 weight` で decline する。llama-bench の TG128 は 45.50 -> 13.68 tok/s、PG は 190.3 -> 63.1 tok/s (ub512)。prefill 専用のレイアウト変更が既定で decode に影響する。`KUNLUN_PP_W8=0` で従来性能に戻る。

### 2. 高: HBM 枯渇

PP W8 の重み保存量増加と永続 FA シャドウ 256 MB により、ub512 で 7985/8064 MB、ctx1024 では Q6 lm_head 用 125 MB の確保に失敗する。`KUNLUN_PP_FA=0` で 256 MB 減らすと ctx1024 は通る。既定の永続シャドウのメモリ方針と、不足時のフォールバックが必要。

### 3. 高: pos / kv_slot のコピーに wait と error check がない

`single-pp-prefill.inc` の 317, 326, 332 行で `kunlun::copy(..., device_to_host)` の戻り値を無視し、`kunlun::wait()` せずにホスト配列を読む。`kunlun::copy()` は `xpu_memcpy` を呼ぶだけで待機しないため、pos0 と kv_slot の検証がレースになる。`check(copy(...)); check(xpu_wait());` が必要。

### 4. 中: NeoX フラグがグローバルでモデル/コンテキストを分離しない

`pp_w8_neox_active[2]` は Q/K 重み (4096x4096) のアップロード時に true になり、以降 false に戻らない。`attention.inc` は同一デバイスの全 RoPE (mode=0, head dim=128) を mode=2 に変える。`neox_rope_perm` はテンソル名と形状だけで決まり、モデル種別や PP 高速経路の利用可否とは無関係。複数モデルを同一プロセスで扱うと、別モデルの RoPE を誤って変更する恐れがある。

### 5. 中: グラフマッチングの前提と未検証条件

- 最後の層が full-M FFN を持たない場合の attn-only 部分実行は、WO 出力を `wo_out_t` に書いて残りを通常ループに任せる複雑な契約。今回の検証は M=16, 26, 512 程度に限られ、長文・状態復元・context shift・別シーケンスは未検証。
- `single_pp_try_execute()` はグラフごとにプランを再コンパイルし、pos/kv_slot のホスト検証を毎回行う。M が小さい場合のオーバーヘッドになり得る。
- PP 高速経路は実質的に単一PD/7B/FA/F16 KV/M>=16 に限定されるが、PP W8 の重みレイアウト自体は llama.cpp の他モードにも波及する。

### 6. 中: 永続 KV シャドウのライフサイクル

`PPPrefillWorkspace` 側で `persist_valid_end` とキャッシュポインタだけを見て再利用を判定する。KV の世代、clear、状態復元、別シーケンスの書き込みは追跡しない。`KUNLUN_PP_FA=0` では非永続経路で同じ logits を確認できたが、既定 ON のままでは stale シャドウの可能性がある。

### 7. 低: 既存テストの未追従

PP W8 既定により、ライブラリの `k200-q4-defaults-test` と `k200-common-q4-bench` が失敗する (`KUNLUN_PP_W8=0` では PASS)。llama.cpp の `verify.sh` は PASS するが、`test-backend-ops` はテスト有効化が必要だった。PP W8 経路の診断ビュー/統計の追加とテスト更新が必要。
