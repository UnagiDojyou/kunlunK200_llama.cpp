# Kunlun single-PD M=1 融合デコードの統合レビュー

> 対象コミット SHA: `12686f05bb2d9f176a175362bfc983688ae534da`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-18。worktree `k200-tg1pd-35-llama` の未コミット差分 (`5c9bf0b` 基点) を確認し、`master` に統合した。`vendor/KunlunK200` はライブラリ側 `main` の統合コミットに更新した。

## 変更概要

- `ggml/src/ggml-kunlun/single-m1-decode.inc` を追加し、`ggml_backend` の `graph_compute` 先頭で `single_m1_try_execute()` を呼ぶ。
- single PD (`-sm none`) の M=1 decode グラフを演算順までパターンマッチし、全層と lm_head を非同期に投入して 1 トークン 1 待ちで実行する。
- 既定で有効。`KUNLUN_M1_FAST=0` で従来の汎用実行に戻す。

## 適用条件 (コード上)

- single PD (`-sm none`)、M=1、単一シーケンス、`pos_host == kv_slot_host`、`pos_host < 1024`
- hidden 4096、FFN 11008、32 heads × head_dim 128、32 層程度 (最大 64 層)
- 各 projection が Common Q4 の Q4_0 V7 重み、出力が 4096×32000 の Q6_K (W8 パック)
- F16 KV、FlashAttention 有効、因果マスク、RoPE head_dim 128・YaRN なし
- グラフの演算順が GET_ROWS → 各層 → 最終 norm → lm_head の期待形と一致すること
- `KUNLUN_M1_FAST` が 0 でないこと (既定は有効)
- Common Q4 (`GGML_KUNLUN_COMMON_Q4=1`) と V7 (`KUNLUN_V7_GEMV=1`) が有効であること

## 動作確認

- ビルド成功 (`llama-bench`, `llama-completion`, `kunlun-llm-smoke`, `kunlun-gemv-bench`, `kunlun-backend-contract`, `test-backend-ops`)。
- `KUNLUN 1PD M1 compiled 32 layers on PD0` を確認。prefill グラフは M>1 のため従来経路 (decline)。
- teacher-forced logits (ctx 1024, batch 512, ubatch 128, FA on, 33 positions):

| 比較 | NMSE | mean KL | max KL | greedy 一致 |
| --- | ---: | ---: | ---: | ---: |
| fast vs CPU | 0.001867 | 0.003656 | 0.03363 | 30/32 |
| fallback vs CPU | 0.000374 | 0.000637 | 0.00249 | 31/32 |
| fast vs fallback | 0.001979 | 0.003249 | 0.03261 | 31/32 |

  基準 (NMSE < 0.01, mean KL < 0.05) は満たすが、fast 経路の誤差は fallback の約 5 倍。生成テキストも先頭数トークンは共通だがその後分岐する。長文コーパスでの PPL 検証は未実施。

- 既定設定のモデル検証 (ctx 256, batch/ubatch 8, FA off): single / layer / row の teacher-forced 比較は NMSE 2.11e-4〜2.30e-4、mean KL 6.22e-4〜7.55e-4、greedy 7/8 で PASS。
- `llama-completion` の single-PD 生成は完走。先頭フレーズは CPU / fallback と一致し、その後は量子化差で分岐。
- 標準 `examples/kunlun/verify.sh` は `adapter-exact` の q4_0 で FAIL する。旧スクリプトが `GGML_KUNLUN_COMMON_Q4=1` 既定の A8 近似を想定していないためで、`GGML_KUNLUN_COMMON_Q4=0` では同じコマンドが PASS する。

## ベンチマーク (7B Q4_0, llama-bench, 5 回平均, モデルロード除く)

| 構成 | PP512 | TG128 | PG512+128 |
| --- | ---: | ---: | ---: |
| single PD, ub128 (融合既定) | 230.13 | 45.47 | 114.96 |
| single PD, `KUNLUN_M1_FAST=0` | 229.86 | 2.83 | 13.45 |
| Tensor Split, ub128 | 420.93 | 51.89 | 164.33 |
| single PD, ub512 | 415.84 | 45.51 | 190.32 |
| Tensor Split, ub512 | 804.28 | 51.97 | 192.01 |

- `KUNLUN_M1_FAST=0` かつ `KUNLUN_V7_WAVE60=0 KUNLUN_V7_WAVE102=0` の TG は 18.11 tok/s。
- TinyLlama 1.1B Q4_0 single PD は融合経路の対象外で、汎用経路のまま PP 979.67 / TG 57.07 / PG 216.44 tok/s。
- `xpu_smi` ピーク: single PD 融合は HBM 5,936 MB / L3 15 MB。ctx 1024 を跨ぐ PG 1000+40 では HBM 6,193 MB。Tensor Split は約 2,893 MB/PD。最高温度 64 C、`THERMAL_ABORT` なし。

## コード上の問題点

### 1. 高 (性能): 融合経路の対象が狭く、外れると 2.83 tok/s まで落ちる

`single_m1_compile()` は 7B Q4_0 の特定グラフ・形状・F16 KV・FA・pos<1024・単一シーケンス・single PD を要求する。外れた場合は例外ではなく静かに `return false` して汎用経路へ落ちる。さらにライブラリ側で `KUNLUN_V7_WAVE60=1` が既定のため、7B Q4_0 の汎用 M=1 は W8 Prefill 相当の経路になり、TG 2.83 tok/s まで低下する。`wave` を無効化すると 18.11 tok/s。汎用 M=1 経路の wave 対応か、wave 選択と融合経路の連動、あるいはフォールバック時の警告が必要。FA off、context >= 1024、グラフ形状の差で同じ問題が起きる。

### 2. 中 (精度): 融合経路の数値差と opt-in LM head

- fast 経路の teacher-forced 誤差は fallback の約 5 倍 (上表)。現時点の短い検証では基準内だが、長期・多様な入力での品質評価は未実施。
- `KUNLUN_LMHEAD_Q4` を設定すると、Q6_K の lm_head 重みを W8 経由でさらに Q4 wave60 に再量子化する (`q6_ensure_q4_wave60()`)。既定は off だが、文書化されておらず精度影響も未評価。有効化には別途品質評価が必要。
- `common_q4_get_rows` / `common_q4_get_rows_async` は wave レイアウト非対応 (ライブラリ側レポート参照)。7B の埋め込み N=32000 は対象外なので今回の経路では問題ないが、他形状のモデルでは誤動作の可能性がある。

### 3. 中 (汎用化): 形状・方式のハードコード

single-PD 融合は 4096 / 11008 / 32000、32 heads ×128、Q4_0 V7 重み、Q6_K lm_head、F16 KV、FA、pos<1024 に固定されている。Tensor Split 側はモデルロード時により厳格で、Llama 7B Q4_0 完全一致、F16 KV、FA、単一シーケンス、ctx<=1024、ubatch 1/128/256/512、均等 2PD 分割を満たさない設定をエラーで拒否する (フォールバックしない)。他モデル・他量子化への汎用化には、形状パラメータ化と、単一PD/TP 双方の適用条件・拒否/フォールバック方針の整理が必要。

### 4. 中 (堅牢性): グラフプランの生ポインタキャッシュ

`SingleM1GraphPlan` はテンソルと重みの生ポインタを保存し、`single_m1_cache_matches()` はノード数、末尾ノード、9 個の主要ポインタだけを比較する。以下は検証していない。

- 中間テンソルや重みのポインタが変化した場合 (主要ポインタが同じまま)
- グラフ/バックエンドコンテキスト再利用時のアドレス再利用 (ABA)
- プラン作成後にテンソルが解放された場合のダングリング参照

グラフポインタが同じならキャッシュを再利用するため、グラフ再構築後に古いプランを使う可能性が理論上ある。グラフ/コンテキストの世代番号や、全計画テンソルの検証を追加するのが望ましい。同様に、ライブラリ側にも `norm_w` / `ffn_slot_map` / `qkv1_src` の生ポインタキャッシュがある。

### 5. 中: グラフ検証の不足

- `rope_q` の op_params は検証するが、`rope_k` の op_params は検証しない。
- FlashAttention の mask (`fa->src[3]`) の内容・形状を検証しない。標準の因果マスクを前提としたカーネルを起動するため、非標準マスクや別用途のグラフに一致すると誤計算の恐れがある。
- モデルのアーキテクチャやコンテキスト設定ではなく、グラフの演算順と次元で判定する。同形状の別モデルや特殊な attention 設定が合致した場合の安全性は限定的。
- `glu_reason()` により非 SwiGLU は拒否されるため、GLU 種別のガードはある。

### 6. 中: 観測性・テスト・既定値の文書化

- 融合経路は正常ループを経由しないため、`K200_DIAG_SCOPE` のノード別計測、activation scope、`ggml` の診断カウンタが更新されない。`callback_eval` が中間ノードを要求する場合はスケジューラがサブグラフに分割するため融合経路は decline する (コールバック回避は起きない) が、fast 経路の性能/統計を追う手段は `KUNLUN_1PD_M1_DEBUG` と `KUNLUN_1PD_PROFILE` などに限られる。
- `KUNLUN_M1_FAST` (既定 ON) と関連フラグが README.kunlun.md / DEFAULTS.md に未記載。
- single-M1 融合経路の単体テストはなく、今回の検証は LLM スモークと teacher-forced logits、benchmark に依存している。少なくとも形状不一致・FA off・ctx 1024 境界・再アップロード相当のテストを追加したい。

### 7. 低: コンテキスト境界とフォールバック

`pos_host < 1024` が必須。`-pg 1000,40` では 1024 を跨いで完走し、汎用経路へ落ちることを確認したが、利用者への警告はない。フォールバック自体は機能している。
