# Kunlun single-PD prefill レイアウト統一の llama.cpp 統合レビュー

> 対象コミット SHA: `7069db5e7ab0e35ef77da3c4a91d9ff52cb37fc6`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-21。worktree `k200-pp1pd-1500-llama` の未コミット差分 (`d81f53f` 基点) を確認し、`master` に統合した。`vendor/KunlunK200` はライブラリ側 `main` の統合コミットに更新した。検証ログは `results/k200-pp1pd-layout-20261221.hOy1pp/` に保存した。

> 2026-12-21 追記: 後続修正で V7 統一を既定にし、mixed Gate/Up ガードと pos/kv_slot の D2H 同期を追加した。詳細は `docs/backend/kunlun-pp1pd-1500-layout-fix-report.ja.md`。

## 変更概要

- `ggml-kunlun.cpp` が `common_q4_size(k,n,t->name)` と名前付き `CommonQ4Weight` コンストラクタを使い、tensor 名に基づく PP W4 選択をライブラリへ渡す。
- `single_pp_prefill.inc` は PP W8 重みだけでなく `v7_wave60()` 重みも PP 高速経路で受理する。Q/K が PP W8 のときは従来どおり NeoX 重みを要求し、V7 のときはライブラリ側でオンデマンド変換する。
- llama.cpp 側の単一PD M=1 decode 経路自体は変更されていない。V7 重みなら従来の M=1 融合経路が使われ、PP W4/W8 重みでは引き続き decline する。

## 検証結果

### ベンチマーク (7B Q4_0, single-PD, ub512, r=3)

| 設定 | PP512 | TG128 | PG512+128 | HBM ピーク |
| --- | ---: | ---: | ---: | ---: |
| 既定 (PP W4/W8) | 3379.6 | 14.51 | 66.28 | 6448 MB |
| `KUNLUN_PP_W4=0 KUNLUN_PP_W8=0` (V7 統一) | 1189.3 | 45.36 | 189.79 | 6407 MB |

- 既定の PP のみ: ub128 2062.1、ub256 2835.3 tok/s。V7 統一の PP のみ: ub128 384.1、ub256 704.0 tok/s。
- V7 統一では `1PD M1 compiled 32 layers` を確認。既定では M=1 融合経路が decline する。
- V7 統一の `verify.sh` は rc=0 (single/layer NMSE 0.000230、mean KL 0.000755)。既定の `verify.sh` は model-none で NMSE 0.012538 / mean KL 0.020865 となり失敗。

### ロング/ライフサイクル

- V7 統一の llama-llm-smoke (26 tokens, teacher-forced): PP 高速経路が compile し、mean KL 0.003580、greedy 33/33 一致。
- V7 統一の状態保存/復元は bitwise 一致。KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- PPL c512:
  - 既定 W4/W8: 4.6191 で完走。
  - 汎用 V7 (`KUNLUN_PP_FAST=0`): 4.4669 で完走。
  - V7 + PP 高速経路: 9/13 チャンクで停止し、PD0 が Kernel execution timed out (900 秒) で ERROR。soft reset 0 で復旧。
- 既定の ctx1024 smoke は完走 (HBM 6554 MB)。PP W8 のみの PPL は 8052/8064 MB で OOM。
- 最高温度 63 C、`THERMAL_ABORT` なし。最終状態は PD0/PD1 `RUNNING`、`errinfo=no error`。

## 問題点

### 1. 高: 既定のままだとレイアウト統一にならない

llama.cpp 側で既定を V7 に切り替える処理はなく、ライブラリの既定 PP W4/W8 がそのまま使われる。`KUNLUN_PP_W4=0 KUNLUN_PP_W8=0` のときだけ PP 高速経路が V7 重みを変換し、decode M=1 融合経路も有効になる。既定は TG 14.51 tok/s、`verify.sh` 失敗のまま。

### 2. 高: V7 + PP 高速経路の PPL ハング

V7 統一 + PP 高速経路の llama-perplexity c512 が 9/13 チャンクで停止し、PD0 のカーネルタイムアウトを起こした。同じ PPL は `KUNLUN_PP_FAST=0` の汎用 V7 で完走する (4.4669)。PP 高速経路の V7 tail (attn-only 後の M=256 FFN) または変換後の状態に起因する可能性が高く、修正が必要。ハング時はデバイス復旧 (soft reset) が必要だった。

### 3. 高: PP W4 の精度劣化

既定 W4 は `verify.sh` で NMSE 0.012538 となり基準を超える。teacher-forced logits の NMSE は 0.034882 で V7 の 0.004084 より大きく、PPL も 4.4669 -> 4.6191 (+3.4%) に悪化する。PP W4 のヒューリスティックは Llama 7B の tensor 名/層範囲に依存し、品質を保証するものではない。

### 4. 高: Gate/Up の W4/W8 混在で誤動作

ライブラリの `pp_prefill_execute()` は gate の W4 フラグだけで Gate+Up 融合カーネルを選ぶ。`KUNLUN_PP_W4_PROJS=g` で gate のみ W4 にすると、PP 高速経路が compile したうえで logits が NMSE 1.146、mean KL 7.91 と破壊された。行列単位の W8 フォールバックでも混在し得る。

### 5. 中: 名前ベース API とバージョン未更新

tensor 名を渡す新しい `common_q4_size` とコンストラクタが追加されたが、ライブラリのバージョンは 0.7.17 のまま。llama.cpp の `find_package` も 0.7.17 のままで、新しい API/レイアウト選択のバージョン契約がない。名前なし API は PP W4 を選択しないため、呼び出し側の不一致で割り当てサイズやレイアウトが変わる。新しい環境変数と W4 ヒューリスティックも未文書化。

### 6. 中: メモリとフォールバック

PP W4 の W8 フォールバックは `w8_data` を追加確保し、`common_q4_size` の計画外となる。PP W8 のみの PPL は 8052 MB で OOM する。V7 変換用の 86.5 MB スクラッチと K cache 変換も HBM 使用量に影響する。

### 7. 低: テスト範囲

新しい W4/W8/dequant/permute カーネルと K cache 変換の単体テストはなく、検証は LLM の logits/PPL に依存する。`verify.sh` は V7 統一では通るが、既定 W4 は失敗する。PP 高速経路の V7 tail と PPL の組み合わせは回帰テストに含まれていない。

## 未対応

上記の問題は今回の統合では修正していない。特に V7 + PP 高速経路の PPL ハングと、既定設定がレイアウト統一になっていない点は、目的の達成に対する重大な未解決事項である。
