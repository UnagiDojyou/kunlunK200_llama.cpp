# Kunlun single-PD prefill レイアウト修正レポート

> 対象コミット SHA: `55094f13a74102596063c48b1f83045996e509a3`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-21。`kunlun-pp1pd-1500-layout-review.ja.md` の項目 2, 4, 8 と V7 統一の既定化に対応した。検証ログは `results/k200-pp1pd-layout-20261221.hOy1pp/` に保存した。

> 2026-12-22 追記: 0.7.19 で V7 の scratch FA と SM2LM バックオフを追加したが、50 回ストレスで TG タイムアウトが再現した。詳細は `docs/backend/kunlun-pp1pd-1500-pptg-stability-review.ja.md`。

## 変更

- ライブラリ 0.7.18 を要求するよう `find_package(KunlunK200 0.7.18 CONFIG REQUIRED)` を更新。
- ライブラリ既定の V7 統一レイアウトにより、llama.cpp は追加設定なしで V7 重み・V7 decode 融合経路を使う。
- `single_pp_compile()` は Gate/Up の片方だけが W4 の layer を含むグラフを `mixed W4/W8 gate/up` で decline する。
- `single_pp_try_execute()` の pos/kv_slot D2H 読み出しを runtime mutex 下で `check(copy)` + `check(wait)` するように修正。

## 検証

- 既定 V7 の `verify.sh`: rc=0。single/layer NMSE 0.000230、mean KL 0.000755。
- 既定 V7 の llama-bench ub512: PP512 939.2、TG128 45.53、PG 190.3 tok/s、HBM 6151 MB。
- 既定 V7 の llama-perplexity c512: 2 回連続で PPL 4.5007、完走。
- 既定 V7 の 2 チャンク prefill (p1024): 840.1 tok/s、完走。
- 既定 V7 の状態保存/復元は bitwise 一致。KV overwrite/rollback/context-shift/restore/clear/zero-reuse は PASS。
- mixed Gate/Up (`KUNLUN_PP_W4=1 KUNLUN_PP_W8=1 KUNLUN_PP_W4_PROJS=g`): PP 高速経路が `mixed W4/W8 gate/up` で decline。以前の破壊的誤差 (NMSE 1.146 / mean KL 7.91) は解消し、NMSE 0.01736 / mean KL 0.00668 になった。
- 最高温度 62 C、`THERMAL_ABORT` なし。PD0/PD1 は `RUNNING`、`errinfo=no error`。

## 残る課題

- 永続 FA シャドウを V7 で無効化したため、V7 PP512 は 1189.3 から 939.2 tok/s に低下。V7 の PPL 安定性を優先したトレードオフ。
- PP W4 の opt-in 精度 (項目 3)、名前ベースの W4 ヒューリスティック、W4 フォールバックのメモリ計画は未対応。
- PP W8/W4 層の永続 KV シャドウは外部 KV clear/状態復元の世代管理が残る。
