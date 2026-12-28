# Kunlun single-PD prefill W8 llama.cpp 修正レポート

> 対象コミット SHA: `d81f53f38d66dcf1f91984d7bb887fd40e086fdf`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-20。`kunlun-pp1pd-1500-integration-review.ja.md` の項目 5 を修正した。検証ログは `results/k200-pp1pd-1500-fixes-20261220.043303/` に保存した。

## 修正内容

- `single_pp_compile()` は **32 層すべてが揃った完全な Llama 7B グラフ**だけを受理するようにした。layer/row/tensor split や部分グラフ、層数の異なるモデルでは PP 高速経路を選択しない。
- 最後の層を attn-only として部分実行する場合、残りのグラフが WO 出力 (`wo_out_t`) と残差出力 (`final_add_t`) を実際に参照していることを検証するようにした。参照がなければ `attn-only outputs not consumed` で decline する。
- 既存の M>=16 / F16 KV / FA / PP W8 / NeoX 重み / pos 連続・kv_slot 一致のガードは維持した。
- 0.7.17 ライブラリを要求するように `find_package(KunlunK200 0.7.17 CONFIG REQUIRED)` を更新し、submodule pin を更新した。

## 検証結果

- 再ビルド: 成功。`examples/kunlun/verify.sh`: rc=0 (single/layer/row)。
- PP 高速経路は M=26 で `compiled: M=26 layers=32 attn_only_last=1` を確認し、teacher-forced logits は修正前と一致 (mean KL 0.003636、greedy 33/33)。
- `K200_CHECK_STATE=1`: `restored_next_logits_bitwise=1`。
- `K200_CHECK_KV_MUTATIONS=1` + `K200_CHECK_KV_SHIFT=1`: overwrite / rollback-reuse / context-shift / restore / clear-reuse / zero-reuse がすべて pass。
- `llama-bench` (single PD, ub512): PP512 3360.0 tok/s、TG128 13.67 tok/s (PP W8 既定の decode 退行はライブラリ側の残課題)。
- 最高温度 63 C、`THERMAL_ABORT` なし。

## 残る事項 (今回の対象外)

- プランをグラフごとに再コンパイルするオーバーヘッドと、pos/kv_slot の毎回のホスト検証は残る。現状の PP ub128 は約 1987 tok/s、ub512 は約 3360 tok/s。
- PP W8 の重みレイアウト自体は llama.cpp の decode や他モードにも波及する (ライブラリ側の設計課題)。
- 項目 1-4, 6, 7 のレビュー指摘は未対応。
