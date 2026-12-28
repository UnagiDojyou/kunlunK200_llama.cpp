# Kunlun single-PD TG タイムアウト修正の llama.cpp レビュー

> 対象コミット SHA: `062c3d9246f3e207723483c444ef3258dadcaaea`（アーカイブ済み履歴ドキュメント。現行の仕様・既定値は `docs/backend/kunlun/DEFAULTS.md` および `README.kunlun.md` を参照）

2026-12-23。worktree `k200-pp1pd-1500-llama` にはソース変更がなく、ライブラリ 0.7.21 への要求と submodule pin を更新した。検証ログは `results/k200-tg-timeout-20261222.9un6FP/` に保存した。

## 変更

- `ggml/src/ggml-kunlun/CMakeLists.txt` の `find_package(KunlunK200)` を 0.7.21 に更新。
- `vendor/KunlunK200` をライブラリ 0.7.21 に更新。
- llama.cpp 側のソース・グラフマッチング・M1 decode 経路は変更なし。

## 検証結果

- 通常 `llama-bench` ub512 r=3: PP512 1469.8、TG128 45.40、PG 189.9 tok/s。
- TG 単独 50 回: 完走 (45.40 tok/s)。PP/TG/PG 50 回: 完走 (PP 1467.1 / TG 45.35 / PG 189.2)。TG 単独 100 回: 完走 (45.34)。合計 200 回の TG 反復でタイムアウトなし。
- PPL c512: 4.4925。teacher-forced logits は 0.7.20 と完全一致。
- `verify.sh`: rc=0。ライブラリ標準検証 30/30 PASS。q4-defaults / common-q4-bench / q6-reupload PASS。
- 最高 64 C、検証中の PD0 エラーなし、最終状態 RUNNING。

## 問題点

1. **中: バックオフ未適用カーネルが残る**。今回追加したのは `q4-q8-gemv-wave60` と `gu-swiglu-q8-wave60` の 2 つだけ。`gu-swiglu-q8-wave102` / `q8`, `m1-flash-attn-fused*`, `m1-rope-kv-qpeak*`, `m1-fused-rope-fa-h32`, `m1-sum-res-rms-mul-q8*` の 9 個と、PP の直接 SM2LM サイト 3 個は未適用。既定 wave60 経路は 200 回通過したが、他経路の長期安定性は未確認。
2. **中: 回避策であり根本修正ではない**。除算バックオフはハードウェア固有で、単体テストがない。1 回除算と 2 回除算の使い分けの根拠もコードコメントのみ。
3. **既知の残課題**。CDNN ストリーム必須化、V7/PP 混在時の K_hsd 同期境界、PP W4 opt-in の精度、W4 フォールバックのメモリ計画、tensor 名依存ヒューリスティック、PP W4/W8 の永続 KV シャドウ世代管理。

詳細はライブラリ側 `docs/pp1pd-1500-tg-timeout-fix-report.ja.md` を参照。
