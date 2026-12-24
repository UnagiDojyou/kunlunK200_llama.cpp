# Kunlun 2PD Tensor Split V7 高速化の llama.cpp レビュー

2026-12-24。worktree `results/tp-v7-opt/llama` (branch `codex/tp-v7-opt`, 0.7.22 ベース) を現在の `master` (0.7.22, `f68cd9f`) にクリーンにマージした。ライブラリ要求は 0.7.23。検証ログは `results/k200-tp-verify-20261224.T4UydV/` に保存した。

## 変更

- `ggml/src/ggml-kunlun/tp-m1-decode.inc` に 2PD M=1 decode の最適化 (TP duplex/lookahead、V7 TP attention、TP RMS/FA/W60 経路、peer P2P バッファ) を追加。
- `tp-executor.inc` に TP V7 prefill executor、duplex、WO/Down 集約、P2P の最適化を追加。
- 新しい `tp-v7-attention.inc`、`ggml-backend.h` / `ggml-backend-meta.cpp` の TP メタデータ対応、`ggml-kunlun.cpp` の TP グラフ選択を追加。
- `KUNLUN_TP_DUPLEX`, `LOOKAHEAD`, `FA`, `RMS`, `W60`, `PP`, `HYBRID` をすべて 1 にした環境で検証。
- llama.cpp の CMake 要求を 0.7.23 に更新し、submodule pin を更新。

## 検証結果

- 2PD Tensor Split (`-dev KUNLUN0/KUNLUN1 -sm tensor`) の Llama 2 7B Q4_0:
  - ベースライン (0.7.22): PP512 804.7 / TG128 52.0 / PG512+128 192.3 tok/s。
  - TP fast (0.7.23): r=1 PP 3030.2 / TG 79.76 / PG 308.3、20 回 PP 3031.0 / TG 79.79 / PG 308.2、50 回 PP 3025.1 / TG 79.56 / PG 306.2 tok/s。最高 68 C。
- 512 トークン teacher-forced logits は開発者の `tp512.bin` と完全一致。
- V7 比スコア: N=128 PPL +1.014%、top1 125/128、KL 0.005187。N=512 PPL -0.125%、top1 501/512、KL 0.004133。
- `verify.sh`: rc=0、ライブラリ標準検証 30/30 PASS、q4-defaults / common-q4-bench / q6-reupload PASS。
- 2PD TP fast の 50 回反復はタイムアウトなし。

## 問題点

1. **高: TP 環境変数未設定の 2PD が generation でハング**。TP fast の 7 フラグを設定せずに `-sm tensor` を実行すると、prefill 後に generation 1/1 で停止し、PD0/PD1 が `Kernel execution timed out` になった。0.7.22 の 2PD は動作していたため、TP 変更による既定経路の退行。TP 使用時は 7 フラグを必須にするか、従来経路へのフォールバックが必要。
2. **中: TP フラグの未文書化**。DEFAULTS に必要な 7 フラグがなかったため、今回 DEFAULTS に追記したが、コードの既定値とフォールバックは未修正。
3. **中: V7 との数値差**。N=128 で PPL +1.0%、top1 125/128、KL 0.0052。N=512 で top1 501/512。bitwise 一致ではない。
4. **中: テスト不足と検証ハーネス**。新しい TP カーネル/経路の単体テストがなく、2PD 検証に使った tensor mode の `smoke.cpp`/`smk` は結果ディレクトリにあり、リポジトリの `examples/kunlun/llm-smoke` には tensor mode がない。検証は 512 logits と 50 回反復に限られる。
5. **中: コード規模と環境変数依存**。TP 変更は llama.cpp 約 1,300 行、ライブラリ約 1,900 行。複数の経路が多くの環境変数で切り替わり、初回 init 時に読む値もある。未設定時ハングは経路組み合わせの検証不足を示す。
6. **中: 版数と互換性**。TP ブランチの版数不整合 (CMake 0.7.22 / `version()` 0.7.21 / llama.cpp 要求 0.7.21) を 0.7.23 に統一。ホスト/カーネル/llama.cpp の同時再ビルドが必要。
7. **既知の残課題**。CDNN ストリーム必須化、V7/PP 混在時の K_hsd 同期境界、PP W4 の品質とフォールバックのメモリ計画、64 トークンの初回不安定性、CDNN の `/proc/xpu` 依存は残る。
