# Kunlun K200 バックエンド仕様・プロファイル・検証範囲（0.8.0）

本ドキュメントは `kunlunK200_llama.cpp` における Kunlun K200（KL1）バックエンドの 5 プロファイル仕様、`w8` Split 可否、NMSE 品質判定仕様、および検証範囲の正本である。ランタイム環境変数は [DEFAULTS.md](DEFAULTS.md)、コア差分は [FORK-DELTA.md](../../../FORK-DELTA.md) を参照。

## 1. 5 プロファイル対応表（`GGML_KUNLUN_WEIGHT_PROFILE`）

要求プロファイルはモデルの最初のサイズ照会前に固定（freeze）され、サイズ照会・ハンドル生成・転送で同一の決定を使用する。転送時の品質判定（NMSE 検査）の結果は「実効配置（effective placement）」として別に保持され、実行側は実効配置を参照する。

| プロファイル | 対象重みの実効配置 | 対象外重み | 許可するモデル・Split | 非対応条件の挙動（一意） |
|---|---|---|---|---|
| `v7`（既定） | V7（Wave60 / Wave102、PP 時変換を含む） | 通常経路 | Single (`none`) / Layer / Row / Tensor | 非対応形状は通常経路／CPU へフォールバック |
| `ref` | Common Q4 reference（Micro32Bank）。Single では HBM 収容のため補助 W8 PP コピーを省略 | 通常経路 | Single (`none`) / Layer / Row | Tensor Split は **ロード前エラー** |
| `w8` | **現行 PP W8 配置**（PP / M=1 とも現行実効経路を維持） | 既定経路（`v7`） | Single (`none`) / Layer のみ許可（詳細は §2） | Row / Tensor Split および対象重み 0 件は **ロード前エラー**。非対応形状の重みは既定経路 |
| `gu` | `blk.2..28` の `ffn_gate` / `ffn_up` を PP4 W4（`gu_2_28`） | `v7` | **検証済み 32 層 Llama 2 7B Q4_0（Q6_K 出力・完全オフロード）・単一 PD (`-sm none`) 専用** | 32 層以外・形状違い・テンソル名欠落・非対応 Split（Layer / Row / Tensor）は **ロード前エラー** |
| `gud` | `blk.2..28` の `ffn_gate` / `ffn_up` / `ffn_down` を PP4 W4（`gud_2_28`） | `v7` | 同上 | 同上 |

## 2. `w8` プロファイルの Split 可否と実効経路

`w8` の対象形状は分割後の `K×N` が `4096×4096`、`4096×11008`、`11008×4096` の重みであり、対象重みが 1 件以上存在することが必須である。

| Split モード | 可否 | 分割後の W8 対象数（Llama 2 7B） | PP 実効経路 | M=1 実効経路 | 非対応時の挙動 |
|---|---|---|---|---|---|
| Single (`-dev KUNLUN0 -sm none`) | 許可 | PD0: 224（`> 0`） | 融合 PP W8（`fused_pp`） | PP W8 M=1 経路（共有 activation 準備をバイパス） | — |
| Layer (`-dev KUNLUN0/KUNLUN1 -sm layer -ts 1/1`) | 許可 | PD0: 119 / PD1: 105（計 224、`> 0`） | 通常 PP W8（`pp`） | PP W8 M=1 経路 | — |
| Row (`-sm row`) | 拒否 | 0（分割後形状が対象外） | — | — | ロード前エラー（`no supported weights after Row/Tensor split`） |
| Tensor (`-sm tensor`) | 拒否 | 0（分割後形状が対象外） | — | — | ロード前エラー（`no supported weights after Row/Tensor split`） |

`GGML_KUNLUN_TRACE=1` で PD ごとの `KUNLUN Q4 plan` 対象数と `KUNLUN W8 dispatch` カウンタ（`pp` / `m1` / `fused_pp`）を確認できる。

## 3. `gu` / `gud` の NMSE 品質判定仕様と負例検証

- **ロード前検証（構造エラー）**: 層数が 32 以外、32 層でも形状が異なるモデル、テンソル名欠落、完全オフロード未満、または非対応 Split（Layer / Row / Tensor）は、重み転送を開始する前に理由付きエラーで拒否する。
- **転送中検証（データ依存 NMSE、上限 `0.02`）**:
  - `NMSE <= 0.02`（閾値未満および等値を含む）: 実効配置は **W4**。
  - `NMSE > 0.02` かつ `WeightConfig::allow_w8_fallback = true` が `Q4Plan` 生成前に指定され、W8 容量を予約済みの場合: 実効配置は **W8** へ退避。
  - それ以外（既定の `gu` / `gud` では `allow_w8_fallback = false`）: `upload()` が呼び出し元へ理由付きエラー（`exceeds limit 0.02, W8 fallback disabled` 等）を返す。**`std::abort()` 等の異常終了および未完成ハンドルの公開は行わない。**
- **逐次再ロード独立性**: `pp_w8_neox_active` は PD グローバルではなくモデル側状態として管理され、同一 PD 上での `W8 → 解放 → V7` および逆順の逐次再ロードで RoPE モード汚染が残らない。

## 4. ビルド 3 経路と CTest 検証範囲

### ビルド経路

1. **SDK なし CPU ビルド（`-DGGML_KUNLUN=OFF`）**: XRE / XDNN / XTDK なしでビルド可能。K200 テストは CTest に登録されず、CPU テストおよび CPU 推論が動作する。
2. **サブモジュールビルド（`-DGGML_KUNLUN=ON`）**: `vendor/KunlunK200`（`KunlunK200 0.8.0`）を同時にビルド・リンクする既定経路。
3. **インストール済みパッケージビルド（`-DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON`）**: `find_package(KunlunK200 0.8.0 CONFIG REQUIRED)` で外部インストール済み `libkunlunk200.so` とカーネルを解決する。`KUNLUN_KERNEL_DIR` 未設定時はインストール先カーネルを使用し、明示指定時は指定ディレクトリで上書きする。

### 実機検証範囲と CTest

- **検証対象モデル・環境**: x86_64 Ubuntu、Kunlun K200 2 PD（PD0 / PD1）、Llama 2 7B Q4_0（Q6_K 出力、F16 KV、FlashAttention ON）。
- **CTest 必須実機ジョブ（`k200-required`、全 12 件）**: `-DK200_REQUIRE_DEVICE=ON -DK200_MODEL=<GGUF>` で構成し、`K200必須` / `K200_REQUIRED` / `1PD` / `2PD` ラベルおよび `RESOURCE_LOCK`（1PD=`k200_pd0`、2PD=`k200_pd0;k200_pd1`）により同一 PD の排他実行を保証する。未登録・全 skip・モデル欠落はいずれも失敗扱いとなる。
- **ホスト・静的検査**: `tests/kunlun/test-core-boundary.py`（コア境界）、`tests/kunlun/test-env.py`（環境変数台帳・単一所有権）、`kunlun-config-host`（設定パース・固定）、`tests/kunlun/test-required.py`（fail-closed 必須ゲート）、`tests/kunlun/test-profiles.py`（負例 19 件）、`tests/kunlun/test-w8-paths.py`（W8 実効経路）、`tests/kunlun/test-package.py`（インストール済みパッケージ・`.so`・カーネル実パス検証）。
- **温度安全ガード**: すべての実機試験は `k200-thermal-guard`（`vendor/KunlunK200/tools/thermal-guard.py`）配下で実行し、80 °C 超過時に `K200_TEST_LOG_DIR/THERMAL_ABORT` を作成して停止・再開抑止を行う。

## 5. 履歴レポート

整理計画以前の個別評価・レビュー・プロファイリング記録は `reports/` 配下にアーカイブされており、各ファイル冒頭に対象コミット SHA を明記している。アーカイブ内の旧環境変数名は歴史的記録であり、現行仕様には適用されない。
