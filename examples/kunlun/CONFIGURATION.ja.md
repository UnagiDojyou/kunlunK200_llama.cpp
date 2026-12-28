# K200 の設定と回帰試験（Step 2b）

通常利用の設定、既定値、対応 Split は [DEFAULTS.md](../../DEFAULTS.md) にまとめた。旧設定への別名は用意しない。新しいプロファイル名の誤りや不正なトレースレベルはモデルのロード前に拒否する。

## 固定時点

1. バックエンド登録時にプロセス既定値を一度だけ読み取る。ライブラリは初回の `device_config` でカーネルの場所とメモリ上限、渡されたトレースレベルを固定する。
2. モデル側で最初のサイズ照会前に要求プロファイルを保存する。正規のテンソル名と分割後の K、N を使って同じ `Q4Plan` を照会・確保・転送で共有する。モデルの型、層数、ヘッド数、重み名、形状、配置と容量を転送前に確認する。
3. コンテキスト生成時にモデルの設定を引き継ぐ。グラフ構築前に機能設定を固定する。実行時は転送が成功したハンドルの実効配置を使う。

`gu` は旧 gu_2_28、`gud` は旧 gud_2_28 に相当する。W4 への変換時に行単位の誤差から行列全体の NMSE を計算する。0.02 以下なら W4、超過時は理由付きエラーとなる。両プロファイルとも既定で W8 退避を禁止する。構造体から明示的に許可した場合だけサイズ照会の段階で W8 の領域を予約する。予約に失敗したら転送を開始しない。転送に失敗したハンドルは公開しない。

## 実機 CTest

通常ビルドは `-DGGML_KUNLUN=ON -DLLAMA_BUILD_TESTS=ON -DK200_MODEL=/path/to/llama2-7b-q4_0.gguf` を指定する。機器がない場合は通常の CTest で終了値 77 を skip とする。モデルがなければモデルを使う試験のみ skip する。必須ジョブは `-DK200_REQUIRE_DEVICE=ON` を追加し、必ず `cmake --build "$B" --target k200-required` を実行する。XRE の場所は `XRE`、温度ログの出力先は `K200_TEST_LOG_DIR` で指定する。

- `ctest --test-dir "$B" --show-only=json-v1 -L K200_REQUIRED` で12件の実行引数とラベルを確認できる。1PD は k200_pd0、2PD は k200_pd0 と k200_pd1 を排他利用する。別々の CTest プロセス間では同じ PD のジョブを並行実行しない。
- `tests/kunlun/required.py` が登録、実行引数、排他、JUnit 結果を検査する。1件でも未登録・無効・skip・失敗なら必須ジョブは失敗する。通常構成の負例は `python3 tests/kunlun/test-required.py "$B"` で機器を使用せず再現できる。
- 1PD の `kunlun-kv-restore` は V7 で高速 M=1 と通常の複数行書き込みを切り替え、状態復元前後と位置 0 からの再開時に logits がビット単位で一致することを検査する。
- 2PD の `kunlun-tp-prefill` は L3 の上限を試験内で 12 MiB に設定し、M=1 と 128・256・512 行の処理を切り替えて logits の再現性を確認する。TP の高速プリフィルは 14 MiB の連続した L3 領域を確保できない場合に限り、各 PD の HBM に同じサイズの作業領域を確保して再利用する。
- FFN と Layer の単体試験は元のスケール・ニブル検査に対応する Micro32Bank を直接設定する。これは GGML 部品単体の参照計算であり、ref モデルの Tensor split は従来どおり拒否する。既定 V7 の実効経路は実モデルの PP512・TG128 と精度試験で別途確認する。
- サンプルは examples/kunlun、実機検査と品質計測は tools/kunlun-validation、CTest と回帰検査は tests/kunlun に置く。ライブラリ単体では KUNLUN_BUILD_TESTS と KUNLUN_BUILD_BENCHMARKS を個別に選択できる。

## インストール経路

ベンダー SDK のパスを設定し、未使用のディレクトリを各変数に割り当てる。システム版の CTest はインストールした温度ガードを使う。

```sh
cmake -S vendor/KunlunK200 -B "$LIB_B" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$LIB_B" -j8
cmake --install "$LIB_B"
cmake -S . -B "$SYS" -DCMAKE_BUILD_TYPE=Release -DGGML_KUNLUN=ON -DKUNLUN_USE_SYSTEM_LIBRARY=ON -DCMAKE_PREFIX_PATH="$PREFIX" -DLLAMA_BUILD_TESTS=ON -DK200_MODEL="$MODEL" -DK200_REQUIRE_DEVICE=ON
export GGML_KUNLUN_TRACE=2
unset KUNLUN_KERNEL_DIR
cmake --build "$SYS" --target k200-required
log="$SYS/Testing/Temporary/LastTest.log"
python3 tests/kunlun/test-package.py "$SYS" "$PREFIX" "$log"
cp "$log" "$OUT/installed.log"
cp -r "$PREFIX/lib/kunlunk200/kernels" "$ALTERNATE"
KUNLUN_KERNEL_DIR="$ALTERNATE" cmake --build "$SYS" --target k200-required
python3 tests/kunlun/test-package.py "$SYS" "$PREFIX" "$log" --override "$ALTERNATE"
cp "$log" "$OUT/override.log"
```

## 追加試験

`B` はソース直下のビルド、`MODEL` は対象 GGUF、`PROMPT` は Step 0 の自由生成用入力、`OUT` は検証用の出力先とする。実機試験は同一の温度監視ディレクトリを使い、1件ずつ実行する。

```sh
export K200_TEST_LOG_DIR="$OUT/thermal"
export KUNLUN_KERNEL_DIR="$B/kunlunk200/lib/kunlunk200/kernels"
guard=vendor/KunlunK200/tools/thermal-guard.py
python3 tests/kunlun/test-env.py
ctest --test-dir "$B" -R '^kunlun-config-host$' --output-on-failure
python3 "$guard" --name device --seconds 300 -- "$B/bin/kunlun-config-test" --device
python3 "$guard" --name capacity --seconds 300 -- "$B/bin/kunlun-config-test" --capacity "$MODEL"
python3 tests/kunlun/test-profiles.py --bench "$B/bin/llama-bench" --model "$MODEL" --output "$OUT"
python3 tests/kunlun/test-reload.py "$OUT/reload" --check-w8-decode --smoke "$B/bin/kunlun-llm-smoke" --model "$MODEL" --prompt "$PROMPT"
```

ホスト試験は層 1、2、28、29 の gate、up、down と、0.02 の直前・等値・直後を検査する。実機試験は閾値を変更せず、外れ値を含む Q4 ブロックを転送する。逐次再ロードは単独実行と同一 PD での両順序を比較する。位相タグは試験プログラムの `K200_TEST_PROFILE_PHASE` が供給する。通常利用では設定不要。

## 補足の性能・精度検査

トレースレベル1で取得した PP512、TG128 のログを perf-w8-single.log と perf-w8-layer.log として保存し、同じディレクトリを test-w8-paths.py に渡す。配置件数、対象外の件数、単一 PD の融合 PP と Layer の通常 PP、両方の M=1 呼び出し数を検査する。

Tensor の精度評価では 512 トークンの各文書を 512 行で投入する。最後の実トークンも入力し、因果マスクを使う。最後の出力は保存も採点もせず、各文書の先頭 511 位置を CPU 基準と比較する。ほかの Split は従来の投入行数を使う。

## 台帳

[env-vars.csv](env-vars.csv) の先頭8列は監査時の記録であり、現在の扱いは「判断」「現行区分」以降と「新名称」「唯一の読取元」を参照する。v4 の260行と後続の追加分は「起点」で区別する。実行時の読取元は各変数につき1か所。テストの列には独立した実行ファイルごとの利用箇所を列挙した。パス冒頭の `L/` はサブモジュールを指す。ビルド集計は CMake の導出値と導入用変数も含む。[env-history.csv](env-history.csv) は Step 1a の履歴参照を別集計したもの。履歴文書・過去の実験スクリプトは移行対象から外した。

試験 ID は ENV が静的検査、BUILD がビルド、HOST が設定・境界、NEG が拒否、TRACE が診断、TEST が試験用入力、MATRIX が実機の速度・品質比較を示す。各テスト変数の全値を網羅することを意味しない。旧 BASELINE は標準の16を固定して削除した。

## 数値比較と静的検査

標準の llama-bench は試験設定を注入しない。数値比較を行う専用プログラムでは、スレッド内の kunlun::OptionScope に OptionScope::set で値を直接設定する。台帳は該当する B の元の行を cpp-test とし、列挙子・実装の参照先・試験箇所を示す。環境変数への変換表は設けない。コールバックで渡す値は診断用の K200_TEST_PROFILE_PHASE に限る。test-env.py は両リポジトリと tools を走査し、実装側の所有リポジトリ、列挙子、試験箇所、環境変数の参照先を照合する。TP の転送検査と精度比較、Q4 の計測に使う独立した試験入力は、専用のファイルに限定して検査する。

実機の固定時点試験では GU でサイズを照会して確保した後、別スコープで V7 に切り替え、環境変数も V7 に変更し、W8 退避許可を反転させる。転送時の拒否と未公開状態、または W8 退避とスコープ終了後の同一ハンドル・実効配置を確認する。
