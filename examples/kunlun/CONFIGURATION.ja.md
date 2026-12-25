# K200 の設定と回帰試験（Step 1a）

通常の起動時は Kunlun バックエンドの登録で環境を一度取り込み、従来の変数と既定値を使う。起動後の setenv で既存モデルの配置は変化しない。K200_PROFILE_PHASE は計測区間のマーカーとして引き続き動的に読む。5 種のプロファイルを 1 変数に統合する作業は Step 1b に残した。

## 固定する時点

1. kunlun::DeviceConfig は初期化時に固定する。カーネルの場所、診断レベル、PD ごとの HBM と L3 の上限を保持する。ライブラリを直接使う場合は初回の device_config に構造体を渡せる。
2. llama_model_base::load_tensors の先頭で要求した WeightConfig をコピーする。モデル構造と配置の検証は llama 側が行う。ロード中は重みの名前と分割後の K、N から同じ Q4Plan を取得し、最初の物理サイズ照会、領域確保、ハンドル生成、転送で共有する。すべての主領域を確保した後、最初の転送前に Q4 と Q6 の付随領域を予約する。
3. ggml_kunlun::BackendConfig はグラフ構築前に確定する。バックエンドがコピーを保持し、計算時はその構成を使う。Attention、Flash、RoPE、SwiGLU、Row、TP、単一 PD の高速経路を扱う。Q/K の RoPE 配列順は、当該投影の転送済みハンドルから判定する。

## 判定とエラー

- V7 は Single、Tensor、Layer、ref は Single（KUNLUN_W8_PP=0）と Layer で検証する。検証用 7B の ref Single で KUNLUN_W8_PP=1 を使うと容量を超える。
- W8 は Single と Layer で検証する。Row と Tensor はロード前に拒否する。W8 単独の要求時は分割後の対象数も確認する。
- gu_2_28 と gud_2_28 は全層を単一 PD に置く 32 層の Llama 2 7B Q4_0 が対象。各層の重み名、形状、型を転送前に検証する。
- 既定では GU/GUD の W8 退避は無効。転送時に有限の NMSE が 0.02 以下なら W4 を採用する。超過時は理由付きロードエラーを返す。従来の KUNLUN_PP_W8=1 も明示した場合だけ W8 分をサイズ照会から予約し、超過時に W8 へ退避する。予約失敗時はロード前に拒否する。
- CommonQ4Weight::effective() は転送完了まで pending を返す。GGML は成功したハンドルだけを公開する。実行経路は転送結果のフラグを使う。

## テストとベンチ

GGML_KUNLUN=ON、GGML_BACKEND_DL=OFF、LLAMA_BUILD_TESTS=ON、LLAMA_BUILD_EXAMPLES=ON でビルドする。SDK の共有ライブラリとカーネルの場所を設定し、実機試験では同じ温度監視ディレクトリを使う。

~~~sh
ctest --test-dir "$B" -R '^kunlun-config-host$' --output-on-failure
python3 vendor/KunlunK200/tools/thermal-guard.py --name config --seconds 120 -- "$B/bin/kunlun-config-test" --device
python3 examples/kunlun/test-reload.py "$OUT" --smoke "$B/bin/kunlun-llm-smoke" --model "$MODEL" --prompt "$PROMPT"
python3 examples/kunlun/test-reload.py "$OUT" --verify-only --check-w8-decode
~~~

テストでは ggml-kunlun/config.h の ggml_kunlun::Config を作り、呼び出しスレッドで ConfigScope をモデル読み込みからグラフ構築まで保持する。スコープは値をコピーする。子ライブラリ単独では Q4Plan に WeightConfig を直接渡せる。OptionScope は従来の実行オプションを切り替える A/B 試験用。llama-bench のペア測定は 2 種の対象スイッチだけを動的に扱う。

test-reload.py は KUNLUN0 で単独 2 プロセスと逐次 2 プロセスを実行する。各ペアでバックエンドの初期化は 1 回、モデルとコンテキストは 1 回ずつ解放する。64 ステップ × 語彙 32,000 の全 FP32 logits をバイト比較する。EOS までが 64 トークン未満になる入力はこの試験に使えない。

Step 0 の入力を使ったときは --check-w8-decode で単独の w8.log も検査する。実効配置が PP W8 の M=1 投影は自前で入力を量子化する。共有用に準備した入力はライブラリで拒否されるため、GGML の共有候補から外す。224 個の W8 重みと M=1 の通常経路を確認し、共有の準備・再利用・拒否がすべて 0 であることを検査する。この追加検査には融合 prefill を使う Step 0 と同じ条件が必要になる。

[環境変数読み手一覧](env-readers-step1a.csv) は Step 0 のタグ baseline/k200-cleanup-20261225 と Step 1a の対照表。llama は親、library は vendor/KunlunK200 を起点とする。行番号には名前を渡すループ、パーサー、間接参照、設定の振り分けも含む。audit_scope は旧台帳の分類を維持し、追加分を additional とした。scopes はソースからの分類。生成物と履歴用レポートはこの表から外した。
