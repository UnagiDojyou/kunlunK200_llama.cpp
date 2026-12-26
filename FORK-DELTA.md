# llama.cpp / GGML のフォーク差分（Step 2a）

対象は K200 統合に伴うコアの差分。分岐元 f3363593f457169cdfbdfe22ea399b1cc139ba18 と、移設直前の d09db011b339d55908654663db06d8d9c32e7120 を比較点とする。無関係なモデル追加、他のアクセラレータの改修、計測履歴は対象外。

## 境界の決め方

コアはデバイスのレジストリに任意の拡張関数 ggml_backend_execution_policy_v1 を問い合わせる。関数がなければ既定の配置を維持する。プロセス全体のフック登録は廃止した。コアは SDK にリンクせず、バックエンド名や環境変数によって実行方式を決めない。デバイスの既存 vtable は変更していない。拡張は同じソースからビルドする内部 C++ 契約で、旧版の実験用フックとのバイナリ互換性は保証しない。

| 残した場所 | 必要な理由 | 影響範囲 |
|---|---|---|
| ggml/CMakeLists.txt、ggml/src/CMakeLists.txt、examples/CMakeLists.txt、ggml/src/ggml-backend-reg.cpp | 他バックエンドと同じビルド選択、静的登録、動的ロード候補の列挙 | 登録ファイルには GGML_USE_KUNLUN、公開ヘッダー、登録関数、ロード候補名のみが残る。デバイス名の比較は行わない。OFF 時の通常ビルドでは SDK・専用試験を含めない |
| ggml/src/ggml-backend-policy.h | デバイスごとの機能照会と借用メタデータの型を一か所で定義 | レジストリが明示的に提供した場合のみ有効。モデルのメタデータは照会中だけ有効 |
| ggml/include/ggml-backend.h、ggml/include/ggml.h、ggml/src/ggml-backend-impl.h | 同期済み集約、グループ・グラフ実行、子デバイスの対応判定、出力配置、融合禁止を表す共通インターフェース | Meta バックエンドと評価コールバック。ノード記述子は実行中だけ借用する |
| ggml/src/ggml-backend.cpp | スケジューラだけが依存待ち・入力コピー・評価コールバック・配置判定の寿命を管理できる | 非アクティブ入力のコピー抑止はデバイスの許可時のみ。分割前に仮の子グラフを解放し、観測対象の融合を禁止 |
| ggml/src/ggml-backend-meta.cpp | 子バッファ・分割情報、配置の仮判定、グラフ UID・実行順を所有する | 子の機能照会で判定用領域を再利用。対応フックがある場合のグループ実行と先頭出力の指定、参加デバイスの診断レベルによる計時 |
| src/llama-backend-policy.{h,cpp}、src/CMakeLists.txt | モデル・ローダー情報を SDK 非依存の形に変換し、フックの寿命を管理 | 選択デバイスの検証、モデルごとの固定スナップショット、ロードとコンテキストのスコープ、コンテキスト制約の受け渡し |
| src/llama.cpp、src/llama-model.{h,cpp} | 明示・自動選択の双方で Meta 生成前にグループを検証。サイズ照会前にモデルを検証する必要がある | 協調実行時の出力複製、埋め込みの配置希望、専有配置の確認、主バッファ確保後・転送前の追加領域予約。未対応時は理由を返す |
| src/llama-graph.{h,cpp}、src/models/llama.cpp | 入力形式が変われば再利用可能なグラフ構造も変わるため | トークン専用入力と混合入力の切替。再利用時は構築時の設定と入力形式を確認。協調実行の出力ゼロ時は最終 KV 書込みまで実行 |
| src/llama-context.{h,cpp} | グラフ配置・再利用、サンプラー、アダプターおよび入力バッチは llama 側が所有する | 対応モデルの一括配置と失敗時の再構築、先頭出力の指定。協調実行では非 Meta 演算、非対応入力と状態出力を拒否 |
| src/llama-kv-cache.cpp | シーケンス操作とバッチ分割は KV キャッシュの責務 | 協調実行で未対応の複製・シフト・位置除算・状態入出力を防ぎ、デバイスが指定する最小 prefill 行数未満の末尾は単一トークンで処理 |

## バックエンドに閉じた責務

- ggml/src/ggml-kunlun/ggml-kunlun.cpp の ordered_pair と validate_group は登録デバイスのポインターと順序、TP・Attention・FFN・group・GLOBAL 量子化の要件を確認する。tp-executor.inc の通信初期化でも同じ関数を使う。旧環境変数は再導入していない。
- snapshot_model、validate_model、validate_context はプロファイルと Split の組合せ、検証済みモデルの層数・ヘッド・全対象テンソル・完全オフロード、均等分割、KV・コンテキスト上限を検査する。データ依存の NMSE は従来どおり転送時に判定する。
- 診断ヘッダーは ggml/src/ggml-kunlun/k200-diag.h。汎用6ファイルのフックを撤去したため、以前の CPU ノード単位・汎用スケジューラ単位の診断イベントは発生しない。バックエンド、専用サンプル、計測ツールでは利用できる。ggml-cpu.c は比較点 f336359 と同一。

## 再確認

- python3 examples/kunlun/test-core-boundary.py で静的検査。デバイス登録と従来のモデルサイズ表記を区別する。
- 実機では XRE と XDNN の共有ライブラリの探索パスを設定し、同スクリプトに --logs 新規出力先 --model GGUF --before 旧ビルド --after 新ビルド を渡す。温度ガード下で逆順、単一デバイス、不均等分割、非対応プロファイル、非対応コンテキストを確認する。通常の PP128・TG8 は時刻だけを除いた Meta イベントの順序、再利用、子グラフ数と CPU 演算数を比較する。--logs だけなら既存ログを再検証する。
- test-env.py、kunlun-config-host、kunlun-config-test --device、test-profiles.py で設定の所有元・グループ拒否・固定時点・ロード拒否を検査する。OFF ビルドは SDK 指定のない独立ディレクトリで作成し、ctest -N の試験名とリンク先を確認する。
