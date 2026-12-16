# Shelf を Strix Halo で使うための移植版

対象は Ryzen AI Max+ 395 内蔵の Radeon 8060S（RDNA 3.5、`gfx1151`、wave32）、Linux x86-64、単一 GPU。基点は [上流 fcfa4da5](https://github.com/kusuriya-labs/shelf/tree/fcfa4da5650e4a4f1542fac0dd06c4f0fdd4b17c)。既存の RDNA4 版と別のビルドにしています。

**確認できたのはクロスコンパイル、リンク、生成コードの検査とホスト側のテストまでです。** Radeon 8060S 上での数値の一致、実モデルの生成、速度、実メモリ量、連続稼働は未検証です。上流の R9700 の速度はこの移植版の推定値にもなりません。既存の推論サーバーの設定を変えたり、モデルを自動で取得したりするスクリプトはありません。

## 1. ビルド

配布 ZIP を展開したら、`CMakeLists.txt` があるディレクトリに移動してください。Git の履歴は不要です。品質検査、量子化、ベンチマークの記録には、作業ツリーなら Git の HEAD、配布 ZIP なら同梱の `.shelf-revision` を使います。これは配布時のコミットを示すもので、展開後の編集内容を保証する値ではありません。

Linux、`gfx1151` 用 ROCm SDK（AMD clang++、デバイスライブラリ、HIP、hipBLASLt など）、ホストの libc++ / libc++abi 23、OpenSSL 開発ヘッダー、CMake、Ninja、Python 3 が必要です。[通常のビルド要件](build.md)も参照してください。GPU がないホストでもビルドできます。検証したのは ROCm 10.2.0、AMD clang 24、libc++ 23.1.8、CMake 4.5.1、Ninja 1.13.2、Python 3.12 です。

ソースのルートから実行します。既存環境と分けた Python 仮想環境を推奨します。以下は依存パッケージの例です。PyTorch はホストテスト用で、Shelf の推論エンジン自体には必要ありません。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'cmake==4.5.1' 'ninja==1.13.2' 'transformers==5.14.1' aiohttp pyyaml numpy scipy safetensors
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
```

`ROCM_PATH` は `lib/llvm/bin/clang++` を含むディレクトリです。未指定ならスクリプトが `rocm-sdk path --root`、`/opt/rocm/core`、`/opt/rocm` の順に探します。以下の環境変数の例は、展開した SDK をシステムに登録せず使う場合を想定しています。インストール先に合わせて読み替えてください。

```bash
export ROCM_PATH=/opt/rocm/core
export SHELF_LIBCXX_LLVM_ROOT=/usr/lib/llvm-23
export PATH="$ROCM_PATH/lib/llvm/bin:$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$SHELF_LIBCXX_LLVM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

JOBS=4 bash scripts/build_strix_halo.sh
python3 scripts/check_strix_halo.py
```

出力先は `build-strix-halo/` です。独自のパスを使うときはビルドスクリプトの第1引数と検査スクリプトの `--build-dir` に同じパスを渡します。生成物は `shelf-compute`、`shelf-bench`、`shelf-server` とテスト群です。

gfx1151 ビルドは指定した ROCm SDK の HIP ヘッダーを、システムの既定ヘッダーより先に参照します。実行ファイルと共有ライブラリは、指定した SDK と libc++ のライブラリディレクトリをビルド時の検索先に含むため、その2か所を `LD_LIBRARY_PATH` に追加する必要はありません。ビルド後も SDK と libc++ は同じ場所に置いてください。初回に選んだ ROCm や古い `hip_DIR` のキャッシュと現在の指定が異なる場合は、新しいビルドディレクトリを使います。

- `-DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151`、Release、HIP Graph 有効、テスト有効、外部モデル必須のオプションテスト無効の専用ビルドです。RDNA4 を含むリストや他のアーキテクチャのビルドディレクトリは使えません。
- `scripts/check_strix_halo.py` は CMake の対象、3 本の CLI、CPU ラベルの全 CTest、生成済み HIP オブジェクトを調べます。テストのスキップや必須検査の欠落は失敗です。検査結果が `GPU tests NOT RUN` で終わるときは GPU の検証は行っていません。
- 既定の RDNA4 ビルドは `gfx1201` のままです。`gfx1200` と `"gfx1201;gfx1200"` も従来どおり指定できます。両世代を試す場合は必ず別のビルドディレクトリを使ってください。

## 2. 対象機での合否確認

**ドライバーや GPU の識別子を偽装しないでください。** `HSA_OVERRIDE_GFX_VERSION` とその派生変数がある場合、実機検証は拒否されます。AMD GPU が複数あるときは、HIP が認識する `gfx1151` の番号を 1 つだけ指定します。DRM の card 番号や NVIDIA の番号とは限りません。

```bash
HIP_VISIBLE_DEVICES=0 python3 scripts/check_strix_halo.py --device
```

まず可視 GPU が1台で、対象の GPU 名と wave サイズに一致することを確認します。その後、追加のモデルファイルが不要な単一 GPU 試験を直列で実行します。WMMA の数値検査はこの試験群に含まれ、失敗しても残りの試験を実行して結果を集計します。GPU なし・違うデバイス・未登録テスト・スキップ・数値不一致は合格になりません。QSA では未来の NaN/Inf が見える位置と隠れる位置の違いを、単一キーでの FP32 数値一致とは別に報告します。Inkling の巻き戻し試験では再実行区間を同じ長さにそろえ、投機なしで同じ位置まで確定した対照と比較します。上流全体の `ctest -L required` は RDNA4 専用の協調実行や GPU-MCU も含むので、この検査と同義ではありません。

実モデルの動作確認はこの後の別工程です。既存サーバーと分け、Shelf が読み込める小さいチェックポイントで短い入力から始めます。`MODEL` に対応する BF16 または Shelf 形式のモデルディレクトリ、`prompt.ids` にそのトークナイザーで得た短い空白区切りのトークン ID を用意した場合の例です。

```bash
HIP_VISIBLE_DEVICES=0 build-strix-halo/shelf-compute \
  --model-dir "$MODEL" --device 0 --input-ids-file prompt.ids \
  --max-seq-len 512 --max-new-tokens 16 --arena-gib auto \
  --temperature 0 --kv-cache-dtype bf16 --no-mtp
```

同じ重み・入力・生成設定で参照エンジンとトークンと logits を照合し、異常値の有無を先に確認します。その後で KV の圧縮、長い入力、並列化、投機デコードを 1 項目ずつ有効にしてください。モデルの規模、量子化方法、キャッシュ条件をそろえずに性能を比較することはできません。

この移植は **GGUF を読めるようにするものではありません**。Strata の GGUF をそのまま渡したり、他の EXL3 を無条件に読み込んだりはできません。Shelf の EXL3-INT8（mul24）等、対象モデル固有の対応形式が必要です。外部量子化ツールとその PyTorch 拡張は今回の検証対象外です。ソースの Git LFS ポインターは重みや画像の実体ではありません。

## 3. 移植の内容と制約

### 行列命令と数値

`include/shelf/core/gpu/wave32_matrix.h` に命令の差をまとめました。既存のカーネルが期待する RDNA4 のフラグメント配置は変えていません。

- RDNA 3.5 は、レーン 0–15 と 16–31 に同じ K=16 の全入力が必要です。前半と後半をレーン間で合わせます。結果の物理行は `2*j+(lane>>4)`、従来の論理行は `j+8*(lane>>4)` なので、第1オペランドを物理行 `p` から論理行 `(p>>1)+8*(p&1)` へ取り直します。これにより初期値 C と累積結果 D の並びを変えずに同じタイルを繰り返し積和できます。
- FP16、BF16、符号付き INT8 には gfx11 系のネイティブ WMMA を使います。FP8 E4M3FN は符号付きゼロ、非正規化数、±448、NaN を区別して FP16 に展開し、FP16 WMMA または dot2 を使います。FP16 の非正規化数をゼロにするオプションは付けないでください。FP8 入力の変換精度と、積和の丸めまで含めたビット一致は別の問題です。
- QSA、paged attention、EXL3、HY4、Inkling などで展開後の生存レジスタを抑えました。生成コードの検査は対象 ISA、wave32、静的 LDS 上限 64 KiB、レジスタの退避とプライベート領域を調べます。実行時の動的 LDS や実効占有率の保証ではありません。

### 実行経路

`gfx1151` では 128 CTA の常駐協調メガカーネルと GPU-MCU を使いません。RDNA4 のバイナリを流用せず、通常の HIP カーネル／HIP Graph に切り替えます。GPU-MCU の環境変数で強制することもできません。複数 GPU、外部 KV 階層、モデルごとの高速化オプションは実機で検証していません。RDNA4 ビルドでは従来のネイティブ FP8 と協調経路を保持します。

### 共有メモリ

`--arena-gib auto` は HIP の空きメモリと Linux の `MemAvailable` を足しません。HIP の余裕分（通常 820 MiB）を除いた容量と、ホストの空き容量から 1/8（最小 2 GiB、最大 16 GiB）の余裕を除いた容量の小さい方を上限とします。見えている cgroup v2 の `memory.max` と `memory.current`、および追加の予約分も考慮します。ホストの空き容量を確認できないときは自動容量をゼロにします。明示指定はこの自動制限を迂回するため注意してください。

システム RAM 128 GB がすべて使えるわけではありません。HIP や GTT の制限、OS、他のプロセス、ホスト側の重み、実行中の追加確保があるため、起動時の余裕はメモリ不足を防ぐ保証ではありません。検証時には自動算出ログ `ARENA Strix Halo:`、`MemAvailable`、スワップの推移も確認してください。

## 4. 一次資料

- [AMD: GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)
- [AMD: WMMA on RDNA 3](https://gpuopen.com/learn/wmma_on_rdna3/) と [RDNA 4 の行列コア](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)
- [AMD: Strix Halo のメモリ構成](https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html)
- [AMD: ROCm 10.2.0](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html)
