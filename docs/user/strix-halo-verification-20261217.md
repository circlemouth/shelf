# Strix Halo（gfx1151）実機検証記録（2026-12-17）

AMD Ryzen AI Max+ 395 / Radeon 8060S（RDNA 3.5、`gfx1151`、Linux x86-64、128 GiB UMA / 100 GiB GTT、単一 GPU）上で、Shelf `port/strix-halo`（基点コミット `1d138e0f5fb9b6bcd7bab1f55a86a4fd5623898f`、隔離 ROCm 10.2.0 / libc++ 23.1.8 ビルド）を用いて `Qwen4-35B-A3B` および `Qwen3.8-Flash-Next` の動作・速度・メモリ消費を実測した記録です。

## 1. 検証環境と共通条件

- GPU: Radeon 8060S（`gfx1151`、単一 GPU、`HIP_VISIBLE_DEVICES=0`）
- ビルド: `scripts/build_strix_halo.sh`（隔離 ROCm `10.2.0` / libc++ `23.1.8`）
- 推論設定: `shelf-server`（`--host 127.0.0.1`、`--max-concurrent-requests 2`、`--max-seq-len 32768`、`temperature=0`、`enable_thinking=false`、PLE 有効）
- メモリ表記: UMA 環境のため RAM と GTT は合算せず、Peak GTT・Peak プロセス RSS・`MemAvailable` 最低値・Swap を個別に記録しています。
- 既知の単体試験差: `scripts/check_strix_halo.py --device` における QSA 単一キーの 1 ULP 差は、未来の NaN/Inf 遮断（合格）と区別して扱っています。今回の実モデル計測では出力破綻・NaN/Inf は確認されませんでした。

## 2. Qwen4-35B-A3B（EXL3-INT8 4bpw + ple-ngram4）

- モデル: `https://huggingface.co/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8`
  - `4bpw`: revision `86c48744a00a46dd9d928aff36b736bb066cf3e4`（18.35 GiB、`SHA256SUMS.txt` 28/28 OK）
  - `ple-ngram4`: revision `1aa74eeb07a63248cc67364b22d2c5827f9acff2`（9.83 GiB、`SHA256SUMS.ngram4.txt` 17/17 OK）
- KV キャッシュ: `--kv-cache-dtype bf16`
- 起動例（基本条件）:

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD HIP_VISIBLE_DEVICES=0 \
  build-strix-halo/shelf-server \
  --model-dir "$MODEL_DIR" \
  --model qwen4-35b-a3b-exl3-4bpw \
  --host 127.0.0.1 --port 19831 \
  --max-concurrent-requests 2 --max-seq-len 32768 \
  --kv-cache-dtype bf16 --no-mtp --no-ngram
```

| 指標 | 基本条件（`--no-mtp --no-ngram`、中央値 [最小–最大]） | MTP 単独追加（`--mtp` 2 drafts、`--no-ngram`） |
| --- | --- | --- |
| コールドロード時間 | `27.28 s` | `26.90 s` |
| メモリ（UMA 合算なし） | Peak GTT `87.24 GiB` / Peak RSS `1,423 MiB` / `MemAvailable` 最低 `8.02 GiB` / Swap `0 B` | GPU Arena `79.73 GiB`（KV `59.75 GiB`、MTP `0.45 GiB`） / Swap `0 B` |
| 短文（~50 tok, 3回）TTFT / Decode | `0.126 s` [`0.110–0.136`] / `38.18 tok/s` [`37.06–43.03`] | 初回疎通(37→4 tok): `0.189 s` / `67.0 tok/s` |
| 通常文（~120 tok, 3回）TTFT / Decode | `0.196 s` [`0.184–0.259`] / `41.68 tok/s` [`41.05–42.96`] | 未実施 |
| ~18.6K 単発（`c=1`, 128生成×3）Prefill / TTFT | `2,234.8 tok/s` [`2,200–2,256`] / `8.31 s` [`8.23–8.44`] | `2,046.8 tok/s` [`2,044–2,048`] / `9.07 s` [`9.07–9.08`] |
| ~18.6K 単発（`c=1`, 128生成×3）Decode / 総計 | `38.90 tok/s` [`35.15–41.71`] / `10.51 s` [`10.44–11.44`] | `50.87 tok/s` [`49.74–51.70`] (+31%) / `11.35 s` [`10.76–11.58`] |
| ~18.8K 2並列（`c=2`, 128生成×3）全完了 / 各枠 Decode | `20.51 s` [`19.71–20.69`] / `23.12 tok/s` [`9.06–37.76`] | 1ラウンド参考: slot1 `17.5 tok/s` / slot2 `42.3 tok/s` |

### 確認された課題（ツール呼び出しスキーマ検証）

- 60件のローカル合成ツール呼び出し評価（`c=1`）では、`tool_json_valid=100%`・プロトコルマーカー漏洩 0件・出力破綻 0件であった一方、整数型パラメータ（`expected integer`）を含むツール呼び出しで 12/60 件（17 イベント）のスキーマ検証エラーが発生しました（`tool_schema_valid=73.8%`）。
- 長文コンテキスト評価（4K / 16K / 32K × `c=1,2`、計 6件）は 6/6 合格（`tool_schema_valid=100%`）でした。

## 3. Qwen3.8-Flash-Next（EXL3-INT8 3.05bpw + ple-ngram4）

- モデル: `https://huggingface.co/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8`
  - `3.05bpw`: revision `38f40ac728ada4d245638a06065fc9a5fe7a9d2c`（48.37 GiB）
  - `ple-ngram4`: revision `fcef86821656567b62a627154af531a0f336506b`（24.44 GiB、`SHA256SUMS.ngram4.txt` 17/17 OK）
- KV キャッシュ: `--kv-cache-dtype rotg4:k4v4`（Flash-Next 既定）
- 起動例（MTP 有効時）:

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD HIP_VISIBLE_DEVICES=0 \
  build-strix-halo/shelf-server \
  --model-dir "$MODEL_DIR" \
  --model qwen38-flash-next-exl3-3.05bpw \
  --host 127.0.0.1 --port 19831 \
  --max-concurrent-requests 2 --max-seq-len 32768 \
  --kv-cache-dtype rotg4:k4v4 --mtp --no-ngram
```

| 指標 | 基本条件（`--no-mtp --no-ngram`、中央値 [最小–最大]） | MTP 単独追加（`--mtp` 2 drafts、`--no-ngram`） |
| --- | --- | --- |
| ロード時間 | `79.51 s`（初回コールド） | `67 s`（OS ページキャッシュ温状態） |
| メモリ（UMA 合算なし） | Peak GTT `87.87 GiB` / Peak RSS `3,230 MiB` / `MemAvailable` 最低 `7.29 GiB` / Swap `0 B` | GTT `88.24 GiB` / `MemAvailable` `7.4 GiB` / Swap `0 B` |
| メモリ計画内訳 | GPU Arena `81.01 GiB`（KV 予算 `32.42 GiB`＝`532万トークン`）、Host PLE `24.44 GiB` | GPU Arena `81.34 GiB`（KV 予算 `31.06 GiB`＝`510万トークン`、MTP ドラフタは FP8 KV） |
| 短文（~40 tok, 3回）TTFT / Decode | `0.195 s` [`0.194–0.196`] / `25.23 tok/s` [`25.01–25.58`] | `0.223 s` [`0.223–0.274`] / `35.57 tok/s` [`35.44–36.72`] (+41%) |
| 通常文（~100 tok, 512生成×3）TTFT / Decode | `0.351 s` [`0.348–0.351`] / `24.42 tok/s` [`24.26–24.60`] | 未実施 |
| 長文単発（`c=1`, 128生成×3）Prefill / TTFT | `18,556 tok`: `1,194.9 tok/s` / `15.53 s` | `13,913 tok`: `1,172.1 tok/s` / `11.87 s` |
| 長文単発（`c=1`, 128生成×3）Decode / 総計 | `25.74 tok/s` [`25.12–25.74`] / `19.27 s` | `41.12 tok/s` [`36.96–44.97`] (+60%) / `14.96 s` |
| 長文 2並列（`c=2`, `18,788 tok`×2×3） | 全完了 `35.90 s` [`35.81–36.07`] / 各枠 Decode `13.79 tok/s` [`6.41–21.67`] | 未実施 |

## 4. まとめと残課題

- **単一 GPU（`gfx1151`）での安定動作**: `Qwen4-35B-A3B`（4bpw + BF16 KV）および `Qwen3.8-Flash-Next`（3.05bpw + `rotg4:k4v4` KV）ともに、128 GiB UMA 環境で Swap 0 B・出力破綻ゼロで動作しました。
- **MTP の効果**: `gfx1151` 単体でも MTP（2 drafts）により、Qwen4 で +31%（`38.9 → 50.9 tok/s`）、Flash-Next で +41〜60%（`25.7 → 41.1 tok/s`、最大 `45.0 tok/s`）のデコード高速化を確認しました。
- **今後の課題**:
  1. `qwen4` 系ツール呼び出しパーサにおける整数型パラメータの型変換／スキーマ適合性の修正。
  2. 長文高並列時や高受理タスクにおけるデコード上限の引き上げ（DFlash2 等への対応検討）。
