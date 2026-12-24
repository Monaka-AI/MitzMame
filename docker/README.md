# GPU 機（NVIDIA Docker）での評価と学習

大きなモデルの評価（考える／考えない）と QLoRA の学習を、`docker/gpu.sh` のコマンドで流します。GPU 機に Python や CUDA のライブラリを入れる必要はありません。

| イメージ | 中身 | GPU |
|---|---|---|
| `vllm/vllm-openai:v0.35.0`（公式のまま） | モデルを動かす | 使う |
| `mitzmame-app` | 評価を流す・表を作る（`mitzmame` のコマンド一式） | 使わない |
| `mitzmame-train` | QLoRA の学習（PyTorch＋transformers＋PEFT＋TRL＋bitsandbytes） | 使う |

## データの扱い

- **イメージにコーパスの本文とモデルは入りません。** 入れるものを `.dockerignore` で限っていて、データは実行のときにマウントします。
- 本文を扱うコンテナ（vllm・app・train）は、**外のネットワークに出られません**（`internal` のネットワーク。ポートも公開しない）。外に出るのはモデルを取得する `fetch` だけで、`fetch` には `data/` をマウントしません。
- バンドルと学習データを GPU 機に置く前に、データの持ち主の許可と、組織の管理する機械であることを確かめます。送るのは SSH（scp）だけ、終わったら `docker/gpu.sh clean` で消します。

## 要るもの

- NVIDIA ドライバ、Docker、Docker Compose v2、buildx 0.17.0 以上、NVIDIA Container Toolkit（`docker run --gpus all` が使えること）
- ディスク：イメージの取得で約 15GB（圧縮時。展開すると数倍）と、モデルの分（30B 級の BF16 で約 60GB）
- x86_64 の Linux

## 準備

```bash
git clone -b feature/mcp-reviewer https://github.com/Monaka-AI/MitzMame.git
```

```bash
cd MitzMame && cp docker/gpu.env.example docker/gpu.env
```

`docker/gpu.env` を直します。モデルは、取得する前に依頼者と決めます。

| 項目 | 書くこと |
|---|---|
| `MODELS_DIR` | モデルを置くフォルダ（自分が書き込めること） |
| `MODEL_ID` | Hugging Face の名前 |
| `MODEL_ALIAS` | 結果に付く名前。`gemma4`・`qwen38` は用意済み。ほかのモデルは `big` にするか、`configs/models.docker.toml` に `<名前>-think`・`<名前>-nothink` を足す |
| `SERVE_GPUS` | 評価で使う GPU の番号（`nvidia-smi` の番号）。2枚なら `0,1` にして、`SERVE_ARGS` に `--tensor-parallel-size 2` を足す |
| `TRAIN_GPUS` | 学習と `train-eval` で使う GPU の番号 |
| `SERVE_ARGS` の `--reasoning-parser` | モデルに合うもの（モデルカードと vLLM の説明で確かめる） |

考える出力の切り替え方と温度は、`configs/models.docker.toml` の `<MODEL_ALIAS>-think`・`<MODEL_ALIAS>-nothink` に書きます。

```bash
docker/gpu.sh check
```

「ドライバの CUDA」が 13.2 より古いときは、`gpu.env` の `VLLM_IMAGE` と `TRAIN_BASE` の行の `#` を外してから、イメージを作ります。

```bash
docker/gpu.sh build
```

評価だけを行うなら、学習用のイメージは要りません。`docker/gpu.sh build app` で、`mitzmame-app` と vLLM のイメージだけを用意します。

もう一度 `docker/gpu.sh check` を流し、`SERVE_GPUS`（学習もするなら `TRAIN_GPUS` も）に「指定どおり」と出れば準備できています。

コンテナには、指定した番号の GPU だけを渡します（Docker の `device_ids`）。ほかの GPU はコンテナから見えません。コンテナの中では 0 から番号が振り直されるので、vLLM の記録に出る番号は `nvidia-smi` の番号と違うことがあります。割り当ては `gpu.sh` が作るので、`docker compose` を直接使わず、`gpu.sh` から起動してください。

### ドライバが古いとき

一番よいのは、ドライバの更新です（580 系以上）。更新できないときだけ、次の方法を使います。**NVIDIA も vLLM も想定していない組み合わせ**で、動くかは GPU とドライバによります。ドライバ 470.74（CUDA 11.4）と RTX A6000 で、GPU の計算が通ることまで確かめました。

1. `gpu.env` の `VLLM_IMAGE` と `TRAIN_BASE` の行の `#` を外します。
2. NVIDIA の CUDA 12.8 のイメージから、互換ライブラリを取り出します（場所は読み替えます）。

```bash
mkdir -p /data/cuda-compat-12.8
```

```bash
docker run --rm --network none --entrypoint tar nvidia/cuda:12.8.1-base-ubuntu22.04 -C /usr/local/cuda/compat -ch . | tar -x -C /data/cuda-compat-12.8
```

3. `gpu.env` に `CUDA_COMPAT_DIR=/data/cuda-compat-12.8` を書きます。vLLM と学習のコンテナが、このライブラリを使います。

### GPU 機が外に出られないとき

外に出られる x86_64 の Linux 機で `build` と `fetch` を済ませ、まとめて運びます。

```bash
docker/gpu.sh save mitzmame-images.tar.gz
```

```bash
docker/gpu.sh load mitzmame-images.tar.gz
```

モデルは、`MODELS_DIR` のフォルダをそのまま写します。

## 評価

評価用のデータをまとめたバンドル（`mitzmame eval bundle` で作る `.sqlite` と `.json` の2つ）を `data/bundles/` に置き、モデルを取得して流します。

```bash
docker/gpu.sh fetch
```

```bash
docker/gpu.sh all
```

`all` は、vLLM の起動 → 3件の試し → 80 箇所（考えない・考える）→ 表の作成を続けて行います。試しで無効な提案が出たら、本番を流さずに止まります。時間がかかるので、`tmux` などの中で流します。

1つずつ流すときは `up`・`smoke`・`eval think`・`eval nothink`・`compare`。途中で止まった評価は、表示された実行 ID で続きから流せます。

```bash
docker/gpu.sh eval think --resume <実行 ID>
```

結果は `data/runs/gpu/` にできます。

| ファイル | 中身 |
|---|---|
| `compare.md` | 比べる表 |
| `eval.sqlite` | 提案と LLM の応答の記録。持ち帰って `mitzmame eval merge-runs` で取り込む（バンドルは元のまま残る） |
| `environment.txt` | GPU・ドライバ・イメージ・モデルの版・vLLM の引数 |

評価するモデルを替えるときは、`gpu.env` の `MODEL_ID`・`MODEL_ALIAS`・`SERVE_GPUS`・`SERVE_ARGS` を直して、`fetch` と `all` を流します。結果は同じ `eval.sqlite` に足され、`compare.md` では別名（`gemma4-think`・`qwen38-think` など）で並びます。`MODEL_ALIAS` を直し忘れると、前のモデルの名前で記録されるので注意します。

## 学習（QLoRA）

学習データ（`mitzmame train export` で作ったフォルダ）を `data/train/` に、評価に使うバンドルを `data/bundles/` に置きます。設定は `configs/train/qlora-docker.toml`（ベースモデルは依頼者と決める）。

```bash
docker/gpu.sh fetch llm-jp/llm-jp-4.1-8b-instruct
```

評価の vLLM が動いていると GPU のメモリが足りなくなるので、先に止めます。

```bash
docker/gpu.sh down
```

```bash
docker/gpu.sh train --dry-run
```

```bash
docker/gpu.sh train
```

学習の前と後を、test の文書だけで比べます（vLLM の起動から表の作成まで）。

```bash
docker/gpu.sh train-eval
```

学習した LoRA は、学習データと同じ区分で扱います。

## うまくいかないとき

| 症状 | 対処 |
|---|---|
| `check` で「コンテナから GPU を使えません」 | 番号が `nvidia-smi` にあるか確かめる。NVIDIA Container Toolkit を入れて Docker を再起動する。ドライバが古ければ、`gpu.env` のイメージを替えるか、「ドライバが古いとき」を見る |
| 手で `docker run` すると `CPU dispatcher tracer already initlized` や `pthread_create failed` が出る | 既定のランタイムが古い `nvidia` になっている（`docker info` の Default Runtime）。`--runtime runc --gpus device=<番号>` を付ける。`gpu.sh` は、いつも `runc` を使う |
| vLLM が `libtorchcodec_image.so` を読み込めずに止まる | イメージに CUDA の版が違う `torchcodec` が入っている（`v0.32.0-cu129` で確認）。名前に `cu129` を含むイメージでは、`gpu.sh` がこの部品を外して起動する。文字だけの評価には影響しない |
| vLLM が `max_num_seqs (256) exceeds available Mamba cache blocks` で止まる | `SERVE_ARGS` に `--max-num-seqs 16` を足す（Qwen3.8 で確認。`CONCURRENCY` より大きければよい） |
| vLLM の起動が30分で打ち切られる | `gpu.env` に `VLLM_START_PERIOD=3600s` を書く |
| vLLM がメモリ不足で起動しない | `--max-model-len` を下げる、4bit のモデルにする、GPU を2枚にする。ほかの人が使っていないか `nvidia-smi` で見る |
| `smoke` が「JSON として読めません」で止まる | `--reasoning-parser` がモデルに合っていない。だめなら `configs/models.docker.toml` に `structured_output = false` を足す |
| `smoke` が「出力の上限（max_tokens）に達し」で止まる | 考えすぎなら、`configs/models.docker.toml` の `reasoning_effort`（対応するモデルだけ）を下げるか、`thinking_token_budget`（考える分の上限）を付ける。それでも足りなければ `max_tokens` と `--max-model-len` を増やす |
| バンドルの sha256 が manifest と違う | 送る途中で壊れたか、バンドルを作ったあとで使った。`mitzmame eval bundle --force` で作り直して送る |

`configs/` を直しただけなら `build` は要りません。`src/` を直したときは `build` し直します。
