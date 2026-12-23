# MitzMame の GPU 機用イメージ（使い方は docker/README.md、ビルドは docker/gpu.sh build）
#   app  ：評価を流す側（mitzmame eval・review・train export）。GPU は使わない
#   train：QLoRA の学習（mitzmame train run）
# モデルを動かす側は、vLLM の公式イメージをそのまま使う（docker/compose.yaml）。
# コーパスの本文とモデルはイメージに入れず、実行のときにマウントする（.dockerignore で入れるものを限っている）。

ARG TRAIN_BASE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

FROM python:3.12-slim-bookworm AS app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
COPY docker/constraints.txt /tmp/constraints.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -c /tmp/constraints.txt '.[llm,dev,api]' huggingface_hub
COPY configs ./configs
COPY tests ./tests
# 入れた版で動くことを、ビルドのときに確かめる
RUN python -m pytest -q -p no:cacheprovider
CMD ["mitzmame", "--help"]

FROM ${TRAIN_BASE} AS train
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
# 元のイメージは OS の Python に torch を入れていて、そのままでは pip install が止まる（PEP 668）。
# 使い捨てのコンテナの中なので、同じ Python に入れてよい
ENV PIP_BREAK_SYSTEM_PACKAGES=1
WORKDIR /work
COPY docker/constraints-train.txt /tmp/constraints.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# torch は元のイメージのもの（CUDA に合う版）を使い、入れ替わっていないことを確かめる
RUN python -c "import torch; print(torch.__version__)" > /tmp/torch.before \
 && pip install -c /tmp/constraints.txt '.[train]' \
 && python -c "import torch; print(torch.__version__)" | diff /tmp/torch.before - \
 && python -c "import trl, peft, bitsandbytes, datasets, accelerate, mitzmame.training.hf_qlora"
COPY configs ./configs
CMD ["mitzmame", "train", "--help"]
