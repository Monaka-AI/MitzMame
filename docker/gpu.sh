#!/usr/bin/env bash
# GPU 機（NVIDIA Docker）で、大きなモデルの評価と QLoRA の学習を流す。使い方は docker/README.md
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

usage() {
  cat <<'USAGE'
使い方: docker/gpu.sh <コマンド>

 準備
  check              GPU・Docker・設定を確かめる
  build [app|train]  イメージを作る。app は評価に要るもの（app と vLLM の公式イメージ）だけ、
                     train は学習用だけ。省略すると全部
  save <ファイル>    イメージ3つを1つのファイルにまとめる（外に出られない GPU 機へ運ぶとき）
  load <ファイル>    まとめたファイルからイメージを読み込む
  fetch [<組織>/<モデル>]  モデルを取得する（省略時は gpu.env の MODEL_ID）

 評価
  up                 vLLM を起動し、使えるようになるまで待つ
  smoke              3件だけ流して、提案が出るか確かめる（本番の DB には入れない）
  eval [think|nothink|all] [review run の引数…]   判定のある箇所を流す（既定 all）
  compare            比べる表を作る
  all                up → smoke → eval all → compare

 学習
  train [--dry-run]  TRAIN_CONFIG の設定で学習させる
  train-eval         学習の前と後を、test の文書で比べる

 そのほか
  logs / down / shell   vLLM の記録を見る / 止める / app の中に入る
  clean              この機械のバンドル・学習データ・結果を消す（確かめてから）
USAGE
}

die() { echo "エラー：$*" >&2; exit 1; }
say() { echo; echo "== $*"; }

ENV_FILE=docker/gpu.env
if [ -f "$ENV_FILE" ]; then set -a; . "./$ENV_FILE"; set +a; fi
HOST_UID=$(id -u)
HOST_GID=$(id -g)
: "${MODELS_DIR:=/models}" "${MODEL_ID:=}" "${MODEL_REVISION:=main}" "${SERVE_ARGS:=}" "${SERVE_GPUS:=0}"
: "${DATASET:=trial202611-core}" "${RULE_VERSION:=第4版}" "${CONCURRENCY:=4}"
: "${BUNDLE:=data/bundles/$DATASET-eval.sqlite}"
: "${MODEL_ALIAS:=big}"
: "${CUDA_COMPAT_DIR:=}"
: "${TRAIN_CONFIG:=configs/train/qlora-docker.toml}" "${TRAIN_SERVE_ARGS:=}" "${TRAIN_GPUS:=0}"
: "${VLLM_IMAGE:=vllm/vllm-openai:v0.35.0}" "${MITZMAME_TAG:=latest}"
[ -n "${MODEL_NAME:-}" ] || MODEL_NAME=${MODEL_ID##*/}
SERVE_MODEL=$MODEL_NAME
export HOST_UID HOST_GID MODELS_DIR SERVE_MODEL SERVE_ARGS VLLM_IMAGE MITZMAME_TAG
OUT=data/runs/gpu
DB=$OUT/eval.sqlite

# 指定した番号の GPU だけをコンテナに渡す。compose の変数にはリストを書けないので、重ねるファイルを作る。
# コンテナの中では 0 から番号が振り直されるので、CUDA_VISIBLE_DEVICES は設定しない
GPU_FILE=docker/.gpus.$$.yaml
trap 'rm -f "$GPU_FILE"' EXIT

gpu_service() { # gpu_service <サービス> <変数名> <番号,番号…>
  local list ids=${3// /} mounts=()
  [[ $ids =~ ^([0-9]+|(GPU|MIG)-[0-9A-Za-z-]+)(,([0-9]+|(GPU|MIG)-[0-9A-Za-z-]+))*$ ]] ||
    die "$2 は GPU の番号をカンマで区切って書いてください（例：0 か 2,3。今は「$3」）"
  list=$(sed 's/[^,][^,]*/"&"/g; s/,/, /g' <<< "$ids")
  cat <<YAML
  $1:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: [$list]
              capabilities: [gpu]
YAML
  [ -z "$CUDA_COMPAT_DIR" ] || cat <<YAML
    environment:
      NVIDIA_DISABLE_REQUIRE: "true"
      LD_LIBRARY_PATH: /cuda-compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
YAML
  [ -z "$CUDA_COMPAT_DIR" ] || mounts+=("$CUDA_COMPAT_DIR:/cuda-compat:ro")
  # cu129 のイメージの torchcodec は CUDA 13 用で読み込めない（docker/no-torchcodec）
  case $1:$VLLM_IMAGE in
    vllm:*cu129*) mounts+=("$PWD/docker/no-torchcodec:/usr/local/lib/python3.12/dist-packages/torchcodec:ro") ;;
  esac
  if [ ${#mounts[@]} -gt 0 ]; then
    echo "    volumes:"
    printf '      - "%s"\n' "${mounts[@]}"
  fi
}

# 古いドライバのための設定（gpu.env の CUDA_COMPAT_DIR）を確かめる
check_compat() {
  [ -n "$CUDA_COMPAT_DIR" ] || return 0
  case $CUDA_COMPAT_DIR in /*) ;; *) die "CUDA_COMPAT_DIR は / から始まる場所で書いてください（今は $CUDA_COMPAT_DIR）" ;; esac
  [ -e "$CUDA_COMPAT_DIR/libcuda.so.1" ] || die "$CUDA_COMPAT_DIR に libcuda.so.1 がありません（docker/README.md の「ドライバが古いとき」）"
}

dc() {
  check_compat
  {
    echo "services:"
    gpu_service vllm SERVE_GPUS "$SERVE_GPUS"
    gpu_service train TRAIN_GPUS "$TRAIN_GPUS"
  } > "$GPU_FILE"
  docker compose -f docker/compose.yaml -f "$GPU_FILE" "$@"
}
app() { dc run --rm --no-deps -T app "$@"; }

need_env() { [ -f "$ENV_FILE" ] || die "$ENV_FILE がありません。docker/gpu.env.example を写して作ってください"; }

need_model() {
  need_env
  [ -n "$MODEL_NAME" ] || die "gpu.env の MODEL_ID が空です（モデルは依頼者と決めてから書く）"
  [ -f "$MODELS_DIR/$MODEL_NAME/config.json" ] || die "$MODELS_DIR/$MODEL_NAME にモデルがありません（docker/gpu.sh fetch）"
}

# Docker に作らせると root の持ち物になるので、マウントするフォルダを先に作る
mkdirs() { mkdir -p "$OUT" data/train/runs; }

check_bundle() {
  local man sum
  man="${BUNDLE%.sqlite}.json"
  [ -f "$man" ] || die "$man（manifest）がありません。バンドルと一緒に送ってください"
  sum=$(sha256sum "$BUNDLE")
  sum=${sum%% *}
  grep -q "$sum" "$man" || die "バンドルの sha256 が manifest と違います（壊れているか、作ったあとに変わっている）"
}

# バンドルは元のまま残し、写しに結果を書く
need_db() {
  mkdirs
  [ -f "$DB" ] && return 0
  [ -f "$BUNDLE" ] || die "$BUNDLE がありません（mitzmame eval bundle で作って、manifest と一緒に送る）"
  check_bundle
  cp "$BUNDLE" "$DB"
}

record_env() {
  {
    echo "# $(date '+%Y-%m-%d %H:%M:%S')"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo 不明)"
    echo "model: $SERVE_MODEL（別名 $MODEL_ALIAS）"
    echo "取得したコミット: $(head -1 "$MODELS_DIR/$SERVE_MODEL/.cache/huggingface/download/config.json.metadata" 2>/dev/null || echo 不明)"
    echo "SERVE_GPUS=$SERVE_GPUS SERVE_ARGS=$SERVE_ARGS"
    echo "CUDA_COMPAT_DIR=$CUDA_COMPAT_DIR"
    docker image inspect -f '{{.RepoTags}} {{.Id}}' "$VLLM_IMAGE" "mitzmame-app:$MITZMAME_TAG" 2>/dev/null || true
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv 2>/dev/null || true
    nvidia-smi topo -m 2>/dev/null || true
    echo
  } >> "$OUT/environment.txt"
}

up() {
  [ -f "$MODELS_DIR/$SERVE_MODEL/config.json" ] || die "$MODELS_DIR/$SERVE_MODEL にモデルがありません（docker/gpu.sh fetch）"
  mkdirs
  record_env
  say "vLLM を起動します（$SERVE_MODEL、GPU $SERVE_GPUS）。大きなモデルは10分以上かかることがあります"
  if ! dc up -d --wait vllm; then
    # 原因は、最後に出るまとめのエラーより前にあることが多い。全部をファイルに残し、エラーの本文だけを抜き出す
    local log=$OUT/vllm-error.log
    dc logs --no-color vllm > "$log" 2>&1 || true
    tail -n 15 "$log" >&2
    say "エラーの本文（全部の記録：$log）" >&2
    grep -E '([A-Za-z]+(Error|Exception)|out of memory)' "$log" | grep -vE 'Traceback|raise |File "' | cut -c1-600 | awk '!seen[$0]++' | tail -n 8 >&2 || true
    die "vLLM が起動しませんでした（上のエラーと docker/README.md の「うまくいかないとき」を見てください）"
  fi
}

review() { # review <DB> <別名> [引数…]
  local db=$1 model=$2
  shift 2
  app mitzmame review run --db "sqlite:////work/$db" --models-file configs/models.docker.toml --dataset "$DATASET" \
    --model "$model" --prompt choose_v3 --rule-version "$RULE_VERSION" --only-judged --max-rules 3 --max-decisions 3 "$@"
}

smoke() { # smoke <別名…>：接続・考える出力の分け方・出力の上限の誤りを、本番の前に見つける
  local m tmp=$OUT/smoke.sqlite
  need_db
  for m in "$@"; do
    say "試し：$m で3件"
    cp "$DB" "$tmp"
    review "$tmp" "$m" --concurrency 1 --limit 3
    if ! app python -m mitzmame.evaluation.last_run "/work/$tmp"; then
      rm -f "$tmp"
      die "試しの提案に無効なものがあります（上のエラーと docker/README.md を見てください）"
    fi
    rm -f "$tmp"
  done
}

evaluate() {
  local which=${1:-all}
  [ $# -gt 0 ] && shift
  need_db
  case $which in
    think|nothink)
      say "評価：$MODEL_ALIAS-$which"
      review "$DB" "$MODEL_ALIAS-$which" --concurrency "$CONCURRENCY" "$@" ;;
    all)
      [ $# -eq 0 ] || die "引数（--resume など）は、think か nothink を指定したときだけ渡せます"
      evaluate nothink
      evaluate think ;;
    *) die "eval は think・nothink・all のどれか" ;;
  esac
}

compare() {
  need_db
  app mitzmame eval compare --db "sqlite:////work/$DB" --dataset "$DATASET" \
    --subset "人の判定:extra.judgment_source=human" \
    --subset "test・人の判定:split=test,extra.judgment_source=human" \
    --by extra.error_type --by doc.register --out "$OUT/compare.md" "$@"
  say "表：$OUT/compare.md　結果の DB：$DB　環境の記録：$OUT/environment.txt"
}

train_eval() {
  local info base out r m
  need_env
  need_db
  # ホストに新しい Python がなくてもよいように、設定は app の中で読む
  info=$(app python -m mitzmame.training.config "$TRAIN_CONFIG")
  IFS='|' read -r base out r <<< "$info"
  case $base in /models/*) ;; *) die "$TRAIN_CONFIG の base_model は /models/<フォルダ名> にしてください（今は $base）" ;; esac
  case $out in data/train/runs/*) ;; *) die "$TRAIN_CONFIG の output_dir は data/train/runs/ の中にしてください（今は $out）" ;; esac
  [ -d "$out/adapter" ] || die "$out/adapter がありません（docker/gpu.sh train）"
  SERVE_MODEL=${base#/models/}
  SERVE_GPUS=$TRAIN_GPUS
  SERVE_ARGS="$TRAIN_SERVE_ARGS --enable-lora --max-lora-rank $r --lora-modules lora=/adapters/${out#data/train/runs/}/adapter"
  up
  smoke train-lora
  for m in train-base train-lora; do
    say "学習の比較：$m（test の文書だけ）"
    review "$DB" "$m" --split test --concurrency "$CONCURRENCY"
  done
  compare --include-partial
}

# 指定した GPU だけがコンテナに渡るかを確かめる
check_gpus() { # check_gpus <サービス> <変数名> <番号,番号…>
  local want n service=$1
  shift
  want=$(tr ',' '\n' <<< "$2" | grep -c .)
  if ! n=$(dc run --rm --no-deps -T --entrypoint python3 "$service" -c "import torch; n = torch.cuda.device_count(); assert n; [torch.ones(2, device=i).sum().item() for i in range(n)]; print(n)"); then
    echo "× $1=$2：コンテナから GPU を使えません（上のエラー、番号、NVIDIA Container Toolkit、ドライバに合うイメージかを確かめる）"
    return 1
  fi
  if [ "$n" != "$want" ]; then
    echo "× $1=$2：$want 枚のはずが、コンテナから $n 枚見えます"
    return 1
  fi
  echo "$1=$2：コンテナから見える GPU は $n 枚（指定どおり）"
}

check() {
  local ok=0 v name
  command -v docker >/dev/null || die "docker がありません"
  docker info >/dev/null 2>&1 || die "Docker に接続できません（動いているか、docker グループに入っているか）"
  if v=$(docker compose version --short 2>/dev/null); then
    echo "docker compose: $v"
  else
    echo "× docker compose（v2）がありません"; ok=1
  fi
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
    v=$(nvidia-smi | grep -oE 'CUDA[A-Za-z ]*Version *: *[0-9.]+' | grep -oE '[0-9.]+$' | head -1 || true)
    echo "ドライバの CUDA: ${v:-不明}"
    if [ -n "$CUDA_COMPAT_DIR" ]; then
      echo "互換ライブラリ：$CUDA_COMPAT_DIR"
    elif [ -n "$v" ] && [ "$(printf '%s\n12.9\n' "$v" | sort -V | head -1)" != 12.9 ]; then
      echo "！ 12.9 より古いので、公式の vLLM のイメージは動きません。ドライバを更新するか、docker/README.md の「ドライバが古いとき」を見てください"
    elif [ -n "$v" ] && [ "$(printf '%s\n13.2\n' "$v" | sort -V | head -1)" != 13.2 ]; then
      echo "！ 13.2 より古いので、gpu.env の VLLM_IMAGE と TRAIN_BASE の行の # を外してください（今は $VLLM_IMAGE）"
    fi
  else
    echo "× nvidia-smi がありません"; ok=1
  fi
  for name in "$VLLM_IMAGE" "mitzmame-app:$MITZMAME_TAG" "mitzmame-train:$MITZMAME_TAG"; do
    if docker image inspect "$name" >/dev/null 2>&1; then
      echo "イメージ：$name"
    else
      echo "― イメージがまだありません：$name（build か load）"
    fi
  done
  mkdirs
  if docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
    check_gpus vllm SERVE_GPUS "$SERVE_GPUS" || ok=1
  fi
  if docker image inspect "mitzmame-train:$MITZMAME_TAG" >/dev/null 2>&1; then
    check_gpus train TRAIN_GPUS "$TRAIN_GPUS" || ok=1
  fi
  if [ -f "$ENV_FILE" ]; then echo "設定：$ENV_FILE（モデル ${MODEL_NAME:-未定}）"; else echo "― $ENV_FILE がまだありません"; fi
  if [ -f "$BUNDLE" ]; then check_bundle; echo "バンドル：$BUNDLE（sha256 は manifest と同じ）"; else echo "― バンドルがまだありません：$BUNDLE"; fi
  df -h . | tail -1
  return $ok
}

fetch() {
  local id=${1:-$MODEL_ID} rev=$MODEL_REVISION name=$MODEL_NAME
  need_env
  [ -n "$id" ] || die "モデルの名前がありません（モデルは依頼者と決めてから、gpu.env の MODEL_ID に書く）"
  if [ "$id" != "$MODEL_ID" ]; then rev=main; name=${id##*/}; fi
  [ -w "$MODELS_DIR" ] || die "$MODELS_DIR がないか、書き込めません"
  dc run --rm --no-deps -T fetch hf download "$id" --revision "$rev" --local-dir "/models/$name"
}

clean() {
  local d a
  echo "次を消します（元に戻せません）。結果を持ち帰ったか確かめてください："
  for d in data/bundles data/train "$OUT"; do [ ! -e "$d" ] || du -sh "$d"; done
  read -r -p "消すなら yes と入力: " a
  [ "$a" = yes ] || die "消しませんでした"
  dc down
  rm -rf data/bundles data/train "$OUT"
}

cmd=${1:-help}
[ $# -gt 0 ] && shift
case $cmd in
  check) check ;;
  build)
    case ${1:-all} in
      app) dc build app; docker pull "$VLLM_IMAGE" ;;
      train) dc build train ;;
      all) dc build app; docker pull "$VLLM_IMAGE"; dc build train ;;
      *) die "build は app・train のどちらか（省略すると全部）" ;;
    esac ;;
  save)
    [ $# -eq 1 ] || die "save <ファイル>"
    docker save "$VLLM_IMAGE" "mitzmame-app:$MITZMAME_TAG" "mitzmame-train:$MITZMAME_TAG" | gzip -1 > "$1"
    sha256sum "$1" ;;
  load)
    [ $# -eq 1 ] || die "load <ファイル>"
    gzip -dc "$1" | docker load ;;
  fetch) fetch "$@" ;;
  up) need_model; up ;;
  smoke) need_model; smoke "$MODEL_ALIAS-nothink" "$MODEL_ALIAS-think" ;;
  eval) need_model; evaluate "$@" ;;
  compare) compare "$@" ;;
  all) need_model; need_db; up; smoke "$MODEL_ALIAS-nothink" "$MODEL_ALIAS-think"; evaluate all; compare ;;
  train) need_env; mkdirs; dc run --rm --no-deps -T train mitzmame train run "$TRAIN_CONFIG" "$@" ;;
  train-eval) train_eval ;;
  logs) dc logs -f --tail 100 vllm ;;
  down) dc down ;;
  shell) mkdirs; dc run --rm --no-deps app bash ;;
  clean) clean ;;
  help|-h|--help) usage ;;
  *) usage; die "知らないコマンド：$cmd" ;;
esac
