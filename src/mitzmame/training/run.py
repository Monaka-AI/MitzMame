"""学習の実行（mitzmame train run）

出力先（output_dir）に、設定の写し（config.toml）、学習データの manifest、学習の記録（train.log）、
LoRA（adapter/）、結果（result.json）を残す。どの学習データ・どの設定から作った LoRA かを後から追えるようにする。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from .config import TrainConfig, TrainConfigError, check_data, mlx_yaml, serve_hint, train_command

# 学習に使う Python（mlx の仮想環境には mitzmame を入れないので、単独で動くスクリプトにする）で、
# ベースモデルのトークナイザーとチャットテンプレートを使って、例ごとのトークン数を数える
_LENGTH_SCRIPT = r"""
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
out = []
for path in sys.argv[2:]:
    for line in open(path, encoding="utf-8"):
        if line.strip():
            ids = tok.apply_chat_template(json.loads(line)["messages"], tokenize=True)
            out.append(len(ids["input_ids"] if hasattr(ids, "keys") else ids))
print(json.dumps(out))
"""


def token_lengths(cfg: TrainConfig) -> list[int]:
    py = cfg.mlx_python if cfg.backend == "mlx" else (cfg.hf_python or "python")
    files = [str(cfg.data_dir / "train.jsonl"), str(cfg.data_dir / "valid.jsonl")]
    r = subprocess.run([py, "-c", _LENGTH_SCRIPT, cfg.base_model, *files], capture_output=True, text=True)
    if r.returncode != 0:
        raise TrainConfigError(f"トークン数を数えられません（{py}）：{r.stderr.strip().splitlines()[-1:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_lengths(cfg: TrainConfig) -> int:
    """いちばん長い例のトークン数を返す。max_seq_len を超える例があれば止める（切れると答えが消える）"""
    lens = token_lengths(cfg)
    longest = max(lens)
    over = sum(1 for x in lens if x > cfg.train.max_seq_len)
    if over:
        raise TrainConfigError(f"{over} 件が max_seq_len（{cfg.train.max_seq_len}）より長い（最長 {longest} トークン）。"
                               "切れると答えの部分がなくなるので、max_seq_len を上げる")
    return longest


def prepare(cfg: TrainConfig, config_path: Path, length_check: bool = True) -> tuple[list[str], dict]:
    """出力先を用意し、学習のコマンドを返す（まだ流さない）"""
    man = check_data(cfg)
    if length_check:
        man["longest_tokens"] = check_lengths(cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, cfg.output_dir / "config.toml")
    shutil.copyfile(cfg.data_dir / "manifest.json", cfg.output_dir / "data_manifest.json")
    if cfg.backend == "mlx":
        (cfg.output_dir / "mlx_lora.yaml").write_text(mlx_yaml(cfg, man["lines"]["train"]))
    return train_command(cfg, config_path), man


def run(cfg: TrainConfig, config_path: Path, echo=print, length_check: bool = True) -> int:
    """学習を流し、出力を train.log にも残す。終わったら推論サーバーへの載せ方を書く"""
    cmd, man = prepare(cfg, config_path, length_check)
    echo(f"学習データ：学習 {man['lines']['train']}・検証 {man['lines']['valid']}（{cfg.data_dir}）"
         + (f"、最長 {man['longest_tokens']} トークン" if "longest_tokens" in man else ""))
    echo("実行：" + " ".join(cmd))
    t0 = time.time()
    with open(cfg.output_dir / "train.log", "a", encoding="utf-8") as log:
        log.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            echo(line.rstrip("\n"))
        code = proc.wait()
    if code != 0:
        echo(f"学習が失敗しました（終了コード {code}）。{cfg.output_dir / 'train.log'} を見てください")
        return code
    if cfg.backend == "mlx":  # hf は学習の側で result.json を書く
        res = {"name": cfg.name, "base_model": cfg.base_model, "backend": "mlx", "seconds": round(time.time() - t0, 1),
               "data": man}
        (cfg.output_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
    hint = serve_hint(cfg)
    (cfg.output_dir / "serve.txt").write_text(hint)
    echo("\n" + hint)
    return 0
