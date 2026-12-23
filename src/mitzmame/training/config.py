"""学習の設定（configs/train/*.toml）と、学習の口（docs/runbook-qlora.md）

学習のしかたは2通り。どちらも同じ学習データ（training/export.py）と同じ設定ファイルを使う。

- hf ：NVIDIA の GPU。transformers＋PEFT＋TRL、bitsandbytes の 4bit（QLoRA）。GPU 機で使う
- mlx：Apple Silicon。mlx-lm の LoRA（4bit に量子化したモデルに学習させるので QLoRA にあたる）。この Mac で小さく試す

学習した LoRA は、hf なら vLLM（--enable-lora）、mlx なら mlx_lm.server（--adapter-path）で使い、
configs/models.toml に別名を足して、評価（review run）や待ち行列から使う。
"""

from __future__ import annotations

import json
import math
import shlex
import sys
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

BACKENDS = ("hf", "mlx")


class TrainConfigError(ValueError):
    pass


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"   # hf：PEFT の指定。mlx は num_layers で層の数を指定
    num_layers: int = -1                              # mlx：LoRA を付ける層の数（-1 ならすべて）
    mlx_scale: float = 20.0                           # mlx：LoRA の倍率（mlx-lm の scale）


@dataclass
class TrainParams:
    epochs: float = 3
    learning_rate: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    max_seq_len: int = 4096
    warmup_ratio: float = 0.05
    seed: int = 0
    completion_only: bool = True          # 答え（assistant）の部分だけで損失を取る
    gradient_checkpointing: bool = True
    eval_steps: int = 50
    save_steps: int = 100


@dataclass
class QuantConfig:
    """hf だけ（bitsandbytes）"""

    bits: int = 4
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"


@dataclass
class TrainConfig:
    name: str
    backend: str
    base_model: str
    data_dir: Path
    output_dir: Path
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainParams = field(default_factory=TrainParams)
    quant: QuantConfig = field(default_factory=QuantConfig)
    mlx_python: str = ".venv-mlx/bin/python"     # mlx：mlx-lm を入れた Python
    hf_python: str | None = None                 # hf：学習用の Python（省略時は今の Python）
    served_name: str | None = None               # 推論サーバーでの LoRA の名前（省略時は name）

    @classmethod
    def load(cls, path: Path | str) -> "TrainConfig":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        try:
            cfg = cls(name=raw["name"], backend=raw["backend"], base_model=raw["base_model"],
                      data_dir=Path(raw["data_dir"]), output_dir=Path(raw["output_dir"]),
                      lora=LoraConfig(**raw.get("lora", {})), train=TrainParams(**raw.get("train", {})),
                      quant=QuantConfig(**raw.get("quant", {})),
                      mlx_python=raw.get("mlx_python", ".venv-mlx/bin/python"), hf_python=raw.get("hf_python"),
                      served_name=raw.get("served_name"))
        except KeyError as e:
            raise TrainConfigError(f"{path} に {e.args[0]} がありません") from e
        except TypeError as e:
            raise TrainConfigError(f"{path} の項目の誤り：{e}") from e
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.backend not in BACKENDS:
            raise TrainConfigError(f"backend は {BACKENDS} のどれか（{self.backend!r}）")
        if self.backend == "hf" and self.quant.bits not in (4, 8, 16):
            raise TrainConfigError("quant.bits は 4・8・16（16 は量子化しない LoRA）")
        if self.train.batch_size < 1 or self.train.grad_accum < 1:
            raise TrainConfigError("batch_size と grad_accum は 1 以上")

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["data_dir"], d["output_dir"] = str(self.data_dir), str(self.output_dir)
        return d

    @property
    def adapter_dir(self) -> Path:
        return self.output_dir / "adapter"


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def check_data(cfg: TrainConfig) -> dict:
    """学習データがそろっているか確かめ、manifest を返す"""
    for name in ("train.jsonl", "valid.jsonl", "manifest.json"):
        if not (cfg.data_dir / name).exists():
            raise TrainConfigError(f"{cfg.data_dir / name} がありません（mitzmame train export で作る）")
    n_train, n_valid = count_lines(cfg.data_dir / "train.jsonl"), count_lines(cfg.data_dir / "valid.jsonl")
    if cfg.backend == "mlx" and min(n_train, n_valid) < cfg.train.batch_size:
        raise TrainConfigError(f"mlx-lm は1バッチより少ないデータを読めません（学習 {n_train}・検証 {n_valid}、"
                               f"batch_size {cfg.train.batch_size}）。batch_size を下げるか、検証の割合を上げる")
    man = json.loads((cfg.data_dir / "manifest.json").read_text())
    man["lines"] = {"train": n_train, "valid": n_valid}
    return man


def mlx_iters(cfg: TrainConfig, n_train: int) -> int:
    """mlx-lm は回数（iters。1回＝1バッチ）で指定するので、エポック数から換算する"""
    return max(1, math.ceil(n_train * cfg.train.epochs / cfg.train.batch_size))


def mlx_yaml(cfg: TrainConfig, n_train: int) -> str:
    """mlx_lm lora --config に渡す設定（YAML。JSON は YAML として読める）"""
    t, lo = cfg.train, cfg.lora
    conf = {
        "model": cfg.base_model, "train": True, "data": str(cfg.data_dir), "adapter_path": str(cfg.adapter_dir),
        "fine_tune_type": "lora", "num_layers": lo.num_layers, "batch_size": t.batch_size,
        "iters": mlx_iters(cfg, n_train), "grad_accumulation_steps": t.grad_accum, "val_batches": -1,
        "learning_rate": t.learning_rate, "max_seq_length": t.max_seq_len,
        "mask_prompt": t.completion_only, "grad_checkpoint": t.gradient_checkpointing, "seed": t.seed,
        "steps_per_eval": t.eval_steps, "save_every": t.save_steps,
        "lora_parameters": {"rank": lo.r, "scale": lo.mlx_scale, "dropout": lo.dropout},
    }
    return json.dumps(conf, ensure_ascii=False, indent=2) + "\n"


def train_command(cfg: TrainConfig, config_path: Path) -> list[str]:
    """学習を始めるコマンド"""
    if cfg.backend == "mlx":
        return [cfg.mlx_python, "-m", "mlx_lm", "lora", "--config", str(cfg.output_dir / "mlx_lora.yaml")]
    return [cfg.hf_python or sys.executable, "-m", "mitzmame.training.hf_qlora", "--config", str(config_path)]


def serve_hint(cfg: TrainConfig, port: int = 8200) -> str:
    """学習した LoRA を推論サーバーに載せる方法と、models.toml に足す別名"""
    name = cfg.served_name or cfg.name
    if cfg.backend == "mlx":
        cmd = (f"HF_HUB_OFFLINE=1 {shlex.quote(str(Path(cfg.mlx_python).parent / 'mlx_lm.server'))} "
               f"--model {shlex.quote(cfg.base_model)} --adapter-path {shlex.quote(str(cfg.adapter_dir))} "
               f"--host 127.0.0.1 --port {port}")
        model = f"openai/{cfg.base_model}"
        extra = 'api_key = "local"\n'
    else:
        cmd = (f"HF_HUB_OFFLINE=1 vllm serve {shlex.quote(cfg.base_model)} --enable-lora "
               f"--lora-modules {name}={shlex.quote(str(cfg.adapter_dir.resolve()))} --max-lora-rank {cfg.lora.r} "
               f"--host 127.0.0.1 --port {port}")
        model = f"hosted_vllm/{name}"
        extra = ""
    return (f"# 推論サーバー\n{cmd}\n\n# configs/models.toml に足す\n[models.reviewer-{name}]\n"
            f'model = "{model}"\napi_base = "http://127.0.0.1:{port}/v1"\n{extra}destination = "local"\n')


if __name__ == "__main__":  # docker/gpu.sh train-eval が、設定から場所と LoRA の大きさを読む
    _c = TrainConfig.load(sys.argv[1])
    print(f"{_c.base_model}|{_c.output_dir}|{_c.lora.r}")
