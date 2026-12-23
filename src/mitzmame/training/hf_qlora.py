"""QLoRA の学習（NVIDIA の GPU。transformers＋PEFT＋TRL＋bitsandbytes）

    python -m mitzmame.training.hf_qlora --config configs/train/<名前>.toml

ふつうは `mitzmame train run` から呼ぶ。学習データ（train.jsonl・valid.jsonl）は {"messages": [...]} の形で、
最後の assistant の発話（答えの JSON）だけで損失を取る（prompt と completion に分けて TRL に渡す）。
要るもの：pip install -e '.[train]'（torch は GPU の CUDA に合う版を先に入れる）
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import time
from pathlib import Path

from .config import TrainConfig, TrainParams, check_data


def to_prompt_completion(row: dict) -> dict:
    """{"messages": [..., assistant]} → {"prompt": [...], "completion": [assistant]}（TRL の会話の prompt-completion 形）"""
    msgs = row["messages"]
    if not msgs or msgs[-1]["role"] != "assistant":
        raise ValueError("学習データの最後の発話が assistant ではありません")
    return {"prompt": msgs[:-1], "completion": msgs[-1:]}


def warmup_steps(n_train: int, t: TrainParams) -> int:
    """warmup_ratio を回数に直す（transformers 5 で warmup_ratio がなくなったので、どの版でも効く回数で渡す）"""
    per_epoch = math.ceil(math.ceil(n_train / t.batch_size) / t.grad_accum)
    return math.ceil(per_epoch * t.epochs * t.warmup_ratio)


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [to_prompt_completion(json.loads(line)) for line in f if line.strip()]


def _supported(cls, **kwargs) -> dict:
    """TRL の版で名前が変わった引数を、その版にあるものだけ渡す"""
    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    args = ap.parse_args(argv)
    cfg = TrainConfig.load(args.config)
    if cfg.backend != "hf":
        print(f"backend が hf ではありません（{cfg.backend}）", file=sys.stderr)
        return 2
    man = check_data(cfg)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        print("CUDA の GPU が見つかりません。この Mac では backend = \"mlx\" を使ってください", file=sys.stderr)
        return 2
    t, q, lo = cfg.train, cfg.quant, cfg.lora
    dtype = getattr(torch, q.compute_dtype)
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kw: dict = {"torch_dtype": dtype, "device_map": "auto"}
    if q.bits in (4, 8):
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=q.bits == 4, load_in_8bit=q.bits == 8, bnb_4bit_quant_type=q.quant_type,
            bnb_4bit_use_double_quant=q.double_quant, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kw)
    if q.bits in (4, 8):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t.gradient_checkpointing)
    peft_cfg = LoraConfig(r=lo.r, lora_alpha=lo.alpha, lora_dropout=lo.dropout, target_modules=lo.target_modules,
                          task_type="CAUSAL_LM")
    train_ds = Dataset.from_list(load_rows(cfg.data_dir / "train.jsonl"))
    valid_ds = Dataset.from_list(load_rows(cfg.data_dir / "valid.jsonl"))
    sft = SFTConfig(**_supported(
        SFTConfig, output_dir=str(cfg.output_dir / "checkpoints"), num_train_epochs=t.epochs,
        learning_rate=t.learning_rate, per_device_train_batch_size=t.batch_size,
        per_device_eval_batch_size=t.batch_size, gradient_accumulation_steps=t.grad_accum,
        warmup_steps=warmup_steps(len(train_ds), t), lr_scheduler_type="cosine", seed=t.seed, bf16=q.compute_dtype == "bfloat16",
        fp16=q.compute_dtype == "float16", gradient_checkpointing=t.gradient_checkpointing,
        max_length=t.max_seq_len, max_seq_length=t.max_seq_len, completion_only_loss=t.completion_only,
        eval_strategy="steps", evaluation_strategy="steps", eval_steps=t.eval_steps, save_steps=t.save_steps,
        logging_steps=5, report_to=[], save_total_limit=2))
    trainer = SFTTrainer(model=model, args=sft, train_dataset=train_ds, eval_dataset=valid_ds, peft_config=peft_cfg,
                         **_supported(SFTTrainer, processing_class=tok, tokenizer=tok))
    t0 = time.time()
    result = trainer.train()
    metrics = dict(result.metrics) | {f"final_{k}": v for k, v in trainer.evaluate().items()}
    trainer.model.save_pretrained(str(cfg.adapter_dir))
    tok.save_pretrained(str(cfg.adapter_dir))
    summary = {"name": cfg.name, "base_model": cfg.base_model, "backend": "hf", "seconds": round(time.time() - t0, 1),
               "metrics": metrics, "data": man, "gpus": torch.cuda.device_count(),
               "gpu_name": torch.cuda.get_device_name(0)}
    (cfg.output_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(summary, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
