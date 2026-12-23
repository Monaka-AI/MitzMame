# MitzMame
Annotation Support Environment with LLM

## 開発

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[llm,dev]"
.venv/bin/python -m pytest -q
```

- 本物の Monaka MCP に対するテスト：`MITZMAME_MONAKA_CMD="monaka_mcp --model bccwj_core_bigbird_onnx_int8" .venv/bin/python -m pytest -q -m monaka`
- 作業用DB・評価データ（`data/`）はリポジトリに入れない。
- GPU 機（NVIDIA Docker）での大きなモデルの評価と QLoRA の学習：[docker/README.md](docker/README.md)
