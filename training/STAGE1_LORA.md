# Stage 1: 3B LoRA pipeline

Stage 1 uses **Qwen/Qwen2.5-3B-Instruct as a temporary base model** to validate
CodeMind's data pipeline and four-category curriculum. It does not create
independent CodeMind weights. The adapter contains only learned LoRA updates
and must be loaded alongside the exact base-model revision.

The independent CodeMind architecture, byte tokenizer, and from-scratch
prototype trainer remain separate in `model/` and `training/train.py`.

## Data format

Use JSONL with one object per line. Every record needs `category`, `source`,
and `license`. Prefer prompt/response pairs so loss is applied to the answer:

```json
{"prompt":"What is a loop in Python?","response":"A loop repeats a block of code.","category":"general_intelligence","source":"Curated CodeMind example v1","license":"CC0-1.0"}
```

The trainer also accepts `text` records for simple language-model training.
Provide reviewed, licensed material for all four categories. Keep evaluation
examples in a separate file; never train on the held-out test set.

## Install

For a normal LoRA run:

```bash
python -m pip install -r training/requirements-lora.txt
```

For a CUDA/Linux 4-bit QLoRA run, install a compatible PyTorch CUDA build and
bitsandbytes version for that machine. 4-bit mode is optional; it is not
guaranteed to work on CPU, Apple hardware, or every GPU.

## Run a short pipeline test

```bash
python training/train_lora.py --data training-data.jsonl --steps 10 --max-length 256
```

Then run a longer experiment only after the short run completes and the loss,
saved adapter, and held-out evaluations look sensible:

```bash
python training/train_lora.py --data training-data.jsonl --steps 100 --batch-size 1 --grad-accum 8 --max-length 512 --4bit
```

The 3B base model is several gigabytes even when quantized, and training needs
additional memory for activations and runtime buffers. Actual memory and time
depend on GPU, sequence length, batch size, and quantization. A 4-bit model is
not guaranteed to fit in 2.5 GB of total system memory.

## Outputs and transition

The output contains adapter checkpoints, not a merged standalone model. Save
the base model name/revision, training arguments, dataset manifest, and adapter
together so the run is reproducible. Evaluate on held-out coding, reasoning,
Geometry Dash, and safety examples before using it in chat.

This stage is only a pipeline test. Stage 2 can change the base model while
reusing the data format and training loop after compatibility testing. Stage 3
trains CodeMind's own architecture from scratch and produces genuinely original
CodeMind weights.
