# CodeMind AI

A coding-focused AI workspace with on-device browser inference and an independent-model development pipeline.

## Original CodeMind training

The original prototype uses CodeMind's own sparse-MoE decoder architecture and UTF-8 byte tokenizer. It does not depend on Qwen or Groq for training.

- Starter curriculum: `training/data/starter.jsonl` (23 original CC0-1.0 examples).
- Trainer: `training/train.py`.
- Validation: `training/prepare_data.py`.
- Model tests: `tests/test_codemind.py`.
- GitHub Actions: **Train original CodeMind prototype**.

See [the original training guide](training/ORIGINAL_TRAINING.md). The workflow runs a small CPU training experiment and uploads the checkpoint as an artifact. It is a pipeline proof, not a production-quality assistant or a 250B training run.

## Temporary Stage 1 experiment

The separate [Stage 1 LoRA guide](training/STAGE1_LORA.md) documents an optional Qwen-based data-pipeline experiment. That adapter is not original CodeMind and is not used by the original training workflow.

## Website and Markdown

The browser chat is a separate runtime from the training code. The message renderer supports Markdown headings, emphasis, inline/fenced code, lists, quotes, tables, horizontal rules, and links. A trained checkpoint is not automatically deployed into browser chat.

## Data and safety

Use reviewed, licensed datasets with source and license metadata. Keep held-out evaluation data separate. Never commit credentials, private personal data, model weights, or large datasets to the source repository.

## Geometry Dash data providers

The server's `/api/gd` level-search action uses GDBrowser as its primary source and also queries `dashtools@1.0.8` as a secondary source. DashTools candidates are individually checked against GDBrowser before being returned, so an unverified candidate is never presented as a confirmed level. DashTools is an experimental community library; its server requests run in an isolated worker with a timeout so a failed request cannot take down the main API process.


## Local-first chat

Normal chat runs in the browser with WebGPU through WebLLM and Qwen3 quantized models. Model files are downloaded by the browser on first use and inference runs on the user's device; normal chat does not call the Groq chat endpoint. A compatible browser/device with WebGPU and enough memory is required. Agent Mode and reviewed GitHub edit operations still use backend services. Web search also uses the backend search endpoint, but the resulting answer is generated locally.
