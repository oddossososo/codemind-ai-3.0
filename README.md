# CodeMind AI

A coding-focused AI workspace with local browser chat and an independent-model development pipeline.

## Stage 1: 3B training pipeline

Stage 1 uses **Qwen/Qwen2.5-3B-Instruct temporarily with LoRA** to test CodeMind's dataset formatting, category sampling, training loop, and adapter checkpoints. This is a pipeline-development base, not original CodeMind. A LoRA adapter is not a standalone model and still requires the exact Qwen base model.

See [Stage 1 training guide](training/STAGE1_LORA.md).

The four sampling weights are normalized from 50/30/10/20:
- Natural language: 45.45%
- General intelligence: 27.27%
- Safety: 9.09%
- Geometry Dash: 18.18%

## Original CodeMind model

The independent CodeMind architecture and byte tokenizer live in `model/`; the from-scratch prototype trainer is `training/train.py`. Stage 1 does not replace those files or make Qwen the permanent CodeMind model. Original CodeMind weights will only exist after training that architecture from scratch and validating the resulting checkpoint.

## Website

GitHub Pages hosts the frontend. The browser chat runtime is a separate component from the Stage 1 training pipeline; a trained LoRA adapter will not automatically run in the browser. A compatible inference/export path and model hosting are required before connecting a trained model to the chat UI.

## Data and safety

Use reviewed, licensed datasets with source and license metadata. Keep held-out evaluation data separate. Never commit credentials, private personal data, model weights, or large datasets to the source repository.
