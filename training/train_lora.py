#!/usr/bin/env python3
"""Stage 1: LoRA fine-tuning for the temporary Qwen2.5-3B-Instruct base.

This produces a Qwen adapter, NOT original CodeMind weights. The original
CodeMind-from-scratch trainer remains in training/train.py.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

CATEGORY_WEIGHTS = {
    "natural_language": 50,
    "general_intelligence": 30,
    "safety_refusal": 10,
    "geometry_dash": 20,
}


class CurriculumDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Line {line_no}: expected a JSON object")
                category = row.get("category")
                if category not in CATEGORY_WEIGHTS:
                    raise ValueError(f"Line {line_no}: invalid category {category!r}")
                if not row.get("source") or not row.get("license"):
                    raise ValueError(f"Line {line_no}: source and license are required")
                if "prompt" in row and "response" in row:
                    prompt, response = row["prompt"], row["response"]
                    if not isinstance(prompt, str) or not isinstance(response, str) or not response.strip():
                        raise ValueError(f"Line {line_no}: prompt/response must be strings and response non-empty")
                    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
                    response_ids = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
                    ids = (prompt_ids + response_ids)[:max_length]
                    labels = ([-100] * len(prompt_ids) + response_ids)[:max_length]
                    if all(token == -100 for token in labels):
                        raise ValueError(f"Line {line_no}: response was truncated; increase --max-length")
                else:
                    text = row.get("text")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError(f"Line {line_no}: provide text or prompt plus response")
                    ids = tokenizer(text, truncation=True, max_length=max_length)["input_ids"]
                    labels = ids.copy()
                if len(ids) < 2:
                    continue
                self.rows.append({"input_ids": ids, "labels": labels, "category": category})
        if not self.rows:
            raise ValueError("Dataset contains no usable examples")
        counts = Counter(row["category"] for row in self.rows)
        missing = set(CATEGORY_WEIGHTS) - set(counts)
        if missing:
            raise ValueError("Missing curriculum categories: " + ", ".join(sorted(missing)))
        self.counts = counts

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        width = max(len(row["input_ids"]) for row in batch)
        input_ids, labels, masks = [], [], []
        for row in batch:
            pad = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_token_id] * pad)
            labels.append(row["labels"] + [-100] * pad)
            masks.append([1] * len(row["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/stage1-qwen25-3b-lora"))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--4bit", dest="four_bit", action="store_true",
                        help="Load the frozen base in 4-bit (requires CUDA and bitsandbytes)")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum, args.max_length, args.save_every) < 1:
        parser.error("steps, batch-size, grad-accum, max-length and save-every must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.four_bit and not torch.cuda.is_available():
        parser.error("--4bit requires a CUDA GPU and bitsandbytes")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"device_map": "auto"}
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.four_bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    dataset = CurriculumDataset(args.data, tokenizer, args.max_length)
    weights = [CATEGORY_WEIGHTS[row["category"]] / dataset.counts[row["category"]] for row in dataset.rows]
    sampler = WeightedRandomSampler(weights, num_samples=args.steps * args.batch_size * args.grad_accum,
                                    replacement=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                        collate_fn=CausalCollator(tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.learning_rate)
    device = next(model.parameters()).device
    args.output.mkdir(parents=True, exist_ok=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro_steps = 0
    loss_total = 0.0
    print("Base model:", args.model)
    print("Curriculum counts:", dict(dataset.counts))
    print("Sampling percentages:", {k: round(v / sum(CATEGORY_WEIGHTS.values()) * 100, 2)
                                    for k, v in CATEGORY_WEIGHTS.items()})
    print("This run creates a LoRA adapter for the base model, not standalone CodeMind weights.")

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        loss = output.loss / args.grad_accum
        loss.backward()
        loss_total += output.loss.detach().float().item()
        micro_steps += 1
        if micro_steps % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 10 == 0:
                print(f"step={step}/{args.steps} loss={loss_total / args.grad_accum:.4f}")
            loss_total = 0.0
            if step % args.save_every == 0:
                save_dir = args.output / f"checkpoint-{step:06d}"
                model.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
            if step >= args.steps:
                break

    model.save_pretrained(args.output / "final-adapter")
    tokenizer.save_pretrained(args.output / "final-adapter")
    print("Saved LoRA adapter to", args.output / "final-adapter")


if __name__ == "__main__":
    main()
