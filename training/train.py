#!/usr/bin/env python3
"""Small-scale CodeMind MoE trainer.

This is a prototype trainer for reduced configs only. It is NOT a 250B trainer:
the current model implementation is not expert-parallel and cannot fit a 250B
model on one device. Supply your own licensed JSONL data and tokenizer.
"""
from __future__ import annotations
import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from architecture import CodeMindMoE, ModelConfig, estimate_parameters

WEIGHTS = {
    "natural_language": 50,
    "general_intelligence": 30,
    "safety_refusal": 10,
    "geometry_dash": 20,
}

def load_records(path: Path):
    pools = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            category = row.get("category")
            text = row.get("text")
            if category not in WEIGHTS or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid category/text on line {line_no}")
            if not row.get("source") or not row.get("license"):
                raise ValueError(f"Missing source/license provenance on line {line_no}")
            pools[category].append(text.strip())
    empty = [name for name in WEIGHTS if not pools[name]]
    if empty:
        raise ValueError("No records for categories: " + ", ".join(empty))
    return pools

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="validated JSONL file")
    p.add_argument("--tokenizer", required=True, help="local tokenizer directory or approved HF model ID")
    p.add_argument("--output", type=Path, default=Path("checkpoints"))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--expert-width", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 2:
        p.error("steps/batch-size must be positive and seq-len >= 2")
    if args.hidden_size > 1024 or args.layers > 8 or args.experts > 8:
        p.error("Prototype safety limit exceeded; use a separately engineered distributed implementation for larger runs.")

    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    else:
        rank, local_rank = 0, 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    pools = load_records(args.data)
    config = ModelConfig(
        vocab_size=len(tokenizer),
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        num_experts=args.experts,
        experts_per_token=args.top_k,
        expert_intermediate_size=args.expert_width,
        max_seq_len=args.seq_len,
    )
    config.validate()
    model = CodeMindMoE(config).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    categories = list(WEIGHTS)
    probabilities = [WEIGHTS[c] / sum(WEIGHTS.values()) for c in categories]
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(f"Prototype parameters: {estimate_parameters(config):,}")
        print("Normalized sampling:", json.dumps({k: v / sum(WEIGHTS.values()) for k, v in WEIGHTS.items()}))

    model.train()
    for step in range(1, args.steps + 1):
        texts = []
        for _ in range(args.batch_size):
            category = random.choices(categories, weights=probabilities, k=1)[0]
            texts.append(random.choice(pools[category]))
        encoded = tokenizer(
            texts, max_length=args.seq_len, truncation=True, padding="max_length",
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        labels = input_ids.clone()
        labels[encoded["attention_mask"].to(device) == 0] = -100
        optimizer.zero_grad(set_to_none=True)
        result = model(input_ids, labels=labels)
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if rank == 0 and (step == 1 or step % 10 == 0):
            print(f"step={step}/{args.steps} loss={result['loss'].item():.4f} router={result['router_balance_loss'].item():.4f}")
        if rank == 0 and step % args.save_every == 0:
            core = model.module if isinstance(model, DDP) else model
            torch.save({
                "step": step, "model": core.state_dict(),
                "optimizer": optimizer.state_dict(), "config": config.__dict__,
                "sampling_weights": WEIGHTS, "tokenizer": args.tokenizer,
            }, args.output / f"checkpoint-{step:08d}.pt")
    if rank == 0:
        core = model.module if isinstance(model, DDP) else model
        torch.save({"step": args.steps, "model": core.state_dict(), "config": config.__dict__},
                   args.output / "final.pt")
    if distributed:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
