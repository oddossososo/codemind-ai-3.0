#!/usr/bin/env python3
"""Train a small, original CodeMind model from reviewed JSONL text.

This is a prototype trainer, not a 250B training system. It uses CodeMind's
own byte tokenizer and does not load Qwen, Hugging Face model weights, or a
third-party model tokenizer. Supply licensed, reviewed training data.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from architecture import CodeMindMoE, ModelConfig, estimate_parameters
from tokenizer import CodeMindTokenizer, VOCAB_SIZE

# Target sampling mix: conversation 30%, reasoning 25%, coding 25%,
# Geometry Dash 10%, safety 10%.
WEIGHTS = {
    "natural_language": 30,
    "general_intelligence": 25,
    "coding": 25,
    "geometry_dash": 10,
    "safety_refusal": 10,
}


def load_records(path: Path):
    pools = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            category, text = row.get("category"), row.get("text")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/codemind-small"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--expert-width", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 4:
        parser.error("steps/batch-size must be positive and seq-len >= 4")
    if args.hidden_size > 1024 or args.layers > 8 or args.experts > 8:
        parser.error("Prototype safety limit exceeded; use a separately engineered distributed implementation for larger runs.")
    if args.hidden_size % 2:
        parser.error("hidden-size must be even")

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
    tokenizer = CodeMindTokenizer()
    pools = load_records(args.data)
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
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
    probabilities = [WEIGHTS[name] / sum(WEIGHTS.values()) for name in categories]
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.output / "tokenizer")

    if rank == 0:
        actual_parameters = sum(parameter.numel() for parameter in model.parameters())
        print(f"CodeMind trainable parameters: {actual_parameters:,}")
        print(f"Architecture estimate: {estimate_parameters(config):,}")
        print("Tokenizer: CodeMind UTF-8 byte tokenizer (259 tokens)")
        print("Normalized sampling:", json.dumps({k: v / sum(WEIGHTS.values()) for k, v in WEIGHTS.items()}))

    model.train()
    for step in range(1, args.steps + 1):
        batch_ids = []
        for _ in range(args.batch_size):
            category = random.choices(categories, weights=probabilities, k=1)[0]
            ids = tokenizer.encode(random.choice(pools[category]))
            ids = ids[:args.seq_len]
            ids += [tokenizer.pad_token_id] * (args.seq_len - len(ids))
            batch_ids.append(ids)
        input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
        labels = input_ids.clone()
        labels[labels == tokenizer.pad_token_id] = -100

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
                "sampling_weights": WEIGHTS, "tokenizer": "CodeMindByteTokenizer-v1",
            }, args.output / f"checkpoint-{step:08d}.pt")

    if rank == 0:
        core = model.module if isinstance(model, DDP) else model
        torch.save({
            "step": args.steps, "model": core.state_dict(),
            "config": config.__dict__, "tokenizer": "CodeMindByteTokenizer-v1",
        }, args.output / "final.pt")
        print(f"Saved final checkpoint to {args.output / 'final.pt'}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
