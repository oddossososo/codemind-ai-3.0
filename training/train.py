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
from profiles import PROFILES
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


def build_token_streams(pools, tokenizer, seq_len, seed):
    """Create deterministic per-category streams with a held-out validation tail."""
    rng = random.Random(seed)
    train_streams, val_streams = {}, {}
    for category, records in pools.items():
        shuffled = list(records)
        rng.shuffle(shuffled)
        split = max(1, int(len(shuffled) * 0.9))
        if len(shuffled) > 1:
            split = min(split, len(shuffled) - 1)
        train_records, val_records = shuffled[:split], shuffled[split:]
        if not val_records:
            val_records = train_records[-1:]
        def encode_rows(rows):
            stream = []
            for text in rows:
                stream.extend(tokenizer.encode(text))
            return stream
        train_streams[category] = encode_rows(train_records)
        val_streams[category] = encode_rows(val_records)
        if len(train_streams[category]) < 2 or len(val_streams[category]) < 2:
            raise ValueError(f"Not enough tokens for {category} train/validation split")
    return train_streams, val_streams


def sample_batch(streams, categories, probabilities, batch_size, seq_len, device):
    rows = []
    for _ in range(batch_size):
        category = random.choices(categories, weights=probabilities, k=1)[0]
        stream = streams[category]
        if len(stream) <= seq_len:
            chunk = list(stream)
        else:
            start = random.randrange(0, len(stream) - seq_len)
            chunk = stream[start:start + seq_len]
        chunk = chunk[:seq_len]
        chunk += [CodeMindTokenizer.pad_token_id] * (seq_len - len(chunk))
        rows.append(chunk)
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def evaluate(model, streams, categories, probabilities, batch_size, seq_len, device, batches=8):
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(batches):
            tokens = sample_batch(streams, categories, probabilities, batch_size, seq_len, device)
            labels = tokens.clone()
            labels[labels == CodeMindTokenizer.pad_token_id] = -100
            losses.append(float(model(tokens, labels=labels)["loss"].item()))
    finally:
        model.train(was_training)
    return sum(losses) / max(1, len(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/codemind-small"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="spark")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--experts", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--expert-width", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    profile = PROFILES[args.profile]
    args.seq_len = args.seq_len or profile.max_seq_len
    args.hidden_size = args.hidden_size or profile.hidden_size
    args.layers = args.layers or profile.layers
    args.experts = args.experts or profile.experts
    args.top_k = args.top_k or profile.top_k
    args.expert_width = args.expert_width or profile.expert_width
    if args.seq_len < 4:
        parser.error("seq-len must be >= 4")\n    if args.hidden_size > 1024 or args.layers > 8 or args.experts > 8:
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
    train_streams, val_streams = build_token_streams(pools, tokenizer, args.seq_len, args.seed)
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
        print(f"Model profile: {profile.name} ({profile.id})")\n        print(f"CodeMind trainable parameters: {actual_parameters:,}")
        print(f"Architecture estimate: {estimate_parameters(config):,}")
        print("Objective: causal next-token prediction over packed UTF-8 token streams")
        print("Tokenizer: CodeMind UTF-8 byte tokenizer (259 tokens)")
        print("Normalized sampling:", json.dumps({k: v / sum(WEIGHTS.values()) for k, v in WEIGHTS.items()}))

    model.train()
    for step in range(1, args.steps + 1):
        input_ids = sample_batch(train_streams, categories, probabilities,
                                 args.batch_size, args.seq_len, device)
        labels = input_ids.clone()
        labels[labels == tokenizer.pad_token_id] = -100

        optimizer.zero_grad(set_to_none=True)
        result = model(input_ids, labels=labels)
        result["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if rank == 0 and (step == 1 or step % 10 == 0):
            print(f"step={step}/{args.steps} train_loss={result['loss'].item():.4f} router={result['router_balance_loss'].item():.4f}")
        should_evaluate = args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps)
        if should_evaluate:
            if distributed:
                dist.barrier()
            if rank == 0:
                core = model.module if isinstance(model, DDP) else model
                val_loss = evaluate(core, val_streams, categories, probabilities,
                                    args.batch_size, args.seq_len, device, args.eval_batches)
                print(f"step={step} validation_loss={val_loss:.4f} perplexity={torch.exp(torch.tensor(val_loss)).item():.2f}")
            if distributed:
                dist.barrier()
        if rank == 0 and args.save_every > 0 and step % args.save_every == 0:
            core = model.module if isinstance(model, DDP) else model
            torch.save({
                "step": step, "model": core.state_dict(),
                "optimizer": optimizer.state_dict(), "config": config.__dict__,
                "sampling_weights": WEIGHTS, "profile": args.profile, "tokenizer": "CodeMindByteTokenizer-v1",
            }, args.output / f"checkpoint-{step:08d}.pt")

    if rank == 0:
        core = model.module if isinstance(model, DDP) else model
        torch.save({
            "step": args.steps, "model": core.state_dict(),
            "config": config.__dict__, "profile": args.profile, "tokenizer": "CodeMindByteTokenizer-v1",
        }, args.output / "final.pt")
        print(f"Saved final checkpoint to {args.output / 'final.pt'}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
