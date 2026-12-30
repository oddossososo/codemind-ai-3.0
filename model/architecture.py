"""CodeMind 250B sparse-MoE decoder architecture.

This file defines an architecture, not pretrained weights. Do not instantiate the
250B config on a normal workstation: it requires sharded accelerator memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 65_536
    hidden_size: int = 4_096
    num_layers: int = 48
    num_experts: int = 64
    experts_per_token: int = 2
    expert_intermediate_size: int = 6_530
    max_seq_len: int = 8_192
    rope_theta: float = 1_000_000.0

    def validate(self) -> None:
        if self.hidden_size %  head_count(self.hidden_size):
            raise ValueError("hidden_size must be divisible by the attention head count")
        if not 1 <= self.experts_per_token <= self.num_experts:
            raise ValueError("experts_per_token must be between 1 and num_experts")
        if self.hidden_size % 2:
            raise ValueError("RoPE requires an even hidden size")


def head_count(hidden_size: int) -> int:
    # 32 heads at the 4096-wide target; smaller prototypes remain valid.
    return max(1, hidden_size // 128)


def estimate_parameters(config: ModelConfig) -> int:
    """Exact count for this implementation (tied token/output embeddings)."""
    d, e, f, layers = (
        config.hidden_size,
        config.num_experts,
        config.expert_intermediate_size,
        config.num_layers,
    )
    vocab = config.vocab_size * d
    # Q/K/V/O projections, router, and three bias-free expert projections.
    # Includes the learnable sparse-connection matrix (masked entries still
    # occupy trainable parameters in this implementation).
    per_layer = 5 * d * d + d * e + e * (3 * d * f)
    # One RMSNorm scale per layer plus final RMSNorm.
    norms = (2 * layers + 1) * d
    return vocab + layers * per_layer + norms


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * scale.to(x.dtype)) * self.weight


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    # x: [batch, heads, sequence, head_dim]
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim)
    )
    angles = positions.float().unsqueeze(-1) * inv_freq
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((even * cos[None, None, :, :] - odd * sin[None, None, :, :],
                           even * sin[None, None, :, :] + odd * cos[None, None, :, :]), dim=-1)
    return rotated.flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = head_count(config.hidden_size)
        self.head_dim = config.hidden_size // self.heads
        self.theta = config.rope_theta
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch, seq, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        q, k = apply_rope(q, positions, self.theta), apply_rope(k, positions, self.theta)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(batch, seq, width))


class SparseMoE(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.experts_per_token
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.gate_up_down = nn.ModuleList([
            nn.ModuleDict({
                "gate": nn.Linear(config.hidden_size, config.expert_intermediate_size, bias=False),
                "up": nn.Linear(config.hidden_size, config.expert_intermediate_size, bias=False),
                "down": nn.Linear(config.expert_intermediate_size, config.hidden_size, bias=False),
            }) for _ in range(config.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = x.shape
        flat = x.reshape(-1, original_shape[-1])
        logits = self.router(flat).float()
        weights, indices = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(weights, dim=-1).to(flat.dtype)
        output = torch.zeros_like(flat)

        # Sparse dispatch: each token is evaluated only by its selected experts.
        for expert_id, expert in enumerate(self.gate_up_down):
            token_slots = (indices == expert_id).nonzero(as_tuple=False)
            if token_slots.numel() == 0:
                continue
            token_ids, choice_ids = token_slots[:, 0], token_slots[:, 1]
            tokens = flat.index_select(0, token_ids)
            hidden = F.silu(expert["gate"](tokens)) * expert["up"](tokens)
            contribution = expert["down"](hidden) * weights[token_ids, choice_ids, None]
            output.index_add_(0, token_ids, contribution)

        # Auxiliary router-balancing statistic for training diagnostics.
        probs = F.softmax(logits, dim=-1)
        assignments = F.one_hot(indices, self.num_experts).float().mean(dim=(0, 1))
        importance = probs.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(assignments * importance)
        return output.view(original_shape), balance_loss


class SparseConnections(nn.Module):
    """Learnable sparse feature-to-feature links.

    Each output feature receives a small, fixed set of candidate inputs.
    The masked weights start weak and are updated by normal backpropagation:
    useful links can strengthen while unhelpful links can weaken.
    """
    def __init__(self, width: int, fan_in: int = 8):
        super().__init__()
        if width < 1 or fan_in < 1 or fan_in > width:
            raise ValueError("fan_in must be between 1 and hidden width")
        generator = torch.Generator().manual_seed(1729 + width + fan_in)
        mask = torch.zeros(width, width)
        for output_id in range(width):
            inputs = torch.randperm(width, generator=generator)[:fan_in]
            mask[output_id, inputs] = 1.0
        self.register_buffer("connection_mask", mask)
        self.weight = nn.Parameter(torch.empty(width, width))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.scale = 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multiplication by the fixed mask keeps absent links exactly absent.
        return F.linear(x, self.weight * self.connection_mask) * self.scale


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size)
        self.attention = SelfAttention(config)
        self.moe_norm = RMSNorm(config.hidden_size)
        self.connections = SparseConnections(config.hidden_size, fan_in=min(8, config.hidden_size))
        self.moe = SparseMoE(config)

    def forward(self, x: torch.Tensor, positions: torch.Tensor):
        x = x + self.attention(self.attn_norm(x), positions)
        normalized = self.moe_norm(x)
        x = x + self.connections(normalized)
        moe_out, balance = self.moe(normalized)
        return x + moe_out, balance


class CodeMindMoE(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError("input exceeds configured max_seq_len")
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.embedding(input_ids)
        balance_losses = []
        for layer in self.layers:
            x, balance = layer(x, positions)
            balance_losses.append(balance)
        x = self.final_norm(x)
        # Tied input/output embeddings; avoids a second vocabulary matrix.
        logits = F.linear(x, self.embedding.weight)
        result = {"logits": logits, "router_balance_loss": torch.stack(balance_losses).mean()}
        if labels is not None:
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            result["loss"] = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            ) + 0.01 * result["router_balance_loss"]
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        eos_token_id: int = 258,
    ) -> torch.Tensor:
        """Autoregressively sample tokens, feeding each prediction back as context.

        Set temperature=0 for greedy decoding. The returned tensor includes the
        original prompt followed by generated tokens.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature < 0:
            raise ValueError("temperature cannot be negative")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")
        if input_ids.shape[1] > self.config.max_seq_len:
            input_ids = input_ids[:, -self.config.max_seq_len:]

        was_training = self.training
        self.eval()
        generated = input_ids
        try:
            for _ in range(max_new_tokens):
                context = generated[:, -self.config.max_seq_len:]
                logits = self(context)["logits"][:, -1, :].float()
                if temperature == 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k > 0 and top_k < logits.shape[-1]:
                        threshold = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
                        logits = logits.masked_fill(logits < threshold, float("-inf"))
                    probabilities = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)
                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and torch.all(next_token == eos_token_id):
                    break
        finally:
            self.train(was_training)
        return generated


if __name__ == "__main__":
    cfg = ModelConfig()
    total = estimate_parameters(cfg)
    print(f"Target parameters: {total:,} ({total / 1e9:.6f}B)")
    print(f"Experts selected per token: {cfg.experts_per_token}/{cfg.num_experts}")
    print("Architecture only: pretrained weights do not exist yet.")
