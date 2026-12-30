"""Three original CodeMind model profiles.

These are architecture/training configurations, not pretrained checkpoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelProfile:
    id: str
    name: str
    description: str
    hidden_size: int
    layers: int
    experts: int
    top_k: int
    expert_width: int
    max_seq_len: int = 256

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES = {
    "spark": ModelProfile(
        id="codemind-spark",
        name="CodeMind Spark",
        description="Small and fast starter model.",
        hidden_size=128, layers=2, experts=4, top_k=2, expert_width=256,
    ),
    "core": ModelProfile(
        id="codemind-core",
        name="CodeMind Core",
        description="Balanced general-purpose prototype.",
        hidden_size=192, layers=4, experts=4, top_k=2, expert_width=384,
    ),
    "forge": ModelProfile(
        id="codemind-forge",
        name="CodeMind Forge",
        description="Largest experimental coding and reasoning prototype.",
        hidden_size=256, layers=6, experts=8, top_k=2, expert_width=512,
    ),
}


def public_profiles() -> list[dict]:
    return [profile.to_dict() for profile in PROFILES.values()]
