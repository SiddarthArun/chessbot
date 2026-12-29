"""A small GPT-style transformer that predicts the next chess move token."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_FORMAT = "chessbot-tinygpt-v1"


@dataclass(frozen=True)
class GPTConfig:
    """Network shape. These values are stored inside every checkpoint."""

    vocab_size: int
    context_length: int = 512
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where a token can only see earlier tokens."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        # True means "may attend". The lower triangle keeps the future hidden.
        mask = torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        self.register_buffer("causal_mask", mask.tril(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        q, k, v = self.qkv(x).split(channels, dim=2)

        # (batch, length, channels) -> (batch, heads, length, head_size)
        head_size = channels // self.n_head
        q = q.view(batch, length, self.n_head, head_size).transpose(1, 2)
        k = k.view(batch, length, self.n_head, head_size).transpose(1, 2)
        v = v.view(batch, length, self.n_head, head_size).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self.causal_mask[:length, :length],
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.dropout(self.proj(attended))


class MLP(nn.Module):
    """The position-wise feed-forward network inside each transformer block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc(x))
        return self.dropout(self.proj(x))


class Block(nn.Module):
    """A pre-normalized transformer block: attention, then feed-forward."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_attn = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_mlp = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_attn(x))
        x = x + self.mlp(self.ln_mlp(x))
        return x


class TinyGPT(nn.Module):
    """Decoder-only transformer language model over chess move tokens."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if config.context_length <= 0:
            raise ValueError("context_length must be positive")

        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.context_length, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Input and output embeddings share weights, as in GPT-2.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # Residual output projections start smaller so stacked blocks are stable.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, parameter in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        """Number of trainable parameters, counting tied weights once."""
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return next-token logits and, if targets are given, cross-entropy loss.

        ``idx`` has shape (batch, sequence). ``targets`` must have the same
        shape; positions with target ``-100`` are ignored (padding).
        """
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch, sequence)")
        batch, length = idx.shape
        if length == 0:
            raise ValueError("sequence must contain at least one token")
        if length > self.config.context_length:
            raise ValueError(
                f"sequence length {length} exceeds context length "
                f"{self.config.context_length}"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")

        positions = torch.arange(length, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_final(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss


def save_checkpoint(
    path: str | Path,
    model: TinyGPT,
    vocab: Sequence[str],
) -> None:
    """Write weights, model shape, and move vocabulary into one file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "config": asdict(model.config),
        "vocab": list(vocab),
        "model_state": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[TinyGPT, list[str]]:
    """Load a checkpoint saved by :func:`save_checkpoint`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a chessbot TinyGPT checkpoint")

    vocab = payload.get("vocab")
    config_data = payload.get("config")
    state = payload.get("model_state")
    if not isinstance(vocab, list) or not isinstance(config_data, dict):
        raise ValueError(f"{path} is missing its vocabulary or model config")
    if not isinstance(state, dict):
        raise ValueError(f"{path} is missing its model weights")

    config = GPTConfig(**config_data)
    if config.vocab_size != len(vocab):
        raise ValueError("checkpoint vocabulary size does not match its config")

    model = TinyGPT(config)
    model.load_state_dict(state)
    model.to(torch.device(device))
    model.eval()
    return model, list(vocab)
