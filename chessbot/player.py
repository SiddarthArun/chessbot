"""Inference wrapper that turns a board into a model-chosen legal move."""

from __future__ import annotations

import random

import chess
import torch

from .model import TinyGPT, load_checkpoint
from .rules import BOS_TOKEN, PAD_TOKEN, UNK_TOKEN, encode_history, select_move


class ChessPlayer:
    """A loaded TinyGPT policy that always returns a legal chess move."""

    def __init__(
        self,
        model: TinyGPT,
        vocab: list[str],
        *,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
    ) -> None:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        self.vocab = list(vocab)
        self.index = {token: token_id for token_id, token in enumerate(self.vocab)}
        missing = [
            token
            for token in (PAD_TOKEN, BOS_TOKEN, UNK_TOKEN)
            if token not in self.index
        ]
        if missing:
            raise ValueError(f"vocabulary is missing required tokens: {missing}")

        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.rng = random.Random(seed)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        *,
        device: str | torch.device = "cpu",
        **kwargs: object,
    ) -> "ChessPlayer":
        """Load a checkpoint and wrap it in a legal-move player."""
        model, vocab = load_checkpoint(path, device=device)
        return cls(model, vocab, device=device, **kwargs)

    def choose_move(self, board: chess.Board) -> chess.Move:
        """Choose one of the board's legal moves."""
        history = [move.uci() for move in board.move_stack]
        token_ids = encode_history(
            history, self.index, self.model.config.context_length
        )
        tokens = torch.tensor([token_ids], dtype=torch.long, device=self.device)

        with torch.inference_mode():
            logits, _ = self.model(tokens)

        return select_move(
            board,
            logits[0, -1],
            self.index,
            temperature=self.temperature,
            top_p=self.top_p,
            rng=self.rng,
        )
