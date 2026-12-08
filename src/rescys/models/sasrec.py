"""SASRec (Kang & McAuley, 2018): causal self-attention over a user's item sequence.

Implementation notes:
- sequences are LEFT-padded with 0 to ``max_len``; the most recent item is the last column
- positions are counted from the end of the padded window (last column = position 0).
  With a fixed ``max_len`` this is equivalent to the reference implementation's
  absolute positions; it also makes the output independent of extra left padding.
  In training, the hidden state at column j (position L-1-j) predicts item j+1; at
  serving, the current item always sits in the last column (position 0), exactly as
  the last training input does.
- attention is causal and never attends to padding keys; padding outputs are zeroed
- item scores are dot products with the (shared) item embedding table
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from rescys.data.preprocess import PAD
from rescys.models.base import Recommender


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SASRecBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden, eps=1e-8)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden, eps=1e-8)
        self.ffn = PointWiseFeedForward(hidden, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, keep: torch.Tensor):
        q = self.attn_norm(x)
        a, _ = self.attn(q, x, x, attn_mask=attn_mask, need_weights=False)
        x = q + a
        x = self.ffn(self.ffn_norm(x))
        return x * keep


class SASRecNet(nn.Module):
    def __init__(
        self,
        num_items: int,
        max_len: int = 200,
        hidden: int = 50,
        blocks: int = 2,
        heads: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.heads = heads
        self.item_emb = nn.Embedding(num_items + 1, hidden, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(SASRecBlock(hidden, heads, dropout) for _ in range(blocks))
        self.final_norm = nn.LayerNorm(hidden, eps=1e-8)
        self._init_weights()

    def _init_weights(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1 and "norm" not in name:
                nn.init.xavier_normal_(p)
        with torch.no_grad():
            self.item_emb.weight[PAD].zero_()

    def _attn_mask(self, seq: torch.Tensor) -> torch.Tensor:
        """Bool mask ``[B*heads, L, L]``; True = may NOT attend."""
        b, length = seq.shape
        causal = torch.ones(length, length, dtype=torch.bool, device=seq.device).tril()
        key_ok = (seq != PAD).unsqueeze(1)  # [B, 1, L]
        eye = torch.eye(length, dtype=torch.bool, device=seq.device)
        allowed = causal & (key_ok | eye)  # pad queries attend to themselves -> no NaN
        return (~allowed).repeat_interleave(self.heads, dim=0)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """``seq [B, L]`` (left-padded, L <= max_len) -> hidden states ``[B, L, hidden]``."""
        length = seq.size(1)
        if length > self.max_len:
            raise ValueError(f"sequence length {length} > max_len {self.max_len}")
        keep = (seq != PAD).unsqueeze(-1).to(self.item_emb.weight.dtype)
        positions = torch.arange(length - 1, -1, -1, device=seq.device)  # distance from end
        x = self.item_emb(seq) * self.item_emb.embedding_dim**0.5 + self.pos_emb(positions)
        x = self.emb_dropout(x) * keep
        mask = self._attn_mask(seq)
        for block in self.blocks:
            x = block(x, mask, keep)
        return self.final_norm(x)

    def item_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Scores against every item: ``[..., hidden] -> [..., num_items + 1]``."""
        return hidden @ self.item_emb.weight.T

    def pair_logits(self, hidden: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Score specific items: ``hidden [B, L, d]``, ``items [B, L]`` -> ``[B, L]``."""
        return (hidden * self.item_emb(items)).sum(-1)


def pad_left(histories: list[list[int]], max_len: int) -> torch.Tensor:
    """Keep the last ``max_len`` items of each history and left-pad with 0."""
    out = torch.zeros(len(histories), max_len, dtype=torch.long)
    for row, hist in enumerate(histories):
        tail = hist[-max_len:]
        if tail:
            out[row, max_len - len(tail) :] = torch.as_tensor(tail, dtype=torch.long)
    return out


class SASRec(Recommender):
    """``Recommender`` wrapper used for evaluation and serving."""

    name = "sasrec"

    def __init__(self, net: SASRecNet, device: str | torch.device = "cpu") -> None:
        super().__init__(net.num_items)
        self.net = net
        self.device = torch.device(device)
        self.net.to(self.device)

    @torch.no_grad()  # not inference_mode: callers may edit the returned scores in place
    def score(self, histories: list[list[int]]) -> torch.Tensor:
        self.net.eval()
        seq = pad_left(histories, self.net.max_len).to(self.device)
        last = self.net(seq)[:, -1, :]
        return self.net.item_logits(last).float().cpu()

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        net = self.net
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "hparams": {
                    "num_items": net.num_items,
                    "max_len": net.max_len,
                    "hidden": net.item_emb.embedding_dim,
                    "blocks": len(net.blocks),
                    "heads": net.heads,
                    "dropout": net.emb_dropout.p,
                },
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> SASRec:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = SASRecNet(**ckpt["hparams"])
        net.load_state_dict(ckpt["state_dict"])
        return cls(net, device=device)
