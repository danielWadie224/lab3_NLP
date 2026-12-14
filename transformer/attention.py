import math
import torch
import torch.nn as nn


def make_pad_mask(seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """Returns (B, 1, 1, L) boolean mask: True for real tokens, False for <pad>."""
    return (seq != pad_token_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(tgt: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """Returns (B, 1, L_tgt, L_tgt) boolean mask combining causal look-ahead and <pad> masks."""
    L = tgt.size(1)
    pad_mask = make_pad_mask(tgt, pad_token_id)  # (B, 1, 1, L)
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=tgt.device))  # (L, L)
    return pad_mask & causal.unsqueeze(0).unsqueeze(0)


class MultiHeadAttention(nn.Module):
    """Vectorized Multi-Head Scaled Dot-Product Attention (no dropout on attention weights)."""

    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.w_q = nn.Linear(hidden_size, hidden_size)
        self.w_k = nn.Linear(hidden_size, hidden_size)
        self.w_v = nn.Linear(hidden_size, hidden_size)
        self.w_o = nn.Linear(hidden_size, hidden_size)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, hidden_size) -> (B, num_heads, L, head_dim)
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_q, _ = query.shape

        q = self._split_heads(self.w_q(query))  # (B, H, L_q, d_k)
        k = self._split_heads(self.w_k(key))    # (B, H, L_k, d_k)
        v = self._split_heads(self.w_v(value))  # (B, H, L_k, d_k)

        # Scaled dot-product scores: (B, H, L_q, L_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)  # (B, H, L_q, L_k)
        context = torch.matmul(attn_weights, v)       # (B, H, L_q, d_k)

        # Concatenate heads back to (B, L_q, hidden_size) and project
        context = context.transpose(1, 2).contiguous().view(B, L_q, self.hidden_size)
        output = self.w_o(context)
        return output, attn_weights if return_attention else None
