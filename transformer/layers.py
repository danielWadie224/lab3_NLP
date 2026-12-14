import torch
import torch.nn as nn

from transformer.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network: hidden_size -> intermediate_size -> hidden_size."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.ReLU(),
            nn.Linear(intermediate_size, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Single Transformer encoder block: Self-Attention + Add&Norm -> FFN + Add&Norm."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        dropout_prob: float,
        attn_cls: type[nn.Module] = MultiHeadAttention,
    ):
        super().__init__()
        self.self_attn = attn_cls(hidden_size, num_heads)
        self.ffn = FeedForward(hidden_size, intermediate_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor | None = None, return_attentions: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, self_attn_weights = self.self_attn(
            x, x, x, mask=src_mask, return_attention=return_attentions
        )
        x = self.norm1(x + self.dropout1(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x, self_attn_weights


class DecoderLayer(nn.Module):
    """Single Transformer decoder block: Masked Self-Attn -> Cross-Attn -> FFN (each with Add&Norm)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        dropout_prob: float,
        attn_cls: type[nn.Module] = MultiHeadAttention,
    ):
        super().__init__()
        self.self_attn = attn_cls(hidden_size, num_heads)
        self.cross_attn = attn_cls(hidden_size, num_heads)
        self.ffn = FeedForward(hidden_size, intermediate_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.dropout1 = nn.Dropout(dropout_prob)
        self.dropout2 = nn.Dropout(dropout_prob)
        self.dropout3 = nn.Dropout(dropout_prob)

    def forward(
        self,
        x: torch.Tensor,
        enc_out: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self_out, self_attn_weights = self.self_attn(
            x, x, x, mask=tgt_mask, return_attention=return_attentions, is_causal=True
        )
        x = self.norm1(x + self.dropout1(self_out))

        cross_out, cross_attn_weights = self.cross_attn(
            x, enc_out, enc_out, mask=src_mask, return_attention=return_attentions
        )
        x = self.norm2(x + self.dropout2(cross_out))

        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))
        return x, self_attn_weights, cross_attn_weights
