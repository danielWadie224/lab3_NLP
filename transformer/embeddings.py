import torch
import torch.nn as nn


class TransformerEmbedding(nn.Module):
    """Sums token embeddings and learned positional embeddings without dropout."""

    def __init__(self, vocab_size: int, hidden_size: int, max_seq_len: int, pad_token_id: int | None = None):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L)
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}")

        positions = torch.arange(seq_len, device=x.device)  # (L,)
        return self.token_emb(x) + self.pos_emb(positions)  # (B, L, hidden_size)
