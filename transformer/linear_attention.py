"""Linear attention with ELU + 1 and the standard attention projections."""

import torch
import torch.nn.functional as F

from transformer.attention import MultiHeadAttention, make_pad_mask
from transformer.model import Transformer


class MultiHeadLinearAttention(MultiHeadAttention):
    def forward(self, query, key, value, mask=None, return_attention=False, is_causal=False):
        q = F.elu(self._split_heads(self.w_q(query))) + 1
        k = F.elu(self._split_heads(self.w_k(key))) + 1
        v = self._split_heads(self.w_v(value))

        if mask is not None:
            # The final row of a combined causal/padding mask sees all valid keys.
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            valid = mask[..., -1:, :]
            k = k.masked_fill(~valid.transpose(-1, -2), 0)

        if is_causal:
            if q.size(2) != k.size(2):
                raise ValueError("Causal self-attention needs equal query and key lengths")
            # Each position uses only the prefix of key/value outer products.
            kv = (k.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=2)
            numerator = (q.unsqueeze(-2) @ kv).squeeze(-2)
            denominator = (q * k.cumsum(dim=2)).sum(dim=-1, keepdim=True)
        else:
            numerator = q @ (k.transpose(-1, -2) @ v)
            denominator = q @ k.sum(dim=2, keepdim=True).transpose(-1, -2)

        eps = torch.finfo(q.dtype).eps
        context = numerator / denominator.clamp_min(eps)
        output = self.w_o(context.transpose(1, 2).reshape_as(query))

        weights = None
        if return_attention:
            scores = q @ k.transpose(-1, -2)
            if is_causal:
                scores = scores.tril()
            weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(eps)
        return output, weights


class LinearTransformer(Transformer):
    """Use padding masks only. The linear decoder handles causality itself."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, attn_cls=MultiHeadLinearAttention)

    def decode(self, tgt_in, enc_out, tgt_mask=None, src_mask=None, return_attentions=False):
        if tgt_mask is None:
            tgt_mask = make_pad_mask(tgt_in, self.tgt_pad_id)
        return super().decode(tgt_in, enc_out, tgt_mask, src_mask, return_attentions)

    def forward(self, src, tgt_in, return_attentions=False):
        src_mask = make_pad_mask(src, self.src_pad_id)
        enc, enc_self = self.encode(src, src_mask, return_attentions)
        logits, dec_self, cross = self.decode(
            tgt_in, enc, src_mask=src_mask, return_attentions=return_attentions
        )
        if return_attentions:
            return logits, {"enc_self": enc_self, "dec_self": dec_self, "dec_cross": cross}
        return logits
