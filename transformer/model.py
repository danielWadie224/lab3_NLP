import torch
import torch.nn as nn

from transformer.attention import MultiHeadAttention, make_causal_mask, make_pad_mask
from transformer.embeddings import TransformerEmbedding
from transformer.layers import DecoderLayer, EncoderLayer


class Transformer(nn.Module):
    """Modular Encoder-Decoder Transformer with learned positional embeddings and weight tying."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_id: int,
        tgt_pad_id: int,
        hidden_size: int = 32,
        intermediate_size: int = 128,
        num_heads: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        max_seq_len: int = 32,
        dropout_prob: float = 0.1,
        attn_cls: type[nn.Module] = MultiHeadAttention,
    ):
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.max_seq_len = max_seq_len

        self.src_embedding = TransformerEmbedding(
            src_vocab_size, hidden_size, max_seq_len, pad_token_id=src_pad_id
        )
        self.tgt_embedding = TransformerEmbedding(
            tgt_vocab_size, hidden_size, max_seq_len, pad_token_id=tgt_pad_id
        )

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    hidden_size, intermediate_size, num_heads, dropout_prob, attn_cls=attn_cls
                )
                for _ in range(num_encoder_layers)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    hidden_size, intermediate_size, num_heads, dropout_prob, attn_cls=attn_cls
                )
                for _ in range(num_decoder_layers)
            ]
        )

        # Output projection with weight tying to the decoder's input token embeddings
        self.output_proj = nn.Linear(hidden_size, tgt_vocab_size, bias=False)
        self.output_proj.weight = self.tgt_embedding.token_emb.weight

    def encode(
        self, src: torch.Tensor, src_mask: torch.Tensor | None = None, return_attentions: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if src_mask is None:
            src_mask = make_pad_mask(src, self.src_pad_id)

        x = self.src_embedding(src)
        enc_attns = []
        for layer in self.encoder_layers:
            x, attn = layer(x, src_mask=src_mask, return_attentions=return_attentions)
            enc_attns.append(attn)
        return x, enc_attns

    def decode(
        self,
        tgt_in: torch.Tensor,
        enc_out: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        src_mask: torch.Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if tgt_mask is None:
            tgt_mask = make_causal_mask(tgt_in, self.tgt_pad_id)

        x = self.tgt_embedding(tgt_in)
        dec_self_attns = []
        dec_cross_attns = []
        for layer in self.decoder_layers:
            x, self_attn, cross_attn = layer(
                x, enc_out, tgt_mask=tgt_mask, src_mask=src_mask,
                return_attentions=return_attentions,
            )
            dec_self_attns.append(self_attn)
            dec_cross_attns.append(cross_attn)

        logits = self.output_proj(x)  # (B, L_tgt, tgt_vocab_size)
        return logits, dec_self_attns, dec_cross_attns

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        return_attentions: bool = False,
    ):
        src_mask = make_pad_mask(src, self.src_pad_id)
        tgt_mask = make_causal_mask(tgt_in, self.tgt_pad_id)

        enc_out, enc_attns = self.encode(
            src, src_mask=src_mask, return_attentions=return_attentions
        )
        logits, dec_self_attns, dec_cross_attns = self.decode(
            tgt_in, enc_out, tgt_mask=tgt_mask, src_mask=src_mask,
            return_attentions=return_attentions,
        )

        if return_attentions:
            attns = {
                "enc_self": enc_attns,
                "dec_self": dec_self_attns,
                "dec_cross": dec_cross_attns,
            }
            return logits, attns
        return logits
