"""French-to-English Bi-LSTM with additive attention."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    def __init__(self, vocab_size, pad_id, embedding_size, hidden_size, dropout):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embedding_size, hidden_size, batch_first=True, bidirectional=True)
        self.hidden_bridge = nn.Linear(2 * hidden_size, hidden_size)
        self.cell_bridge = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, src):
        mask = src.ne(self.pad_id)
        lengths = mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(
            self.dropout(self.embedding(src)), lengths, batch_first=True, enforce_sorted=False
        )
        packed_memory, (hidden, cell) = self.lstm(packed)
        memory, _ = pad_packed_sequence(
            packed_memory, batch_first=True, total_length=src.size(1)
        )
        # Direction order is forward, backward. Each bridge initializes one decoder state.
        hidden = self.hidden_bridge(torch.cat(tuple(hidden), dim=-1)).unsqueeze(0)
        cell = self.cell_bridge(torch.cat(tuple(cell), dim=-1)).unsqueeze(0)
        return memory, mask, (hidden, cell)


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.memory_projection = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.query_projection = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, query, memory, projected_memory, mask):
        scores = self.score(
            torch.tanh(projected_memory + self.query_projection(query).unsqueeze(1))
        ).squeeze(-1)
        weights = scores.masked_fill(~mask, float('-inf')).softmax(dim=-1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, pad_id, embedding_size, hidden_size, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attention = AdditiveAttention(hidden_size)
        self.lstm = nn.LSTM(embedding_size + 2 * hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(embedding_size + 3 * hidden_size, vocab_size)

    def forward(self, previous_ids, state, memory, projected_memory, mask):
        embedding = self.dropout(self.embedding(previous_ids))
        context, weights = self.attention(state[0][-1], memory, projected_memory, mask)
        decoder_input = torch.cat((embedding, context), dim=-1).unsqueeze(1)
        output, state = self.lstm(decoder_input, state)
        features = torch.cat((output.squeeze(1), context, embedding), dim=-1)
        return self.output(self.dropout(features)), state, weights


class LSTMTranslator(nn.Module):
    def __init__(
        self, src_vocab_size, tgt_vocab_size, src_pad_id, tgt_pad_id,
        embedding_size=256, hidden_size=512, dropout=0.3, max_seq_len=32,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.encoder = Encoder(src_vocab_size, src_pad_id, embedding_size, hidden_size, dropout)
        self.decoder = Decoder(tgt_vocab_size, tgt_pad_id, embedding_size, hidden_size, dropout)

    def encode(self, src):
        memory, mask, state = self.encoder(src)
        projected_memory = self.decoder.attention.memory_projection(memory)
        return (memory, projected_memory, mask), state

    def decode_step(self, previous_ids, state, encoded):
        return self.decoder(previous_ids, state, *encoded)

    def forward(self, src, tgt_in, return_attentions=False):
        encoded, state = self.encode(src)
        outputs, attentions = [], []
        for previous_ids in tgt_in.unbind(dim=1):
            logits, state, weights = self.decode_step(previous_ids, state, encoded)
            outputs.append(logits)
            if return_attentions:
                attentions.append(weights)
        logits = torch.stack(outputs, dim=1)
        if return_attentions:
            return logits, torch.stack(attentions, dim=1)
        return logits
