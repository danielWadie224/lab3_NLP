"""Recurrent beam decoding and attention visualization."""
import torch


@torch.no_grad()
def beam_ids(model, src, bos_id, eos_id, pad_id, beam_size=4, length_penalty=0.6):
    """Decode one source. Each child inherits its parent's updated hidden and cell."""
    model.eval()
    encoded, state = model.encode(src)
    sequences = [[bos_id]]
    scores = torch.zeros(1, device=src.device)
    completed = []

    def normalized(beam):
        tokens, score = beam
        return score / (len(tokens) ** length_penalty)

    for _ in range(model.max_seq_len - 1):
        previous = torch.tensor([tokens[-1] for tokens in sequences], device=src.device)
        memory = tuple(item.expand(len(sequences), *item.shape[1:]) for item in encoded)
        logits, next_state, _ = model.decode_step(previous, state, memory)
        log_prob = logits.log_softmax(dim=-1)
        log_prob[:, [bos_id, pad_id]] = float('-inf')
        vocab = logits.size(-1)
        candidate_scores = scores[:, None] + log_prob
        values, indices = candidate_scores.flatten().topk(
            min(beam_size, candidate_scores.numel())
        )
        parents, next_sequences, next_scores = [], [], []
        for rank, (value, index) in enumerate(zip(values.tolist(), indices.tolist())):
            parent, token = divmod(index, vocab)
            tokens = [*sequences[parent], token]
            if value == float('-inf'):
                continue
            if token == eos_id:
                completed.append((tokens, value))
            else:
                parents.append(parent)
                next_sequences.append(tokens)
                next_scores.append(values[rank])
        if not parents:
            return max(completed, key=normalized)[0]
        state = tuple(item.index_select(1, torch.tensor(parents, device=src.device))
                      for item in next_state)
        sequences, scores = next_sequences, torch.stack(next_scores)

    return max(completed or list(zip(sequences, scores.tolist())), key=normalized)[0]


def source_tensor(model, sentence_fr, tok_fr, device):
    ids = tok_fr.encode(sentence_fr)
    if len(ids) > model.max_seq_len:
        ids = ids[:model.max_seq_len - 1] + [tok_fr.eos_token_id]
    return torch.tensor([ids], device=device)


def translate(model, sentence_fr, tok_fr, tok_en, device, beam_size=4, length_penalty=0.6):
    from eval import detokenize

    src = source_tensor(model, sentence_fr, tok_fr, device)
    ids = beam_ids(
        model, src, tok_en.bos_token_id, tok_en.eos_token_id,
        tok_en.pad_token_id, beam_size, length_penalty,
    )
    return detokenize(ids, tok_en), ids


@torch.no_grad()
def visualize_attention(model, sentence_fr, tok_fr, tok_en, device):
    from eval import plot_attention_heatmap

    src = source_tensor(model, sentence_fr, tok_fr, device)
    _, ids = translate(model, sentence_fr, tok_fr, tok_en, device)
    decoder_input = torch.tensor([ids[:-1]], device=device)
    _, attention = model(src, decoder_input, return_attentions=True)
    plot_attention_heatmap(
        attention[0], tok_fr.convert_ids_to_tokens(src[0].tolist()),
        tok_en.convert_ids_to_tokens(ids[1:]), title='LSTM additive attention',
    )
