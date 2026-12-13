import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import sacrebleu

from transformer.attention import make_pad_mask


def detokenize(token_ids: list[int], tokenizer) -> str:
    """Joins BPE tokens cleanly, stripping special tokens and converting '▁' word markers to spaces."""
    special = set(tokenizer.all_special_ids)
    tokens = tokenizer.convert_ids_to_tokens([i for i in token_ids if i not in special])
    return "".join(tokens).replace("\u2581", " ").strip()


@torch.no_grad()
def beam_search_translate(
    model,
    sentence_fr: str,
    tok_fr,
    tok_en,
    device: torch.device | str,
    beam_size: int = 4,
    max_len: int | None = None,
    length_penalty: float = 0.6,
) -> tuple[str, list[int]]:
    """Autoregressive beam search decoding for an Encoder-Decoder Transformer."""
    model.eval()
    device = torch.device(device)
    max_len = max_len or model.max_seq_len

    # Tokenize and safely truncate source if longer than model.max_seq_len
    src_ids = tok_fr.encode(sentence_fr)
    if len(src_ids) > model.max_seq_len:
        src_ids = src_ids[: model.max_seq_len - 1] + [tok_fr.eos_token_id]

    src = torch.tensor([src_ids], dtype=torch.long, device=device)  # (1, L_src)
    src_mask = make_pad_mask(src, tok_fr.pad_token_id)

    # Encode source once
    enc_out, _ = model.encode(src, src_mask=src_mask)  # (1, L_src, d)

    bos_id = tok_en.bos_token_id
    eos_id = tok_en.eos_token_id

    def norm_score(score: float, length: int) -> float:
        return score / (length ** length_penalty if length_penalty > 0 else 1.0)

    # Each beam is (token_ids, cumulative_log_prob)
    active_beams: list[tuple[list[int], float]] = [([bos_id], 0.0)]
    completed: list[tuple[list[int], float]] = []

    for _ in range(max_len - 1):
        if not active_beams:
            break

        num_beams = len(active_beams)
        tgt_in = torch.tensor([b[0] for b in active_beams], dtype=torch.long, device=device)
        enc_expanded = enc_out.expand(num_beams, -1, -1)
        mask_expanded = src_mask.expand(num_beams, -1, -1, -1)

        logits, _, _ = model.decode(tgt_in, enc_expanded, src_mask=mask_expanded)
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # (num_beams, V)

        top_log_probs, top_ids = torch.topk(log_probs, k=beam_size, dim=-1)

        candidates = []
        for i, (seq, score) in enumerate(active_beams):
            for k in range(beam_size):
                next_id = top_ids[i, k].item()
                next_score = score + top_log_probs[i, k].item()
                new_seq = seq + [next_id]
                if next_id == eos_id:
                    completed.append((new_seq, next_score))
                else:
                    candidates.append((new_seq, next_score))

        # Keep top beam_size active candidates by cumulative log-prob
        candidates.sort(key=lambda x: x[1], reverse=True)
        active_beams = candidates[:beam_size]

        # Stop only when no active beam can beat the best completed beam
        if completed and active_beams:
            best_completed = max(norm_score(s, len(seq)) for seq, s in completed)
            best_possible_active = norm_score(active_beams[0][1], max_len)
            if best_completed >= best_possible_active:
                break

    # Pick best sequence using length normalization: score / (length ** alpha)
    pool = completed if completed else active_beams
    best_seq, _ = max(pool, key=lambda x: norm_score(x[1], len(x[0])))

    text = detokenize(best_seq, tok_en)
    return text, best_seq


def evaluate_bleu(
    model,
    hf_split,
    tok_fr,
    tok_en,
    device: torch.device | str,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    translate_fn=None,
) -> tuple[float, list[str]]:
    """Computes corpus BLEU (0-100) using sacrebleu and returns (bleu_score, predictions)."""
    if translate_fn is None:
        translate_fn = lambda s: beam_search_translate(
            model, s, tok_fr, tok_en, device, beam_size=beam_size, length_penalty=length_penalty
        )[0]

    preds = [translate_fn(fr) for fr in hf_split["text_fr"]]
    refs = list(hf_split["text_en"])
    bleu = sacrebleu.corpus_bleu(preds, [refs], force=True).score
    return bleu, preds


def plot_attention_heatmap(
    weights_2d,
    x_tokens: list[str],
    y_tokens: list[str],
    title: str = "Attention Weights",
    figsize: tuple[int, int] = (7, 5),
) -> None:
    """Generic 2D attention heatmap reusable across Transformer, Linear Attention, and RNN."""
    if isinstance(weights_2d, torch.Tensor):
        weights_2d = weights_2d.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(weights_2d, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(x_tokens)))
    ax.set_yticks(range(len(y_tokens)))
    ax.set_xticklabels(x_tokens, rotation=45, ha="right")
    ax.set_yticklabels(y_tokens)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def visualize_transformer_attention(
    model,
    sentence_fr: str,
    tok_fr,
    tok_en,
    device: torch.device | str,
    sentence_en: str | None = None,
    attn_type: str = "dec_cross",
    layer: int = -1,
    head: int | str = "mean",
    beam_size: int = 4,
) -> None:
    """Visualizes enc_self, dec_self, or dec_cross attention weights for a French sentence."""
    model.eval()
    device = torch.device(device)

    src_ids = tok_fr.encode(sentence_fr)[: model.max_seq_len]
    if sentence_en is None:
        _, tgt_full = beam_search_translate(
            model, sentence_fr, tok_fr, tok_en, device, beam_size=beam_size
        )
        tgt_in_ids = tgt_full[:-1] if len(tgt_full) > 1 else tgt_full
    else:
        tgt_full = tok_en.encode(sentence_en)[: model.max_seq_len]
        tgt_in_ids = tgt_full[:-1]

    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    tgt_in = torch.tensor([tgt_in_ids], dtype=torch.long, device=device)

    _, attns = model(src, tgt_in, return_attentions=True)
    # Shape: (H, L_q, L_k)
    attn_matrix = attns[attn_type][layer][0]
    if head == "mean":
        weights_2d = attn_matrix.mean(dim=0)
        head_label = "mean"
    else:
        weights_2d = attn_matrix[head]
        head_label = f"head {head}"

    src_tokens = tok_fr.convert_ids_to_tokens(src_ids)
    tgt_tokens = tok_en.convert_ids_to_tokens(tgt_in_ids)

    if attn_type == "enc_self":
        x_tokens, y_tokens = src_tokens, src_tokens
    elif attn_type == "dec_self":
        x_tokens, y_tokens = tgt_tokens, tgt_tokens
    else:  # dec_cross
        x_tokens, y_tokens = src_tokens, tgt_tokens

    plot_attention_heatmap(
        weights_2d,
        x_tokens=x_tokens,
        y_tokens=y_tokens,
        title=f"{attn_type} (layer={layer}, {head_label})",
    )
