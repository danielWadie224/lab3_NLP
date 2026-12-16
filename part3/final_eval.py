"""Evaluate the selected LSTM and export three test attention heatmaps."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch

from eval import evaluate_bleu, plot_attention_heatmap
from part3.decoding import source_tensor, translate
from part3.experiments import load_resources, model_config
from part3.model import LSTMTranslator


@torch.inference_mode()
def evaluate_selected(run, output, device):
    corpus, fr, en = load_resources()
    config = model_config('experiment-b', fr, en)
    validation = json.loads((run / 'validation_bleu.json').read_text())
    checkpoint_path = run / 'best.pt'
    with checkpoint_path.open('rb') as checkpoint_file:
        checkpoint_sha256 = hashlib.file_digest(checkpoint_file, 'sha256').hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if any(checkpoint['config'].get(key) != value for key, value in config.items()):
        raise ValueError('Checkpoint configuration does not match Experiment B.')
    if (validation['experiment'], validation['run_id'], validation['best_epoch'],
        validation['best_val_loss']) != (
        'experiment-b', run.name, checkpoint['epoch'], checkpoint['val_loss']
    ):
        raise ValueError('Validation metrics do not match the checkpoint.')
    model = LSTMTranslator(**config)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    del checkpoint
    beam_width = validation['beam_width']
    length_penalty = validation['length_penalty']
    assert (beam_width, length_penalty, model.max_seq_len) == (4, 0.6, 32)

    test = corpus['test']
    decoded_ids = []

    def translate_source(sentence):
        text, ids = translate(model, sentence, fr, en, device, beam_width, length_penalty)
        decoded_ids.append(ids)
        return text

    # Reserve the destination before decoding so an existing report cannot be overwritten.
    output.mkdir(parents=True, exist_ok=False)
    print(f'Evaluating Experiment B, epoch {validation["best_epoch"]}, on {len(test)} test pairs.', flush=True)
    start = perf_counter()
    bleu, predictions = evaluate_bleu(
        model, test, fr, en, device, beam_size=beam_width,
        length_penalty=length_penalty, translate_fn=translate_source,
    )
    seconds = perf_counter() - start
    examples = []
    # Use the first three test pairs in dataset order, including any translation errors.
    for index in range(3):
        pair = test[index]
        ids = decoded_ids[index]
        src = source_tensor(model, pair['text_fr'], fr, device)
        previous = torch.tensor([ids[:-1]], device=device)
        _, attention = model(src, previous, return_attentions=True)
        matrix = attention[0]
        assert matrix.shape == (len(ids) - 1, src.size(1))
        torch.testing.assert_close(matrix.sum(dim=1), torch.ones(matrix.size(0), device=device))
        plot_attention_heatmap(
            matrix, fr.convert_ids_to_tokens(src[0].tolist()), en.convert_ids_to_tokens(ids[1:]),
            title=f'Experiment B · test example {index + 1}',
        )
        figure = plt.gcf()
        filename = f'attention-test-{index + 1}.png'
        figure.savefig(output / filename, dpi=150, bbox_inches='tight')
        plt.close(figure)
        examples.append({**pair, 'prediction': predictions[index], 'attention': filename})

    result = {
        'experiment': 'experiment-b', 'run_id': run.name, 'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': checkpoint_sha256, 'epoch': validation['best_epoch'],
        'validation_bleu': validation['validation_bleu'], 'test_bleu': bleu,
        'test_examples': len(test), 'beam_width': beam_width, 'length_penalty': length_penalty,
        'max_sequence_length': model.max_seq_len, 'sacrebleu_tokenizer': '13a',
        'evaluation_seconds': seconds, 'examples': examples,
    }
    with (output / 'test_metrics.json').open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'Experiment B test BLEU = {bleu:.2f} ({seconds:.2f}s). Saved {output}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    plt.switch_backend('Agg')
    evaluate_selected(args.run, args.output, args.device)
