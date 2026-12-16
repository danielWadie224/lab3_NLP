"""Data loading, preflight checks, and opt-in Part 3 experiments."""
import argparse
from itertools import islice
import json
from pathlib import Path
import time

from datasets import load_from_disk
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data import TranslationDataset, make_collate_fn
from part3.model import LSTMTranslator
from train import fit, evaluate_loss, train_one_epoch

CONFIGS = {
    'baseline': {'embedding_size': 256, 'hidden_size': 512, 'dropout': 0.3},
    'experiment-a': {'embedding_size': 256, 'hidden_size': 256, 'dropout': 0.3},
}
CONFIGS['experiment-b'] = {**CONFIGS['baseline'], 'dropout': 0.5}
BATCH_SIZE = 32
EPOCHS = 10


def load_resources():
    corpus = load_from_disk('parallel_en_fr_corpus')
    fr = AutoTokenizer.from_pretrained(
        'tokenizer_fr-20261208T172422Z-1-001/tokenizer_fr', local_files_only=True
    )
    en = AutoTokenizer.from_pretrained(
        'tokenizer_en-20261208T172447Z-1-001/tokenizer_en', local_files_only=True
    )
    assert {name: len(split) for name, split in corpus.items()} == {
        'train': 8701, 'validation': 485, 'test': 486
    }
    for split in corpus.values():
        assert {'text_fr', 'text_en'} <= set(split.column_names)
    for tokenizer in (fr, en):
        assert len(tokenizer) == tokenizer.vocab_size == 3200
        assert (tokenizer.unk_token_id, tokenizer.bos_token_id,
                tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 1, 2, 3)
    assert fr.encode('je suis dure .') == [1, 47, 60, 1449, 36, 2]
    assert en.encode('i m tough .') == [1, 37, 42, 1044, 35, 2]
    return corpus, fr, en


def make_loaders(corpus, fr, en):
    collate = make_collate_fn(fr.pad_token_id, en.pad_token_id)
    return [
        DataLoader(
            TranslationDataset(corpus[split], fr, en), batch_size=BATCH_SIZE,
            shuffle=split == 'train', collate_fn=collate,
            generator=torch.Generator().manual_seed(42),
        )
        for split in ('train', 'validation')
    ]


def model_config(name, fr, en):
    return {
        **CONFIGS[name], 'max_seq_len': 32, 'src_vocab_size': fr.vocab_size,
        'tgt_vocab_size': en.vocab_size, 'src_pad_id': fr.pad_token_id,
        'tgt_pad_id': en.pad_token_id,
    }


def run_experiment(name, run_id):
    """Explicit full-training entry point. Each run owns its directory."""
    if not run_id or Path(run_id).name != run_id or run_id in {'.', '..'}:
        raise ValueError('Use a single directory name for the run ID.')
    corpus, fr, en = load_resources()
    train_loader, val_loader = make_loaders(corpus, fr, en)
    torch.manual_seed(42)
    config = model_config(name, fr, en)
    model = LSTMTranslator(**config)
    directory = Path('checkpoints/part3') / name / run_id
    directory.mkdir(parents=True, exist_ok=False)
    history = fit(
        model, train_loader, val_loader, en.pad_token_id, lr=0.001, max_epochs=EPOCHS,
        device='cuda', save_path=str(directory / 'best.pt'),
        config={**config, 'batch_size': BATCH_SIZE, 'learning_rate': 0.001, 'max_epochs': EPOCHS, 'seed': 42},
    )
    with (directory / 'history.json').open('x') as output:
        json.dump(history, output, indent=2)
    return directory


def benchmark(name, batches=40):
    """Measure steady-state training and full validation on a disposable model."""
    corpus, fr, en = load_resources()
    train_loader, val_loader = make_loaders(corpus, fr, en)
    assert 1 <= batches <= len(train_loader) - 5
    torch.manual_seed(42)
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats()
    model = LSTMTranslator(**model_config(name, fr, en)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=en.pad_token_id)
    iterator = iter(train_loader)
    train_one_epoch(model, list(islice(iterator, 5)), optimizer, criterion, device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    loss = train_one_epoch(model, list(islice(iterator, batches)), optimizer, criterion, device)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    validation_loss = evaluate_loss(model, val_loader, criterion, device)
    torch.cuda.synchronize()
    validation_seconds = time.perf_counter() - start
    epoch_seconds = train_seconds / batches * len(train_loader) + validation_seconds
    return {
        'experiment': name, 'gpu': torch.cuda.get_device_name(), 'precision': 'float32',
        'batch_size': BATCH_SIZE, 'sampled_train_batches': batches, 'warmup_batches': 5,
        'full_train_batches': len(train_loader), 'validation_batches': len(val_loader),
        'sampled_train_seconds': train_seconds, 'validation_seconds': validation_seconds,
        'estimated_epoch_seconds': epoch_seconds,
        'estimated_10_epoch_seconds': epoch_seconds * EPOCHS,
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
        'sampled_train_loss': loss, 'validation_loss_after_sample': validation_loss,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('benchmark', 'train'))
    parser.add_argument('experiment', choices=CONFIGS)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    if args.action == 'benchmark':
        print(json.dumps(benchmark(args.experiment), indent=2))
    elif args.run_id:
        print(run_experiment(args.experiment, args.run_id))
    else:
        parser.error('train requires --run-id')
