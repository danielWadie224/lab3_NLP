"""Unit checks and a bounded real-data overfitting test."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from part3.model import LSTMTranslator
from train import load_checkpoint, save_checkpoint, train_one_epoch


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = LSTMTranslator(32, 32, 3, 3, embedding_size=8, hidden_size=12).eval()
        self.src = torch.tensor([[1, 7, 2, 3], [1, 4, 9, 2]])
        self.target = torch.tensor([[1, 4, 3], [1, 5, 6]])

    def test_shapes_and_padding_mask(self):
        logits, attention = self.model(self.src, self.target, return_attentions=True)
        self.assertEqual(logits.shape, (2, 3, 32))
        self.assertEqual(attention.shape, (2, 3, 4))
        torch.testing.assert_close(attention.sum(dim=-1), torch.ones((2, 3)))
        self.assertEqual(torch.count_nonzero(attention[0, :, -1]).item(), 0)

    def test_padding_invariance(self):
        expected = self.model(self.src, self.target)
        padded = nn.functional.pad(self.src, (0, 3), value=3)
        torch.testing.assert_close(expected, self.model(padded, self.target))
        torch.testing.assert_close(expected[:1], self.model(self.src[:1, :3], self.target[:1]))

    def test_decoder_causality(self):
        changed = self.target.clone()
        changed[:, -1] = 8
        original = self.model(self.src, self.target)
        modified = self.model(self.src, changed)
        torch.testing.assert_close(original[:, :-1], modified[:, :-1])
        self.assertFalse(torch.allclose(original[:, -1], modified[:, -1]))

    def test_loss_and_backward(self):
        logits = self.model(self.src, self.target)
        labels = torch.tensor([[4, 2, 3], [5, 6, 2]])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=3)
        valid = labels.ne(3)
        torch.testing.assert_close(loss, nn.functional.cross_entropy(logits[valid], labels[valid]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_beam_reorders_hidden_and_cell_and_stops_at_eos(self):
        from part3.decoding import beam_ids

        class ScriptedDecoder:
            max_seq_len = 5

            def eval(self):
                return self

            def encode(self, src):
                zero = torch.zeros(1, 1, 1)
                return (), (zero, zero)

            def decode_step(self, ids, state, encoded):
                logits = torch.full((len(ids), 7), -50.0)
                previous = ids.tolist()
                if previous == [1]:
                    logits[0, 4], logits[0, 5] = 2.0, 1.9
                elif previous == [4, 5]:
                    # Both surviving candidates come from the second parent.
                    logits[0, [0, 3, 4, 5, 6]] = 0.0
                    logits[1, 6], logits[1, 4] = 2.0, 1.9
                elif previous == [6, 4]:
                    torch.testing.assert_close(state[0].flatten(), torch.tensor([5., 5.]))
                    torch.testing.assert_close(state[1].flatten(), torch.tensor([15., 15.]))
                    logits[:, 2] = 5.0
                else:
                    raise AssertionError(f'Unexpected decoder step {previous}')
                hidden = ids.float().view(1, -1, 1)
                return logits, (hidden, hidden + 10), None

        self.assertEqual(
            beam_ids(ScriptedDecoder(), self.src[:1], 1, 2, 3, beam_size=2),
            [1, 5, 6, 2],
        )

    def test_checkpoint_reload(self):
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / 'best.pt')
            optimizer = torch.optim.Adam(self.model.parameters())
            save_checkpoint(path, self.model, optimizer, epoch=1, val_loss=0.5)
            restored = LSTMTranslator(32, 32, 3, 3, embedding_size=8, hidden_size=12).eval()
            metadata = load_checkpoint(path, restored)
            self.assertEqual(metadata['epoch'], 1)
            torch.testing.assert_close(
                self.model(self.src, self.target), restored(self.src, self.target), rtol=0, atol=0
            )


def overfit_real_subset(device):
    from data import TranslationDataset, make_collate_fn
    from part3.experiments import load_resources, model_config

    torch.manual_seed(42)
    device = torch.device(device)
    corpus, fr, en = load_resources()
    dataset = TranslationDataset(corpus['train'].select(range(8)), fr, en)
    batch = make_collate_fn(fr.pad_token_id, en.pad_token_id)(list(dataset))
    config = model_config('baseline', fr, en)
    model = LSTMTranslator(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=en.pad_token_id)
    losses = [train_one_epoch(model, [batch], optimizer, criterion, device) for _ in range(80)]
    print(f'Real 8-pair overfit loss on {device} after 80 updates: {losses[0]:.4f} -> {losses[-1]:.4f}')
    assert losses[-1] < 0.5 and losses[-1] < 0.1 * losses[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--overfit', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(ModelTests)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.overfit:
        overfit_real_subset(args.device)
