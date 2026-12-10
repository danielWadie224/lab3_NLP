import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


class TranslationDataset(Dataset):
    def __init__(self, hf_split, tok_fr, tok_en, max_len=32):
        self.src_ids = []
        self.tgt_ids = []

        for fr, en in zip(hf_split["text_fr"], hf_split["text_en"]):
            src = tok_fr.encode(fr)
            tgt = tok_en.encode(en)

            # Truncate safely if needed, preserving </s> at the end
            if len(src) > max_len:
                src = src[: max_len - 1] + [tok_fr.eos_token_id]
            if len(tgt) > max_len:
                tgt = tgt[: max_len - 1] + [tok_en.eos_token_id]

            self.src_ids.append(torch.tensor(src, dtype=torch.long))
            self.tgt_ids.append(torch.tensor(tgt, dtype=torch.long))

    def __len__(self):
        return len(self.src_ids)

    def __getitem__(self, idx):
        src = self.src_ids[idx]
        tgt = self.tgt_ids[idx]
        return src, tgt[:-1], tgt[1:]  # (src, tgt_in, tgt_out)


def make_collate_fn(src_pad_id, tgt_pad_id):
    def collate_fn(batch):
        srcs, tgt_ins, tgt_outs = zip(*batch)
        src_batch = pad_sequence(srcs, batch_first=True, padding_value=src_pad_id)
        tgt_in_batch = pad_sequence(tgt_ins, batch_first=True, padding_value=tgt_pad_id)
        tgt_out_batch = pad_sequence(tgt_outs, batch_first=True, padding_value=tgt_pad_id)
        return src_batch, tgt_in_batch, tgt_out_batch

    return collate_fn
