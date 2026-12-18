"""CNN-BiLSTM-CTC modeli ve greedy CTC decode."""

import torch
from torch import nn

from audio_features import CHARS


def conv_block(in_ch, out_ch, pool):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch),
        nn.ReLU(), nn.MaxPool2d(pool))


class CRNN(nn.Module):
    def __init__(self, n_mels=64, hidden=256):
        super().__init__()
        # Zaman ekseni yalnızca ilk blokta yarıya iner, CTC için yeterli kare kalır
        self.cnn = nn.Sequential(conv_block(1, 32, (2, 2)), conv_block(32, 64, (2, 1)))
        self.proj = nn.Sequential(nn.Linear(64 * (n_mels // 4), 256), nn.ReLU(),
                                  nn.Dropout(0.2))
        self.lstm = nn.LSTM(256, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, len(CHARS))

    def forward(self, x, feat_lens):
        x = self.cnn(x)                       # B, C, F, T/2
        x = self.proj(x.permute(0, 3, 1, 2).flatten(2))
        # pack_padded_sequence MPS'te çok yavaş; dolgu kareleri CTC uzunluğuyla dışarıda kalır
        return self.out(self.lstm(x)[0]).log_softmax(-1), feat_lens // 2


def greedy_decode(log_probs, lens):
    """Her karede en olası karakter alınır, tekrarlar birleştirilir, blank atılır."""
    best = log_probs.argmax(-1).cpu()
    texts = []
    for seq, n in zip(best, lens):
        ids = torch.unique_consecutive(seq[:n])
        texts.append("".join(CHARS[i] for i in ids.tolist() if i != 0).strip())
    return texts
