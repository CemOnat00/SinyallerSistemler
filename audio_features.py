"""Ses okuma, log-Mel çıkarma, gürültü ekleme ve kelime dizisi veri seti."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 16000
DATA_DIR = Path.home() / "datasets" / "speech_commands_v0.02"
RECORD_DIR = Path(__file__).parent / "kayitlar"

# 0 numaralı sınıf CTC blank
CHARS = "_ 'abcdefghijklmnopqrstuvwxyz"
# Beyaz ve pembe gürültü eğitimde kullanılmaz, testte görülmemiş koşul olarak kalır
TRAIN_NOISES = ["doing_the_dishes", "dude_miaowing", "exercise_bike", "running_tap"]


def text_to_ids(text):
    return [CHARS.index(c) for c in text]


def load_wav(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: örnekleme hızı {sr} Hz, {SR} Hz bekleniyor")
    return y.mean(axis=1)


def hz_to_mel(f):
    # Slaney ölçeği: 1 kHz altında doğrusal, üstünde logaritmik
    f = np.asarray(f, dtype=np.float64)
    return np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1000) / 1000) / (np.log(6.4) / 27))


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m < 15, m * (200 / 3), 1000 * np.exp((np.log(6.4) / 27) * (m - 15)))


def mel_edges(n_mels):
    """Süzgeçlerin köşe frekansları (Hz): n_mels + 2 nokta, 0 Hz ile Nyquist arası, Mel'de eşit aralıklı."""
    return mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(SR / 2), n_mels + 2))


@lru_cache(maxsize=None)
def mel_filterbank(n_fft, n_mels):
    """(n_mels, n_fft//2+1) üçgen süzgeç matrisi; her süzgeç alanı 1 olacak biçimde ölçeklenir."""
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    edges = mel_edges(n_mels)
    lower = (freqs[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    upper = (edges[2:, None] - freqs[None, :]) / np.diff(edges)[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    return weights * (2 / (edges[2:] - edges[:-2]))[:, None]


def log_mel(y, n_fft=512, hop_length=160, n_mels=64, normalize=True):
    # Pencere boyu n_fft ile aynı: n_fft değişince zaman/frekans çözünürlüğü de değişir
    y = np.pad(y, n_fft // 2)  # ilk ve son kare sinyalin ortasına denk gelsin
    n_frames = 1 + (len(y) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    window = np.hanning(n_fft + 1)[:-1]  # periyodik Hann
    power = np.abs(np.fft.rfft(y[idx] * window, axis=1)) ** 2
    mel = mel_filterbank(n_fft, n_mels) @ power.T
    feat = np.log(mel + 1e-6)
    if normalize:
        feat = (feat - feat.mean()) / (feat.std() + 1e-5)
    return feat.astype(np.float32)


def add_noise(y, noise, snr_db, rng):
    """Gürültüyü istenen SNR (dB) değerine ölçekleyip sinyale ekler."""
    if len(noise) < len(y):
        noise = np.tile(noise, len(y) // len(noise) + 1)
    start = rng.integers(0, len(noise) - len(y) + 1)
    noise = noise[start:start + len(y)]
    p_signal = np.mean(y ** 2)
    p_noise = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(p_signal / (p_noise * 10 ** (snr_db / 10)))
    return (y + scale * noise).astype(np.float32)


def load_noise(name):
    return load_wav(DATA_DIR / "_background_noise_" / f"{name}.wav")


def split_files(split):
    """Resmi listelere göre train/val/test. Konuşmacılar bölümler arasında ortak değil."""
    val = set((DATA_DIR / "validation_list.txt").read_text().split())
    test = set((DATA_DIR / "testing_list.txt").read_text().split())
    if split == "val":
        return sorted(val)
    if split == "test":
        return sorted(test)
    files = (p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.glob("*/*.wav"))
    return sorted(f for f in files
                  if f not in val and f not in test and not f.startswith("_"))


def group_by_speaker(files):
    speakers = {}
    for f in files:
        speaker = Path(f).name.split("_nohash_")[0]
        speakers.setdefault(speaker, []).append(f)
    return speakers


def make_babble(length, rng, n_voices=6):
    """Test konuşmacılarının sesleri üst üste bindirilerek kalabalık uğultusu."""
    files = split_files("test")
    babble = np.zeros(length, dtype=np.float32)
    for _ in range(n_voices):
        parts, total = [], 0
        while total < length:
            clip = load_wav(DATA_DIR / files[rng.integers(len(files))])
            parts.append(clip)
            total += len(clip)
        babble += np.concatenate(parts)[:length]
    return babble / n_voices


class SequenceDataset(torch.utils.data.Dataset):
    """Aynı konuşmacının 2-5 kelimesini uç uca ekler. Aynı indeks hep aynı örneği verir."""

    def __init__(self, split, size, seed=0, augment=False,
                 n_fft=512, hop_length=160, n_mels=64):
        self.speakers = list(group_by_speaker(split_files(split)).values())
        self.size = size
        self.seed = seed
        self.augment = augment
        self.mel_args = dict(n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        self.noises = [load_noise(n) for n in TRAIN_NOISES] if augment else []

    def __len__(self):
        return self.size

    def waveform(self, idx):
        rng = np.random.default_rng((self.seed, idx))
        files = self.speakers[rng.integers(len(self.speakers))]
        parts, words = [], []
        k = rng.integers(2, 6)
        for i in rng.choice(len(files), k, replace=len(files) < k):
            f = files[i]
            words.append(f.split("/")[0])
            parts.append(load_wav(DATA_DIR / f))
            parts.append(np.zeros(rng.integers(0, SR // 5), dtype=np.float32))
        y = np.concatenate(parts)
        # Kayıtların yarısına 5-30 dB arası ortam gürültüsü
        if self.augment and rng.random() < 0.5:
            noise = self.noises[rng.integers(len(self.noises))]
            y = add_noise(y, noise, rng.uniform(5, 30), rng)
        return y, " ".join(words)

    def __getitem__(self, idx):
        y, text = self.waveform(idx)
        feat = torch.from_numpy(log_mel(y, **self.mel_args))
        return feat, torch.tensor(text_to_ids(text))


def collate(batch):
    feats, targets = zip(*batch)
    feat_lens = torch.tensor([f.shape[1] for f in feats])
    target_lens = torch.tensor([len(t) for t in targets])
    # Uzunluk 100'ün katına yuvarlanır: MPS az sayıda farklı boyutla daha hızlı
    width = (int(feat_lens.max()) + 99) // 100 * 100
    padded = torch.zeros(len(feats), feats[0].shape[0], width)
    for i, f in enumerate(feats):
        padded[i, :, :f.shape[1]] = f
    return padded.unsqueeze(1), torch.cat(targets), feat_lens, target_lens


def list_recordings():
    """kayitlar/<ortam>/<konusmaci>/ altındaki wav dosyalarını okur.

    Adın sonundaki sayı cümle numarasıdır (01.wav veya cem_sessiz_01.wav).
    """
    sentences = (RECORD_DIR / "cumleler.txt").read_text().strip().splitlines()
    items = []
    for path in sorted(RECORD_DIR.glob("*/*/*.wav")):
        number = re.search(r"\d+$", path.stem)
        if not number or not 1 <= int(number.group()) <= len(sentences):
            print("Atlandı (cümle numarası yok):", path.relative_to(RECORD_DIR))
            continue
        items.append(dict(path=path, speaker=path.parent.name, env=path.parent.parent.name,
                          text=sentences[int(number.group()) - 1]))
    return items
