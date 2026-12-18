"""Eğitim, CER/WER ölçümü ve ses dosyasını metne çevirme.

python train_eval.py overfit
python train_eval.py train
python train_eval.py test
python train_eval.py transcribe kayitlar/sessiz/cem/01.wav
"""

import argparse
import json
import time

import jiwer
import torch
from torch.utils.data import DataLoader

from audio_features import CHARS, SequenceDataset, collate, load_wav, log_mel
from model import CRNN, greedy_decode

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BASE_MEL = dict(n_fft=512, hop_length=160, n_mels=64)


def make_loader(dataset, batch_size, shuffle=False, workers=8):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, collate_fn=collate)


def run_batch(model, batch):
    feats, targets, feat_lens, target_lens = batch
    log_probs, lens = model(feats.to(DEVICE), feat_lens)
    # CTC kaybı CPU'da hesaplanır
    loss = torch.nn.functional.ctc_loss(
        log_probs.transpose(0, 1).cpu(), targets, lens, target_lens, zero_infinity=True)
    return loss, log_probs, lens


def split_targets(targets, target_lens):
    return ["".join(CHARS[i] for i in t.tolist())
            for t in targets.split(target_lens.tolist())]


@torch.no_grad()
def decode_loader(model, loader):
    model.eval()
    refs, hyps = [], []
    for feats, targets, feat_lens, target_lens in loader:
        log_probs, lens = model(feats.to(DEVICE), feat_lens)
        refs += split_targets(targets, target_lens)
        hyps += greedy_decode(log_probs, lens)
    return refs, hyps


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    refs, hyps, total = [], [], 0.0
    for batch in loader:
        loss, log_probs, lens = run_batch(model, batch)
        total += loss.item()
        refs += split_targets(batch[1], batch[3])
        hyps += greedy_decode(log_probs, lens)
    return dict(loss=total / len(loader), cer=jiwer.cer(refs, hyps),
                wer=jiwer.wer(refs, hyps))


def train_step(model, optimizer, batch):
    loss, _, _ = run_batch(model, batch)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return loss.item()


def train(name="temel", size=20000, epochs=15, batch_size=64, mel=BASE_MEL):
    torch.manual_seed(0)
    model = CRNN(mel["n_mels"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    train_set = SequenceDataset("train", size, augment=True, **mel)
    val_loader = make_loader(SequenceDataset("val", 1000, seed=1, **mel), batch_size)
    steps = (size + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, epochs=epochs, steps_per_epoch=steps)
    history = []
    for epoch in range(1, epochs + 1):
        train_set.seed = epoch  # her epoch'ta yeni kelime dizileri
        model.train()
        start, total = time.time(), 0.0
        for batch in make_loader(train_set, batch_size, shuffle=True):
            total += train_step(model, optimizer, batch)
            scheduler.step()
        row = dict(epoch=epoch, train_loss=total / steps, **evaluate(model, val_loader),
                   seconds=round(time.time() - start))
        history.append(row)
        print(f"epoch {epoch:2d}  train {row['train_loss']:.3f}  val {row['loss']:.3f}  "
              f"CER {row['cer']:.3f}  WER {row['wer']:.3f}  {row['seconds']} s", flush=True)
        torch.save(dict(state=model.state_dict(), mel=mel), f"model_{name}.pt")
        with open(f"sonuc_{name}.json", "w") as f:
            json.dump(history, f, indent=1)
    return model, history


def overfit(steps=1200):
    """Boru hattı kontrolü: 32 örnek ezberlenebiliyorsa veri, model ve kayıp uyumlu."""
    torch.manual_seed(0)
    model = CRNN().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = next(iter(make_loader(SequenceDataset("train", 32), 32, workers=0)))
    for step in range(1, steps + 1):
        model.train()
        loss = train_step(model, optimizer, batch)
        if step % 25 == 0:
            result = evaluate(model, [batch])
            print(f"adım {step:3d}  kayıp {loss:.3f}  CER {result['cer']:.3f}  "
                  f"WER {result['wer']:.3f}", flush=True)
            if result["cer"] == 0:
                break


def load_model(path="model_temel.pt"):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = CRNN(checkpoint["mel"]["n_mels"]).to(DEVICE)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    return model, checkpoint["mel"]


@torch.no_grad()
def transcribe(model, mel, y):
    feat = torch.from_numpy(log_mel(y, **mel))
    feats, _, feat_lens, _ = collate([(feat, torch.tensor([]))])  # eğitimdeki dolgunun aynısı
    log_probs, lens = model(feats.to(DEVICE), feat_lens)
    return greedy_decode(log_probs, lens)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("komut", choices=["overfit", "train", "test", "transcribe"])
    parser.add_argument("dosya", nargs="?")
    parser.add_argument("--model", default="model_temel.pt")
    parser.add_argument("--size", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    if args.komut == "overfit":
        overfit()
    elif args.komut == "train":
        train(size=args.size, epochs=args.epochs)
    elif args.komut == "test":
        model, mel = load_model(args.model)
        result = evaluate(model, make_loader(SequenceDataset("test", 2000, seed=2, **mel), 64))
        print(f"Test  kayıp {result['loss']:.3f}  CER {result['cer']:.3f}  WER {result['wer']:.3f}")
    else:
        if not args.dosya:
            parser.error("transcribe için ses dosyası gerekli")
        model, mel = load_model(args.model)
        print(transcribe(model, mel, load_wav(args.dosya)))
