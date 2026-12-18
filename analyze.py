"""Deney grafikleri ve tabloları.

python analyze.py spektrogram [ses.wav]
python analyze.py gurultu       SNR ve gürültü türü deneyi (model_temel.pt)
python analyze.py parametre     7 log-Mel ayarını eğitip karşılaştırır
python analyze.py grafik        kayıp, SNR-WER, parametre grafikleri ve karışan kelimeler
python analyze.py kayit [model.pt]
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import jiwer
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audio_features import (RECORD_DIR, SR, SequenceDataset, add_noise, list_recordings,
                            load_noise, load_wav, log_mel, make_babble, mel_edges)
from train_eval import (BASE_MEL, decode_loader, load_model, make_loader, train,
                        transcribe)

TEST_SIZE = 2000
SNRS = [20, 10, 5, 0]
NOISE_NAMES = {"beyaz": "Beyaz gürültü", "pembe": "Pembe gürültü",
               "ugultu": "Kalabalık uğultusu"}
COLORS = ["#257de0", "#f47230", "#00b894"]
CONFIGS = {"temel": {}, "nfft256": dict(n_fft=256), "nfft1024": dict(n_fft=1024),
           "hop80": dict(hop_length=80), "hop320": dict(hop_length=320),
           "mel40": dict(n_mels=40), "mel80": dict(n_mels=80)}


def draw_mel(ax, y, title, n_fft=512, hop_length=160, n_mels=64):
    feat = log_mel(y, n_fft, hop_length, n_mels, normalize=False) * 10 / np.log(10)
    times = np.arange(feat.shape[1] + 1) * hop_length / SR
    img = ax.pcolormesh(times, np.arange(n_mels + 1), feat, cmap="magma",
                        vmin=-60, vmax=20, shading="flat")
    # Dikey eksen Mel bandı sırasıdır, etiketler bandın merkez frekansıdır
    ticks = np.linspace(0, n_mels - 1, 6).astype(int)
    ax.set_yticks(ticks + 0.5, [f"{mel_edges(n_mels)[t + 1]:.0f}" for t in ticks])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("Frekans (Hz, Mel ölçeği)")
    return img


def example_sequence():
    # Rapor görseli için: en az 3 farklı kelime, kırpılmamış sinyal
    ds = SequenceDataset("test", 500, seed=3)
    for i in range(len(ds)):
        y, text = ds.waveform(i)
        if len(set(text.split())) >= 3 and np.abs(y).max() < 0.9:
            return y, text


def noise_figure(y):
    rng = np.random.default_rng(0)
    noisy = add_noise(y, load_noise("white_noise"), 0, rng)
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), layout="constrained")
    axes[0].plot(np.arange(len(y)) / SR, y, lw=0.5)
    axes[0].set(title="Dalga biçimi (temiz)", xlabel="Zaman (s)", ylabel="Genlik",
                xlim=(0, len(y) / SR))
    draw_mel(axes[1], y, "Log-Mel, temiz")
    img = draw_mel(axes[2], noisy, "Log-Mel, beyaz gürültü 0 dB SNR")
    fig.colorbar(img, ax=axes[1:], label="Güç (dB)")
    fig.savefig("sekil_spektrogram_gurultu.png", dpi=200)


def parameter_figure(y):
    base = dict(n_fft=512, hop_length=160, n_mels=64)
    rows = [("n_fft", [256, 512, 1024]), ("hop_length", [80, 160, 320]),
            ("n_mels", [40, 64, 80])]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
    for row, (name, values) in zip(axes, rows):
        for ax, value in zip(row, values):
            img = draw_mel(ax, y, f"{name}={value}", **{**base, name: value})
    fig.colorbar(img, ax=axes, label="Güç (dB)")
    fig.savefig("sekil_spektrogram_parametre.png", dpi=200)


def recording_table(model_path):
    """kayitlar/ altındaki dosyaları çözer, konuşmacı ve ortama göre CER/WER verir."""
    items = list_recordings()
    if not items:
        sys.exit("kayitlar/ içinde uygun adlı .wav dosyası yok")
    model, mel = load_model(model_path)
    for item in items:
        item["hyp"] = transcribe(model, mel, load_wav(item["path"]))
        print(f"{item['path'].relative_to(RECORD_DIR).as_posix():36s} beklenen: {item['text']!r}  çıktı: {item['hyp']!r}")
    with open("sonuc_kayit.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dosya", "konusmaci", "ortam", "beklenen", "cikti"])
        writer.writerows([i["path"].relative_to(RECORD_DIR).as_posix(), i["speaker"], i["env"], i["text"], i["hyp"]]
                         for i in items)

    groups = {("tümü", "tümü"): items}
    for item in items:
        for key in [(item["speaker"], item["env"]), (item["speaker"], "tümü"),
                    ("tümü", item["env"])]:
            groups.setdefault(key, []).append(item)
    print(f"\n{'konuşmacı':10s} {'ortam':10s} {'dosya':>5s} {'CER':>6s} {'WER':>6s}")
    for (speaker, env), rows in sorted(groups.items()):
        refs, hyps = [r["text"] for r in rows], [r["hyp"] for r in rows]
        print(f"{speaker:10s} {env:10s} {len(rows):5d} {jiwer.cer(refs, hyps):6.3f} "
              f"{jiwer.wer(refs, hyps):6.3f}")


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False))


class NoisySequences(SequenceDataset):
    """Test dizilerinin aynısına sabit SNR değerinde gürültü ekler."""

    def __init__(self, noise, snr, size, **mel):
        super().__init__("test", size, seed=2, **mel)
        self.noise, self.snr = noise, snr

    def waveform(self, idx):
        y, text = super().waveform(idx)
        if self.noise is not None:
            y = add_noise(y, self.noise, self.snr, np.random.default_rng((7, idx)))
        return y, text


def test_scores(model, dataset):
    refs, hyps = decode_loader(model, make_loader(dataset, 64))
    return dict(cer=jiwer.cer(refs, hyps), wer=jiwer.wer(refs, hyps)), refs, hyps


def noise_experiment(model_path="model_temel.pt", size=TEST_SIZE):
    model, mel = load_model(model_path)
    clean, refs, hyps = test_scores(model, NoisySequences(None, None, size, **mel))
    save_json("sonuc_test_ciktilari.json", dict(refs=refs, hyps=hyps))
    print(f"temiz             CER {clean['cer']:.3f}  WER {clean['wer']:.3f}", flush=True)
    noises = {"beyaz": load_noise("white_noise"), "pembe": load_noise("pink_noise"),
              "ugultu": make_babble(SR * 60, np.random.default_rng(5))}
    result = dict(temiz=clean)
    for name, noise in noises.items():
        for snr in SNRS:
            score, _, _ = test_scores(model, NoisySequences(noise, snr, size, **mel))
            result.setdefault(name, {})[str(snr)] = score
            print(f"{name:8s} {snr:3d} dB   CER {score['cer']:.3f}  WER {score['wer']:.3f}",
                  flush=True)
            save_json("sonuc_gurultu.json", result)


def parameter_experiment(size=10000, epochs=10, test_size=TEST_SIZE):
    path = Path("sonuc_parametre.json")
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, change in CONFIGS.items():
        if name in results:  # yarıda kalırsa biten ayarlar tekrar eğitilmez
            continue
        mel = {**BASE_MEL, **change}
        print(f"== {name} {mel}", flush=True)
        model, history = train(f"p_{name}", size, epochs, mel=mel)
        score, _, _ = test_scores(model, NoisySequences(None, None, test_size, **mel))
        results[name] = dict(**mel, **score, seconds=sum(r["seconds"] for r in history))
        save_json(path, results)
        print(f"== {name} test CER {score['cer']:.3f}  WER {score['wer']:.3f}", flush=True)


def loss_figure():
    history = json.loads(Path("sonuc_temel.json").read_text())
    x = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    axes[0].plot(x, [r["train_loss"] for r in history], color=COLORS[0], lw=2, label="Eğitim")
    axes[0].plot(x, [r["loss"] for r in history], color=COLORS[1], lw=2, label="Doğrulama")
    axes[0].set(xlabel="Epoch", ylabel="CTC kaybı")
    axes[1].plot(x, [r["cer"] for r in history], color=COLORS[0], lw=2, label="CER")
    axes[1].plot(x, [r["wer"] for r in history], color=COLORS[1], lw=2, label="WER")
    axes[1].set(xlabel="Epoch", ylabel="Doğrulama hata oranı")
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
    fig.savefig("sekil_kayip_egrisi.png", dpi=200)


def snr_figure():
    result = json.loads(Path("sonuc_gurultu.json").read_text())
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for (name, label), color, marker in zip(NOISE_NAMES.items(), COLORS, "os^"):
        ax.plot(SNRS, [result[name][str(s)]["wer"] for s in SNRS], color=color,
                marker=marker, ms=7, lw=2, label=label)
    ax.axhline(result["temiz"]["wer"], color="#666666", ls="--", lw=1, label="Temiz")
    ax.set(xlabel="SNR (dB)", ylabel="WER", xticks=SNRS, ylim=(0, None))
    ax.invert_xaxis()
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig("sekil_snr_wer.png", dpi=200)


def parameter_table():
    results = json.loads(Path("sonuc_parametre.json").read_text())
    with open("sonuc_parametre.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ayar", "n_fft", "hop_length", "n_mels", "cer", "wer", "sure_s"])
        for name, r in results.items():
            writer.writerow([name, r["n_fft"], r["hop_length"], r["n_mels"],
                             f"{r['cer']:.3f}", f"{r['wer']:.3f}", r["seconds"]])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, layout="constrained")
    groups = [("n_fft", ["nfft256", "temel", "nfft1024"]),
              ("hop_length", ["hop80", "temel", "hop320"]),
              ("n_mels", ["mel40", "temel", "mel80"])]
    for ax, (key, names) in zip(axes, groups):
        bars = ax.bar([str(results[n][key]) for n in names],
                      [results[n]["wer"] for n in names], width=0.6, color=COLORS[0])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set(xlabel=key)
    axes[0].set_ylabel("Test WER")
    fig.savefig("sekil_parametre.png", dpi=200)


def confusion_analysis(top=12):
    data = json.loads(Path("sonuc_test_ciktilari.json").read_text())
    out = jiwer.process_words(data["refs"], data["hyps"])
    subs, dels, ins, seen, wrong = Counter(), Counter(), Counter(), Counter(), Counter()
    for ref, hyp, chunks in zip(out.references, out.hypotheses, out.alignments):
        seen.update(ref)
        for c in chunks:
            r = ref[c.ref_start_idx:c.ref_end_idx]
            h = hyp[c.hyp_start_idx:c.hyp_end_idx]
            if c.type == "substitute":
                subs.update(zip(r, h))
                wrong.update(r)
            elif c.type == "delete":
                dels.update(r)
                wrong.update(r)
            elif c.type == "insert":
                ins.update(h)
    rates = sorted(((wrong[w] / n, w, n) for w, n in seen.items()), reverse=True)
    result = dict(
        toplam=dict(kelime=sum(seen.values()), degisim=sum(subs.values()),
                    silme=sum(dels.values()), ekleme=sum(ins.values())),
        karisan=[[r, h, n] for (r, h), n in subs.most_common(top)],
        en_hatali=[[w, round(rate, 3), n] for rate, w, n in rates[:top]],
        silinen=dels.most_common(5), eklenen=ins.most_common(5))
    save_json("sonuc_karisan.json", result)
    print(json.dumps(result, ensure_ascii=False))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    pairs = result["karisan"][::-1]
    bars = ax.barh([f"{r} > {h}" for r, h, _ in pairs], [n for _, _, n in pairs],
                   height=0.6, color=COLORS[0])
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xlabel="Hata sayısı (beklenen > çıktı)")
    fig.savefig("sekil_karisan_kelimeler.png", dpi=200)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "kayit":
        recording_table(sys.argv[2] if len(sys.argv) > 2 else "model_temel.pt")
        sys.exit()
    if command == "gurultu":
        noise_experiment()
        sys.exit()
    if command == "parametre":
        parameter_experiment()
        sys.exit()
    if command == "grafik":
        loss_figure()
        snr_figure()
        parameter_table()
        confusion_analysis()
        sys.exit()
    if command != "spektrogram":
        sys.exit(__doc__)
    if len(sys.argv) > 2:
        y = load_wav(sys.argv[2])
    else:
        y, text = example_sequence()
        print("Örnek dizi:", text)
    noise_figure(y)
    parameter_figure(y)
