# Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme

KTÜ Bilgisayar Mühendisliği, MHN4001 Sinyaller ve Sistemler dersi dönem projesi.
Hazırlayan: Cem Onat Satır (434395).

Proje, ses kaydından log-Mel spektrogram çıkarır ve bu özellikle eğitilen küçük bir CNN-BiLSTM-CTC modeliyle ses dosyasını metne çevirir. Model Google Speech Commands v0.02 setindeki 35 İngilizce kelimeyle, 2-5 kelimelik diziler üretilerek sıfırdan eğitilmiştir. Hazır bir konuşma tanıma servisi ya da önceden eğitilmiş ağırlık kullanılmamıştır. Başarım CER ve WER ile ölçülür, çıktı greedy CTC kod çözmeyle alınır.

Deneyler ve sonuçlar ön raporda ayrıntılı anlatılmıştır. Bu depo yalnızca kodu ve çıkan sonuç dosyalarını içerir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| audio_features.py | Ses okuma, log-Mel çıkarma (STFT ve Mel süzgeç bankası NumPy ile elle yazılmıştır), SNR ayarlı gürültü ekleme, dizi veri seti, kayıtların listelenmesi |
| model.py | CNN-BiLSTM-CTC modeli (2 925 917 parametre) ve greedy kod çözme |
| train_eval.py | Eğitim, test, ezberleme kontrolü ve tek ses dosyasını metne çevirme |
| analyze.py | Spektrogram, gürültü ve parametre deneyleri, grafikler, kayıt değerlendirmesi |
| model_temel.pt | Temel eğitilmiş model (n_fft 512, hop_length 160, n_mels 64) |
| sonuc_*.json, sonuc_*.csv, sonuc_deney.log | Deney çıktıları |
| sekil_*.png | Rapordaki grafikler ve spektrogramlar |
| kayitlar/cumleler.txt | Kayıtlarda okunan 10 kelime dizisi |

Dosyalar bilerek tek klasörde tutulmuştur. Kod sonuç dosyalarını çalıştırıldığı klasöre yazar.

## Kurulum

Python 3.13 ve macOS (Apple Silicon, MPS) üzerinde denenmiştir. MPS yoksa kod CPU'ya düşer.

```
python3 -m venv ~/.venvs/sinyal
source ~/.venvs/sinyal/bin/activate
pip install -r requirements.txt
```

Veri seti `~/datasets/speech_commands_v0.02` klasörüne açılmalıdır:

```
mkdir -p ~/datasets/speech_commands_v0.02
curl -L -o ~/datasets/sc.tar.gz https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz
tar -xzf ~/datasets/sc.tar.gz -C ~/datasets/speech_commands_v0.02
rm ~/datasets/sc.tar.gz
```

## Kullanım

```
python train_eval.py overfit                         # 32 örneği ezberleme kontrolü
python train_eval.py train                           # 20000 dizi, 15 epoch
python train_eval.py test                            # test kümesinde kayıp, CER, WER
python train_eval.py transcribe kayitlar/sessiz/cem/01.wav

python analyze.py spektrogram [ses.wav]              # spektrogram şekilleri
python analyze.py gurultu                            # beyaz, pembe ve kalabalık gürültüsü, 20/10/5/0 dB SNR
python analyze.py parametre                          # n_fft, hop_length, n_mels için yedi model eğitir
python analyze.py grafik                             # kayıp, SNR-WER, parametre grafikleri ve karışan kelimeler
python analyze.py kayit [model.pt]                   # kendi kayıtlarını değerlendirir
```

`model_temel.pt` depoda olduğu için `test`, `transcribe`, `gurultu` ve `kayit` komutları eğitim yapmadan çalışır. `parametre` komutu için yedi modelin yeniden eğitilmesi gerekir.

## Kendi kayıtlarını eklemek

Ses dosyaları 16 kHz tek kanallı .wav olmalıdır. Klasör düzeni şöyledir ve konuşmacı ile ortam klasör adından okunur:

```
kayitlar/sessiz/cem/01.wav ... 10.wav
kayitlar/sessiz/arkadas/01.wav ... 10.wav
kayitlar/gurultulu/cem/01.wav ... 10.wav
kayitlar/gurultulu/arkadas/01.wav ... 10.wav
```

Dosya adının sonundaki sayı, `kayitlar/cumleler.txt` içindeki dizi numarasıdır. Başka konuşmacı ya da ortam için yeni klasör açmak yeterlidir. m4a dosyaları macOS'ta şöyle çevrilir:

```
afconvert -f WAVE -d LEI16@16000 -c 1 giris.m4a cikis.wav
```

Konuşmacı seslerini içerdiği için kayıtların kendisi depoya konmamıştır. `sonuc_kayit.csv` dosyasında her kaydın beklenen ve çıkan metni vardır.

## Temel sonuçlar

Test kümesindeki 2000 dizide kayıp 0.162, CER 0.044, WER 0.075 çıkmıştır. Beyaz gürültüde 0 dB SNR için WER 0.262, kalabalık uğultusunda 0.856'dır. Kendi kayıtlarında (iki konuşmacı, iki ortam, 40 kayıt) sessiz ortamda CER 0.052, gürültülü ortamda 0.106 ölçülmüştür. Ayrıntılar `sonuc_*.json` dosyalarındadır.
