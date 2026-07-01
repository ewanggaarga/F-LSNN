# 🚗 DETEKSI KANTUK 5-LEVEL — LSTM & FDNN

Sistem deteksi tingkat kantuk berbasis Computer Vision & Deep Learning.
Menggunakan dataset gambar **mata** (Open/Closed) dan **mulut** (yawn/no_yawn)
untuk memprediksi **5 level skala kantuk** secara real-time.

---

## 📋 DAFTAR ISI

1. [Struktur Project](#-struktur-project)
2. [5 Level Skala Kantuk](#-5-level-skala-kantuk)
3. [Dataset](#-dataset)
4. [Instalasi](#-instalasi)
5. [Cara Pakai — Training](#-cara-pakai--training)
6. [Cara Pakai — Real-Time Detection](#-cara-pakai--real-time-detection)
7. [Evaluasi Model](#-evaluasi-model)
8. [Export ke Flutter (Mobile App)](#-export-ke-flutter-mobile-app)
9. [Arsitektur Model](#-arsitektur-model)
10. [Deskripsi File](#-deskripsi-file)
11. [Troubleshooting](#-troubleshooting)

---

## 📁 STRUKTUR PROJECT

```
F-LSNN/
├── dataset/train/                   # Dataset gambar
│   ├── Open/        (~726 img)      # Mata terbuka
│   ├── Closed/      (~725 img)      # Mata tertutup
│   ├── yawn/        (~726 img)      # Mulut menguap
│   └── no_yawn/     (~726 img)      # Mulut tidak menguap
│
├── vectors/                         # Hasil ekstraksi fitur (.npy)
│   ├── Open_features.npy            # Fitur MobileNetV2 mata terbuka
│   ├── Closed_features.npy          # Fitur mata tertutup
│   ├── yawn_features.npy            # Fitur mulut menguap
│   ├── no_yawn_features.npy         # Fitur mulut tidak menguap
│   ├── X_train.npy / X_val.npy / X_test.npy
│   └── y_train_level.npy / y_val_level.npy / y_test_level.npy
│
├── models/                          # Model terlatih & hasil evaluasi
│   ├── best_fdnn.pth                # Model FDNN terbaik
│   ├── best_lstm.pth                # Model LSTM terbaik
│   ├── training_history.npz         # History loss & accuracy
│   ├── training_history.png         # Plot training
│   ├── evaluation_report.txt        # Laporan evaluasi
│   ├── confusion_matrix_fdnn.png    # Confusion matrix FDNN
│   ├── confusion_matrix_lstm.png    # Confusion matrix LSTM
│   ├── roc_curves.png               # ROC curves
│   ├── per_level_accuracy.png       # Akurasi per level
│   └── mobile/                      # Model export utk Flutter
│       ├── mobilenetv2_extractor.tflite
│       ├── model_fdnn.tflite
│       ├── model_config.json
│       ├── labels.txt
│       └── FLUTTER_INTEGRATION.md
│
├── step1_vectorize.py               # STEP 1: Ekstraksi fitur
├── step2_prepare_5level.py          # STEP 2: Persiapan data 5-level
├── step3_train_lstm_fdnn.py         # STEP 3: Training LSTM & FDNN
├── step4_evaluate.py                # STEP 4: Evaluasi + Plot
├── predict_realtime.py              # Real-time webcam detection
├── export_for_flutter.py            # Export model utk Flutter
├── main.py                          # Run all steps
└── README.md                        # File ini
```

---

## 😴 5 LEVEL SKALA KANTUK

| Level | Nama | Deskripsi | Kombinasi Dataset |
|:-----:|------|-----------|------------------:|
| **1** | **Sadar Penuh** | Gerakan wajah aktif, garis pandang cepat | Open + no_yawn (A) |
| **2** | **Sedikit Mengantuk** | Garis pandang melambat, bibir mulai terbuka | Open + no_yawn (B) |
| **3** | **Cukup Mengantuk** | Kedipan melambat & intens, mulut pasif | Open + yawn |
| **4** | **Sangat Mengantuk** | Kedipan dipaksakan, sering menguap | Closed + yawn |
| **5** | **Microsleep** | Kelopak mata tertutup, kepala merunduk | Closed + no_yawn |

---

## 📊 DATASET

- **Total gambar**: ~2,903 (rata-rata 726 per kategori)
- **Format**: JPG
- **Kategori**: 4 folder (Open, Closed, yawn, no_yawn)
- **Preprocessing**: Resize 224×224, normalisasi ImageNet, ekstraksi MobileNetV2 → 1280-d
- **Fitur gabungan**: 1280 (mata) + 1280 (mulut) = **2560-dimensi**
- **Split**: Train 70% / Validation 15% / Test 15%

---

## ⚙️ INSTALASI

### Requirements
- Python 3.9+
- Virtual environment (`.venv`) sudah tersedia
- Webcam (untuk real-time detection)

### Aktifkan virtual environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies (kalau belum)
```powershell
pip install torch torchvision numpy opencv-python pillow scikit-learn matplotlib seaborn tqdm
```

---

## 🚀 CARA PAKAI — TRAINING

### Sekaligus semua step:
```powershell
python main.py
```

### Atau step-by-step:

#### STEP 1 — Ekstraksi Fitur
```powershell
python step1_vectorize.py
```
> Mengekstrak fitur dari semua gambar di `dataset/train/` menggunakan **MobileNetV2** pretrained.
> Hasil: `vectors/*_features.npy` (1280-d per gambar)

#### STEP 2 — Persiapan Data 5-Level
```powershell
python step2_prepare_5level.py
```
> Memasangkan fitur mata & mulut → 5 level skala kantuk.
> Split data: Train 70% / Val 15% / Test 15%.
> Hasil: `vectors/X_train.npy`, `y_train_level.npy`, dll.

#### STEP 3 — Training Model
```powershell
python step3_train_lstm_fdnn.py
```
> Melatih 2 model:
> - **FDNN**: Feed-forward Deep Neural Network (6 layer)
> - **LSTM**: 2-layer Bidirectional LSTM (pseudo-sequence)
>
> Early stopping, class weights, ReduceLROnPlateau.
> Hasil: `models/best_fdnn.pth`, `models/best_lstm.pth`, plot training.

#### STEP 4 — Evaluasi
```powershell
python step4_evaluate.py
```
> Evaluasi di test set → classification report, confusion matrix, ROC curves.
> Hasil: `models/evaluation_report.txt` + 4 plot.

---

## 🎥 CARA PAKAI — REAL-TIME DETECTION

```powershell
python predict_realtime.py
```

### Opsi:
| Command | Fungsi |
|---------|--------|
| `python predict_realtime.py` | Default: pakai FDNN |
| `python predict_realtime.py --model lstm` | Pakai LSTM |
| `python predict_realtime.py --model both` | Ensemble FDNN + LSTM |
| `python predict_realtime.py --camera 1` | Pakai kamera eksternal |

### Tampilan layar:
```
┌─────────────────────────────────────────┐
│  LEVEL 4: SANGAT MENGANTUK              │  ← Level saat ini
│  Model: FDNN | FPS: 15.2                │
├─────────────────────────────────────────┤
│                                         │
│          ┌──────────┐                   │
│          │  WAJAH   │ ← Bounding box    │
│          └──────────┘                   │
│                                         │
│  Probabilitas:        Trend Level:      │
│  L1: ████████ 80%     ╱╲                │
│  L2: ████ 40%        ╱  ╲___            │
│  L3: ██ 20%         ╱                  │
│  L4: ██████████ 95%  ← Level saat ini   │
│  L5: ██ 15%                             │
│                                         │
│  ⚠ PERINGATAN! MENGANTUK BERAT!        │  ← Muncul di Level ≥ 4
└─────────────────────────────────────────┘
```

### Kontrol:
| Tombol | Fungsi |
|--------|--------|
| **Q** | Keluar |
| **R** | Reset history prediksi |

---

## 📈 EVALUASI MODEL

Setelah training, jalankan evaluasi:
```powershell
python step4_evaluate.py
```

### Output:
| File | Isi |
|------|-----|
| `models/evaluation_report.txt` | Accuracy, F1-score, per-level accuracy |
| `models/confusion_matrix_fdnn.png` | Confusion matrix FDNN |
| `models/confusion_matrix_lstm.png` | Confusion matrix LSTM |
| `models/roc_curves.png` | ROC curves (One-vs-Rest) |
| `models/per_level_accuracy.png` | Perbandingan akurasi per level |

---

## 📱 EXPORT KE FLUTTER (MOBILE APP)

Konversi model PyTorch → TFLite untuk aplikasi Android/iOS:

```powershell
pip install onnx onnx-tf tensorflow-cpu
python export_for_flutter.py
```

### File yang dihasilkan di `models/mobile/`:
| File | Fungsi |
|------|--------|
| `mobilenetv2_extractor.tflite` | Feature extractor on-device |
| `model_fdnn.tflite` | Klasifikasi 5-level |
| `model_config.json` | Konfigurasi model |
| `labels.txt` | Nama 5 level |
| `FLUTTER_INTEGRATION.md` | Panduan + kode Dart lengkap |

### Package Flutter yang dibutuhkan:
```yaml
dependencies:
  tflite_flutter: ^0.11.0
  google_mlkit_face_detection: ^0.12.0
  camera: ^0.11.0
  vibration: ^2.0.0
  audioplayers: ^6.1.0
  image: ^4.2.0
```

### Alert di HP:
| Level | Getar | Suara |
|:-----:|:-----:|:-----:|
| 1-3 | ❌ | ❌ |
| 4 | ⚡ 800ms | 🔊 Peringatan |
| 5 | ⚡⚡ 2 detik berulang | 🚨 Bahaya |

---

## 🧠 ARSITEKTUR MODEL

### FDNN (Feed-forward Deep Neural Network)
```
Input: [2560]  (mata 1280 + mulut 1280)
  ↓
Linear(2560 → 1024) + BatchNorm + ReLU + Dropout(0.4)
  ↓
Linear(1024 → 512)  + BatchNorm + ReLU + Dropout(0.4)
  ↓
Linear(512 → 256)   + BatchNorm + ReLU + Dropout(0.3)
  ↓
Linear(256 → 128)   + BatchNorm + ReLU + Dropout(0.2)
  ↓
Linear(128 → 64)    + BatchNorm + ReLU
  ↓
Linear(64 → 5)      → Softmax → Level 1-5
```

### LSTM (Bidirectional)
```
Input: [16, 160]  (pseudo-sequence: 16 time-steps × 160 fitur)
  ↓
BiLSTM(160 → 128, 2 layers, dropout=0.4)
  ↓
Concat last hidden [256]
  ↓
Linear(256 → 128) + BatchNorm + ReLU + Dropout(0.2)
  ↓
Linear(128 → 64) + BatchNorm + ReLU
  ↓
Linear(64 → 5) → Softmax → Level 1-5
```

### Pipeline Real-Time:
```
Webcam → Face Detection (Haar Cascade)
  → Crop Mata & Mulut
  → MobileNetV2 (fitur 1280×2)
  → FDNN / LSTM
  → 5-Level Prediksi
  → Smoothing (15-frame majority vote)
  → Display + Alert
```

---

## 📄 DESKRIPSI FILE

| File | Deskripsi |
|------|-----------|
| `main.py` | Runner utama — jalankan semua step berurutan |
| `step1_vectorize.py` | Ekstrak fitur 1280-d dari gambar dengan MobileNetV2 |
| `step2_prepare_5level.py` | Pasangkan fitur mata+mult → 5 level, split train/val/test |
| `step3_train_lstm_fdnn.py` | Training FDNN + LSTM, class weights, early stopping |
| `step4_evaluate.py` | Evaluasi test set, confusion matrix, ROC, report |
| `predict_realtime.py` | Real-time detection via webcam |
| `export_for_flutter.py` | Export PyTorch → ONNX → TFLite utk Flutter |

### Opsi `main.py`:
| Command | Fungsi |
|---------|--------|
| `python main.py` | Run semua step (1-4) |
| `python main.py --skip 1` | Skip step 1 (kalau vector sudah ada) |
| `python main.py --skip 1,2` | Skip step 1 & 2 |
| `python main.py --only 3` | Hanya training |
| `python main.py --only 4` | Hanya evaluasi |

---

## 🔧 TROUBLESHOOTING

| Error | Solusi |
|-------|--------|
| `MediaPipe has no attribute 'solutions'` | Sudah diperbaiki — sekarang pakai OpenCV Haar Cascade |
| `CUDA out of memory` | Kurangi `BATCH_SIZE` di script (default: 32 → 16) |
| Webcam tidak terbuka | Coba `--camera 1` atau cek kamera di Device Manager |
| Training lambat | Pakai GPU (CUDA), atau kurangi `EPOCHS` |
| `FileNotFoundError: vectors/...` | Jalankan step 1 & 2 dulu |
| Akurasi rendah | Perbanyak dataset, coba augmentasi, atau tuning hyperparameter |

---

## 📝 LICENSE & KREDIT

Dibuat untuk penelitian **Komputer Jaringan — UAS**.
Dataset: gambar mata & mulut dari `dataset/train/`.
Framework: PyTorch, OpenCV, scikit-learn.
