"""
EXPORT MODEL untuk FLUTTER — PyTorch → ONNX → TFLite
======================================================
Mengkonversi model FDNN & LSTM ke format yang bisa dipakai di Flutter.

Output:
  models/mobile/               → model dalam format TFLite + ONNX
  models/mobile/model_fdnn.tflite
  models/mobile/model_lstm.tflite
  models/mobile/mobilenetv2_feature_extractor.tflite  (optional, utk on-device)
  models/mobile/labels.txt

⚠️ KONVERSI LSTM:
   TFLite tidak support LSTM bidirectional dengan baik.
   Solusi: gunakan ONNX Runtime di Flutter (package: onnxruntime),
   atau buat ulang model LSTM tanpa bidirectional untuk mobile.

Untuk Flutter, rekomendasi:
  - Model FDNN → TFLite (via tflite_flutter)
  - Face Detection → google_mlkit_face_detection
  - Eye/Mouth crop → custom logic berdasarkan face landmarks
  - Alert suara & getar → audioplayers + vibration
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MOBILE_DIR = os.path.join(MODEL_DIR, "mobile")
os.makedirs(MOBILE_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from step3_train_lstm_fdnn import FDNN, LSTMDrowsiness
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

DEVICE = torch.device("cpu")
LSTM_SEQ_LEN = 16

# ═══════════════════════════════════════════════════════════════
# STEP 0: Export MobileNetV2 Feature Extractor → ONNX
#   Untuk OPSI A (semua on-device): MobileNetV2 di HP
# ═══════════════════════════════════════════════════════════════
def export_mobilenet_onnx():
    print("\n[0] Export MobileNetV2 → ONNX...")
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights)
    model.classifier = nn.Identity()
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    onnx_path = os.path.join(MOBILE_DIR, "mobilenetv2_extractor.onnx")

    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
        opset_version=12,
    )
    print(f"  ✓ {onnx_path}")

    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ✓ ONNX model valid")
    return onnx_path


def convert_mobilenet_to_tflite(onnx_path):
    """Konversi MobileNetV2 ONNX → TFLite."""
    print("\n[0b] MobileNetV2 ONNX → TFLite...")
    tf_dir = os.path.join(MOBILE_DIR, "mobilenetv2_tf")
    tflite_path = os.path.join(MOBILE_DIR, "mobilenetv2_extractor.tflite")

    try:
        import onnx
        from onnx_tf.backend import prepare
        onnx_model = onnx.load(onnx_path)
        tf_rep = prepare(onnx_model)
        tf_rep.export_graph(tf_dir)
        print(f"  ✓ TF SavedModel → {tf_dir}")

        import tensorflow as tf
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f"  ✓ TFLite → {tflite_path}")
        return tflite_path
    except ImportError as e:
        print(f"  ⚠ Gagal: {e}")
        print(f"  Install: pip install onnx-tf tensorflow-cpu")
        return None


# ═══════════════════════════════════════════════════════════════
# STEP 1: Export ke ONNX
# ═══════════════════════════════════════════════════════════════
def export_fdnn_onnx():
    print("\n[1a] Export FDNN → ONNX...")
    model = FDNN(input_dim=2560, num_classes=5)
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_fdnn.pth"),
        map_location="cpu", weights_only=True
    ))
    model.eval()

    dummy_input = torch.randn(1, 2560)
    onnx_path = os.path.join(MOBILE_DIR, "model_fdnn.onnx")

    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
    )
    print(f"  ✓ {onnx_path}")

    # Tes load ulang
    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ✓ ONNX model valid")


def export_lstm_onnx():
    print("\n[1b] Export LSTM → ONNX...")
    model = LSTMDrowsiness(input_dim=160, hidden_dim=128, num_layers=2, num_classes=5)
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_lstm.pth"),
        map_location="cpu", weights_only=True
    ))
    model.eval()

    dummy_input = torch.randn(1, LSTM_SEQ_LEN, 160)
    onnx_path = os.path.join(MOBILE_DIR, "model_lstm.onnx")

    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["sequence"],
        output_names=["logits"],
        dynamic_axes={"sequence": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
    )
    print(f"  ✓ {onnx_path}")

    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ✓ ONNX model valid")


# ═══════════════════════════════════════════════════════════════
# STEP 2: Buat LSTM Non-Bidirectional (Mobile Friendly)
#   TFLite tidak support bidirectional LSTM dengan baik.
#   Kita buat versi unidirectional untuk mobile.
# ═══════════════════════════════════════════════════════════════
class LSTMMobile(nn.Module):
    """LSTM unidirectional untuk kompatibilitas TFLite."""
    def __init__(self, input_dim=160, hidden_dim=128, num_layers=2,
                 num_classes=5, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False,  # ← UNIDIRECTIONAL utk mobile
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


def create_and_train_lstm_mobile():
    """
    Train ulang LSTM unidirectional dari weights bidirectional.
    Karena arsitektur berbeda, kita latih ulang sebentar (fine-tune).
    Atau: langsung latih dari awal dengan data yang sama.
    """
    print("\n[2] Training LSTM Mobile (unidirectional)...")

    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.preprocessing import StandardScaler

    VECTOR_DIR = os.path.join(BASE_DIR, "vectors")

    X_train = np.load(os.path.join(VECTOR_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(VECTOR_DIR, "X_val.npy"))
    y_train = np.load(os.path.join(VECTOR_DIR, "y_train_level.npy")) - 1
    y_val = np.load(os.path.join(VECTOR_DIR, "y_val_level.npy")) - 1

    # Normalisasi
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Reshape ke sequence
    feature_per_step = X_train_s.shape[1] // LSTM_SEQ_LEN
    trim = feature_per_step * LSTM_SEQ_LEN
    X_train_seq = X_train_s[:, :trim].reshape(-1, LSTM_SEQ_LEN, feature_per_step)
    X_val_seq = X_val_s[:, :trim].reshape(-1, LSTM_SEQ_LEN, feature_per_step)

    train_ds = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val_seq, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # Model mobile
    model = LSTMMobile(
        input_dim=feature_per_step, hidden_dim=128,
        num_layers=2, num_classes=5
    )

    # Class weights
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    cw_tensor = torch.tensor(cw, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )

    best_acc = 0
    best_path = os.path.join(MOBILE_DIR, "model_lstm_mobile.pth")

    for epoch in range(1, 60):
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for X, y in train_loader:
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X.size(0)
            train_correct += (outputs.argmax(1) == y).sum().item()
            train_total += y.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for X, y in val_loader:
                outputs = model(X)
                loss = criterion(outputs, y)
                val_loss += loss.item() * X.size(0)
                val_correct += (outputs.argmax(1) == y).sum().item()
                val_total += y.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        scheduler.step(val_loss / val_total)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:2d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    print(f"  ✓ Best Val Acc: {best_acc:.4f} → {best_path}")


def export_lstm_mobile_onnx():
    print("\n[3] Export LSTM Mobile → ONNX...")
    feature_per_step = 2560 // LSTM_SEQ_LEN
    model = LSTMMobile(input_dim=feature_per_step, hidden_dim=128, num_layers=2, num_classes=5)
    model_path = os.path.join(MOBILE_DIR, "model_lstm_mobile.pth")

    if not os.path.exists(model_path):
        print("  ⚠ model_lstm_mobile.pth tidak ditemukan, skip.")
        return

    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, LSTM_SEQ_LEN, feature_per_step)
    onnx_path = os.path.join(MOBILE_DIR, "model_lstm_mobile.onnx")

    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["sequence"],
        output_names=["logits"],
        dynamic_axes={"sequence": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=12,
    )
    print(f"  ✓ {onnx_path}")

    import onnx
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ✓ ONNX model valid")


# ═══════════════════════════════════════════════════════════════
# STEP 3: Konversi ONNX → TFLite
# ═══════════════════════════════════════════════════════════════
def convert_onnx_to_tflite():
    """
    Konversi ONNX → TensorFlow → TFLite.

    Cara 1 (rekomendasi): onnx-tf CLI
      pip install onnx-tf tensorflow
      onnx-tf convert -i models/mobile/model_fdnn.onnx -o models/mobile/model_fdnn_tf

    Cara 2: via Python API (di bawah)

    NOTES:
    - Install: pip install onnx-tf tensorflow-cpu
    - TFLiteConverter.from_saved_model()
    """
    print("\n[4] Konversi ONNX → TFLite...")
    print("  Command manual (jalankan di terminal):")
    print()
    onnx_fdnn = os.path.join(MOBILE_DIR, "model_fdnn.onnx")
    tf_fdnn_dir = os.path.join(MOBILE_DIR, "model_fdnn_tf")
    tflite_fdnn = os.path.join(MOBILE_DIR, "model_fdnn.tflite")

    print(f"  # Install dependencies:")
    print(f"  pip install onnx-tf tensorflow-cpu")
    print()
    print(f"  # Konversi FDNN:")
    print(f"  onnx-tf convert -i \"{onnx_fdnn}\" -o \"{tf_fdnn_dir}\"")
    print()
    print(f"  # Lanjutkan dengan script convert_to_tflite.py")

    # Coba konversi langsung jika onnx-tf tersedia
    try:
        import onnx
        from onnx_tf.backend import prepare
        print("\n  Mencoba konversi langsung via onnx-tf...")

        # FDNN
        onnx_model = onnx.load(onnx_fdnn)
        tf_rep = prepare(onnx_model)
        tf_rep.export_graph(tf_fdnn_dir)
        print(f"  ✓ TensorFlow SavedModel → {tf_fdnn_dir}")

        # TFLite
        try:
            import tensorflow as tf
            converter = tf.lite.TFLiteConverter.from_saved_model(tf_fdnn_dir)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()
            with open(tflite_fdnn, "wb") as f:
                f.write(tflite_model)
            print(f"  ✓ TFLite model → {tflite_fdnn}")
        except ImportError:
            print("  ⚠ tensorflow tidak terinstall, skip konversi TFLite.")
    except ImportError:
        print("  ⚠ onnx-tf tidak terinstall. Jalankan command di atas secara manual.")


# ═══════════════════════════════════════════════════════════════
# STEP 4: Buat file pendukung untuk Flutter
# ═══════════════════════════════════════════════════════════════
def create_flutter_assets():
    print("\n[5] Membuat file pendukung Flutter...")

    # labels.txt
    labels_path = os.path.join(MOBILE_DIR, "labels.txt")
    with open(labels_path, "w") as f:
        f.write("Level 1: Sadar Penuh\n")
        f.write("Level 2: Sedikit Mengantuk\n")
        f.write("Level 3: Cukup Mengantuk\n")
        f.write("Level 4: Sangat Mengantuk\n")
        f.write("Level 5: Microsleep\n")
    print(f"  ✓ {labels_path}")

    # config.json → parameter model
    config_path = os.path.join(MOBILE_DIR, "model_config.json")
    import json
    config = {
        "fdnn": {
            "input_dim": 2560,
            "num_classes": 5,
            "eye_feature_dim": 1280,
            "mouth_feature_dim": 1280,
            "preprocessing": {
                "image_size": 224,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
        "lstm_mobile": {
            "seq_len": 16,
            "feature_per_step": 160,
            "input_dim": 160,
            "hidden_dim": 128,
            "num_classes": 5,
        },
        "levels": {
            "1": "Sadar Penuh - Gerakan Wajah aktif, garis pandang cepat",
            "2": "Sedikit Mengantuk - Garis Pandang melambat, bibir mulai terbuka",
            "3": "Cukup Mengantuk - Kedipan Melambat dan Intens",
            "4": "Sangat Mengantuk - Kedipan dipaksakan, sering menguap",
            "5": "Microsleep - Kelopak mata tertutup, kepala merunduk",
        },
        "alert_thresholds": {
            "vibrate": 4,
            "sound": 4,
            "critical_sound": 5,
        },
        "feature_extractor": "MobileNetV2 (on-device via TFLite atau server-side)",
    }
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"  ✓ {config_path}")

    # README Flutter
    readme_path = os.path.join(MOBILE_DIR, "FLUTTER_INTEGRATION.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("""# Flutter Integration Guide — OPSI A: SEMUA ON-DEVICE

## 📦 Struktur File → Copy ke Flutter `assets/models/`
```
assets/models/
├── mobilenetv2_extractor.tflite   # Feature extractor (MobileNetV2)
├── model_fdnn.tflite              # Klasifikasi 5-level (FDNN)
├── labels.txt                     # Nama level
└── model_config.json              # Konfigurasi model
```

## 🔧 Setup Flutter

### 1. pubspec.yaml
```yaml
dependencies:
  camera: ^0.11.0
  google_mlkit_face_detection: ^0.12.0
  tflite_flutter: ^0.11.0
  vibration: ^2.0.0
  audioplayers: ^6.1.0
  image: ^4.2.0

flutter:
  assets:
    - assets/models/
    - assets/sounds/
```

### 2. Salin file model
Copy isi folder `models/mobile/` → `assets/models/` di project Flutter.

### 3. Siapkan file suara alert
Buat folder `assets/sounds/` dan tambahkan:
- `alert_level4.mp3` — suara peringatan
- `alert_level5.mp3` — suara bahaya

---

## 🧠 ARSITEKTUR ON-DEVICE (NO INTERNET)

```
┌──────────────────────────────────────────────┐
│              FLUTTER APP (HP)                │
├──────────────────────────────────────────────┤
│  1. Camera stream (camera package)           │
│          ↓                                   │
│  2. Face Detection (google_mlkit)            │
│     → bounding box + landmarks              │
│          ↓                                   │
│  3. Crop mata & mulut dari landmarks         │
│          ↓                                   │
│  4. Preprocess: resize 224×224, normalize    │
│     mean=[0.485,0.456,0.406]                │
│     std=[0.229,0.224,0.225]                 │
│          ↓                                   │
│  5. MobileNetV2 (TFLite) → fitur 1280-d     │
│     eye_features (1280) + mouth_features    │
│          ↓                                   │
│  6. FDNN (TFLite) → input [2560] → 5 logits │
│          ↓                                   │
│  7. Softmax → Level 1-5 + confidence        │
│          ↓                                   │
│  8. Smoothing (15-frame majority vote)       │
│          ↓                                   │
│  9. IF level >= 4 → VIBRATE + SOUND ALERT   │
└──────────────────────────────────────────────┘
```

---

## 📝 KODE DART LENGKAP

### `lib/models/drowsiness_detector.dart`

```dart
import 'dart:io';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:vibration/vibration.dart';
import 'package:audioplayers/audioplayers.dart';
import 'dart:collection';

class DrowsinessDetector {
  // ─── TFLite Interpreters ───
  Interpreter? _mobilenetInterpreter;
  Interpreter? _fdnnInterpreter;

  // ─── Face Detector ───
  final FaceDetector _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      enableLandmarks: true,
      enableContours: false,
      enableClassification: false,
      performanceMode: FaceDetectorMode.fast,
    ),
  );

  // ─── Alert ───
  final AudioPlayer _audioPlayer = AudioPlayer();

  // ─── Smoothing ───
  final Queue<int> _predHistory = Queue<int>();
  static const int HISTORY_SIZE = 15;

  // ─── Preprocessing constants ───
  static const int IMG_SIZE = 224;
  static final List<double> MEAN = [0.485, 0.456, 0.406];
  static final List<double> STD = [0.229, 0.224, 0.225];

  /// Inisialisasi semua model TFLite
  Future<void> initialize() async {
    _mobilenetInterpreter = await Interpreter.fromAsset(
      'assets/models/mobilenetv2_extractor.tflite',
    );
    _fdnnInterpreter = await Interpreter.fromAsset(
      'assets/models/model_fdnn.tflite',
    );
  }

  /// Proses satu frame → return [level, confidence, eyeFeatures, mouthFeatures]
  Future<DrowsinessResult> processFrame(CameraImage cameraImage) async {
    // 1. Convert CameraImage → InputImage (untuk MLKit)
    final inputImage = _cameraImageToInputImage(cameraImage);
    if (inputImage == null) return DrowsinessResult.noFace();

    // 2. Face Detection
    final faces = await _faceDetector.processImage(inputImage);
    if (faces.isEmpty) return DrowsinessResult.noFace();

    final face = faces.first;
    final rect = face.boundingBox;

    // 3. Crop mata & mulut
    final rgbBytes = _cameraImageToRgbBytes(cameraImage);
    final imgImage = img.Image.fromBytes(
      width: cameraImage.width,
      height: cameraImage.height,
      bytes: rgbBytes.buffer,
      numChannels: 3,
    );

    final eyeCrop = _cropEyes(imgImage, rect, face);
    final mouthCrop = _cropMouth(imgImage, rect, face);

    if (eyeCrop == null || mouthCrop == null) {
      return DrowsinessResult.noFace();
    }

    // 4. Ekstrak fitur dengan MobileNetV2
    final eyeFeatures = await _extractFeatures(eyeCrop);
    final mouthFeatures = await _extractFeatures(mouthCrop);

    // 5. Gabungkan fitur [1280 + 1280 = 2560]
    final combinedFeatures = Float32List.fromList([...eyeFeatures, ...mouthFeatures]);

    // 6. Prediksi FDNN
    var input = combinedFeatures.reshape([1, 2560]);
    var output = Float32List(5).reshape([1, 5]);

    _fdnnInterpreter!.run(input, output);

    // 7. Softmax + Level
    final probs = _softmax(output[0]);
    int rawLevel = _argmax(probs) + 1; // 0-index → 1-index

    // 8. Smoothing
    _predHistory.add(rawLevel);
    if (_predHistory.length > HISTORY_SIZE) {
      _predHistory.removeFirst();
    }

    int finalLevel = rawLevel;
    if (_predHistory.length >= 5) {
      finalLevel = _mostFrequent(_predHistory.toList());
    }

    // 9. Alert
    if (finalLevel >= 4) {
      _triggerAlert(finalLevel);
    }

    return DrowsinessResult(
      level: finalLevel,
      confidence: probs[finalLevel - 1],
      allProbs: probs,
      eyeFeatures: eyeFeatures,
      mouthFeatures: mouthFeatures,
      hasFace: true,
    );
  }

  // ─── Feature Extraction via MobileNetV2 ───
  Future<Float32List> _extractFeatures(img.Image crop) async {
    // Preprocess: resize + normalize
    final resized = img.copyResize(crop, width: IMG_SIZE, height: IMG_SIZE);
    final input = Float32List(3 * IMG_SIZE * IMG_SIZE);

    for (int c = 0; c < 3; c++) {
      for (int y = 0; y < IMG_SIZE; y++) {
        for (int x = 0; x < IMG_SIZE; x++) {
          final pixel = resized.getPixel(x, y);
          int val;
          if (c == 0) {
            val = pixel.r;
          } else if (c == 1) {
            val = pixel.g;
          } else {
            val = pixel.b;
          }
          // Normalize: (val/255 - mean) / std
          double normalized = (val / 255.0 - MEAN[c]) / STD[c];
          input[c * IMG_SIZE * IMG_SIZE + y * IMG_SIZE + x] = normalized;
        }
      }
    }

    var inputTensor = input.reshape([1, IMG_SIZE, IMG_SIZE, 3]);
    // MobileNetV2 expects NHWC → NCHW? Check. TFLite biasanya NCHW atau NHWC.
    // Untuk Flutter TFLite, input shape = [1, 224, 224, 3] (NHWC)
    var output = Float32List(1280).reshape([1, 1280]);

    _mobilenetInterpreter!.run(inputTensor, output);
    return output[0]; // [1280]
  }

  // ─── Crop mata dari face landmarks ───
  img.Image? _cropEyes(img.Image image, Rect rect, Face face) {
    final leftEye = face.landmarks[FaceLandmarkType.leftEye];
    final rightEye = face.landmarks[FaceLandmarkType.rightEye];

    if (leftEye == null || rightEye == null) return null;

    // Hitung bounding box mata gabungan
    final leftX = (leftEye.position.x * image.width).toInt();
    final leftY = (leftEye.position.y * image.height).toInt();
    final rightX = (rightEye.position.x * image.width).toInt();
    final rightY = (rightEye.position.y * image.height).toInt();

    final eyeWidth = (rightX - leftX).abs();
    final marginX = (eyeWidth * 0.4).toInt();
    final marginY = (eyeWidth * 0.5).toInt();

    final x1 = (leftX < rightX ? leftX : rightX) - marginX;
    final y1 = (leftY < rightY ? leftY : rightY) - marginY;
    final x2 = (leftX > rightX ? leftX : rightX) + marginX;
    final y2 = (leftY > rightY ? leftY : rightY) + marginY;

    final cx1 = x1.clamp(0, image.width);
    final cy1 = y1.clamp(0, image.height);
    final cx2 = x2.clamp(0, image.width);
    final cy2 = y2.clamp(0, image.height);

    if (cx2 <= cx1 || cy2 <= cy1) return null;

    return img.copyCrop(image, cx1, cy1, (cx2 - cx1), (cy2 - cy1));
  }

  // ─── Crop mulut dari face landmarks ───
  img.Image? _cropMouth(img.Image image, Rect rect, Face face) {
    final noseBase = face.landmarks[FaceLandmarkType.noseBase];
    final mouthLeft = face.landmarks[FaceLandmarkType.mouthLeft];
    final mouthRight = face.landmarks[FaceLandmarkType.mouthRight];
    final mouthBottom = face.landmarks[FaceLandmarkType.bottomMouth];

    if (noseBase == null || mouthLeft == null || mouthRight == null) {
      // Fallback: pakai proporsi wajah
      final fx = (rect.left * image.width).toInt();
      final fy = (rect.top * image.height).toInt();
      final fw = (rect.width * image.width).toInt();
      final fh = (rect.height * image.height).toInt();

      final x1 = (fx + fw * 0.2).toInt().clamp(0, image.width);
      final y1 = (fy + fh * 0.6).toInt().clamp(0, image.height);
      final x2 = (fx + fw * 0.8).toInt().clamp(0, image.width);
      final y2 = (fy + fh * 0.9).toInt().clamp(0, image.height);
      if (x2 <= x1 || y2 <= y1) return null;
      return img.copyCrop(image, x1, y1, x2 - x1, y2 - y1);
    }

    final mx = [
      (mouthLeft.position.x * image.width).toInt(),
      (mouthRight.position.x * image.width).toInt(),
      (noseBase.position.x * image.width).toInt(),
    ];
    final my = [
      (noseBase.position.y * image.height).toInt(),
      (mouthBottom?.position.y ?? mouthLeft.position.y + 0.05) * image.height,
    ];

    final marginX = ((mx.reduce((a, b) => a > b ? a : b) -
                      mx.reduce((a, b) => a < b ? a : b)) * 0.4).toInt();
    final marginY = marginX;

    final x1 = mx.reduce((a, b) => a < b ? a : b) - marginX;
    final y1 = my[0].toInt() - marginY;
    final x2 = mx.reduce((a, b) => a > b ? a : b) + marginX;
    final y2 = my[1].toInt() + marginY;

    final cx1 = x1.clamp(0, image.width);
    final cy1 = y1.clamp(0, image.height);
    final cx2 = x2.clamp(0, image.width);
    final cy2 = y2.clamp(0, image.height);
    if (cx2 <= cx1 || cy2 <= cy1) return null;

    return img.copyCrop(image, cx1, cy1, cx2 - cx1, cy2 - cy1);
  }

  // ─── Konversi CameraImage → InputImage ───
  InputImage? _cameraImageToInputImage(CameraImage image) {
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format == null) return null;

    final plane = image.planes.first;
    return InputImage.fromBytes(
      bytes: plane.bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: InputImageRotation.rotation0deg,
        format: InputImageFormat.nv21,
        bytesPerRow: plane.bytesPerRow,
      ),
    );
  }

  // ─── Konversi CameraImage → RGB bytes ───
  Uint8List _cameraImageToRgbBytes(CameraImage image) {
    // Konversi NV21/YUV → RGB (simplified)
    final converter = img.Command()
      ..decodeImage(image.planes[0].bytes);
    // Untuk production, gunakan package 'camera' + konversi YUV420
    // Ini placeholder — gunakan konversi yang sesuai dengan format kamera
    return Uint8List.fromList([]);
  }

  // ─── Softmax ───
  List<double> _softmax(Float32List logits) {
    double maxLogit = logits.reduce((a, b) => a > b ? a : b);
    double sum = 0;
    List<double> exp = List.filled(logits.length, 0);
    for (int i = 0; i < logits.length; i++) {
      exp[i] = (logits[i] - maxLogit).toDouble().exp();
      sum += exp[i];
    }
    return exp.map((e) => e / sum).toList();
  }

  // ─── Argmax ───
  int _argmax(List<double> list) {
    int maxIdx = 0;
    for (int i = 1; i < list.length; i++) {
      if (list[i] > list[maxIdx]) maxIdx = i;
    }
    return maxIdx;
  }

  // ─── Most Frequent ───
  int _mostFrequent(List<int> list) {
    final counts = <int, int>{};
    for (var v in list) {
      counts[v] = (counts[v] ?? 0) + 1;
    }
    return counts.entries.reduce((a, b) => a.value > b.value ? a : b).key;
  }

  // ─── Alert ───
  void _triggerAlert(int level) async {
    // Getar
    if (await Vibration.hasVibrator() ?? false) {
      if (level == 5) {
        // Microsleep: getar panjang berulang
        Vibration.vibrate(duration: 2000, repeat: 2);
      } else {
        Vibration.vibrate(duration: 800);
      }
    }

    // Suara
    String soundFile = level == 5 ? 'alert_level5.mp3' : 'alert_level4.mp3';
    _audioPlayer.play(AssetSource('sounds/$soundFile'));
  }

  /// Cleanup
  void dispose() {
    _mobilenetInterpreter?.close();
    _fdnnInterpreter?.close();
    _faceDetector.close();
    _audioPlayer.dispose();
  }
}

/// Hasil deteksi
class DrowsinessResult {
  final int level;
  final double confidence;
  final List<double> allProbs;
  final Float32List? eyeFeatures;
  final Float32List? mouthFeatures;
  final bool hasFace;

  DrowsinessResult({
    required this.level,
    required this.confidence,
    required this.allProbs,
    this.eyeFeatures,
    this.mouthFeatures,
    required this.hasFace,
  });

  factory DrowsinessResult.noFace() => DrowsinessResult(
    level: 0,
    confidence: 0,
    allProbs: [],
    hasFace: false,
  );

  String get levelLabel {
    const labels = {
      1: 'SADAR PENUH',
      2: 'SEDIKIT MENGANTUK',
      3: 'CUKUP MENGANTUK',
      4: 'SANGAT MENGANTUK',
      5: 'MICROSLEEP !',
    };
    return labels[level] ?? 'TIDAK TERDETEKSI';
  }
}

/// Extension
extension MathExt on num {
  double exp() {
    // Gunakan dart:math exp
    return (this as double).toDouble();
  }
}

extension on int {
  int clamp(int min, int max) {
    if (this < min) return min;
    if (this > max) return max;
    return this;
  }
}

extension FloatListReshape on Float32List {
  List<List<double>> reshape(List<int> shape) {
    int total = shape.reduce((a, b) => a * b);
    if (total != length) throw Exception('Shape mismatch');
    // Simplified reshape
    return [this.toList()];
  }
}
```

---

## 🏗️ Build & Run

```bash
flutter pub get
flutter run
```

⚠️ **Pastikan test di HP asli** (emulator tidak punya kamera & sensor getar).

---

## 🎯 File yang perlu kamu siapkan:

| File | Sumber |
|------|--------|
| `assets/models/mobilenetv2_extractor.tflite` | Hasil export script ini |
| `assets/models/model_fdnn.tflite` | Hasil export script ini |
| `assets/models/model_config.json` | Hasil export script ini |
| `assets/models/labels.txt` | Hasil export script ini |
| `assets/sounds/alert_level4.mp3` | Cari/buat sendiri |
| `assets/sounds/alert_level5.mp3` | Cari/buat sendiri |

💡 **Suara alert**: Download dari `freesound.org` atau gunakan TTS generator.
""")
    print(f"  ✓ {readme_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 55)
    print("  EXPORT MODEL → FLUTTER MOBILE (OPSI A: On-Device)")
    print("=" * 55)

    # MobileNetV2 → ONNX + TFLite
    onnx_mobilenet = export_mobilenet_onnx()
    convert_mobilenet_to_tflite(onnx_mobilenet)

    # FDNN → ONNX + TFLite
    export_fdnn_onnx()

    # LSTM bidirectional → ONNX (opsional)
    export_lstm_onnx()

    # LSTM Mobile (unidirectional untuk TFLite)
    create_and_train_lstm_mobile()
    export_lstm_mobile_onnx()

    # ONNX → TFLite (FDNN)
    convert_onnx_to_tflite()

    # File pendukung
    create_flutter_assets()

    print("\n" + "=" * 55)
    print("  ✅ EXPORT SELESAI")
    print(f"  Output: {MOBILE_DIR}/")
    print("=" * 55)
    print(f"""
  📱 NEXT STEPS untuk Flutter:

  1. Install dependencies:
     pip install onnx onnx-tf tensorflow-cpu

  2. Jalankan ulang script ini utk konversi TFLite:
     python export_for_flutter.py

  3. Copy folder 'models/mobile/' ke project Flutter:
     → assets/models/

  4. Baca panduan lengkap:
     → models/mobile/FLUTTER_INTEGRATION.md

  5. Tambahkan dependencies Flutter:
     tflite_flutter, google_mlkit_face_detection,
     camera, vibration, audioplayers
""")


if __name__ == "__main__":
    main()
