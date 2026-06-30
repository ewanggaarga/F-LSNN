"""
STEP 1: Ekstraksi Fitur & Vectorization
----------------------------------------
Mengekstrak fitur dari semua gambar di dataset/train menggunakan MobileNetV2 (pretrained).
Hasil vector disimpan sebagai file .npy agar pemrosesan selanjutnya tidak lambat.

Output:
  vectors/Open_features.npy, Open_labels.npy
  vectors/Closed_features.npy, Closed_labels.npy
  vectors/yawn_features.npy, yawn_labels.npy
  vectors/no_yawn_features.npy, no_yawn_labels.npy
"""

import os
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from tqdm import tqdm

# ─── CONFIG ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "train")
VECTOR_DIR = os.path.join(BASE_DIR, "vectors")
BATCH_SIZE = 32
IMG_SIZE = 224  # MobileNetV2 input size

CATEGORIES = ["Open", "Closed", "yawn", "no_yawn"]


def create_model():
    """Load MobileNetV2 pretrained, hapus classifier head untuk feature extraction."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights)
    # Hapus classifier, ambil output dari avgpool (1280-d)
    model.classifier = torch.nn.Identity()
    model.eval()
    return model


def get_transform():
    """Transform sesuai dengan yang digunakan MobileNetV2."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def extract_features(model, image_paths, device, transform):
    """Ekstrak fitur 1280-d dari list gambar."""
    features = []
    valid_paths = []

    for path in tqdm(image_paths, desc="  Extracting", unit="img"):
        try:
            img = Image.open(path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model(tensor)
            features.append(feat.cpu().numpy().flatten())
            valid_paths.append(path)
        except Exception as e:
            print(f"  [WARN] Gagal memproses {path}: {e}")

    return np.array(features, dtype=np.float32), valid_paths


def main():
    print("=" * 60)
    print("  STEP 1: EKSTRAKSI FITUR (MobileNetV2)")
    print("=" * 60)

    # Cek GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Buat folder vectors
    os.makedirs(VECTOR_DIR, exist_ok=True)

    # Load model
    print("\n  Memuat MobileNetV2...")
    model = create_model().to(device)
    transform = get_transform()

    # Proses tiap kategori
    for cat in CATEGORIES:
        cat_dir = os.path.join(DATASET_DIR, cat)
        if not os.path.isdir(cat_dir):
            print(f"\n  [SKIP] Folder '{cat}' tidak ditemukan.")
            continue

        image_paths = [
            os.path.join(cat_dir, f)
            for f in os.listdir(cat_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        print(f"\n  Kategori: '{cat}' → {len(image_paths)} gambar")

        # Ekstrak fitur
        features, valid_paths = extract_features(model, image_paths, device, transform)
        print(f"  Fitur shape: {features.shape}  (berhasil: {len(valid_paths)})")

        # Simpan
        feat_file = os.path.join(VECTOR_DIR, f"{cat}_features.npy")
        np.save(feat_file, features)
        print(f"  ✓ Disimpan: {feat_file}")

    print(f"\n  ✅ SEMUA FITUR TERSIMPAN di '{VECTOR_DIR}/'")
    print("=" * 60)


if __name__ == "__main__":
    main()
