"""
STEP 2: Persiapan Data 5-Level Skala Kantuk
---------------------------------------------
Menggabungkan fitur mata (Open/Closed) dan mulut (yawn/no_yawn) 
menjadi dataset dengan 5 level skala kantuk.

Mapping Level:
  Level 1 = Sadar Penuh    : Open + no_yawn  (subset A)
  Level 2 = Sedikit Mengantuk : Open + no_yawn  (subset B) 
  Level 3 = Cukup Mengantuk  : Open + yawn
  Level 4 = Sangat Mengantuk : Closed + yawn
  Level 5 = Microsleep       : Closed + no_yawn

Output:
  vectors/X_data.npy   → gabungan fitur [eye_features | mouth_features] (2560-d)
  vectors/y_level.npy  → label level 1-5
  vectors/y_eye.npy    → label biner mata (0=Closed, 1=Open)
  vectors/y_mouth.npy  → label biner mulut (0=no_yawn, 1=yawn)
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

# ─── CONFIG ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DIR = os.path.join(BASE_DIR, "vectors")
RANDOM_SEED = 42

# Deskripsi level (untuk referensi)
LEVEL_LABELS = {
    1: "Sadar Penuh (Gerakan Wajah aktif, garis pandang cepat)",
    2: "Sedikit Mengantuk (Garis Pandang melambat, bibir mulai terbuka)",
    3: "Cukup Mengantuk (Kedipan Melambat dan Intens, pergerakan mulut pasif)",
    4: "Sangat Mengantuk (Kedipan terasa dipaksakan, sering menguap)",
    5: "Microsleep (Kelopak mata tertutup, kepala merunduk)",
}


def load_features():
    """Muat semua fitur dari folder vectors."""
    data = {}
    for cat in ["Open", "Closed", "yawn", "no_yawn"]:
        path = os.path.join(VECTOR_DIR, f"{cat}_features.npy")
        if os.path.exists(path):
            data[cat] = np.load(path)
            print(f"  Loaded '{cat}': {data[cat].shape}")
        else:
            raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return data


def pair_and_label(data):
    """
    Pasangkan fitur mata dan mulut secara acak,
    lalu tetapkan 5-level skala kantuk.

    Strategi:
    - Ambil semua kombinasi fitur mata (Open/Closed) dan mulut (yawn/no_yawn)
    - Pasangkan secara acak dengan jumlah yang seimbang
    - Tetapkan level berdasarkan kombinasi
    """
    np.random.seed(RANDOM_SEED)

    open_feat = data["Open"]
    closed_feat = data["Closed"]
    yawn_feat = data["yawn"]
    no_yawn_feat = data["no_yawn"]

    print(f"\n  Membuat pasangan fitur mata & mulut...")

    # ─── Level 1: Open + no_yawn (subset pertama) ───
    n_l1 = min(len(open_feat), len(no_yawn_feat)) // 2
    idx_open = np.random.choice(len(open_feat), n_l1, replace=False)
    idx_noya = np.random.choice(len(no_yawn_feat), n_l1, replace=False)
    eye_l1 = open_feat[idx_open]
    mouth_l1 = no_yawn_feat[idx_noya]
    combined_l1 = np.concatenate([eye_l1, mouth_l1], axis=1)
    y_level_l1 = np.full(n_l1, 1, dtype=np.int32)
    y_eye_l1 = np.ones(n_l1, dtype=np.int32)      # 1 = Open
    y_mouth_l1 = np.zeros(n_l1, dtype=np.int32)    # 0 = no_yawn
    print(f"  Level 1 (Open+no_yawn A) : {n_l1} sampel")

    # ─── Level 2: Open + no_yawn (subset kedua) ───
    # Gunakan sisa dari Open dan no_yawn
    mask_open_used = np.zeros(len(open_feat), dtype=bool)
    mask_open_used[idx_open] = True
    remaining_open = np.where(~mask_open_used)[0]

    mask_noya_used = np.zeros(len(no_yawn_feat), dtype=bool)
    mask_noya_used[idx_noya] = True
    remaining_noya = np.where(~mask_noya_used)[0]

    n_l2 = min(len(remaining_open), len(remaining_noya))
    if n_l2 > 0:
        idx_open2 = np.random.choice(remaining_open, n_l2, replace=False)
        idx_noya2 = np.random.choice(remaining_noya, n_l2, replace=False)
        eye_l2 = open_feat[idx_open2]
        mouth_l2 = no_yawn_feat[idx_noya2]
        combined_l2 = np.concatenate([eye_l2, mouth_l2], axis=1)
        y_level_l2 = np.full(n_l2, 2, dtype=np.int32)
        y_eye_l2 = np.ones(n_l2, dtype=np.int32)
        y_mouth_l2 = np.zeros(n_l2, dtype=np.int32)
    else:
        combined_l2 = np.empty((0, eye_l1.shape[1] + mouth_l1.shape[1]), dtype=np.float32)
        y_level_l2 = np.array([], dtype=np.int32)
        y_eye_l2 = np.array([], dtype=np.int32)
        y_mouth_l2 = np.array([], dtype=np.int32)
    print(f"  Level 2 (Open+no_yawn B) : {n_l2} sampel")

    # ─── Level 3: Open + yawn ───
    n_l3 = min(len(open_feat), len(yawn_feat))
    idx_open3 = np.random.choice(len(open_feat), n_l3, replace=False)
    idx_yawn3 = np.random.choice(len(yawn_feat), n_l3, replace=False)
    eye_l3 = open_feat[idx_open3]
    mouth_l3 = yawn_feat[idx_yawn3]
    combined_l3 = np.concatenate([eye_l3, mouth_l3], axis=1)
    y_level_l3 = np.full(n_l3, 3, dtype=np.int32)
    y_eye_l3 = np.ones(n_l3, dtype=np.int32)
    y_mouth_l3 = np.ones(n_l3, dtype=np.int32)     # 1 = yawn
    print(f"  Level 3 (Open+yawn)     : {n_l3} sampel")

    # ─── Level 4: Closed + yawn ───
    n_l4 = min(len(closed_feat), len(yawn_feat))
    idx_closed4 = np.random.choice(len(closed_feat), n_l4, replace=False)
    idx_yawn4 = np.random.choice(len(yawn_feat), n_l4, replace=False)
    eye_l4 = closed_feat[idx_closed4]
    mouth_l4 = yawn_feat[idx_yawn4]
    combined_l4 = np.concatenate([eye_l4, mouth_l4], axis=1)
    y_level_l4 = np.full(n_l4, 4, dtype=np.int32)
    y_eye_l4 = np.zeros(n_l4, dtype=np.int32)      # 0 = Closed
    y_mouth_l4 = np.ones(n_l4, dtype=np.int32)
    print(f"  Level 4 (Closed+yawn)   : {n_l4} sampel")

    # ─── Level 5: Closed + no_yawn ───
    n_l5 = min(len(closed_feat), len(no_yawn_feat))
    idx_closed5 = np.random.choice(len(closed_feat), n_l5, replace=False)
    idx_noya5 = np.random.choice(len(no_yawn_feat), n_l5, replace=False)
    eye_l5 = closed_feat[idx_closed5]
    mouth_l5 = no_yawn_feat[idx_noya5]
    combined_l5 = np.concatenate([eye_l5, mouth_l5], axis=1)
    y_level_l5 = np.full(n_l5, 5, dtype=np.int32)
    y_eye_l5 = np.zeros(n_l5, dtype=np.int32)
    y_mouth_l5 = np.zeros(n_l5, dtype=np.int32)
    print(f"  Level 5 (Closed+no_yawn): {n_l5} sampel")

    # ─── Gabungkan semua ───
    X_all = np.concatenate([combined_l1, combined_l2, combined_l3,
                            combined_l4, combined_l5], axis=0)
    y_level = np.concatenate([y_level_l1, y_level_l2, y_level_l3,
                              y_level_l4, y_level_l5])
    y_eye = np.concatenate([y_eye_l1, y_eye_l2, y_eye_l3,
                            y_eye_l4, y_eye_l5])
    y_mouth = np.concatenate([y_mouth_l1, y_mouth_l2, y_mouth_l3,
                              y_mouth_l4, y_mouth_l5])

    return X_all, y_level, y_eye, y_mouth


def main():
    print("=" * 60)
    print("  STEP 2: PERSIAPAN DATA 5-LEVEL SKALA KANTUK")
    print("=" * 60)

    # Tampilkan mapping level
    print("\n  📋 MAPPING 5 LEVEL SKALA KANTUK:")
    for lv, desc in LEVEL_LABELS.items():
        print(f"    Level {lv}: {desc}")

    # Muat fitur
    print("\n  Memuat vector fitur...")
    data = load_features()

    # Pairing & labeling
    X, y_level, y_eye, y_mouth = pair_and_label(data)

    print(f"\n  📊 TOTAL DATASET: {len(X)} sampel")
    print(f"  Dimensi fitur: {X.shape[1]}")
    print(f"\n  Distribusi Level:")
    for lv in range(1, 6):
        count = np.sum(y_level == lv)
        print(f"    Level {lv}: {count} ({100*count/len(y_level):.1f}%)")

    # ─── Split: Train / Val / Test (70/15/15) ───
    print("\n  Membagi dataset → Train 70% / Val 15% / Test 15%")
    X_train, X_temp, y_train, y_temp, ye_train, ye_temp, ym_train, ym_temp = train_test_split(
        X, y_level, y_eye, y_mouth, test_size=0.30, random_state=RANDOM_SEED, stratify=y_level
    )
    X_val, X_test, y_val, y_test, ye_val, ye_test, ym_val, ym_test = train_test_split(
        X_temp, y_temp, ye_temp, ym_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )

    print(f"  Train : {len(X_train)} | Val : {len(X_val)} | Test : {len(X_test)}")

    # Simpan semua
    print("\n  Menyimpan ke 'vectors/'...")
    np.save(os.path.join(VECTOR_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(VECTOR_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(VECTOR_DIR, "X_test.npy"), X_test)

    np.save(os.path.join(VECTOR_DIR, "y_train_level.npy"), y_train)
    np.save(os.path.join(VECTOR_DIR, "y_val_level.npy"), y_val)
    np.save(os.path.join(VECTOR_DIR, "y_test_level.npy"), y_test)

    # Simpan juga label biner untuk referensi
    np.save(os.path.join(VECTOR_DIR, "y_train_eye.npy"), ye_train)
    np.save(os.path.join(VECTOR_DIR, "y_val_eye.npy"), ye_val)
    np.save(os.path.join(VECTOR_DIR, "y_test_eye.npy"), ye_test)

    np.save(os.path.join(VECTOR_DIR, "y_train_mouth.npy"), ym_train)
    np.save(os.path.join(VECTOR_DIR, "y_val_mouth.npy"), ym_val)
    np.save(os.path.join(VECTOR_DIR, "y_test_mouth.npy"), ym_test)

    # Simpan juga data gabungan penuh
    np.save(os.path.join(VECTOR_DIR, "X_data.npy"), X)
    np.save(os.path.join(VECTOR_DIR, "y_level.npy"), y_level)

    print("\n  ✅ SEMUA DATA TERSIMPAN di 'vectors/'")
    print("=" * 60)


if __name__ == "__main__":
    main()
