"""
STEP 4: Evaluasi & Perbandingan Model
---------------------------------------
Evaluasi final kedua model (FDNN & LSTM) pada test set:
- Confusion Matrix
- Classification Report (Precision, Recall, F1)
- ROC Curve (One-vs-Rest)
- Perbandingan akurasi per level

Output:
  models/evaluation_report.txt
  models/confusion_matrix.png
  models/roc_curves.png
  models/per_level_accuracy.png
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    accuracy_score, precision_recall_fscore_support
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ─── CONFIG ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DIR = os.path.join(BASE_DIR, "vectors")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
LSTM_SEQ_LEN = 16

LEVEL_NAMES = [
    "Level 1\nSadar Penuh",
    "Level 2\nSedikit Mengantuk",
    "Level 3\nCukup Mengantuk",
    "Level 4\nSangat Mengantuk",
    "Level 5\nMicrosleep",
]

LEVEL_SHORT = ["L1: Sadar", "L2: Sedikit", "L3: Cukup", "L4: Sangat", "L5: Microsleep"]


# ═══════════════════════════════════════════════════════════════
# Import model dari step3
# ═══════════════════════════════════════════════════════════════
import sys
sys.path.insert(0, BASE_DIR)

from step3_train_lstm_fdnn import FDNN, LSTMDrowsiness


def load_test_data():
    """Muat dan normalisasi test data."""
    X_test = np.load(os.path.join(VECTOR_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(VECTOR_DIR, "y_test_level.npy"))
    y_test = y_test - 1  # 1-5 → 0-4

    # Fit scaler dari train data, apply ke test
    X_train = np.load(os.path.join(VECTOR_DIR, "X_train.npy"))
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_test_scaled, y_test


def evaluate_fdnn(X_test, y_test):
    """Evaluasi model FDNN."""
    print("\n  [FDNN] Loading model...")
    model = FDNN(input_dim=X_test.shape[1], num_classes=5).to(DEVICE)
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_fdnn.pth"),
        map_location=DEVICE, weights_only=True
    ))
    model.eval()

    dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_preds, all_probs = [], []
    with torch.no_grad():
        for X, _ in tqdm(loader, desc="  FDNN Eval", unit="batch"):
            X = X.to(DEVICE)
            outputs = model(X)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_probs.append(probs)

    return np.array(all_preds), np.concatenate(all_probs, axis=0)


def evaluate_lstm(X_test, y_test):
    """Evaluasi model LSTM."""
    print("\n  [LSTM] Loading model...")

    # Reshape ke sequence
    n_features = X_test.shape[1]
    feature_per_step = n_features // LSTM_SEQ_LEN
    n_features_trimmed = feature_per_step * LSTM_SEQ_LEN
    X_seq = X_test[:, :n_features_trimmed].reshape(-1, LSTM_SEQ_LEN, feature_per_step)
    input_dim = X_seq.shape[2]

    model = LSTMDrowsiness(input_dim=input_dim, num_classes=5).to(DEVICE)
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_lstm.pth"),
        map_location=DEVICE, weights_only=True
    ))
    model.eval()

    dataset = TensorDataset(
        torch.tensor(X_seq, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)

    all_preds, all_probs = [], []
    with torch.no_grad():
        for X, _ in tqdm(loader, desc="  LSTM Eval", unit="batch"):
            X = X.to(DEVICE)
            outputs = model(X)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_probs.append(probs)

    return np.array(all_preds), np.concatenate(all_probs, axis=0)


# ═══════════════════════════════════════════════════════════════
# VISUALISASI
# ═══════════════════════════════════════════════════════════════
def plot_confusion_matrix(cm, model_name, save_path):
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"

    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
                xticklabels=LEVEL_SHORT, yticklabels=LEVEL_SHORT,
                vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Proporsi"})
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ CM saved: {save_path}")


def plot_roc_curves(y_test, probs_fdnn, probs_lstm, save_path):
    """Plot ROC curves (One-vs-Rest) untuk kedua model."""
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (probs, name) in zip(axes, [(probs_fdnn, "FDNN"), (probs_lstm, "LSTM")]):
        for i in range(5):
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=2, label=f"L{i+1} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves - {name}", fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ ROC saved: {save_path}")


def plot_per_level_accuracy(y_test, preds_fdnn, preds_lstm, save_path):
    """Barchart akurasi per level."""
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(5)
    width = 0.35

    acc_fdnn, acc_lstm = [], []
    for i in range(5):
        mask = y_test == i
        acc_fdnn.append(accuracy_score(y_test[mask], preds_fdnn[mask]))
        acc_lstm.append(accuracy_score(y_test[mask], preds_lstm[mask]))

    bars1 = ax.bar(x - width/2, acc_fdnn, width, label="FDNN", color="#2196F3", edgecolor="black")
    bars2 = ax.bar(x + width/2, acc_lstm, width, label="LSTM", color="#FF9800", edgecolor="black")

    # Tambahkan nilai di atas bar
    for bar, val in zip(bars1, acc_fdnn):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar, val in zip(bars2, acc_lstm):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_SHORT, fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Level Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Per-level accuracy saved: {save_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print(f"  STEP 4: EVALUASI & PERBANDINGAN MODEL  |  Device: {DEVICE}")
    print("=" * 60)

    # Load test data
    print("\n  Memuat test data...")
    X_test, y_test = load_test_data()
    print(f"  X_test: {X_test.shape}  |  y_test: {y_test.shape}")
    for i in range(5):
        print(f"    Level {i+1}: {np.sum(y_test == i)} sampel")

    # ─── Evaluate FDNN ───
    preds_fdnn, probs_fdnn = evaluate_fdnn(X_test, y_test)
    acc_fdnn = accuracy_score(y_test, preds_fdnn)
    cm_fdnn = confusion_matrix(y_test, preds_fdnn)
    _, _, f1_fdnn, _ = precision_recall_fscore_support(y_test, preds_fdnn, average="weighted")

    # ─── Evaluate LSTM ───
    preds_lstm, probs_lstm = evaluate_lstm(X_test, y_test)
    acc_lstm = accuracy_score(y_test, preds_lstm)
    cm_lstm = confusion_matrix(y_test, preds_lstm)
    _, _, f1_lstm, _ = precision_recall_fscore_support(y_test, preds_lstm, average="weighted")

    # ─── REPORT ───
    report_path = os.path.join(MODEL_DIR, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  EVALUASI DETEKSI KANTUK 5-LEVEL\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"{'METRIC':<30} {'FDNN':>12} {'LSTM':>12}\n")
        f.write("-" * 54 + "\n")
        f.write(f"{'Overall Accuracy':<30} {acc_fdnn:>11.4f} {acc_lstm:>11.4f}\n")
        f.write(f"{'Weighted F1-Score':<30} {f1_fdnn:>11.4f} {f1_lstm:>11.4f}\n\n")

        f.write("-" * 54 + "\n")
        f.write("FDNN - Classification Report:\n")
        f.write(classification_report(y_test, preds_fdnn, target_names=LEVEL_SHORT, digits=4))
        f.write("\n")
        f.write("LSTM - Classification Report:\n")
        f.write(classification_report(y_test, preds_lstm, target_names=LEVEL_SHORT, digits=4))

        f.write("\n" + "=" * 54 + "\n")
        f.write("Per-Level Accuracy:\n")
        f.write("-" * 54 + "\n")
        f.write(f"{'Level':<25} {'FDNN':>12} {'LSTM':>12}\n")
        for i in range(5):
            mask = y_test == i
            a_f = accuracy_score(y_test[mask], preds_fdnn[mask])
            a_l = accuracy_score(y_test[mask], preds_lstm[mask])
            f.write(f"{LEVEL_SHORT[i]:<25} {a_f:>11.4f} {a_l:>11.4f}\n")

    print(f"\n  ✓ Report saved: {report_path}")

    # ─── Cetak ringkasan ───
    print("\n" + "=" * 60)
    print("  📊 HASIL EVALUASI FINAL")
    print("=" * 60)
    print(f"\n  {'METRIC':<30} {'FDNN':>12} {'LSTM':>12}")
    print(f"  {'-'*54}")
    print(f"  {'Overall Accuracy':<30} {acc_fdnn:>11.4f} {acc_lstm:>11.4f}")
    print(f"  {'Weighted F1-Score':<30} {f1_fdnn:>11.4f} {f1_lstm:>11.4f}")
    print(f"\n  Per-Level Accuracy:")
    for i in range(5):
        mask = y_test == i
        a_f = accuracy_score(y_test[mask], preds_fdnn[mask])
        a_l = accuracy_score(y_test[mask], preds_lstm[mask])
        print(f"    {LEVEL_SHORT[i]:<25} FDNN={a_f:.4f}  LSTM={a_l:.4f}")

    # ─── Visualisasi ───
    print("\n  Membuat plot evaluasi...")
    plot_confusion_matrix(cm_fdnn, "FDNN",
                          os.path.join(MODEL_DIR, "confusion_matrix_fdnn.png"))
    plot_confusion_matrix(cm_lstm, "LSTM",
                          os.path.join(MODEL_DIR, "confusion_matrix_lstm.png"))
    plot_roc_curves(y_test, probs_fdnn, probs_lstm,
                    os.path.join(MODEL_DIR, "roc_curves.png"))
    plot_per_level_accuracy(y_test, preds_fdnn, preds_lstm,
                            os.path.join(MODEL_DIR, "per_level_accuracy.png"))

    print("\n  ✅ EVALUASI SELESAI — Semua hasil di 'models/'")
    print("=" * 60)


if __name__ == "__main__":
    main()
