"""
STEP 3: Training Model LSTM & FDNN (Feed-forward Deep Neural Network)
----------------------------------------------------------------------
Dua model untuk klasifikasi 5-level skala kantuk.

Model 1 - FDNN (Feed-forward Deep Neural Network):
  - Fully-connected layers dengan BatchNorm, Dropout
  - Input: 2560-d fitur gabungan (mata + mulut)
  - Output: 5 kelas

Model 2 - LSTM (Long Short-Term Memory):
  - Fitur dibentuk ulang menjadi pseudo-sequence (16 time-step × 160 fitur)
  - 2-layer Bidirectional LSTM
  - Output: 5 kelas

Output:
  models/best_fdnn.pth
  models/best_lstm.pth
  models/training_history.npz
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─── CONFIG ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DIR = os.path.join(BASE_DIR, "vectors")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 100
LR = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 15  # Early stopping
LSTM_HIDDEN = 128
LSTM_NUM_LAYERS = 2
LSTM_SEQ_LEN = 16  # Pseudo-sequence length

# Level labels
LEVEL_NAMES = [
    "Level 1: Sadar Penuh",
    "Level 2: Sedikit Mengantuk",
    "Level 3: Cukup Mengantuk",
    "Level 4: Sangat Mengantuk",
    "Level 5: Microsleep",
]


# ═══════════════════════════════════════════════════════════════
# MODEL 1: FDNN (Feed-forward Deep Neural Network)
# ═══════════════════════════════════════════════════════════════
class FDNN(nn.Module):
    """Feed-forward Deep Neural Network untuk klasifikasi 5-level."""
    def __init__(self, input_dim=2560, num_classes=5, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Block 2
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            # Block 3
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout * 0.75),

            # Block 4
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),

            # Block 5
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # Output
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
# MODEL 2: LSTM
# ═══════════════════════════════════════════════════════════════
class LSTMDrowsiness(nn.Module):
    """Bidirectional LSTM untuk klasifikasi 5-level skala kantuk."""
    def __init__(self, input_dim=160, hidden_dim=128, num_layers=2,
                 num_classes=5, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),  # *2 karena bidirectional
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        lstm_out, (h_n, _) = self.lstm(x)
        # Ambil hidden state terakhir dari kedua arah
        last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)  # (batch, hidden*2)
        return self.fc(last_hidden)


# ═══════════════════════════════════════════════════════════════
# TRAINING HELPERS
# ═══════════════════════════════════════════════════════════════
def set_seed(seed=RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, patience=PATIENCE, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def train_one_epoch(model, loader, criterion, optimizer, device, model_type="fdnn"):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device, model_type="fdnn"):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = criterion(outputs, y)

            total_loss += loss.item() * X.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def train_model(model, train_loader, val_loader, model_name, device):
    """Training loop dengan early stopping."""
    print(f"\n{'='*50}")
    print(f"  Training: {model_name}")
    print(f"{'='*50}")

    # Class weights untuk imbalance handling
    all_y = []
    for _, y in train_loader.dataset:
        all_y.append(y.item() if isinstance(y, torch.Tensor) else y)
    all_y = np.array(all_y)
    class_weights = compute_class_weight("balanced", classes=np.unique(all_y), y=all_y)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6
    )
    early_stop = EarlyStopping(patience=PATIENCE)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0
    best_model_path = os.path.join(MODEL_DIR, f"best_{model_name.lower()}.pth")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.2e}")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        if early_stop(val_loss):
            print(f"  ⏹ Early stopping di epoch {epoch}")
            break

    print(f"  ✅ Best Val Acc: {best_val_acc:.4f} → saved to {best_model_path}")
    return history, best_val_acc


# ═══════════════════════════════════════════════════════════════
# VISUALISASI
# ═══════════════════════════════════════════════════════════════
def plot_history(history_fdnn, history_lstm):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax = axes[0]
    ax.plot(history_fdnn["train_loss"], label="FDNN Train", linewidth=1.5)
    ax.plot(history_fdnn["val_loss"], label="FDNN Val", linewidth=1.5, linestyle="--")
    ax.plot(history_lstm["train_loss"], label="LSTM Train", linewidth=1.5)
    ax.plot(history_lstm["val_loss"], label="LSTM Val", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(history_fdnn["train_acc"], label="FDNN Train", linewidth=1.5)
    ax.plot(history_fdnn["val_acc"], label="FDNN Val", linewidth=1.5, linestyle="--")
    ax.plot(history_lstm["train_acc"], label="LSTM Train", linewidth=1.5)
    ax.plot(history_lstm["val_acc"], label="LSTM Val", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training & Validation Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, "training_history.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  📈 Plot disimpan: {plot_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    set_seed()
    print("=" * 60)
    print(f"  STEP 3: TRAINING LSTM & FDNN  |  Device: {DEVICE}")
    print("=" * 60)

    # ─── Load data ───
    print("\n  Memuat data...")
    X_train = np.load(os.path.join(VECTOR_DIR, "X_train.npy"))
    X_val = np.load(os.path.join(VECTOR_DIR, "X_val.npy"))
    y_train = np.load(os.path.join(VECTOR_DIR, "y_train_level.npy"))
    y_val = np.load(os.path.join(VECTOR_DIR, "y_val_level.npy"))

    # Convert 1-5 → 0-4
    y_train = y_train - 1
    y_val = y_val - 1

    print(f"  X_train: {X_train.shape}  |  y_train: {y_train.shape}")
    print(f"  X_val  : {X_val.shape}    |  y_val  : {y_val.shape}")
    for i in range(5):
        print(f"    Level {i+1}: Train={np.sum(y_train==i)}, Val={np.sum(y_val==i)}")

    # ─── Normalisasi ───
    print("\n  Normalisasi fitur (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # ═══════════════════════════════════════════════════════
    # MODEL 1: FDNN
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 50)
    print("  MODEL 1: FDNN (Feed-forward Deep Neural Network)")
    print("=" * 50)

    # DataLoader FDNN
    train_dataset_fdnn = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset_fdnn = TensorDataset(
        torch.tensor(X_val_scaled, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )
    train_loader_fdnn = DataLoader(train_dataset_fdnn, batch_size=BATCH_SIZE, shuffle=True)
    val_loader_fdnn = DataLoader(val_dataset_fdnn, batch_size=BATCH_SIZE)

    fdnn_model = FDNN(input_dim=X_train_scaled.shape[1], num_classes=5).to(DEVICE)
    total_params = sum(p.numel() for p in fdnn_model.parameters())
    print(f"  Total parameters: {total_params:,}")

    history_fdnn, best_val_fdnn = train_model(
        fdnn_model, train_loader_fdnn, val_loader_fdnn, "FDNN", DEVICE
    )

    # ═══════════════════════════════════════════════════════
    # MODEL 2: LSTM
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 50)
    print("  MODEL 2: LSTM (Bidirectional)")
    print("=" * 50)

    # Reshape fitur → pseudo-sequence untuk LSTM
    # 2560-d → 16 time-steps × 160 fitur
    def reshape_to_sequence(data, seq_len=LSTM_SEQ_LEN):
        n_samples, n_features = data.shape
        feature_per_step = n_features // seq_len
        # Pastikan pas
        if n_features % seq_len != 0:
            # Pad / trim
            n_features_trimmed = feature_per_step * seq_len
            data = data[:, :n_features_trimmed]
        return data.reshape(n_samples, seq_len, -1)

    X_train_seq = reshape_to_sequence(X_train_scaled.copy())
    X_val_seq = reshape_to_sequence(X_val_scaled.copy())
    input_dim_seq = X_train_seq.shape[2]
    print(f"  Input LSTM shape: {X_train_seq.shape}  (seq_len={LSTM_SEQ_LEN}, features={input_dim_seq})")

    train_dataset_lstm = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset_lstm = TensorDataset(
        torch.tensor(X_val_seq, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )
    train_loader_lstm = DataLoader(train_dataset_lstm, batch_size=BATCH_SIZE, shuffle=True)
    val_loader_lstm = DataLoader(val_dataset_lstm, batch_size=BATCH_SIZE)

    lstm_model = LSTMDrowsiness(
        input_dim=input_dim_seq, hidden_dim=LSTM_HIDDEN,
        num_layers=LSTM_NUM_LAYERS, num_classes=5
    ).to(DEVICE)
    total_params_lstm = sum(p.numel() for p in lstm_model.parameters())
    print(f"  Total parameters: {total_params_lstm:,}")

    history_lstm, best_val_lstm = train_model(
        lstm_model, train_loader_lstm, val_loader_lstm, "LSTM", DEVICE
    )

    # ═══════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("  📊 RINGKASAN TRAINING")
    print("=" * 60)
    print(f"  FDNN - Best Val Accuracy: {best_val_fdnn:.4f}")
    print(f"  LSTM - Best Val Accuracy: {best_val_lstm:.4f}")

    # Simpan history
    np.savez(
        os.path.join(MODEL_DIR, "training_history.npz"),
        fdnn_train_loss=history_fdnn["train_loss"],
        fdnn_train_acc=history_fdnn["train_acc"],
        fdnn_val_loss=history_fdnn["val_loss"],
        fdnn_val_acc=history_fdnn["val_acc"],
        lstm_train_loss=history_lstm["train_loss"],
        lstm_train_acc=history_lstm["train_acc"],
        lstm_val_loss=history_lstm["val_loss"],
        lstm_val_acc=history_lstm["val_acc"],
    )

    # Plot
    plot_history(history_fdnn, history_lstm)

    print("\n  ✅ TRAINING SELESAI — Model tersimpan di 'models/'")
    print("=" * 60)


if __name__ == "__main__":
    main()
