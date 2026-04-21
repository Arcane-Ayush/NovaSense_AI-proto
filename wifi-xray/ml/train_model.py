"""
NovaSense — People Count Model Trainer
========================================
Trains a Conv1D + LSTM model to predict the number of people in a room
from WiFi CSI features.

Classes:
  0 → 0 people  (empty room)
  1 → 1 person
  2 → 2 people
  3 → 3+ people

Architecture:
  Conv1D (feature extraction across subcarriers)
  → LSTM (temporal sequence modelling)
  → Linear (4-class softmax output)

Usage:
  cd wifi-xray/ml
  python train_model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import csv
import os

# ─── 1. Neural Network Architecture ──────────────────────────────────────────
class CSINet(nn.Module):
    """
    Conv1D + LSTM network for WiFi CSI people counting.

    Input shape:  (batch, seq_len=10, features=58)
                  features = motion_score + dominant_freq + 56 amp_var subcarriers
    Output shape: (batch, 4)  — logits for 0/1/2/3+ people
    """
    def __init__(self, num_classes=5):
        super(CSINet, self).__init__()
        # Conv1D over the feature dimension to extract subcarrier patterns
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm1d(32)
        self.bn2   = nn.BatchNorm1d(16)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(2)
        self.drop  = nn.Dropout(0.3)

        # After two pools of 2: 54 → 27 → 13 (floor), then ×16 channels
        conv_out_size = (54 // 2) // 2 * 16   # = 13 * 16 = 208

        # LSTM over the time sequence
        self.lstm  = nn.LSTM(input_size=conv_out_size, hidden_size=128,
                             num_layers=2, batch_first=True, dropout=0.3)
        self.fc    = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, features)
        batch_size, seq_len, features = x.size()

        # Reshape to process each time-step through Conv1D
        x = x.view(batch_size * seq_len, 1, features)   # (B*T, 1, F)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten conv output, reshape back to sequence
        x = x.view(batch_size, seq_len, -1)             # (B, T, conv_out)
        x = self.drop(x)

        lstm_out, _ = self.lstm(x)
        last_out    = lstm_out[:, -1, :]                 # use final timestep
        return self.fc(last_out)


# ─── 2. Data Loading ──────────────────────────────────────────────────────────
def load_data(seq_len: int = 10):
    """
    Load all four people-count CSV datasets and build sliding-window sequences.

    Returns:
        X: FloatTensor  (N, seq_len, 58)
        y: LongTensor   (N,)
    """
    print("Loading datasets...")

    # Map class index → CSV filename
    classes = [
        ("0_people",      0),
        ("1_person",      1),
        ("2_people",      2),
        ("3_people",      3),
        ("4plus_people",  4),
    ]

    X, y = [], []
    for label_name, label_idx in classes:
        # Try parent directory first (wifi-xray/), then same dir
        candidates = [
            os.path.join(os.path.dirname(__file__), "..", f"dataset_{label_name}.csv"),
            f"dataset_{label_name}.csv",
        ]
        filename = next((p for p in candidates if os.path.exists(p)), None)

        if filename is None:
            print(f"  ✗ MISSING: dataset_{label_name}.csv  (run synthetic_data_gen_people.py first)")
            continue

        with open(filename, "r") as f:
            reader = csv.reader(f)
            next(reader)   # skip header

            buffer = []
            for row in reader:
                # Columns: label, motion_score, dominant_freq, amp_var_0…51
                features = [float(v) for v in row[1:]]   # 54 values  (2 + 52 subcarriers)
                buffer.append(features)

                if len(buffer) == seq_len:
                    X.append(list(buffer))
                    y.append(label_idx)
                    buffer.pop(0)   # sliding window step = 1

        count = sum(1 for yi in y if yi == label_idx)
        print(f"  ✓ {label_name:20s}  →  {count:,} sequences (label={label_idx})")

    if not X:
        return None, None

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


# ─── 3. Training Loop ─────────────────────────────────────────────────────────
def train():
    SEQ_LEN    = 10
    EPOCHS     = 30
    BATCH_SIZE = 64
    LR         = 3e-4

    X, y = load_data(seq_len=SEQ_LEN)
    if X is None:
        print("\nERROR: No data found. Run synthetic_data_gen_people.py first.")
        return

    n_samples = len(X)
    print(f"\nTotal sequences: {n_samples:,}")
    print(f"Input shape:     {tuple(X.shape)}")
    print(f"Classes:         0/1/2/3/4+ people")
    print(f"Features/frame:  54  (motion_score + dominant_freq + 52 amp_var)")
    print(f"\nStarting training ({EPOCHS} epochs, batch={BATCH_SIZE}, lr={LR})...")
    print("─" * 50)

    model     = CSINet(num_classes=5)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Shuffle
    perm = torch.randperm(n_samples)
    X, y = X[perm], y[perm]

    for epoch in range(EPOCHS):
        model.train()
        total_loss   = 0.0
        correct      = 0

        for i in range(0, n_samples, BATCH_SIZE):
            bX = X[i:i + BATCH_SIZE]
            by = y[i:i + BATCH_SIZE]

            optimizer.zero_grad()
            out  = model(bX)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(bX)
            correct    += (out.argmax(dim=1) == by).sum().item()

        scheduler.step()
        avg_loss = total_loss / n_samples
        acc      = correct / n_samples * 100
        print(f"  Epoch {epoch+1:>2}/{EPOCHS}  |  Loss: {avg_loss:.4f}  |  Acc: {acc:5.1f}%")

    print("─" * 50)
    print("Training complete!")

    # ─── 4. Export to ONNX ────────────────────────────────────────────────────
    model.eval()

    # Dummy input: (batch=1, seq_len=10, features=54)  — 52 subcarriers + 2
    dummy_input = torch.randn(1, SEQ_LEN, 54)

    onnx_path = os.path.join(os.path.dirname(__file__), "..", "csi_model.onnx")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"\nSUCCESS: Model saved →  {os.path.abspath(onnx_path)}")
    print("Next step → cd ../backend && python server.py")


if __name__ == "__main__":
    train()