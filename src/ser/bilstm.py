"""BiLSTM with attention pooling on eGeMAPS frame features (LLDs).

Architecture and training settings are the ones from the submitted notebook.
What changed is the evaluation around it: the model is now trained and
scored once per actor fold instead of on a single split.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence


@dataclass(frozen=True)
class BiLSTMConfig:
    max_seq_len: int = 600        # frames (10 ms each); longer clips are cut
    batch_size: int = 32
    hidden_size: int = 96
    num_layers: int = 2
    dropout: float = 0.5
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    max_epochs: int = 40
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.002
    grad_clip: float = 1.0
    lr_factor: float = 0.5
    lr_patience: int = 3
    lr_threshold: float = 0.005
    min_lr: float = 1e-5

    def as_dict(self) -> dict:
        return asdict(self)


class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden_size: int = 96,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        out_dim = 2 * hidden_size
        self.attention = nn.Sequential(nn.Linear(out_dim, 1), nn.Tanh())
        self.classifier = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """``x`` is (batch, time, features), sorted by length, longest first."""
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=True)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        steps = torch.arange(out.size(1), device=out.device)
        mask = (steps[None, :] < lengths.to(out.device)[:, None]).unsqueeze(-1)
        scores = self.attention(out).masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = (out * weights).sum(dim=1)
        return self.classifier(context)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_deterministic() -> None:
    """Ask PyTorch for repeatable kernels. Must run before the first CUDA call."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def pick_device(requested: str = "auto") -> torch.device:
    """CUDA if asked for (or available, with ``auto``) and working; otherwise CPU."""
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        try:
            torch.ones(1, device="cuda").add_(1).item()
            return torch.device("cuda")
        except RuntimeError as err:  # broken driver or out of memory
            print(f"CUDA is present but failed ({err}); using the CPU")
    elif requested == "cuda":
        print("CUDA was requested but is not available; using the CPU")
    return torch.device("cpu")


def frame_stats(sequences) -> tuple[np.ndarray, np.ndarray]:
    frames = np.concatenate([s for s in sequences if len(s)], axis=0)
    return frames.mean(axis=0, keepdims=True), frames.std(axis=0, keepdims=True) + 1e-8


def _batches(seqs, labels, batch_size, rng=None):
    order = np.arange(len(seqs))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        idx = sorted(idx, key=lambda i: -len(seqs[i]))  # longest first, for packing
        x = pad_sequence([seqs[i] for i in idx], batch_first=True)
        lengths = torch.tensor([len(seqs[i]) for i in idx], dtype=torch.long)
        y = torch.tensor([labels[i] for i in idx], dtype=torch.long)
        yield x, lengths, y, idx


def _run_epoch(model, seqs, labels, criterion, device, batch_size, optimizer=None,
               rng=None, grad_clip=1.0):
    training = optimizer is not None
    model.train(training)
    total_loss, preds = 0.0, np.empty(len(seqs), dtype=np.int64)
    with torch.set_grad_enabled(training):
        for x, lengths, y, idx in _batches(seqs, labels, batch_size, rng if training else None):
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item() * len(idx)
            preds[idx] = logits.argmax(dim=1).cpu().numpy()
    accuracy = float((preds == np.asarray(labels)).mean())
    return total_loss / len(seqs), accuracy, preds


def train_and_predict(train, val, test, num_classes: int, cfg: BiLSTMConfig, seed: int,
                      device: torch.device):
    """Train on ``train``, early-stop on ``val``, predict ``test``.

    Each argument is a (list of frame arrays, list of integer labels) pair.
    Frame statistics for normalisation come from the training actors only.
    Returns (test predictions, per-epoch history).
    """
    seed_everything(seed)
    clip = lambda s: s[: cfg.max_seq_len]
    mean, std = frame_stats([clip(s) for s in train[0]])
    to_tensors = lambda seqs: [torch.from_numpy(((clip(s) - mean) / std).astype(np.float32))
                               for s in seqs]
    tr_x, va_x, te_x = to_tensors(train[0]), to_tensors(val[0]), to_tensors(test[0])
    tr_y, va_y, te_y = list(train[1]), list(val[1]), list(test[1])

    model = BiLSTMAttention(tr_x[0].shape[1], num_classes, cfg.hidden_size, cfg.num_layers,
                            cfg.dropout).to(device)
    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=np.asarray(tr_y))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience,
        threshold=cfg.lr_threshold, min_lr=cfg.min_lr)

    rng = np.random.default_rng(seed)
    best_loss, best_state, best_epoch, waited = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, cfg.max_epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc, _ = _run_epoch(model, tr_x, tr_y, criterion, device, cfg.batch_size,
                                        optimizer, rng, cfg.grad_clip)
        va_loss, va_acc, _ = _run_epoch(model, va_x, va_y, criterion, device, cfg.batch_size)
        scheduler.step(va_loss)
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        if va_loss < best_loss - cfg.early_stopping_min_delta:
            best_loss, best_epoch, waited = va_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.early_stopping_patience:
                break
    for row in history:
        row["best_epoch"] = best_epoch
    model.load_state_dict(best_state)
    _, _, test_preds = _run_epoch(model, te_x, te_y, criterion, device, cfg.batch_size)
    return test_preds, history
