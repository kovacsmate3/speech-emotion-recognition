import numpy as np
import pandas as pd
import pytest
import torch

from ser.bilstm import BiLSTMAttention, BiLSTMConfig, train_and_predict
from ser.metrics import score, summarise
from ser.svm import build_svm


def test_padding_does_not_change_the_output():
    torch.manual_seed(0)
    model = BiLSTMAttention(input_dim=5, num_classes=8).eval()
    long_seq, short_seq = torch.randn(30, 5), torch.randn(12, 5)
    alone = model(short_seq[None], torch.tensor([12]))
    padded = torch.zeros(2, 30, 5)
    padded[0], padded[1, :12] = long_seq, short_seq
    together = model(padded, torch.tensor([30, 12]))
    torch.testing.assert_close(together[1], alone[0], atol=1e-5, rtol=1e-5)


def test_bilstm_learns_a_toy_task_and_is_repeatable():
    rng = np.random.default_rng(0)

    def make(n):
        labels = rng.integers(0, 2, n)
        seqs = [rng.normal(loc=2.0 * lab, size=(rng.integers(5, 15), 3)).astype(np.float32)
                for lab in labels]
        return seqs, labels

    train, val, test = make(64), make(16), make(32)
    cfg = BiLSTMConfig(hidden_size=8, max_epochs=15, learning_rate=1e-2, batch_size=16)
    preds, history = train_and_predict(train, val, test, 2, cfg, seed=1, device=torch.device("cpu"))
    again, _ = train_and_predict(train, val, test, 2, cfg, seed=1, device=torch.device("cpu"))
    assert (preds == test[1]).mean() > 0.9
    assert np.array_equal(preds, again)
    assert history[0]["epoch"] == 1 and 1 <= history[-1]["best_epoch"] <= len(history)


def test_falls_back_to_cpu_when_cuda_is_missing_or_broken(monkeypatch):
    from ser import bilstm

    assert bilstm.pick_device("cpu").type == "cpu"
    monkeypatch.setattr(bilstm.torch.cuda, "is_available", lambda: False)
    assert bilstm.pick_device("cuda").type == "cpu"

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA error: no kernel image is available")

    monkeypatch.setattr(bilstm.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bilstm.torch, "ones", broken)
    assert bilstm.pick_device("auto").type == "cpu"


def test_svm_scaler_is_fitted_on_training_data_only():
    rng = np.random.default_rng(0)
    X_train, y_train = rng.normal(size=(40, 4)), np.repeat([0, 1], 20)
    model = build_svm().fit(X_train, y_train)
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, X_train.mean(axis=0))


def test_score_and_summary():
    s = score(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert s["accuracy"] == pytest.approx(0.75)
    assert s["balanced_accuracy"] == pytest.approx(0.75)
    per_fold = pd.DataFrame({"accuracy": [0.4, 0.6], "balanced_accuracy": [0.5, 0.5],
                             "macro_f1": [0.3, 0.5]})
    summary = summarise(per_fold).set_index("metric")
    assert summary.loc["accuracy", "mean"] == pytest.approx(0.5)
    assert summary.loc["accuracy", "std"] == pytest.approx(np.std([0.4, 0.6], ddof=1))
    assert summary.loc["balanced_accuracy", "std"] == 0
