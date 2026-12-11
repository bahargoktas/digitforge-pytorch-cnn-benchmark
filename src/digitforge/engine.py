"""Train on train only, select checkpoint via validation, score test once."""
import copy
import random
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from .data import load_split
from .models import make_model


@dataclass
class RunResult:
    model: str
    epochs: int
    selected_epoch: int
    validation_accuracy: float
    test_accuracy: float
    test_macro_f1: float
    confusion: list[list[int]]

    def to_dict(self):
        return vars(self)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'use_deterministic_algorithms'):
        torch.use_deterministic_algorithms(True)


def loader(split, idx, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    x = torch.from_numpy(split.images[idx, None, :, :].copy())
    y = torch.from_numpy(split.labels[idx].copy())
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=generator)


@torch.no_grad()
def predict(model: nn.Module, data_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions, targets = [], []
    for x, y in data_loader:
        predictions.append(model(x).argmax(dim=1).numpy())
        targets.append(y.numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def train_one(name: str, epochs: int, batch_size: int, lr: float, seed: int, output: Path) -> RunResult:
    if epochs <= 0 or batch_size <= 0 or lr <= 0:
        raise ValueError("epochs, batch-size and learning-rate must be positive")
    set_seed(seed)
    split = load_split(seed)
    train_dl = loader(split, split.train_idx, batch_size, True, seed)
    val_dl = loader(split, split.val_idx, batch_size, False, seed)
    test_dl = loader(split, split.test_idx, batch_size, False, seed)
    model = make_model(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_accuracy, best_epoch, best_weights = -1.0, 0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_dl:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        y_true, y_pred = predict(model, val_dl)
        accuracy = float(accuracy_score(y_true, y_pred))
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_weights = copy.deepcopy(model.state_dict())

    assert best_weights is not None
    model.load_state_dict(best_weights)
    y_true, y_pred = predict(model, test_dl)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model": name,
                "seed": seed, "selected_epoch": best_epoch}, output / f"{name}.pt")
    return RunResult(
        model=name, epochs=epochs, selected_epoch=best_epoch,
        validation_accuracy=best_accuracy,
        test_accuracy=float(accuracy_score(y_true, y_pred)),
        test_macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=list(range(10))).tolist(),
    )
