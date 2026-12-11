"""Dataset loading and stratified, non-overlapping partitions."""
from dataclasses import dataclass
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DigitsSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    images: np.ndarray
    labels: np.ndarray


def load_split(seed: int = 42) -> DigitsSplit:
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)
    indexes = np.arange(len(labels))
    train_idx, hold_idx = train_test_split(
        indexes, test_size=0.30, stratify=labels, random_state=seed
    )
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.5, stratify=labels[hold_idx], random_state=seed
    )
    return DigitsSplit(train_idx, val_idx, test_idx, images, labels)
