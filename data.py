"""CIFAR-10 loading, stratified split, normalization and transforms."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def load_cifar10(root: str, train: bool, download: bool = False):
    """Load CIFAR-10 from ``root`` (parent of ``cifar-10-batches-py``)."""
    return datasets.CIFAR10(root=root, train=train, download=download)


def stratified_split(targets, train_per_class: int, val_per_class: int, seed: int):
    """Return (train_idx, val_idx) split per-class (stratified) with a fixed RNG.

    ``targets`` is a sequence of integer labels ordered as the dataset is.
    """
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(int(targets.max()) + 1):
        idx_c = np.where(targets == c)[0]
        perm = rng.permutation(idx_c)
        train_idx.append(perm[:train_per_class])
        val_idx.append(perm[train_per_class:train_per_class + val_per_class])
    return np.concatenate(train_idx), np.concatenate(val_idx)


class TensorSubset(Dataset):
    """Dataset subset that applies a transform to the raw PIL images."""

    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.dataset[int(self.indices[i])]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def compute_mean_std(dataset, indices, batch_size: int = 1024):
    """Per-channel RGB mean/std over ``indices`` only (used for normalization).

    Computed from the train split so that validation/test statistics are not
    leaked into normalization.
    """
    loader = DataLoader(
        TensorSubset(dataset, indices, transforms.ToTensor()),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    psum = torch.zeros(3, dtype=torch.float64)
    psum_sq = torch.zeros(3, dtype=torch.float64)
    count = 0
    for x, _ in loader:
        psum += x.sum(dim=(0, 2, 3)).to(torch.float64)
        psum_sq += (x ** 2).sum(dim=(0, 2, 3)).to(torch.float64)
        count += x.shape[0] * x.shape[2] * x.shape[3]
    mean = psum / count
    var = (psum_sq / count) - (mean ** 2)
    std = var.clamp(min=0.0).sqrt()
    return mean.float(), std.float()


def get_transforms(train: bool, mean, std):
    """Train: pad4 + random crop 32 + horizontal flip. Eval: no random aug."""
    normalize = transforms.Normalize(mean=mean, std=std)
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([transforms.ToTensor(), normalize])
