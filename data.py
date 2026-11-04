"""CIFAR-10 loading, stratified split, normalization and transforms."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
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


def load_cifar10_tensors(root: str, train: bool):
    """Load CIFAR-10 straight from the raw batches into in-memory tensors.

    Returns ``(images, labels)`` with images as a ``uint8`` tensor of shape
    ``(N, 3, 32, 32)`` (HWC-ordered rows reshaped to CHW) and labels ``(N,)``.
    No PIL decode and no per-epoch re-pickle: this is the fast path for the
    Windows training loop where DataLoader ``num_workers>0`` is too slow.
    """
    base = os.path.join(root, "cifar-10-batches-py")
    if train:
        names = [f"data_batch_{i}" for i in range(1, 6)]
    else:
        names = ["test_batch"]

    images, labels = [], []
    for name in names:
        with open(os.path.join(base, name), "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        data = batch[b"data"]
        images.append(data)
        labels.append(batch[b"labels"])
    images = np.concatenate(images, axis=0).reshape(-1, 3, 32, 32)
    labels = np.concatenate(labels, axis=0)
    return torch.from_numpy(images), torch.from_numpy(labels.astype(np.int64))


class TensorDataset(Dataset):
    """Dataset over pre-loaded tensors, with cheap tensor-op augmentation.

    The full image set stays in RAM as one ``uint8`` tensor; ``__getitem__``
    just slices it and applies vectorized pad/crop/flip/normalize. This avoids
    both PIL decoding and multiprocessing.
    """

    def __init__(self, images, labels, indices, mean, std, train: bool):
        self.images = images              # uint8 (N,3,32,32)
        self.labels = labels              # int64 (N,)
        self.indices = np.asarray(indices)
        self.train = train
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        img = self.images[idx].to(torch.float32).div_(255.0)
        if self.train:
            # pad 4 on each side -> 40x40, random crop back to 32, random flip
            img = F.pad(img, (4, 4, 4, 4), value=0.0)
            top = torch.randint(0, 9, (1,)).item()
            left = torch.randint(0, 9, (1,)).item()
            img = img[:, top:top + 32, left:left + 32]
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
        img = (img - self.mean) / self.std
        return img, self.labels[idx]


def build_dataloaders(root, indices_path, mean, std, batch_size,
                      num_workers=0, seed=0, pin_memory=False):
    """Build train/val/test DataLoaders from the step-01 split indices.

    Uses the in-memory ``TensorDataset`` fast path (``num_workers`` is ignored;
    on Windows multiprocessing makes loading slower, not faster).
    """
    idx = np.load(indices_path)
    train_imgs, train_labels = load_cifar10_tensors(root, train=True)
    test_imgs, test_labels = load_cifar10_tensors(root, train=False)

    train_ds = TensorDataset(train_imgs, train_labels, idx["train"], mean, std, train=True)
    val_ds = TensorDataset(train_imgs, train_labels, idx["val"], mean, std, train=False)
    test_ds = TensorDataset(test_imgs, test_labels, idx["test"], mean, std, train=False)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=pin_memory, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader
