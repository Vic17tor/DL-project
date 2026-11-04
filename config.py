"""Fixed experiment configuration (step 01: single source of truth).

Every fixed setting used across the project lives here so that a run can be
tied to an exact configuration. ``main.py`` dumps a JSON snapshot of this
object into ``outputs/config.json``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class DataConfig:
    root: str = ""                      # CIFAR-10 root dir (set via --data-dir)
    num_classes: int = 10
    image_size: int = 32
    # Stratified split of the 50k official training set into train/val; the
    # 10k official test set is used unchanged.
    train_size: int = 45_000
    val_size: int = 5_000
    test_size: int = 10_000
    split_seed: int = 42
    # Per-channel RGB mean/std. Defaults are the standard CIFAR-10 values;
    # step 01 recomputes them from the train split only and overwrites these.
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
    # Unused: the in-memory tensor loader (see data.build_dataloaders) does not
    # use DataLoader workers — on Windows/HPC they were slower, not faster.
    num_workers: int = 0


@dataclass
class ModelConfig:
    # AlexNet-style CNN for CIFAR-10. Each conv: 3x3, stride 1, padding 1,
    # bias=True, full channel connection. MaxPool: kernel 2, stride 2.
    conv_channels: tuple[int, ...] = (3, 64, 192, 384, 256, 256)
    kernel_size: int = 3
    pool_kernel: int = 2
    pool_stride: int = 2
    # Starting version keeps BatchNorm/Dropout/LRN off (per the outline).
    use_bn: bool = False
    use_dropout: bool = False
    # Init: conv -> He (kaiming normal, fan_out, relu); Linear -> PyTorch default.
    init: str = "he"


@dataclass
class TrainConfig:
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 128
    base_lr: float = 0.1
    finetune_lr: float = 0.01
    baseline_epochs: int = 100
    finetune_epochs: int = 20
    scratch_epochs: int = 100
    lr_schedule: str = "cosine"


@dataclass
class PruningConfig:
    methods: tuple[str, ...] = ("unstructured", "structured")
    ratios: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)
    scope: str = "conv"                 # prune the five conv weights only


@dataclass
class EvalConfig:
    metric: str = "accuracy"
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return asdict(self)
