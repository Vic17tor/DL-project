"""AlexNet-style CNN for CIFAR-10 (step 01 model definition)."""
from __future__ import annotations

import torch
from torch import nn


class AlexNetCIFAR(nn.Module):
    """Simplified AlexNet for 32x32 CIFAR-10.

    Five 3x3 conv layers (stride 1, padding 1, bias) with 2x2 max-pooling
    after conv1, conv2 and conv5, then global-average-pooling + a single
    linear classifier. No BatchNorm/Dropout/LRN in the starting version.
    """

    def __init__(self, channels=(3, 64, 192, 384, 256, 256), num_classes: int = 10):
        super().__init__()
        self.conv_channels = tuple(channels)
        self.conv1 = nn.Conv2d(channels[0], channels[1], 3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels[1], channels[2], 3, stride=1, padding=1, bias=True)
        self.conv3 = nn.Conv2d(channels[2], channels[3], 3, stride=1, padding=1, bias=True)
        self.conv4 = nn.Conv2d(channels[3], channels[4], 3, stride=1, padding=1, bias=True)
        self.conv5 = nn.Conv2d(channels[4], channels[5], 3, stride=1, padding=1, bias=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels[5], num_classes),
        )

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.pool(self.relu(self.conv5(x)))
        return self.classifier(x)

    def init_weights(self):
        """He init for conv layers; Linear keeps PyTorch's default init."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


def structure_table(model: AlexNetCIFAR, input_shape=(3, 32, 32)):
    """Layer-by-layer structure table matching the outline (shape + params).

    Traces the actual model so the table cannot drift from the real network.
    """
    def conv_params(m):
        return m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)

    def fc_params(m):
        return m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)

    x = torch.zeros(1, *input_shape)
    rows = [{"stage": "Input", "shape": tuple(x.shape[1:]), "params": 0}]

    y = model.pool(model.relu(model.conv1(x)))
    rows.append({"stage": "Conv1 (3x3,s1,p1) -> ReLU -> MaxPool(2,2)",
                 "shape": tuple(y.shape[1:]), "params": conv_params(model.conv1)})

    y = model.pool(model.relu(model.conv2(y)))
    rows.append({"stage": "Conv2 (3x3,s1,p1) -> ReLU -> MaxPool(2,2)",
                 "shape": tuple(y.shape[1:]), "params": conv_params(model.conv2)})

    y = model.relu(model.conv3(y))
    rows.append({"stage": "Conv3 (3x3,s1,p1) -> ReLU",
                 "shape": tuple(y.shape[1:]), "params": conv_params(model.conv3)})

    y = model.relu(model.conv4(y))
    rows.append({"stage": "Conv4 (3x3,s1,p1) -> ReLU",
                 "shape": tuple(y.shape[1:]), "params": conv_params(model.conv4)})

    y = model.pool(model.relu(model.conv5(y)))
    rows.append({"stage": "Conv5 (3x3,s1,p1) -> ReLU -> MaxPool(2,2)",
                 "shape": tuple(y.shape[1:]), "params": conv_params(model.conv5)})

    out = model.classifier(y)
    rows.append({"stage": "Classifier (GAP -> Flatten -> Linear)",
                 "shape": tuple(out.shape[1:]), "params": fc_params(model.classifier[-1])})

    return rows
