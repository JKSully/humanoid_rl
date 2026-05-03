# Spatial Softmax
# Modified from https://github.com/mujocolab/mjlab/blob/main/src/mjlab/rl/spatial_softmax.py
# to support Torchrl

from __future__ import annotations

from functools import partial
from typing import Any

import torch
import torch.nn as nn
from torchrl.modules import ConvNet


class SpatialSoftmax(nn.Module):
    def __init__(
        self, height: int, width: int, temperature: float = 1.0, normalize: bool = True
    ):
        super().__init__()
        if normalize:
            pos_x, pos_y = torch.meshgrid(
                torch.linspace(-1.0, 1.0, height),
                torch.linspace(-1.0, 1.0, width),
                indexing="ij",
            )
        else:
            pos_x, pos_y = torch.meshgrid(
                torch.arange(0, height),
                torch.arange(0, width),
                indexing="ij",
            )
        self.register_buffer("pos_x", pos_x.reshape(1, 1, -1))
        self.register_buffer("pos_y", pos_y.reshape(1, 1, -1))
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        features = x.reshape(B, C, -1)

        weights = torch.softmax(features / self.temperature, dim=-1)

        pos_x: torch.Tensor = self.pos_x  # type: ignore[assignment]
        pos_y: torch.Tensor = self.pos_y  # type: ignore[assignment]
        expected_x = (weights * pos_x).sum(dim=-1)
        expected_y = (weights * pos_y).sum(dim=-1)
        return torch.stack([expected_x, expected_y], dim=-1).reshape(B, C * 2)


SpatialSoftArgmax = partial(SpatialSoftmax, normalize=False)


class SpatialSoftmaxConvNet(nn.Module):
    """CNN encoder with spatial-softmax pooling.

    Wraps ``torchrl.modules.ConvNet`` (created with ``aggregator_class="none"``)
    followed by :class:`SpatialSoftmax`. Exposes the same
    interface as ``ConvNet``:

    Args:
      temperature: Temperature for the spatial softmax.
      **cnn_kwargs: Remaining keyword arguments forwarded to ``torchrl.modules.ConvNet``.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        **cnn_kwargs: Any,
    ) -> None:
        super().__init__()

        # Override pooling/flatten — spatial softmax replaces these.
        cnn_kwargs.pop("aggregator_class", None)
        cnn_kwargs.pop("aggregator_kwargs", None)
        self.cnn = ConvNet(**cnn_kwargs)

        # Run a lazy pass to determine output shape
        with torch.no_grad():
            x = torch.zeros(
                1,
                cnn_kwargs.get("input_channels", 3),
                *cnn_kwargs.get("input_dim", (256, 256)),
            )
            features = self.cnn(x)
            self.spatial_softmax = SpatialSoftmax(
                *features.shape[-2:], temperature=temperature
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)
        return self.spatial_softmax(features)
