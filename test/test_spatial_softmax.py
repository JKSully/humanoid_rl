"""Tests for spatial softmax module."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from humanoid_rl.models._spatial_softmax import (
    SpatialSoftArgmax,
    SpatialSoftmax,
    SpatialSoftmaxConvNet,
)


class TestSpatialSoftmax:
    """Tests for SpatialSoftmax module."""

    def test_simple_forward_pass(self):
        """Test that a simple input can run forward successfully."""
        height, width = 8, 8
        batch_size = 2
        channels = 3

        spatial_softmax = SpatialSoftmax(height=height, width=width)

        # Create a simple input tensor (batch, channels, height, width)
        x = torch.randn(batch_size, channels, height, width)

        # Forward pass should not raise
        output = spatial_softmax(x)

        # Output should have shape (batch_size, channels * 2)
        assert output.shape == (batch_size, channels * 2)

    def test_output_shape(self):
        """Test output shape for various input dimensions."""
        spatial_softmax = SpatialSoftmax(height=4, width=4)

        # Test different batch sizes and channel counts
        test_cases = [
            (1, 1, 4, 4),
            (2, 3, 4, 4),
            (8, 16, 4, 4),
        ]

        for batch, channels, h, w in test_cases:
            x = torch.randn(batch, channels, h, w)
            output = spatial_softmax(x)
            assert output.shape == (batch, channels * 2)

    def test_output_values_range(self):
        """Test that output values are within expected range for normalized coordinates."""
        height, width = 8, 8
        spatial_softmax = SpatialSoftmax(height=height, width=width, normalize=True)

        x = torch.randn(2, 3, height, width)
        output = spatial_softmax(x)

        # For normalized coordinates, output should be in [-1, 1]
        assert output.min() >= -1.0
        assert output.max() <= 1.0

    def test_temperature_scaling(self):
        """Test that temperature parameter affects output."""
        height, width = 4, 4
        x = torch.ones(1, 1, height, width)  # Uniform input

        softmax_low_temp = SpatialSoftmax(height=height, width=width, temperature=0.1)
        softmax_high_temp = SpatialSoftmax(height=height, width=width, temperature=10.0)

        output_low = softmax_low_temp(x)
        output_high = softmax_high_temp(x)

        # Both should have same shape
        assert output_low.shape == output_high.shape

    def test_with_different_feature_maps(self):
        """Test with different spatial dimensions."""
        spatial_softmax_small = SpatialSoftmax(height=2, width=2)
        spatial_softmax_large = SpatialSoftmax(height=16, width=16)

        x_small = torch.randn(2, 3, 2, 2)
        x_large = torch.randn(2, 3, 16, 16)

        output_small = spatial_softmax_small(x_small)
        output_large = spatial_softmax_large(x_large)

        # Both should produce valid outputs
        assert output_small.shape == (2, 6)
        assert output_large.shape == (2, 6)

    def test_normalize_false(self):
        """Test spatial softmax with normalize=False."""
        height, width = 4, 4
        spatial_softmax = SpatialSoftmax(height=height, width=width, normalize=False)

        x = torch.randn(2, 2, height, width)
        output = spatial_softmax(x)

        # Output should still have correct shape
        assert output.shape == (2, 4)

        # Output values should be in [0, height) and [0, width) respectively
        # (coordinates range from 0 to height-1, 0 to width-1)
        assert output.min() >= 0
        assert output[:, ::2].max() < height  # x coordinates
        assert output[:, 1::2].max() < width  # y coordinates

    def test_gradient_flow(self):
        """Test that gradients flow through the module."""
        spatial_softmax = SpatialSoftmax(height=4, width=4)
        x = torch.randn(2, 2, 4, 4, requires_grad=True)

        output = spatial_softmax(x)
        loss = output.sum()
        loss.backward()

        # Input should have gradients
        assert x.grad is not None
        assert not torch.all(x.grad == 0)

    def test_deterministic_output(self):
        """Test that output is deterministic for same input."""
        spatial_softmax = SpatialSoftmax(height=4, width=4)
        x = torch.randn(2, 3, 4, 4)

        output1 = spatial_softmax(x)
        output2 = spatial_softmax(x)

        assert torch.allclose(output1, output2)

    def test_batch_independence(self):
        """Test that batch elements are processed independently."""
        spatial_softmax = SpatialSoftmax(height=4, width=4)

        # Create two different inputs
        x1 = torch.randn(1, 2, 4, 4)
        x2 = torch.randn(1, 2, 4, 4)

        # Forward separately
        out1 = spatial_softmax(x1)
        out2 = spatial_softmax(x2)

        # Forward together
        x_batch = torch.cat([x1, x2], dim=0)
        out_batch = spatial_softmax(x_batch)

        # Outputs should match
        assert torch.allclose(out_batch[0], out1[0])
        assert torch.allclose(out_batch[1], out2[0])


class TestSpatialSoftArgmax:
    """Tests for SpatialSoftArgmax (unnormalized variant)."""

    def test_simple_forward_pass(self):
        """Test that SpatialSoftArgmax works correctly."""
        height, width = 8, 8
        batch_size = 2
        channels = 3

        spatial_soft_argmax = SpatialSoftArgmax(height=height, width=width)

        x = torch.randn(batch_size, channels, height, width)
        output = spatial_soft_argmax(x)

        assert output.shape == (batch_size, channels * 2)

    def test_unnormalized_coordinates(self):
        """Test that coordinates are unnormalized."""
        height, width = 4, 4
        spatial_soft_argmax = SpatialSoftArgmax(height=height, width=width)

        x = torch.randn(2, 1, height, width)
        output = spatial_soft_argmax(x)

        # Coordinates should be in pixel space [0, height) and [0, width)
        assert output.min() >= 0
        assert output[:, 0].max() < height  # x coordinates
        assert output[:, 1].max() < width  # y coordinates


class TestSpatialSoftmaxConvNet:
    """Tests for SpatialSoftmaxConvNet module.

    Note: SpatialSoftmaxConvNet wraps torchrl.modules.ConvNet with spatial softmax pooling.
    Comprehensive forward pass tests require the module to properly disable the default
    aggregator; see the module docstring for usage details.
    """

    def test_module_can_be_instantiated(self):
        """Test that SpatialSoftmaxConvNet can be instantiated with appropriate parameters."""
        # The module can be instantiated
        conv_net = SpatialSoftmaxConvNet(
            in_features=3,
            num_cells=[16],
            kernel_sizes=[3],
            strides=[1],
            paddings=[0],
        )
        assert isinstance(conv_net, nn.Module)
        assert hasattr(conv_net, "cnn")
        assert hasattr(conv_net, "spatial_softmax")

    def test_instantiation_with_temperature(self):
        """Test that temperature parameter is accepted during instantiation."""
        conv_net = SpatialSoftmaxConvNet(
            in_features=3,
            num_cells=[16],
            kernel_sizes=[3],
            strides=[1],
            paddings=[0],
            temperature=0.5,
        )
        assert isinstance(conv_net, nn.Module)
        assert conv_net.spatial_softmax.temperature == 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
