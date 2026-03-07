import torch
from mjlab.utils.spaces import Box, Dict, Space
from torch import Size, Tensor
from torchrl.data.tensor_specs import Bounded, Composite, TensorSpec, Unbounded
from torchrl.data.utils import DEVICE_TYPING


def _mjlab_space_to_torchrl_spec_transform(
    spec, dtype: torch.dtype | None = None, device: DEVICE_TYPING | None = None
) -> TensorSpec:
    if isinstance(spec, Dict):
        spec = {
            k: _mjlab_space_to_torchrl_spec_transform(item, dtype=dtype, device=device)
            for k, item in spec.spaces.items()
        }
        return Composite(*spec)
    elif isinstance(spec, Box):
        return Bounded(
            low=Tensor(spec.low),
            high=Tensor(spec.high),
            shape=Size(spec.shape),
            dtype=dtype,
            device=device,
        )
    elif isinstance(spec, Space):
        return Unbounded(shape=Size(spec.shape), dtype=dtype, device=device)
    else:
        raise TypeError(f"Unsupported spec type: {type(spec)}")
