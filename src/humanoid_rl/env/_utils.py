import torch
from mjlab.envs.types import VecEnvObs
from tensordict import TensorDictBase
from torchrl.data import Composite, TensorSpec, Unbounded


def _observation_to_tensordict(
    obj: tuple[VecEnvObs, dict], device: torch.device, batch_size
) -> TensorDictBase:
    obs, info = obj
    return TensorDictBase(
        {"observation": obs, "info": info}, batch_size=batch_size, device=device
    )


def _extract_spec(
    data: torch.Tensor | TensorDictBase, key: str | None = None
) -> TensorSpec:
    if isinstance(data, torch.Tensor):
        shape = data.shape
        if key in ("reward", "done"):
            shape = torch.Size((*shape, 1))
        if data.dtype in (torch.float, torch.double, torch.half):
            return Unbounded(shape=shape, dtype=data.dtype, device=data.device)
        else:
            return Unbounded(shape=shape, dtype=data.dtype, device=data.device)
    elif isinstance(data, TensorDictBase):
        return Composite(
            {
                key: _extract_spec(value, key=key)
                for key, value in data.items()
                if isinstance(value, (torch.Tensor, TensorDictBase))
            }
        )
    else:
        raise ValueError(f"Unsupported data type: {type(data)}")
