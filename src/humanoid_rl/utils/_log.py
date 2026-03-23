# Reused from https://github.com/vmoens/mujoco-torch/blob/main/mujoco_torch/_src/log.py

import logging
import os

LOGGING_LEVEL = os.environ.get("MUJOCO_TORCH_LOGGING_LEVEL", "INFO")

logger = logging.getLogger("mujoco_torch")
logger.setLevel(LOGGING_LEVEL)
logger.propagate = False

while logger.hasHandlers():
    logger.removeHandler(logger.handlers[0])

_handler = logging.StreamHandler()
_handler.setLevel(LOGGING_LEVEL)
_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(name)s][%(levelname)s] %(message)s")
)
logger.addHandler(_handler)
