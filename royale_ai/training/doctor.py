"""Check dependency availability without changing the user's system."""
from __future__ import annotations

import importlib.util
import platform
import sys


def diagnostic() -> dict:
    result = {"platform": platform.platform(), "python": sys.version.split()[0],
              "recommended_python": "3.12", "engine_installed": False,
              "learner_installed": False, "torch_installed": False, "cuda_available": False,
              "gpu_name": None, "ready_for_training": False}
    try:
        result["engine_installed"] = importlib.util.find_spec("royalegym") is not None
        result["learner_installed"] = importlib.util.find_spec("royalelearn") is not None
        result["torch_installed"] = importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        pass
    if result["torch_installed"]:
        try:
            import torch
            result["cuda_available"] = bool(torch.cuda.is_available())
            if result["cuda_available"]:
                result["gpu_name"] = torch.cuda.get_device_name(0)
        except (OSError, RuntimeError) as exc:
            result["torch_error"] = str(exc)
    result["ready_for_training"] = (result["engine_installed"] and
                                    result["learner_installed"] and result["torch_installed"])
    return result
