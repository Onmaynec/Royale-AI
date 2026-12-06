"""Проверка фактической загрузки зависимостей и наличия движка."""
from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys


def diagnostic() -> dict:
    result = {"platform": platform.platform(), "python": sys.version.split()[0],
              "recommended_python": "3.12", "engine_installed": False,
              "learner_installed": False, "torch_installed": False, "cuda_available": False,
              "gpu_name": None, "ready_for_training": False, "versions": {}, "errors": {}}
    modules = {}
    for name in ("royalegym", "royalesim", "royalelearn", "torch"):
        try:
            modules[name] = importlib.import_module(name)
            result["versions"][name] = importlib.metadata.version(name)
        except Exception as exc:
            result["errors"][name] = f"{type(exc).__name__}: {exc}"
    if "royalegym" in modules and "royalesim" in modules:
        try:
            modules["royalegym"].RustEngine()
            result["engine_installed"] = True
        except Exception as exc:
            result["errors"]["engine"] = f"{type(exc).__name__}: {exc}"
    result["learner_installed"] = callable(getattr(modules.get("royalelearn"), "Learner", None))
    result["torch_installed"] = "torch" in modules and "torch" not in result["errors"]
    if result["torch_installed"]:
        try:
            torch = modules["torch"]
            torch.zeros((1,))
            result["cuda_available"] = bool(torch.cuda.is_available())
            if result["cuda_available"]:
                result["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            result["errors"]["torch_runtime"] = f"{type(exc).__name__}: {exc}"
    result["ready_for_training"] = (not result["errors"] and result["engine_installed"]
                                    and result["learner_installed"] and result["torch_installed"])
    return result
