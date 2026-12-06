"""Версионированный набор экспериментальных порогов.

Пороговые значения — эвристики, не калиброванные вероятности.
"""
from dataclasses import dataclass, asdict
import math

VISION_REVISION = "hud-v7-perception"


@dataclass(frozen=True)
class DetectorSettings:
    hud_stripe_min: float = .52
    hud_side_min: float = .55
    track_min: float = .72
    duplicate_max: float = .94
    anchor_std_min: float = 10.
    geometry_tolerance: float = .006

    def __post_init__(self):
        for name,value in asdict(self).items():
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f"Недопустимый порог: {name}")
            limit = 255. if name=="anchor_std_min" else 1.
            if not 0 < value <= limit:
                raise ValueError(f"Недопустимый диапазон: {name}")

    def as_dict(self):
        return {"schema":1,"revision":VISION_REVISION,"thresholds":asdict(self)}


DEFAULT_SETTINGS = DetectorSettings()


def load_settings(path):
    import json
    from pathlib import Path
    with Path(path).open("rb") as stream:
        raw=stream.read(65537)
    if len(raw)>65536:
        raise ValueError("Слишком большой файл настроек.")
    data=json.loads(raw)
    if (not isinstance(data,dict) or set(data)!={"schema","revision","thresholds"}
            or type(data["schema"]) is not int or data["schema"]!=1
            or data["revision"]!=VISION_REVISION or not isinstance(data["thresholds"],dict)):
        raise ValueError("Неподдерживаемая версия настроек.")
    if not set(data["thresholds"])<=set(asdict(DEFAULT_SETTINGS)):
        raise ValueError("Неизвестный параметр детектора.")
    return DetectorSettings(**data["thresholds"])
