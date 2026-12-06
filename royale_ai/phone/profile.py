"""Versioned, device-specific calibration and user-supplied image templates."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .images import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, decode_image

SCHEMA = 1


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @classmethod
    def parse(cls, values, width: int, height: int):
        if not isinstance(values, (list, tuple)) or len(values) != 4 or any(type(v) is not int for v in values):
            raise ValueError("Область должна содержать четыре целых числа x,y,w,h.")
        r = cls(*values)
        if r.x < 0 or r.y < 0 or r.w < 8 or r.h < 8 or r.x+r.w > width or r.y+r.h > height:
            raise ValueError(f"Область за пределами кадра или слишком мала: {values}")
        return r

    def as_list(self):
        return [self.x, self.y, self.w, self.h]

    def crop(self, frame):
        return frame[self.y:self.y+self.h, self.x:self.x+self.w]

    def point(self, x: float = .5, y: float = .5):
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Относительные координаты вне области.")
        return (self.x + round(x*(self.w-1)), self.y + round(y*(self.h-1)))

    def contains(self, other):
        return (self.x <= other.x and self.y <= other.y and
                self.x+self.w >= other.x+other.w and self.y+self.h >= other.y+other.h)

    def overlaps(self, other):
        return (self.x < other.x+other.w and other.x < self.x+self.w and
                self.y < other.y+other.h and other.y < self.y+self.h)


def read_image(path: Path):
    # imdecode/imencode also work with Cyrillic Windows paths.
    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Изображение превышает 32 МиБ.")
        frame = decode_image(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"Не найден образец: {path}") from exc
    if frame is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return frame


def write_image(path: Path, frame):
    if frame.shape[0] * frame.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError("Изображение превышает ограничение разрешения.")
    ok, raw = cv2.imencode(".png", frame)
    if not ok or raw.nbytes > MAX_IMAGE_BYTES:
        raise ValueError("Не удалось кодировать изображение в пределах лимита 32 МиБ.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw.tobytes())


def save_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def asset(root: Path, name: str):
    if not isinstance(name, str) or not name.lower().endswith(".png"):
        raise ValueError("Калибровочный образец должен быть PNG.")
    result = (root / name).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Образец выходит за пределы профиля.")
    return read_image(result)


@dataclass(frozen=True)
class CardTemplate:
    name: str
    cost: int
    role: str
    strength: float
    image: np.ndarray


@dataclass(frozen=True)
class Profile:
    path: Path
    serial: str
    width: int
    height: int
    arena: Rect
    deploy: Rect
    slots: tuple[Rect, ...]
    anchors: tuple[tuple[Rect, np.ndarray], ...]
    elixir: Rect
    elixir_full: np.ndarray
    cards: tuple[CardTemplate, ...]
    anchor_threshold: float
    card_threshold: float
    card_margin: float
    automatic: bool = False

    @classmethod
    def load(cls, path: Path, *, require_cards: bool = True):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError("Неподдерживаемая версия калибровки.")
        w, h = data["width"], data["height"]
        if type(w) is not int or type(h) is not int or not (100 <= w < h <= 10000):
            raise ValueError("Ожидается портретное разрешение телефона.")
        if not isinstance(data["serial"], str) or not data["serial"]:
            raise ValueError("Профиль не привязан к устройству.")
        def rect(v):
            return Rect.parse(v, w, h)
        arena, deploy, elixir = (rect(data[key]) for key in ("arena", "deploy", "elixir"))
        if not arena.contains(deploy) or deploy.y < arena.y + arena.h/2:
            raise ValueError("Область размещения должна быть в нижней половине арены.")
        slots = tuple(rect(x) for x in data["slots"])
        if len(slots) != 4 or any(r.y < arena.y+arena.h for r in slots):
            raise ValueError("Нужны четыре позиции карт ниже арены.")
        if any(a.overlaps(b) for i,a in enumerate(slots) for b in slots[i+1:]):
            raise ValueError("Области карточек пересекаются.")
        if elixir.w < 50 or elixir.overlaps(arena) or any(elixir.overlaps(s) for s in slots):
            raise ValueError("Некорректная область полосы эликсира.")
        anchors = []
        for obj in data["anchors"]:
            r = rect(obj["rect"])
            image = asset(path.parent, obj["image"])
            if image.shape[:2] != (r.h, r.w) or float(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).std()) < 8:
                raise ValueError("Якорь слишком однотонный или имеет неверный размер.")
            anchors.append((r, image))
        if (len(anchors) != 2 or anchors[0][0].overlaps(anchors[1][0]) or
                any(r.overlaps(arena) or r.overlaps(elixir) or any(r.overlaps(s) for s in slots)
                    for r,_ in anchors)):
            raise ValueError("Нужны два отдельных неизменных элемента интерфейса вне арены, карт и эликсира.")
        full = asset(path.parent, data["elixir_full"])
        if full.shape[:2] != (elixir.h, elixir.w):
            raise ValueError("Образец полосы эликсира имеет неверный размер.")
        cards, metadata = [], {}
        for item in data.get("cards", []):
            name, cost, role, strength = (item[k] for k in ("name","cost","role","strength"))
            if (not isinstance(name,str) or not name.strip() or type(cost) is not int or not 1<=cost<=10
                or role not in {"attack","defense","hybrid"} or not isinstance(strength,(int,float))
                or not math.isfinite(strength) or not 0 <= strength <= 1):
                raise ValueError("Некорректная карточка в профиле.")
            meta = (cost, role, strength)
            if name in metadata and metadata[name] != meta:
                raise ValueError(f"Образцы карты {name} имеют разные параметры.")
            metadata[name] = meta
            image = asset(path.parent, item["image"])
            if min(image.shape[:2]) < 8 or float(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).std()) < 8:
                raise ValueError(f"Непригодный образец карты {name}.")
            cards.append(CardTemplate(name,cost,role,float(strength),image))
        mode = data.get("mode", "named")
        if mode not in {"named", "automatic"}:
            raise ValueError("Неизвестный режим распознавания.")
        if require_cards and not cards and mode != "automatic":
            raise ValueError("Нет ни одного обучающего образца. Выполните phone sample.")
        thresholds = [float(data.get(k,v)) for k,v in
                      (("anchor_threshold",.90),("card_threshold",.87),("card_margin",.06))]
        if any(not math.isfinite(v) for v in thresholds) or not (.85<=thresholds[0]<=1 and
                .85<=thresholds[1]<=1 and .03<=thresholds[2]<=.3):
            raise ValueError("Пороги распознавания вне допустимого диапазона.")
        return cls(path,data["serial"],w,h,arena,deploy,slots,tuple(anchors),elixir,
                   full,tuple(cards),*thresholds,mode=="automatic")

    def check_frame(self, frame):
        if frame.shape != (self.height,self.width,3):
            raise ValueError("Разрешение/ориентация телефона изменились. Повторите калибровку.")
