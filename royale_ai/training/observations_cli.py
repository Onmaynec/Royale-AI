"""Offline-only research commands; no dependency on ADB."""
from __future__ import annotations

import json
from pathlib import Path

from .artifacts import atomic_json, load_snapshot
from .config import TrainingConfig


def register(sub):
    obs = sub.add_parser("observations", help="Версионированное наблюдение и офлайн-решения")
    actions = obs.add_subparsers(dest="observation_action", required=True)
    cap = actions.add_parser("capture")
    source = cap.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="Обычный конфиг, пути относительно корня проекта")
    source.add_argument("--factory-config", type=Path, help="Переносимый snapshot запуска")
    cap.add_argument("--output", type=Path, required=True)
    cap.add_argument("--seed", type=int, default=42)
    cap.add_argument("--frames", type=int, default=32)
    cap.add_argument("--seat", choices=("blue", "red"), default="blue")
    inspect = actions.add_parser("inspect")
    inspect.add_argument("--capture", type=Path, required=True)
    evaluate = actions.add_parser("evaluate")
    evaluate.add_argument("--capture", type=Path, required=True)
    evaluate.add_argument("--candidate", type=Path, required=True)
    evaluate.add_argument("--factory-config", type=Path, required=True)
    evaluate.add_argument("--mode", choices=("argmax", "stochastic", "grouped"), default="argmax")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--output", type=Path)
    gap = actions.add_parser("vision-gap")
    gap.add_argument("--perception", type=Path, required=True, help="Один объект perception schema 1")
    audit = sub.add_parser("simulator-audit", help="Проверка скрытых данных и переходов симулятора")
    source = audit.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=Path("configs/train.json"))
    source.add_argument("--factory-config", type=Path)
    audit.add_argument("--heldout", type=Path, default=Path("configs/evaluation_decks.json"))
    audit.add_argument("--seed", type=int, default=42001)
    audit.add_argument("--output", type=Path, required=True)
    dynamic = sub.add_parser("simulator-dynamic-audit", help="Парные динамические тесты скрытой очереди")
    source = dynamic.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=Path("configs/train.json"))
    source.add_argument("--factory-config", type=Path)
    dynamic.add_argument("--heldout", type=Path, default=Path("configs/evaluation_decks.json"))
    dynamic.add_argument("--seeds", type=int, nargs="+", default=[42001, 42017])
    dynamic.add_argument("--steps", type=int, default=60)
    dynamic.add_argument("--max-plays", type=int, default=3)
    dynamic.add_argument("--output", type=Path, required=True)


def handle(args):
    from . import observations as obs
    if args.command in ("simulator-audit", "simulator-dynamic-audit"):
        if args.output.exists():
            raise ValueError("Choose a new report path")
        cfg = load_snapshot(args.factory_config) if args.factory_config else TrainingConfig.load(args.config)
        if args.command == "simulator-dynamic-audit":
            from .dynamic_audit import audit_dynamic
            result = audit_dynamic(cfg, args.heldout, seeds=args.seeds, steps=args.steps, max_plays=args.max_plays)
        else:
            from .simulator_audit import audit
            result = audit(cfg, args.heldout, seed=args.seed)
        atomic_json(args.output, result)
        code = 0 if result["passed"] else 1
    else:
        action = args.observation_action
        code = 0
        if action == "capture":
            result = obs.capture(args.factory_config or args.config, args.output, seed=args.seed, frames=args.frames,
                                 seat=args.seat, snapshot=args.factory_config is not None)
        elif action == "inspect":
            result = obs.summarize(obs.load_capture(args.capture)[0])
        elif action == "vision-gap":
            result = obs.vision_gap(obs.read_json(args.perception))
        else:
            if args.output and args.output.exists():
                raise ValueError("Choose a new report path")
            result = obs.evaluate(args.capture, args.candidate, args.factory_config, mode=args.mode, seed=args.seed)
            if args.output:
                atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return code
