"""Royale AI CLI: offline training and opt-in Android USB prototype.

Phone commands are opt-in; offline training and legacy capture are unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from royale_ai import __version__
from royale_ai.policy import decide
from royale_ai.schema import Observation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Royale AI v{__version__} | обучение и анализ Android")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("windows", help="List visible Windows applications (including BlueStacks)")
    cap = sub.add_parser("capture", help="Record read-only BlueStacks frames")
    source = cap.add_mutually_exclusive_group(required=True)
    source.add_argument("--window", type=str, help='Window title substring (e.g. "BlueStacks")')
    source.add_argument("--monitor", type=int, help="MSS monitor index, usually 1")
    cap.add_argument("--fps", type=float, default=3.0)
    cap.add_argument("--max-frames", type=int, default=120, help="0: until interrupted")
    cap.add_argument("--save-every", type=int, default=3)
    cap.add_argument("--output", type=Path, default=None)
    cap.add_argument("--preview", action="store_true")

    decision = sub.add_parser("decide", help="Test old v0.1 rule-based policy on manually supplied JSON")
    decision.add_argument("--state", type=Path, default=Path("examples/demo_state.json"))
    inspect = sub.add_parser("inspect", help="Inspect a capture session")
    inspect.add_argument("--session", type=Path, required=True)

    sub.add_parser("doctor", help="Check RoyaleGym, RoyaleLearn and NVIDIA CUDA installation")

    roster = sub.add_parser("roster", help="Inspect installed engine's roster and curated card names")
    roster.add_argument("--decks", type=Path, default=Path("configs/decks.json"))

    bench = sub.add_parser("benchmark", help="Measure actual simulator throughput (no neural model)")
    bench.add_argument("--matches", type=int, default=5)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--output", type=Path, default=Path("reports/benchmark.json"))

    check = sub.add_parser("verify", help="Repeat a seeded match and compare traces")
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--output", type=Path, default=Path("reports/verify.json"))
    check.add_argument("--quick", action="store_true", help="Hash transitions without all visible observation arrays")

    diag = sub.add_parser("intelligence", help="Investigate PPO learning, mask and rollout limitations")
    diag.add_argument("--run", type=Path, default=Path("runs/universal_v020"))
    diag.add_argument("--window", type=int, default=10)
    diag.add_argument("--output", type=Path, default=Path("reports/intelligence.json"))

    health = sub.add_parser("policy-health", help="Summarise four previously recorded action-trace reports")
    health.add_argument("--reports", type=Path, default=Path("reports"))
    health.add_argument("--output", type=Path, default=Path("reports/policy_health.json"))

    keep = sub.add_parser("preserve", help="Make verified immutable backups of saved checkpoints")
    keep.add_argument("--run", type=Path, default=Path("runs/universal_v020"))
    keep.add_argument("--dest", type=Path, default=Path("archive_models/universal_v020"))
    keep.add_argument("--latest-only", action="store_true")

    arena = sub.add_parser("arena", help="Seed-paired evaluation of two offline models, both sides")
    arena.add_argument("--a", type=Path, required=True, help="Candidate checkpoint, exported policy, or run")
    arena.add_argument("--b", type=Path, required=True, help="Reference checkpoint, exported policy, or run")
    arena.add_argument("--pairs", type=int, default=20)
    arena.add_argument("--seed", type=int, default=42001)
    arena.add_argument("--stochastic", action="store_true", help="Sample policy rather than greedy legal action")
    arena.add_argument("--factory-config", type=Path,
                       default=Path("runs/universal_v020/environment_factory_config.json"))
    arena.add_argument("--output", type=Path, default=Path("reports/arena.json"))

    league = sub.add_parser("league", help="Независимая офлайн-оценка замороженных политик")
    league.add_argument("--candidate", type=Path, required=True)
    league.add_argument("--reference", type=Path, action="append", default=[])
    league.add_argument("--factory-config", type=Path, required=True)
    league.add_argument("--suite", type=Path, default=Path("configs/evaluation.json"))
    league.add_argument("--mode", choices=["argmax", "stochastic", "grouped", "both", "all"], default="both")
    league.add_argument("--output", type=Path, required=True)
    ablation = sub.add_parser("ablation", help="Однофакторный эксперимент PPO с новыми запусками")
    ablation.add_argument("--config", type=Path, required=True)
    ablation.add_argument("--root", type=Path, required=True)
    ablation.add_argument("--factor", required=True)
    ablation.add_argument("--value", type=float, required=True)
    ablation.add_argument("--seeds", type=int, nargs="+", required=True)
    ablation.add_argument("--evaluation-suite", type=Path, help="Одинаковая независимая оценка для всех вариантов")
    ablation.add_argument("--execute", action="store_true", help="Запустить обучение вместо плана")
    bundle = sub.add_parser("bundle", help="Переносимый архив полного эксперимента")
    bs = bundle.add_subparsers(dest="bundle_action", required=True)
    create = bs.add_parser("create")
    create.add_argument("--run", type=Path, required=True)
    create.add_argument("--dest", type=Path, required=True)
    check_bundle = bs.add_parser("verify")
    check_bundle.add_argument("--bundle", type=Path, required=True)
    restore = bs.add_parser("restore")
    restore.add_argument("--bundle", type=Path, required=True)
    restore.add_argument("--dest", type=Path, required=True)

    training = sub.add_parser("train", help="Train one universal neural policy in the offline simulator")
    training.add_argument("--config", type=Path, default=Path("configs/train.json"))
    training.add_argument("--steps", type=int, default=None, help="Override total training steps")
    training.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    training.add_argument("--dry-run", action="store_true", help="Validate/show configuration, no training")
    training.add_argument("--resume", action="store_true", help="Explicitly continue a FULL checkpoint in the existing run")

    status = sub.add_parser("status", help="Inspect metrics and most recent full checkpoint without training")
    status.add_argument("--run", type=Path, default=Path("runs/universal_v020"))
    status.add_argument("--verify-hashes", action="store_true")

    report = sub.add_parser("report", help="Generate offline HTML charts or JSON from training files")
    report.add_argument("--run", type=Path, default=Path("runs/universal_v020"))
    report.add_argument("--output", type=Path, default=Path("reports/training_dashboard.html"))
    report.add_argument("--verify-hashes", action="store_true")
    from royale_ai.phone.cli import register as register_phone
    register_phone(sub)
    from royale_ai.training.lab_cli import register as register_lab
    from royale_ai.training.observations_cli import register as register_observations
    register_lab(sub)
    register_observations(sub)
    return parser


def main() -> int:
    # Redirected streams on Windows may default to CP1252, which cannot
    # represent Russian diagnostics. Preserve native interactive consoles.
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args()
    try:
        if args.command == "lab":
            from royale_ai.training.lab_cli import handle
            return handle(args)
        if args.command in ("observations", "simulator-audit", "simulator-dynamic-audit"):
            from royale_ai.training.observations_cli import handle as handle_observations
            return handle_observations(args)
        if args.command == "phone":
            from royale_ai.phone.cli import handle
            return handle(args)
        if args.command == "windows":
            from royale_ai.windows import list_windows
            for w in list_windows():
                print(f"{w.handle:>10}  {w.width}x{w.height} @ ({w.left},{w.top})  {w.title}")
            return 0
        if args.command == "capture":
            from royale_ai.capture import capture
            out = args.output or Path("data/sessions") / datetime.now().strftime("%Y%m%d_%H%M%S")
            result = capture(window=args.window, monitor=args.monitor, fps=args.fps,
                             max_frames=args.max_frames, save_every=args.save_every,
                             out=out, preview=args.preview)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "decide":
            obs = Observation.from_json(args.state)
            print(json.dumps(decide(obs).as_dict(), ensure_ascii=False, indent=2))
            print("Old synthetic-baseline dry-run: no neural model and no game control.")
            return 0
        if args.command == "inspect":
            path = args.session / "frames.jsonl"
            with path.open("r", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
            print(json.dumps({
                "total_frames": len(records),
                "saved_images": sum(bool(r["image"]) for r in records),
                "first_frame_utc": records[0]["utc"] if records else None,
                "last_frame_utc": records[-1]["utc"] if records else None,
                "gameplay_automation": "not implemented",
            }, ensure_ascii=False, indent=2))
            return 0
        if args.command == "doctor":
            from royale_ai.training.doctor import diagnostic
            status = diagnostic()
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return 0 if status["ready_for_training"] else 1
        if args.command == "roster":
            from royale_ai.training.roster import audit
            result = audit(str(args.decks))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["all_curated_cards_supported"] else 1
        if args.command == "benchmark":
            from royale_ai.training.benchmark import benchmark
            result = benchmark(args.matches, args.seed, output=args.output)
            print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))
            print(f"Detailed results: {args.output}")
            return 0
        if args.command == "verify":
            from royale_ai.training.benchmark import verify
            result = verify(args.seed, detailed=not args.quick)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
            return 0
        if args.command in ("status", "report"):
            from royale_ai.training.diagnostics import analyse, write_report
            summary = analyse(args.run, verify_hashes=args.verify_hashes)
            from royale_ai.training.intelligence import diagnose
            summary['intelligence'] = diagnose(args.run)
            if args.command == "report":
                write_report(summary, args.output)
                print(f"Report written: {args.output.resolve()}")
            else:
                summary.pop("series", None)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == "intelligence":
            from royale_ai.training.intelligence import diagnose, save_diagnosis
            result = diagnose(args.run, window=args.window)
            save_diagnosis(result, args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            print(f"Saved: {args.output}")
            return 0
        if args.command == "policy-health":
            from royale_ai.training.policy_health import write_policy_health
            result = write_policy_health(args.reports, args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "preserve":
            from royale_ai.training.preserve import preserve_checkpoints
            result = preserve_checkpoints(args.run, args.dest, all_checkpoints=not args.latest_only)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "arena":
            from royale_ai.training.arena import evaluate
            result = evaluate(args.a, args.b, pairs=args.pairs, seed=args.seed,
                              greedy=not args.stochastic, factory_config=args.factory_config,
                              output=args.output)
            print(json.dumps({k: v for k, v in result.items() if k != "evaluation"},
                             ensure_ascii=False, indent=2))
            print(json.dumps({k: v for k, v in result['evaluation'].items() if k != 'games_detail'},
                             ensure_ascii=False, indent=2))
            return 0
        if args.command == "league":
            from royale_ai.training.research import evaluate_league
            modes = (("argmax", "stochastic", "grouped") if args.mode == "all" else
                     ("argmax", "stochastic") if args.mode == "both" else (args.mode,))
            result = evaluate_league(args.candidate, args.factory_config, args.suite,
                                     args.output, references=tuple(args.reference), modes=modes)
            print(json.dumps({**result, "results": [{k:v for k,v in x.items() if k != "pairs"}
                                                      for x in result["results"]]}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "ablation":
            from royale_ai.training.ablation import ablation
            result = ablation(args.config, args.root, args.factor, args.value, args.seeds,
                              execute=args.execute, evaluation_suite=args.evaluation_suite)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "bundle":
            from royale_ai.training.artifacts import build_bundle, verify_bundle, restore_bundle
            if args.bundle_action == "create":
                result = build_bundle(args.run, args.dest)
            elif args.bundle_action == "verify":
                result = verify_bundle(args.bundle)
            else:
                result = restore_bundle(args.bundle, args.dest)
            print(json.dumps({k:v for k,v in result.items() if k != "files"}, ensure_ascii=False, indent=2))
            return 0
        if args.command == "train":
            from royale_ai.training.run import plan_training, train
            cfg = plan_training(args.config, steps=args.steps, device=args.device)
            print(json.dumps(asdict(cfg), indent=2))
            if args.dry_run:
                from royale_ai.training.recovery import preflight
                result = preflight(cfg, resume=args.resume)
                print(json.dumps({'verified_preflight': result}, indent=2))
                print("Dry run: validated configuration, deck definitions, run state and checkpoint hashes. No training started.")
                return 0
            print("Training on external RoyaleSim, offline only; Ctrl+C to stop.")
            train(cfg, resume=args.resume)
            return 0
    except (OSError, RuntimeError, LookupError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
