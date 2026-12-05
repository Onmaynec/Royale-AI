"""Royale AI v0.3.0 CLI: offline simulator training + read-only BlueStacks capture.

No gameplay commands are sent to any game client.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from royale_ai.policy import decide
from royale_ai.schema import Observation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Royale AI v0.3.0 | offline neural trainer and capture")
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
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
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
            if args.command == "report":
                write_report(summary, args.output)
                print(f"Report written: {args.output.resolve()}")
            else:
                summary.pop("series", None)
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        if args.command == "train":
            from royale_ai.training.run import plan_training, train
            cfg = plan_training(args.config, steps=args.steps, device=args.device)
            print(json.dumps(asdict(cfg), indent=2))
            if args.dry_run:
                print("Dry run: validated configuration and curated deck definitions; no training started.")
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
