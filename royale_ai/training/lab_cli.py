"""Research Lab command registration and a safe interactive local menu."""
from __future__ import annotations

import json
from pathlib import Path

from . import lab
from .diagnostics import RunError


def register(sub):
    parser = sub.add_parser("lab", help="Каталог экспериментов, выбор checkpoint и сравнение лиг")
    parser.add_argument("--root", type=Path, action="append", help="Каталог запусков/архивов, повторяемый")
    parser.add_argument("--reports", type=Path, action="append", help="Каталог отчётов лиги, повторяемый")
    parser.add_argument("--journal", type=Path, default=Path("reports/lab_history"))
    actions = parser.add_subparsers(dest="lab_action", required=True)
    ls = actions.add_parser("list")
    ls.add_argument("--verify-hashes", action="store_true")
    pick = actions.add_parser("select")
    pick.add_argument("--id", required=True)
    pick.add_argument("--checkpoint", default="latest")
    compare = actions.add_parser("compare")
    compare.add_argument("--a", type=Path, required=True)
    compare.add_argument("--b", type=Path, required=True)
    dash = actions.add_parser("dashboard")
    dash.add_argument("--output", type=Path, default=Path("reports/research_lab.html"))
    dash.add_argument("--verify-hashes", action="store_true")
    actions.add_parser("menu", help="Выбор по метаданным без командной оболочки")


def _print(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def menu(roots, reports, history):
    while True:
        print("\nResearch Lab | 1: Каталог и выбор checkpoint | 2: Сравнение лиг | 3: HTML | 0: Выход")
        choice = input("Выбор: ").strip()
        try:
            if choice == "0":
                return 0
            if choice == "1":
                data = lab.catalogue(roots)
                _print(data)
                run_id = input("ID (пусто — назад): ").strip()
                if not run_id:
                    continue
                name = input("Checkpoint (пусто — latest): ").strip() or "latest"
                path, cp = lab.select(roots, run_id, name)
                lab.journal(history, "select", {"id": run_id, "checkpoint": cp})
                _print(cp)
                print("Verified local checkpoint:", path)
            elif choice == "2":
                records = lab.report_catalogue(reports)
                for i, record in enumerate(records, 1):
                    print(i, record["id"], "pairs:", record["seed_pairs"])
                if len(records) < 2:
                    print("Нужно два независимых отчёта лиги с одинаковым дизайном.")
                    continue
                def pick():
                    n = int(input("Номер отчёта: "))
                    if not 1 <= n <= len(records):
                        raise ValueError("Invalid report number")
                    root, name = records[n-1]["id"].split(":", 1)
                    return Path(reports[int(root)-1]) / name
                result = lab.compare(pick(), pick())
                lab.journal(history, "compare", result)
                _print(result)
            elif choice == "3":
                output = Path("reports/research_lab.html")
                data = lab.dashboard(roots, reports, output)
                lab.journal(history, "dashboard", {"experiments": len(data["experiments"]), "reports": len(data["reports"])})
                print("HTML:", output)
        except (OSError, ValueError, TypeError, LookupError, RunError) as exc:
            print("Ошибка:", exc)


def handle(args):
    roots = args.root or [Path("runs"), Path("archive_models")]
    reports = args.reports or [Path("reports"), *roots]
    if args.lab_action == "menu":
        try:
            return menu(roots, reports, args.journal)
        except (EOFError, KeyboardInterrupt):
            return 0
    if args.lab_action == "list":
        result = lab.catalogue(roots, verify=args.verify_hashes)
        result["reports"] = lab.report_catalogue(reports)
        details = {"experiments": len(result["experiments"]), "reports": len(result["reports"])}
    elif args.lab_action == "select":
        path, cp = lab.select(roots, args.id, args.checkpoint)
        result = {"id": args.id, "path": str(path), "checkpoint": cp}
        details = {"id": args.id, "checkpoint": cp}
    elif args.lab_action == "compare":
        result = details = lab.compare(args.a, args.b)
    else:
        data = lab.dashboard(roots, reports, args.output, verify=args.verify_hashes)
        details = {"experiments": len(data["experiments"]), "reports": len(data["reports"])}
        result = {**details, "output": str(args.output)}
    result["journal_id"] = lab.journal(args.journal, args.lab_action, details)
    _print(result)
    return 0
