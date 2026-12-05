"""Safe, reversible root organization for Royale AI v0.4.x.

Only known launchers, two supporting READMEs, and one known accidentally
extracted upgrade folder are relocated. Training state is never touched.
No third-party packages required.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKUP_ROOT = ROOT / "project_legacy"

ACTIVE = (
    "arena_action_diagnose.bat",
    "arena_load_doctor.bat",
    "baseline_stochastic_evaluate.bat",
    "policy_health.bat",
    "policy_recovery_evaluate.bat",
    "policy_recovery_prepare.bat",
    "policy_recovery_train.bat",
    "recovery_stochastic_evaluate.bat",
    "refresh_dashboard.bat",
)
LEGACY = (
    "analyze_training.bat",
    "arena_diagnose.bat",
    "arena_smoke.bat",
    "baseline_evaluate.bat",
    "evaluate_recovery.bat",
    "recovery_prepare.bat",
    "recovery_train.bat",
)
SUPPORT_DOCS = ("README_DIAG_RU.md", "README_POLICY_RECOVERY_RU.md")
MAIN_DOCS = ("README.md", "README_RU.md")
DUPLICATE_FOLDER = "royale-ai-v0.3.0-upgrade"
README_NOTICE = (
    "\n> **Организация проекта:** для запуска задач используйте `RoyaleAI.bat`. "
    "Действующие сценарии лежат в `scripts/launchers/`, исторические — "
    "в `scripts/legacy_launchers/`. Некоторые инструкции ниже относятся "
    "к старым версиям и содержат прежние имена файлов.\n"
)


def sha256(path: Path) -> str:
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def ensure_project() -> None:
    missing = [p for p in ("main.py", "royale_ai", "configs", "scripts") if not (ROOT / p).exists()]
    if missing:
        raise RuntimeError("Not in the Royale AI project root: missing " + ", ".join(missing))
    for forbidden in (ROOT / "scripts" / "organize_project.py",):
        if not forbidden.is_file():
            raise RuntimeError(f"Missing organizer at {forbidden}")


def candidate_entries() -> list[dict]:
    entries: list[dict] = []
    for name in ACTIVE:
        if (ROOT / name).is_file():
            entries.append({"source": name, "destination": f"scripts/launchers/{name}", "rewrite_bat": True})
    for name in LEGACY:
        if (ROOT / name).is_file():
            entries.append({"source": name, "destination": f"scripts/legacy_launchers/{name}", "rewrite_bat": True})
    for name in SUPPORT_DOCS:
        if (ROOT / name).is_file():
            entries.append({"source": name, "destination": f"docs/{name}", "rewrite_bat": False})
    if (ROOT / DUPLICATE_FOLDER).is_dir():
        entries.append({"source": DUPLICATE_FOLDER, "destination": f"project_legacy/old_unpacked/{DUPLICATE_FOLDER}", "rewrite_bat": False})
    return entries


def preflight(entries: list[dict]) -> None:
    for entry in entries:
        src = ROOT / entry["source"]
        dest = ROOT / entry["destination"]
        if src.is_symlink():
            raise RuntimeError(f"Refusing symlink: {src}")
        if dest.exists():
            raise RuntimeError(f"Destination already exists, refusing overwrite: {dest}")
    for name in MAIN_DOCS:
        if (ROOT / name).is_symlink():
            raise RuntimeError(f"Refusing symlink: {name}")


def update_bat_location(path: Path) -> None:
    data = path.read_bytes()
    # cmd.exe batch files in the released project contain this exact ASCII line.
    pattern = b'cd /d "%~dp0"'
    if pattern not in data:
        raise RuntimeError(f"Missing root-directory preamble in {path.name}; original remains in backup")
    data = data.replace(pattern, b'cd /d "%~dp0..\\.."')
    path.write_bytes(data)


def update_readme(path: Path) -> None:
    if not path.is_file():
        return
    content = path.read_text(encoding="utf-8")
    for name in SUPPORT_DOCS:
        content = content.replace(f"`{name}`", f"`docs/{name}`")
    if "**Организация проекта:**" not in content:
        content = README_NOTICE + "\n" + content
    path.write_text(content, encoding="utf-8")


def preview() -> None:
    ensure_project()
    entries = candidate_entries()
    print("Royale AI root organizer: PREVIEW ONLY; no changes made.\n")
    print("Preserved: runs/, archive_models/, configs/, reports/, reports_archive/, .venv/, royale_ai/, tests/.")
    if not entries:
        print("Nothing to move. Root appears organized already.")
        return
    preflight(entries)
    for entry in entries:
        print(f"  {entry['source']}  ->  {entry['destination']}")
    print("\nMain setup/start/resume scripts remain at project root.")
    print("For modifications: run again with --apply. A timestamped backup will be created.")


def apply() -> None:
    ensure_project()
    entries = candidate_entries()
    if not entries:
        print("Nothing to organize; already done.")
        return
    preflight(entries)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup_dir = BACKUP_ROOT / f"cleanup-{stamp}"
    originals = backup_dir / "originals"
    manifest = {"schema": 1, "created": dt.datetime.now(dt.timezone.utc).isoformat(),
                "operations": entries, "readmes": [], "status": "backup_complete"}

    # Full backup before first modification; never copy training data.
    for entry in entries:
        src = ROOT / entry["source"]
        copy = originals / entry["source"]
        copy.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, copy, symlinks=False)
        else:
            shutil.copy2(src, copy)
            if sha256(src) != sha256(copy):
                raise RuntimeError(f"Backup checksum mismatch: {src}")
    for name in MAIN_DOCS:
        src = ROOT / name
        if src.is_file():
            copy = originals / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, copy)
            if sha256(src) != sha256(copy):
                raise RuntimeError(f"Backup checksum mismatch: {src}")
            manifest["readmes"].append(name)
    backup_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = backup_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        for entry in entries:
            src = ROOT / entry["source"]
            dest = ROOT / entry["destination"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            if entry["rewrite_bat"]:
                update_bat_location(dest)
            print(f"MOVED {entry['source']} -> {entry['destination']}")
        for name in manifest["readmes"]:
            update_readme(ROOT / name)
        manifest["status"] = "complete"
    except Exception:
        manifest["status"] = "interrupted"
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nCLEANUP COMPLETE. Backup: {backup_dir.relative_to(ROOT)}")
    print("Use RoyaleAI.bat to launch the tools. Restore is available with --restore-latest.")


def restore_latest() -> None:
    ensure_project()
    records = sorted(BACKUP_ROOT.glob("cleanup-*/manifest.json"))
    if not records:
        raise RuntimeError("No cleanup backup manifest found.")
    manifest_path = records[-1]
    backup_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") == "restored":
        print("Latest cleanup has already been restored.")
        return
    operations = manifest["operations"]
    # A source reappearing usually indicates changes after cleanup. Never overwrite it.
    conflicts = [str(ROOT / e["source"]) for e in operations if (ROOT / e["source"]).exists()]
    if conflicts:
        raise RuntimeError("Restore refused: original paths already exist:\n" + "\n".join(conflicts))
    for entry in operations:
        copy = backup_dir / "originals" / entry["source"]
        if not copy.exists():
            raise RuntimeError(f"Missing restoration backup: {copy}")
    for entry in operations:
        target = ROOT / entry["source"]
        copy = backup_dir / "originals" / entry["source"]
        moved = ROOT / entry["destination"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if copy.is_dir():
            shutil.copytree(copy, target)
        else:
            shutil.copy2(copy, target)
        if moved.exists():
            if moved.is_dir():
                shutil.rmtree(moved)
            else:
                moved.unlink()
        print(f"RESTORED {entry['source']}")
    for name in manifest.get("readmes", []):
        src = backup_dir / "originals" / name
        dest = ROOT / name
        shutil.copy2(src, dest)
    manifest["status"] = "restored"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RESTORE COMPLETE. The cleanup backup was kept for safety.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely organize the Royale AI project root")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--apply", action="store_true")
    modes.add_argument("--restore-latest", action="store_true")
    modes.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    try:
        if args.apply:
            apply()
        elif args.restore_latest:
            restore_latest()
        else:
            preview()
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
