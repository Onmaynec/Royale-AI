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


def fingerprint(path: Path) -> dict:
    """Hash a file or entire tree, rejecting links and unsupported entries."""
    if path.is_symlink() or not path.exists():
        raise RuntimeError(f"Missing file or symlink: {path}")
    if path.is_file():
        return {"file": sha256(path)}
    if not path.is_dir():
        raise RuntimeError(f"Unsupported path: {path}")
    inventory = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise RuntimeError(f"Refusing symlink: {item}")
        key = item.relative_to(path).as_posix()
        if item.is_dir():
            inventory[key] = "directory"
        elif item.is_file():
            inventory[key] = sha256(item)
        else:
            raise RuntimeError(f"Unsupported path: {item}")
    return {"tree": inventory}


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
                "operations": entries, "readmes": [], "status": "backup_complete",
                "before": {}, "after": {}}

    # Full backup before first modification; never copy training data.
    for entry in entries:
        src = ROOT / entry["source"]
        copy = originals / entry["source"]
        manifest["before"][entry["source"]] = fingerprint(src)
        copy.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, copy, symlinks=False)
        else:
            shutil.copy2(src, copy)
        if fingerprint(copy) != manifest["before"][entry["source"]]:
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
            manifest["before"][name] = fingerprint(src)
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
        manifest["after"] = {name: fingerprint(ROOT / name) for name in
                             [e["destination"] for e in entries] + manifest["readmes"]}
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
    if manifest.get("status") != "complete" or not manifest.get("before") or not manifest.get("after"):
        raise RuntimeError("Restore refused: backup has no verified before/after hashes. "
                           "Inspect the historical backup manually; no files changed.")
    operations = manifest["operations"]
    known = {name: f"scripts/launchers/{name}" for name in ACTIVE}
    known.update({name: f"scripts/legacy_launchers/{name}" for name in LEGACY})
    known.update({name: f"docs/{name}" for name in SUPPORT_DOCS})
    known[DUPLICATE_FOLDER] = f"project_legacy/old_unpacked/{DUPLICATE_FOLDER}"
    for entry in operations:
        if known.get(entry["source"]) != entry["destination"]:
            raise RuntimeError("Unexpected restore path; no files changed")
    if any(name not in MAIN_DOCS for name in manifest.get("readmes", [])):
        raise RuntimeError("Unexpected README path; no files changed")
    conflicts = [str(ROOT / e["source"]) for e in operations
                 if (ROOT / e["source"]).exists() or (ROOT / e["source"]).is_symlink()]
    if conflicts:
        raise RuntimeError("Restore refused: original paths already exist: " + ", ".join(conflicts))
    # Verify all sources, backups and destinations before deleting or overwriting anything.
    for source, destination in [(e["source"], e["destination"]) for e in operations] + [
            (name, name) for name in manifest.get("readmes", [])]:
        copy = backup_dir / "originals" / source
        moved = ROOT / destination
        if not moved.resolve().is_relative_to(ROOT.resolve()) or not copy.resolve().is_relative_to(backup_dir.resolve()):
            raise RuntimeError("Restore path escapes its root")
        if fingerprint(copy) != manifest["before"].get(source):
            raise RuntimeError(f"Restore refused: backup changed: {copy}")
        if fingerprint(moved) != manifest["after"].get(destination):
            raise RuntimeError(f"Restore refused: destination changed: {moved}; no files changed")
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
