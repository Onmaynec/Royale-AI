"""Контроль единого номера релиза."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from royale_ai import __version__

assert f"**v{__version__} —" in (ROOT / "README.md").read_text(encoding="utf-8")
assert (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").startswith(f"# v{__version__} —")
if len(sys.argv) > 1:
    assert sys.argv[1] == f"v{__version__}", "Тег отличается от версии Python"
print(__version__)
