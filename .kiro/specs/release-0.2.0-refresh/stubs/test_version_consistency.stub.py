# ruff: noqa
"""Starting stub for spec release-0.2.0-refresh (task 2). From the repo root: python3 .kiro/specs/release-0.2.0-refresh/stubs/test_version_consistency.stub.py
RED on main (pyproject says 0.1.0, no CHANGELOG.md); GREEN once the release PR state is in the tree."""
import pathlib, re, sys

root = pathlib.Path(__file__).resolve().parents[4]

def first(pattern, text):
    m = re.search(pattern, text, re.M)
    return m.group(1) if m else None

pyproject = first(r'^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text())
init = first(r'__version__\s*=\s*"([^"]+)"', (root / "sandfish" / "__init__.py").read_text())
api = first(r'version\s*=\s*"?([0-9]+\.[0-9]+\.[0-9]+)', (root / "sandfish" / "api" / "main.py").read_text())
ch_path = root / "CHANGELOG.md"
changelog = first(r'^##\s*\[?([0-9]+\.[0-9]+\.[0-9]+)', ch_path.read_text()) if ch_path.exists() else None

found = {"pyproject": pyproject, "__init__": init, "api/main.py": api, "CHANGELOG": changelog}
print(found)
if len({v for v in found.values()}) != 1 or None in found.values():
    print("FAIL: version strings disagree or are missing", file=sys.stderr)
    sys.exit(1)
print("stub OK")
