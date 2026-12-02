# ruff: noqa
"""Starting stub for spec energy-kit-docs-quickstart (task 1). From the repo root with the venv python:
   python .kiro/specs/energy-kit-docs-quickstart/stubs/test_energy_example.stub.py
RED today: docs/examples/energy-gate0-sample.txt does not exist."""
import io, json, pathlib, sys, contextlib

root = pathlib.Path(__file__).resolve().parents[4]
sample = root / "docs" / "examples" / "energy-gate0-sample.txt"
if not sample.exists():
    print(f"FAIL: {sample.relative_to(root)} is missing", file=sys.stderr)
    sys.exit(1)

from sandfish.kits.energy.gate0 import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main([str(sample), "--ba", "CISO"])
out = json.loads(buf.getvalue())
assert rc == 0 and out["has_D"] and out["has_DF"] and out["overlap_hours"] > 0, out
print("stub OK")
