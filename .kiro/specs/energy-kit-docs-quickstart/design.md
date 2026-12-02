# Design: energy kit docs and example

Sample file: JSON Lines, one object per line, matching `tests/test_kit_energy_gate0.py::_line` (`series_id`, `name`, `units`, `f`, `data` as `[period, value]` pairs, newest first, periods like `20240101T02` with or without `Z`; the real file has no `Z`). The first line is a JSON object with a `note` key that says the file is synthetic (the parser skips non-series lines: the existing test feeds `{"category_id": "c"}` and a garbage line). Generate 48 hourly periods with a deterministic formula in a one-off script; do not commit the script's output beyond the file.

Docs facts must come from the code: read each module docstring and function signature before writing. For the walk-forward paragraph use the `walkforward.py` docstring (quarterly folds, embargo, expanding window, selection on training only, holdout locked). Say "the search selects on the training window; the holdout is never read".

The test imports `main` from `sandfish.kits.energy.gate0`, runs it with `capsys`, parses the JSON, and asserts the three conditions; it also reads `README.md` and asserts the command line `python -m sandfish.kits.energy.gate0 docs/examples/energy-gate0-sample.txt --ba CISO` is present. Starting stub: `stubs/test_energy_example.stub.py` (red: the sample file is missing).
