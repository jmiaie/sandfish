---
inclusion: always
---
# Tech: sandfish

- Python 3.10+, hatchling build, FastAPI/uvicorn/pydantic, `ompa>=1.1.1,<2`. Extras: `dev`, `llm` (httpx), `mcp`, `semantic`. The energy kit is stdlib only.
- Throwaway venv: `python3 -m venv /tmp/sf-venv && /tmp/sf-venv/bin/pip install -e '.[dev,llm,mcp]'`, then `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh` (654 tests pass and ruff is clean on `main` as of 2026-12-01).
- Lint: ruff, line length 100, rules E, F, I, W. Types: mypy config exists (`disallow_untyped_defs`) but CI does not run it.
- Tests are pytest, offline; set `SANDFISH_OMPA_SEMANTIC=0 SANDFISH_AUDIT_DEPENDENCIES=0`.
- CI: `.github/workflows/ci.yml` (push to main and PRs, Python 3.12). `publish.yml` exists only in PR #9. Do not edit workflows.
- Kit 1 CLIs: `python -m sandfish.kits.energy.gate0 <EBA.txt> --ba CISO`, `python -m sandfish.kits.energy.openmeteo ...`. Real EIA and Open-Meteo data are never fetched in tests or by Kiro.
