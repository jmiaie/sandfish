---
inclusion: always
---
# Product: sandfish

Local-first multi-agent swarm simulation engine with OMPA-backed memory: round-based simulation, FastAPI server, `sandfish` CLI, `sandfish-mcp` MCP server, optional LLM agents, an opt-in parameter search (hash-chained trial ledger, overfitting checks), and **kit 1**, an energy day-ahead load-forecast evaluator (EIA-930 data check, weather join, walk-forward search with a locked holdout).

- Public repo (`jmiaie/sandfish`). `docs/POSITIONING.md` calls it a "v1 swarm demo, hygiene only" next to AegisFlow (`af`); real feature work has since landed (#10 to #21). **Which role it has is Jeff's decision**; do not rewrite POSITIONING without it.
- Package: `pyproject.toml` on `main` still says version 0.1.0 and PyPI has only `sandfish` 0.1.0 with stale metadata; PR #9 prepares 0.2.0. The CHANGELOG in PR #9 covers #3 to #8 only.
- The README documents the parameter search but not the energy kit.
