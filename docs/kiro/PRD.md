# PRD: sandfish 0.2.0 release and kit 1 documentation

Status: draft for Jeff, 2026-12-01. Evidence: `sandfish-advance.md`, PR #9 and #11 diffs, `git log` on `main` (#10 to #21), local run (654 tests pass, ruff clean, offline env).

## Problem
`main` is ahead of the only published artifact (0.1.0) and ahead of its own docs: PR #9's CHANGELOG stops at #8, the energy kit has no README section, and POSITIONING describes the repo as a hygiene-only demo. A reader or a PyPI user sees a stale project.

## Users
Developers evaluating swarm simulation with local memory; Jeff, who needs a release he can approve with confidence; later, Micap use of the energy kit for forecast evaluation.

## Value
A 0.2.0 whose changelog, version, metadata and install docs match the code, a wheel that is proven to install, and a documented kit 1 with a synthetic offline example.

## What we found
- `main` at `8bbb917`: 654 tests pass, ruff clean. PR #9 (release metadata and trusted-publishing workflow, base `5102122`) predates 12 merged commits (#10 to #21).
- PR #11 (+1,292/-148: events never block a run, results over HTTP, auth lockout, checkpoint memory, LLM budgets) is open; Jeff's order is #11 then #9.
- `publish.yml` uses PyPI trusted publishing in environment `pypi`; the publisher is not registered by us.
- README: no energy kit section. `docs/POSITIONING.md`: "hygiene only"; the roles of sandfish vs AegisFlow need Jeff's call.
- Open-Meteo free API is non-commercial; the Previous Runs API needs a paid plan: this limits any commercial use of stage 2.

## Scope (to Dec 31)
1. `release-0.2.0-refresh`: changelog and metadata refresh covering #3 to #21, version consistency, local build and `twine check`, wheel smoke test. Jeff merges, registers the publisher, creates the release.
2. `energy-kit-docs-quickstart`: README section and `docs/ENERGY-KIT.md` with a synthetic offline Gate 0 example and a test that keeps it runnable.

## Non-goals
Publishing; new features; changing the evaluator's math; real-data results or accuracy claims; editing POSITIONING without Jeff.

## Success metrics
| Metric | Target |
|---|---|
| `ruff check .` and `pytest -q` (offline env) | clean; 654 pass plus new tests |
| Version strings (`pyproject`, `sandfish/__init__.py`, `api/main.py`, CHANGELOG head) | all agree on 0.2.0 |
| `twine check --strict` on sdist and wheel | PASSED |
| Fresh-venv wheel: `sandfish --help`, `sandfish-mcp --help`, `import sandfish.kits.energy` | all succeed |
| README | contains an energy kit section; its example command exits 0 on the synthetic sample |
| Performance or accuracy claims added | zero |

## Risks
| Risk | Mitigation |
|---|---|
| Kiro publishes, tags or merges | Hooks block; steering forbids; **GATE:** Jeff |
| Changelog invents features | Every line cites a PR number from `git log` and is checked against the diff |
| Release sequence conflict between #9, #11 and the refresh | Branch off the merged state; refresh is a separate PR after #11 and #9 land, or rebase onto them |
| Public-repo leakage | Steering says public; reviewer checks the diff before Jeff pushes |
| Positioning drift | **GATE:** Jeff decides sandfish's role before the README intro changes |
