# Roadmap: sandfish

**GATE** = needs Jeff.

## Now (Dec 2 to Dec 8)
- **GATE: review and merge #11, then #9** (in that order). The release-refresh spec cannot finish until both land.
- Sprint 0 baseline. Sprint 2 (energy docs) can run now: it touches only README, `docs/`, `tests/` and `docs/examples/`.

## Next (Dec 9 to Dec 15)
- Sprint 1: `release-0.2.0-refresh` on top of merged #11 and #9 (or a rebased branch).
- **GATE: role and positioning.** Is sandfish a public demo (current POSITIONING) or an active product with kit 1? This decides the README intro and the PyPI description.

## Then (Dec 16 to Dec 22)
- **GATE: PyPI trusted publisher** registered for project `sandfish`, owner/repo/workflow `publish.yml`, environment `pypi`.
- **GATE: include kit 1 in 0.2.0?** (It is in `main`; its Open-Meteo use is non-commercial only.)

## Close (Dec 23 to Dec 31)
- **GATE: Jeff creates the GitHub release** (this fires `publish.yml`). Kiro prepares the exact release notes text only.
- Post-release: a docs-only check that PyPI shows the new metadata.

## Beyond (Jan+)
Real-data run of kit 1 on EIA-930 (Jeff-run, with data licensing noted), a decision on Open-Meteo paid plan vs another weather source, fold sandfish's learnings into AegisFlow, retire or archive decisions for `sandfish-legacy`.
