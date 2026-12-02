# Requirements: refresh the 0.2.0 release (no publishing)

State: PR #9 sets version 0.2.0, adds `CHANGELOG.md` (covers #3 to #8), metadata, install docs and `publish.yml`. Since its base (`5102122`), #10 to #21 landed on `main`: opt-in parameter search and robustness (#10, #12), kit 1 energy evaluator steps (#13 to #21). PR #11 is open. Style: EARS.

## Requirements
1. WHEN the refresh runs, THE SYSTEM SHALL list every change from #3 to #21 (and #11 only if it has merged) in `CHANGELOG.md` under Added, Changed and Fixed, each line naming its PR number, with no claim that is not visible in that PR's diff or title.
2. THE SYSTEM SHALL keep the 0.2.0 heading and date placeholders Jeff can set (`## 0.2.0 - YYYY-MM-DD` filled only by Jeff), and SHALL NOT invent a release date.
3. WHEN the version strings in `pyproject.toml`, `sandfish/__init__.py`, `sandfish/api/main.py` and the CHANGELOG head disagree, THE SYSTEM SHALL fail a new test `tests/test_version_consistency.py` that prints all four.
4. THE SYSTEM SHALL provide `scripts/release-check.sh` (local only) that builds the sdist and wheel into a temp dir, runs `twine check --strict`, installs the wheel in a fresh venv outside the repo, and runs `sandfish --help`, `sandfish-mcp --help` and `python -c "import sandfish.kits.energy"`; it SHALL NOT upload, tag or push.
5. WHEN the wheel is inspected (`unzip -l`), THE SYSTEM SHALL contain `sandfish/kits/energy/*.py` and `sandfish/search/*.py`.
6. THE SYSTEM SHALL update the PyPI-facing metadata (`description`, `classifiers`, `keywords`, `[project.urls]`) only where the repo evidence supports it, and SHALL leave the role wording ("demo" or "product") as Jeff decides: if undecided, keep the current POSITIONING sentence and add a `TODO(Jeff)` marker in the PR text only, not in shipped files.
7. THE SYSTEM SHALL prepare release notes text in `docs/kiro/RELEASE-NOTES-0.2.0.md` for Jeff to paste into the GitHub release; the file is a draft and says so.

## Unchanged behavior
Runtime code, tests (654 pass), the CI workflow, `publish.yml` (read, never edited), POSITIONING.

## Out of scope
Merging #9 or #11, registering the publisher, creating the release, bumping beyond 0.2.0.
