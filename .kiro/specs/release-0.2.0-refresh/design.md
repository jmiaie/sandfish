# Design: refresh the 0.2.0 release

Inputs: `git log --oneline 5102122..main` (PR titles #10 to #21), `gh pr view N --json title,body,files` for the details, and PR #9's `CHANGELOG.md` for the format. Compose the new entries by reading each PR's diff, not just its title. Group: Added (search #10/#12, kit 1 #13 to #21, MCP #7), Changed, Fixed.

Version consistency test: read `pyproject.toml` with `tomllib` (Python 3.11+; the project supports 3.10, so use `tomli` fallback or a regex), `sandfish.__version__`, the string in `sandfish/api/main.py`, and the first `## ` heading after the intro in the CHANGELOG. Use a regex on the files rather than importing the API module if importing needs optional dependencies.

`scripts/release-check.sh` mirrors the MeshTokenMonitor design: `mktemp -d`, venvs inside it, `python -m build --outdir`, `twine check --strict`, smoke outside the repo. It needs network only to fetch public build tools and dependencies.

Base branch: if #11 and #9 are merged, branch from `main`; if not, branch from PR #9's head after rebasing locally on `main` in a scratch branch, and say so in the PR text. Never push to `release/0.2.0` or PR #11's branch.

Starting stub: `stubs/test_version_consistency.stub.py` (green on a branch that already has 0.2.0 everywhere, red on `main` where `pyproject.toml` still says 0.1.0 and `CHANGELOG.md` does not exist).
