---
inclusion: always
---
# Guardrails (always on)

These come from Jeff's standing rules for the orphaned-project work. They override any spec task that seems to say otherwise.

- **Secrets.** Never print, log, commit or paste a key, token, password, cookie or the contents of a `.env`. Use placeholders (`<YOUR_KEY>`). If a task needs a real credential, stop and ask Jeff. Do not read `.env` files.
- **Git.** Work on a branch named `kiro/<spec>-<topic>`. Commit locally. Push a branch **once**, only when Jeff says "push", and put `[skip ci]` in the head commit message. No force-push. Never push to the default branch.
- **CI cost.** Private-repo GitHub Actions are capped at $10. Run the local check instead: `bash .kiro/scripts/check.sh`. Never re-run a workflow, trigger one by hand, or edit `.github/workflows/`.
- **No publishing, tagging, releasing, merging or closing.** Prepare and verify locally, then stop and list what Jeff must do. `.kiro/hooks/guard-no-publish.json` blocks the obvious commands, but do not rely on it.
- **Scope.** Touch only the files a task names. Do not refactor unrelated code. Every claim you add to a doc must be backed by a command you ran this session; paste the result.
- **Credits.** Use Auto unless a task says otherwise. Prefer shell-command checks over agent-prompt hooks (shell commands cost no credits). Ask before running every task of a large spec at once.
- **Finish every task** by reporting: files changed, commands run with results, anything left for Jeff.

- **This repository is PUBLIC.** Everything committed or written in a PR is visible to the world. No private repo names beyond those already in `docs/POSITIONING.md`, no customer names, no prices, no secrets, no local paths.
- **Do not publish.** PyPI publishing is `publish.yml` (trusted publishing, environment `pypi`, fires on a GitHub release). Never create a release, tag or workflow dispatch; never edit `.github/workflows/`. Jeff registers the PyPI publisher and creates the release.
- **PRs #9 (Release 0.2.0) and #11 (WebSocket, auth and results fixes) are Jeff's to merge**, in the order #11 then #9. Do not merge, close or push to those branches. Branch from `main` unless a task says otherwise.
- **No performance or accuracy claims** about the energy kit. Report only what the repo's own tests and fixtures show. Open-Meteo's free API is non-commercial (see `sandfish/kits/energy/openmeteo.py`); never make the doc suggest commercial use of it.
- The CI workflow here runs on push to `main` and on every `pull_request`: use `[skip ci]` in the commit message and run `bash .kiro/scripts/check.sh` locally instead.
- Test env: `SANDFISH_OMPA_SEMANTIC=0 SANDFISH_AUDIT_DEPENDENCIES=0` (offline; no model downloads, no `pip-audit` network calls).
