# Kiro sprint prompts: sandfish

Paste each prompt into Kiro (IDE, CLI or Web) in order. **Credit estimates are unknown**: Kiro's docs publish model multipliers (Auto = 1.0x) but no per-task credit figures. Run Sprint 0 first, write down the credits it used from the Kiro usage dashboard (updated at least every 5 minutes), and use that to size the rest. See `CREDIT-PLAN.md` (in Jeff's kiro folder, not in this repo) for the caps.

Every prompt ends with the same guardrails. They are repeated in `.kiro/steering/guardrails.md`, which Kiro loads on every turn:

> No secrets or `.env` contents. No CI re-runs or workflow edits (private-repo Actions cap $10): use `bash .kiro/scripts/check.sh` and `[skip ci]`. No publishing, tagging, merging, closing or force-pushing: stop and list what Jeff must do. Commit locally on a `kiro/*` branch; push once only when Jeff says so.


## Sprint 0: Baseline and calibration (read-only)

- **Gate:** none
- **Model / mode:** Auto; vibe, no edits
- **Credits:** unknown until Sprint 0 is measured

**Paste this into Kiro:**

```text
Read .kiro/steering/*.md and docs/kiro/PRD.md. Create a throwaway venv: `python3 -m venv /tmp/sf-venv && /tmp/sf-venv/bin/pip install -q -e '.[dev,llm,mcp]'`. Run `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh`. Report the pytest pass count (654 expected on main) and `git log --oneline -1`. Run `gh pr view 9 --json state,mergedAt` and `gh pr view 11 --json state,mergedAt` (read-only). Do not edit files.
```

**Acceptance (run these yourself, locally):**
- ruff clean; 654 passed (or the real count, reported).
- Note the credits this prompt used.

**Stop and tell Jeff if:** the count differs, or gh is not authenticated.

## Sprint 1: Spec energy-kit-docs-quickstart

- **Gate:** none; touches README, docs, tests only
- **Model / mode:** Auto; spec: .kiro/specs/energy-kit-docs-quickstart/tasks.md tasks 1 to 7
- **Credits:** unknown until Sprint 0 is measured

**Paste this into Kiro:**

```text
Execute .kiro/specs/energy-kit-docs-quickstart/tasks.md, tasks 1 through 7, on branch kiro/energy-kit-docs from main. This repository is public: keep everything in it free of secrets, customer names, prices and local paths. The sample data must be synthetic and labelled. Include the Open-Meteo non-commercial terms exactly as in the module docstring. Add no accuracy or performance numbers. Do not push, tag or open a PR.
```

**Acceptance (run these yourself, locally):**
- `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh` passes (654 plus new tests).
- `python -m sandfish.kits.energy.gate0 docs/examples/energy-gate0-sample.txt --ba CISO` exits 0.
- The grep in task 6 shows no result claims.

**Stop and tell Jeff if:** a doc statement cannot be verified from the code.

## Sprint 2: Spec release-0.2.0-refresh

- **Gate:** **GATE: Jeff has merged #11 then #9, or says to proceed on a rebased scratch branch**
- **Model / mode:** Auto; spec: .kiro/specs/release-0.2.0-refresh/tasks.md tasks 1 to 8
- **Credits:** unknown until Sprint 0 is measured

**Paste this into Kiro:**

```text
Execute .kiro/specs/release-0.2.0-refresh/tasks.md, tasks 1 through 8. Read every PR diff you cite in the changelog. Never create a GitHub release or tag, never run `gh workflow run`, never edit `.github/workflows/`, never push to existing PR branches, never run twine upload. Leave the release date and the sandfish role wording to Jeff. Do not push.
```

**Acceptance (run these yourself, locally):**
- `bash scripts/release-check.sh` passes in a fresh venv (paste the output, including `unzip -l` showing kits/energy and search).
- `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh` passes.
- `git tag -l` shows no new tag; `git diff --stat` touches no workflow file.

**Stop and tell Jeff if:** the PR state in step 1 is different from what Jeff told you, or the changelog needs a claim you cannot verify.

## Sprint 3: Positioning options memo (draft for Jeff)

- **Gate:** none; Jeff decides
- **Model / mode:** Auto; vibe, docs only in docs/kiro/
- **Credits:** unknown until Sprint 0 is measured

**Paste this into Kiro:**

```text
Write docs/kiro/POSITIONING-OPTIONS.md: current text of docs/POSITIONING.md (quote it), what has landed since (#10 to #21, listed from git log), and three options for sandfish's role (public demo only; active product with kit 1; fold into AegisFlow) with what each would change in README, PyPI metadata and CI. Do not edit POSITIONING.md or the README, and make no recommendation beyond listing the trade-offs.
```

**Acceptance (run these yourself, locally):**
- The memo exists, quotes POSITIONING, and the git log list matches `git log --oneline 5102122..main`.

**Stop and tell Jeff if:** you are asked to pick an option.
