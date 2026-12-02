# Tasks: refresh the 0.2.0 release

`SF_VENV=/tmp/sf-venv`. Never create a release or tag, never push to existing PR branches, never edit workflows.

- [ ] 1. Determine the base: `git fetch origin; gh pr view 9 --json state,mergedAt; gh pr view 11 --json state,mergedAt`. Report the state, choose the base per design.md.
- [ ] 2. Run the version stub on the chosen base. Report which strings disagree. (Requirement 3)
- [ ] 3. Build the changelog entries for #3 to #21 from the PR diffs; list any PR whose diff you could not read. (1, 2)
- [ ] 4. Add `tests/test_version_consistency.py` and make it pass. (3)
- [ ] 5. Add `scripts/release-check.sh`; run it in full and paste the output, including the `unzip -l` file check. (4, 5)
- [ ] 6. Review `description`, `classifiers`, `keywords` and `[project.urls]` against the repo; change only what the evidence supports; list what you left alone and why. (6)
- [ ] 7. Write `docs/kiro/RELEASE-NOTES-0.2.0.md` as a draft. (7)
- [ ] 8. `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh`. Report: files changed, counts, and the Jeff checklist (merge order, register publisher, set date, create release).
