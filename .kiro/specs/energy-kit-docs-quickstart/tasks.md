# Tasks: energy kit docs and example

Branch `kiro/energy-kit-docs` from `main`. `SF_VENV=/tmp/sf-venv`.

- [ ] 1. Run the stub with `/tmp/sf-venv/bin/python .kiro/specs/energy-kit-docs-quickstart/stubs/test_energy_example.stub.py`; confirm it fails because the sample is missing. (4)
- [ ] 2. Create `docs/examples/energy-gate0-sample.txt` (synthetic, 48+ hours, labelled). Run the CLI on it and paste the JSON. (4, 5)
- [ ] 3. Write `tests/test_energy_docs_example.py`; it passes. (5, 6)
- [ ] 4. Write `docs/ENERGY-KIT.md` from the module docstrings; quote the Open-Meteo terms from `openmeteo.py`. (2, 3, 7)
- [ ] 5. Add the README section and a features-list link. Re-run the test so it checks the README command. (1, 6)
- [ ] 6. `grep -nEi 'accura|skill score|mape|rmse|outperform|beat' README.md docs/ENERGY-KIT.md` and show that every match is a description of a check, not a result. (7)
- [ ] 7. `SF_VENV=/tmp/sf-venv bash .kiro/scripts/check.sh`. Report counts and files changed.
