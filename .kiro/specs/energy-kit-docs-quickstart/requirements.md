# Requirements: document kit 1 (energy) with an offline example

Gap: `README.md` documents parameter search but says nothing about the energy kit (`sandfish/kits/energy/`, #13 to #21). New readers cannot find Gate 0, the evaluator, walk-forward search or the locked holdout. Style: EARS.

## Requirements
1. THE SYSTEM SHALL add a README section "Energy kit (kit 1)" with: what it evaluates (day-ahead hourly demand forecast vs the operator's forecast), the offline Gate 0 check command, the evaluator and walk-forward search in one paragraph each, and links to `docs/ENERGY-KIT.md`.
2. THE SYSTEM SHALL add `docs/ENERGY-KIT.md` that explains: data sources (EIA-930 bulk file, Open-Meteo Previous Runs), the leak checks (day-ahead availability rule, weather lead checks, locked holdout), what is stdlib-only, and what is not done yet.
3. THE SYSTEM SHALL state the Open-Meteo terms exactly as the module docstring states them (free API non-commercial; Previous Runs needs a paid plan; CC BY 4.0 credit) and SHALL NOT suggest commercial use of the free API.
4. THE SYSTEM SHALL add `docs/examples/energy-gate0-sample.txt`, a small synthetic EBA-format file for balancing authority CISO (series `EBA.CISO-ALL.D.H` and `EBA.CISO-ALL.DF.H`, at least 48 hours), clearly labelled synthetic in its first (non-series) line.
5. WHEN `python -m sandfish.kits.energy.gate0 docs/examples/energy-gate0-sample.txt --ba CISO` runs, THE SYSTEM SHALL exit 0 and print JSON with `has_D` and `has_DF` true and a positive `overlap_hours`.
6. THE SYSTEM SHALL add `tests/test_energy_docs_example.py` that runs requirement 5 in-process (`main([...])`) and checks that the README command string appears in `README.md`, so the docs cannot drift from the CLI.
7. THE SYSTEM SHALL NOT include any accuracy, skill or performance number, and SHALL NOT include real EIA or Open-Meteo data.

## Unchanged behavior
Runtime code; the 654 existing tests; README sections other than the new one and a one-line link in the features list.

## Out of scope
Changing POSITIONING; fetching real data; new kit features.
