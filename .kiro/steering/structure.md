---
inclusion: always
---
# Structure: sandfish

```
sandfish/            # package: agents/ api/ core/ kits/energy/ llm/ memory/ search/ security/ cli.py mcp_server.py
sandfish/kits/energy/  # availability evaluator gate0 openmeteo residual residual_search walkforward weather
sandfish/search/       # evaluator ledger overfit runner space agents
tests/               # test_*.py, one per feature (kit energy tests: test_kit_energy_*.py)
benchmarks/run_all.py
docs/                # INSTALL PERFORMANCE_AUDIT PORTFOLIO_SUMMARY POSITIONING WHITEPAPER (+ docs/kiro/)
README.md HISTORY.md LICENSE Dockerfile docker-compose.yml pyproject.toml
```

Docs examples live in `docs/examples/` and use synthetic data only.
