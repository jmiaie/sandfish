# Kiro package (docs/kiro)

Written 2026-12-01 by the Orphaned Project bot for Jeff to use in Kiro. Nothing here changes runtime code.

| File | What it is |
|---|---|
| `PRD.md` | Problem, users, scope, success metrics, risks, grounded in what was measured in this repo |
| `ROADMAP.md` | Dec 2 to Dec 31 and beyond; Jeff's decisions are marked **GATE** |
| `SPRINT-PROMPTS.md` | Copy-paste prompts, in order, with acceptance checks and guardrails |
| `../../.kiro/steering/` | `product.md`, `tech.md`, `structure.md` (Kiro's foundation files) plus `guardrails.md` |
| `../../.kiro/specs/<feature>/` | `requirements.md` (EARS), `design.md`, `tasks.md`, and test stubs under `stubs/` |
| `../../.kiro/hooks/` | Shell-command hooks (no credits): block publish/tag/merge, run the local check |
| `../../.kiro/scripts/` | `check.sh`, `fast-check.sh`, `guard-shell.sh` (all run locally) |

Use: open this repo in Kiro, open a spec's `tasks.md`, and follow `SPRINT-PROMPTS.md`. Start with Sprint 0, which changes nothing and tells you the baseline.

## Kiro facts these files rely on
Read from kiro.dev on 2026-12-01; anything the docs did not say is **unknown**.
- Specs are `requirements.md` (EARS: `WHEN … THE SYSTEM SHALL …`), `design.md`, `tasks.md`; Bugfix Specs use `bugfix.md`.
- Steering foundation files `product.md`, `tech.md`, `structure.md` are included in every interaction.
- Hooks live in `.kiro/hooks/*.json`. Shell-command hooks cost no credits; agent-prompt hooks do. On `PreToolUse`, a non-zero exit blocks the tool call.
- Credits: simple prompts can be under 1 credit, a spec task usually costs more than 1. Per-task figures are **unknown**. Model multipliers are relative to Auto = 1.0x (Opus 5.5 2.0x, Sonnet 5.5 1.3x, Haiku 5.5 0.06x, Qwen3 Coder Next 0.05x). Monthly plan credits do not roll over.
- Run Kiro from its own IDE, CLI or Web. Driving a Kiro subscription through third-party harnesses is not permitted by Kiro's FAQ.
