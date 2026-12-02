#!/usr/bin/env bash
# Kiro PreToolUse hook (matcher: shell). Blocks commands that need Jeff's approval.
# Contract from kiro.dev/docs/hooks/actions: non-zero exit => the tool call is blocked and stderr goes to the agent.
# The hook receives the tool call as JSON on stdin; we scan the whole payload so we do not depend on the exact field name.
payload="$(cat)"
deny() { echo "BLOCKED by .kiro/scripts/guard-shell.sh: $1. This needs Jeff's explicit approval. Stop and ask." >&2; exit 2; }

echo "$payload" | grep -Eq 'gh +pr +(merge|close|ready)'                          && deny "merging/closing/readying a PR"
echo "$payload" | grep -Eq 'gh +(release +create|workflow +run|run +rerun)'         && deny "creating a release or (re)running CI"
echo "$payload" | grep -Eq 'git +tag( |$)' && ! echo "$payload" | grep -Eq 'git +tag +(-l|--list)' && deny "creating a git tag"
echo "$payload" | grep -Eq 'git +push[^|;&]*(--tags|--follow-tags|refs/tags|--force|--force-with-lease| -f( |$))' && deny "pushing tags or force-pushing"
echo "$payload" | grep -Eq 'git +push[^|;&]*[ :/](main|master)([ "\\]|$)'          && deny "pushing to the default branch"
echo "$payload" | grep -Eq '(npm|pnpm|yarn|bun) +publish|npm +release|twine +upload|uv +publish|docker +push|cargo +publish' && deny "publishing a package or image"
echo "$payload" | grep -Eq 'make +release'                                         && deny "'make release' (it tags and pushes)"
echo "$payload" | grep -Eq 'git +(filter-repo|filter-branch)|git +reset +--hard +origin' && deny "rewriting history"
exit 0
