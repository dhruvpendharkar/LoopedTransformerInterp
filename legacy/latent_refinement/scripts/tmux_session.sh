#!/usr/bin/env bash
# Creates/attaches an interactive shell only. It never launches a GPU job.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -n "${TMUX:-}" ]]; then
  echo "Already inside tmux. Detach first, then run this from your SSH shell." >&2
  exit 1
fi
node="$(hostname -s)"
session="${SESSION:-inkling-$node}"
# Use the user's normal tmux server, configuration, and shell, matching manual
# `tmux new -s NAME` / `tmux attach -t NAME`. Do not override cache/temp variables
# or server-wide settings for unrelated sessions.
if ! tmux has-session -t "$session" 2>/dev/null; then
  tmux new-session -d -s "$session" -c "$REPO_ROOT"
fi
tmux set-option -t "$session" destroy-unattached off
tmux set-window-option -t "$session:0" remain-on-exit on
echo "Node: $node | Session: $session | Server: default"
echo "To reattach on this node: tmux attach -t $session"
exec tmux attach-session -t "$session"
