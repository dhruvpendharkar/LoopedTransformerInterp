#!/usr/bin/env bash
# Creates/attaches an interactive shell only. It never launches a GPU job.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime_env.sh"
if [[ -n "${TMUX:-}" ]]; then
  echo "Already inside tmux. Detach first, then run this from your SSH shell." >&2
  exit 1
fi
node="$(hostname -s)"
session="${SESSION:-inkling-$node}"
socket="$REPO_ROOT/.tmp/tmux-$node.sock"
umask 077

# A private per-node server avoids confusion with other servers/socket locations
# and leaves unrelated tmux sessions untouched. Start with the default config.
if ! tmux -S "$socket" has-session -t "$session" 2>/dev/null; then
  tmux -f /dev/null -S "$socket" new-session -d -s "$session" -c "$REPO_ROOT" /bin/bash
fi
tmux -S "$socket" set-option -s exit-unattached off
tmux -S "$socket" set-option -t "$session" destroy-unattached off
tmux -S "$socket" set-window-option -t "$session:0" remain-on-exit on
echo "Node: $node | Session: $session | Socket: $socket"
echo "To reattach on this node: bash scripts/tmux_session.sh"
exec tmux -S "$socket" attach-session -t "$session"
