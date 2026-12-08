#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="$PWD/.env"

if [[ -f "$ENV_FILE" ]]; then
	# shellcheck disable=SC1090
	source "$ENV_FILE"
fi

: "${REMOTE_HOST:?REMOTE_HOST is not set. Add REMOTE_HOST to .env}"

# The code is synced without its .git directory, so record the git state for the metadata saved with results
GIT_STATE_FILE=".git_state.json"
python3 src/adaptive_snn/utils/git_state.py "$GIT_STATE_FILE"
if [[ $(git status --porcelain | wc -l) -gt 0 ]]; then
	echo "Note: syncing uncommitted changes (recorded as dirty in $GIT_STATE_FILE)"
fi

echo "Syncing code to Snellius..."
rsync -av "./$GIT_STATE_FILE" "$REMOTE_HOST":~/adaptive_SNNs/
rsync -av ./src "$REMOTE_HOST":~/adaptive_SNNs --exclude='*.pyc' --exclude='__pycache__'
rsync -av ./scripts "$REMOTE_HOST":~/adaptive_SNNs --exclude='*.pyc' --exclude='__pycache__'
echo "Sync complete."