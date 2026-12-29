#!/usr/bin/env bash
# One-command deploy to a Hugging Face Docker Space. NOT run by the author. Publishes this repo publicly (if --public).
# Usage: HF_USER=you SPACE=german-ticket-triage scripts/deploy_space.sh
# Needs: `huggingface-cli login` (or HF_TOKEN) with write access, git.
set -euo pipefail
: "${HF_USER:?set HF_USER}"; SPACE="${SPACE:-german-ticket-triage}"
cd "$(dirname "$0")/.."
python -m pytest -q
echo "About to create/update https://huggingface.co/spaces/$HF_USER/$SPACE and push the current commit."
read -r -p "Type 'yes' to continue: " ok; [ "$ok" = yes ] || { echo aborted; exit 1; }
huggingface-cli repo create "$SPACE" --type space --space_sdk docker -y >/dev/null 2>&1 || true
git remote remove space 2>/dev/null || true
git remote add space "https://huggingface.co/spaces/$HF_USER/$SPACE"
git push space HEAD:main --force
echo "Pushed. Build logs: https://huggingface.co/spaces/$HF_USER/$SPACE"
