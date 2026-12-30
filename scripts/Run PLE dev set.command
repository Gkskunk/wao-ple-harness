#!/bin/bash
# Double-click on a Mac (or run in Terminal) to produce the dev-set artifacts
# the PLE competition requires, then commit and push them to this branch.
#
# What it needs, and what it does:
#   - Docker Desktop running, git, and the Google Cloud CLI (gcloud).
#   - Installs uv (if missing) and Harbor 0.20.0 as a uv tool.
#   - Asks for your Google Cloud project id and a Hugging Face read token
#     (the dev tasks are a gated dataset: accept its terms on Hugging Face first).
#   - Model calls go to Vertex AI in YOUR Google Cloud project and are billed
#     there. QUICK mode runs 3 short "checks" tasks (no judge, smallest cost);
#     FULL mode runs all 29 dev tasks (hours, larger bill, ~30 GB disk).
#   - Nothing is submitted to Kaggle. Submitting stays a separate step.
# No key is written into the repository: the proxy key is random per run and
# the tokens live only in this shell.
set -euo pipefail

BRANCH="claude/project-thread-rbingh"
WORK="$HOME/ple-entry"
QUICK_TASKS="seismic-diaphragm-shear,wind-diaphragm-shear,roof-deck-design"

say() { printf '\n== %s\n' "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1. $2"; read -rp "Press Return to close."; exit 1; }; }

need git "Install Xcode command line tools: xcode-select --install"
need docker "Install and start Docker Desktop."
need gcloud "Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install"
docker info >/dev/null 2>&1 || { echo "Docker is not running. Start Docker Desktop and try again."; read -rp "Press Return to close."; exit 1; }
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

read -rp "Google Cloud project id (billing on): " VERTEXAI_PROJECT
read -rsp "Hugging Face read token: " HF_TOKEN; echo
read -rp "Mode: type QUICK (3 tasks) or FULL (29 tasks) [QUICK]: " MODE
MODE="${MODE:-QUICK}"
export VERTEXAI_PROJECT HF_TOKEN
export MODEL_PROXY_KEY="$(openssl rand -hex 24)"
export MODEL_PROXY_URL="http://localhost:4000"

mkdir -p "$WORK" && cd "$WORK"
say "Getting the PLE kit and the WAO harness"
[ -d ple ] || git clone https://github.com/google-research/ple
git -C ple pull -q --ff-only || true
[ -d wao-ple-harness ] || git clone https://github.com/Gkskunk/wao-ple-harness
git -C wao-ple-harness fetch -q origin "$BRANCH"
git -C wao-ple-harness checkout -q "$BRANCH"
git -C wao-ple-harness pull -q --ff-only origin "$BRANCH"

say "Signing in to Google Cloud (a browser window opens)"
gcloud auth application-default login

cd "$WORK/ple"
uv tool install harbor==0.20.0 --with websockets >/dev/null
say "Starting the model proxy for google-cloud models"
kit/model_proxy/start.sh > "$WORK/model_proxy.log" 2>&1 &
PROXY_PID=$!
trap 'kill $PROXY_PID 2>/dev/null || true' EXIT
sleep 15

say "Checking the harness (build, model, smoke and MCP tasks)"
uv run python -m kit check ../wao-ple-harness || true

if [ "$MODE" = "FULL" ]; then
  say "Running all 29 dev tasks (this takes hours)"
  uv run python eval/run.py ../wao-ple-harness
else
  say "Running 3 quick dev tasks: $QUICK_TASKS"
  uv run python eval/run.py ../wao-ple-harness --tasks "$QUICK_TASKS"
fi

say "Reviewing artifacts"
uv run python -m kit artifacts ../wao-ple-harness

cd "$WORK/wao-ple-harness"
git add -A
git commit -qm "Dev-set artifacts ($MODE run)" || echo "Nothing new to commit."
say "Readiness check"
(cd "$WORK/ple" && uv run python -m kit check ../wao-ple-harness) || true
git push -u origin "$BRANCH"
say "Done. Artifacts are pushed to $BRANCH. Submitting on Kaggle is a separate step."
read -rp "Press Return to close."
