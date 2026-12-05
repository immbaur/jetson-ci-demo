#!/usr/bin/env bash
# One-time setup, run on the Mac: registers the Jetson as the self-hosted HIL runner of this repo.
# Asks once for your sudo password on the Jetson. Safe to run again (re-registers the runner).
#
#   deploy/jetson/install_runner.sh
#
# What it does:
#   Mac:    fetches a short-lived runner registration token with `gh`
#   Jetson: creates user `ghrunner` (groups docker, video, render; no sudo), installs the runner
#           to /opt/actions-runner as a systemd service, labels it `jetson-orin`;
#           adds your own user to the docker group for manual `make hil` runs
#   GitHub: sets the repository variable HIL_ENABLED=true, which switches on the HIL job
set -euo pipefail
HOST=${JETSON_HOST:-jetson-orin}
REPO=${REPO:-immbaur/jetson-ci-demo}
here=$(cd "$(dirname "$0")" && pwd)

token=$(gh api -X POST "repos/$REPO/actions/runners/registration-token" --jq .token)
scp -q "$here/runner_setup_remote.sh" "$HOST:/tmp/jci-runner-setup.sh"
# Token via stdin into a private file, so it never shows up in a process list.
printf '%s' "$token" | ssh "$HOST" 'umask 077; cat > /tmp/jci-runner-token'
ssh -t "$HOST" "sudo REPO=$REPO bash /tmp/jci-runner-setup.sh; rm -f /tmp/jci-runner-setup.sh /tmp/jci-runner-token"

gh variable set HIL_ENABLED --body true -R "$REPO"
echo
gh api "repos/$REPO/actions/runners" --jq '.runners[] | "runner \(.name): \(.status), labels \([.labels[].name] | join(","))"'
echo "HIL enabled. Start a run with: gh workflow run CI -R $REPO"
