#!/usr/bin/env bash
# Runs as root on the Jetson, started by install_runner.sh. Expects REPO and /tmp/jci-runner-token.
set -euo pipefail
VERSION=2.338.2
SHA256=670adb2f268fe21dcbb58b3db0e0aa9d5b3bddfe2c651481336e561ff86de945
RUNNER_USER=ghrunner
DIR=/opt/actions-runner
token=$(cat /tmp/jci-runner-token)

# Dedicated user: may use Docker and the GPU/camera devices, but has no sudo.
# (Docker access is root-equivalent on this machine; that is why HIL jobs need approval.)
if ! id "$RUNNER_USER" >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash "$RUNNER_USER"
fi
usermod -aG docker,video,render "$RUNNER_USER"
if [[ -n "${SUDO_USER:-}" ]]; then
  usermod -aG docker "$SUDO_USER"
fi

mkdir -p "$DIR"
if [[ ! -x "$DIR/config.sh" ]]; then
  tarball=/tmp/actions-runner-$VERSION.tar.gz
  curl -fsSL -o "$tarball" \
    "https://github.com/actions/runner/releases/download/v$VERSION/actions-runner-linux-arm64-$VERSION.tar.gz"
  echo "$SHA256  $tarball" | sha256sum -c -
  tar -xzf "$tarball" -C "$DIR"
  rm -f "$tarball"
fi
chown -R "$RUNNER_USER:$RUNNER_USER" "$DIR"

cd "$DIR"
./bin/installdependencies.sh >/dev/null  # libicu etc. via apt, usually already present
if [[ -f .service ]]; then
  ./svc.sh stop || true
  ./svc.sh uninstall || true
fi
sudo -u "$RUNNER_USER" ./config.sh --unattended --replace \
  --url "https://github.com/$REPO" --token "$token" \
  --name jetson-orin --labels jetson-orin --work _work
./svc.sh install "$RUNNER_USER"
./svc.sh start
./svc.sh status | head -5
