#!/usr/bin/env bash
# chain.sh WAIT_PATTERN -- launch.py args...
# Wait until no process matches WAIT_PATTERN (a pgrep -f regex; write it with a
# bracket, e.g. "[q]ueue tr_qj", so this script does not match itself), then
# start a launch.py queue. Lets a full-length queue start when quick runs end.
set -u
pat="$1"; shift
cd "$(dirname "$0")/../.."
PY="${ARCH_SUITE_PY:-$HOME/.pyenv/shims/python}"
while pgrep -f "$pat" > /dev/null; do sleep 20; done
exec "$PY" -u scripts/arch_suite/launch.py "$@"
