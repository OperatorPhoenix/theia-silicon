#!/usr/bin/env bash
set -euo pipefail

SILICON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASES_DIR="$(cd "${SILICON_DIR}/.." && pwd)"
CORE_SRC="${RELEASES_DIR}/theia/src"
SILICON_SRC="${SILICON_DIR}/src"

if [ -d "${CORE_SRC}" ]; then
  export PYTHONPATH="${CORE_SRC}:${SILICON_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
else
  export PYTHONPATH="${SILICON_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
fi

echo "Launching THEIA Studio with the Digital Silicon spoke..."
exec python3 -B -X utf8 -m theia_dynamics.cli studio "$@"
