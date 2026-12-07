#!/usr/bin/env bash
# Runs the synthetic tests; needs only numpy and pytest.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=src python3 -m pytest -q tests
