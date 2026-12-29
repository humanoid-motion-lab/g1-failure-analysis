#!/usr/bin/env bash
# Every expected sub-command must be registered and print --help with exit code 0.
# Keep this list in sync with EXPECTED in tests/test_cli_registration.py.
set -euo pipefail

commands=(
  validate smoke frame-channels review-clips review-validate
  envelope-calibrate envelope-freeze envelope-freeze-merge envelope-confirm
  review-consistency failure-apply l1-reference cause-features failure-relations
  sim-failure-relations graph-features window-similarity failure-type-graphs
  success-graphs
  graph-null-checks
  p1-order-checks
  interaction-checks
  review-replay review-gui
  sim-generate sim-calibrate penalty-normal-recalibrate penalty-failure-check penalty-type-map
)
for command in "${commands[@]}"; do
  uv run --locked python -m g1_failure "$command" --help > /dev/null
done
echo "PASS cli: ${#commands[@]} sub-commands registered"
