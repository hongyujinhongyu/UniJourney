#!/usr/bin/env bash
# Run the interactive UniUGP demo.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "UniUGP Interactive Demo"
echo "=========================================="
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

# Default arguments
IMAGE="${1:-${PROJECT_ROOT}/data/samples/images/sample_0001.png}"
CHECKPOINT="${2:-}"
DEVICE="${3:-auto}"

echo "Image: ${IMAGE}"
echo "Device: ${DEVICE}"
echo ""

ARGS=("--image" "$IMAGE" "--device" "$DEVICE")
if [ -n "$CHECKPOINT" ]; then
    ARGS+=("--checkpoint" "$CHECKPOINT")
fi

python -m inference.demo "${ARGS[@]}"

echo ""
echo "Demo complete."
