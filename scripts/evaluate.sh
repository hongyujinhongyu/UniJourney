#!/usr/bin/env bash
# Run evaluation on a trained UniUGP model.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "UniUGP Evaluation"
echo "=========================================="
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

# Default arguments
CHECKPOINT="${1:-${PROJECT_ROOT}/outputs/stage4_joint/best.pt}"
DATA="${2:-${PROJECT_ROOT}/data/samples/unified_train_samples.jsonl}"
DEVICE="${3:-auto}"

echo "Checkpoint: ${CHECKPOINT}"
echo "Data: ${DATA}"
echo "Device: ${DEVICE}"
echo ""

python -m evaluation.evaluate \
    --checkpoint "$CHECKPOINT" \
    --data "$DATA" \
    --device "$DEVICE" \
    ${@:4}

echo ""
echo "Evaluation complete."
