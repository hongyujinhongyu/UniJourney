#!/usr/bin/env bash
# Train Stage 2: Planning + Generation
# Train trajectory prediction and future frame generation jointly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="${PROJECT_ROOT}/configs/stage2_planning.yaml"

echo "=========================================="
echo "UniUGP Stage 2: Planning + Generation"
echo "=========================================="
echo "Config: ${CONFIG}"
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

python -m training.trainer \
    --config "$CONFIG" \
    --stage planning_generation \
    --data "${PROJECT_ROOT}/data/samples/unified_train_samples.jsonl" \
    --output_dir "${PROJECT_ROOT}/outputs/stage2_planning" \
    ${@}

echo ""
echo "Stage 2 training complete."
echo "Results saved to: ${PROJECT_ROOT}/outputs/stage2_planning"
