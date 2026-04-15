#!/usr/bin/env bash
# Train Stage 1: Understanding Tasks
# Fine-tune the understanding expert (VLM) on scene understanding QA.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="${PROJECT_ROOT}/configs/stage1_understanding.yaml"

echo "=========================================="
echo "UniUGP Stage 1: Understanding Training"
echo "=========================================="
echo "Config: ${CONFIG}"
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

python -m training.trainer \
    --config "$CONFIG" \
    --stage understanding \
    --data "${PROJECT_ROOT}/data/samples/unified_train_samples.jsonl" \
    --output_dir "${PROJECT_ROOT}/outputs/stage1_understanding" \
    ${@}

echo ""
echo "Stage 1 training complete."
echo "Results saved to: ${PROJECT_ROOT}/outputs/stage1_understanding"
