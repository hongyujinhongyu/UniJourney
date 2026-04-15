#!/usr/bin/env bash
# Train Stage 3: Chain-of-Thought Reasoning
# Train understanding conditioned on planning outputs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="${PROJECT_ROOT}/configs/stage3_cot.yaml"

echo "=========================================="
echo "UniUGP Stage 3: CoT Reasoning"
echo "=========================================="
echo "Config: ${CONFIG}"
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

python -m training.trainer \
    --config "$CONFIG" \
    --stage cot \
    --data "${PROJECT_ROOT}/data/samples/unified_train_samples.jsonl" \
    --output_dir "${PROJECT_ROOT}/outputs/stage3_cot" \
    ${@}

echo ""
echo "Stage 3 training complete."
echo "Results saved to: ${PROJECT_ROOT}/outputs/stage3_cot"
