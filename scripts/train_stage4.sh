#!/usr/bin/env bash
# Train Stage 4: Joint Fine-Tuning
# End-to-end fine-tuning of all experts.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
CONFIG="${PROJECT_ROOT}/configs/stage4_joint.yaml"

echo "=========================================="
echo "UniUGP Stage 4: Joint Fine-Tuning"
echo "=========================================="
echo "Config: ${CONFIG}"
echo "Project root: ${PROJECT_ROOT}"
echo ""

cd "$PROJECT_ROOT"

python -m training.trainer \
    --config "$CONFIG" \
    --stage joint \
    --data "${PROJECT_ROOT}/data/samples/unified_train_samples.jsonl" \
    --output_dir "${PROJECT_ROOT}/outputs/stage4_joint" \
    --checkpoint "${PROJECT_ROOT}/outputs/stage3_cot/best.pt" \
    ${@}

echo ""
echo "Stage 4 training complete."
echo "Results saved to: ${PROJECT_ROOT}/outputs/stage4_joint"
