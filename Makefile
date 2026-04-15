.PHONY: install test train_stage1 train_stage2 train_stage3 train_stage4 evaluate demo clean help

# Default target
help:
	@echo "UniUGP Makefile Targets"
	@echo "======================="
	@echo "  install       - Install package in editable mode with dev dependencies"
	@echo "  test          - Run pytest on the tests directory"
	@echo "  train_stage1  - Train Stage 1: Understanding (small_object, accident_prediction, accident_relationship)"
	@echo "  train_stage2  - Train Stage 2: Planning (trajectory_planning)"
	@echo "  train_stage3  - Train Stage 3: Causal Chain-of-Thought (causal_cot)"
	@echo "  train_stage4  - Train Stage 4: Instruction Following (instruction_following)"
	@echo "  evaluate      - Run evaluation on all tasks"
	@echo "  demo          - Run inference demo"
	@echo "  clean         - Remove generated files, caches, and artifacts"

# Configuration
PYTHON := python
TRAIN_SCRIPT := training/train.py
EVAL_SCRIPT := evaluation/evaluate.py
DEMO_SCRIPT := inference/demo.py
CHECKPOINT_DIR := checkpoints
LOG_DIR := logs

# ---------------------------------------------------------------------------

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest tests/ -v --tb=short --cov=models --cov-report=term-missing

train_stage1:
	$(PYTHON) $(TRAIN_SCRIPT) \
		--config configs/stage1_understanding.yaml \
		--stage 1 \
		--output-dir $(CHECKPOINT_DIR)/stage1 \
		--log-dir $(LOG_DIR)/stage1

train_stage2:
	$(PYTHON) $(TRAIN_SCRIPT) \
		--config configs/stage2_planning.yaml \
		--stage 2 \
		--output-dir $(CHECKPOINT_DIR)/stage2 \
		--log-dir $(LOG_DIR)/stage2 \
		--resume $(CHECKPOINT_DIR)/stage1/best.ckpt

train_stage3:
	$(PYTHON) $(TRAIN_SCRIPT) \
		--config configs/stage3_causal.yaml \
		--stage 3 \
		--output-dir $(CHECKPOINT_DIR)/stage3 \
		--log-dir $(LOG_DIR)/stage3 \
		--resume $(CHECKPOINT_DIR)/stage2/best.ckpt

train_stage4:
	$(PYTHON) $(TRAIN_SCRIPT) \
		--config configs/stage4_instruction.yaml \
		--stage 4 \
		--output-dir $(CHECKPOINT_DIR)/stage4 \
		--log-dir $(LOG_DIR)/stage4 \
		--resume $(CHECKPOINT_DIR)/stage3/best.ckpt

evaluate:
	$(PYTHON) $(EVAL_SCRIPT) \
		--config configs/evaluate.yaml \
		--checkpoint $(CHECKPOINT_DIR)/stage4/best.ckpt \
		--output-dir outputs/evaluation

demo:
	$(PYTHON) $(DEMO_SCRIPT) \
		--config configs/demo.yaml \
		--checkpoint $(CHECKPOINT_DIR)/stage4/best.ckpt

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type f -name "*.egg-info" -delete 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info
	rm -rf $(LOG_DIR)/*
	rm -rf outputs/*
	@echo "Clean complete."
