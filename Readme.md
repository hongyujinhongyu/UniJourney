# Unifying Understanding, Generation, and Planning for End-to-end Autonomous Driving

end-to-end autonomous driving framework with three hybrid experts: **Understanding**, **Planning**, and **Generation**.

## Architecture Overview

```
                    Input Image
                        │
                        v
              ┌──────────────────┐
              │  Shared Vision    │
              │  Encoder (CNN)    │
              └────────┬─────────┘
                       │
           ┌───────────┼───────────┐
           │           │           │
           v           v           v
    ┌──────────┐ ┌──────────┐ ┌──────────────┐
    │Understanding│ │ Planning │ │  Generation  │
    │  Expert    │ │  Expert  │ │   Expert     │
    │  (VLM)    │ │(MoT+FM)  │ │(Cascaded VAE)│
    └──────────┘ └──────────┘ └──────────────┘
    Scene QA     Trajectory    Future Video
    CoT Reason  Prediction    Generation
```

### Three Experts

| Expert | Method | Input | Output |
|--------|--------|-------|--------|
| **Understanding** | Qwen2-VL-2B-Instruct (VLM) with LoRA | Image + text prompt | Text response (scene QA, CoT reasoning) |
| **Planning** | Mixture-of-Tokens (MoT) + OT Flow Matching | Image + past waypoints + nav command | Future trajectory [B, horizon, 2] |
| **Generation** | Cascaded VAE (Spatial CNN + Temporal Transformer) | Image + past video frames | Future video frames [B, n_future, 3, H, W] |

### Four-Stage Training

| Stage | Experts Trained | Tasks | Learning Rate | Epochs |
|-------|----------------|-------|---------------|--------|
| **Stage 1** | Understanding | `small_object`, `accident_prediction`, `accident_relationship` | 1e-5 | 30 |
| **Stage 2** | Planning + Generation | `trajectory_planning` | 1e-4 | 40 |
| **Stage 3** | Understanding (CoT) | `causal_cot` | 5e-6 | 20 |
| **Stage 4** | All (joint) | `instruction_following` | 1e-5 | 10 |

**Freeze policy** during training:

| Stage | Vision Encoder | Understanding | Planning | Generation |
|-------|---------------|---------------|----------|------------|
| 1. Understanding | Frozen | Train | Frozen | Frozen |
| 2. Planning+Gen | Frozen | Frozen | Train | Train |
| 3. CoT | Frozen | Train | Frozen | Frozen |
| 4. Joint | Train | Train | Train | Train |

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/UniUGP.git
cd UniUGP

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "from models import UniUGP; print('OK')"
```

### Dependencies

- Python >= 3.9
- PyTorch >= 2.0
- PIL (Pillow)
- numpy
- transformers (optional, for Qwen2-VL tokenizer)
- peft (optional, for LoRA fine-tuning)
- torchvision (optional, for image transforms — fallback included)
- fastapi + uvicorn (optional, for deployment API)

> **Note**: The code works without downloading any pretrained models. When Qwen2-VL is not available locally, the understanding expert falls back to a lightweight Transformer LM so all code runs on CPU/Mac.

## Quick Start

### Run Tests

```bash
# Run all tests (51 tests)
python tests/test_models.py    # 16 tests - model instantiation + forward pass
python tests/test_data.py      # 10 tests - dataset loading + collation
python tests/test_metrics.py   # 25 tests - metric computation
```

### Run Demo

```bash
# Run interactive demo with sample images
bash scripts/demo.sh

# Or directly:
python inference/demo.py --image data/samples/images/sample_0001.png \
                          --navigation_command go_straight \
                          --question "Describe this driving scene."
```

### Train

```bash
# Train each stage sequentially
bash scripts/train_stage1.sh   # Understanding
bash scripts/train_stage2.sh   # Planning + Generation
bash scripts/train_stage3.sh   # Chain-of-Thought
bash scripts/train_stage4.sh   # Joint fine-tuning

# Or use the trainer directly:
python -m training.trainer \
    --config configs/default.yaml \
    --stage understanding \
    --data data/samples/unified_train_samples.jsonl \
    --output_dir outputs/stage1
```

### Evaluate

```bash
bash scripts/evaluate.sh
```

## Project Structure

```
UniUGP/
├── configs/                    # YAML configuration files
│   ├── default.yaml            # Base config with all hyperparameters
│   ├── stage1_understanding.yaml
│   ├── stage2_planning.yaml
│   ├── stage3_cot.yaml
│   └── stage4_joint.yaml
├── models/                     # Model architecture
│   ├── uniugp.py               # Main UniUGP model (orchestrates all experts)
│   ├── understanding_expert.py # VLM wrapper (Qwen2-VL + fallback LM)
│   ├── planning_expert.py      # MoT + Flow Matching trajectory predictor
│   ├── cascaded_vae.py         # Spatial VAE + Temporal Predictor
│   ├── vision_encoder.py       # Shared CNN backbone
│   ├── flow_matching.py        # OT Conditional Flow Matching
│   ├── mot.py                  # Mixture-of-Tokens encoder
│   ├── projector.py            # MLP feature projector
│   └── tokenizers.py           # Navigation commands, special tokens
├── data/                       # Data pipeline
│   ├── unified_dataset.py      # Unified dataset (JSONL format)
│   ├── collators.py            # Batch collation
│   ├── transforms.py           # Image preprocessing
│   ├── tokenizer_utils.py      # Tokenizer loading (4-level fallback)
│   ├── converters/             # Data format converters
│   │   ├── nuscenes_converter.py
│   │   └── merger.py
│   └── samples/                # Sample data
│       ├── unified_train_samples.jsonl   # 12 training samples (all tasks)
│       ├── understanding_samples.json    # 6 understanding QA samples
│       ├── planning_samples.json         # 2 trajectory planning samples
│       ├── instruction_samples.json      # 2 instruction following samples
│       ├── cot_samples.json              # 2 chain-of-thought samples
│       └── images/                       # Sample images
├── training/                   # Training logic
│   ├── trainer.py              # Main trainer (4-stage orchestration)
│   ├── stage_trainer.py        # Per-stage training loop
│   ├── losses.py               # Loss functions per expert
│   ├── schedulers.py           # Learning rate schedulers
│   ├── callbacks.py            # Checkpoint saving + metric logging
│   └── utils.py                # Seed, device, freeze helpers
├── inference/                  # Inference pipeline
│   ├── pipeline.py             # End-to-end inference
│   ├── postprocessor.py        # Trajectory smoothing + text parsing
│   └── demo.py                 # Interactive CLI demo
├── evaluation/                 # Evaluation harnesses
│   ├── understanding_eval.py   # QA accuracy
│   ├── planning_eval.py        # ADE, FDE, collision rate
│   ├── generation_eval.py      # MSE on future frames
│   ├── cot_eval.py             # CoT keyword accuracy
│   └── metrics/                # Metric implementations
│       ├── l2_distance.py      # ADE / FDE
│       ├── collision_rate.py   # Collision rate
│       └── accuracy.py         # Exact / keyword match
├── deployment/                 # Deployment
│   ├── export.py               # TorchScript / ONNX export
│   └── api.py                  # FastAPI REST API
├── scripts/                    # Shell scripts
│   ├── train_stage{1-4}.sh
│   ├── evaluate.sh
│   └── demo.sh
└── tests/                      # Unit tests (51 total)
    ├── test_models.py          # Model instantiation + forward pass
    ├── test_data.py            # Dataset + collation
    └── test_metrics.py         # Metric computation
```

## Data Format

### Unified Training Format (JSONL)

All training data is stored in a single JSONL file where each line is a JSON object. The `task` field determines which expert processes the sample, and the `stage` field determines which training stage uses it.

#### 1. Understanding Tasks (Stage 1)

**`small_object`** — Detect small long-tailed objects:

```json
{
  "id": "und_small_001",
  "task": "small_object",
  "image": "data/samples/images/scene_001.jpg",
  "question": "Are there small long-tailed objects in the driving video?",
  "answer": "Yes",
  "stage": 1
}
```

**`accident_prediction`** — Predict whether an accident may occur:

```json
{
  "id": "und_acc_pred_001",
  "task": "accident_prediction",
  "image": "data/samples/images/scene_003.jpg",
  "question": "Could a traffic accident occur here?",
  "answer": "Yes",
  "stage": 1
}
```

**`accident_relationship`** — Reason about causal relationships:

```json
{
  "id": "und_acc_rel_001",
  "task": "accident_relationship",
  "image": "data/samples/images/scene_005.jpg",
  "question": "Which of the following describes the current situation? A. A pedestrian suddenly crosses the road, B. A vehicle runs a red light, C. Normal traffic flow, D. Road construction ahead",
  "answer": "A",
  "stage": 1
}
```

#### 2. Trajectory Planning (Stage 2)

**`trajectory_planning`** — Predict future waypoints:

```json
{
  "id": "plan_001",
  "task": "trajectory_planning",
  "image": "data/samples/images/scene_009.jpg",
  "question": "Based on the current driving scene and historical trajectory, predict the future 5-second trajectory of the ego vehicle.",
  "answer": "[[1.5, 0.0], [3.0, 0.0], [4.5, 0.0], ..., [30.0, 0.0]]",
  "navigation_command": "go_straight",
  "past_waypoints": [[-4.0, 0.0], [-3.75, 0.0], ..., [0.0, 0.0]],
  "past_velocity": [[2.0, 0.0], [2.0, 0.0], ..., [2.0, 0.0]],
  "future_trajectory": [[1.5, 0.0], [3.0, 0.0], ..., [30.0, 0.0]],
  "stage": 2
}
```

**Navigation commands**: `go_straight` (0), `turn_left` (1), `turn_right` (2), `stop` (3).

**Trajectory format**: List of `[x, y]` coordinate pairs in meters. Past waypoints represent the ego vehicle's past positions; future trajectory represents ground-truth future positions.

#### 3. Chain-of-Thought Reasoning (Stage 3)

**`causal_cot`** — Multi-step reasoning about driving decisions:

```json
{
  "id": "cot_001",
  "task": "causal_cot",
  "image": "data/samples/images/scene_007.jpg",
  "question": "Provide a chain-of-thought reasoning for the driving decision.",
  "answer": "{\"scene_analysis\": \"The ego vehicle is traveling on a two-lane urban road...\", \"key_object\": \"1. Pedestrian on the right sidewalk...\", \"intention_inference\": \"The pedestrian appears to be waiting...\", \"action_decision\": {\"action\": \"Please slow down...\", \"reason\": \"The ego vehicle is approaching a crosswalk...\"}}",
  "past_waypoints": [[-3.75, 0.0], [-3.5, 0.0], ..., [0.0, 0.0]],
  "future_waypoints": [[1.0, 0.0], [1.8, 0.1], ..., [-3.5, 8.5]],
  "stage": 3
}
```

**CoT output fields**:
- `scene_analysis`: Overall scene description
- `key_object`: Key objects with risk assessment
- `intention_inference`: Predicted intentions of other agents
- `action_decision`: Recommended action with reasoning

#### 4. Instruction Following (Stage 4)

**`instruction_following`** — Follow natural language driving instructions:

```json
{
  "id": "inst_001",
  "task": "instruction_following",
  "image": "data/samples/images/scene_011.jpg",
  "question": "Given the instruction to turn right, predict the future trajectory.",
  "instruction": "Please turn right at the next intersection.",
  "answer": "[[0.25, 0.0], [0.5, -0.1], ..., [-1.3, -8.5]]",
  "navigation_command": "turn_right",
  "past_waypoints": [[-4.0, 0.0], ..., [0.0, 0.0]],
  "future_trajectory": [[0.25, 0.0], ..., [-1.3, -8.5]],
  "stage": 4
}
```

### Data Conversion

To convert nuScenes or other datasets to the unified JSONL format:

```python
from data.converters.nuscenes_converter import NuScenesConverter

converter = NuScenesConverter(
    nuscenes_root="/path/to/nuscenes",
    output_path="data/converted_samples.jsonl",
)
converter.convert()
```

Merge multiple JSONL files:

```python
from data.converters.merger import merge_jsonl_files

merge_jsonl_files(
    input_files=["data/file1.jsonl", "data/file2.jsonl"],
    output_path="data/merged.jsonl",
)
```

## Model Details

### UniUGPConfig

All hyperparameters are in a single dataclass:

```python
from models.uniugp import UniUGPConfig

config = UniUGPConfig(
    vision_out_dim=256,              # Shared vision encoder output dim
    image_size=224,                  # Input image size
    understanding_model_name="Qwen/Qwen2-VL-7B-Instruct",
    understanding_projector_dim=2048,
    planning_d_model=256,            # MoT hidden dim
    planning_horizon=20,             # Future waypoints to predict
    planning_d_cond=256,             # Flow matching condition dim
    generation_latent_channels=64,   # VAE latent channels
    generation_n_future=20,          # Future frames to predict
)
```

### Understanding Expert

- **Primary**: Qwen2-VL-2B-Instruct with LoRA (rank=16, alpha=32)
- **Fallback**: Lightweight 4-layer Transformer (512-dim, 8 heads, 32K vocab)
  - Used automatically when Qwen2-VL is not downloaded locally
  - Supports vision features via a learned projector
  - Implements next-token prediction with cross-entropy loss

### Planning Expert

- **MoT Encoder**: Mixture-of-Tokens with mode embeddings + Transformer
  - Encodes past waypoints, past velocity, and navigation command
  - Mean-pools Transformer output to get a context vector
- **OT Flow Matching**: MLP velocity network with Euler ODE sampling
  - Training: sample `t ~ U(0,1)`, interpolate `x_t = (1-t)*noise + t*target`, predict velocity
  - Inference: 10-step Euler integration from `t=0` (noise) to `t=1` (data)

### Generation Expert

- **Spatial Encoder**: 4-layer CNN (3 → 32 → 64 → 128 → 256 channels) + AdaptiveAvgPool → latent
- **Spatial Decoder**: 4-layer ConvTranspose2d upsampling (32x32 → 512x512) + Tanh
- **Temporal Predictor**: Transformer encoder with learned future query tokens

## Inference

```python
import torch
from PIL import Image
from models.uniugp import UniUGP, UniUGPConfig
from inference.pipeline import UniUGPPipeline

# Load model
pipeline = UniUGPPipeline(
    config=UniUGPConfig(),
    checkpoint_path="outputs/stage4_joint/best.pt",  # optional
    device="auto",
)

# Run inference
image = Image.open("test_image.jpg")
results = pipeline.predict(
    image=image,
    past_waypoints=[[-4.0, 0.0], [-3.5, 0.0], [-3.0, 0.0], [-2.5, 0.0]],
    past_velocity=[[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
    navigation_command="go_straight",
    question="Describe this driving scene.",
)

print("Trajectory shape:", results["trajectory"].shape)  # [20, 2]
print("Text response:", results["text"])
```

### Post-processing

```python
from inference.postprocessor import TrajectorySmoother, TextParser

# Smooth predicted trajectory (moving average)
smoother = TrajectorySmoother(window_size=5)
smoothed = smoother(trajectory)  # [1, 20, 2] -> [1, 20, 2]

# Parse VLM text output
parser = TextParser()
result = parser("Yes, there is a pedestrian crossing the road.")
print(result["is_yes"])      # True
print(result["choice"])      # None
print(result["json_data"])   # None
```

## Evaluation

### Metrics

| Expert | Metric | Description |
|--------|--------|-------------|
| Understanding | Exact Match | Prediction exactly matches ground truth |
| Understanding | Keyword Match | Key terms present in prediction |
| Planning | ADE | Average Displacement Error over all waypoints |
| Planning | FDE | Final Displacement Error (last waypoint only) |
| Planning | Collision Rate | Fraction of trajectories intersecting obstacles |
| Generation | MSE | Mean squared error on future frames |
| CoT | Keyword Accuracy | Key reasoning terms present |

### Running Evaluation

```python
from evaluation.planning_eval import evaluate_planning
from evaluation.understanding_eval import evaluate_understanding

# Evaluate planning
results = evaluate_planning(
    model=model,
    dataloader=planning_loader,
    device="cpu",
)
print(f"ADE: {results['ade']:.4f}, FDE: {results['fde']:.4f}")
print(f"Collision Rate: {results['collision_rate']:.4f}")
```

## Deployment

### REST API

```bash
# Start the API server
uvicorn deployment.api:app --host 0.0.0.0 --port 8000
```

```python
import requests

# Upload image and get predictions
with open("test_image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"image": f},
        data={
            "navigation_command": "go_straight",
            "question": "Describe this driving scene.",
        },
    )
    print(response.json())
    # {"trajectory": [[...]], "text": "...", "navigation_command": "go_straight"}
```

### Model Export

```python
from deployment.export import export_torchscript

# Export to TorchScript
export_torchscript(
    model=model,
    sample_inputs={
        "pixel_values": torch.randn(1, 3, 224, 224),
        "past_waypoints": torch.randn(1, 16, 2),
        "past_velocity": torch.randn(1, 16, 2),
        "navigation_command": torch.tensor([0]),
    },
    output_path="uniugp_traced.pt",
)
```

## Device Compatibility

| Device | Status | Notes |
|--------|--------|-------|
| CPU | Supported | Float32, no autocast |
| Apple Silicon (MPS) | Supported | Float32 (bfloat16 not supported on MPS) |
| NVIDIA GPU (CUDA) | Supported | bfloat16 autocast on Ampere+ |

Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if you encounter MPS operator errors.

## Sample Data

The `data/samples/` directory contains 12 training samples covering all task types:

| File | Samples | Tasks |
|------|---------|-------|
| `unified_train_samples.jsonl` | 12 | All (6 understanding + 2 CoT + 2 planning + 2 instruction) |
| `understanding_samples.json` | 6 | `small_object` (2), `accident_prediction` (2), `accident_relationship` (2) |
| `planning_samples.json` | 2 | `trajectory_planning` (2) |
| `instruction_samples.json` | 2 | `instruction_following` (2) |
| `cot_samples.json` | 2 | `causal_cot` (2) |
| `images/` | 2 | Placeholder images (`sample_0001.png`, `sample_0002.png`) |

## Citation

```bibtex
@misc{uniugp2025,
  title={UniUGP: Unifying Understanding, Generation, and Planning For End-to-end Autonomous Driving},
  url={https://seed-uniugp.github.io/},
  year={2025}
}
```

## License

This is a research reproduction project for academic use.
