"""
Unified dataset for UniUGP.

``UniUGPDataset`` loads samples from a single JSONL file and dispatches each
sample to a task-specific processing method based on the ``"task"`` field.

Supported task types:
- ``small_object``, ``accident_prediction``, ``accident_relationship``
  (stage 1 -- understanding)
- ``trajectory_planning`` (stage 2 -- planning)
- ``causal_cot`` (stage 3 -- chain-of-thought)
- ``instruction_following`` (stage 4 -- instruction following)

Missing images are gracefully handled by substituting a random placeholder
tensor ``torch.randn(3, 224, 224)``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from models.tokenizers import NAV_COMMANDS

logger = logging.getLogger(__name__)

# Task categories used for dispatch
_UNDERSTANDING_TASKS = {"small_object", "accident_prediction", "accident_relationship"}
_COT_TASKS = {"causal_cot"}
_PLANNING_TASKS = {"trajectory_planning"}
_INSTRUCTION_TASKS = {"instruction_following"}


class UniUGPDataset(Dataset):
    """Unified JSONL dataset for multi-stage autonomous-driving pre-training.

    Parameters
    ----------
    jsonl_path : str
        Path to the JSONL file.  Each line must be a valid JSON object with at
        least an ``"id"``, ``"task"``, and ``"image"`` field.
    stage : int, optional
        If provided, only samples whose ``"stage"`` field matches this value
        are kept.
    tokenizer : Any, optional
        A Hugging Face tokenizer (or the fallback from
        ``data.tokenizer_utils``).  When ``None`` the dataset returns raw text
        strings instead of tokenised tensors.
    processor : Any, optional
        A Hugging Face image processor (e.g. ``Qwen2VLProcessor``).  Ignored
        when a custom *transform* is supplied.
    max_length : int
        Maximum token length for text fields (default ``2048``).
    transform : callable, optional
        A callable ``fn(PIL.Image) -> torch.Tensor``.  When ``None`` a default
        resize + to-tensor transform is used internally.
    """

    def __init__(
        self,
        jsonl_path: str,
        stage: Optional[int] = None,
        tokenizer: Any = None,
        processor: Any = None,
        max_length: int = 2048,
        transform: Optional[Any] = None,
    ) -> None:
        super().__init__()

        self.jsonl_path = jsonl_path
        self.stage = stage
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_length = max_length
        self.transform = transform

        self.samples: List[Dict[str, Any]] = []
        self._load_jsonl()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_jsonl(self) -> None:
        """Read the JSONL file and (optionally) filter by stage."""
        if not os.path.isfile(self.jsonl_path):
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_path}")

        with open(self.jsonl_path, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed JSON at line %d: %s", line_no, exc)
                    continue

                # Stage filter
                if self.stage is not None:
                    sample_stage = sample.get("stage")
                    if sample_stage is None:
                        continue
                    if int(sample_stage) != int(self.stage):
                        continue

                self.samples.append(sample)

        logger.info(
            "Loaded %d samples from '%s' (stage=%s).",
            len(self.samples), self.jsonl_path, self.stage,
        )

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        task = sample.get("task", "")

        if task in _UNDERSTANDING_TASKS:
            return self._process_understanding(sample)
        elif task in _COT_TASKS:
            return self._process_cot(sample)
        elif task in _PLANNING_TASKS:
            return self._process_planning(sample)
        elif task in _INSTRUCTION_TASKS:
            return self._process_instruction(sample)
        else:
            logger.warning("Unknown task '%s' for sample '%s'; treating as understanding.", task, sample.get("id"))
            return self._process_understanding(sample)

    # ------------------------------------------------------------------
    # Image loading (shared)
    # ------------------------------------------------------------------

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load an image from disk, falling back to a random placeholder."""
        # Resolve path relative to the project root if needed.
        if not os.path.isabs(image_path):
            # Try relative to the JSONL file's directory first, then cwd.
            base_dir = os.path.dirname(self.jsonl_path)
            candidate = os.path.join(base_dir, image_path)
            if os.path.isfile(candidate):
                image_path = candidate
            else:
                candidate = os.path.abspath(image_path)
                if os.path.isfile(candidate):
                    image_path = candidate

        if os.path.isfile(image_path):
            try:
                pil_img = Image.open(image_path).convert("RGB")
                if self.transform is not None:
                    return self.transform(pil_img)
                # Default transform: simple resize + to-tensor
                from torchvision import transforms
                from torchvision.transforms.functional import InterpolationMode
                default_t = transforms.Compose([
                    transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                ])
                return default_t(pil_img)
            except Exception as exc:
                logger.warning("Failed to load image '%s': %s", image_path, exc)

        # Placeholder
        logger.debug("Image '%s' not found -- using random placeholder.", image_path)
        return torch.randn(3, 224, 224)

    # ------------------------------------------------------------------
    # Text tokenisation helper
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenise *text* using the configured tokenizer.

        If no tokenizer is available, returns a dict with a raw text string.
        """
        if self.tokenizer is None:
            return {"text": text}

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        input_ids = torch.tensor(encoding["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(encoding["attention_mask"], dtype=torch.long)

        result: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        return result

    # ------------------------------------------------------------------
    # Task-specific processors
    # ------------------------------------------------------------------

    def _process_understanding(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process understanding tasks (small_object, accident_prediction,
        accident_relationship).

        JSON fields consumed:
            image, question, answer, task
        """
        pixel_values = self._load_image(sample.get("image", ""))

        out: Dict[str, Any] = {
            "sample_id": sample.get("id", ""),
            "task": sample.get("task", "understanding"),
            "pixel_values": pixel_values,
            "question": sample.get("question", ""),
            "answer": sample.get("answer", ""),
        }

        # Build combined text for tokenisation
        question = sample.get("question", "")
        answer = sample.get("answer", "")
        text = f"Question: {question}\nAnswer: {answer}"

        tokenized = self._tokenize(text)
        out.update(tokenized)

        # Labels: if tokenizer is available, create labels
        if self.tokenizer is not None:
            from data.tokenizer_utils import create_labels, build_chat_messages, apply_chat_template
            messages = build_chat_messages(sample.get("task", ""), question)
            chat_text = apply_chat_template(self.tokenizer, messages)
            # Append the answer to the chat text for label creation
            full_text = chat_text + answer if chat_text else text
            labels = create_labels(self.tokenizer, full_text)
            out["labels"] = torch.tensor(labels, dtype=torch.long)

        return out

    def _process_cot(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process chain-of-thought reasoning tasks.

        JSON fields consumed:
            image, question, answer (JSON string), past_waypoints, future_waypoints
        """
        pixel_values = self._load_image(sample.get("image", ""))

        question = sample.get("question", "")
        answer_str = sample.get("answer", "")
        past_waypoints = sample.get("past_waypoints", [])
        future_waypoints = sample.get("future_waypoints", [])

        out: Dict[str, Any] = {
            "sample_id": sample.get("id", ""),
            "task": sample.get("task", "causal_cot"),
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer_str,
        }

        # Waypoints -> tensors
        out["past_waypoints"] = torch.tensor(past_waypoints, dtype=torch.float32)
        out["future_waypoints"] = torch.tensor(future_waypoints, dtype=torch.float32)

        # Tokenise the question + CoT answer
        text = f"Question: {question}\nReasoning: {answer_str}"
        tokenized = self._tokenize(text)
        out.update(tokenized)

        if self.tokenizer is not None:
            from data.tokenizer_utils import create_labels, build_chat_messages, apply_chat_template
            messages = build_chat_messages("causal_cot", question)
            chat_text = apply_chat_template(self.tokenizer, messages)
            full_text = chat_text + answer_str if chat_text else text
            labels = create_labels(self.tokenizer, full_text)
            out["labels"] = torch.tensor(labels, dtype=torch.long)

        return out

    def _process_planning(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process trajectory planning tasks.

        JSON fields consumed:
            image, question, answer (JSON array string), past_waypoints,
            past_velocity, navigation_command
        """
        pixel_values = self._load_image(sample.get("image", ""))

        question = sample.get("question", "")
        answer_str = sample.get("answer", "")
        past_waypoints = sample.get("past_waypoints", [])
        past_velocity = sample.get("past_velocity", [])
        navigation_command = sample.get("navigation_command", "go_straight")

        # Parse answer (JSON array string -> list of [x, y] pairs)
        try:
            trajectory = json.loads(answer_str) if isinstance(answer_str, str) else answer_str
        except (json.JSONDecodeError, TypeError):
            trajectory = []

        out: Dict[str, Any] = {
            "sample_id": sample.get("id", ""),
            "task": sample.get("task", "trajectory_planning"),
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer_str,
        }

        # Tensors
        out["past_waypoints"] = torch.tensor(past_waypoints, dtype=torch.float32)
        out["past_velocity"] = torch.tensor(past_velocity, dtype=torch.float32)
        out["future_trajectory"] = torch.tensor(trajectory, dtype=torch.float32)

        # Navigation command -> integer index (NAV_COMMANDS is a Dict[str, int])
        nav_cmd = navigation_command if navigation_command in NAV_COMMANDS else "go_straight"
        out["nav_command"] = torch.tensor(NAV_COMMANDS[nav_cmd], dtype=torch.long)

        # Tokenise question (planning experts primarily use structured tensors,
        # but we provide text tokens for VLM components)
        text = f"Question: {question}\nNavigation command: {navigation_command}"
        tokenized = self._tokenize(text)
        out.update(tokenized)

        return out

    def _process_instruction(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process instruction-following tasks.

        JSON fields consumed:
            image, question, answer (JSON array string), instruction,
            past_waypoints, past_velocity, navigation_command
        """
        pixel_values = self._load_image(sample.get("image", ""))

        question = sample.get("question", "")
        answer_str = sample.get("answer", "")
        instruction = sample.get("instruction", "")
        past_waypoints = sample.get("past_waypoints", [])
        past_velocity = sample.get("past_velocity", [])
        navigation_command = sample.get("navigation_command", "go_straight")

        # Parse answer
        try:
            trajectory = json.loads(answer_str) if isinstance(answer_str, str) else answer_str
        except (json.JSONDecodeError, TypeError):
            trajectory = []

        out: Dict[str, Any] = {
            "sample_id": sample.get("id", ""),
            "task": sample.get("task", "instruction_following"),
            "pixel_values": pixel_values,
            "question": question,
            "answer": answer_str,
            "instruction": instruction,
        }

        # Tensors
        out["past_waypoints"] = torch.tensor(past_waypoints, dtype=torch.float32)
        out["past_velocity"] = torch.tensor(past_velocity, dtype=torch.float32)
        out["future_trajectory"] = torch.tensor(trajectory, dtype=torch.float32)

        nav_cmd = navigation_command if navigation_command in NAV_COMMANDS else "go_straight"
        out["nav_command"] = torch.tensor(NAV_COMMANDS[nav_cmd], dtype=torch.long)

        # Tokenise question + instruction
        from data.tokenizer_utils import build_chat_messages, apply_chat_template
        text = f"Question: {question}\nInstruction: {instruction}"
        tokenized = self._tokenize(text)
        out.update(tokenized)

        if self.tokenizer is not None:
            from data.tokenizer_utils import create_labels
            messages = build_chat_messages("instruction_following", question, instruction=instruction)
            chat_text = apply_chat_template(self.tokenizer, messages)
            full_text = chat_text + answer_str if chat_text else text
            labels = create_labels(self.tokenizer, full_text)
            out["labels"] = torch.tensor(labels, dtype=torch.long)

        return out
