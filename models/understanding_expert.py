"""
Understanding Expert for UniUGP.

Wraps a Vision-Language Model (VLM) for scene understanding, captioning,
and reasoning tasks.  When the pre-trained model (Qwen2-VL) is not available,
a lightweight fallback Transformer is used so that the module always works on
CPU without any external model downloads.

The expert supports:
    - Language modelling loss computation (``forward`` with ``labels``).
    - Text generation (``generate``).
    - Optional LoRA fine-tuning when the full VLM is loaded.
"""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fallback model: a small Transformer-based LM that works without any downloads
# ---------------------------------------------------------------------------

class _FallbackVisionProjector(nn.Module):
    """Projects CNN vision features into the language model embedding space."""

    def __init__(self, vision_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Project vision features.

        Args:
            vision_features: shape ``[B, vision_dim]`` or ``[B, S, vision_dim]``.

        Returns:
            Projected features, shape ``[B, embed_dim]`` or ``[B, S, embed_dim]``.
        """
        return self.projector(vision_features)


class _FallbackLM(nn.Module):
    """Lightweight Transformer language model fallback.

    Architecture::

        Token embedding (vocab_size, embed_dim)
          + Positional embedding (max_seq_len, embed_dim)
          + Optional vision projection (vision_dim -> embed_dim)
          -> N x TransformerEncoderLayer
          -> Linear LM head (embed_dim -> vocab_size)

    Args:
        vocab_size: Vocabulary size for the token embedding.
        embed_dim: Transformer hidden dimension.
        n_layers: Number of Transformer encoder layers.
        n_heads: Number of attention heads.
        max_seq_len: Maximum sequence length for positional encoding.
        vision_dim: Dimensionality of vision features (0 = no vision input).
        padding_idx: Index of the padding token (for embedding).
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        embed_dim: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        max_seq_len: int = 2048,
        vision_dim: int = 0,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

        # Token + positional embeddings
        self.token_embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=padding_idx
        )
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, max_seq_len, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # Vision projection (optional)
        self.has_vision = vision_dim > 0
        if self.has_vision:
            self.vision_projector = _FallbackVisionProjector(vision_dim, embed_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

        # LM head
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying between embedding and LM head
        self.lm_head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        if self.token_embedding.padding_idx is not None:
            with torch.no_grad():
                self.token_embedding.weight[
                    self.token_embedding.padding_idx
                ].fill_(0)

    def _get_src_mask(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Convert a padding attention mask to the format expected by the Transformer.

        Args:
            attention_mask: Binary mask, shape ``[B, S]`` where 1 = attend, 0 = pad.

        Returns:
            Float mask, shape ``[B, S]`` with 0.0 for positions to attend to
            and ``-inf`` for padded positions.  Returns ``None`` when all tokens
            are attended to (avoids MPS compatibility issues).
        """
        # If all tokens are attended, skip the mask (avoids MPS nested tensor issues)
        if attention_mask is not None and attention_mask.all():
            return None
        if attention_mask is None:
            return None
        # [B, S] -> [B, 1, S] for broadcasting over query dim
        mask = attention_mask.unsqueeze(1)
        # Convert 0/1 to 0.0/-inf
        mask = mask.float().masked_fill(mask == 0, float("-inf"))
        return mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vision_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            input_ids: Token IDs, shape ``[B, S]``.
            attention_mask: Attention mask, shape ``[B, S]``.
            vision_features: Optional vision features,
                             shape ``[B, vision_dim]``.
            labels: Optional target token IDs for language modelling loss,
                    shape ``[B, S]``.  ``-100`` is ignored.

        Returns:
            Dict with ``'logits'`` (``[B, S, vocab_size]``) and optionally
            ``'loss'`` (scalar) when *labels* is provided.
        """
        B, S = input_ids.shape

        # Token embeddings: [B, S] -> [B, S, embed_dim]
        h = self.token_embedding(input_ids)

        # Add positional encoding
        h = h + self.pos_embedding[:, :S, :]

        # Prepend vision features as an extra token
        if self.has_vision and vision_features is not None:
            # Project vision: [B, vision_dim] -> [B, 1, embed_dim]
            vision_emb = self.vision_projector(vision_features).unsqueeze(1)
            h = torch.cat([vision_emb, h], dim=1)  # [B, 1+S, embed_dim]

            # Extend attention mask
            if attention_mask is not None:
                # Prepend a 1 for the vision token
                vision_mask = torch.ones(
                    B, 1, device=attention_mask.device, dtype=attention_mask.dtype
                )
                attention_mask = torch.cat([vision_mask, attention_mask], dim=1)
            S = S + 1  # Updated sequence length

        # Create src key padding mask
        if attention_mask is not None:
            src_key_padding_mask = self._get_src_mask(attention_mask)
        else:
            src_key_padding_mask = None

        # Transformer: [B, S, embed_dim] -> [B, S, embed_dim]
        h = self.transformer(h, src_key_padding_mask=src_key_padding_mask)

        # LM head: [B, S, embed_dim] -> [B, S, vocab_size]
        logits = self.lm_head(h)

        output: Dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            # If we prepended a vision token, we need to shift labels
            if self.has_vision and vision_features is not None:
                # Pad labels on the left with -100 for the vision token
                pad_labels = torch.full(
                    (B, 1), -100, device=labels.device, dtype=labels.dtype
                )
                shifted_labels = torch.cat([pad_labels, labels], dim=1)
            else:
                shifted_labels = labels

            # Compute cross-entropy loss
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                shifted_labels.reshape(-1),
                ignore_index=-100,
            )
            output["loss"] = loss

        return output

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        vision_features: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> str:
        """Auto-regressively generate text tokens.

        Uses a simple greedy / top-k sampling strategy.

        Args:
            input_ids: Prompt token IDs, shape ``[B, S]``.
            attention_mask: Attention mask, shape ``[B, S]``.
            vision_features: Optional vision features,
                             shape ``[B, vision_dim]``.
            max_new_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature (1.0 = no scaling).
            top_k: Keep only the top-k logits for sampling.

        Returns:
            Generated text string (first batch item).
        """
        self.eval()
        B = input_ids.shape[0]
        cur_ids = input_ids.clone()
        cur_mask = attention_mask.clone() if attention_mask is not None else torch.ones_like(cur_ids)

        for _ in range(max_new_tokens):
            # Forward pass
            out = self.forward(
                input_ids=cur_ids,
                attention_mask=cur_mask,
                vision_features=vision_features,
            )
            next_logits = out["logits"][:, -1, :]  # [B, vocab_size]

            # Temperature scaling
            next_logits = next_logits / temperature

            # Top-k filtering
            if top_k > 0:
                indices_to_remove = next_logits < torch.topk(next_logits, top_k)[0][..., -1, None]
                next_logits[indices_to_remove] = float("-inf")

            # Sample
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]

            # Append to sequence
            cur_ids = torch.cat([cur_ids, next_token], dim=1)
            if cur_mask is not None:
                cur_mask = torch.cat(
                    [cur_mask, torch.ones(B, 1, device=cur_mask.device, dtype=cur_mask.dtype)],
                    dim=1,
                )

            # Stop on EOS (token 2 is a common EOS)
            if (next_token == 2).all():
                break

        # Decode: return token IDs as a space-joined string (simple fallback)
        # In production, use the model's tokenizer.
        tokens = cur_ids[0].tolist()
        # Filter out special tokens (0=pad, 1=bos, 2=eos) and convert to string
        token_strs = [str(t) for t in tokens if t not in (0, 1, 2)]
        return " ".join(token_strs)


# ---------------------------------------------------------------------------
# Understanding Expert
# ---------------------------------------------------------------------------

class UnderstandingExpert(nn.Module):
    """Understanding expert wrapping a VLM for scene understanding.

    Attempts to load ``Qwen2VLForConditionalGeneration`` with optional LoRA
    fine-tuning.  If the model is not available (e.g. not downloaded, or on a
    CPU-only machine), a lightweight fallback Transformer LM is used instead.

    Args:
        model_name: HuggingFace model identifier (e.g. ``"Qwen/Qwen2-VL-7B"``).
        projector_dim: Dimensionality for the vision-language projector when
                      using the fallback model.
        lora_rank: LoRA rank (only used when the full VLM is loaded).
        lora_alpha: LoRA alpha scaling factor.
        vocab_size: Vocabulary size for the fallback model.
        fallback_embed_dim: Embedding dimension for the fallback model.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
        projector_dim: int = 2048,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        vocab_size: int = 32000,
        fallback_embed_dim: int = 512,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.projector_dim = projector_dim
        self.using_fallback = False

        # Attempt to load the full VLM
        self.vlm = None
        self.tokenizer = None
        self._try_load_vlm(model_name, lora_rank, lora_alpha)

        # If VLM is not available, use fallback
        if self.vlm is None:
            self.using_fallback = True
            logger.info(
                "Qwen2-VL model not available. Using fallback Transformer LM."
            )
            self.vlm = _FallbackLM(
                vocab_size=vocab_size,
                embed_dim=fallback_embed_dim,
                n_layers=4,
                n_heads=8,
                max_seq_len=2048,
                vision_dim=projector_dim,
            )

    def _try_load_vlm(
        self,
        model_name: str,
        lora_rank: int,
        lora_alpha: int,
    ) -> None:
        """Try to load the pre-trained VLM with LoRA.

        Silently catches any exception and sets ``self.vlm = None`` so that the
        fallback model is used instead.
        """
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True, local_files_only=True,
            )
            self.vlm = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                local_files_only=True,
            )

            # Apply LoRA if peft is available
            try:
                from peft import LoraConfig, get_peft_model

                lora_config = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    target_modules=["q_proj", "v_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                self.vlm = get_peft_model(self.vlm, lora_config)
                logger.info("LoRA applied to Qwen2-VL model.")
            except ImportError:
                logger.info("peft not available; using full fine-tuning.")
            except Exception as e:
                logger.warning(f"Failed to apply LoRA: {e}")

            logger.info(f"Loaded VLM: {model_name}")

        except Exception as e:
            logger.info(f"Could not load VLM '{model_name}': {e}")
            self.vlm = None
            self.tokenizer = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for language modelling.

        Args:
            input_ids: Token IDs, shape ``[B, S]``.
            attention_mask: Attention mask, shape ``[B, S]``.
            pixel_values: Vision features (pre-extracted by SharedVisionEncoder),
                          shape ``[B, projector_dim]``.  When using the full VLM,
                          these are passed through as-is (the VLM has its own
                          vision tower).  For the fallback model, they are
                          directly consumed.
            labels: Optional target token IDs, shape ``[B, S]``.
                    ``-100`` is ignored in loss computation.

        Returns:
            Dict with ``'logits'`` (``[B, S, vocab_size]``) and optionally
            ``'loss'`` (scalar).
        """
        if self.using_fallback:
            # Fallback model: pixel_values are already extracted features
            return self.vlm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                vision_features=pixel_values,
                labels=labels,
            )

        # Full VLM path
        outputs = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            labels=labels,
        )

        result: Dict[str, torch.Tensor] = {"logits": outputs.logits}
        if labels is not None and outputs.loss is not None:
            result["loss"] = outputs.loss
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
    ) -> str:
        """Generate text given input tokens and optional vision features.

        Args:
            input_ids: Prompt token IDs, shape ``[B, S]``.
            attention_mask: Attention mask, shape ``[B, S]``.
            pixel_values: Vision features or raw pixel values,
                          shape depends on model type.
            max_new_tokens: Maximum number of new tokens to generate.

        Returns:
            Generated text string (first batch item).
        """
        if self.using_fallback:
            return self.vlm.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                vision_features=pixel_values,
                max_new_tokens=max_new_tokens,
            )

        # Full VLM generation
        generated_ids = self.vlm.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            max_new_tokens=max_new_tokens,
        )

        if self.tokenizer is not None:
            decoded = self.tokenizer.decode(
                generated_ids[0], skip_special_tokens=True
            )
            return decoded

        # Fallback if tokenizer is somehow None
        return " ".join(str(t) for t in generated_ids[0].tolist())
