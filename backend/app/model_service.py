"""
LocalModelService: loads and runs a custom domain LLM trained with domain-llm-core.

Expected environment variables
-------------------------------
MODEL_CHECKPOINT_PATH  – path to the .pt checkpoint file
TOKENIZER_PATH         – path to tokenizer.json (HuggingFace tokenizers format)
MODEL_CONFIG_PATH      – path to a YAML file describing the model architecture

The service degrades gracefully: if any file is missing it raises a clear
RuntimeError at load time so the FastAPI startup failure is easy to diagnose.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment variable resolution
# ---------------------------------------------------------------------------
_CHECKPOINT_PATH = os.getenv("MODEL_CHECKPOINT_PATH", "")
_TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", "")
_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "")


# ---------------------------------------------------------------------------
# Minimal transformer model (compatible with domain-llm-core architecture)
# ---------------------------------------------------------------------------

class _MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        # causal mask
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        attn = attn.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)


class _FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = _FeedForward(d_model, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class _DomainLLM(nn.Module):
    """Generic causal language model matching the domain-llm-core architecture."""

    def __init__(self, config: dict):
        super().__init__()
        vocab_size: int = config["vocab_size"]
        d_model: int = config["d_model"]
        n_layers: int = config["n_layers"]
        n_heads: int = config["n_heads"]
        ffn_dim: int = config.get("ffn_dim", 4 * d_model)
        max_seq_len: int = config.get("max_seq_len", 1024)
        dropout: float = config.get("dropout", 0.0)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        positions = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# ---------------------------------------------------------------------------
# LocalModelService
# ---------------------------------------------------------------------------

class LocalModelService:
    """
    Loads a domain-llm-core checkpoint and provides a ``generate`` method.

    Construction is lazy; call ``load()`` explicitly (or it is called
    automatically on first use inside ``generate``).
    """

    def __init__(
        self,
        checkpoint_path: str = _CHECKPOINT_PATH,
        tokenizer_path: str = _TOKENIZER_PATH,
        config_path: str = _CONFIG_PATH,
    ):
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path
        self.config_path = config_path

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[_DomainLLM] = None
        self._tokenizer = None  # tokenizers.Tokenizer
        self._config: dict = {}
        self._loaded = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load tokenizer, model config, and checkpoint weights."""
        self._validate_paths()
        self._load_tokenizer()
        self._load_config()
        self._load_model()
        self._loaded = True
        logger.info("LocalModelService ready on %s", self.device)

    def _validate_paths(self) -> None:
        missing = []
        if not self.checkpoint_path:
            missing.append("MODEL_CHECKPOINT_PATH (not set)")
        elif not Path(self.checkpoint_path).exists():
            missing.append(f"MODEL_CHECKPOINT_PATH={self.checkpoint_path!r} (file not found)")

        if not self.tokenizer_path:
            missing.append("TOKENIZER_PATH (not set)")
        elif not Path(self.tokenizer_path).exists():
            missing.append(f"TOKENIZER_PATH={self.tokenizer_path!r} (file not found)")

        if not self.config_path:
            missing.append("MODEL_CONFIG_PATH (not set)")
        elif not Path(self.config_path).exists():
            missing.append(f"MODEL_CONFIG_PATH={self.config_path!r} (file not found)")

        if missing:
            raise RuntimeError(
                "Cannot load model – missing or misconfigured paths:\n  "
                + "\n  ".join(missing)
                + "\n\nSet the environment variables MODEL_CHECKPOINT_PATH, "
                  "TOKENIZER_PATH, and MODEL_CONFIG_PATH before starting the server."
            )

    def _load_tokenizer(self) -> None:
        try:
            from tokenizers import Tokenizer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'tokenizers' package is required. "
                "Install it with: pip install tokenizers"
            ) from exc
        self._tokenizer = Tokenizer.from_file(self.tokenizer_path)
        logger.info("Tokenizer loaded from %s", self.tokenizer_path)

    def _load_config(self) -> None:
        with open(self.config_path, "r", encoding="utf-8") as f:
            self._config = yaml.safe_load(f)
        logger.info("Model config loaded: %s", self._config)

    def _load_model(self) -> None:
        self._model = _DomainLLM(self._config).to(self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        # Support raw state_dict or wrapped {"model": state_dict, ...}
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        self._model.load_state_dict(state_dict, strict=True)
        self._model.eval()
        logger.info(
            "Checkpoint loaded from %s (%s parameters)",
            self.checkpoint_path,
            sum(p.numel() for p in self._model.parameters()),
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> str:
        """
        Generate a continuation for *prompt*.

        Parameters
        ----------
        prompt:
            The full text prompt (system + context + history + user message).
        max_new_tokens:
            Maximum number of tokens to generate.
        temperature:
            Sampling temperature. Lower is more deterministic.
        top_k:
            Consider only the top-k most probable next tokens.
        """
        if not self._loaded:
            self.load()

        assert self._model is not None
        assert self._tokenizer is not None

        encoding = self._tokenizer.encode(prompt)
        input_ids = torch.tensor([encoding.ids], dtype=torch.long, device=self.device)
        max_seq_len: int = self._config.get("max_seq_len", 1024)

        generated_ids: List[int] = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Truncate to model's context window
                context = input_ids[:, -max_seq_len:]
                logits = self._model(context)  # (1, T, vocab)
                next_token_logits = logits[0, -1, :]  # (vocab,)

                # Apply temperature
                if temperature > 0:
                    next_token_logits = next_token_logits / temperature

                # Top-k filtering
                if top_k > 0:
                    top_values, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    threshold = top_values[-1]
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < threshold, float("-inf")
                    )

                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                generated_ids.append(next_token.item())
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=-1)

                # Stop at EOS if the tokenizer exposes one.
                # HuggingFace tokenizers can surface special token ids via
                # token_to_id() or as a top-level attribute.
                eos_id: Optional[int] = None
                if hasattr(self._tokenizer, "token_to_id"):
                    eos_id = self._tokenizer.token_to_id("[EOS]") or \
                             self._tokenizer.token_to_id("</s>") or \
                             self._tokenizer.token_to_id("<eos>")
                if eos_id is None:
                    eos_id = getattr(self._tokenizer, "eos_id", None)
                if eos_id is not None and next_token.item() == eos_id:
                    break

        return self._tokenizer.decode(generated_ids)

    # ------------------------------------------------------------------
    # Availability check (used by /chat to return a helpful error)
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return self._loaded
