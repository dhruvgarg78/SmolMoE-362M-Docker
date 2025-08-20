# server/model/inference.py
import os
import logging
import time
from pathlib import Path
import threading
from typing import Optional

import torch
from transformers import AutoTokenizer

from .config import ModelConfig
from .model import DeepSeekMoE

# ---------- Logging (scoped to this module) ----------
logger = logging.getLogger("inference.py")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[inference.py] %(levelname)s: %(message)s"))
    logger.addHandler(_h)

# ---------- Globals (lazy-loaded) ----------
_device: Optional[torch.device] = None
_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[DeepSeekMoE] = None
_config: Optional[ModelConfig] = None
_load_lock = threading.Lock()

# Weights live at /app/app/weights/model.pt inside the container
# (repo: server/app/weights/model.pt ; this file is server/model/inference.py)
_CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "app" / "weights" / "model.pt"
_TOKENIZER_NAME = "HuggingFaceTB/cosmo2-tokenizer"


def _load_once():
    """Lazy, thread-safe, one-time load of tokenizer + model."""
    global _device, _tokenizer, _model, _config

    if _model is not None:
        return

    with _load_lock:
        if _model is not None:
            return

        t0 = time.time()
        logger.debug("Beginning lazy load...")
        torch.set_float32_matmul_precision("high")
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.debug(f"Selected device: {_device}")

        _config = ModelConfig()
        logger.debug(f"ModelConfig: max_seq_length={_config.max_seq_length}")

        # Tokenizer
        logger.debug(f"Loading tokenizer: {_TOKENIZER_NAME}")
        _tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_NAME)
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token = _tokenizer.eos_token
            logger.debug(
                f"Tokenizer pad_token was None; set to eos_token "
                f"(pad_id={_tokenizer.pad_token_id}, eos_id={_tokenizer.eos_token_id})"
            )
        else:
            logger.debug(
                f"Tokenizer ids: pad_id={_tokenizer.pad_token_id}, eos_id={_tokenizer.eos_token_id}"
            )

        # Model
        if not _CHECKPOINT_PATH.exists():
            msg = f"Checkpoint not found: {_CHECKPOINT_PATH}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        logger.debug(f"Instantiating model and loading checkpoint: {_CHECKPOINT_PATH}")
        _model = DeepSeekMoE(_config).to(_device)
        ckpt = torch.load(_CHECKPOINT_PATH, map_location=_device)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            logger.debug("Checkpoint format: {'model_state_dict': ...}")
        elif isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
            logger.debug("Checkpoint format: {'model': ...}")
        else:
            state_dict = ckpt
            logger.debug("Checkpoint format: raw state_dict")

        _model.load_state_dict(state_dict, strict=False)
        _model.eval()
        logger.debug(f"Lazy load complete in {time.time() - t0:.2f}s")

@torch.no_grad()
def generate_text(
    prompt: str,
    temperature: float = 0.8,
    max_new_tokens: int = 50,
) -> str:
    """
    Returns ONLY the continuation text (not the prompt).
    Respects the model's fixed max_seq_length by padding/truncating the context window.
    """
    _load_once()
    assert _model is not None and _tokenizer is not None and _config is not None and _device is not None

    logger.debug(
        f"generate_text called | temp={temperature}, max_new_tokens={max_new_tokens}, "
        f"prompt_len={len(prompt)}"
    )
    # Truncate prompt preview in logs for safety
    preview = prompt if len(prompt) <= 200 else prompt[:200] + " ...[truncated]"
    logger.debug(f"Prompt preview: {preview!r}")

    # --- Tokenize ---
    enc = _tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc.input_ids.to(_device)  # (1, T_prompt)
    T = input_ids.shape[1]
    max_T = _config.max_seq_length
    pad_id = _tokenizer.pad_token_id or _tokenizer.eos_token_id
    logger.debug(f"Tokenised: shape={tuple(input_ids.shape)}, T={T}, max_T={max_T}, pad_id={pad_id}")

    # --- Truncate/pad to fixed context length ---
    if T > max_T:
        input_ids = input_ids[:, -max_T:]
        logger.debug(f"Context truncated to last {max_T} tokens")
        T = max_T
    elif T < max_T:
        pad_len = max_T - T
        pad_block = torch.full((1, pad_len), pad_id, dtype=input_ids.dtype, device=_device)
        input_ids = torch.cat([input_ids, pad_block], dim=1)  # (1, max_T)
        logger.debug(f"Context padded by {pad_len} tokens to fixed length {max_T}")

    # --- Autoregressive sampling with sliding window ---
    new_tokens: list[int] = []
    cur = input_ids  # (1, max_T)

    logger.debug("Starting sampling loop...")
    t_start = time.time()
    for step in range(max_new_tokens):
        logits, _ = _model(cur)                 # (1, max_T, vocab)
        next_logits = logits[:, -1, :]          # (1, vocab)

        if temperature <= 0:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)  # (1,1)
            strategy = "greedy"
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)          # (1,1)
            strategy = "temp-sample"

        token_id = int(next_token.item())
        new_tokens.append(token_id)

        # Optional ultra-verbose token-by-token logging (enable if needed):
        # decoded_piece = _tokenizer.decode([token_id], skip_special_tokens=False)
        # logger.debug(f"step={step} strategy={strategy} token_id={token_id} piece={decoded_piece!r}")

        # Append and maintain fixed window length
        cur = torch.cat([cur, next_token], dim=1)          # (1, max_T+1)
        if cur.shape[1] > max_T:
            cur = cur[:, -max_T:]                          # keep latest max_T

        # Early stop on EOS
        if _tokenizer.eos_token_id is not None and token_id == _tokenizer.eos_token_id:
            logger.debug(f"Encountered EOS at step={step}; stopping early.")
            break

    text = _tokenizer.decode(new_tokens, skip_special_tokens=True)
    dur = time.time() - t_start
    logger.debug(
        f"Sampling done: generated_tokens={len(new_tokens)}, duration={dur:.2f}s, "
        f"avg_tok_per_s={len(new_tokens)/max(dur,1e-6):.2f}"
    )

    # Preview generated text (truncated for log hygiene)
    gen_preview = text if len(text) <= 200 else text[:200] + " ...[truncated]"
    logger.debug(f"Generated text preview: {gen_preview!r}")

    return text
