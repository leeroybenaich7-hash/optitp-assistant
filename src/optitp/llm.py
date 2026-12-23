"""Local open-source instruct LLM (Qwen2.5) used to write the final answer.

The model runs on the laptop (Apple-silicon GPU through PyTorch MPS when
available, otherwise CPU): no API key, no paid service, and the question never
leaves the machine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import torch

from . import config


def best_device() -> str:
    """'mps' on Apple silicon, 'cuda' on NVIDIA, else 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class Generation:
    """Output of one LLM call."""

    text: str
    seconds: float
    prompt_tokens: int
    new_tokens: int


@lru_cache(maxsize=2)
def _load(model_name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    # Greedy decoding: drop the sampling defaults shipped with the model (avoids warnings).
    for attr in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, attr, None)
    return tok, model


class LocalLLM:
    """Thin wrapper around a Hugging Face chat model with greedy decoding."""

    def __init__(self, model_name: str = config.LLM_MODEL, device: str | None = None,
                 max_new_tokens: int = 320) -> None:
        self.model_name = model_name
        self.device = device or best_device()
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int | None = None) -> Generation:
        """Run the chat template on ``messages`` and return the assistant reply."""
        tok, model = _load(self.model_name, self.device)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(self.device)
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,              # deterministic answers (reproducible evaluation)
                repetition_penalty=1.05,
                pad_token_id=tok.eos_token_id,
            )
        seconds = time.perf_counter() - start
        new = out[0, inputs["input_ids"].shape[1]:]
        return Generation(
            text=tok.decode(new, skip_special_tokens=True).strip(),
            seconds=seconds,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            new_tokens=int(new.shape[0]),
        )
