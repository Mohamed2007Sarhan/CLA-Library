"""
cla/backends_hf.py
==================
HuggingFace Backend — local models and HuggingFace Hub.

Supports any causal language model or chat model from HuggingFace:
  - Local models (downloaded once, run offline)
  - HuggingFace Hub models (requires internet + optional token)
  - Quantized models (4-bit, 8-bit) via bitsandbytes

Requirements:
    pip install transformers torch accelerate
    pip install bitsandbytes   # for 4-bit/8-bit quantization

Usage
-----
    from cla.backends_hf import HuggingFaceBackend

    # Small local model
    backend = HuggingFaceBackend("microsoft/Phi-3-mini-4k-instruct")

    # Larger model with GPU
    backend = HuggingFaceBackend(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        device="cuda",
        hf_token="hf_...",       # or HUGGINGFACE_TOKEN env var
    )

    # 4-bit quantization (saves GPU memory)
    backend = HuggingFaceBackend(
        "mistralai/Mistral-7B-Instruct-v0.2",
        device="cuda",
        load_in_4bit=True,
    )

    # Local path
    backend = HuggingFaceBackend("/path/to/my/local/model")
"""
from __future__ import annotations

import os
import time
import logging
from typing import Any, Dict, List, Optional

from .backends import LLMBackend, BackendResponse

logger = logging.getLogger("cla.backend.hf")


class HuggingFaceBackend(LLMBackend):
    """
    HuggingFace Transformers backend.

    Works with any AutoModelForCausalLM model from HF Hub or a local path.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID (e.g. "microsoft/Phi-3-mini-4k-instruct")
        or local directory path.
    device : str
        "cpu" | "cuda" | "cuda:0" | "mps" (Apple Silicon)
        Default: auto-detected.
    hf_token : str, optional
        HuggingFace access token for gated models.
        Also reads from HUGGINGFACE_TOKEN env var.
    load_in_4bit : bool
        Load model in 4-bit quantization (requires bitsandbytes, CUDA).
    load_in_8bit : bool
        Load model in 8-bit quantization (requires bitsandbytes, CUDA).
    max_new_tokens : int
        Default maximum tokens to generate.
    chat_template : str, optional
        Override the chat template.  Usually auto-detected from tokenizer.
    dtype : str, optional
        Force dtype: "float16", "bfloat16", "float32".
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        hf_token: Optional[str] = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        max_new_tokens: int = 512,
        chat_template: Optional[str] = None,
        dtype: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.hf_token = hf_token or os.environ.get("HUGGINGFACE_TOKEN", None)
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.max_new_tokens = max_new_tokens
        self.chat_template = chat_template
        self.dtype_str = dtype

        self._tokenizer = None
        self._model = None
        self._pipeline = None
        self._loaded = False

    def _load(self):
        """Lazy load — only import and load on first use."""
        if self._loaded:
            return
        try:
            import torch
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                pipeline,
                BitsAndBytesConfig,
            )
        except ImportError:
            raise ImportError(
                "HuggingFaceBackend requires transformers and torch.\n"
                "Install with: pip install transformers torch accelerate"
            )

        logger.info(f"[HFBackend] Loading model: {self.model_name}")

        # Determine device
        device = self.device
        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = device
        logger.info(f"[HFBackend] Using device: {device}")

        # dtype
        dtype_map = {
            "float16": "float16",
            "bfloat16": "bfloat16",
            "float32": "float32",
        }
        torch_dtype = None
        if self.dtype_str and self.dtype_str in dtype_map:
            import torch
            torch_dtype = getattr(torch, self.dtype_str)
        elif device in ("cuda", "mps") and not self.load_in_4bit and not self.load_in_8bit:
            import torch
            torch_dtype = torch.bfloat16

        # Quantization config
        quant_config = None
        if self.load_in_4bit or self.load_in_8bit:
            try:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=self.load_in_4bit,
                    load_in_8bit=self.load_in_8bit,
                )
            except Exception as e:
                logger.warning(f"[HFBackend] BitsAndBytes not available: {e}")

        # Load tokenizer
        tk_kwargs: Dict[str, Any] = {}
        if self.hf_token:
            tk_kwargs["token"] = self.hf_token
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **tk_kwargs)
        if self.chat_template:
            self._tokenizer.chat_template = self.chat_template

        # Load model
        model_kwargs: Dict[str, Any] = {
            "device_map": "auto" if device == "cuda" else None,
        }
        if self.hf_token:
            model_kwargs["token"] = self.hf_token
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        if torch_dtype and not quant_config:
            model_kwargs["torch_dtype"] = torch_dtype

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **{k: v for k, v in model_kwargs.items() if v is not None},
        )

        if device != "cuda":   # cuda uses device_map="auto"
            self._model = self._model.to(device)

        self._model.eval()

        # Build pipeline for easy chat template handling
        self._pipeline = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            device_map="auto" if device == "cuda" else None,
        )

        self._loaded = True
        logger.info(f"[HFBackend] Model loaded: {self.model_name}")

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse:
        self._load()
        t0 = time.time()

        # Build message list
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        if messages:
            msgs.extend(messages)
        msgs.append({"role": "user", "content": prompt})

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": min(max_tokens, self.max_new_tokens),
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
            "return_full_text": False,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        try:
            # Try chat template approach first (most modern models)
            output = self._pipeline(msgs, **gen_kwargs)
            text = output[0]["generated_text"]
            if isinstance(text, list):
                # Some models return message list
                text = text[-1].get("content", "") if text else ""
        except Exception as e:
            # Fall back to raw prompt approach
            logger.warning(f"[HFBackend] Chat template failed ({e}), using raw prompt")
            raw = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            raw += "\nassistant:"
            import torch
            inputs = self._tokenizer(raw, return_tensors="pt").to(self._device)
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=gen_kwargs["max_new_tokens"],
                    do_sample=gen_kwargs["do_sample"],
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            # Decode only newly generated tokens
            new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
            text = self._tokenizer.decode(new_ids, skip_special_tokens=True)

        tokens = len(self._tokenizer.encode(text)) if text else 0

        return BackendResponse(
            text=text.strip(),
            tokens_used=tokens,
            model=self.model_name,
            latency_ms=(time.time() - t0) * 1000,
        )

    def is_available(self) -> bool:
        try:
            import transformers, torch
            return True
        except ImportError:
            return False

    def unload(self):
        """Free GPU/CPU memory by unloading the model."""
        if self._model is not None:
            try:
                import torch
                del self._model
                del self._tokenizer
                del self._pipeline
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception:
                pass
            self._model = None
            self._tokenizer = None
            self._pipeline = None
            self._loaded = False
            logger.info(f"[HFBackend] Model unloaded: {self.model_name}")
