"""
cla/backends.py
===============
LLM Backend abstraction layer.

CRITICAL DESIGN PRINCIPLE:
  The CLA library never hardcodes responses.  Every generated text —
  NLU classification, NLG generation, safety evaluation, intent detection —
  comes from a real language model provided by the user via a backend.

  Users MUST provide a backend.  Without one, the library raises a clear error.

Built-in adapters:
  AnthropicBackend  — Anthropic Messages API (claude-*)
  OpenAIBackend     — OpenAI / any compatible API (Together, Groq, Azure, etc.)
  OllamaBackend     — Local Ollama instance (llama3, mistral, etc.)
  CustomBackend     — Wrap any callable(prompt) -> str

Usage
-----
    from cla.backends import AnthropicBackend
    backend = AnthropicBackend(api_key="sk-ant-...")
    # or use env var ANTHROPIC_API_KEY

    from cla import CLASystem
    system = CLASystem(backend=backend)
"""
from __future__ import annotations

import json
import os
import re
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("cla.backend")


@dataclass
class BackendResponse:
    text: str
    tokens_used: int = 0
    model: str = ""
    latency_ms: float = 0.0
    raw: Any = None


class LLMBackend(ABC):
    """
    Abstract base for all CLA backends.
    Subclass this to connect any language model to the CLA stack.
    """

    @abstractmethod
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse: ...

    def complete_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 512,
        **kwargs,
    ) -> Dict[str, Any]:
        """Request JSON output and parse it robustly."""
        sys = (system or "") + (
            "\n\nCRITICAL: Reply with ONLY valid JSON. "
            "No markdown fences, no preamble, no explanation. Raw JSON only."
        )
        resp = self.complete(prompt=prompt, system=sys, messages=messages,
                              max_tokens=max_tokens, temperature=0.0, **kwargs)
        return _parse_json(resp.text)

    def is_available(self) -> bool:
        try:
            r = self.complete("ping", max_tokens=5)
            return bool(r.text)
        except Exception:
            return False


class NullBackend(LLMBackend):
    """
    Sentinel backend that raises a clear error when called.
    Prevents silent failures when no backend is provided.
    """
    def complete(self, prompt, **kwargs) -> BackendResponse:
        raise RuntimeError(
            "No LLM backend configured.\n"
            "Provide a backend when creating CLASystem:\n\n"
            "  from cla.backends import AnthropicBackend\n"
            "  backend = AnthropicBackend()  # reads ANTHROPIC_API_KEY env var\n"
            "  system = CLASystem(backend=backend)\n\n"
            "Or use OpenAIBackend, OllamaBackend, or CustomBackend."
        )


class AnthropicBackend(LLMBackend):
    """
    Anthropic Messages API backend.

    Requires: pip install anthropic
    Auth:     ANTHROPIC_API_KEY env var  OR  api_key=... parameter

    Usage
    -----
    >>> backend = AnthropicBackend()               # uses ANTHROPIC_API_KEY
    >>> backend = AnthropicBackend(api_key="sk-ant-...")
    >>> backend = AnthropicBackend(model="claude-opus-4-6")
    """
    DEFAULT_MODEL = "claude-haiku-4-5-20251001"

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model
        self._client = None
        self._init()

    def _init(self):
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse:
        t0 = time.time()
        msgs = list(messages or [])
        msgs.append({"role": "user", "content": prompt})
        kw: Dict[str, Any] = dict(model=self.model, max_tokens=max_tokens, messages=msgs)
        if system:
            kw["system"] = system
        if temperature > 0:
            kw["temperature"] = temperature
        resp = self._client.messages.create(**kw)
        text = resp.content[0].text if resp.content else ""
        tokens = resp.usage.input_tokens + resp.usage.output_tokens
        return BackendResponse(text=text, tokens_used=tokens, model=self.model,
                               latency_ms=(time.time() - t0) * 1000, raw=resp)


class OpenAIBackend(LLMBackend):
    """
    OpenAI (or any compatible API) backend.

    Requires: pip install openai

    Compatible with: Together AI, Groq, Fireworks, Azure OpenAI, LM Studio, etc.

    Usage
    -----
    >>> backend = OpenAIBackend()                  # uses OPENAI_API_KEY
    >>> backend = OpenAIBackend(model="gpt-4o-mini")
    >>> # Together AI:
    >>> backend = OpenAIBackend(
    ...     api_key="your-key",
    ...     base_url="https://api.together.xyz/v1",
    ...     model="meta-llama/Llama-3-8b-chat-hf",
    ... )
    """
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini",
                 base_url: Optional[str] = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.base_url = base_url
        self._client = None
        self._init()

    def _init(self):
        try:
            import openai
            kw: Dict[str, Any] = {"api_key": self.api_key}
            if self.base_url:
                kw["base_url"] = self.base_url
            self._client = openai.OpenAI(**kw)
        except ImportError:
            raise ImportError("Install openai: pip install openai")

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse:
        t0 = time.time()
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(messages or [])
        msgs.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=self.model, messages=msgs,
            max_tokens=max_tokens, temperature=temperature,
        )
        text = resp.choices[0].message.content or ""
        tokens = resp.usage.total_tokens if resp.usage else 0
        return BackendResponse(text=text, tokens_used=tokens, model=self.model,
                               latency_ms=(time.time() - t0) * 1000, raw=resp)


class OllamaBackend(LLMBackend):
    """
    Local Ollama backend — no extra packages needed (uses stdlib urllib).

    Usage
    -----
    >>> backend = OllamaBackend(model="llama3.2")
    >>> backend = OllamaBackend(model="mistral", host="http://192.168.1.10:11434")
    """
    def __init__(self, model: str = "llama3.2", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse:
        import urllib.request
        t0 = time.time()
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(messages or [])
        msgs.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": self.model, "messages": msgs, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            text = data.get("message", {}).get("content", "")
            tokens = data.get("eval_count", 0) + data.get("prompt_eval_count", 0)
        except Exception as e:
            raise RuntimeError(
                f"Ollama error: {e}\n"
                f"Ensure Ollama is running at {self.host} with model '{self.model}' pulled.\n"
                f"  ollama pull {self.model}"
            )
        return BackendResponse(text=text, tokens_used=tokens, model=self.model,
                               latency_ms=(time.time() - t0) * 1000)


class CustomBackend(LLMBackend):
    """
    Wrap any callable as a CLA backend.

    The callable receives (prompt: str, **kwargs) and must return a string.

    Usage
    -----
    >>> def my_model(prompt, **kw): return f"Echo: {prompt}"
    >>> backend = CustomBackend(my_model, model_name="echo-v1")
    """
    def __init__(self, fn: Callable[..., str], model_name: str = "custom"):
        self._fn = fn
        self.model = model_name

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs,
    ) -> BackendResponse:
        t0 = time.time()
        full = (f"[SYSTEM]\n{system}\n\n" if system else "") + prompt
        text = str(self._fn(full, max_tokens=max_tokens, temperature=temperature, **kwargs))
        return BackendResponse(text=text, model=self.model,
                               latency_ms=(time.time() - t0) * 1000)


def _parse_json(text: str) -> Dict[str, Any]:
    """Robustly parse JSON from a model response."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    logger.warning(f"JSON parse failed, raw: {text[:200]}")
    return {"_raw": text, "_parse_error": True}
