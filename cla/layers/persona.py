"""
cla/layers/persona.py
=====================
Persona Layer (Chapter 9 — Supporting Layers)

Late-binding stylistic transformation applied AFTER all other layers.
Never modifies factual content; only applies tone/style changes.
"""
from __future__ import annotations
import re, logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("cla.persona")


@dataclass
class PersonaConfig:
    persona_id: str
    name: str
    description: str = ""
    tone: str = "neutral"           # formal | casual | friendly | technical | neutral
    prefix: str = ""
    suffix: str = ""
    max_response_length: Optional[int] = None
    custom_transforms: List[Callable[[str], str]] = field(default_factory=list)
    style_instructions: str = ""    # passed to NLG system prompt


PERSONA_REGISTRY: Dict[str, PersonaConfig] = {
    "default"  : PersonaConfig("default", "CLA Assistant", tone="neutral"),
    "formal"   : PersonaConfig("formal", "Professional Assistant",
                               tone="formal", prefix="Thank you for your inquiry. "),
    "friendly" : PersonaConfig("friendly", "Friendly Assistant", tone="friendly"),
    "technical": PersonaConfig("technical", "Technical Expert", tone="technical"),
}


class PersonaLayer:
    """
    Late-binding persona transformation.

    Usage
    -----
    >>> pl = PersonaLayer()
    >>> pl.load_persona("formal")
    >>> output = pl.apply("Here is the information you requested.")
    >>> print(output)
    """

    def __init__(self, persona_id: str = "default"):
        self._registry = dict(PERSONA_REGISTRY)
        self._active_id = persona_id

    @property
    def active_persona(self) -> PersonaConfig:
        return self._registry.get(self._active_id, PERSONA_REGISTRY["default"])

    def load_persona(self, persona_id: str):
        if persona_id not in self._registry:
            raise KeyError(f"Persona '{persona_id}' not registered.")
        self._active_id = persona_id

    def register_persona(self, config: PersonaConfig):
        self._registry[config.persona_id] = config

    def style_instructions(self) -> str:
        return self.active_persona.style_instructions

    def apply(self, text: str) -> str:
        p = self.active_persona
        result = text
        if p.prefix and not result.startswith(p.prefix):
            result = p.prefix + result
        if p.suffix and not result.endswith(p.suffix):
            result = result + p.suffix
        if p.tone == "formal":
            result = self._formalise(result)
        elif p.tone == "friendly":
            result = self._friendlify(result)
        if p.max_response_length and len(result) > p.max_response_length:
            result = result[:p.max_response_length] + "..."
        for fn in p.custom_transforms:
            try:
                result = fn(result)
            except Exception as e:
                logger.warning(f"[Persona] Transform error: {e}")
        return result

    def _formalise(self, text: str) -> str:
        contractions = {
            r"\bdon't\b": "do not", r"\bcan't\b": "cannot",
            r"\bwon't\b": "will not", r"\bisn't\b": "is not",
            r"\baren't\b": "are not", r"\bI'm\b": "I am",
            r"\bIt's\b": "It is", r"\bthey're\b": "they are",
            r"\bwe're\b": "we are", r"\bI've\b": "I have",
        }
        for p, r in contractions.items():
            text = re.sub(p, r, text, flags=re.IGNORECASE)
        return text

    def _friendlify(self, text: str) -> str:
        starters = ["Sure!", "Great question!", "Of course!", "Happy to help!"]
        if not any(text.startswith(s) for s in starters):
            text = "Sure! " + text
        return text
