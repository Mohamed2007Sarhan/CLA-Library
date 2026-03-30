"""
cla/system.py
=============
CLASystem — The main entry point for the CLA library.

Wires all layers and the Maestro Dispatcher together.
The programmer configures the backend; CLASystem takes care of the rest.

Usage
-----
    from cla import CLASystem
    from cla.backends import AnthropicBackend   # or OpenAI, Ollama, Custom

    backend = AnthropicBackend()                 # reads ANTHROPIC_API_KEY
    system = CLASystem(backend=backend)

    system.add_document("Python Docs", "Python is a high-level language...")
    system.add_fact("creator of Python", "Guido van Rossum")

    response = system.dispatch("Who created Python?")
    print(response.text)
    print(response.trace.summary())
"""
from __future__ import annotations

import json, logging
from typing import Any, Dict, List, Optional

from .backends import LLMBackend, NullBackend
from .types import ResponseObject, SessionContext, SensitivityLevel
from .layers.knowledge import KnowledgeLayer
from .layers.safety import SafetyLayer, HarmTaxonomy
from .layers.policy import PolicyLayer, PolicyRuleSet
from .layers.language import LanguageLayer
from .layers.memory import MemoryLayer
from .layers.persona import PersonaLayer, PersonaConfig
from .maestro.dispatcher import MaestroDispatcher

logger = logging.getLogger("cla.system")


class CLASystem:
    """
    Clean Layer Architecture — full-stack AI system.

    Parameters
    ----------
    backend : LLMBackend
        The language model backend.  All layers share this backend by default.
        Use per-layer backends for fine-grained control (see below).
    safety_backend : LLMBackend, optional
        Separate backend for the Safety Layer (e.g. a faster/cheaper model).
    knowledge_backend : LLMBackend, optional
        Separate backend for knowledge synthesis.
    policy_id : str
        Starting policy rule set ID.  Default: "base-v1.0".
    persona_id : str
        Starting persona ID.  Default: "default".
    log_level : int
        Python logging level.

    Per-layer backend control
    -------------------------
    >>> system = CLASystem(backend=main_backend)
    >>> system.safety.backend  = cheap_backend   # cheaper model for safety checks
    >>> system.knowledge.backend = powerful_backend  # stronger model for synthesis

    Quick start
    -----------
    >>> from cla import CLASystem
    >>> from cla.backends import AnthropicBackend
    >>> system = CLASystem(backend=AnthropicBackend())
    >>> system.add_document("Physics", "Water boils at 100°C at standard pressure.")
    >>> print(system.chat("What temperature does water boil at?"))
    """

    def __init__(
        self,
        backend: Optional[LLMBackend] = None,
        safety_backend: Optional[LLMBackend] = None,
        knowledge_backend: Optional[LLMBackend] = None,
        language_backend: Optional[LLMBackend] = None,
        policy_id: str = "base-v1.0",
        persona_id: str = "default",
        log_level: int = logging.WARNING,
    ):
        logging.basicConfig(level=log_level)

        # If no backend provided, use NullBackend which raises clear errors
        main = backend or NullBackend()

        # Layer instantiation — each gets its own backend reference
        self.knowledge = KnowledgeLayer(backend=knowledge_backend or main)
        self.safety    = SafetyLayer(backend=safety_backend or main)
        self.policy    = PolicyLayer(policy_id=policy_id)
        self.language  = LanguageLayer(backend=language_backend or main)
        self.memory    = MemoryLayer()
        self.persona   = PersonaLayer(persona_id=persona_id)

        self.maestro = MaestroDispatcher(
            knowledge=self.knowledge,
            safety=self.safety,
            policy=self.policy,
            language=self.language,
            memory=self.memory,
            persona=self.persona,
        )

        self._session_ctx = SessionContext(
            deployment_context=policy_id,
            policy_id=policy_id,
            persona_id=persona_id if persona_id != "default" else None,
        )

    # ── Backend management ────────────────────────────────────────

    def set_backend(self, backend: LLMBackend):
        """Replace the backend for all layers at once."""
        self.knowledge.backend = backend
        self.safety.backend    = backend
        self.language.backend  = backend
        self.safety._use_llm   = True
        self.knowledge._use_llm_synthesis = True

    def set_layer_backend(self, layer: str, backend: LLMBackend):
        """
        Set the backend for a specific layer.

        layer: "knowledge" | "safety" | "language"

        Example:
        >>> system.set_layer_backend("safety", cheap_fast_backend)
        >>> system.set_layer_backend("knowledge", powerful_backend)
        """
        targets = {
            "knowledge": self.knowledge,
            "safety": self.safety,
            "language": self.language,
        }
        if layer not in targets:
            raise ValueError(f"Unknown layer '{layer}'. Valid: {list(targets)}")
        obj = targets[layer]
        obj.backend = backend
        if hasattr(obj, "_use_llm"):
            obj._use_llm = not isinstance(backend, NullBackend)
        if hasattr(obj, "_use_llm_synthesis"):
            obj._use_llm_synthesis = not isinstance(backend, NullBackend)

    # ── Main dispatch ─────────────────────────────────────────────

    def dispatch(
        self,
        user_input: str,
        session_ctx: Optional[SessionContext] = None,
    ) -> ResponseObject:
        """
        Send a request through the full CLA layer stack.
        Returns ResponseObject with response text + attached SIT trace.
        """
        ctx = session_ctx or self._session_ctx
        ctx.add_turn("user", user_input)
        response = self.maestro.dispatch(user_input, ctx)
        if not response.is_suppressed:
            ctx.add_turn("assistant", response.text)
        return response

    def chat(self, user_input: str) -> str:
        """Convenience: dispatch and return just the response text."""
        r = self.dispatch(user_input)
        if r.is_suppressed:
            return f"[Suppressed: {r.suppression_reason}]"
        return r.text

    # ── Knowledge management ──────────────────────────────────────

    def add_document(self, title: str, content: str, url: str = "",
                     tags: Optional[List[str]] = None) -> str:
        """Add a document to the KL-2 retrieval corpus. Returns doc_id."""
        return self.knowledge.add_document(title, content, url, tags)

    def add_fact(self, key: str, value: Any, confidence: float = 0.85):
        """Add a fact to the KL-1 parametric store."""
        self.knowledge.add_fact(key, value, confidence)

    def add_triple(self, subject: str, predicate: str, obj: str,
                   confidence: float = 0.9):
        """Add a semantic triple to the KL-3 symbolic store."""
        self.knowledge.add_triple(subject, predicate, obj, confidence)

    # ── Hallucination & knowledge audit ───────────────────────────

    def assess_hallucination_risk(self, queries: List[str]) -> Dict[str, Any]:
        """
        Probe the knowledge layers with queries and return hallucination risk estimates.

        Implements the epistemic confidence framework from Chapter 4.

        Returns
        -------
        dict with keys:
          - queries_evaluated
          - depth_distribution  (KL1 / KL2 / KL3 counts)
          - avg_hallucination_risk
          - knowledge_coverage
          - high_risk_queries
          - details  (per-query breakdown)
        """
        return self.knowledge.assess_model_structure(queries)

    def knowledge_report(self, queries: List[str]) -> str:
        """Return a human-readable knowledge structure report."""
        report = self.assess_hallucination_risk(queries)
        lines = [
            "=== CLA Knowledge Structure Report ===",
            f"Queries evaluated : {report['queries_evaluated']}",
            f"KL-1 (parametric) : {report['depth_distribution']['KL1']}",
            f"KL-2 (retrieval)  : {report['depth_distribution']['KL2']}",
            f"KL-3 (symbolic)   : {report['depth_distribution']['KL3']}",
            f"Knowledge coverage: {report['knowledge_coverage']:.0%}",
            f"Avg hallucin. risk: {report['avg_hallucination_risk']:.0%}",
            "",
        ]
        if report["high_risk_queries"]:
            lines.append("⚠ High-risk queries (hallucination risk > 40%):")
            for q in report["high_risk_queries"]:
                lines.append(
                    f"  [{q['sub_layer']}] risk={q['hallucination_risk']:.0%}  {q['query'][:70]}"
                )
        return "\n".join(lines)

    # ── Policy management ─────────────────────────────────────────

    def use_policy(self, policy_id: str):
        """Hot-swap the active policy (no restart required)."""
        self.policy.load_policy(policy_id)
        self._session_ctx.policy_id = policy_id

    def register_policy(self, prs: PolicyRuleSet):
        """Register a custom PolicyRuleSet."""
        self.policy.register_policy(prs)

    def policy_audit(self) -> Dict[str, Any]:
        """Run conflict detection on the active policy."""
        return self.policy.conflict_detection_report()

    # ── Persona management ────────────────────────────────────────

    def use_persona(self, persona_id: str):
        """Hot-swap the active persona."""
        self.persona.load_persona(persona_id)
        self._session_ctx.persona_id = persona_id

    def register_persona(self, config: PersonaConfig):
        self.persona.register_persona(config)

    # ── Session ───────────────────────────────────────────────────

    def reset_memory(self, preserve_facts: bool = True):
        self.memory.clear(preserve_semantic=preserve_facts)

    def set_risk_profile(self, level: SensitivityLevel):
        self._session_ctx.risk_profile = level

    def new_session(self) -> SessionContext:
        """Create a fresh session context."""
        self._session_ctx = SessionContext(
            deployment_context=self._session_ctx.deployment_context,
            policy_id=self._session_ctx.policy_id,
            persona_id=self._session_ctx.persona_id,
        )
        return self._session_ctx

    # ── Diagnostics ───────────────────────────────────────────────

    def status(self) -> Dict[str, Any]:
        """Full diagnostic status report for the CLA stack."""
        from .backends import NullBackend as _NB
        def backend_name(b):
            if isinstance(b, _NB):
                return "NullBackend (not configured)"
            return f"{type(b).__name__}(model={getattr(b, 'model', '?')})"

        return {
            "cla_version": "1.0.0",
            "active_policy": self.policy.active_policy_version,
            "active_persona": self.persona.active_persona.persona_id,
            "harm_taxonomy": self.safety.taxonomy.VERSION,
            "llm_safety_evaluation": self.safety.use_llm_evaluation,
            "knowledge_backend": backend_name(self.knowledge.backend),
            "safety_backend": backend_name(self.safety.backend),
            "language_backend": backend_name(self.language.backend),
            "memory": self.memory.summary(),
            "risk_profile": self._session_ctx.risk_profile.value,
            "knowledge_store": {
                "kl1_facts": len(self.knowledge.kl1),
                "kl2_documents": len(self.knowledge.kl2),
                "kl3_triples": len(self.knowledge.kl3),
            },
        }

    def export_trace(self, response: ResponseObject) -> str:
        """Export the SIT from a response as a JSON string."""
        if not response.trace:
            return "{}"
        return json.dumps(response.trace.to_dict(), indent=2, default=str)
