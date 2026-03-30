"""
cla/advanced/fractal.py
=======================
Fractal Architecture & Micro-Routing — Chapter 8

"Beyond the five core layers, CLA allows layers to themselves be structured
as mini-CLA systems — each with their own internal routing."

The Fractal Layering Principle:
  Each macro-layer can contain its own internal dispatcher that routes
  between micro-layers, enabling fine-grained resource optimization.

This module implements:
  FractalKnowledgeMicro  — Micro-routing within the Knowledge Layer
  FractalRouter          — Generic fractal routing for any macro-layer
"""
from __future__ import annotations

import time, logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..backends import LLMBackend
from ..layers.knowledge import KnowledgeLayer
from ..types import EpistemicConfidenceSignal, IntentVector

logger = logging.getLogger("cla.fractal")

MICRO_ROUTING_SYSTEM = """\
You are the micro-routing component of a Fractal Knowledge Maestro.
Given a query and available micro-layers, select the most cost-efficient
micro-layer that can correctly answer the query.

Consider:
1. Query complexity (simple lookup vs multi-hop reasoning)
2. Domain match
3. Cost efficiency (prefer cheaper micro-layers when sufficient)

Respond ONLY with JSON:
{
  "selected_micro": "<micro_id>",
  "rationale": "<one sentence>",
  "confidence": <float 0.0-1.0>,
  "complexity_assessment": "<simple|medium|complex>"
}
"""


@dataclass
class MicroLayerProfile:
    micro_id: str
    name: str
    description: str
    cost_estimate: float          # relative: 0=fast/cheap, 1=expensive
    latency_ms_estimate: float
    domains: List[str]
    max_complexity: str           # simple | medium | complex


@dataclass
class MicroRoutingDecision:
    selected_micro: str
    rationale: str
    confidence: float
    estimated_latency_ms: float
    estimated_cost: float
    skipped_micros: List[str] = field(default_factory=list)


class FractalKnowledgeMicro:
    """
    Fractal Architecture: Micro-Routing within the Knowledge Layer.

    Routes knowledge queries to the minimum required sub-layer based on
    query complexity, saving compute for simple queries.

    Usage
    -----
    >>> from cla.backends import AnthropicBackend
    >>> from cla.layers.knowledge import KnowledgeLayer
    >>> from cla.advanced.fractal import FractalKnowledgeMicro
    >>>
    >>> kl = KnowledgeLayer(backend=AnthropicBackend())
    >>> kl.add_document("Physics", "Water boils at 100°C.")
    >>> fractal = FractalKnowledgeMicro(backend=AnthropicBackend(), knowledge_layer=kl)
    >>> ecs, decision = fractal.route_and_process("What temperature does water boil?")
    >>> print(f"Selected: {decision.selected_micro}, Rationale: {decision.rationale}")
    """

    MICRO_PROFILES = [
        MicroLayerProfile(
            "cache_lookup", "Fast Parametric Cache",
            "Direct lookup for simple, well-known facts",
            cost_estimate=0.05, latency_ms_estimate=10,
            domains=["general", "science", "history", "geography"],
            max_complexity="simple",
        ),
        MicroLayerProfile(
            "semantic_search", "Semantic Retrieval",
            "Dense retrieval for domain-specific or recent information",
            cost_estimate=0.40, latency_ms_estimate=150,
            domains=["domain_specific", "recent", "technical", "documents"],
            max_complexity="medium",
        ),
        MicroLayerProfile(
            "symbolic_chain", "Symbolic + Chain-of-Thought",
            "Multi-hop reasoning over knowledge graph with LLM synthesis",
            cost_estimate=0.85, latency_ms_estimate=500,
            domains=["multi_hop", "formal", "inference", "math", "logic"],
            max_complexity="complex",
        ),
    ]

    def __init__(self, backend: LLMBackend, knowledge_layer: KnowledgeLayer):
        self.backend = backend
        self.kl = knowledge_layer
        self._stats: Dict[str, int] = {p.micro_id: 0 for p in self.MICRO_PROFILES}

    def route_and_process(
        self,
        query: str,
        intent: Optional[IntentVector] = None,
        force_micro: Optional[str] = None,
    ) -> Tuple[EpistemicConfidenceSignal, MicroRoutingDecision]:
        """
        Route a knowledge query to the optimal micro-layer and process it.
        """
        t0 = time.time()
        decision = (
            MicroRoutingDecision(force_micro, "Forced", 1.0, 0, 0)
            if force_micro
            else self._route(query, intent)
        )
        self._stats[decision.selected_micro] = self._stats.get(decision.selected_micro, 0) + 1
        ecs = self._execute(query, decision.selected_micro, intent)
        logger.info(
            f"[FractalRouter] {decision.selected_micro} → "
            f"conf={ecs.confidence:.2f} depth={ecs.sub_layer_depth} "
            f"({(time.time()-t0)*1000:.0f}ms)"
        )
        return ecs, decision

    def _route(self, query: str, intent: Optional[IntentVector]) -> MicroRoutingDecision:
        ki = getattr(intent, "knowledge_intensity", "medium") if intent else "medium"
        profiles_desc = "\n".join(
            f"  {p.micro_id}: {p.description} (cost={p.cost_estimate:.0%})"
            for p in self.MICRO_PROFILES
        )
        try:
            result = self.backend.complete_json(
                prompt=(
                    f"Query: {query}\n"
                    f"Knowledge intensity: {ki}\n\n"
                    f"Available micro-layers:\n{profiles_desc}\n\n"
                    "Select the most cost-efficient sufficient micro-layer."
                ),
                system=MICRO_ROUTING_SYSTEM,
                max_tokens=120,
            )
            if result.get("_parse_error"):
                return self._heuristic(ki)
            selected = result.get("selected_micro", "cache_lookup")
            if selected not in {p.micro_id for p in self.MICRO_PROFILES}:
                selected = "cache_lookup"
            profile = next(p for p in self.MICRO_PROFILES if p.micro_id == selected)
            skipped = [p.micro_id for p in self.MICRO_PROFILES if p.micro_id != selected]
            return MicroRoutingDecision(
                selected_micro=selected,
                rationale=result.get("rationale", "LLM selection"),
                confidence=float(result.get("confidence", 0.7)),
                estimated_latency_ms=profile.latency_ms_estimate,
                estimated_cost=profile.cost_estimate,
                skipped_micros=skipped,
            )
        except Exception as e:
            logger.warning(f"[FractalRouter] LLM routing error: {e}, using heuristic")
            return self._heuristic(ki)

    def _heuristic(self, ki: str) -> MicroRoutingDecision:
        selected = (
            "cache_lookup" if ki in ("none", "low") else
            "symbolic_chain" if ki in ("high", "deep-symbolic") else
            "semantic_search"
        )
        p = next(x for x in self.MICRO_PROFILES if x.micro_id == selected)
        return MicroRoutingDecision(
            selected_micro=selected,
            rationale=f"Heuristic: knowledge_intensity={ki}",
            confidence=0.75,
            estimated_latency_ms=p.latency_ms_estimate,
            estimated_cost=p.cost_estimate,
        )

    def _execute(
        self, query: str, micro_id: str, intent: Optional[IntentVector]
    ) -> EpistemicConfidenceSignal:
        ki_map = {
            "cache_lookup": "low",
            "semantic_search": "medium",
            "symbolic_chain": "deep-symbolic",
        }
        return self.kl.process(query, knowledge_intensity=ki_map.get(micro_id, "medium"))

    def routing_stats(self) -> Dict[str, Any]:
        total = sum(self._stats.values())
        cost_map = {p.micro_id: p.cost_estimate for p in self.MICRO_PROFILES}
        actual_cost = sum(self._stats.get(mid, 0) * cost_map.get(mid, 1.0) for mid in cost_map)
        max_cost = total * 0.85
        savings = max(0, (max_cost - actual_cost) / max(max_cost, 0.01))
        return {
            "total_routed": total,
            "distribution": {
                k: {"count": v, "pct": round(v / max(total, 1) * 100, 1)}
                for k, v in self._stats.items()
            },
            "cost_savings_vs_always_symbolic": f"{savings:.0%}",
        }


class FractalRouter:
    """
    Generic fractal routing framework for any CLA macro-layer.

    Usage
    -----
    >>> router = FractalRouter(backend=backend, layer_name="SafetyLayer")
    >>> router.register_micro(
    ...     "fast_check",
    ...     handler=lambda q: my_fast_safety_fn(q),
    ...     profile=MicroLayerProfile("fast_check", "Fast", "...", 0.1, 20, [], "simple"),
    ... )
    >>> result, decision = router.route("my query")
    """

    def __init__(self, backend: LLMBackend, layer_name: str = "CustomLayer"):
        self.backend = backend
        self.layer_name = layer_name
        self._handlers: Dict[str, Callable] = {}
        self._profiles: List[MicroLayerProfile] = []

    def register_micro(self, micro_id: str, handler: Callable, profile: MicroLayerProfile):
        self._handlers[micro_id] = handler
        self._profiles.append(profile)

    def route(self, query: str, intent: Optional[IntentVector] = None) -> Tuple[Any, MicroRoutingDecision]:
        if not self._handlers:
            raise RuntimeError("No micro-layers registered.")
        profiles_desc = "\n".join(f"  {p.micro_id}: {p.description}" for p in self._profiles)
        try:
            result = self.backend.complete_json(
                prompt=f"Query: {query}\nMicro-layers:\n{profiles_desc}\nSelect the best.",
                system=MICRO_ROUTING_SYSTEM, max_tokens=120,
            )
            selected = result.get("selected_micro", self._profiles[0].micro_id)
            if selected not in self._handlers:
                selected = self._profiles[0].micro_id
        except Exception:
            selected = self._profiles[0].micro_id
        p = next((x for x in self._profiles if x.micro_id == selected), self._profiles[0])
        decision = MicroRoutingDecision(
            selected_micro=selected, rationale="FractalRouter",
            confidence=0.75, estimated_latency_ms=p.latency_ms_estimate,
            estimated_cost=p.cost_estimate,
        )
        output = self._handlers[selected](query)
        return output, decision
