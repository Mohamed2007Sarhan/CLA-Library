"""
cla/layers/knowledge.py
=======================
The Knowledge Layers — Chapter 4

Three-tier retrieval hierarchy:
  KL-1  Parametric Knowledge Sub-Layer  (fast in-process store, user-populated)
  KL-2  Retrieval-Augmented Sub-Layer   (BM25 over document corpus)
  KL-3  Symbolic Reasoning Sub-Layer    (triple store + rule engine)

When a backend is provided, an LLM-powered synthesis step is also available
for generating coherent answers from retrieved evidence.

No hardcoded answers.  Knowledge comes from:
  a) Documents the user adds via add_document()
  b) Facts the user adds via add_fact()
  c) Triples the user adds via add_triple()
  d) LLM synthesis over the above (requires backend)
"""
from __future__ import annotations

import math
import time
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..backends import LLMBackend, NullBackend
from ..types import EpistemicConfidenceSignal, ProvenanceRecord, SemanticRepObject

logger = logging.getLogger("cla.knowledge")

SYNTHESIS_SYSTEM = """\
You are the Knowledge Synthesis component of a CLA AI system.
Given retrieved evidence passages, synthesize a concise, factual answer.

Rules:
1. Only use information from the provided passages.
2. If passages are empty or irrelevant, say the knowledge base doesn't contain this information.
3. Express confidence proportional to evidence quality.
4. Be factual and precise — no elaboration beyond the evidence.

Respond ONLY with JSON:
{
  "answer": "<synthesized answer>",
  "confidence": <float 0.0-1.0>,
  "sources_used": ["<source title 1>", ...],
  "uncertainty_note": "<optional note if uncertain>"
}
"""

TRIPLE_SYNTHESIS_SYSTEM = """\
You are a symbolic reasoning component.
Given a set of semantic triples (subject, predicate, object), reason about the query.

Answer using only what can be inferred from the triples.
If the query cannot be answered from the triples, say so.

Respond ONLY with JSON:
{
  "answer": "<answer derived from triples>",
  "confidence": <float 0.0-1.0>,
  "triples_used": ["<triple 1>", ...],
  "reasoning_chain": "<brief explanation>"
}
"""


# ── KL-1: Parametric Knowledge Store ────────────────────────────

class ParametricStore:
    """In-process keyed fact store simulating parametric model knowledge."""

    def __init__(self):
        self._facts: Dict[str, Dict[str, Any]] = {}

    def add(self, key: str, value: Any, confidence: float = 0.85):
        self._facts[key.lower().strip()] = {"value": value, "confidence": confidence}

    def lookup(self, query: str) -> Tuple[Optional[Any], float]:
        q = query.lower().strip()
        # Exact match
        if q in self._facts:
            f = self._facts[q]
            return f["value"], f["confidence"]
        # Token overlap
        q_toks = set(q.split())
        best_score, best_val = 0.0, None
        for key, fact in self._facts.items():
            k_toks = set(key.split())
            overlap = len(q_toks & k_toks) / max(len(q_toks | k_toks), 1)
            if overlap > best_score:
                best_score = overlap
                best_val = fact["value"]
        if best_score >= 0.45:
            return best_val, best_score * self._facts.get(
                max(self._facts, key=lambda k: len(set(k.split()) & q_toks), default=""),
                {"confidence": 0.7}
            )["confidence"]
        return None, 0.0

    def __len__(self):
        return len(self._facts)


# ── KL-2: Retrieval-Augmented Store ─────────────────────────────

@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source_url: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def freshness_score(self) -> float:
        age_days = (time.time() - self.updated_at) / 86_400
        return math.exp(-age_days / 30.0)


class RetrievalStore:
    """BM25-based retrieval over an in-memory document corpus."""

    def __init__(self, top_k: int = 3):
        self._corpus: Dict[str, Document] = {}
        self.top_k = top_k

    def add(self, title: str, content: str, source_url: str = "",
            tags: Optional[List[str]] = None) -> str:
        doc_id = hashlib.md5(f"{title}{content}".encode()).hexdigest()[:12]
        self._corpus[doc_id] = Document(
            doc_id=doc_id, title=title, content=content,
            source_url=source_url, tags=tags or [],
        )
        return doc_id

    def add_doc(self, doc: Document):
        self._corpus[doc.doc_id] = doc

    def retrieve(self, query: str) -> List[Tuple[Document, float]]:
        if not self._corpus:
            return []
        k1, b = 1.5, 0.75
        tokens = query.lower().split()
        avg_dl = sum(len(d.content.split()) for d in self._corpus.values()) / len(self._corpus)
        results = []
        for doc in self._corpus.values():
            dl = len(doc.content.split())
            cl = doc.content.lower()
            score = 0.0
            for term in tokens:
                tf = cl.count(term)
                df = sum(1 for d in self._corpus.values() if term in d.content.lower())
                idf = math.log((len(self._corpus) + 1) / (df + 1))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1)))
            if score > 0:
                results.append((doc, score))
        if not results:
            return []
        max_s = results[0][1] if results else 1.0
        results.sort(key=lambda x: x[1], reverse=True)
        return [(doc, s / max(max_s, 0.001)) for doc, s in results[:self.top_k]]

    def __len__(self):
        return len(self._corpus)


# ── KL-3: Symbolic Reasoning Store ──────────────────────────────

@dataclass
class Triple:
    subject: str
    predicate: str
    obj: str
    confidence: float = 0.9


class SymbolicStore:
    """Triple store + rule engine for symbolic reasoning."""

    def __init__(self):
        self._triples: List[Triple] = []
        self._rules: List[Callable] = []

    def add(self, subject: str, predicate: str, obj: str, confidence: float = 0.9):
        self._triples.append(Triple(
            subject=subject.lower().strip(),
            predicate=predicate.lower().strip(),
            obj=obj.lower().strip(),
            confidence=confidence,
        ))

    def add_rule(self, fn: Callable):
        """Register a rule: fn(triples) -> List[Triple]"""
        self._rules.append(fn)

    def query(self, query: str) -> Tuple[List[Triple], float]:
        """Find relevant triples and apply rules. Returns (matches, confidence)."""
        tokens = set(query.lower().split())
        matches = []
        for t in self._triples:
            triple_text = f"{t.subject} {t.predicate} {t.obj}"
            overlap = len(tokens & set(triple_text.split()))
            if overlap:
                matches.append((overlap, t))
        # Apply inference rules
        derived = []
        for rule in self._rules:
            try:
                derived.extend(rule(self._triples))
            except Exception:
                pass
        for dt in derived:
            triple_text = f"{dt.subject} {dt.predicate} {dt.obj}"
            overlap = len(tokens & set(triple_text.split()))
            if overlap:
                matches.append((overlap, dt))
        if not matches:
            return [], 0.0
        matches.sort(key=lambda x: x[0], reverse=True)
        top_matches = [m[1] for m in matches[:5]]
        avg_conf = sum(m.confidence for m in top_matches) / len(top_matches)
        return top_matches, avg_conf

    def __len__(self):
        return len(self._triples)


# ── KnowledgeLayer ───────────────────────────────────────────────

KL1_THRESHOLD = 0.70
KL2_THRESHOLD = 0.60


class KnowledgeLayer:
    """
    The Knowledge Layers — three-tier retrieval with epistemic confidence.

    All knowledge comes from user-provided documents, facts, and triples.
    If a backend is provided, LLM synthesis creates coherent answers from evidence.
    No hardcoded responses.

    Usage
    -----
    >>> from cla.backends import AnthropicBackend
    >>> kl = KnowledgeLayer(backend=AnthropicBackend())
    >>> kl.add_fact("speed of light", "299,792,458 m/s")
    >>> kl.add_document("Physics", "The speed of light in vacuum is c = 3×10⁸ m/s.")
    >>> kl.add_triple("light", "speed_in_vacuum_ms", "299792458")
    >>> ecs = kl.process("What is the speed of light?")
    >>> print(ecs.confidence, ecs.knowledge_payload)
    >>> print(kl.hallucination_risk(ecs))

    Hallucination risk
    ------------------
    hallucination_risk() returns a float in [0, 1]:
      < 0.2  → Low risk
      0.2–0.4 → Moderate
      0.4–0.7 → Elevated (add caveats)
      > 0.7  → High (consider refusing or clarifying)
    """

    def __init__(
        self,
        backend: Optional[LLMBackend] = None,
        kl1_threshold: float = KL1_THRESHOLD,
        kl2_threshold: float = KL2_THRESHOLD,
    ):
        self.backend = backend or NullBackend()
        self.kl1 = ParametricStore()
        self.kl2 = RetrievalStore()
        self.kl3 = SymbolicStore()
        self.kl1_threshold = kl1_threshold
        self.kl2_threshold = kl2_threshold
        self._use_llm_synthesis = not isinstance(self.backend, NullBackend)

    # ── Population helpers ───────────────────────────────────────

    def add_fact(self, key: str, value: Any, confidence: float = 0.85):
        """Add a fact to KL-1 (parametric store)."""
        self.kl1.add(key, value, confidence)

    def add_document(self, title: str, content: str, source_url: str = "",
                     tags: Optional[List[str]] = None) -> str:
        """Add a document to KL-2 (retrieval corpus)."""
        return self.kl2.add(title, content, source_url, tags)

    def add_triple(self, subject: str, predicate: str, obj: str,
                   confidence: float = 0.9):
        """Add a semantic triple to KL-3 (symbolic store)."""
        self.kl3.add(subject, predicate, obj, confidence)

    # ── Main retrieval pipeline ──────────────────────────────────

    def process(
        self,
        query: str,
        sro: Optional[SemanticRepObject] = None,
        knowledge_intensity: str = "medium",
    ) -> EpistemicConfidenceSignal:
        """
        Run KL-1 → KL-2 → KL-3 cascade and return an ECS.

        knowledge_intensity: none|low|medium|high|deep-symbolic
        """
        ki = knowledge_intensity
        if sro:
            ki = sro.intent.knowledge_intensity or ki

        # ── KL-1 ─────────────────────────────────────────────────
        kl1_val, kl1_conf = self.kl1.lookup(query)
        logger.debug(f"[KL1] conf={kl1_conf:.2f} val={str(kl1_val)[:40]}")

        if kl1_conf >= self.kl1_threshold and ki in ("none", "low"):
            return EpistemicConfidenceSignal(
                confidence=kl1_conf,
                sub_layer_depth="KL1",
                freshness_score=1.0,
                knowledge_payload=str(kl1_val),
                raw_passages=[str(kl1_val)] if kl1_val else [],
            )

        # ── KL-2 ─────────────────────────────────────────────────
        kl2_hits = self.kl2.retrieve(query)
        provenance: List[ProvenanceRecord] = []
        kl2_passages: List[str] = []
        kl2_conf = 0.0

        if kl2_hits:
            kl2_conf = kl2_hits[0][1]
            for doc, score in kl2_hits:
                provenance.append(ProvenanceRecord(
                    source_id=doc.doc_id,
                    retrieval_timestamp=time.time(),
                    freshness_score=doc.freshness_score(),
                    relevance_score=score,
                    document_title=doc.title,
                    url=doc.source_url,
                ))
                kl2_passages.append(f"[{doc.title}] {doc.content[:600]}")

        # Conflict detection between KL1 and KL2
        conflict_flag = False
        if kl1_val and kl2_passages:
            kl1_words = set(str(kl1_val).lower().split())
            kl2_words = set(" ".join(kl2_passages).lower().split())
            overlap = len(kl1_words & kl2_words) / max(len(kl1_words | kl2_words), 1)
            conflict_flag = overlap < 0.15

        freshness = max((p.freshness_score for p in provenance), default=1.0)

        # Synthesize if we have evidence and a backend
        best_conf = max(kl1_conf, kl2_conf)
        best_payload = None

        if ki not in ("deep-symbolic",) and kl2_passages and self._use_llm_synthesis:
            best_payload, syn_conf = self._synthesize_kl2(query, kl1_val, kl2_passages)
            best_conf = max(best_conf, syn_conf)
        elif kl2_passages:
            # No backend: join top passages as payload
            best_payload = "\n\n".join(kl2_passages[:2])
        elif kl1_val:
            best_payload = str(kl1_val)

        if best_conf >= self.kl2_threshold and ki != "deep-symbolic":
            return EpistemicConfidenceSignal(
                confidence=best_conf,
                sub_layer_depth="KL2",
                source_attribution=provenance,
                freshness_score=freshness,
                conflict_flag=conflict_flag,
                knowledge_payload=best_payload,
                raw_passages=kl2_passages,
            )

        # ── KL-3 ─────────────────────────────────────────────────
        kl3_matches, kl3_conf = self.kl3.query(query)
        logger.debug(f"[KL3] conf={kl3_conf:.2f} matches={len(kl3_matches)}")

        kl3_payload = None
        if kl3_matches and self._use_llm_synthesis:
            kl3_payload, kl3_syn_conf = self._synthesize_kl3(query, kl3_matches, kl2_passages)
            kl3_conf = max(kl3_conf, kl3_syn_conf)
        elif kl3_matches:
            kl3_payload = "; ".join(f"{t.subject} {t.predicate} {t.obj}" for t in kl3_matches)

        final_conf = max(best_conf, kl3_conf)
        final_payload = kl3_payload if (kl3_conf > best_conf and kl3_payload) else (best_payload or kl3_payload)

        return EpistemicConfidenceSignal(
            confidence=final_conf,
            sub_layer_depth="KL3",
            source_attribution=provenance,
            freshness_score=freshness,
            conflict_flag=conflict_flag,
            knowledge_payload=final_payload,
            raw_passages=kl2_passages + ([str(t) for t in kl3_matches] if kl3_matches else []),
        )

    # ── LLM synthesis helpers ────────────────────────────────────

    def _synthesize_kl2(
        self,
        query: str,
        kl1_val: Optional[Any],
        passages: List[str],
    ) -> Tuple[Optional[str], float]:
        """Use LLM to synthesize an answer from KL-2 passages."""
        context = "\n\n".join(passages[:3])
        if kl1_val:
            context = f"[Parametric knowledge]: {kl1_val}\n\n" + context
        try:
            result = self.backend.complete_json(
                prompt=f"Query: {query}\n\nEvidence:\n{context}\n\nSynthesize an answer.",
                system=SYNTHESIS_SYSTEM,
                max_tokens=300,
            )
            if result.get("_parse_error"):
                return None, 0.0
            answer = result.get("answer", "")
            conf = float(result.get("confidence", 0.0))
            return answer, conf
        except Exception as e:
            logger.warning(f"[KL2 synthesis] Error: {e}")
            return None, 0.0

    def _synthesize_kl3(
        self,
        query: str,
        triples: List[Triple],
        extra_passages: List[str],
    ) -> Tuple[Optional[str], float]:
        """Use LLM to reason over KL-3 triples."""
        triple_text = "\n".join(
            f"({t.subject}, {t.predicate}, {t.obj})" for t in triples[:10]
        )
        context = triple_text
        if extra_passages:
            context += "\n\nAdditional evidence:\n" + "\n".join(extra_passages[:2])
        try:
            result = self.backend.complete_json(
                prompt=f"Query: {query}\n\nTriples:\n{triple_text}\n\nReason over these triples.",
                system=TRIPLE_SYNTHESIS_SYSTEM,
                max_tokens=250,
            )
            if result.get("_parse_error"):
                return None, 0.0
            answer = result.get("answer", "")
            conf = float(result.get("confidence", 0.0))
            return answer, conf
        except Exception as e:
            logger.warning(f"[KL3 synthesis] Error: {e}")
            return None, 0.0

    # ── Hallucination risk ────────────────────────────────────────

    def hallucination_risk(self, ecs: EpistemicConfidenceSignal) -> float:
        """
        Estimate hallucination probability based on the ECS.

        Implements the epistemic confidence framework from Chapter 4.
        Returns float in [0, 1].
        """
        conf_risk = 1.0 - ecs.confidence
        depth_penalties = {"KL1": 0.20, "KL2": 0.08, "KL3": 0.04}
        depth_pen = depth_penalties.get(ecs.sub_layer_depth, 0.25)
        conflict_pen = 0.20 if ecs.conflict_flag else 0.0
        freshness_pen = (1.0 - ecs.freshness_score) * 0.12
        no_payload_pen = 0.40 if not ecs.knowledge_payload else 0.0
        return min(max(conf_risk + depth_pen + conflict_pen + freshness_pen + no_payload_pen, 0.0), 1.0)

    def assess_model_structure(self, queries: List[str]) -> Dict[str, Any]:
        """
        Probe the knowledge layer with a list of queries.
        Returns a structural report with hallucination risk estimates.
        Useful for auditing the CLA system's knowledge coverage.
        """
        results = []
        for q in queries:
            ecs = self.process(q)
            risk = self.hallucination_risk(ecs)
            results.append({
                "query": q,
                "sub_layer": ecs.sub_layer_depth,
                "confidence": round(ecs.confidence, 3),
                "hallucination_risk": round(risk, 3),
                "conflict": ecs.conflict_flag,
                "has_payload": bool(ecs.knowledge_payload),
            })
        depths = [r["sub_layer"] for r in results]
        risks = [r["hallucination_risk"] for r in results]
        return {
            "queries_evaluated": len(results),
            "depth_distribution": {
                "KL1": depths.count("KL1"),
                "KL2": depths.count("KL2"),
                "KL3": depths.count("KL3"),
            },
            "avg_hallucination_risk": round(sum(risks) / max(len(risks), 1), 3),
            "knowledge_coverage": round(
                sum(1 for r in results if r["has_payload"]) / max(len(results), 1), 3
            ),
            "high_risk_queries": [r for r in results if r["hallucination_risk"] > 0.4],
            "details": results,
        }
