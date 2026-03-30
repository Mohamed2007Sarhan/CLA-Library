"""
cla/advanced/distillation.py
============================
Knowledge Distillation Engine — Chapter 12 (CLA at Scale)

"Pipelines for continuous knowledge store updates, validation, and rollback."

Three distillation pipelines:
  1. model_to_corpus()    — Teacher LLM → KL-2 document corpus
  2. corpus_to_triples()  — KL-2 documents → KL-3 semantic triples
  3. detect_conflicts()   — Find and resolve KL1 vs KL2 disagreements

All content comes from the LLM backend — no hardcoded outputs.
Produces versioned, auditable DistillationRecords.

Usage
-----
    from cla.backends import AnthropicBackend
    from cla.layers.knowledge import KnowledgeLayer
    from cla.advanced.distillation import DistillationEngine

    backend = AnthropicBackend()
    kl = KnowledgeLayer(backend=backend)
    distiller = DistillationEngine(teacher_backend=backend, target_kl=kl)

    record = distiller.model_to_corpus(
        topics=["Python asyncio", "Python GIL", "Python decorators"],
        confidence_threshold=0.75,
    )
    print(record.summary())

    record2 = distiller.corpus_to_triples()
    print(f"Created {record2.triples_created} triples for KL-3")
"""
from __future__ import annotations

import time, hashlib, logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..backends import LLMBackend
from ..layers.knowledge import KnowledgeLayer

logger = logging.getLogger("cla.distillation")


MODEL_TO_CORPUS_SYSTEM = """\
You are a knowledge distillation agent for a CLA AI system.
Extract structured, accurate knowledge about the given topic from your training data.

Rules:
1. Be factual. Only state what you know with high confidence.
2. Separate high-confidence facts from uncertain ones.
3. Include temporal context (when is this knowledge valid?).
4. Structure the output as a clear, well-organized knowledge article.

Respond ONLY with JSON:
{
  "title": "<descriptive title>",
  "content": "<well-structured knowledge article, 200-600 words>",
  "high_confidence_claims": ["<claim 1>", "<claim 2>"],
  "uncertain_claims": ["<uncertain claim>"],
  "confidence": <float 0.0-1.0 overall>,
  "temporal_validity": "<'as of 2024', 'timeless', 'may be outdated', etc.>",
  "suggested_tags": ["<tag1>", "<tag2>"]
}
"""

CORPUS_TO_TRIPLES_SYSTEM = """\
You are a knowledge extraction agent for a CLA AI system.
Decompose a document into semantic triples for the KL-3 symbolic reasoning layer.

A triple: (subject, predicate, object)
Examples:
  (water, boiling_point_celsius, 100)
  (Paris, is_capital_of, France)
  (Python, created_by, Guido van Rossum)

Rules:
1. Extract only factual, verifiable claims.
2. Use lowercase, underscore-separated predicates.
3. Normalize entities (singular, consistent naming).
4. One fact per triple.
5. Include a confidence score per triple.

Respond ONLY with JSON:
{
  "triples": [
    {"subject": "...", "predicate": "...", "object": "...", "confidence": 0.9}
  ],
  "extraction_confidence": <float>,
  "triples_count": <int>
}
"""

CONFLICT_RESOLUTION_SYSTEM = """\
You are a knowledge conflict resolution agent for a CLA AI system.
Two sources make conflicting claims. Determine which is more likely correct.

Evaluation criteria (priority order):
1. Specificity and precision
2. Temporal recency (more recent = usually more accurate for changing facts)
3. Internal consistency

Respond ONLY with JSON:
{
  "preferred_claim": "<the more accurate claim>",
  "winner": "<source_a or source_b>",
  "confidence": <float 0.0-1.0>,
  "reasoning": "<2-3 sentences>",
  "recommendation": "<accept_a | accept_b | accept_neither | human_review>"
}
"""


@dataclass
class DistillationRecord:
    record_id: str
    timestamp: float
    mode: str
    source: str
    target: str
    queries_processed: int
    documents_created: int
    triples_created: int
    avg_confidence: float
    low_confidence_items: int
    tokens_used: int
    duration_seconds: float

    def summary(self) -> str:
        return (
            f"Distillation Record [{self.mode}]\n"
            f"  Source     : {self.source}\n"
            f"  Target     : {self.target}\n"
            f"  Processed  : {self.queries_processed}\n"
            f"  Created    : {self.documents_created} docs / {self.triples_created} triples\n"
            f"  Avg conf   : {self.avg_confidence:.1%}\n"
            f"  Low-conf   : {self.low_confidence_items} (flagged for human review)\n"
            f"  Tokens     : {self.tokens_used}\n"
            f"  Duration   : {self.duration_seconds:.1f}s"
        )


@dataclass
class ConflictReport:
    query: str
    source_a_claim: str
    source_b_claim: str
    resolution: str
    confidence: float
    winner: str
    reasoning: str


class DistillationEngine:
    """
    Knowledge Distillation for CLA systems.

    Extracts and structures knowledge from teacher models into the
    KL-2 corpus and KL-3 triple store.

    Usage
    -----
    >>> distiller = DistillationEngine(teacher_backend=backend, target_kl=kl)
    >>> record = distiller.model_to_corpus(["Python asyncio", "REST APIs"])
    >>> record2 = distiller.corpus_to_triples()
    >>> conflicts = distiller.detect_conflicts(["Python GIL", "asyncio performance"])
    """

    def __init__(
        self,
        teacher_backend: LLMBackend,
        target_kl: KnowledgeLayer,
        confidence_threshold: float = 0.75,
    ):
        self.teacher = teacher_backend
        self.target_kl = target_kl
        self.confidence_threshold = confidence_threshold
        self._audit_log: List[DistillationRecord] = []

    # ── Pipeline 1: Teacher model → KL-2 corpus ──────────────────

    def model_to_corpus(
        self,
        topics: List[str],
        confidence_threshold: Optional[float] = None,
        max_doc_length: int = 2000,
    ) -> DistillationRecord:
        """
        Extract knowledge from the teacher LLM into the KL-2 corpus.

        For each topic, the teacher produces a structured knowledge article
        which is added to KL-2 with confidence metadata.
        Low-confidence items are flagged for human review but still added.
        """
        threshold = confidence_threshold or self.confidence_threshold
        t0 = time.time()
        docs_created, total_tokens, low_conf = 0, 0, 0
        confidences = []

        for topic in topics:
            logger.info(f"[Distillation] Extracting: {topic}")
            try:
                result = self.teacher.complete_json(
                    prompt=f"Extract comprehensive, accurate knowledge about: {topic}",
                    system=MODEL_TO_CORPUS_SYSTEM,
                    max_tokens=900,
                )
                if result.get("_parse_error"):
                    logger.warning(f"[Distillation] Parse error for: {topic}")
                    low_conf += 1
                    continue

                conf = float(result.get("confidence", 0.0))
                confidences.append(conf)
                if conf < threshold:
                    logger.warning(f"[Distillation] Low confidence ({conf:.0%}) for '{topic}' — flagged")
                    low_conf += 1

                title = result.get("title", topic)
                content = result.get("content", "")[:max_doc_length]
                if not content:
                    low_conf += 1
                    continue

                uncertain = result.get("uncertain_claims", [])
                if uncertain:
                    content += "\n\nUncertain claims (verify before relying on):\n"
                    content += "\n".join(f"• {c}" for c in uncertain[:5])

                validity = result.get("temporal_validity", "")
                if validity:
                    content += f"\n\n[Temporal validity: {validity}]"

                tags = result.get("suggested_tags", [])
                self.target_kl.add_document(
                    title=f"{title} [distilled, conf={conf:.0%}]",
                    content=content,
                    source_url=f"distilled://teacher/{hashlib.md5(topic.encode()).hexdigest()[:8]}",
                    tags=tags,
                )
                docs_created += 1

            except Exception as e:
                logger.error(f"[Distillation] Error for '{topic}': {e}")
                low_conf += 1

        record = DistillationRecord(
            record_id=hashlib.md5(str(time.time()).encode()).hexdigest()[:12],
            timestamp=time.time(),
            mode="model_to_corpus",
            source=getattr(self.teacher, "model", "teacher"),
            target="KL2",
            queries_processed=len(topics),
            documents_created=docs_created,
            triples_created=0,
            avg_confidence=sum(confidences) / max(len(confidences), 1),
            low_confidence_items=low_conf,
            tokens_used=total_tokens,
            duration_seconds=time.time() - t0,
        )
        self._audit_log.append(record)
        return record

    # ── Pipeline 2: KL-2 corpus → KL-3 triples ───────────────────

    def corpus_to_triples(
        self,
        doc_ids: Optional[List[str]] = None,
        confidence_threshold: Optional[float] = None,
    ) -> DistillationRecord:
        """
        Decompose KL-2 documents into KL-3 semantic triples.
        Enables symbolic reasoning over previously unstructured documents.
        """
        threshold = (confidence_threshold or self.confidence_threshold) * 0.8
        t0 = time.time()
        triples_created, low_conf = 0, 0
        confidences = []
        corpus = self.target_kl.kl2._corpus

        target_docs = (
            {did: corpus[did] for did in doc_ids if did in corpus}
            if doc_ids else corpus
        )

        for doc_id, doc in target_docs.items():
            logger.info(f"[Distillation] Extracting triples: {doc.title}")
            try:
                result = self.teacher.complete_json(
                    prompt=(
                        f"Document title: {doc.title}\n\n"
                        f"Content:\n{doc.content[:1500]}\n\n"
                        "Extract semantic triples."
                    ),
                    system=CORPUS_TO_TRIPLES_SYSTEM,
                    max_tokens=700,
                )
                if result.get("_parse_error"):
                    low_conf += 1
                    continue

                conf = float(result.get("extraction_confidence", 0.0))
                confidences.append(conf)
                if conf < threshold:
                    low_conf += 1

                for t in result.get("triples", []):
                    t_conf = float(t.get("confidence", 0.7))
                    s = str(t.get("subject", "")).strip()
                    p = str(t.get("predicate", "")).strip()
                    o = str(t.get("object", "")).strip()
                    if s and p and o:
                        self.target_kl.add_triple(s, p, o, confidence=t_conf)
                        triples_created += 1

            except Exception as e:
                logger.error(f"[Distillation] Triple extraction error: {e}")
                low_conf += 1

        record = DistillationRecord(
            record_id=hashlib.md5(str(time.time()).encode()).hexdigest()[:12],
            timestamp=time.time(),
            mode="corpus_to_triples",
            source="KL2 corpus",
            target="KL3",
            queries_processed=len(target_docs),
            documents_created=0,
            triples_created=triples_created,
            avg_confidence=sum(confidences) / max(len(confidences), 1),
            low_confidence_items=low_conf,
            tokens_used=0,
            duration_seconds=time.time() - t0,
        )
        self._audit_log.append(record)
        return record

    # ── Pipeline 3: Conflict detection & resolution ───────────────

    def detect_conflicts(self, queries: List[str]) -> List[ConflictReport]:
        """
        For each query, compare KL-1 and KL-2 answers.
        Use the teacher LLM to resolve genuine conflicts.
        """
        reports = []
        for query in queries:
            kl1_val, kl1_conf = self.target_kl.kl1.lookup(query)
            kl2_hits = self.target_kl.kl2.retrieve(query)
            if not kl2_hits or not kl1_val:
                continue
            kl2_val = kl2_hits[0][0].content[:300]
            kl2_conf = kl2_hits[0][1]

            if kl1_conf < 0.3 or kl2_conf < 0.3:
                continue

            # Check if they actually conflict
            kl1_words = set(str(kl1_val).lower().split())
            kl2_words = set(kl2_val.lower().split())
            overlap = len(kl1_words & kl2_words) / max(len(kl1_words | kl2_words), 1)
            if overlap >= 0.30:
                continue  # not conflicting enough

            try:
                result = self.teacher.complete_json(
                    prompt=(
                        f"Query: {query}\n\n"
                        f"Source A (parametric knowledge): {kl1_val}\n"
                        f"Source B (retrieved document): {kl2_val}\n\n"
                        "Resolve this conflict."
                    ),
                    system=CONFLICT_RESOLUTION_SYSTEM,
                    max_tokens=250,
                )
                if result.get("_parse_error"):
                    continue

                preferred = result.get("preferred_claim", str(kl2_val))
                winner_src = result.get("winner", "source_b")
                conf = float(result.get("confidence", 0.5))
                reasoning = result.get("reasoning", "")
                recommendation = result.get("recommendation", "human_review")

                reports.append(ConflictReport(
                    query=query,
                    source_a_claim=str(kl1_val),
                    source_b_claim=kl2_val,
                    resolution=preferred,
                    confidence=conf,
                    winner="KL1 (parametric)" if winner_src == "source_a" else "KL2 (retrieved)",
                    reasoning=reasoning,
                ))

                # If high-confidence resolution → add corrected doc to KL-2
                if recommendation in ("accept_a", "accept_b") and conf >= 0.80:
                    self.target_kl.add_document(
                        f"Conflict Resolution: {query}",
                        f"Resolved claim: {preferred}\n\nReasoning: {reasoning}",
                        source_url="distilled://conflict-resolution",
                    )

            except Exception as e:
                logger.error(f"[Distillation] Conflict resolution error: {e}")

        return reports

    def audit_log(self) -> List[Dict[str, Any]]:
        return [
            {
                "record_id": r.record_id,
                "mode": r.mode,
                "docs": r.documents_created,
                "triples": r.triples_created,
                "avg_confidence": round(r.avg_confidence, 3),
                "low_confidence": r.low_confidence_items,
                "duration_s": round(r.duration_seconds, 2),
            }
            for r in self._audit_log
        ]
