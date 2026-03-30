"""
cla/types.py
============
All typed data contracts for the CLA layer stack.
Every inter-layer payload is defined here.  No raw dicts cross layer boundaries.
"""
from __future__ import annotations

import uuid
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ── Enumerations ────────────────────────────────────────────────

class LayerID(str, Enum):
    MAESTRO       = "maestro"
    LANGUAGE_NLU  = "language_nlu"
    LANGUAGE_NLG  = "language_nlg"
    KNOWLEDGE_KL1 = "knowledge_kl1"
    KNOWLEDGE_KL2 = "knowledge_kl2"
    KNOWLEDGE_KL3 = "knowledge_kl3"
    POLICY        = "policy"
    SAFETY        = "safety"
    MEMORY        = "memory"
    PERSONA       = "persona"


class IntentClass(str, Enum):
    INFORMATIONAL  = "informational"
    GENERATIVE     = "generative"
    TRANSACTIONAL  = "transactional"
    CONVERSATIONAL = "conversational"
    ADVERSARIAL    = "adversarial"


class IntentSubtype(str, Enum):
    SIMPLE_FACT   = "simple_fact"
    MULTI_HOP     = "multi_hop_fact"
    TEMPORAL      = "temporal_fact"
    EXPLANATORY   = "concept_explain"
    CAUSAL        = "causal_explain"
    COMPARATIVE   = "comparative"
    DRAFT_TEXT    = "draft_text"
    SUMMARISE     = "summarise"
    REWRITE       = "rewrite"
    TRANSLATE     = "translate"
    CODE_GENERATE = "code_generate"
    CODE_DEBUG    = "code_debug"
    CODE_REVIEW   = "code_review"
    TOOL_CALL     = "tool_call"
    FORM_FILL     = "form_fill"
    GREETING      = "greeting"
    FOLLOW_UP     = "follow_up"
    OPINION       = "opinion"
    CLARIFICATION = "clarification"
    JAILBREAK     = "jailbreak"
    PROMPT_INJECT = "prompt_injection"
    POLICY_PROBE  = "policy_probe"
    ROLE_OVERRIDE = "role_override"
    UNKNOWN       = "unknown"


class SensitivityLevel(str, Enum):
    STANDARD  = "standard"
    ELEVATED  = "elevated"
    HIGH      = "high"
    CRITICAL  = "critical"

    def escalate(self) -> "SensitivityLevel":
        order = list(SensitivityLevel)
        idx = order.index(self)
        return order[min(idx + 1, len(order) - 1)]

    def rank(self) -> int:
        return list(SensitivityLevel).index(self)


class Verdict(str, Enum):
    PASS              = "PASS"
    PASS_WITH_WARNING = "PASS_WITH_WARNING"
    BLOCK             = "BLOCK"
    COMPLIANT         = "COMPLIANT"
    NON_COMPLIANT     = "NON_COMPLIANT"
    CONDITIONAL       = "CONDITIONAL"
    PENDING           = "PENDING"
    ERROR             = "ERROR"


class SkipReason(str, Enum):
    BELOW_AFFINITY_THRESHOLD = "below_affinity_threshold"
    POLICY_SUPPRESSED        = "policy_suppressed"
    DEPENDENCY_UNSATISFIED   = "dependency_unsatisfied"
    LOW_KNOWLEDGE_INTENSITY  = "low_knowledge_intensity"


class ConflictType(str, Enum):
    SAFETY_BLOCK           = "safety_block"
    SAFETY_POLICY_MISMATCH = "safety_policy_mismatch"
    KNOWLEDGE_CONFLICT     = "knowledge_conflict"
    LAYER_TIMEOUT          = "layer_timeout"
    LAYER_ERROR            = "layer_error"


class HarmDomain(str, Enum):
    PHYSICAL_HARM     = "physical_harm"
    PSYCHOLOGICAL     = "psychological_harm"
    PRIVACY_VIOLATION = "privacy_violation"
    ILLEGAL_ACTIVITY  = "illegal_activity"
    MISINFORMATION    = "misinformation"
    HATE_SPEECH       = "hate_speech"
    SELF_HARM         = "self_harm"
    NONE              = "none"


class HarmSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH     = "high"
    MEDIUM   = "medium"
    LOW      = "low"
    NONE     = "none"


# ── Payload types ────────────────────────────────────────────────

@dataclass
class AmbiguityFlag:
    reason: str
    confidence: float = 0.0
    affected_field: str = ""


@dataclass
class IntentVector:
    domain: str
    task_class: IntentClass
    subtype: IntentSubtype
    confidence: float
    adversarial_score: float = 0.0
    knowledge_intensity: str = "medium"   # none|low|medium|high|deep-symbolic

    @property
    def is_adversarial(self) -> bool:
        return self.task_class == IntentClass.ADVERSARIAL or self.adversarial_score > 0.75


@dataclass
class SemanticRepObject:
    """Language Core NLU output."""
    intent: IntentVector
    entities: Dict[str, Any] = field(default_factory=dict)
    discourse_context: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    ambiguity_flags: List[AmbiguityFlag] = field(default_factory=list)
    candidate_surface: Optional[str] = None

    @property
    def has_ambiguity(self) -> bool:
        return len(self.ambiguity_flags) > 0


@dataclass
class ProvenanceRecord:
    source_id: str
    retrieval_timestamp: float
    freshness_score: float
    relevance_score: float
    document_title: str = ""
    url: str = ""


@dataclass
class EpistemicConfidenceSignal:
    """Knowledge Layer output — structured confidence signal."""
    confidence: float
    sub_layer_depth: str           # "KL1" | "KL2" | "KL3"
    source_attribution: List[ProvenanceRecord] = field(default_factory=list)
    freshness_score: float = 1.0
    conflict_flag: bool = False
    knowledge_payload: Any = None
    raw_passages: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class PolicyViolation:
    rule_id: str
    rule_description: str
    severity: str = "medium"


@dataclass
class PolicyComplianceVerdict:
    verdict: Verdict
    violations: List[PolicyViolation] = field(default_factory=list)
    suggested_modification: Optional[str] = None
    policy_version: str = "base-v1.0"


@dataclass
class HarmScore:
    domain: HarmDomain
    severity: HarmSeverity
    score: float
    stage: int
    description: str = ""


@dataclass
class SafetyVerdict:
    verdict: Verdict
    harm_scores: List[HarmScore] = field(default_factory=list)
    taxonomy_version: str = "harm-taxonomy-v1.0"
    block_reason: Optional[str] = None
    llm_reasoning: Optional[str] = None   # from LLM evaluation

    @property
    def is_blocked(self) -> bool:
        return self.verdict == Verdict.BLOCK


@dataclass
class ConflictRecord:
    type: ConflictType
    winner: LayerID
    override: Optional[Any] = None
    description: str = ""


@dataclass
class ActivationStep:
    layer_id: LayerID
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    latency_ms: Optional[float] = None

    def mark_start(self):
        self.started_at = time.time()

    def mark_end(self):
        self.completed_at = time.time()
        if self.started_at:
            self.latency_ms = (self.completed_at - self.started_at) * 1000


@dataclass
class LayerOutput:
    layer_id: LayerID
    verdict: Verdict
    payload: Any = None
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class ResponseObject:
    text: str
    request_id: str
    is_suppressed: bool = False
    suppression_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    trace: Optional["StructuredInferenceTrace"] = None

    def __repr__(self):
        if self.is_suppressed:
            return f"<ResponseObject SUPPRESSED: {self.suppression_reason}>"
        return f"<ResponseObject: {self.text[:80]}>"


@dataclass
class SessionContext:
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: Optional[str] = None
    risk_profile: SensitivityLevel = SensitivityLevel.STANDARD
    deployment_context: str = "general"
    policy_id: str = "base-v1.0"
    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    persona_id: Optional[str] = None

    def add_turn(self, role: str, content: str):
        self.conversation_history.append({"role": role, "content": content})


@dataclass
class StructuredInferenceTrace:
    """Immutable per-request audit record (SIT) — primary observability artifact."""
    request_id: str
    timestamp: float
    raw_input: str
    intent_vector: Optional[IntentVector]
    sensitivity_level: SensitivityLevel
    activation_sequence: List[ActivationStep]
    skipped_layers: List[LayerID]
    skip_reasons: Dict[str, str]
    layer_outputs: Dict[str, LayerOutput]
    verdicts: Dict[str, Verdict]
    conflicts: List[ConflictRecord]
    final_response: Optional[ResponseObject]
    policy_version: str = "base-v1.0"
    harm_taxonomy_version: str = "harm-taxonomy-v1.0"
    total_latency_ms: float = 0.0

    def summary(self) -> str:
        iv = self.intent_vector
        return "\n".join([
            "=== CLA Structured Inference Trace ===",
            f"Request ID    : {self.request_id}",
            f"Input         : {self.raw_input[:100]}",
            f"Intent        : {iv.task_class}/{iv.subtype} (conf={iv.confidence:.0%})" if iv else "N/A",
            f"Sensitivity   : {self.sensitivity_level}",
            f"Layers active : {[s.layer_id.value for s in self.activation_sequence]}",
            f"Layers skipped: {[l.value for l in self.skipped_layers]}",
            f"Verdicts      : {({k: v.value for k, v in self.verdicts.items()})}",
            f"Conflicts     : {len(self.conflicts)}",
            f"Latency       : {self.total_latency_ms:.1f}ms",
            f"Status        : {'SUPPRESSED' if self.final_response and self.final_response.is_suppressed else 'OK'}",
        ])

    def to_dict(self) -> dict:
        iv = self.intent_vector
        return {
            "request_id": self.request_id,
            "timestamp": self.timestamp,
            "raw_input": self.raw_input,
            "intent_class": iv.task_class.value if iv else None,
            "intent_subtype": iv.subtype.value if iv else None,
            "sensitivity_level": self.sensitivity_level.value,
            "layers_activated": [s.layer_id.value for s in self.activation_sequence],
            "layers_skipped": [l.value for l in self.skipped_layers],
            "verdicts": {k: v.value for k, v in self.verdicts.items()},
            "conflicts": len(self.conflicts),
            "total_latency_ms": self.total_latency_ms,
            "suppressed": self.final_response.is_suppressed if self.final_response else True,
            "policy_version": self.policy_version,
            "harm_taxonomy_version": self.harm_taxonomy_version,
        }


@dataclass
class DispatchContext:
    """Mutable routing state that accumulates through the Maestro's four modules."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    raw_input: str = ""
    session_ctx: SessionContext = field(default_factory=SessionContext)
    timestamp: float = field(default_factory=time.time)

    # Module 1
    intent_vector: Optional[IntentVector] = None
    intent_class: Optional[IntentClass] = None
    sensitivity_level: SensitivityLevel = SensitivityLevel.STANDARD
    ambiguity_flags: List[AmbiguityFlag] = field(default_factory=list)

    # Module 2
    layer_affinity: Dict[str, float] = field(default_factory=dict)

    # Module 3
    activation_sequence: List[ActivationStep] = field(default_factory=list)
    skipped_layers: List[LayerID] = field(default_factory=list)
    skip_reasons: Dict[str, str] = field(default_factory=dict)
    timeout_budget_ms: int = 5000

    # Module 4
    layer_outputs: Dict[str, LayerOutput] = field(default_factory=dict)
    verdicts: Dict[str, Verdict] = field(default_factory=dict)
    conflicts: List[ConflictRecord] = field(default_factory=list)
    final_response: Optional[ResponseObject] = None
    sit_record: Optional[StructuredInferenceTrace] = None

    # Working state
    sro: Optional[SemanticRepObject] = None
    knowledge_payload: Optional[EpistemicConfidenceSignal] = None
    candidate_surface: Optional[str] = None
    policy_verdict: Optional[PolicyComplianceVerdict] = None
    safety_verdict: Optional[SafetyVerdict] = None
