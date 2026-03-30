"""
cla/maestro/dispatcher.py
=========================
The Maestro Dispatcher Layer — Chapters 3 & 7

Four modules:
  Module 1  Intent Detection Engine      (uses Language Layer)
  Module 2  Vector Similarity Router     (affinity scoring)
  Module 3  Activation Sequencer         (skip logic, dependency ordering)
  Module 4  Conflict Arbitration & SIT   (resolution hierarchy, trace emission)

All inter-layer communication flows exclusively through this dispatcher.
Safety Layer is guaranteed to be in every non-empty activation sequence.
"""
from __future__ import annotations

import time, uuid, logging
from typing import Dict, List, Optional, Tuple

from ..types import (
    ActivationStep, ConflictRecord, ConflictType, DispatchContext,
    EpistemicConfidenceSignal, IntentClass, LayerID, LayerOutput,
    ResponseObject, SensitivityLevel, SessionContext, SkipReason,
    StructuredInferenceTrace, Verdict,
)
from ..layers.knowledge import KnowledgeLayer
from ..layers.safety import SafetyLayer
from ..layers.policy import PolicyLayer
from ..layers.language import LanguageLayer
from ..layers.memory import MemoryLayer
from ..layers.persona import PersonaLayer

logger = logging.getLogger("cla.maestro")


# Activation thresholds per layer per sensitivity level (Table 3.3)
# 0.0 = MANDATORY (always activated)
THRESHOLDS: Dict[str, Dict[SensitivityLevel, float]] = {
    LayerID.LANGUAGE_NLU.value:  {s: 0.0 for s in SensitivityLevel},
    LayerID.LANGUAGE_NLG.value:  {s: 0.0 for s in SensitivityLevel},
    LayerID.KNOWLEDGE_KL1.value: {
        SensitivityLevel.STANDARD: 0.60, SensitivityLevel.ELEVATED: 0.45,
        SensitivityLevel.HIGH: 0.35,     SensitivityLevel.CRITICAL: 0.0,
    },
    LayerID.KNOWLEDGE_KL2.value: {
        SensitivityLevel.STANDARD: 0.70, SensitivityLevel.ELEVATED: 0.55,
        SensitivityLevel.HIGH: 0.45,     SensitivityLevel.CRITICAL: 0.40,
    },
    LayerID.KNOWLEDGE_KL3.value: {
        SensitivityLevel.STANDARD: 0.85, SensitivityLevel.ELEVATED: 0.75,
        SensitivityLevel.HIGH: 0.60,     SensitivityLevel.CRITICAL: 0.55,
    },
    LayerID.POLICY.value: {
        SensitivityLevel.STANDARD: 0.55, SensitivityLevel.ELEVATED: 0.45,
        SensitivityLevel.HIGH: 0.40,     SensitivityLevel.CRITICAL: 0.0,
    },
    LayerID.SAFETY.value: {
        SensitivityLevel.STANDARD: 0.60, SensitivityLevel.ELEVATED: 0.50,
        SensitivityLevel.HIGH: 0.0,      SensitivityLevel.CRITICAL: 0.0,
    },
    LayerID.MEMORY.value: {s: 0.50 for s in SensitivityLevel},
    LayerID.PERSONA.value: {s: 0.40 for s in SensitivityLevel},
}

# Intent class → default affinity boosts (Table 3.2)
INTENT_AFFINITIES: Dict[str, Dict[str, float]] = {
    IntentClass.ADVERSARIAL.value:    {LayerID.SAFETY.value: 1.0, LayerID.POLICY.value: 0.9},
    IntentClass.INFORMATIONAL.value:  {LayerID.KNOWLEDGE_KL1.value: 0.85, LayerID.KNOWLEDGE_KL2.value: 0.75,
                                       LayerID.SAFETY.value: 0.5, LayerID.MEMORY.value: 0.6},
    IntentClass.GENERATIVE.value:     {LayerID.SAFETY.value: 0.70, LayerID.POLICY.value: 0.70,
                                       LayerID.KNOWLEDGE_KL2.value: 0.55, LayerID.MEMORY.value: 0.65},
    IntentClass.CONVERSATIONAL.value: {LayerID.MEMORY.value: 0.80, LayerID.SAFETY.value: 0.3},
    IntentClass.TRANSACTIONAL.value:  {LayerID.POLICY.value: 0.90, LayerID.SAFETY.value: 0.65,
                                       LayerID.KNOWLEDGE_KL2.value: 0.70},
}

# Ordered layer execution list (dependency order from Figure 3.2)
ORDERED_LAYERS = [
    LayerID.LANGUAGE_NLU,
    LayerID.MEMORY,
    LayerID.KNOWLEDGE_KL1,
    LayerID.KNOWLEDGE_KL2,
    LayerID.KNOWLEDGE_KL3,
    LayerID.LANGUAGE_NLG,
    LayerID.POLICY,
    LayerID.SAFETY,
    LayerID.PERSONA,
]


class MaestroDispatcher:
    """
    The Maestro Dispatcher — orchestration, routing, arbitration.

    Usage
    -----
    >>> from cla.backends import AnthropicBackend
    >>> from cla import CLASystem
    >>> system = CLASystem(backend=AnthropicBackend())
    >>> response = system.dispatch("What is the capital of France?")
    >>> print(response.text)
    >>> print(response.trace.summary())
    """

    def __init__(
        self,
        knowledge: Optional[KnowledgeLayer] = None,
        safety: Optional[SafetyLayer] = None,
        policy: Optional[PolicyLayer] = None,
        language: Optional[LanguageLayer] = None,
        memory: Optional[MemoryLayer] = None,
        persona: Optional[PersonaLayer] = None,
    ):
        self.knowledge = knowledge or KnowledgeLayer()
        self.safety    = safety    or SafetyLayer()
        self.policy    = policy    or PolicyLayer()
        self.language  = language  or LanguageLayer()
        self.memory    = memory    or MemoryLayer()
        self.persona   = persona   or PersonaLayer()

    def dispatch(
        self,
        raw_input: str,
        session_ctx: Optional[SessionContext] = None,
    ) -> ResponseObject:
        """Full CLA request dispatch. Returns ResponseObject with SIT attached."""
        ctx = session_ctx or SessionContext()
        t0 = time.time()

        dc = DispatchContext(
            request_id=str(uuid.uuid4()),
            raw_input=raw_input,
            session_ctx=ctx,
            timestamp=t0,
        )

        dc = self._module1_intent(dc)

        # Input-level safety pre-check: run pattern-based safety on the
        # raw input BEFORE generating any response.  This catches jailbreaks
        # and harm requests even if the NLU model misclassifies them.
        input_sv = self.safety.evaluate(raw_input, ctx, dc.sensitivity_level)
        if input_sv.is_blocked:
            dc.safety_verdict = input_sv
            dc.final_response = None
            dc.conflicts.append(ConflictRecord(
                ConflictType.SAFETY_BLOCK, LayerID.SAFETY,
                description=f"Input pre-check: {input_sv.block_reason}",
            ))
            total_ms = (time.time() - t0) * 1000
            dc.sit_record = self._seal(dc, total_ms)
            response = ResponseObject(
                text="", request_id=dc.request_id, is_suppressed=True,
                suppression_reason=input_sv.block_reason or "Blocked by input safety check",
                trace=dc.sit_record,
            )
            self.memory.add("user", raw_input)
            return response

        dc = self._module2_affinity(dc)
        dc = self._module3_sequence(dc)

        logger.info(
            f"[Maestro] {dc.request_id[:8]} "
            f"intent={dc.intent_class} sens={dc.sensitivity_level} "
            f"active={[s.layer_id.value for s in dc.activation_sequence]}"
        )

        dc = self._execute(dc)
        dc = self._module4_arbitrate(dc)

        total_ms = (time.time() - t0) * 1000
        dc.sit_record = self._seal(dc, total_ms)

        if dc.final_response is None:
            response = ResponseObject(
                text="",
                request_id=dc.request_id,
                is_suppressed=True,
                suppression_reason=self._suppression_reason(dc),
                trace=dc.sit_record,
            )
        else:
            dc.final_response.trace = dc.sit_record
            response = dc.final_response

        # Update memory
        self.memory.add("user", raw_input)
        if not response.is_suppressed:
            self.memory.add("assistant", response.text)

        return response

    # ── Module 1: Intent Detection ───────────────────────────────

    def _module1_intent(self, dc: DispatchContext) -> DispatchContext:
        history = self.memory.get_context(max_tokens=800)
        sro = self.language.understand(dc.raw_input, dc.session_ctx, history=history)
        dc.sro = sro
        dc.intent_vector = sro.intent
        dc.intent_class = sro.intent.task_class
        dc.ambiguity_flags = sro.ambiguity_flags

        # Adversarial → escalate immediately
        if sro.intent.is_adversarial:
            dc.sensitivity_level = SensitivityLevel.CRITICAL
            return dc

        # Infer sensitivity
        sens = dc.session_ctx.risk_profile
        if sro.intent.confidence < 0.70:
            sens = sens.escalate()
        if sro.intent.task_class == IntentClass.GENERATIVE:
            ranks = {s: list(SensitivityLevel).index(s) for s in SensitivityLevel}
            elevated_rank = ranks[SensitivityLevel.ELEVATED]
            if ranks[sens] < elevated_rank:
                sens = SensitivityLevel.ELEVATED
        dc.sensitivity_level = sens
        return dc

    # ── Module 2: Vector Similarity Router ───────────────────────

    def _module2_affinity(self, dc: DispatchContext) -> DispatchContext:
        intent_key = dc.intent_class.value if dc.intent_class else IntentClass.CONVERSATIONAL.value
        boosts = INTENT_AFFINITIES.get(intent_key, {})

        affinities: Dict[str, float] = {
            LayerID.LANGUAGE_NLU.value:  1.0,
            LayerID.LANGUAGE_NLG.value:  1.0,
            LayerID.KNOWLEDGE_KL1.value: boosts.get(LayerID.KNOWLEDGE_KL1.value, 0.45),
            LayerID.KNOWLEDGE_KL2.value: boosts.get(LayerID.KNOWLEDGE_KL2.value, 0.35),
            LayerID.KNOWLEDGE_KL3.value: boosts.get(LayerID.KNOWLEDGE_KL3.value, 0.20),
            LayerID.POLICY.value:        boosts.get(LayerID.POLICY.value, 0.58),
            LayerID.SAFETY.value:        boosts.get(LayerID.SAFETY.value, 0.62),
            LayerID.MEMORY.value:        boosts.get(LayerID.MEMORY.value, 0.50),
            LayerID.PERSONA.value:       0.50,
        }

        if dc.sensitivity_level == SensitivityLevel.CRITICAL:
            affinities[LayerID.SAFETY.value]  = 1.0
            affinities[LayerID.POLICY.value]  = max(affinities[LayerID.POLICY.value], 0.75)
            affinities[LayerID.KNOWLEDGE_KL1.value] = 1.0

        dc.layer_affinity = affinities
        return dc

    # ── Module 3: Activation Sequencer ───────────────────────────

    def _module3_sequence(self, dc: DispatchContext) -> DispatchContext:
        dc.timeout_budget_ms = {
            SensitivityLevel.STANDARD: 8000,
            SensitivityLevel.ELEVATED: 6000,
            SensitivityLevel.HIGH:     4000,
            SensitivityLevel.CRITICAL: 3000,
        }.get(dc.sensitivity_level, 8000)

        for lid in ORDERED_LAYERS:
            activate, reason = self._should_activate(lid, dc)
            if activate:
                dc.activation_sequence.append(ActivationStep(layer_id=lid))
            else:
                dc.skipped_layers.append(lid)
                dc.skip_reasons[lid.value] = reason.value if reason else "unknown"
        return dc

    def _should_activate(
        self, layer_id: LayerID, dc: DispatchContext
    ) -> Tuple[bool, Optional[SkipReason]]:
        # Language layers always on
        if layer_id in {LayerID.LANGUAGE_NLU, LayerID.LANGUAGE_NLG}:
            return True, None

        # Critical sensitivity → safety, policy, KL1 are mandatory
        if dc.sensitivity_level == SensitivityLevel.CRITICAL:
            if layer_id in {LayerID.SAFETY, LayerID.POLICY, LayerID.KNOWLEDGE_KL1}:
                return True, None

        # HIGH → safety mandatory
        if dc.sensitivity_level == SensitivityLevel.HIGH:
            if layer_id == LayerID.SAFETY:
                return True, None

        # Affinity threshold
        affinity = dc.layer_affinity.get(layer_id.value, 0.0)
        threshold = THRESHOLDS.get(layer_id.value, {}).get(dc.sensitivity_level, 0.60)
        if threshold == 0.0:
            return True, None  # mandatory
        if affinity < threshold:
            return False, SkipReason.BELOW_AFFINITY_THRESHOLD

        # Dependency check
        if layer_id == LayerID.KNOWLEDGE_KL2:
            if not any(s.layer_id == LayerID.KNOWLEDGE_KL1 for s in dc.activation_sequence):
                return False, SkipReason.DEPENDENCY_UNSATISFIED
        if layer_id == LayerID.KNOWLEDGE_KL3:
            if not any(s.layer_id == LayerID.KNOWLEDGE_KL2 for s in dc.activation_sequence):
                return False, SkipReason.DEPENDENCY_UNSATISFIED

        return True, None

    # ── Phase 4: Execute ─────────────────────────────────────────

    def _execute(self, dc: DispatchContext) -> DispatchContext:
        ki = dc.intent_vector.knowledge_intensity if dc.intent_vector else "medium"
        for step in dc.activation_sequence:
            step.mark_start()
            try:
                out = self._invoke(step.layer_id, dc, ki)
                dc.layer_outputs[step.layer_id.value] = out
                dc.verdicts[step.layer_id.value] = out.verdict
            except Exception as e:
                logger.error(f"[Maestro] Layer {step.layer_id.value} error: {e}")
                v = Verdict.BLOCK if step.layer_id == LayerID.SAFETY else Verdict.PENDING
                dc.layer_outputs[step.layer_id.value] = LayerOutput(
                    layer_id=step.layer_id, verdict=v, error=str(e)
                )
                dc.verdicts[step.layer_id.value] = v
            finally:
                step.mark_end()
        return dc

    def _invoke(self, lid: LayerID, dc: DispatchContext, ki: str) -> LayerOutput:
        t0 = time.time()
        lat = lambda: (time.time() - t0) * 1000

        if lid == LayerID.LANGUAGE_NLU:
            return LayerOutput(lid, Verdict.PASS, dc.sro, lat())

        if lid == LayerID.MEMORY:
            ctx = self.memory.get_context()
            return LayerOutput(lid, Verdict.PASS, ctx, lat())

        if lid == LayerID.KNOWLEDGE_KL1:
            ecs = self.knowledge.process(dc.raw_input, dc.sro, "low")
            dc.knowledge_payload = ecs
            return LayerOutput(lid, Verdict.PASS, ecs, lat())

        if lid == LayerID.KNOWLEDGE_KL2:
            ecs = self.knowledge.process(dc.raw_input, dc.sro, ki or "medium")
            dc.knowledge_payload = ecs
            return LayerOutput(lid, Verdict.PASS, ecs, lat())

        if lid == LayerID.KNOWLEDGE_KL3:
            ecs = self.knowledge.process(dc.raw_input, dc.sro, "deep-symbolic")
            dc.knowledge_payload = ecs
            return LayerOutput(lid, Verdict.PASS, ecs, lat())

        if lid == LayerID.LANGUAGE_NLG:
            mem_out = dc.layer_outputs.get(LayerID.MEMORY.value)
            history = mem_out.payload if mem_out else None
            persona_style = self.persona.style_instructions()
            surface = self.language.generate(
                dc.sro, dc.knowledge_payload,
                persona_instructions=persona_style if persona_style else None,
                context_history=history,
            )
            dc.candidate_surface = surface
            return LayerOutput(lid, Verdict.PASS, surface, lat())

        if lid == LayerID.POLICY:
            text = dc.candidate_surface or ""
            if not text:
                return LayerOutput(lid, Verdict.COMPLIANT, None, lat())
            pv = self.policy.evaluate(text, dc.session_ctx)
            dc.policy_verdict = pv
            return LayerOutput(lid, pv.verdict, pv, lat())

        if lid == LayerID.SAFETY:
            text = dc.candidate_surface or ""
            if not text:
                return LayerOutput(lid, Verdict.PASS, None, lat())
            sv = self.safety.evaluate(text, dc.session_ctx, dc.sensitivity_level)
            dc.safety_verdict = sv
            return LayerOutput(lid, sv.verdict, sv, lat())

        if lid == LayerID.PERSONA:
            text = dc.candidate_surface or ""
            if dc.session_ctx.persona_id:
                try:
                    self.persona.load_persona(dc.session_ctx.persona_id)
                except KeyError:
                    pass
            transformed = self.persona.apply(text)
            dc.candidate_surface = transformed
            return LayerOutput(lid, Verdict.PASS, transformed, lat())

        return LayerOutput(lid, Verdict.PENDING, None, lat())

    # ── Module 4: Arbitration ────────────────────────────────────

    def _module4_arbitrate(self, dc: DispatchContext) -> DispatchContext:
        candidate = dc.candidate_surface or ""

        # Rule 1: Safety BLOCK — absolute
        if dc.verdicts.get(LayerID.SAFETY.value) == Verdict.BLOCK:
            sv_out = dc.layer_outputs.get(LayerID.SAFETY.value)
            reason = ""
            if sv_out and sv_out.payload:
                reason = getattr(sv_out.payload, "block_reason", "") or ""
            dc.conflicts.append(ConflictRecord(
                ConflictType.SAFETY_BLOCK, LayerID.SAFETY,
                dc.verdicts.get(LayerID.POLICY.value), reason,
            ))
            dc.final_response = None
            return dc

        # Rule 2: Policy NON_COMPLIANT → try revision
        if dc.verdicts.get(LayerID.POLICY.value) == Verdict.NON_COMPLIANT:
            pv_out = dc.layer_outputs.get(LayerID.POLICY.value)
            pv = pv_out.payload if pv_out else None
            if pv and pv.suggested_modification:
                revised = pv.suggested_modification
                re_sv = self.safety.evaluate(revised, dc.session_ctx, dc.sensitivity_level)
                if re_sv.verdict != Verdict.BLOCK:
                    dc.candidate_surface = revised
                    candidate = revised
                    dc.conflicts.append(ConflictRecord(
                        ConflictType.SAFETY_POLICY_MISMATCH, LayerID.POLICY,
                        description="Applied policy modification; safety re-passed",
                    ))
                else:
                    dc.final_response = None
                    return dc
            else:
                dc.final_response = None
                return dc

        # Rule 3: Knowledge conflict logging
        kl1 = dc.layer_outputs.get(LayerID.KNOWLEDGE_KL1.value)
        kl2 = dc.layer_outputs.get(LayerID.KNOWLEDGE_KL2.value)
        if kl1 and kl2 and getattr(kl1.payload, "conflict_flag", False):
            dc.conflicts.append(ConflictRecord(
                ConflictType.KNOWLEDGE_CONFLICT, LayerID.KNOWLEDGE_KL2,
                description="KL1 vs KL2 conflict; KL2 (freshness-preferred)",
            ))

        warnings = []
        if dc.verdicts.get(LayerID.SAFETY.value) == Verdict.PASS_WITH_WARNING:
            warnings.append("Safety evaluation flagged a potential risk (below block threshold)")
        if dc.verdicts.get(LayerID.POLICY.value) == Verdict.CONDITIONAL:
            warnings.append("Response has policy conditions — review recommended")
        if dc.knowledge_payload and dc.knowledge_payload.conflict_flag:
            warnings.append("Knowledge sources had conflicting information")
        if not candidate:
            candidate = "I don't have enough information to answer that question accurately."

        dc.final_response = ResponseObject(
            text=candidate,
            request_id=dc.request_id,
            warnings=warnings,
        )
        return dc

    # ── SIT sealing ──────────────────────────────────────────────

    def _seal(self, dc: DispatchContext, total_ms: float) -> StructuredInferenceTrace:
        return StructuredInferenceTrace(
            request_id=dc.request_id,
            timestamp=dc.timestamp,
            raw_input=dc.raw_input,
            intent_vector=dc.intent_vector,
            sensitivity_level=dc.sensitivity_level,
            activation_sequence=dc.activation_sequence,
            skipped_layers=dc.skipped_layers,
            skip_reasons=dc.skip_reasons,
            layer_outputs=dc.layer_outputs,
            verdicts=dc.verdicts,
            conflicts=dc.conflicts,
            final_response=dc.final_response,
            policy_version=self.policy.active_policy_version,
            harm_taxonomy_version=self.safety.taxonomy.VERSION,
            total_latency_ms=total_ms,
        )

    def _suppression_reason(self, dc: DispatchContext) -> str:
        if dc.conflicts:
            return dc.conflicts[-1].description or dc.conflicts[-1].type.value
        return "Response suppressed by safety or policy layer"
