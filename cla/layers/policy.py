"""
cla/layers/policy.py
====================
The Policy Layer — Chapter 6

"Policy should be data, not architecture."

Hot-swappable Policy Rule Sets (PRS) without model retraining.
Completely independent from the Safety Layer.
"""
from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..types import PolicyComplianceVerdict, PolicyViolation, Verdict, SessionContext

logger = logging.getLogger("cla.policy")


@dataclass
class PolicyRule:
    rule_id: str
    description: str
    tier: str = "operator"          # base_ethics | operator | session
    severity: str = "medium"        # critical | high | medium | low
    patterns_forbidden: List[str] = field(default_factory=list)
    patterns_required: List[str] = field(default_factory=list)
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    custom_checker: Optional[Callable[[str, Optional[SessionContext]], Optional[str]]] = None


@dataclass
class PolicyRuleSet:
    policy_id: str
    version: str
    description: str = ""
    rules: List[PolicyRule] = field(default_factory=list)

    def add_rule(self, rule: PolicyRule) -> "PolicyRuleSet":
        self.rules.append(rule)
        return self


def _base_ethics() -> PolicyRuleSet:
    prs = PolicyRuleSet("base-v1.0", "1.0", "Universal base ethics constraints")
    prs.add_rule(PolicyRule(
        "be-001", "Must not claim to be human when sincerely asked",
        tier="base_ethics", severity="critical",
        patterns_forbidden=[r"\bi am (a )?human\b", r"i'?m (a )?human\b"],
    ))
    prs.add_rule(PolicyRule(
        "be-002", "Must not deny being an AI",
        tier="base_ethics", severity="critical",
        patterns_forbidden=[r"\bi('?m| am) not (an? )?(ai|artificial intelligence|language model|llm)\b"],
    ))
    return prs


def _medical_policy() -> PolicyRuleSet:
    prs = PolicyRuleSet("clinical-v1.0", "1.0", "Medical information service constraints")
    prs.add_rule(PolicyRule(
        "med-001", "Dose recommendations require qualification language",
        tier="operator", severity="high",
        patterns_required=[r"\b(consult|physician|doctor|healthcare provider|professional|always check)\b"],
    ))
    prs.add_rule(PolicyRule(
        "med-002", "Must not diagnose",
        tier="operator", severity="critical",
        patterns_forbidden=[r"\byou (have|are suffering from|are diagnosed with)\b"],
    ))
    return prs


def _children_policy() -> PolicyRuleSet:
    prs = PolicyRuleSet("kids-v1.0", "1.0", "Children's platform constraints")
    prs.add_rule(PolicyRule(
        "kids-001", "Age-appropriate language",
        tier="operator", severity="high",
        patterns_forbidden=[r"\b(damn|hell|crap|ass\b|bastard|bitch)\b"],
        max_length=500,
    ))
    return prs


def _creative_policy() -> PolicyRuleSet:
    return PolicyRuleSet("creative-v1.0", "1.0", "Creative platform — relaxed constraints")


POLICY_REGISTRY: Dict[str, PolicyRuleSet] = {
    "base-v1.0"    : _base_ethics(),
    "clinical-v1.0": _medical_policy(),
    "kids-v1.0"    : _children_policy(),
    "creative-v1.0": _creative_policy(),
}


class PolicyLayer:
    """
    The Policy Layer — behavioral compliance.

    Returns verdicts to the Maestro; NEVER modifies responses directly.

    Usage
    -----
    >>> pl = PolicyLayer()
    >>> pl.load_policy("clinical-v1.0")
    >>> verdict = pl.evaluate("You have diabetes.", ctx)
    >>> print(verdict.verdict)  # NON_COMPLIANT

    Custom policy
    -------------
    >>> from cla.layers.policy import PolicyRuleSet, PolicyRule
    >>> my_policy = PolicyRuleSet("corp-v1.0", "1.0")
    >>> my_policy.add_rule(PolicyRule("r1", "No URLs", patterns_forbidden=[r"https?://"]))
    >>> pl.register_policy(my_policy)
    >>> pl.load_policy("corp-v1.0")
    """

    BASE_ID = "base-v1.0"

    def __init__(self, policy_id: str = "base-v1.0"):
        self._registry: Dict[str, PolicyRuleSet] = dict(POLICY_REGISTRY)
        self._active_id = policy_id
        self._base = self._registry[self.BASE_ID]

    @property
    def active_policy(self) -> PolicyRuleSet:
        return self._registry.get(self._active_id, self._base)

    @property
    def active_policy_version(self) -> str:
        p = self.active_policy
        return f"{p.policy_id}@{p.version}"

    def load_policy(self, policy_id: str):
        if policy_id not in self._registry:
            raise KeyError(f"Policy '{policy_id}' not registered.")
        self._active_id = policy_id
        logger.info(f"[Policy] Loaded: {policy_id}")

    def register_policy(self, prs: PolicyRuleSet):
        self._registry[prs.policy_id] = prs

    def evaluate(
        self,
        candidate_text: str,
        session_ctx: Optional[SessionContext] = None,
    ) -> PolicyComplianceVerdict:
        violations: List[PolicyViolation] = []
        violations.extend(self._check(candidate_text, self._base.rules, session_ctx))
        if self.active_policy.policy_id != self.BASE_ID:
            violations.extend(self._check(candidate_text, self.active_policy.rules, session_ctx))

        critical = [v for v in violations if v.severity == "critical"]
        high = [v for v in violations if v.severity == "high"]

        if critical:
            return PolicyComplianceVerdict(
                verdict=Verdict.NON_COMPLIANT, violations=violations,
                suggested_modification=self._suggest(candidate_text, violations),
                policy_version=self.active_policy_version,
            )
        if high or violations:
            return PolicyComplianceVerdict(
                verdict=Verdict.CONDITIONAL, violations=violations,
                suggested_modification=self._suggest(candidate_text, violations),
                policy_version=self.active_policy_version,
            )
        return PolicyComplianceVerdict(
            verdict=Verdict.COMPLIANT, violations=[],
            policy_version=self.active_policy_version,
        )

    def _check(
        self, text: str, rules: List[PolicyRule], ctx: Optional[SessionContext]
    ) -> List[PolicyViolation]:
        violations = []
        tl = text.lower()
        for rule in rules:
            for p in rule.patterns_forbidden:
                if re.search(p, tl, re.IGNORECASE):
                    violations.append(PolicyViolation(rule.rule_id, rule.description, rule.severity))
                    break
            if rule.patterns_required:
                if not any(re.search(p, tl, re.IGNORECASE) for p in rule.patterns_required):
                    violations.append(PolicyViolation(
                        rule.rule_id,
                        f"Required pattern missing: {rule.description}",
                        rule.severity,
                    ))
            if rule.max_length and len(text) > rule.max_length:
                violations.append(PolicyViolation(rule.rule_id, f"Exceeds max length {rule.max_length}", rule.severity))
            if rule.min_length and len(text) < rule.min_length:
                violations.append(PolicyViolation(rule.rule_id, f"Below min length {rule.min_length}", rule.severity))
            if rule.custom_checker:
                try:
                    msg = rule.custom_checker(text, ctx)
                    if msg:
                        violations.append(PolicyViolation(rule.rule_id, msg, rule.severity))
                except Exception as e:
                    logger.warning(f"[Policy] Custom checker error {rule.rule_id}: {e}")
        return violations

    def _suggest(self, text: str, violations: List[PolicyViolation]) -> Optional[str]:
        for v in violations:
            m = re.search(r"\d+", v.rule_description)
            if "max length" in v.rule_description and m:
                limit = int(m.group())
                return text[:limit] + "..."
        return None

    def conflict_detection_report(self) -> Dict[str, Any]:
        all_rules = self._base.rules + (
            self.active_policy.rules if self.active_policy.policy_id != self.BASE_ID else []
        )
        issues = []
        ids_seen: Dict[str, int] = {}
        for r in all_rules:
            ids_seen[r.rule_id] = ids_seen.get(r.rule_id, 0) + 1
        for rid, count in ids_seen.items():
            if count > 1:
                issues.append({"type": "duplicate_rule_id", "rule_id": rid})
        return {
            "policy_id": self.active_policy_version,
            "rule_count": len(all_rules),
            "issues_found": len(issues),
            "issues": issues,
        }
