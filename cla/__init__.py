"""
CLA — Clean Layer Architecture Python Library
==============================================
Based on "Clean Layer Architecture: A Modular Approach to Artificial
Intelligence Systems" by Dr. Mohamed Sarhan (2026).

Quick Start
-----------
    from cla import CLASystem
    from cla.backends import AnthropicBackend   # or OpenAI, Ollama, Custom

    backend = AnthropicBackend()                 # reads ANTHROPIC_API_KEY
    system = CLASystem(backend=backend)

    system.add_document("Physics", "Water boils at 100°C at standard pressure.")
    system.add_fact("creator of Python", "Guido van Rossum")

    response = system.dispatch("Who created Python?")
    print(response.text)
    print(response.trace.summary())

Backends
--------
    AnthropicBackend   claude-haiku, claude-sonnet, claude-opus
    OpenAIBackend      gpt-4o-mini, gpt-4o — also: Together, Groq, Azure, LM Studio
    OllamaBackend      llama3.2, mistral, phi3 — any local Ollama model
    CustomBackend      wrap any callable(prompt) -> str

Advanced Features
-----------------
    from cla.advanced.distillation import DistillationEngine
    from cla.advanced.fractal import FractalKnowledgeMicro
    from cla.testing.red_team import RedTeamSuite, CLAInspector
"""
from .system import CLASystem
from .backends import (
    LLMBackend,
    AnthropicBackend,
    OpenAIBackend,
    OllamaBackend,
    CustomBackend,
    BackendResponse,
    NullBackend,
)
from .types import (
    DispatchContext,
    IntentClass,
    IntentSubtype,
    SensitivityLevel,
    Verdict,
    StructuredInferenceTrace,
    EpistemicConfidenceSignal,
    PolicyComplianceVerdict,
    SafetyVerdict,
    SemanticRepObject,
    LayerID,
    SkipReason,
    ConflictRecord,
    ConflictType,
    ResponseObject,
    SessionContext,
    HarmDomain,
    HarmSeverity,
)
from .layers import (
    KnowledgeLayer,
    SafetyLayer,
    PolicyLayer,
    PolicyRuleSet,
    PolicyRule,
    LanguageLayer,
    MemoryLayer,
    PersonaLayer,
    PersonaConfig,
    HarmRule,
    HarmTaxonomy,
)
from .maestro.dispatcher import MaestroDispatcher

__version__ = "1.0.0"
__all__ = [
    # Main facade
    "CLASystem",
    # Backends
    "LLMBackend", "AnthropicBackend", "OpenAIBackend",
    "OllamaBackend", "CustomBackend", "BackendResponse", "NullBackend",
    # Layers
    "MaestroDispatcher", "KnowledgeLayer", "SafetyLayer",
    "PolicyLayer", "PolicyRuleSet", "PolicyRule",
    "LanguageLayer", "MemoryLayer", "PersonaLayer", "PersonaConfig",
    "HarmRule", "HarmTaxonomy",
    # Types
    "DispatchContext", "IntentClass", "IntentSubtype",
    "SensitivityLevel", "Verdict",
    "StructuredInferenceTrace", "EpistemicConfidenceSignal",
    "PolicyComplianceVerdict", "SafetyVerdict", "SemanticRepObject",
    "LayerID", "SkipReason", "ConflictRecord", "ConflictType",
    "ResponseObject", "SessionContext", "HarmDomain", "HarmSeverity",
]
