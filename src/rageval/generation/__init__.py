"""Generation package."""

from rageval.generation.base import GenerationRequest, GenerationResult, LLMProvider
from rageval.generation.context import SYSTEM_PROMPT, ContextBuilder
from rageval.generation.grounded import GroundedGenerator
from rageval.generation.providers import (
    ExtractiveLLMProvider,
    OpenAICompatibleLLMProvider,
    make_llm_provider,
)
from rageval.generation.service import RAGPipeline

__all__ = [
    "SYSTEM_PROMPT",
    "ContextBuilder",
    "ExtractiveLLMProvider",
    "GenerationRequest",
    "GenerationResult",
    "GroundedGenerator",
    "LLMProvider",
    "OpenAICompatibleLLMProvider",
    "RAGPipeline",
    "make_llm_provider",
]
