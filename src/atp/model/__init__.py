"""Inference: backend-neutral interface, vLLM server backend (primary), Transformers backend (reference/fallback)."""
from .interfaces import GenerationRequest, GenerationResult, Generator, MockGenerator, SamplingConfig  # noqa: F401
