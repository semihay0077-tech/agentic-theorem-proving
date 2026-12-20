"""Backend-neutral generation interface shared by the vLLM (primary) and Hugging Face (reference) backends.

Design constraints carried into Stage 3:
  * one request = one model call of one episode; episodes stay sequential, many episodes run concurrently
    (continuous batching in vLLM, D-02);
  * every request carries an explicit per-call sampling seed (common random numbers, D-12) and a hard
    `max_new_tokens` set by the episode budget manager;
  * generated-token counts come from returned token ids, never from re-tokenising text;
  * precision, context length, batch size, temperature and budgets are NOT fixed here (D-03, D-08, D-11).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol, Sequence


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float
    top_p: float
    top_k: int | None = None


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str                    # unique: <unit_id>:<call_index>
    messages: tuple[tuple[str, str], ...]   # chat turns (role, content); rendered with the model's chat template
    max_new_tokens: int
    seed: int
    sampling: SamplingConfig

    def prompt_hash(self) -> str:
        h = hashlib.sha256()
        for role, content in self.messages:
            h.update(role.encode()); h.update(b"\x00"); h.update(content.encode("utf-8")); h.update(b"\x01")
        return h.hexdigest()


@dataclass
class GenerationResult:
    request_id: str
    text: str
    output_token_ids: list[int]
    input_tokens: int
    finish_reason: str                 # "stop" | "length" | "error"
    gpu_seconds: float = 0.0
    backend: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def generated_tokens(self) -> int:
        return len(self.output_token_ids)


class Generator(Protocol):
    name: str

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        """Generate for independent requests (may be batched). Order of results matches requests."""
        ...

    def describe(self) -> dict:
        """Backend, versions, model revision, precision, device — written into manifests."""
        ...


class MockGenerator:
    """Deterministic CPU generator for tests and dry runs: returns scripted outputs or an echo."""

    name = "mock"

    def __init__(self, scripted: dict[str, str] | None = None):
        self.scripted = scripted or {}
        self.calls: list[GenerationRequest] = []

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        out = []
        for r in requests:
            self.calls.append(r)
            text = self.scripted.get(r.request_id, f"```lean4\n-- mock output seed={r.seed}\n```")
            toks = list(range(min(len(text.split()), r.max_new_tokens)))
            out.append(GenerationResult(request_id=r.request_id, text=text, output_token_ids=toks,
                                        input_tokens=sum(len(c.split()) for _, c in r.messages),
                                        finish_reason="length" if len(toks) >= r.max_new_tokens else "stop",
                                        backend=self.name))
        return out

    def describe(self) -> dict:
        return {"backend": self.name}
