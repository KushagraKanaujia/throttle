"""Shared names for the serving stacks and API providers Throttle treats equally.

v0.9.0 features (tool call health, self-hosting pack, prompt adaptation, drift
watch) all need the same list of targets. Keeping it in one module means no
feature quietly supports fewer stacks than another.

Nothing here touches the network. Feature modules own detection and probing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

PROVIDERS: tuple[str, ...] = ("openai", "anthropic")
STACKS: tuple[str, ...] = ("vllm", "sglang", "ollama", "lmdeploy")
TARGETS: tuple[str, ...] = PROVIDERS + STACKS


@dataclass(frozen=True)
class StackInfo:
    """Static facts about one self-hosted serving stack."""

    name: str
    display: str
    default_port: int
    chat_path: str
    # Server flags that turn on OpenAI-style tool calling. Empty means tool
    # calling works without a flag (Ollama).
    tool_flags: tuple[str, ...] = ()
    # Flag that names the tool call parser, when the stack needs one.
    parser_flag: str | None = None
    docs: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)


STACK_INFO: Mapping[str, StackInfo] = {
    "vllm": StackInfo(
        name="vllm", display="vLLM", default_port=8000, chat_path="/v1/chat/completions",
        tool_flags=("--enable-auto-tool-choice",), parser_flag="--tool-call-parser",
        docs="https://docs.vllm.ai/en/latest/features/tool_calling/",  # flags verified 2026-12-09 at this page
    ),
    "sglang": StackInfo(
        name="sglang", display="SGLang", default_port=30000, chat_path="/v1/chat/completions",
        parser_flag="--tool-call-parser",
        docs="https://docs.sglang.io/docs/advanced_features/tool_parser",  # verified 2026-12-09; SGLang has no --enable-auto-tool-choice
    ),
    "ollama": StackInfo(
        name="ollama", display="Ollama", default_port=11434, chat_path="/v1/chat/completions",
        docs="https://github.com/ollama/ollama/blob/main/docs/template.mdx",  # .Tools template node; verified 2026-12-09
        notes=("tool calling depends on the model's template; Ollama rejects tools (\"does not support tools\") for models whose template or parser has no tools support",),
    ),
    "lmdeploy": StackInfo(
        name="lmdeploy", display="LMDeploy", default_port=23333, chat_path="/v1/chat/completions",
        parser_flag="--tool-call-parser",
        docs="https://lmdeploy.readthedocs.io/en/latest/llm/api_server_tools.html",  # verified 2026-12-09
    ),
}


def is_target(name: str) -> bool:
    return name in TARGETS


def stack_info(name: str) -> StackInfo:
    """Return the :class:`StackInfo` for a stack name, case-insensitive."""
    key = name.strip().lower()
    if key not in STACK_INFO:
        raise KeyError(f"unknown serving stack {name!r}; expected one of {', '.join(STACKS)}")
    return STACK_INFO[key]
