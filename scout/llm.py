"""Groq LLM factories for structured output and tool-bound calls."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from scout import config
from scout.adzuna import search_jobs


def chat(model: str, max_tokens: int = config.LLM_MAX_TOKENS) -> ChatGroq:
    """Create a configured ChatGroq client without combining tools and structured output."""
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": max_tokens,
        "max_retries": config.LLM_MAX_RETRIES,
        "timeout": config.LLM_TIMEOUT_S,
    }
    if config.GROQ_API_KEY:
        kwargs["api_key"] = config.GROQ_API_KEY
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"
    return ChatGroq(**kwargs)


def structured(
    schema: type[BaseModel],
    primary: str,
    backup: str | None = None,
    max_tokens: int = config.LLM_MAX_TOKENS,
) -> Runnable[Any, Any]:
    """Return a strict json_schema runnable with optional model fallback."""
    mk = lambda m: chat(m, max_tokens=max_tokens).with_structured_output(
        schema,
        method="json_schema",
        strict=True,
    )
    primary_chain = mk(primary)
    if backup and backup != primary:
        return primary_chain.with_fallbacks([mk(backup)])
    return primary_chain


def tool_llm(
    tools: list[Any] | None = None,
    model: str | None = None,
    max_tokens: int = config.LLM_MAX_TOKENS,
) -> Runnable[Any, Any]:
    """Return a tool-bound ChatGroq runnable (never paired with structured output)."""
    active_tools = list(tools) if tools is not None else [search_jobs]
    return chat(model or config.MODEL_FAST, max_tokens=max_tokens).bind_tools(active_tools)
