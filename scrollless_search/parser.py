"""Natural language -> SearchIntent.

Free by default: uses Groq's free tier (tool calling) when GROQ_API_KEY is set, Anthropic if
ANTHROPIC_API_KEY is set, and otherwise (or on any failure) a rule-based parser.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from .intent import INTENT_SCHEMA, SearchIntent
from .rules import heuristic_intent

log = logging.getLogger(__name__)

GROQ_MODEL = os.getenv("SCROLLLESS_GROQ_MODEL", "llama-3.3-70b-versatile")
ANTHROPIC_MODEL = os.getenv("SCROLLLESS_LLM_MODEL", "claude-haiku-5-5")
TOOL_NAME = "extract_search_intent"
TOOL_DESC = "Record the structured filters and semantic description for a movie search."
SYSTEM_PROMPT = (
    "You convert a movie request into structured search filters by calling the "
    f"{TOOL_NAME} tool. Only set a filter when the user clearly stated it; leave it "
    "null/empty otherwise. Never invent constraints. Put the mood/plot/theme part of "
    "the request in semantic_query."
)


def _make_client():
    """Pick a free-first provider from the environment. Returns None when no key is set."""
    if os.getenv("GROQ_API_KEY"):
        from groq import Groq
        return Groq()
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        return anthropic.Anthropic()
    return None


def _call_groq(client, query: str, model: str) -> dict | None:
    resp = client.chat.completions.create(
        model=model, max_tokens=400, temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}],
        tools=[{"type": "function", "function": {"name": TOOL_NAME, "description": TOOL_DESC,
                                                 "parameters": INTENT_SCHEMA}}],
        tool_choice={"type": "function", "function": {"name": TOOL_NAME}},
    )
    for call in resp.choices[0].message.tool_calls or []:
        if call.function.name == TOOL_NAME:
            return json.loads(call.function.arguments)
    return None


def _call_anthropic(client, query: str, model: str) -> dict | None:
    resp = client.messages.create(
        model=model, max_tokens=400, system=SYSTEM_PROMPT,
        tools=[{"name": TOOL_NAME, "description": TOOL_DESC, "input_schema": INTENT_SCHEMA}],
        tool_choice={"type": "tool", "name": TOOL_NAME},
        messages=[{"role": "user", "content": query}],
    )
    for block in resp.content:
        if getattr(block, "type", None) == "tool_use" and block.name == TOOL_NAME:
            return block.input
    return None


def parse_query(query: str, client: Any = None, model: str | None = None) -> SearchIntent:
    """Parse a plain-language request. Never raises: with no key, or if the LLM call fails,
    it falls back to the free rule-based parser so the app keeps working."""
    query = (query or "").strip()
    if not query:
        return SearchIntent(semantic_query="")
    try:
        client = client or _make_client()
        if client is None:
            return heuristic_intent(query)
        if hasattr(client, "chat"):          # Groq / OpenAI-style client
            raw = _call_groq(client, query, model or GROQ_MODEL)
        else:                                 # Anthropic-style client
            raw = _call_anthropic(client, query, model or ANTHROPIC_MODEL)
        if raw is not None:
            return SearchIntent.from_tool_input(raw, fallback_query=query)
        log.warning("LLM returned no tool call; using rule-based parsing")
    except Exception as exc:  # network, auth, rate limit, bad JSON
        log.warning("LLM parsing failed (%s); using rule-based parsing", exc)
    return heuristic_intent(query)
