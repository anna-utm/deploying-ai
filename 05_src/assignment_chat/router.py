"""
router.py — Central message router for Nova (service selection + logging)

This module receives user input and:
  - Selects which service to call based on a UI dropdown (Weather / Wikipedia / Semantic PDF Chat).
  - Persists lightweight long‑term memory (e.g., user_name, last_service_choice).
  - Streams partial responses for a responsive UI experience (Gradio generator).
  - Logs each interaction into a JSON-backed store for simple analytics and auditing.

Services:
  - Weather (Open‑Meteo API): services.api_weather.describe_weather(...)
  - Web Search (Wikipedia): services.web_search.wiki_search_summary(...)
  - Semantic Q&A (PDF Chat): services.semantic_search.NovaSemanticSearchService

Two entry points are provided:
  - route_message(...)         → synchronous response (compatibility path)
  - route_message_stream(...)  → generator that yields partial responses for streaming UI

Notes:
  - Persona injection: kept simple here (prefixing with user name). You can extend to pass
    persona to the semantic service if that service supports instruction injection.
  - Memory: uses a minimal JSON file at ./storage/memory.json (see memory.PersistentMemory).
  - Logging: appends structured entries to memory for weather/web/semantic services.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, List, Tuple, Generator

import time

from memory import PersistentMemory
from services.api_weather import describe_weather
from services.web_search import wiki_search_summary
from services.semantic_search import NovaSemanticSearchService

# ------------------------------------------------------------------------------
# Persistent memory
# ------------------------------------------------------------------------------

# A tiny JSON-backed store; safe for single-user or dev-time logging and prefs.
# Auto-saves will write on each mutation; turn off for batch performance if needed.
memory = PersistentMemory("./storage/memory.json", auto_save=True)

# ------------------------------------------------------------------------------
# Configure the Semantic PDF Chat service
# ------------------------------------------------------------------------------

# Centralized configuration for the retrieval + LLM pipeline used by PDF Chat.
# If you expose knobs in the UI (k, fetch_k, min_sim...), you can pass them through
# to this service at call time (see comments in chat/chat_stream below).
_pdf_chat = NovaSemanticSearchService(
    persist_dir="./vectorstore",
    collection="source_qa",
    model_name="all-MiniLM-L6-v2",
    device="cpu",
    default_k=5,
    default_fetch_k=25,
    default_use_mmr=True,
    default_lambda=0.6,
    default_min_sim=0.55,
    context_max_chars=4000,
    llm_provider="ollama",
    ollama_host="http://localhost:11434",
    ollama_model="mistral:instruct",
    llm_temperature=0.2,
    llm_max_tokens=700,
    ollama_cli="ollama",
)


def _prefix_with_persona(text: str, persona: str, user_name: Optional[str]) -> str:
    """
    Produce a simple persona-flavored prefix, currently just the user's name.

    Mirrors the behavior: "<name>, <result>" when a name is available.

    Args:
        text: The response body to prefix.
        persona: Unused here, reserved for future richer persona injection.
        user_name: Optional user name. If None, pulls from memory.

    Returns:
        The text optionally prefixed with "<name>, ".
    """
    name = memory.get("user_name", None) if user_name is None else user_name
    return (f"{name}, " if name else "") + text


# ------------------------------------------------------------------------------
# Synchronous route (kept for compatibility / testing)
# ------------------------------------------------------------------------------

def route_message(
    user_input: str,
    service_choice: str,
    persona: str,
    longterm_memory: Dict[str, Any],
    session_state: Dict[str, Any],
) -> str:
    """
    Route a user message to the selected service and return a single response.

    This is a non-streaming counterpart to `route_message_stream`, useful for tests
    or contexts where streaming is not desired or supported.

    Args:
        user_input: Raw user text from the UI.
        service_choice: One of the UI dropdown values.
        persona: Persona string (currently unused here except for name prefixing).
        longterm_memory: Dict with optional fields like {"user_name": "..."} to persist.
        session_state: Mutable session dict, expected to hold "chat_history".

    Returns:
        A single response string (may include a "<name>, " prefix).
    """
    # Persist provided name (if any) and selected service for continuity across turns
    if isinstance(longterm_memory, dict) and longterm_memory.get("user_name"):
        memory.set("user_name", longterm_memory["user_name"])
    memory.set("last_service_choice", service_choice)

    if not isinstance(session_state, dict):
        session_state = {}
    session_state.setdefault("chat_history", [])

    # Resolve display name (favor saved value, otherwise use the transient one)
    user_name = memory.get("user_name", longterm_memory.get("user_name"))

    # Weather (API)
    if service_choice == "Weather (API)":
        try:
            result = describe_weather(user_input)
        except Exception as e:
            result = f"Sorry, I had trouble fetching the weather: {e}"
        # Log the weather request
        memory.append_log("weather", question=user_input, answer=result, meta={})
        return _prefix_with_persona(result, persona, user_name)

    # Web Search (Wikipedia)
    if service_choice == "Web Search (Wikipedia)":
        try:
            result = wiki_search_summary(user_input, session_state)
        except Exception as e:
            result = f"Sorry, I had trouble searching Wikipedia: {e}"
        # Log the web request
        memory.append_log("web", question=user_input, answer=result, meta={})
        return _prefix_with_persona(result, persona, user_name)

    # Semantic Q&A (PDF Chat) — synchronous path
    try:
        start = time.perf_counter()
        # If you add persona injection in the service layer, pass persona=persona.
        result_obj = _pdf_chat.chat(
            query=user_input,
            chat_history=session_state.get("chat_history"),
            # persona=persona,  # uncomment if your service supports persona injection
            # You can add retrieval controls here and thread them through as kwargs.
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        answer_md: str = result_obj["answer"]

        # Minimal performance/meta logging; extend with retrieval params if exposed in UI
        meta = {
            "elapsed_ms": elapsed_ms,
            "k": _pdf_chat.default_k,
            "fetch_k": _pdf_chat.default_fetch_k,
            "mmr": _pdf_chat.default_use_mmr,
            "lambda": _pdf_chat.default_lambda,
            "min_sim": _pdf_chat.default_min_sim,
            "source": None,
        }
        memory.append_log(service="semantic", question=user_input, answer=answer_md, meta=meta)
        memory.update({"last_question": user_input})

        return _prefix_with_persona(answer_md, persona, user_name)

    except Exception as e:
        # Friendly fallback that keeps the persona prefix behavior consistent
        return _prefix_with_persona(
            f"Sorry, I ran into an issue answering from the PDF collection. (details: {e})",
            persona, user_name
        )


# ------------------------------------------------------------------------------
# Streaming route (preferred for Gradio's generator-based UI)
# ------------------------------------------------------------------------------

def route_message_stream(
    user_input: str,
    service_choice: str,
    persona: str,
    longterm_memory: Dict[str, Any],
    session_state: Dict[str, Any],
    # If you later wire UI controls, you can add:
    # *, k: int, fetch_k: int, use_mmr: bool, mmr_lambda: float, min_sim: float,
    #    source: Optional[str], show_sources: bool,
) -> Generator[str, None, None]:
    """
    Yield partial assistant strings for a streaming UI.

    Weather and Wikipedia produce a single yield each (simple API calls), while
    the Semantic PDF Chat path streams partial tokens from the local LLM (Ollama).

    The function signature mirrors app.py; if you add retrieval controls in the UI,
    extend this signature and pass through to `_pdf_chat.chat_stream(...)`.

    Args:
        user_input: Raw user text from the UI.
        service_choice: UI dropdown value selecting the service.
        persona: Persona string (currently not injected, but available).
        longterm_memory: Dict with optional fields like {"user_name": "..."} to persist.
        session_state: Mutable per-session dict holding "chat_history".

    Yields:
        String chunks to display progressively in the chat UI.
    """
    # Persist provided name (if any) and selected service for continuity
    if isinstance(longterm_memory, dict) and longterm_memory.get("user_name"):
        memory.set("user_name", longterm_memory["user_name"])
    memory.set("last_service_choice", service_choice)

    if not isinstance(session_state, dict):
        session_state = {}
    session_state.setdefault("chat_history", [])

    user_name = memory.get("user_name", longterm_memory.get("user_name"))
    prefix = f"{user_name}, " if user_name else ""

    # Weather (API)
    if service_choice == "Weather (API)":
        try:
            result = describe_weather(user_input)
        except Exception as e:
            result = f"Sorry, I had trouble fetching the weather: {e}"
        memory.append_log("weather", question=user_input, answer=result, meta={})
        yield prefix + result
        return

    # Web Search (Wikipedia)
    if service_choice == "Web Search (Wikipedia)":
        try:
            result = wiki_search_summary(user_input, session_state)
        except Exception as e:
            result = f"Sorry, I had trouble searching Wikipedia: {e}"
        memory.append_log("web", question=user_input, answer=result, meta={})
        yield prefix + result
        return

    # Semantic PDF Chat — streaming path
    try:
        start = time.perf_counter()
        first = True
        buffer_final = ""  # hold last assembled value to log once the stream ends

        # If you added persona injection to the service, pass persona=persona
        for partial in _pdf_chat.chat_stream(
            query=user_input,
            chat_history=session_state.get("chat_history"),
            # persona=persona,  # uncomment if your service supports persona injection
            # Thread future retrieval controls here (k, fetch_k, mmr, etc.)
            # k=k, fetch_k=fetch_k, mmr=use_mmr, lambda_mult=mmr_lambda,
            # source=source, min_sim=min_sim, context_max_chars=4000,
        ):
            buffer_final = partial  # capture latest cumulative output
            # Add name prefix only once to the first chunk to avoid repetition
            yield (prefix + partial) if first else partial
            first = False

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        # Log final streamed answer; attach retrieval/LLM metrics here as you expose them
        meta = {
            "elapsed_ms": elapsed_ms,
            # Example placeholders if you add controls:
            # "k": k, "fetch_k": fetch_k, "mmr": use_mmr, "lambda": mmr_lambda,
            # "min_sim": min_sim, "source": source,
        }
        memory.append_log(service="semantic", question=user_input, answer=buffer_final, meta=meta)
        memory.update({"last_question": user_input})

    except Exception as e:
        # Yield a single friendly error message (still prefixed for persona consistency)
        yield prefix + f"Sorry, I ran into an issue answering from the PDF collection. (details: {e})"