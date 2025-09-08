"""
experimental_features.py
This module defines optional experimental features that can be toggled in the
settings menu of the chat interface. Each feature implements a post‑processing
step on the assistant's response or modifies behaviour of the chat backend.

The apply_features function orchestrates the activation of these features
according to the provided configuration. Features are implemented as simple
functions taking the assistant's response and returning a modified response.
Some features, like code execution, may also consult the user's message.

Features included:

  heavy_mode               – Handled in the main app by calling the heavy
                             agent orchestrator instead of a single provider.

  rag_mode                 – Retrieval‑Augmented Generation (not implemented).

  memory                   – Maintains conversation history (minimal stub).

  code_execution           – Executes Python code contained within triple
                             backtick blocks and appends the output.

  html_render              – Marks that the response contains HTML to be
                             rendered client side; no server action needed.

  summarization            – Summarises long responses into shorter ones.

  search                   – Performs a simple search (stubbed) and prepends
                             results to the answer.

  sentiment_analysis       – Appends a simple sentiment analysis of the
                             assistant's response.

  multi_provider_consensus – Generates responses from all providers and
                             combines them (stubbed, because providers may
                             require keys).

  voice_mode               – Marks the response for text‑to‑speech (stub).
"""

from __future__ import annotations

import re
import io
import contextlib
import threading
import time
from typing import Dict, Any, Optional

from providers import BaseProvider, ChatGPTProvider, ClaudeProvider, GeminiProvider


def execute_python(code: str) -> str:
    """Execute Python code in a restricted environment and capture stdout.

    The execution environment does not provide access to external modules or
    system resources beyond built‑ins. Exceptions are caught and returned as
    strings.
    """
    # Restricted globals: provide only a tiny set of safe builtins
    safe_globals: Dict[str, Any] = {
        "__builtins__": {
            "print": print,
            "range": range,
            "len": len,
            "int": int,
            "float": float,
            "str": str,
            "bool": bool,
            "dict": dict,
            "list": list,
            "tuple": tuple,
            "set": set,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "sorted": sorted,
            "reversed": reversed,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            # Add math operations for demonstrations
            "__import__": None,  # Explicitly block imports
            "open": None,        # Block file operations  
            "eval": None,        # Block eval
            "exec": None,        # Block exec
        }
    }
    safe_locals: Dict[str, Any] = {}
    stdout_buffer = io.StringIO()
    
    # Simple execution without timeout for now (signal doesn't work in threads)
    # In a production environment, consider using multiprocessing for isolation
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            exec(code, safe_globals, safe_locals)
    except Exception as e:
        return f"[Code Execution Error] {e}"
    
    output = stdout_buffer.getvalue().strip()
    return output if output else "[Code executed successfully with no output]"


def summarise(text: str, max_sentences: int = 3) -> str:
    """Simple summariser splitting the text into sentences and returning the first N."""
    sentences = re.split(r"(?<=[.!?]) +", text)
    return " ".join(sentences[:max_sentences]).strip()


def simple_sentiment(text: str) -> str:
    """Naive sentiment analysis based on presence of positive/negative words."""
    positive_words = {"good", "great", "excellent", "amazing", "love", "happy", "success", "positive"}
    negative_words = {"bad", "terrible", "poor", "sad", "hate", "failure", "negative", "angry"}
    text_lower = text.lower()
    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)
    if pos_count > neg_count:
        return "positive"
    elif neg_count > pos_count:
        return "negative"
    return "neutral"


def apply_features(
    response: str,
    user_message: str,
    provider: BaseProvider,
    features: Dict[str, bool],
    api_keys: Optional[Dict[str, str]] = None,
    conversation_history: Optional[list] = None,
) -> str:
    """Apply optional features to the response based on a features dict.

    :param response: The original assistant response.
    :param user_message: The user's message (may contain code or directives).
    :param provider: The primary provider chosen in settings.
    :param features: Dict of feature flags; keys correspond to feature names.
    :param api_keys: Optionally a mapping of provider names to API keys.
    :param conversation_history: Optionally maintain conversation history.
    :return: Modified assistant response.
    """
    modified = response

    # Memory: store conversation history. For now we just append.
    if features.get("memory"):
        if conversation_history is not None:
            conversation_history.append({"role": "assistant", "content": response})
        # No transformation of response

    # Code execution: find Python code blocks and run them
    if features.get("code_execution"):
        code_blocks = re.findall(r"```(?:python)?\n(.*?)```", user_message, flags=re.DOTALL)
        if code_blocks:
            outputs = []
            for code in code_blocks:
                out = execute_python(code)
                outputs.append(out)
            # Append outputs to the assistant's reply
            if outputs:
                output_text = "\n\n".join(outputs)
                modified += f"\n\n[Python Output]\n{output_text}"

    # Summarisation: shorten long responses
    if features.get("summarization") and len(modified.split()) > 120:
        summary = summarise(modified)
        modified = summary + "\n\n[Summary truncated original response]"

    # Search: stub to demonstrate hooking a search API
    if features.get("search"):
        # For demonstration, perform a naive "search" by reversing the user_message
        # In a real implementation this would call an external search service
        search_result = f"Search results for '{user_message}' (stub): {user_message[::-1][:50]}"
        modified = f"{search_result}\n\n{modified}"

    # Sentiment analysis: append sentiment tag
    if features.get("sentiment_analysis"):
        sentiment = simple_sentiment(modified)
        modified += f"\n\n[Sentiment: {sentiment}]"

    # Multi‑provider consensus: stub combining responses from all providers
    if features.get("multi_provider_consensus"):
        consensus_parts = []
        # We attempt to query each provider with the same prompt
        for prov_name, ProvClass in {"openai": ChatGPTProvider, "anthropic": ClaudeProvider, "gemini": GeminiProvider}.items():
            if prov_name == provider.name:
                # skip the main provider to avoid duplication
                continue
            prov = ProvClass()
            key = (api_keys or {}).get(prov_name)
            prov.configure(key)
            part = prov.generate(user_message)
            consensus_parts.append(f"[{prov_name}] {part}")
        if consensus_parts:
            consensus_str = "\n".join(consensus_parts)
            modified = f"{modified}\n\n[Consensus Responses]\n{consensus_str}"

    # Voice mode: add an annotation indicating that audio should be generated
    if features.get("voice_mode"):
        modified += "\n\n[Audio synthesis requested]"

    # html_render: no server processing; front‑end will detect HTML tags
    # Additional features like RAG or deep research could be added here

    return modified
