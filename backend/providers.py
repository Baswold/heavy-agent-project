"""
providers.py
This module defines provider classes that serve as adapters for various LLM
back‑ends. Each provider implements a common interface with two methods:

    configure(api_key: str) -> None
        Accept an API key and store it for later use. You can call this
        repeatedly to update the key.

    generate(prompt: str, temperature: float = 0.5, system_prompt: str = None) -> str
        Produce a completion for the given prompt. When an actual API key is
        supplied the provider will attempt to call the corresponding API. If no
        key is supplied or the API library is unavailable, a placeholder
        response will be returned. See each provider class for details.

The goal of this module is to encapsulate the differences between the OpenAI
ChatGPT API, Anthropic Claude API and Google Gemini API so that the rest of
the application can interact with them through a unified interface.

Note: Real API calls require the corresponding SDKs (``openai``,
``anthropic`` and ``google.generativeai``) and valid API keys. Since those
dependencies and keys may not be available in this environment, each class
contains graceful fallbacks that return a stub response instead.
"""

from __future__ import annotations

import os
import logging
import time
from typing import Optional

try:
    import openai  # type: ignore
except ImportError:
    openai = None  # pragma: no cover

try:
    import anthropic  # type: ignore
except ImportError:
    anthropic = None  # pragma: no cover

try:
    import google.generativeai as genai  # type: ignore
except ImportError:
    genai = None  # pragma: no cover


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


class BaseProvider:
    """Abstract provider interface."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.api_key: Optional[str] = None

    def configure(self, api_key: Optional[str]) -> None:
        """Store the API key for later use."""
        if api_key:
            self.api_key = api_key
            logger.info("Configured %s provider with key of length %s", self.name, len(api_key))
        else:
            logger.warning("No API key provided for %s; falling back to stub responses", self.name)

    def generate(self, prompt: str, temperature: float = 0.5, system_prompt: Optional[str] = None) -> str:
        """Generate a completion. Must be implemented by subclasses."""
        raise NotImplementedError
    
    def _retry_api_call(self, api_call_func, max_retries: int = 3, backoff_factor: float = 1.0):
        """Generic retry wrapper for API calls with exponential backoff."""
        for attempt in range(max_retries):
            try:
                return api_call_func()
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                wait_time = backoff_factor * (2 ** attempt)
                logger.warning(f"{self.name} provider API call failed (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)


class ChatGPTProvider(BaseProvider):
    """Adapter for OpenAI's ChatGPT API (gpt-3.5/4 models)."""

    def __init__(self) -> None:
        super().__init__(name="openai")

    def generate(self, prompt: str, temperature: float = 0.5, system_prompt: Optional[str] = None) -> str:
        # If the openai SDK is unavailable or no key is set, return a stub.
        if openai is None or not self.api_key:
            logger.debug("OpenAI provider stub called with prompt: %s", prompt)
            return f"[OpenAI simulated] {prompt[::-1]}"
        def api_call():
            # Create client with API key
            client = openai.OpenAI(api_key=self.api_key)
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model="gpt-4o",  # use the latest general purpose model by default
                messages=messages,
                temperature=temperature,
            )
            # Extract the assistant message
            return response.choices[0].message.content or ""
        
        try:
            return self._retry_api_call(api_call)
        except Exception as e:
            logger.exception("OpenAI API call failed after retries: %s", e)
            return f"[OpenAI error] {e}"


class ClaudeProvider(BaseProvider):
    """Adapter for Anthropic's Claude API."""

    def __init__(self) -> None:
        super().__init__(name="anthropic")
        # Predefine a default model; you can change this via configure or environment
        self.model = os.environ.get("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")

    def generate(self, prompt: str, temperature: float = 0.5, system_prompt: Optional[str] = None) -> str:
        if anthropic is None or not self.api_key:
            logger.debug("Anthropic provider stub called with prompt: %s", prompt)
            return f"[Claude simulated] {prompt.upper()}"
        try:
            client = anthropic.Anthropic(api_key=self.api_key)  # type: ignore
            messages = [{"role": "user", "content": prompt}]
            
            # Prepare request parameters
            request_params = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 1024,
            }
            
            # Add system prompt if provided
            if system_prompt:
                request_params["system"] = system_prompt
            
            response = client.messages.create(**request_params)
            
            # Anthropic returns content as a list of message fragments
            if response and response.content:
                return response.content[0].text  # type: ignore
            return ""
        except Exception as e:
            logger.exception("Anthropic API call failed: %s", e)
            return f"[Claude error] {e}"


class GeminiProvider(BaseProvider):
    """Adapter for Google's Gemini API via the google.generativeai SDK."""

    def __init__(self) -> None:
        super().__init__(name="gemini")
        self.model_name = os.environ.get("GEMINI_MODEL", "gemini-pro")

    def configure(self, api_key: Optional[str]) -> None:
        super().configure(api_key)
        if genai is not None and api_key:
            try:
                genai.configure(api_key=api_key)
            except Exception as e:
                logger.exception("Failed to configure Gemini SDK: %s", e)

    def generate(self, prompt: str, temperature: float = 0.5, system_prompt: Optional[str] = None) -> str:
        if genai is None or not self.api_key:
            logger.debug("Gemini provider stub called with prompt: %s", prompt)
            return f"[Gemini simulated] {prompt.capitalize()}"
        try:
            model = genai.GenerativeModel(self.model_name)  # type: ignore
            # google.generativeai expects a single string prompt
            response = model.generate_content(
                prompt,
                generation_config={"temperature": temperature},
            )
            return response.text  # type: ignore
        except Exception as e:
            logger.exception("Gemini API call failed: %s", e)
            return f"[Gemini error] {e}"


__all__ = [
    "BaseProvider",
    "ChatGPTProvider",
    "ClaudeProvider",
    "GeminiProvider",
]