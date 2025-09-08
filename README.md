# Heavy Multi‑Agent Chat

This repository contains a proof‑of‑concept implementation of a “Grok Heavy”‑style
multi‑agent reasoning system that supports multiple large language model
providers (ChatGPT, Claude and Gemini) and exposes a simple chat interface for
interactive use. The aim of the project is to demonstrate how a parallel
agentic architecture can be wrapped around existing models, combined with
experimental tooling, and surfaced through an easy‑to‑use web front‑end.

## Architectural Overview

### Providers

Three provider adapters live in `backend/providers.py`:

* **OpenAI (ChatGPT)** – uses the `openai` Python SDK to call GPT‑4o or falls
  back to a stub implementation when no API key is provided.
* **Anthropic (Claude)** – uses the `anthropic` SDK for Claude models with a
  default Sonnet configuration. Without a key the provider returns upper‑cased
  stub responses.
* **Google (Gemini)** – uses the `google-generativeai` SDK to call Gemini 2.5
  Pro or simulates a response when the SDK is unavailable or no key is set.

Each provider exposes a `configure(api_key)` method for loading credentials and
a `generate(prompt, temperature, system_prompt)` method that produces a
completion for a given prompt. All network calls are wrapped in exception
handling so the server continues to operate even if a provider is mis‑configured.

### Heavy Multi‑Agent Orchestration

The core of the “heavy mode” lives in `backend/heavy_agent.py`. When enabled via
the settings modal the backend will:

1. Construct a set of prompts from a list of **variant hints**. These hints
   encourage the model to reason along different axes (first principles,
   edge cases, step‑by‑step planning, executive summaries, etc.).
2. Launch multiple concurrent calls to the selected provider with varied
   temperatures.
3. Heuristically select the best answers (by length in this implementation) and
   synthesise them into a single final response.

Although simplified compared to xAI’s Grok 4 Heavy—which uses an internal
controller to spawn and compare agents—this orchestrator demonstrates how
parallelising model calls and aggregating the outputs can improve robustness and
diversity of answers【445047164772140†L200-L209】【546975966426801†L156-L161】.

### Experimental Features

Ten experimental features can be toggled in the settings modal. Most of these
features are implemented as post‑processing steps in
`backend/experimental_features.py`:

1. **Heavy Mode** – Enable the multi‑agent orchestration described above.
2. **Retrieval‑Augmented Generation (RAG)** – Placeholder for adding vector
   retrieval. Currently not implemented but reserved for future work.
3. **Conversation Memory** – Stores previous assistant replies. No visible
   effect yet but provides a hook for context retention.
4. **Code Execution** – Detects Python code blocks in your message (surrounded
   by triple backticks) and executes them in a restricted sandbox. Any output
   or exceptions are appended beneath the assistant’s reply.
5. **HTML Rendering** – When the assistant returns raw HTML the front‑end
   embeds it inside an `<iframe>` so you can view generated pages.
6. **Summarization** – Shortens very long responses by returning the first
   three sentences with an indicator that the output was truncated.
7. **Web Search** – Stub that prepends a mock search result. In a production
   setting this would call a real search API【292910112519643†L140-L153】.
8. **Sentiment Analysis** – Performs a naive sentiment analysis on the
   assistant’s reply and appends the result (`positive`, `negative` or
   `neutral`).
9. **Multi‑Provider Consensus** – Queries all available providers and appends
   their simulated responses below the main answer. This demonstrates how
   aggregating multiple model opinions might improve reliability【335297803017708†L38-L43】.
10. **Voice Mode** – Adds a marker indicating that a text‑to‑speech engine
    should read the answer aloud. (No audio is actually generated.)

## Running the Application

1. **Install dependencies.** From the `heavy_agent_project/backend` directory run:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   If you only want to run the demo without real API calls you can skip
   installing `openai`, `anthropic` or `google-generativeai`.

2. **Start the backend server.** Still inside the `backend` directory:

   ```bash
   python app.py
   ```

   The Flask server will listen on `http://localhost:5000`.

3. **Open the chat interface.** Navigate to the `frontend` directory and open
   `index.html` in your preferred web browser. The page will make requests
   against the locally running server. Alternatively you can visit
   `http://localhost:5000/` after starting the server, since Flask serves the
   static assets automatically.

4. **Configure your settings.** Click the **Settings** button to choose the
   underlying provider, enter API keys, set the number of agents for heavy mode
   and toggle experimental features. When no API keys are supplied the system
   will simulate responses so you can still explore the UX.

5. **Chat and experiment.** Type your questions or code snippets into the input
   box and click **Send**. Responses will appear in the transcript. If you
   enabled HTML rendering, any HTML returned by the model will be displayed in
   an embedded frame. If you include Python code between triple backticks the
   sandbox will execute it and append the output beneath the model’s reply.

## Limitations & Future Work

* **Stubbed APIs.** Without genuine API keys the providers return placeholder
  text. To integrate with real services supply your own keys in the Settings
  panel. Be mindful of token costs when enabling heavy mode on real models
  because each agent call counts towards your usage quota【335297803017708†L58-L63】.
* **RAG and Deep Search.** The RAG feature is currently a stub. Implementing
  retrieval would involve adding a vector store and a document loader, and
  hooking these into the model prompts.
* **Security.** The code execution sandbox restricts available builtins but is
  not bulletproof. Avoid running untrusted code. Voice mode, search and
  consensus features are placeholders awaiting real implementations.
* **Browser restrictions.** Some browsers (e.g. Chrome) may block fetch
  requests from a file‑based origin. Serving the front‑end via Flask (as
  recommended above) avoids CORS issues.

## Citations

This project draws inspiration from several sources:

* **Grok 4 Heavy** employs a study‑group architecture where multiple agents
  explore different solution paths and then combine their reasoning【445047164772140†L200-L209】【546975966426801†L156-L161】.
* **xAI’s built‑in tools** such as calculators, code runners and live web
  search show how integrated tooling can improve factual accuracy and
  reliability【335297803017708†L58-L63】.
* **Anthropic’s web search for Claude** adds real‑time citations and search
  result integration, illustrating the trend towards models grounded in
  up‑to‑date information【253460146998279†L321-L360】.
* **OpenAI’s ChatGPT plugins** and **code interpreter** demonstrate how
  sandboxed execution environments can expand the capabilities of language
  models【63523354473009†L296-L343】【888352577021540†L81-L118】.

Use this implementation as a starting point for your own experiments in
agentic architectures, tool integration and multi‑provider orchestration.