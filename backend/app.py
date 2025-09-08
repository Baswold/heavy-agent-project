"""
app.py
Flask application serving as the backend for the Heavy Multi‑Agent Chat system.

This application exposes two primary endpoints:

  • GET /                          – Serves the front‑end HTML page.
  • POST /chat                     – Accepts a JSON payload containing the
                                      user message, selected provider, API
                                      keys and enabled experimental features.
                                      Returns a JSON response with the
                                      assistant's reply after applying
                                      optional multi‑agent orchestration and
                                      experimental post‑processing.

The backend also serves static assets from the `frontend` directory. CORS
support is enabled to allow the HTML page to communicate with the API when
served directly from the filesystem.

Example POST /chat payload:

    {
        "message": "How do I bake sourdough bread?",
        "provider": "anthropic",
        "api_keys": {
            "anthropic": "sk-..."
        },
        "features": {
            "heavy_mode": true,
            "code_execution": true,
            "summarization": false,
            "voice_mode": false
        },
        "n_agents": 4
    }

Note: Real API keys are required for the providers to return genuine
responses. Without keys the system will fall back to simulated answers.
"""

from __future__ import annotations

import asyncio
import os
import time
import logging
from typing import Dict, Any, List

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from providers import ChatGPTProvider, ClaudeProvider, GeminiProvider, BaseProvider
from heavy_agent import run_heavy_agent
from experimental_features import apply_features


# Initialise Flask app. The static_folder is set to the parent directory of
# this file's sibling `frontend` folder. Using an absolute path ensures
# proper resolution when running the app from any working directory.
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frontend"))
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# Provider instances are created once and reused for all requests
providers: Dict[str, BaseProvider] = {
    "openai": ChatGPTProvider(),
    "anthropic": ClaudeProvider(),
    "gemini": GeminiProvider(),
}

# A simple in‑memory conversation history. In a real application you would
# store this per user session.
conversation_history: list = []

# Global progress tracking for heavy mode sessions
active_heavy_sessions: Dict[str, Dict[str, Any]] = {}

logger = logging.getLogger(__name__)


@app.route("/")
def index() -> Any:
    """Serve the main HTML page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>")
def static_proxy(path: str) -> Any:
    """Serve static files such as JavaScript and CSS from the frontend directory."""
    return send_from_directory(FRONTEND_DIR, path)


@app.route("/progress/<session_id>")
def get_progress(session_id: str) -> Any:
    """Get progress for a heavy mode session."""
    session = active_heavy_sessions.get(session_id)
    if not session:
        return jsonify({"error": "Session not found"}), 404
    
    return jsonify({
        "session_id": session_id,
        "status": session.get("status", "unknown"),
        "agents": session.get("agents", []),
        "start_time": session.get("start_time", 0),
        "elapsed_time": time.time() - session.get("start_time", time.time()),
        "estimated_completion": session.get("estimated_completion")
    })


@app.post("/chat")
def chat() -> Any:
    """Handle chat requests. Accepts JSON with message, provider, API keys and features."""
    global active_heavy_sessions
    data: Dict[str, Any] = request.get_json(silent=True) or {}
    
    # Input validation
    user_message: str = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400
    
    if len(user_message) > 10000:  # Reasonable limit for message length
        return jsonify({"error": "Message too long (max 10000 characters)"}), 400
    
    provider_name: str = data.get("provider", "openai").lower()
    if provider_name not in providers:
        return jsonify({"error": f"Invalid provider: {provider_name}"}), 400
    
    # Extract model parameter
    model: str = data.get("model", "")
    api_keys: Dict[str, str] = data.get("api_keys", {})
    features: Dict[str, bool] = data.get("features", {})
    n_agents: int = max(1, min(int(data.get("n_agents", 6)), 10))  # Limit to reasonable range

    # Look up provider; default to OpenAI
    provider = providers.get(provider_name, providers["openai"])
    # Configure the provider with its API key if supplied
    provider.configure(api_keys.get(provider_name))
    
    # Set model if provided
    if model and hasattr(provider, 'model'):
        provider.model = model
    elif model and hasattr(provider, 'model_name'):
        provider.model_name = model

    # Determine whether to run heavy multi‑agent orchestration
    if features.get("heavy_mode"):
        # Generate session ID for progress tracking
        import uuid
        session_id = str(uuid.uuid4())[:8]
        
        # Initialize progress tracking
        active_heavy_sessions[session_id] = {
            "status": "starting",
            "agents": [
                {"id": i+1, "role": f"Agent {i+1:02d}", "status": "pending", "progress": 0} 
                for i in range(n_agents)
            ],
            "start_time": time.time(),
            "estimated_completion": time.time() + 30  # rough estimate
        }
        
        # Heavy mode uses asyncio to concurrently call multiple agents
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            logger.info(f"Starting heavy mode session {session_id} with {n_agents} agents")
            result = loop.run_until_complete(run_heavy_agent(user_message, provider, n_agents=n_agents))
            
            # Mark session as completed
            if session_id in active_heavy_sessions:
                active_heavy_sessions[session_id]["status"] = "completed"
                
        except Exception as e:
            # Mark session as failed
            if session_id in active_heavy_sessions:
                active_heavy_sessions[session_id]["status"] = "failed"
            raise e
        finally:
            loop.close()
            # Clean up old sessions (keep for 5 minutes for progress checking)
            cleanup_time = time.time() - 300
            active_heavy_sessions = {k: v for k, v in active_heavy_sessions.items() 
                                   if v.get("start_time", 0) > cleanup_time}
    else:
        # Single call mode
        result = provider.generate(user_message)

    try:
        # Apply optional experimental features (except heavy_mode which has already
        # been applied)
        result = apply_features(
            response=result,
            user_message=user_message,
            provider=provider,
            features=features,
            api_keys=api_keys,
            conversation_history=conversation_history,
        )

        return jsonify({"response": result})
    except Exception as e:
        # Log the error and return a user-friendly message
        import logging
        logging.exception("Error in chat processing: %s", e)
        return jsonify({"error": "An error occurred while processing your request"}), 500


if __name__ == "__main__":
    # When run directly, start the development server on port 5000
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)