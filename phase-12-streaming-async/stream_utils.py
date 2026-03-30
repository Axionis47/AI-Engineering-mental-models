"""
Streaming utilities for Ollama API.

WHY THIS EXISTS:
The base OllamaClient uses blocking (stream=False) calls. Phase 12 demos
need real streaming to demonstrate time-to-first-token improvements and
real-time token delivery. This module provides that capability without
modifying the core client.

THE SOLUTION:
A generator-based streaming function that yields tokens one at a time
from Ollama's /api/generate endpoint with stream=True.

RUN THIS:
    python stream_utils.py

OBSERVE:
- Tokens appear one at a time as they are generated
- The generator pattern lets callers decide what to do with each token
"""

import json
import urllib.request
import os
import time
from typing import Generator, Dict, Any, Optional


def stream_generate(
    prompt: str,
    model: str = None,
    host: str = None,
    max_tokens: int = None,
) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama's generate endpoint.

    Yields individual tokens as strings. Each token is extracted from
    the streaming JSON response's "response" field.

    Args:
        prompt: The prompt to send to the model.
        model: Model name (default: OLLAMA_MODEL env or "llama3.2").
        host: Ollama host URL (default: OLLAMA_HOST env or "http://localhost:11434").
        max_tokens: Maximum tokens to generate.

    Yields:
        Individual tokens as strings.
    """
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": True}
    if max_tokens:
        payload["options"] = {"num_predict": max_tokens}

    req = urllib.request.Request(
        url=f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            if line:
                data = json.loads(line.decode("utf-8"))
                token = data.get("response", "")
                if token:
                    yield token
                if data.get("done", False):
                    break


def stream_generate_timed(
    prompt: str,
    model: str = None,
    host: str = None,
    max_tokens: int = None,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream tokens with timing metadata.

    Yields dicts with keys:
        - "token": the token string
        - "time": seconds since request started
        - "index": token number (0-indexed)
        - "done": whether this is the final chunk

    This is useful for latency measurement demos.
    """
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": True}
    if max_tokens:
        payload["options"] = {"num_predict": max_tokens}

    req = urllib.request.Request(
        url=f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    token_index = 0

    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            if line:
                data = json.loads(line.decode("utf-8"))
                token = data.get("response", "")
                is_done = data.get("done", False)
                elapsed = time.perf_counter() - start

                if token:
                    yield {
                        "token": token,
                        "time": elapsed,
                        "index": token_index,
                        "done": is_done,
                    }
                    token_index += 1

                if is_done:
                    break


def blocking_generate(
    prompt: str,
    model: str = None,
    host: str = None,
    max_tokens: int = None,
) -> Dict[str, Any]:
    """
    Standard blocking (non-streaming) Ollama call.

    Returns a dict with:
        - "response": the full response text
        - "elapsed": total time in seconds
        - "eval_count": number of tokens generated
        - "prompt_eval_count": number of prompt tokens
    """
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    payload: Dict[str, Any] = {"model": model, "prompt": prompt, "stream": False}
    if max_tokens:
        payload["options"] = {"num_predict": max_tokens}

    req = urllib.request.Request(
        url=f"{host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - start

    return {
        "response": data.get("response", ""),
        "elapsed": elapsed,
        "eval_count": data.get("eval_count", 0),
        "prompt_eval_count": data.get("prompt_eval_count", 0),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def demonstrate_stream_utils():
    """Quick self-test: stream a short response and print timing info."""
    print("=" * 60)
    print("STREAM UTILS -- Self-Test")
    print("=" * 60)

    prompt = "Explain what streaming means in one sentence."

    print("\n--- Streaming tokens with timing ---\n")
    first_token_time = None
    token_count = 0

    for chunk in stream_generate_timed(prompt, max_tokens=60):
        if first_token_time is None:
            first_token_time = chunk["time"]
        print(chunk["token"], end="", flush=True)
        token_count += 1
        last_time = chunk["time"]

    print(f"\n\n--- Stats ---")
    print(f"Time to first token : {first_token_time:.3f}s")
    print(f"Total time          : {last_time:.3f}s")
    print(f"Tokens generated    : {token_count}")
    print(f"Tokens/sec          : {token_count / last_time:.1f}")


if __name__ == "__main__":
    demonstrate_stream_utils()
