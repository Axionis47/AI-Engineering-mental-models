"""
Ollama client wrapper with an Anthropic-like messages API.

This allows existing demos to run locally without API keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
import uuid
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class TextBlock:
    type: str
    text: str


@dataclass
class ToolUseBlock:
    type: str
    id: str
    name: str
    input: Dict[str, Any]


class Response:
    def __init__(self, content: List[Any], usage: Usage, stop_reason: str) -> None:
        self.content = content
        self.usage = usage
        self.stop_reason = stop_reason


class OllamaClient:
    def __init__(self, model: Optional[str] = None, host: Optional[str] = None, vision_model: Optional[str] = None, **kwargs: Any) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.vision_model = vision_model or os.getenv("OLLAMA_VISION_MODEL", "llava")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.messages = _Messages(self)


class _Messages:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def create(
        self,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        system: Optional[str] = None,
        tool_choice: Optional[Any] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Response:
        messages = messages or []
        prompt, images = _build_prompt(messages, system)

        chosen_model = _normalize_model(self.client, model, images)

        if tools:
            response_text, usage = _tool_select(
                prompt=prompt,
                tools=tools,
                model=chosen_model,
                host=self.client.host,
                max_tokens=max_tokens,
                images=images,
                temperature=temperature,
                top_p=top_p,
            )
            tool_block, final_text = _parse_tool_response(response_text)
            if tool_block:
                return Response([tool_block], usage, "tool_use")
            if final_text is not None:
                return Response([TextBlock(type="text", text=final_text)], usage, "end_turn")
            return Response([TextBlock(type="text", text=response_text)], usage, "end_turn")

        response_text, usage = _generate(
            prompt=prompt,
            model=chosen_model,
            host=self.client.host,
            max_tokens=max_tokens,
            images=images,
            temperature=temperature,
            top_p=top_p,
        )
        return Response([TextBlock(type="text", text=response_text)], usage, "end_turn")


def _normalize_model(client: OllamaClient, model: Optional[str], images: List[str]) -> str:
    if model is None:
        return client.vision_model if images else client.model
    if "claude" in model or "sonnet" in model or "haiku" in model:
        return client.vision_model if images else client.model
    return model


def _build_prompt(messages: List[Dict[str, Any]], system: Optional[str]) -> Tuple[str, List[str]]:
    parts: List[str] = []
    images: List[str] = []

    if system:
        parts.append(f"System: {system}")

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        text, imgs = _extract_content(content)
        if text:
            parts.append(f"{role.capitalize()}: {text}")
        images.extend(imgs)

    return "\n".join(parts).strip(), images


def _extract_content(content: Any) -> Tuple[str, List[str]]:
    if isinstance(content, str):
        return content, []

    if isinstance(content, list):
        texts: List[str] = []
        images: List[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text":
                    texts.append(item.get("text", ""))
                elif item_type == "image":
                    source = item.get("source", {})
                    if source.get("type") == "base64":
                        images.append(source.get("data", ""))
                elif item_type == "tool_result":
                    texts.append(f"Tool Result ({item.get('tool_use_id', 'tool')}): {item.get('content', '')}")
                elif item_type == "tool_use":
                    texts.append(f"Tool Use ({item.get('name', 'tool')}): {item.get('input', {})}")
            else:
                # Handle our own TextBlock / ToolUseBlock
                if hasattr(item, "type"):
                    if item.type == "text":
                        texts.append(getattr(item, "text", ""))
                    elif item.type == "tool_use":
                        texts.append(f"Tool Use ({getattr(item, 'name', 'tool')}): {getattr(item, 'input', {})}")
        return "\n".join([t for t in texts if t]), images

    return str(content), []


def _generate(
    prompt: str,
    model: str,
    host: str,
    max_tokens: Optional[int],
    images: Optional[List[str]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> Tuple[str, Usage]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if images:
        payload["images"] = images
    if max_tokens is not None:
        payload["options"] = {"num_predict": max_tokens}
    if temperature is not None:
        payload.setdefault("options", {})["temperature"] = temperature
    if top_p is not None:
        payload.setdefault("options", {})["top_p"] = top_p

    start = time.perf_counter()
    try:
        req = urllib.request.Request(
            url=f"{host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        usage = Usage(
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            output_tokens=int(data.get("eval_count", 0) or 0),
        )
        return data.get("response", ""), usage
    except Exception as e:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return f"[ollama_error after {elapsed_ms}ms] {e}", Usage()


def _tool_select(
    prompt: str,
    tools: List[Dict[str, Any]],
    model: str,
    host: str,
    max_tokens: Optional[int],
    images: Optional[List[str]] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> Tuple[str, Usage]:
    tool_instructions = (
        "You are a tool-using assistant. "
        "If a tool is needed, respond with JSON: {\"tool_name\": ..., \"tool_input\": {...}}. "
        "If no tool is needed, respond with JSON: {\"final\": ...}. "
        "Respond with JSON only."
    )
    tool_spec = json.dumps(tools, indent=2)
    prompt = f"{tool_instructions}\n\nTOOLS:\n{tool_spec}\n\n{prompt}\n\nJSON:".strip()
    return _generate(prompt, model, host, max_tokens, images, temperature=temperature, top_p=top_p)


def _parse_tool_response(text: str) -> Tuple[Optional[ToolUseBlock], Optional[str]]:
    parsed = _extract_json(text)
    if not parsed:
        return None, None
    if "tool_name" in parsed:
        return ToolUseBlock(
            type="tool_use",
            id=str(uuid.uuid4()),
            name=parsed.get("tool_name"),
            input=parsed.get("tool_input", {}),
        ), None
    if "final" in parsed:
        return None, str(parsed.get("final", "")).strip()
    return None, None


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    if "{" in text and "}" in text:
        start = text.find("{")
        end = text.rfind("}") + 1
        try:
            return json.loads(text[start:end])
        except Exception:
            return None
    return None
