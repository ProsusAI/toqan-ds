# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Provider- and API-key-agnostic LLM client layer for the relational SQL feature agent.

Works out of the box with any LLM provider (and with zero API key when using DFS-only mode):

- :class:`OpenAIChatClient`: OpenAI, LiteLLM Proxy, OpenRouter, Groq, DeepSeek, Together,
  Fireworks, Azure OpenAI, Ollama (``http://localhost:11434/v1``, no key required), vLLM,
  or any OpenAI-compatible ``base_url`` + ``api_key``.
- :class:`OpenAIResponsesClient`: OpenAI ``/v1/responses`` endpoint with reasoning effort
  and encrypted reasoning replay across tool calls.
- :class:`AnthropicClient`: Native Anthropic Messages API (``/v1/messages``).
- :class:`GeminiClient`: Native Google Gemini REST API (``generateContent``).
- :class:`LiteLLMClient`: Optional wrapper using the ``litellm`` SDK (Bedrock, Vertex, etc.).
- :func:`create_llm_client`: Smart factory supporting explicit providers, model prefixes,
  auto-detected environment variables, custom ``module:factory`` callables, or direct client instances.
- :class:`MockLLMClient` / :class:`FakeLLM`: Deterministic offline clients for zero-cost testing.

Security: API keys are read strictly at runtime, never logged, never included in ``repr()``,
and redacted from all error messages.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

log = logging.getLogger(__name__)

_SECRET_RE = re.compile(
    r"(?i)("
    r"bearer\s+[A-Za-z0-9._~+/=-]+|"
    r"sk-[A-Za-z0-9._-]{8,}|"
    r"sk-ant-[A-Za-z0-9._-]{8,}|"
    r"sk-or-[A-Za-z0-9._-]{8,}|"
    r"gsk_[A-Za-z0-9._-]{8,}|"
    r"AIza[A-Za-z0-9._-]{16,}|"
    r"x-api-key[:=]\s*\S+|"
    r"[?&]key=[A-Za-z0-9._-]+"
    r")"
)
_FACTORY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys, Bearer tokens, and query-string keys from any string."""
    out = str(text or "")
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    return _SECRET_RE.sub("[REDACTED]", out)


class LLMError(RuntimeError):
    """Raised when an LLM provider call fails (with secrets redacted)."""


class MissingAPIKeyError(LLMError):
    """Raised when no API key is configured for a provider that requires one."""


# ---------------------------------------------------------------------------
# Tool-calling data types & protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, sort_keys=True, default=str),
            },
        }


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None

    def added(self, other: "TokenUsage") -> "TokenUsage":
        cost: float | None
        if self.estimated_cost_usd is None and other.estimated_cost_usd is None:
            cost = None
        else:
            cost = round((self.estimated_cost_usd or 0.0) + (other.estimated_cost_usd or 0.0), 8)
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=cost,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "estimated_cost_usd": self.estimated_cost_usd,
        }


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    finish_reason: str = ""


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, messages: list[dict]) -> str:
        """Return the assistant reply for ``messages``."""


@runtime_checkable
class ToolLLMClient(LLMClient, Protocol):
    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Return a structured assistant response with optional native tool calls."""


def _parse_json_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"_raw": raw}


# ---------------------------------------------------------------------------
# Lightweight HTTP JSON transport (uses httpx if installed, else stdlib urllib)
# ---------------------------------------------------------------------------


PostFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]


class _HTTPTransport:
    """Minimal JSON POST helper with retries and secret redaction."""

    def __init__(
        self,
        *,
        timeout: float = 180.0,
        max_retries: int = 3,
        post_fn: PostFn | None = None,
        secrets: tuple[str, ...] = (),
    ):
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._post_fn = post_fn
        self._secrets = tuple(s for s in secrets if s)
        self._httpx_client: Any = None
        if post_fn is None:
            try:
                import httpx

                self._httpx_client = httpx.Client(timeout=httpx.Timeout(self.timeout, connect=20.0))
            except ImportError:
                self._httpx_client = None

    def close(self) -> None:
        if self._httpx_client is not None:
            self._httpx_client.close()
            self._httpx_client = None

    def _raw_post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str]:
        if self._post_fn is not None:
            return self._post_fn(url, headers, body, self.timeout)
        if self._httpx_client is not None:
            resp = self._httpx_client.post(url, headers=headers, json=body)
            return int(resp.status_code), resp.text
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return int(exc.code), err_body

    def post_json(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        last_err: str = ""
        for attempt in range(self.max_retries):
            try:
                status, text = self._raw_post(url, headers, body)
            except Exception as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}", self._secrets)
                if attempt + 1 >= self.max_retries:
                    raise LLMError(f"LLM transport error: {last_err}") from None
                time.sleep(min(2.0 * (attempt + 1), 8.0))
                continue

            if 200 <= status < 300:
                try:
                    parsed = json.loads(text)
                    return parsed if isinstance(parsed, dict) else {"data": parsed}
                except json.JSONDecodeError:
                    raise LLMError(f"LLM returned non-JSON HTTP {status}") from None

            safe_preview = redact_secrets(text[:400], self._secrets)
            if status in (401, 403):
                raise LLMError(f"LLM authentication failed (HTTP {status}): {safe_preview}")
            if status in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                time.sleep(min(3.0 * (attempt + 1), 12.0))
                continue
            raise LLMError(f"LLM request failed (HTTP {status}): {safe_preview}")

        raise LLMError(f"LLM request failed after {self.max_retries} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Provider 1: OpenAI-Compatible Chat Completions (/v1/chat/completions)
# ---------------------------------------------------------------------------


class OpenAIChatClient:
    """OpenAI Chat Completions adapter — works with OpenAI, LiteLLM, OpenRouter, Groq,
    DeepSeek, Together, Fireworks, Ollama, vLLM, and any OpenAI-compatible gateway.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        extra_headers: dict[str, str] | None = None,
        timeout: float = 180.0,
        max_retries: int = 3,
        post_fn: PostFn | None = None,
    ):
        self.model_id = str(model)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key or ""
        self._extra_headers = dict(extra_headers or {})
        self.usage = TokenUsage()
        self.calls = 0
        self._http = _HTTPTransport(
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
            secrets=(self._api_key,) if self._api_key else (),
        )

    def __repr__(self) -> str:
        return f"OpenAIChatClient(model={self.model_id!r}, base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        low_m = self.model_id.lower().rsplit("/", 1)[-1]
        is_reasoning_openai = low_m.startswith(("o1", "o3", "o4")) or (
            low_m.startswith("gpt-") and len(low_m) > 4 and low_m[4].isdigit() and int(low_m[4]) >= 5
        )
        if temperature is not None and not is_reasoning_openai:
            body["temperature"] = float(temperature)
        if max_tokens is not None:
            if is_reasoning_openai:
                body["max_completion_tokens"] = int(max_tokens)
            else:
                body["max_tokens"] = int(max_tokens)
        if seed is not None:
            body["seed"] = int(seed)

        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        out = self._http.post_json(url, self._headers(), body)
        self.calls += 1

        choices = out.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        finish_reason = str(choices[0].get("finish_reason") or "") if choices else ""
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            )

        calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{self.calls}_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=_parse_json_arguments(fn.get("arguments")),
                )
            )

        u = out.get("usage") or {}
        pt = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        ct = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        tt = int(u.get("total_tokens") or (pt + ct))
        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)
        self.usage = self.usage.added(usage)
        return LLMResponse(
            content=str(content),
            tool_calls=tuple(calls),
            usage=usage,
            model=str(out.get("model") or self.model_id),
            finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
        )

    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_tools(messages, []).content


# ---------------------------------------------------------------------------
# Provider 2: OpenAI Responses API (/v1/responses)
# ---------------------------------------------------------------------------


class OpenAIResponsesClient:
    """OpenAI ``/v1/responses`` adapter with optional reasoning effort and reasoning replay."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        effort: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 240.0,
        max_retries: int = 3,
        post_fn: PostFn | None = None,
    ):
        self.model_id = str(model)
        self.base_url = base_url.rstrip("/")
        self.effort = effort
        self._api_key = api_key or ""
        self._extra_headers = dict(extra_headers or {})
        self._reasoning: dict[str, list[dict[str, Any]]] = {}
        self.usage = TokenUsage()
        self.calls = 0
        self._http = _HTTPTransport(
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
            secrets=(self._api_key,) if self._api_key else (),
        )

    def __repr__(self) -> str:
        return f"OpenAIResponsesClient(model={self.model_id!r}, base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_input(self, messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
        items: list[dict[str, Any]] = []
        instructions: str | None = None
        for m in messages:
            role = m.get("role")
            if role == "system":
                instructions = str(m.get("content") or "")
            elif role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": str(m["tool_call_id"]),
                    "output": str(m.get("content") or ""),
                })
            else:
                if m.get("content"):
                    items.append({"role": role, "content": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    items.extend(self._reasoning.get(str(tc["id"]), []))
                    fn = tc.get("function") or {}
                    items.append({
                        "type": "function_call",
                        "call_id": str(tc["id"]),
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments") or "{}",
                    })
        return instructions, items

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        instructions, items = self._build_input(messages)
        body: dict[str, Any] = {
            "model": self.model_id,
            "input": items,
            "store": False,
            "parallel_tool_calls": True,
        }
        if tools:
            body["tools"] = [
                {"type": "function", **t["function"]} if "function" in t else t for t in tools
            ]
        if max_tokens is not None:
            body["max_output_tokens"] = int(max_tokens)
        if instructions:
            body["instructions"] = instructions
        if self.effort and self.effort != "none":
            body["reasoning"] = {"effort": self.effort}
            body["include"] = ["reasoning.encrypted_content"]
        elif temperature is not None:
            body["temperature"] = float(temperature)

        url = self.base_url if self.base_url.endswith("/responses") else f"{self.base_url}/responses"
        out = self._http.post_json(url, self._headers(), body)
        self.calls += 1

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        pending_reasoning: list[dict[str, Any]] = []
        for item in out.get("output") or []:
            itype = item.get("type")
            if itype == "reasoning":
                pending_reasoning.append(
                    {k: item[k] for k in ("type", "id", "summary", "encrypted_content") if k in item}
                )
            elif itype == "function_call":
                cid = str(item.get("call_id") or item.get("id") or f"call_{self.calls}_{len(calls)}")
                calls.append(
                    ToolCall(
                        id=cid,
                        name=str(item.get("name") or ""),
                        arguments=_parse_json_arguments(item.get("arguments")),
                    )
                )
                self._reasoning[cid] = pending_reasoning
                pending_reasoning = []
            elif itype == "message":
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text"):
                        text_parts.append(str(c.get("text") or ""))

        u = out.get("usage") or {}
        pt = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        ct = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
        tt = int(u.get("total_tokens") or (pt + ct))
        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)
        self.usage = self.usage.added(usage)
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tuple(calls),
            usage=usage,
            model=str(out.get("model") or self.model_id),
            finish_reason="tool_calls" if calls else "stop",
        )

    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_tools(messages, []).content


# ---------------------------------------------------------------------------
# Provider 3: Native Anthropic Messages API (/v1/messages)
# ---------------------------------------------------------------------------


class AnthropicClient:
    """Native Anthropic Messages API adapter (``x-api-key`` + ``anthropic-version``).

    Cleanly translates OpenAI tool schemas <-> Anthropic ``tools`` / ``tool_use`` / ``tool_result``.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        anthropic_version: str = "2023-06-01",
        timeout: float = 180.0,
        max_retries: int = 3,
        post_fn: PostFn | None = None,
    ):
        self.model_id = str(model)
        self.base_url = base_url.rstrip("/")
        self._api_key = str(api_key)
        self._anthropic_version = anthropic_version
        self.usage = TokenUsage()
        self.calls = 0
        self._http = _HTTPTransport(
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
            secrets=(self._api_key,),
        )

    def __repr__(self) -> str:
        return f"AnthropicClient(model={self.model_id!r}, base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted = []
        for t in tools or []:
            fn = t.get("function") or t
            converted.append({
                "name": str(fn["name"]),
                "description": str(fn.get("description") or ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            })
        return converted

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                if m.get("content"):
                    system_parts.append(str(m["content"]))
                continue
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": str(m["tool_call_id"]),
                    "content": str(m.get("content") or ""),
                }
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    blocks.append({
                        "type": "tool_use",
                        "id": str(tc["id"]),
                        "name": str(fn.get("name") or ""),
                        "input": _parse_json_arguments(fn.get("arguments")),
                    })
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
                continue
            # user message
            text = str(m.get("content") or "")
            if out and out[-1]["role"] == "user":
                if isinstance(out[-1]["content"], list):
                    out[-1]["content"].append({"type": "text", "text": text})
                else:
                    out[-1]["content"] = str(out[-1]["content"]) + "\n" + text
            else:
                out.append({"role": "user", "content": text})
        system_text = "\n\n".join(system_parts) if system_parts else None
        return system_text, out

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        system_text, anthropic_msgs = self._convert_messages(messages)
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": anthropic_msgs,
            "max_tokens": int(max_tokens or 4096),
        }
        if system_text:
            body["system"] = system_text
        if tools:
            body["tools"] = self._convert_tools(tools)
        if temperature is not None:
            body["temperature"] = float(temperature)

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
        }
        url = self.base_url if self.base_url.endswith("/messages") else f"{self.base_url}/messages"
        out = self._http.post_json(url, headers, body)
        self.calls += 1

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in out.get("content") or []:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{self.calls}_{len(calls)}"),
                        name=str(block.get("name") or ""),
                        arguments=block.get("input") if isinstance(block.get("input"), dict) else {},
                    )
                )

        u = out.get("usage") or {}
        pt = int(u.get("input_tokens") or 0)
        ct = int(u.get("output_tokens") or 0)
        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)
        self.usage = self.usage.added(usage)
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tuple(calls),
            usage=usage,
            model=str(out.get("model") or self.model_id),
            finish_reason=str(out.get("stop_reason") or ("tool_use" if calls else "end_turn")),
        )

    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_tools(messages, []).content


# ---------------------------------------------------------------------------
# Provider 4: Native Google Gemini REST API
# ---------------------------------------------------------------------------


def _clean_gemini_schema(schema: Any) -> Any:
    """Strip JSON-Schema keywords unsupported by Gemini functionDeclarations."""
    if isinstance(schema, list):
        return [_clean_gemini_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    drop = {"additionalProperties", "default", "$schema", "title"}
    out = {}
    for k, v in schema.items():
        if k in drop:
            continue
        out[k] = _clean_gemini_schema(v)
    return out


class GeminiClient:
    """Native Google Gemini REST API adapter (``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``).

    Translates OpenAI tool schemas <-> Gemini ``functionDeclarations`` / ``functionCall`` / ``functionResponse``.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 180.0,
        max_retries: int = 3,
        post_fn: PostFn | None = None,
    ):
        self.model_id = str(model)
        self.base_url = base_url.rstrip("/")
        self._api_key = str(api_key)
        self.usage = TokenUsage()
        self.calls = 0
        self._http = _HTTPTransport(
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
            secrets=(self._api_key,),
        )

    def __repr__(self) -> str:
        return f"GeminiClient(model={self.model_id!r})"

    def close(self) -> None:
        self._http.close()

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        decls = []
        for t in tools or []:
            fn = t.get("function") or t
            decl: dict[str, Any] = {
                "name": str(fn["name"]),
                "description": str(fn.get("description") or ""),
            }
            if fn.get("parameters"):
                decl["parameters"] = _clean_gemini_schema(fn["parameters"])
            decls.append(decl)
        return [{"functionDeclarations": decls}] if decls else []

    @staticmethod
    def _convert_messages(messages: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        call_id_to_name: dict[str, str] = {}

        for m in messages:
            role = m.get("role")
            if role == "system":
                if m.get("content"):
                    system_parts.append(str(m["content"]))
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.get("content"):
                    parts.append({"text": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    call_id_to_name[str(tc.get("id") or "")] = name
                    parts.append({
                        "functionCall": {
                            "name": name,
                            "args": _parse_json_arguments(fn.get("arguments")),
                        }
                    })
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue
            if role == "tool":
                tool_name = str(m.get("name") or call_id_to_name.get(str(m.get("tool_call_id") or ""), "tool"))
                raw_content = m.get("content") or "{}"
                parsed_resp = _parse_json_arguments(raw_content)
                part = {
                    "functionResponse": {
                        "name": tool_name,
                        "response": parsed_resp if isinstance(parsed_resp, dict) else {"result": parsed_resp},
                    }
                }
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
                continue
            # user message
            contents.append({"role": "user", "parts": [{"text": str(m.get("content") or "")}]})

        sys_inst = {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        return sys_inst, contents

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        sys_inst, contents = self._convert_messages(messages)
        body: dict[str, Any] = {"contents": contents}
        if sys_inst:
            body["systemInstruction"] = sys_inst
        g_tools = self._convert_tools(tools)
        if g_tools:
            body["tools"] = g_tools
        gen_cfg: dict[str, Any] = {}
        if temperature is not None:
            gen_cfg["temperature"] = float(temperature)
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = int(max_tokens)
        if gen_cfg:
            body["generationConfig"] = gen_cfg

        url = f"{self.base_url}/models/{self.model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        out = self._http.post_json(url, headers, body)
        self.calls += 1

        candidates = out.get("candidates") or []
        content_obj = (candidates[0].get("content") or {}) if candidates else {}
        finish_reason = str(candidates[0].get("finishReason") or "") if candidates else ""

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for idx, part in enumerate(content_obj.get("parts") or []):
            if "text" in part:
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                calls.append(
                    ToolCall(
                        id=f"gemini_call_{self.calls}_{idx}",
                        name=str(fc.get("name") or ""),
                        arguments=fc.get("args") if isinstance(fc.get("args"), dict) else {},
                    )
                )

        u = out.get("usageMetadata") or {}
        pt = int(u.get("promptTokenCount") or 0)
        ct = int(u.get("candidatesTokenCount") or 0)
        tt = int(u.get("totalTokenCount") or (pt + ct))
        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)
        self.usage = self.usage.added(usage)
        return LLMResponse(
            content="".join(text_parts),
            tool_calls=tuple(calls),
            usage=usage,
            model=self.model_id,
            finish_reason=finish_reason or ("tool_calls" if calls else "STOP"),
        )

    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_tools(messages, []).content


# ---------------------------------------------------------------------------
# Provider 5: Optional LiteLLM Python SDK adapter
# ---------------------------------------------------------------------------


class LiteLLMClient:
    """Optional wrapper around the ``litellm`` Python package (unlocks Bedrock, Vertex, Azure, Cohere, etc.)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_kwargs: dict[str, Any] | None = None,
    ):
        try:
            import litellm
        except ImportError as exc:
            raise ImportError(
                "LiteLLMClient requires the optional `litellm` package: pip install 'toqan-ds[litellm]'"
            ) from exc
        self._litellm = litellm
        self.model_id = str(model)
        self._api_key = api_key
        self._base_url = base_url
        self._extra_kwargs = dict(extra_kwargs or {})
        self.usage = TokenUsage()
        self.calls = 0

    def __repr__(self) -> str:
        return f"LiteLLMClient(model={self.model_id!r})"

    def close(self) -> None:
        return None

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            **self._extra_kwargs,
        }
        if tools:
            kwargs["tools"] = tools
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["api_base"] = self._base_url
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if max_tokens is not None:
            kwargs["max_tokens"] = int(max_tokens)
        if seed is not None:
            kwargs["seed"] = int(seed)

        try:
            resp = self._litellm.completion(**kwargs)
        except Exception as exc:
            raise LLMError(redact_secrets(f"{type(exc).__name__}: {exc}", (self._api_key or "",))) from None
        self.calls += 1

        choice = resp.choices[0]
        msg = choice.message
        content = getattr(msg, "content", None) or ""
        calls: list[ToolCall] = []
        for idx, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            fn = getattr(tc, "function", None)
            calls.append(
                ToolCall(
                    id=str(getattr(tc, "id", f"litellm_{self.calls}_{idx}")),
                    name=str(getattr(fn, "name", "")),
                    arguments=_parse_json_arguments(getattr(fn, "arguments", "{}")),
                )
            )
        u = getattr(resp, "usage", None)
        pt = int(getattr(u, "prompt_tokens", 0) or 0)
        ct = int(getattr(u, "completion_tokens", 0) or 0)
        tt = int(getattr(u, "total_tokens", pt + ct) or (pt + ct))
        usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=tt)
        self.usage = self.usage.added(usage)
        return LLMResponse(
            content=str(content),
            tool_calls=tuple(calls),
            usage=usage,
            model=str(getattr(resp, "model", None) or self.model_id),
            finish_reason=str(getattr(choice, "finish_reason", "") or ("tool_calls" if calls else "stop")),
        )

    def complete(self, messages: list[dict]) -> str:
        return self.complete_with_tools(messages, []).content


# ---------------------------------------------------------------------------
# Provider-agnostic smart factory
# ---------------------------------------------------------------------------

_OPENAI_COMPAT_PROVIDERS: dict[str, tuple[str, str, str]] = {
    # provider -> (default_base_url, default_key_env, default_model)
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", "accounts/fireworks/models/llama-v3p3-70b-instruct"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", "qwen2.5:14b"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY", "default"),
}

_AUTO_ENV_ORDER: tuple[tuple[str, str], ...] = (
    ("OPENAI_API_KEY", "openai"),
    ("ANTHROPIC_API_KEY", "anthropic"),
    ("GEMINI_API_KEY", "gemini"),
    ("GOOGLE_API_KEY", "gemini"),
    ("OPENROUTER_API_KEY", "openrouter"),
    ("GROQ_API_KEY", "groq"),
    ("DEEPSEEK_API_KEY", "deepseek"),
    ("TOGETHER_API_KEY", "together"),
    ("FIREWORKS_API_KEY", "fireworks"),
    ("LITELLM_API_KEY", "openai_compatible"),
    ("LLM_API_KEY", "openai_compatible"),
)


def _strip_prefix(model: str, prefix: str) -> str:
    return model[len(prefix):] if model.lower().startswith(prefix.lower()) else model


def _infer_provider_and_model(
    model: str | None,
    provider: str | None,
    base_url: str | None,
    env: Mapping[str, str],
) -> tuple[str, str]:
    """Resolve ``(provider, model_id)`` from explicit args, model prefix, base_url, or env vars."""
    m = (model or "").strip()
    p = (provider or "").strip().lower()

    # Check model prefixes when provider isn't explicitly forced
    if not p and m:
        low = m.lower()
        for pref, prov in (
            ("openai/", "openai"),
            ("anthropic/", "anthropic"),
            ("google/", "gemini"),
            ("gemini/", "gemini"),
            ("openrouter/", "openrouter"),
            ("groq/", "groq"),
            ("deepseek/", "deepseek"),
            ("together/", "together"),
            ("fireworks/", "fireworks"),
            ("ollama/", "ollama"),
            ("vllm/", "vllm"),
            ("litellm/", "litellm"),
        ):
            if low.startswith(pref):
                p = prov
                if prov not in ("openrouter", "together", "fireworks"):
                    m = _strip_prefix(m, pref)
                else:
                    m = _strip_prefix(m, pref)
                break
        if not p:
            if low.startswith("claude-"):
                p = "anthropic"
            elif low.startswith("gemini-"):
                p = "gemini"
            elif base_url or env.get("LITELLM_BASE_URL") or env.get("OPENAI_BASE_URL") or env.get("LLM_BASE_URL"):
                p = "openai_compatible"

    # If still unknown, auto-detect from environment variables
    if not p:
        if base_url or env.get("LITELLM_BASE_URL") or env.get("OPENAI_BASE_URL") or env.get("LLM_BASE_URL"):
            p = "openai_compatible"
        else:
            for env_name, env_prov in _AUTO_ENV_ORDER:
                if env.get(env_name, "").strip():
                    p = env_prov
                    break
            else:
                p = "openai"

    # Strip redundant prefix if provider was also passed explicitly
    if m.lower().startswith(f"{p}/") and p in (
        "openai", "anthropic", "gemini", "groq", "deepseek", "ollama", "vllm", "litellm"
    ):
        m = _strip_prefix(m, f"{p}/")
    if p == "google":
        p = "gemini"
        m = _strip_prefix(m, "google/")

    if not m:
        if p == "anthropic":
            m = "claude-sonnet-4-20250514"
        elif p == "gemini":
            m = "gemini-2.5-flash"
        elif p in _OPENAI_COMPAT_PROVIDERS:
            m = _OPENAI_COMPAT_PROVIDERS[p][2]
        else:
            m = env.get("LLM_MODEL") or env.get("OPENAI_MODEL") or "gpt-4o-mini"

    return p, m


def create_llm_client(
    model: str | LLMClient | ToolLLMClient | None = None,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    base_url: str | None = None,
    api_mode: str | None = None,
    effort: str | None = None,
    factory: str | None = None,
    timeout: float = 180.0,
    max_retries: int = 3,
    extra_headers: dict[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
    post_fn: PostFn | None = None,
) -> LLMClient | ToolLLMClient:
    """Create a provider-agnostic LLM client from any API key, base URL, provider name, or custom factory.

    Examples:
        - ``create_llm_client("gpt-4o-mini")`` (uses ``OPENAI_API_KEY`` + optional ``OPENAI_BASE_URL``)
        - ``create_llm_client("claude-sonnet-4-20250514")`` (uses ``ANTHROPIC_API_KEY``)
        - ``create_llm_client("gemini-2.5-flash")`` (uses ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``)
        - ``create_llm_client("ollama/qwen2.5:14b")`` (no API key needed; connects to ``localhost:11434/v1``)
        - ``create_llm_client("openrouter/anthropic/claude-3.7-sonnet")`` (uses ``OPENROUTER_API_KEY``)
        - ``create_llm_client("my-model", base_url="http://localhost:4000/v1", api_key_env="LITELLM_API_KEY")``
        - ``create_llm_client(factory="my_pkg.llm:build_client", api_key_env="MY_KEY")``
        - ``create_llm_client(existing_client_instance)`` (returned as-is)
    """
    if model is not None and not isinstance(model, str):
        if hasattr(model, "complete_with_tools") or hasattr(model, "complete"):
            return model
        raise TypeError(f"Expected model name or LLMClient/ToolLLMClient, got {type(model).__name__}")

    env = environ if environ is not None else os.environ

    # Custom "module:factory" hook
    factory_spec = factory
    if factory_spec is None and isinstance(provider, str) and _FACTORY_RE.match(provider):
        factory_spec = provider
    if factory_spec is not None:
        if not _FACTORY_RE.match(factory_spec):
            raise ValueError(f"Invalid factory spec {factory_spec!r}; expected 'package.module:callable'")
        mod_name, _, attr = factory_spec.partition(":")
        fn = getattr(importlib.import_module(mod_name), attr)
        resolved_key = api_key if api_key is not None else (env.get(api_key_env, "") if api_key_env else None)
        client = fn(model=model, api_key=resolved_key, base_url=base_url)
        if not (hasattr(client, "complete_with_tools") or hasattr(client, "complete")):
            raise TypeError(f"Factory {factory_spec!r} returned an object without complete/complete_with_tools")
        return client

    resolved_provider, resolved_model = _infer_provider_and_model(model, provider, base_url, env)

    def _resolve_key(default_envs: tuple[str, ...], *, required: bool = True) -> str:
        if api_key is not None:
            return api_key
        if api_key_env:
            val = env.get(api_key_env, "").strip()
            if val or not required:
                return val
            raise MissingAPIKeyError(f"Environment variable {api_key_env!r} is not set.")
        for candidate_env in default_envs:
            val = env.get(candidate_env, "").strip()
            if val:
                return val
        if not required:
            return ""
        names = " or ".join(default_envs)
        raise MissingAPIKeyError(
            f"No API key found for provider {resolved_provider!r}. "
            f"Set {names}, pass api_key=..., or use DFS-only mode (no LLM required)."
        )

    if resolved_provider == "anthropic":
        key = _resolve_key(("ANTHROPIC_API_KEY",), required=True)
        url = base_url or env.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1"
        return AnthropicClient(
            resolved_model,
            api_key=key,
            base_url=url,
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
        )

    if resolved_provider == "gemini":
        key = _resolve_key(("GEMINI_API_KEY", "GOOGLE_API_KEY"), required=True)
        url = base_url or env.get("GEMINI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta"
        return GeminiClient(
            resolved_model,
            api_key=key,
            base_url=url,
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
        )

    if resolved_provider == "litellm":
        key = _resolve_key(("LITELLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"), required=False) or None
        url = base_url or env.get("LITELLM_BASE_URL")
        return LiteLLMClient(resolved_model, api_key=key, base_url=url)

    # OpenAI / OpenAI-compatible (Chat or Responses)
    if resolved_provider in _OPENAI_COMPAT_PROVIDERS:
        default_url, default_env, _ = _OPENAI_COMPAT_PROVIDERS[resolved_provider]
        key_required = resolved_provider not in ("ollama", "vllm")
        env_candidates = (default_env, "OPENAI_API_KEY", "LLM_API_KEY") if resolved_provider == "openai" else (default_env,)
        key = _resolve_key(env_candidates, required=key_required)
        url = (
            base_url
            or (env.get("OPENAI_BASE_URL") if resolved_provider == "openai" else None)
            or (env.get("OLLAMA_BASE_URL") if resolved_provider == "ollama" else None)
            or default_url
        )
    else:
        # Generic openai_compatible / proxy / LiteLLM HTTP gateway
        key = _resolve_key(("LITELLM_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"), required=False)
        url = (
            base_url
            or env.get("LITELLM_BASE_URL")
            or env.get("OPENAI_BASE_URL")
            or env.get("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )

    mode = (api_mode or env.get("LLM_API_MODE") or "").strip().lower()
    if resolved_provider == "openai_responses" or mode == "responses":
        return OpenAIResponsesClient(
            resolved_model,
            api_key=key,
            base_url=url,
            effort=effort,
            extra_headers=extra_headers,
            timeout=timeout,
            max_retries=max_retries,
            post_fn=post_fn,
        )
    return OpenAIChatClient(
        resolved_model,
        api_key=key,
        base_url=url,
        extra_headers=extra_headers,
        timeout=timeout,
        max_retries=max_retries,
        post_fn=post_fn,
    )


# ---------------------------------------------------------------------------
# Deterministic offline test / CI clients
# ---------------------------------------------------------------------------


class FakeLLM:
    """Plays back scripted replies. When exhausted, returns a ``submit`` action so loops terminate."""

    def __init__(self, script: list[Any], *, model_id: str = "fake"):
        self.script = list(script)
        self.model_id = model_id
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict]) -> str:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            return '{"action": "submit"}'
        item = self.script.pop(0)
        return item(messages) if callable(item) else item


class MockLLMClient:
    """Deterministic offline client supporting both ``complete`` and native ``complete_with_tools``."""

    def __init__(
        self,
        script: list[Any],
        *,
        model_id: str = "mock-sql-agent",
        tokens_per_call: tuple[int, int] = (120, 40),
    ):
        self.script = list(script)
        self.model_id = model_id
        self.tokens_per_call = tokens_per_call
        self.calls: list[dict[str, Any]] = []
        self.usage = TokenUsage()
        self._call_counter = 0

    def close(self) -> None:
        return None

    def _next_call_id(self) -> str:
        self._call_counter += 1
        return f"call_mock_{self._call_counter}"

    def _coerce(self, item: Any) -> LLMResponse:
        pt, ct = self.tokens_per_call
        default_usage = TokenUsage(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct)
        if isinstance(item, LLMResponse):
            usage = item.usage if item.usage.total_tokens else default_usage
            return LLMResponse(
                content=item.content,
                tool_calls=item.tool_calls,
                usage=usage,
                model=item.model or self.model_id,
                finish_reason=item.finish_reason or ("tool_calls" if item.tool_calls else "stop"),
            )
        if isinstance(item, dict):
            if "tool" in item:
                tc = ToolCall(
                    id=str(item.get("id") or self._next_call_id()),
                    name=str(item["tool"]),
                    arguments=dict(item.get("arguments") or {}),
                )
                return LLMResponse(
                    content=str(item.get("content") or ""),
                    tool_calls=(tc,),
                    usage=default_usage,
                    model=self.model_id,
                    finish_reason="tool_calls",
                )
            if "tool_calls" in item:
                calls = tuple(
                    ToolCall(
                        id=str(tc.get("id") or self._next_call_id()),
                        name=str(tc["name"]),
                        arguments=dict(tc.get("arguments") or {}),
                    )
                    for tc in item["tool_calls"]
                )
                return LLMResponse(
                    content=str(item.get("content") or ""),
                    tool_calls=calls,
                    usage=default_usage,
                    model=self.model_id,
                    finish_reason="tool_calls",
                )
            return LLMResponse(
                content=str(item.get("content") or json.dumps(item)),
                tool_calls=(),
                usage=default_usage,
                model=self.model_id,
                finish_reason="stop",
            )
        return LLMResponse(
            content=str(item),
            tool_calls=(),
            usage=default_usage,
            model=self.model_id,
            finish_reason="stop",
        )

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append({
            "messages": [dict(m) for m in messages],
            "tools": [dict(t) for t in tools],
            "seed": seed,
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
        if not self.script:
            raw: Any = {"tool": "finish", "arguments": {"summary": "script exhausted"}}
        else:
            item = self.script.pop(0)
            if callable(item):
                try:
                    raw = item(messages, tools)
                except TypeError:
                    raw = item(messages)
            else:
                raw = item
        resp = self._coerce(raw)
        self.usage = self.usage.added(resp.usage)
        return resp

    def complete(self, messages: list[dict]) -> str:
        resp = self.complete_with_tools(messages, [])
        if resp.tool_calls:
            tc = resp.tool_calls[0]
            return json.dumps({"action": tc.name, **tc.arguments})
        return resp.content
