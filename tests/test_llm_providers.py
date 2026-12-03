# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Tests for provider- and API-key-agnostic LLM adapters in sql_agent/llm.py."""

from __future__ import annotations

import json
import sys
import types

import pytest

from toqan_ds.sql_agent.llm import (
    AnthropicClient,
    GeminiClient,
    LLMError,
    MissingAPIKeyError,
    MockLLMClient,
    OpenAIChatClient,
    OpenAIResponsesClient,
    create_llm_client,
    redact_secrets,
)
from toqan_ds.sql_agent.tools import TOOL_SCHEMAS


def test_openai_chat_client_tool_call_and_custom_base_url():
    captured = {}

    def fake_post(url, headers, body, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return 200, json.dumps({
            "model": "qwen2.5:14b",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "inspect_schema", "arguments": '{"table": "orders"}'},
                    }],
                },
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })

    # Ollama needs zero API key
    client = create_llm_client("ollama/qwen2.5:14b", environ={}, post_fn=fake_post)
    assert isinstance(client, OpenAIChatClient)
    resp = client.complete_with_tools([{"role": "user", "content": "hi"}], TOOL_SCHEMAS[:1])
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in captured["headers"]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "inspect_schema"
    assert resp.tool_calls[0].arguments == {"table": "orders"}
    assert resp.usage.total_tokens == 125


def test_openai_responses_client_and_reasoning_replay():
    calls = []

    def fake_post(url, headers, body, timeout):
        calls.append({"url": url, "body": body})
        if len(calls) == 1:
            return 200, json.dumps({
                "model": "o3-mini",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc_blob"},
                    {"type": "function_call", "call_id": "fc_1", "name": "inspect_schema", "arguments": "{}"},
                ],
                "usage": {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70},
            })
        return 200, json.dumps({
            "model": "o3-mini",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 80, "output_tokens": 10, "total_tokens": 90},
        })

    client = OpenAIResponsesClient("o3-mini", api_key="sk-test-secret-123456", effort="low", post_fn=fake_post)
    assert "sk-test-secret" not in repr(client)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    r1 = client.complete_with_tools(msgs, TOOL_SCHEMAS[:1])
    assert r1.tool_calls[0].id == "fc_1"
    msgs.append({"role": "assistant", "content": "", "tool_calls": [r1.tool_calls[0].to_openai_dict()]})
    msgs.append({"role": "tool", "tool_call_id": "fc_1", "content": '{"ok": true}'})
    r2 = client.complete_with_tools(msgs, TOOL_SCHEMAS[:1])
    assert r2.content == "done"
    # Verify reasoning item was replayed on turn 2
    assert any(item.get("type") == "reasoning" for item in calls[1]["body"]["input"])


def test_anthropic_client_native_translation():
    captured = {}

    def fake_post(url, headers, body, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return 200, json.dumps({
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Let me inspect."},
                {"type": "tool_use", "id": "toolu_1", "name": "inspect_schema", "input": {"table": "orders"}},
            ],
            "usage": {"input_tokens": 90, "output_tokens": 30},
        })

    client = create_llm_client(
        "claude-sonnet-4-20250514",
        environ={"ANTHROPIC_API_KEY": "sk-ant-test-key-999999"},
        post_fn=fake_post,
    )
    assert isinstance(client, AnthropicClient)
    assert "sk-ant" not in repr(client)

    msgs = [
        {"role": "system", "content": "Be strict."},
        {"role": "user", "content": "Start."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t0", "type": "function", "function": {"name": "inspect_schema", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t0", "content": '{"ok": true}'},
    ]
    resp = client.complete_with_tools(msgs, TOOL_SCHEMAS[:2])
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test-key-999999"
    assert captured["body"]["system"] == "Be strict."
    assert captured["body"]["tools"][0]["input_schema"]["type"] == "object"
    assert resp.tool_calls[0].name == "inspect_schema"
    assert resp.tool_calls[0].arguments == {"table": "orders"}
    assert resp.usage.total_tokens == 120


def test_gemini_client_native_translation():
    captured = {}

    def fake_post(url, headers, body, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        return 200, json.dumps({
            "candidates": [{
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"functionCall": {"name": "finish", "args": {"summary": "all done"}}}],
                },
            }],
            "usageMetadata": {"promptTokenCount": 75, "candidatesTokenCount": 15, "totalTokenCount": 90},
        })

    client = create_llm_client(
        "gemini-2.5-flash",
        environ={"GEMINI_API_KEY": "AIzaSyTestFakeKeyForUnitTest12345"},
        post_fn=fake_post,
    )
    assert isinstance(client, GeminiClient)
    resp = client.complete_with_tools(
        [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Go"}],
        TOOL_SCHEMAS[:1],
    )
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "AIzaSyTestFakeKeyForUnitTest12345"
    # Verify Gemini schema cleaning stripped additionalProperties
    params = captured["body"]["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "additionalProperties" not in params
    assert resp.tool_calls[0].name == "finish"
    assert resp.tool_calls[0].arguments == {"summary": "all done"}


def test_create_llm_client_auto_detection_factory_and_passthrough():
    # Direct passthrough
    mock = MockLLMClient([])
    assert create_llm_client(mock) is mock

    # Auto-detect Anthropic from env when model is omitted
    c_ant = create_llm_client(environ={"ANTHROPIC_API_KEY": "sk-ant-abc123456"})
    assert isinstance(c_ant, AnthropicClient)

    # Auto-detect OpenRouter from prefix
    c_or = create_llm_client("openrouter/anthropic/claude-3.5-sonnet", environ={"OPENROUTER_API_KEY": "dummy-openrouter-key"})
    assert isinstance(c_or, OpenAIChatClient)
    assert "openrouter.ai" in c_or.base_url

    # Missing key raises MissingAPIKeyError
    with pytest.raises(MissingAPIKeyError):
        create_llm_client("gpt-4o-mini", environ={})

    # Custom module:factory hook
    mod = types.ModuleType("_test_custom_llm_factory")
    mod.make = lambda model=None, api_key=None, base_url=None: MockLLMClient([], model_id=model or "custom")
    sys.modules["_test_custom_llm_factory"] = mod
    try:
        c_custom = create_llm_client("my-m", factory="_test_custom_llm_factory:make")
        assert isinstance(c_custom, MockLLMClient)
        assert c_custom.model_id == "my-m"
    finally:
        sys.modules.pop("_test_custom_llm_factory", None)


def test_secret_redaction_in_errors():
    secret = "sk-super-secret-token-abcdef123456"

    def failing_post(url, headers, body, timeout):
        return 401, f"Invalid key Bearer {secret} in request"

    client = OpenAIChatClient("gpt-4o-mini", api_key=secret, post_fn=failing_post, max_retries=1)
    with pytest.raises(LLMError) as exc:
        client.complete([{"role": "user", "content": "hi"}])
    assert secret not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)
    assert secret not in redact_secrets(f"token={secret}", (secret,))
