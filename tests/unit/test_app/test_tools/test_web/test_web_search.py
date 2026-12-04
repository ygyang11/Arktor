"""Tests for web_search tool output formatting."""
from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from agent_app.tools.web.web_search import (
    _format_result,
    _format_search_results,
    web_search,
)
from agent_harness.core.config import SearchConfig
from agent_harness.core.errors import ToolValidationError

# `agent_app.tools.web` re-exports the tool under the module's name, so patch via sys.modules.
search_module = importlib.import_module("agent_app.tools.web.web_search")


class TestWebSearchValidation:
    async def test_empty_query_rejected(self) -> None:
        with pytest.raises(ToolValidationError):
            await web_search.execute(query="   ")


class TestFormatResult:
    def test_includes_snippet_label(self) -> None:
        result = _format_result(1, "Title", "summary text", "https://example.com")
        assert "[snippet]" in result
        assert "Title" in result
        assert "https://example.com" in result

    def test_index_is_included(self) -> None:
        result = _format_result(3, "Third", "content", "https://example.com")
        assert result.startswith("3.")

    def test_url_on_separate_line(self) -> None:
        result = _format_result(1, "T", "S", "https://x.com")
        lines = result.strip().splitlines()
        assert any("URL: https://x.com" in line for line in lines)


class TestFormatSearchResults:
    def test_includes_web_fetch_hint(self) -> None:
        results = [("Title", "summary", "https://example.com")]
        output = _format_search_results(results)
        assert "web_fetch" in output
        assert "full page content" in output

    def test_multiple_results_numbered(self) -> None:
        results = [
            ("First", "s1", "https://a.com"),
            ("Second", "s2", "https://b.com"),
        ]
        output = _format_search_results(results)
        assert "1. First" in output
        assert "2. Second" in output

    def test_empty_results_still_has_hint(self) -> None:
        output = _format_search_results([])
        assert "web_fetch" in output


class TestKeenableSearch:
    @staticmethod
    def _patch_client(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        real_client = httpx.AsyncClient

        def factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)

    async def test_keyless_uses_public_endpoint_with_app_title(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(
                200,
                json={"results": [{"title": "T", "url": "https://a.test/", "snippet": "S", "description": "D"}]},
            )

        self._patch_client(monkeypatch, handler)
        out = await search_module._search_keenable("q", 3, "")

        assert seen[0].url.path == "/v1/search/public"
        assert seen[0].headers["X-Keenable-Title"] == "Arktor"
        assert "x-api-key" not in seen[0].headers
        assert json.loads(seen[0].content) == {"query": "q", "max_results": 3}
        assert "1. T" in out and "[snippet] S" in out and "URL: https://a.test/" in out

    async def test_keyed_uses_api_key_header(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"results": [{"title": "T", "url": "u", "description": "D"}]})

        self._patch_client(monkeypatch, handler)
        out = await search_module._search_keenable("q", 5, "keen_test")

        assert seen[0].url.path == "/v1/search"
        assert seen[0].headers["X-API-Key"] == "keen_test"
        assert "x-keenable-title" not in seen[0].headers
        assert "[snippet] D" in out  # falls back to description

    async def test_no_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_client(monkeypatch, lambda r: httpx.Response(200, json={"results": []}))
        assert await search_module._search_keenable("nothing", 5, "") == "No results found for: nothing"

    async def test_http_error_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_client(monkeypatch, lambda r: httpx.Response(429, json={}))
        out = await search_module._search_keenable("q", 5, "")
        assert out.startswith("Error:") and "429" in out

    async def test_web_search_dispatches_to_keenable_without_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
        monkeypatch.setattr(
            search_module, "resolve_search_config", lambda _cfg: SearchConfig(provider="keenable")
        )
        called: dict[str, Any] = {}

        async def fake(query: str, max_results: int, api_key: str) -> str:
            called.update(query=query, max_results=max_results, api_key=api_key)
            return "ok"

        monkeypatch.setattr(search_module, "_search_keenable", fake)
        result = await web_search.execute(query="hello", max_results=2)
        assert called == {"query": "hello", "max_results": 2, "api_key": ""}
        assert "ok" in str(result.output if hasattr(result, "output") else result)
