"""Tests for the web_search tool."""
from __future__ import annotations

import json
import sys

import pytest

from agent_app.tools.web.web_search import (
    _CFG,
    _format_result,
    _format_search_results,
    web_search,
)
from agent_harness.core.config import SearchConfig
from agent_harness.core.errors import ToolValidationError
from agent_harness.utils.token_counter import count_tokens


class TestWebSearchValidation:
    async def test_empty_query_rejected(self) -> None:
        with pytest.raises(ToolValidationError):
            await web_search.execute(query="   ")


class TestDeepSeekSearch:
    def _mock_search(
        self, monkeypatch: pytest.MonkeyPatch, body: str, status: int = 200,
    ) -> dict[str, object]:
        module = sys.modules["agent_app.tools.web.web_search"]
        cfg = SearchConfig(provider="deepseek", deepseek_api_key="test-key")
        captured: dict[str, object] = {}

        async def _fake_post(url: str, **kwargs: object) -> tuple[int, str]:
            captured["url"] = url
            captured.update(kwargs)
            return status, body

        monkeypatch.setattr(module, "resolve_search_config", lambda _: cfg)
        monkeypatch.setattr(module, "http_post_json_with_retry", _fake_post)
        return captured

    async def test_sends_query_and_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured = self._mock_search(monkeypatch, '{"results": []}')
        await web_search.execute(query="example", max_results=2)

        assert captured["url"] == "https://api.deepseek.com/v1/tools/search"
        assert captured["headers"] == {"Authorization": "Bearer test-key"}
        assert captured["json_body"] == {"query": "example", "count": 2}

    async def test_preserves_result_order_and_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [
            {"title": "First", "snippet": "one", "url": "https://a.com"},
            {"title": "Second", "snippet": "two", "url": "https://b.com"},
            {"title": "Third", "snippet": "three", "url": "https://c.com"},
        ]
        self._mock_search(monkeypatch, json.dumps({"results": items}))
        result = await web_search.execute(query="example", max_results=2)

        assert "1. First\n   [snippet] one\n   URL: https://a.com" in result
        assert "2. Second\n   [snippet] two\n   URL: https://b.com" in result
        assert "Third" not in result

    async def test_truncates_long_snippets(self, monkeypatch: pytest.MonkeyPatch) -> None:
        item = {"title": "First", "snippet": "word " * 2_000, "url": "https://a.com"}
        self._mock_search(monkeypatch, json.dumps({"results": [item]}))
        result = await web_search.execute(query="example")

        snippet = result.splitlines()[1].strip().removeprefix("[snippet] ")
        assert snippet.startswith("word") and snippet.endswith("...")
        assert count_tokens(snippet) <= _CFG.max_snippet_tokens

    async def test_empty_results(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._mock_search(monkeypatch, '{"results": []}')
        result = await web_search.execute(query="example")
        assert result == "No results found for: example"

    @pytest.mark.parametrize("body", [
        "invalid json",
        "{}",
        '{"results": null}',
        '{"results": [null]}',
        '{"results": [{"title": "First", "snippet": null, "url": "https://a.com"}]}',
    ])
    async def test_invalid_response(self, monkeypatch: pytest.MonkeyPatch, body: str) -> None:
        self._mock_search(monkeypatch, body)
        result = await web_search.execute(query="example")
        assert result == "Error: DeepSeek returned an unreadable response."

    async def test_http_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._mock_search(monkeypatch, "Unauthorized", status=401)
        result = await web_search.execute(query="example")
        assert result == "Error: DeepSeek API returned HTTP 401."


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
