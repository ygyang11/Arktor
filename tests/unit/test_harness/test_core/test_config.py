"""Tests for agent_harness.core.config — HarnessConfig defaults, from_env, merge."""
from __future__ import annotations

import pytest

from agent_harness.core.config import (
    ApprovalConfig,
    HarnessConfig,
    LLMConfig,
    MemoryConfig,
    PaperConfig,
    SandboxConfig,
    SearchConfig,
    SubModelConfig,
    ToolConfig,
    TracingConfig,
    resolve_llm_config,
    resolve_sub_llm_config,
    resolve_paper_config,
    resolve_search_config,
    resolve_tool_config,
)


class TestLLMConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ARKTOR_LLM_BASE_URL", raising=False)
        cfg = LLMConfig()
        assert cfg.provider == "openai"
        assert cfg.model == "gpt-4o"
        assert cfg.temperature == 0.7
        assert cfg.max_tokens == 4096
        assert cfg.timeout == 120.0
        assert cfg.base_url is None
        assert cfg.max_retries == 3
        assert cfg.retry_delay == 1.0

    def test_api_key_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cfg = LLMConfig()
        assert cfg.api_key == "sk-test"

    def test_api_key_explicit_overrides_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
        cfg = LLMConfig(api_key="sk-explicit")
        assert cfg.api_key == "sk-explicit"

    def test_anthropic_api_key_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
        cfg = LLMConfig(provider="anthropic")
        assert cfg.api_key == "ak-test"

    def test_blank_fields_fall_back_to_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("ARKTOR_LLM_BASE_URL", "https://example.com/v1")
        cfg = LLMConfig(api_key="", base_url="")
        assert cfg.api_key == "sk-test"
        assert cfg.base_url == "https://example.com/v1"

    @pytest.mark.parametrize(
        "sub_model",
        [None, {}, {"model": "", "reasoning_effort": ""}],
    )
    def test_empty_sub_model_is_not_enabled(self, sub_model: object) -> None:
        cfg = LLMConfig(sub_model=sub_model)  # type: ignore[arg-type]
        assert resolve_sub_llm_config(cfg) is None

    def test_sub_model_without_effort_uses_provider_default(self) -> None:
        cfg = LLMConfig(sub_model={"model": "gpt-mini", "reasoning_effort": ""})
        assert cfg.sub_model is not None
        assert cfg.sub_model.model == "gpt-mini"
        assert cfg.sub_model.reasoning_effort is None

    def test_sub_model_preserves_effort(self) -> None:
        cfg = LLMConfig(
            sub_model={"model": "gpt-mini", "reasoning_effort": "low"},
        )
        assert cfg.sub_model == SubModelConfig(
            model="gpt-mini",
            reasoning_effort="low",
        )

    def test_sub_model_requires_model_for_effort(self) -> None:
        with pytest.raises(ValueError, match="model is required"):
            LLMConfig(sub_model={"model": "", "reasoning_effort": "low"})

    def test_sub_model_forbids_unknown_fields(self) -> None:
        with pytest.raises(ValueError, match="extra_forbidden"):
            LLMConfig(sub_model={"model": "gpt-mini", "temperature": 0.2})

    def test_resolve_sub_llm_config_inherits_main_fields(self) -> None:
        cfg = LLMConfig(
            provider="anthropic",
            model="claude-main",
            temperature=0.3,
            max_tokens=8192,
            api_key="key",
            base_url="https://example.com",
            timeout=200.0,
            max_retries=7,
            retry_delay=2.0,
            reasoning_effort="high",
            sub_model={"model": "claude-sub", "reasoning_effort": "low"},
        )

        sub = resolve_sub_llm_config(cfg)

        assert sub is not None
        assert sub.provider == "anthropic"
        assert sub.model == "claude-sub"
        assert sub.temperature == 0.3
        assert sub.max_tokens == 8192
        assert sub.api_key == "key"
        assert sub.base_url == "https://example.com"
        assert sub.timeout == 200.0
        assert sub.max_retries == 7
        assert sub.retry_delay == 2.0
        assert sub.reasoning_effort == "low"
        assert sub.sub_model is None


class TestToolConfig:
    def test_defaults(self) -> None:
        cfg = ToolConfig()
        assert cfg.max_concurrency == 5
        assert cfg.default_timeout == 30.0
        assert cfg.sandbox.enabled is False


class TestSandboxConfig:
    def test_defaults(self) -> None:
        cfg = SandboxConfig()
        assert cfg.enabled is False
        assert cfg.docker.image == "python:3.11-slim"
        assert cfg.docker.network == "none"
        assert cfg.docker.setup == ""
        assert cfg.docker.setup_timeout == 300
        assert cfg.docker.volumes == []

    def test_nested_in_tool_config(self) -> None:
        cfg = ToolConfig()
        assert isinstance(cfg.sandbox, SandboxConfig)
        assert cfg.sandbox.enabled is False

    def test_from_dict(self) -> None:
        data = {
            "enabled": True,
            "docker": {
                "image": "ubuntu:22.04",
                "network": "bridge",
                "memory": "1g",
                "cpus": 2.0,
                "volumes": ["/data:/data:ro"],
            },
        }
        cfg = SandboxConfig.model_validate(data)
        assert cfg.enabled is True
        assert cfg.docker.image == "ubuntu:22.04"
        assert cfg.docker.cpus == 2.0
        assert cfg.docker.volumes == ["/data:/data:ro"]


class TestMemoryConfig:
    def test_defaults(self) -> None:
        cfg = MemoryConfig()
        assert cfg.max_tokens == 100000
        assert cfg.strategy == "summarize"
        assert cfg.forget_threshold == 0.3
        assert cfg.compression.threshold == 0.75
        assert cfg.compression.retain_count == 6


class TestTracingConfig:
    def test_defaults(self) -> None:
        cfg = TracingConfig()
        assert cfg.enabled is True
        assert cfg.exporter == "both"
        assert cfg.export_path == "./traces"


class TestHarnessConfig:
    def test_defaults(self) -> None:
        cfg = HarnessConfig()
        assert cfg.verbose is False
        assert cfg.llm.provider == "openai"
        assert cfg.tool.max_concurrency == 5
        assert cfg.memory.max_tokens == 100000
        assert cfg.tracing.enabled is True

    def test_from_env_llm_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARKTOR_LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ARKTOR_LLM_MODEL", "claude-3")
        monkeypatch.setenv("ARKTOR_LLM_TEMPERATURE", "0.5")
        monkeypatch.setenv("ARKTOR_LLM_MAX_TOKENS", "2048")

        cfg = HarnessConfig.from_env()
        assert cfg.llm.provider == "anthropic"
        assert cfg.llm.model == "claude-3"
        assert cfg.llm.temperature == 0.5
        assert cfg.llm.max_tokens == 2048

    def test_from_env_verbose(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARKTOR_VERBOSE", "true")
        cfg = HarnessConfig.from_env()
        assert cfg.verbose is True

    def test_from_env_verbose_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARKTOR_VERBOSE", "no")
        cfg = HarnessConfig.from_env()
        assert cfg.verbose is False

    def test_from_env_tracing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ARKTOR_TRACING_ENABLED", "0")
        cfg = HarnessConfig.from_env()
        assert cfg.tracing.enabled is False

    def test_from_env_no_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ARKTOR_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("ARKTOR_LLM_MODEL", raising=False)
        monkeypatch.delenv("ARKTOR_LLM_TEMPERATURE", raising=False)
        monkeypatch.delenv("ARKTOR_LLM_MAX_TOKENS", raising=False)
        monkeypatch.delenv("ARKTOR_VERBOSE", raising=False)
        monkeypatch.delenv("ARKTOR_TRACING_ENABLED", raising=False)
        cfg = HarnessConfig.from_env()
        assert cfg.llm.provider == "openai"

    def test_merge_other_overrides(self) -> None:
        base = HarnessConfig()
        other = HarnessConfig(llm=LLMConfig(model="gpt-3.5"), verbose=True)
        merged = base.merge(other)
        assert merged.llm.model == "gpt-3.5"
        assert merged.verbose is True
        assert merged.llm.provider == "openai"

    def test_merge_preserves_base_when_other_default(self) -> None:
        base = HarnessConfig(llm=LLMConfig(temperature=0.2))
        other = HarnessConfig()
        merged = base.merge(other)
        assert merged.llm.temperature == 0.2

    def test_merge_deep_nested(self) -> None:
        base = HarnessConfig(memory=MemoryConfig(max_tokens=200000))
        other = HarnessConfig(memory=MemoryConfig(forget_threshold=0.5))
        merged = base.merge(other)
        assert merged.memory.max_tokens == 200000
        assert merged.memory.forget_threshold == 0.5

    def test_from_yaml_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            HarnessConfig.from_yaml("/nonexistent/arktor.yaml")

    def test_search_config_in_harness(self) -> None:
        cfg = HarnessConfig()
        assert cfg.search.provider == "tavily"
        assert cfg.search.tavily_api_key is None or isinstance(cfg.search.tavily_api_key, str)

    def test_load_merges_yaml_and_env(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "arktor.yaml"
        path.write_text(
            "llm:\n"
            "  provider: openai\n"
            "  model: yaml-model\n"
            "tracing:\n"
            "  enabled: false\n"
        )
        monkeypatch.delenv("ARKTOR_TRACING_ENABLED", raising=False)
        monkeypatch.setenv("ARKTOR_LLM_MODEL", "env-model")

        cfg = HarnessConfig.load(path, env_override=True)

        assert cfg.llm.model == "env-model"
        assert cfg.tracing.enabled is False
        assert HarnessConfig.get() is cfg

    def test_load_env_merge_preserves_yaml_sub_model(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "arktor.yaml"
        path.write_text(
            "llm:\n"
            "  model: yaml-main\n"
            "  sub_model:\n"
            "    model: yaml-sub\n"
            "    reasoning_effort: low\n"
        )
        monkeypatch.setenv("ARKTOR_LLM_MODEL", "env-main")

        cfg = HarnessConfig.load(path, env_override=True)

        assert cfg.llm.model == "env-main"
        assert cfg.llm.sub_model == SubModelConfig(
            model="yaml-sub",
            reasoning_effort="low",
        )

    def test_load_without_env_override_keeps_yaml(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "arktor.yaml"
        path.write_text(
            "llm:\n"
            "  provider: openai\n"
            "  model: yaml-model\n"
        )
        monkeypatch.setenv("ARKTOR_LLM_MODEL", "env-model")

        cfg = HarnessConfig.load(path, env_override=False)

        assert cfg.llm.model == "yaml-model"
        assert HarnessConfig.get() is cfg


class TestSearchConfig:
    def test_defaults(self) -> None:
        cfg = SearchConfig()
        assert cfg.provider == "tavily"

    def test_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
        monkeypatch.setenv("SERPAPI_API_KEY", "serp-test")
        cfg = SearchConfig()
        assert cfg.tavily_api_key == "tvly-test"
        assert cfg.serpapi_api_key == "serp-test"

    def test_blank_fields_fall_back_to_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
        monkeypatch.setenv("SERPAPI_API_KEY", "serp-test")
        cfg = SearchConfig(tavily_api_key="", serpapi_api_key="")
        assert cfg.tavily_api_key == "tvly-test"
        assert cfg.serpapi_api_key == "serp-test"

    def test_keenable_key_is_optional(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
        assert SearchConfig(provider="keenable").keenable_api_key is None
        monkeypatch.setenv("KEENABLE_API_KEY", "keen_test")
        assert SearchConfig(provider="keenable", keenable_api_key="").keenable_api_key == "keen_test"


class TestResolveConfigHelpers:
    def test_resolve_llm_config(self) -> None:
        cfg = HarnessConfig(llm=LLMConfig(model="m1"))
        assert resolve_llm_config(cfg) is cfg.llm
        assert resolve_llm_config(cfg.llm) is cfg.llm

    def test_resolve_sub_llm_config(self) -> None:
        cfg = HarnessConfig(
            llm=LLMConfig(model="main", sub_model={"model": "sub"}),
        )
        sub = resolve_sub_llm_config(cfg)
        assert sub is not None
        assert sub.model == "sub"

    def test_resolve_tool_config(self) -> None:
        cfg = HarnessConfig(tool=ToolConfig(max_concurrency=9))
        assert resolve_tool_config(cfg) is cfg.tool
        assert resolve_tool_config(cfg.tool) is cfg.tool

    def test_resolve_search_config(self) -> None:
        cfg = HarnessConfig(search=SearchConfig(provider="serpapi"))
        assert resolve_search_config(cfg) is cfg.search
        assert resolve_search_config(cfg.search) is cfg.search

    def test_resolve_paper_config(self) -> None:
        cfg = HarnessConfig(paper=PaperConfig(semantic_scholar_api_key="k"))
        assert resolve_paper_config(cfg) is cfg.paper
        assert resolve_paper_config(cfg.paper) is cfg.paper


class TestPaperConfig:
    def test_defaults(self) -> None:
        cfg = PaperConfig()
        assert cfg.semantic_scholar_api_key is None

    def test_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key")
        cfg = PaperConfig()
        assert cfg.semantic_scholar_api_key == "test-key"

    def test_blank_to_none(self) -> None:
        cfg = PaperConfig(semantic_scholar_api_key="  ")
        assert cfg.semantic_scholar_api_key is None

    def test_placeholder_to_none_allows_env_fallback(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "env-key")
        cfg = PaperConfig(semantic_scholar_api_key="__SET_API_KEY__")
        assert cfg.semantic_scholar_api_key == "env-key"

    def test_real_value_overrides_env(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "env-key")
        cfg = PaperConfig(semantic_scholar_api_key="real-key")
        assert cfg.semantic_scholar_api_key == "real-key"

    def test_in_harness(self) -> None:
        cfg = HarnessConfig()
        assert isinstance(cfg.paper, PaperConfig)


class TestApprovalConfigValidation:
    def test_valid_tool_level(self) -> None:
        cfg = ApprovalConfig(always_allow=["read_file", "list_dir"])
        assert len(cfg.always_allow) == 2

    def test_valid_resource_level(self) -> None:
        cfg = ApprovalConfig(
            always_allow=["terminal_tool(git *)", "web_fetch(domain:github.com)"],
            always_deny=["write_file(**/.env*)"],
        )
        assert len(cfg.always_allow) == 2
        assert len(cfg.always_deny) == 1

    def test_invalid_rule_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid"):
            ApprovalConfig(always_allow=["not valid!"])

    def test_empty_rule_raises(self) -> None:
        with pytest.raises(ValueError, match="Empty"):
            ApprovalConfig(always_deny=[""])


@pytest.mark.parametrize("value", ["", "   ", "__SET_API_KEY__", "valid-env"])
def test_env_priority(tmp_path, monkeypatch, value):
    config = tmp_path / "config.yaml"
    config.write_text("llm:\n  provider: openai\n  api_key: yaml-token\n")
    monkeypatch.setenv("OPENAI_API_KEY", "service-token")
    monkeypatch.setenv("ARKTOR_LLM_API_KEY", value)
    assert HarnessConfig.load(config).llm.api_key == ("valid-env" if value == "valid-env" else "yaml-token")


def test_load_explicit_defaults_false_and_invalid_global_unchanged(tmp_path, monkeypatch):
    path = tmp_path / 'config.yaml'
    path.write_text('llm:\n  provider: anthropic\n  model: yaml-model\n  temperature: 1.5\nverbose: true\ntracing:\n  enabled: true\n')
    monkeypatch.delenv('ARKTOR_LLM_PROVIDER', raising=False)
    monkeypatch.delenv('ARKTOR_LLM_API_KEY', raising=False)
    monkeypatch.setenv('ARKTOR_LLM_MODEL', 'env-model')
    monkeypatch.setenv('ARKTOR_LLM_TEMPERATURE', '0.7')
    monkeypatch.setenv('ARKTOR_VERBOSE', 'false')
    monkeypatch.setenv('ARKTOR_TRACING_ENABLED', 'false')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'anthropic-test')
    config = HarnessConfig.load(path)
    assert config.llm.provider == 'anthropic' and config.llm.api_key == 'anthropic-test'
    assert config.llm.model == 'env-model' and config.llm.temperature == 0.7
    assert not config.verbose and not config.tracing.enabled
    monkeypatch.setenv('ARKTOR_LLM_TEMPERATURE', 'invalid')
    with pytest.raises(ValueError):
        HarnessConfig.load(path)
    assert HarnessConfig.get() is config
    yaml_only = HarnessConfig.from_yaml(path)
    assert yaml_only.llm.model == 'yaml-model' and yaml_only.verbose
