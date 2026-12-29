"""Configuration management for agent_harness.

Supports multiple configuration sources: defaults, YAML files, environment variables.
Environment variables take highest precedence.
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from agent_harness.hooks import DefaultHooks


_PLACEHOLDER_RE = re.compile(r"^__SET_[A-Z0-9_]+__$")


def _unset_to_none(value: str | None) -> str | None:
    """Treat empty strings and ``__SET_*__`` placeholders as unset.

    Both forms route through `model_post_init`'s env-var fallback so an
    unfilled `arktor.yaml` does not override an exported credential.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or _PLACEHOLDER_RE.match(stripped):
            return None
    return value


class _EnvVars:
    """Central registry of environment variable names."""
    OPENAI_API_KEY = "OPENAI_API_KEY"
    ANTHROPIC_API_KEY = "ANTHROPIC_API_KEY"
    TAVILY_API_KEY = "TAVILY_API_KEY"
    SERPAPI_API_KEY = "SERPAPI_API_KEY"
    KEENABLE_API_KEY = "KEENABLE_API_KEY"
    MINERU_API_KEY = "MINERU_API_KEY"
    PADDLEOCR_API_KEY = "PADDLEOCR_API_KEY"
    ARKTOR_LLM_PROVIDER = "ARKTOR_LLM_PROVIDER"
    ARKTOR_LLM_MODEL = "ARKTOR_LLM_MODEL"
    ARKTOR_LLM_TEMPERATURE = "ARKTOR_LLM_TEMPERATURE"
    ARKTOR_LLM_MAX_TOKENS = "ARKTOR_LLM_MAX_TOKENS"
    ARKTOR_LLM_BASE_URL = "ARKTOR_LLM_BASE_URL"
    ARKTOR_LLM_API_KEY = "ARKTOR_LLM_API_KEY"
    ARKTOR_LLM_SEND_REQUEST_CONTEXT = "ARKTOR_LLM_SEND_REQUEST_CONTEXT"
    ARKTOR_VERBOSE = "ARKTOR_VERBOSE"
    ARKTOR_TRACING_ENABLED = "ARKTOR_TRACING_ENABLED"
    SEMANTIC_SCHOLAR_API_KEY = "SEMANTIC_SCHOLAR_API_KEY"


class SubModelConfig(BaseModel):
    """Model-specific overrides for the auxiliary LLM."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    reasoning_effort: str | None = None

    @field_validator("model", "reasoning_effort", mode="before")
    @classmethod
    def _unset_to_none(cls, value: str | None) -> str | None:
        return _unset_to_none(value)

    @model_validator(mode="after")
    def _validate_model(self) -> SubModelConfig:
        if self.model is None and self.reasoning_effort is not None:
            raise ValueError("model is required when reasoning_effort is set")
        return self


class LLMConfig(BaseModel):
    """Configuration for an LLM provider."""

    provider: str = "openai"
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4096
    api_key: str | None = None
    base_url: str | None = None
    timeout: float = 120.0
    max_retries: int = 3
    retry_delay: float = 1.0
    reasoning_effort: str | None = None
    sub_model: SubModelConfig | None = None
    send_request_context: bool = False

    @field_validator("api_key", "base_url", "reasoning_effort", mode="before")
    @classmethod
    def _unset_to_none(cls, value: str | None) -> str | None:
        return _unset_to_none(value)

    def model_post_init(self, __context: Any) -> None:
        # Auto-resolve API keys from environment if not set
        if self.api_key is None:
            env_map = {
                "openai": _EnvVars.OPENAI_API_KEY,
                "anthropic": _EnvVars.ANTHROPIC_API_KEY,
            }
            env_var = env_map.get(self.provider)
            if env_var:
                self.api_key = os.environ.get(env_var, "").strip() or None
        # Auto-resolve base_url from environment if not set
        if self.base_url is None:
            self.base_url = os.environ.get(_EnvVars.ARKTOR_LLM_BASE_URL, "").strip() or None


class DockerConfig(BaseModel):
    """Docker sandbox backend configuration."""

    image: str = "python:3.11-slim"
    network: str = "none"
    setup: str = ""
    setup_timeout: int = 300
    memory: str = ""
    cpus: float = 0.0
    volumes: list[str] = Field(default_factory=list)


class SandboxConfig(BaseModel):
    """Sandbox execution configuration."""

    enabled: bool = False
    docker: DockerConfig = Field(default_factory=DockerConfig)


class ToolConfig(BaseModel):
    """Configuration for the tool execution system."""

    max_concurrency: int = 5
    default_timeout: float = 30.0
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)


class CompressionConfig(BaseModel):
    """Configuration for context compression (strategy='summarize')."""

    threshold: float = 0.75
    retain_count: int = 6
    summary_max_tokens: int | None = None


class MemoryConfig(BaseModel):
    """Configuration for the memory system."""

    max_tokens: int = 100000
    strategy: str = "summarize"  # "trim" | "summarize"
    forget_threshold: float = 0.3
    compression: CompressionConfig = Field(default_factory=CompressionConfig)


class SearchConfig(BaseModel):
    """Configuration for search providers."""

    provider: str = "tavily"  # "tavily" | "serpapi" | "keenable"
    tavily_api_key: str | None = None
    serpapi_api_key: str | None = None
    keenable_api_key: str | None = None  # optional: "keenable" also works without a key

    @field_validator("tavily_api_key", "serpapi_api_key", "keenable_api_key", mode="before")
    @classmethod
    def _unset_to_none(cls, value: str | None) -> str | None:
        return _unset_to_none(value)

    def model_post_init(self, __context: Any) -> None:
        if self.tavily_api_key is None:
            self.tavily_api_key = os.environ.get(_EnvVars.TAVILY_API_KEY, "").strip() or None
        if self.serpapi_api_key is None:
            self.serpapi_api_key = os.environ.get(_EnvVars.SERPAPI_API_KEY, "").strip() or None
        if self.keenable_api_key is None:
            self.keenable_api_key = os.environ.get(_EnvVars.KEENABLE_API_KEY, "").strip() or None


class DocumentParserConfig(BaseModel):
    """Configuration for document parsing providers."""

    provider: str = "auto"
    paddleocr_api_key: str | None = None
    mineru_api_key: str | None = None

    @field_validator("paddleocr_api_key", "mineru_api_key", mode="before")
    @classmethod
    def _unset_to_none(cls, value: str | None) -> str | None:
        return _unset_to_none(value)

    def model_post_init(self, __context: Any) -> None:
        if self.mineru_api_key is None:
            self.mineru_api_key = (
                os.environ.get(_EnvVars.MINERU_API_KEY, "").strip() or None
            )
        if self.paddleocr_api_key is None:
            self.paddleocr_api_key = (
                os.environ.get(_EnvVars.PADDLEOCR_API_KEY, "").strip() or None
            )


class PaperConfig(BaseModel):
    """Configuration for academic paper tools."""

    semantic_scholar_api_key: str | None = None

    @field_validator("semantic_scholar_api_key", mode="before")
    @classmethod
    def _unset_to_none(cls, value: str | None) -> str | None:
        return _unset_to_none(value)

    def model_post_init(self, __context: Any) -> None:
        if self.semantic_scholar_api_key is None:
            self.semantic_scholar_api_key = (
                os.environ.get(_EnvVars.SEMANTIC_SCHOLAR_API_KEY, "").strip() or None
            )


class TracingConfig(BaseModel):
    """Configuration for observability."""

    enabled: bool = True
    exporter: str = "both"  # console | json_file | both
    export_path: str = "./traces"


class SkillConfig(BaseModel):
    """Configuration for the skill system."""

    dirs: list[str] = Field(default_factory=lambda: ["skills", "~/.arktor/skills"])

    @field_validator("dirs")
    @classmethod
    def _validate_dirs(cls, v: list[str]) -> list[str]:
        for d in v:
            if Path(d).name != "skills":
                raise ValueError(f"Skill directory must end with 'skills', got: {d!r}")
        return v


class SubAgentTypeSpec(BaseModel):
    """Specification for a sub-agent type."""

    tools: list[str] = Field(default_factory=list)
    intro: str = ""


class SubAgentConfig(BaseModel):
    """Configuration for the sub-agent tool."""

    max_steps: int = 80
    types: dict[str, SubAgentTypeSpec] = Field(default_factory=dict)


class ApprovalConfig(BaseModel):
    """Configuration for the approval system."""

    mode: Literal["never", "ask", "auto"] = "never"
    always_allow: list[str] = Field(default_factory=list)
    always_deny: list[str] = Field(default_factory=list)

    @field_validator("always_allow", "always_deny")
    @classmethod
    def _validate_rules(cls, v: list[str]) -> list[str]:
        from agent_harness.approval.rules import parse_rules  # noqa: PLC0415

        parse_rules(v)
        return v


class HarnessConfig(BaseModel):
    """Root configuration for the agent_harness framework."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    tool: ToolConfig = Field(default_factory=ToolConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    document_parser: DocumentParserConfig = Field(default_factory=DocumentParserConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    skill: SkillConfig = Field(default_factory=SkillConfig)
    approval: ApprovalConfig = Field(default_factory=ApprovalConfig)
    sub_agent: SubAgentConfig = Field(default_factory=SubAgentConfig)
    verbose: bool = False

    _instance: ClassVar[HarnessConfig | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()
    _runtime_hooks: DefaultHooks | None = PrivateAttr(default=None)

    @classmethod
    def get(cls) -> HarnessConfig:
        """Return the active config, or a default instance."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def from_yaml(cls, path: str | Path) -> HarnessConfig:
        """Load configuration from a YAML file."""
        config = cls.model_validate(_read_yaml(path))
        cls._instance = config
        return config

    @classmethod
    def from_env(cls) -> HarnessConfig:
        """Build configuration from environment variables.

        Recognized env vars:
            ARKTOR_LLM_PROVIDER, ARKTOR_LLM_MODEL, ARKTOR_LLM_TEMPERATURE,
            ARKTOR_LLM_MAX_TOKENS, ARKTOR_LLM_BASE_URL, ARKTOR_LLM_API_KEY,
            ARKTOR_LLM_SEND_REQUEST_CONTEXT, ARKTOR_VERBOSE, ARKTOR_TRACING_ENABLED
        """
        return cls.model_validate(_read_env_overrides())

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        env_override: bool = True,
    ) -> HarnessConfig:
        """Load from YAML and optionally override with environment variables."""
        with cls._lock:
            data = _read_yaml(path) if path is not None else {}
            if env_override:
                data = _deep_merge(data, _read_env_overrides())
            config = cls.model_validate(data)
            cls._instance = config
            return config

    def merge(self, other: HarnessConfig) -> HarnessConfig:
        """Merge another config into this one. `other` values take precedence."""
        base = self.model_dump()
        override = other.model_dump(exclude_defaults=True)
        return HarnessConfig.model_validate(_deep_merge(base, override))

    def get_runtime_hooks(self) -> DefaultHooks | None:
        return self._runtime_hooks

    def set_runtime_hooks(self, hooks: DefaultHooks) -> None:
        self._runtime_hooks = hooks


def resolve_llm_config(config: HarnessConfig | LLMConfig | None) -> LLMConfig:
    if isinstance(config, HarnessConfig):
        return config.llm
    if isinstance(config, LLMConfig):
        return config
    return HarnessConfig.get().llm


def resolve_sub_llm_config(
    config: HarnessConfig | LLMConfig | None,
) -> LLMConfig | None:
    llm_cfg = resolve_llm_config(config)
    sub = llm_cfg.sub_model
    if sub is None or sub.model is None:
        return None
    return llm_cfg.model_copy(
        update={
            "model": sub.model,
            "reasoning_effort": sub.reasoning_effort,
            "sub_model": None,
        }
    )


def resolve_tool_config(config: HarnessConfig | ToolConfig | None) -> ToolConfig:
    if isinstance(config, HarnessConfig):
        return config.tool
    if isinstance(config, ToolConfig):
        return config
    return HarnessConfig.get().tool


def resolve_search_config(config: HarnessConfig | SearchConfig | None) -> SearchConfig:
    if isinstance(config, HarnessConfig):
        return config.search
    if isinstance(config, SearchConfig):
        return config
    return HarnessConfig.get().search


def resolve_document_parser_config(
    config: HarnessConfig | DocumentParserConfig | None,
) -> DocumentParserConfig:
    if isinstance(config, HarnessConfig):
        return config.document_parser
    if isinstance(config, DocumentParserConfig):
        return config
    return HarnessConfig.get().document_parser


def resolve_paper_config(config: HarnessConfig | PaperConfig | None) -> PaperConfig:
    if isinstance(config, HarnessConfig):
        return config.paper
    if isinstance(config, PaperConfig):
        return config
    return HarnessConfig.get().paper


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_yaml(path: str | Path) -> dict[str, Any]:
    """Read configuration data from a YAML file."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping.")
    return data


def _read_env_overrides() -> dict[str, Any]:
    """Read explicitly supplied environment overrides."""
    data: dict[str, Any] = {}

    llm_data: dict[str, Any] = {}
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_PROVIDER):
        llm_data["provider"] = v
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_MODEL):
        llm_data["model"] = v
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_TEMPERATURE):
        llm_data["temperature"] = float(v)
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_MAX_TOKENS):
        llm_data["max_tokens"] = int(v)
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_BASE_URL):
        llm_data["base_url"] = v
    if v := _unset_to_none(os.environ.get(_EnvVars.ARKTOR_LLM_API_KEY)):
        llm_data["api_key"] = v
    if v := os.environ.get(_EnvVars.ARKTOR_LLM_SEND_REQUEST_CONTEXT):
        llm_data["send_request_context"] = v.lower() in ("1", "true", "yes")
    if llm_data:
        data["llm"] = llm_data

    if v := os.environ.get(_EnvVars.ARKTOR_VERBOSE):
        data["verbose"] = v.lower() in ("1", "true", "yes")

    tracing_data: dict[str, Any] = {}
    if v := os.environ.get(_EnvVars.ARKTOR_TRACING_ENABLED):
        tracing_data["enabled"] = v.lower() in ("1", "true", "yes")
    if tracing_data:
        data["tracing"] = tracing_data

    return data
