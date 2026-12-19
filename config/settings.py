"""Configuration loader for the personal assistant.

Reads settings from config.yaml and .env (environment variables override YAML).
Provides a single Settings object used by the rest of the assistant.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = BASE_DIR / "config.yaml"
ENV_PATH = BASE_DIR / ".env"


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1024
    streaming: bool = True
    api_key: str = ""
    base_url: str = ""


@dataclass
class MemoryConfig:
    db_path: str = "data/assistant.db"
    max_conversation_history: int = 50
    summarize_threshold: int = 20
    recall_k: int = 0             # 0 = per-turn recall off; N = inject top-N earlier snippets
    recall_max_chars: int = 800   # total character budget for recalled snippets
    auto_facts: str = "off"       # off | rules | llm  (automatic fact extraction)


@dataclass
class ToolsConfig:
    web_search: bool = True
    search_provider: str = "auto"  # auto | brave | tavily | ddg
    filesystem: bool = True
    system_commands: bool = True
    confirm_commands: bool = False
    max_file_bytes: int = 262144
    command_allow_list: list[str] = field(default_factory=list)


@dataclass
class VoiceConfig:
    enabled: bool = False
    tts_engine: str = "auto"
    stt_engine: str = "speechrecognition"
    # Always-on pipeline (assistant/voice_pipeline.py). Off by default; no mic is opened by config alone.
    pipeline_enabled: bool = False
    hot_window_seconds: float = 8.0
    stt_url: str = ""          # local STT server; must be loopback unless allow_remote_engines
    tts_url: str = ""          # local TTS server; same rule
    allow_remote_engines: bool = False


@dataclass
class PluginsConfig:
    enabled: bool = True
    plugins_dir: str = "plugins"


@dataclass
class McpServerEntry:
    name: str
    transport: str = "stdio"  # "stdio" | "http"
    url: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    allowed_tools: list[str] = field(default_factory=list)
    blocked_tools: list[str] = field(default_factory=list)
    requires_confirmation: bool = True
    enabled: bool = True


@dataclass
class McpConfig:
    enabled: bool = True
    servers: list[McpServerEntry] = field(default_factory=list)


@dataclass
class PrivacyConfig:
    mode: str = "cloud"  # cloud | local_only
    redact: bool = True  # scrub secrets from outbound LLM messages
    redact_pii: bool = False  # also mask emails / phone numbers
    ledger: bool = True  # record per-request egress metadata (never content)
    allowed_providers: list[str] = field(default_factory=list)


@dataclass
class ProactiveConfig:
    enabled: bool = False
    interval_s: float = 30.0
    act_tools: list[str] = field(default_factory=list)  # tools allowed to run unattended
    rules: list[dict[str, Any]] = field(default_factory=list)
    show_why_footer: bool = True  # append "why: rule X · /triggers" to proactive notifications


@dataclass
class RoutingConfig:
    instant: bool = True          # answer time/date/math/"open X on screen Y" without an LLM call
    decider: str = "off"          # off | rules | model  (skip tools for small talk)
    latency: bool = False         # record per-stage latency; show with /latency


@dataclass
class IntegrationsConfig:
    homeassistant_enabled: bool = False          # registers ha_get_state / ha_call_service
    homeassistant_url: str = ""                  # loopback unless homeassistant_allow_remote
    homeassistant_token_env: str = "HOME_ASSISTANT_TOKEN"  # NAME of the env var, never the token
    homeassistant_allow_remote: bool = False


@dataclass
class AssistantConfig:
    name: str = "Assistant"
    system_prompt: str = (
        "You are a helpful, capable personal assistant. "
        "You can use tools to help the user. Be concise and friendly."
    )


@dataclass
class Settings:
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    plugins: PluginsConfig = field(default_factory=PluginsConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    proactive: ProactiveConfig = field(default_factory=ProactiveConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    integrations: IntegrationsConfig = field(default_factory=IntegrationsConfig)

    def __post_init__(self) -> None:
        if not os.path.isabs(self.memory.db_path):
            self.memory.db_path = str(BASE_DIR / self.memory.db_path)
        if not os.path.isabs(self.plugins.plugins_dir):
            self.plugins.plugins_dir = str(BASE_DIR / self.plugins.plugins_dir)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_settings(config_path: str | Path = CONFIG_PATH, env_path: str | Path = ENV_PATH) -> Settings:
    """Load settings from YAML config + .env file.

    Environment variables take precedence over YAML values.
    """
    load_dotenv(dotenv_path=env_path, override=False)

    data: dict[str, Any] = {}
    if Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        data = loaded

    env_overrides: dict[str, Any] = {}
    env_map = {
        "ASSISTANT_NAME": ("assistant", "name"),
        "ASSISTANT_SYSTEM_PROMPT": ("assistant", "system_prompt"),
        "LLM_PROVIDER": ("llm", "provider"),
        "LLM_MODEL": ("llm", "model"),
        "LLM_TEMPERATURE": ("llm", "temperature"),
        "LLM_MAX_TOKENS": ("llm", "max_tokens"),
        "LLM_BASE_URL": ("llm", "base_url"),
        "MEMORY_DB_PATH": ("memory", "db_path"),
        "TOOLS_SEARCH_PROVIDER": ("tools", "search_provider"),
    }
    for env_var, (section, key) in env_map.items():
        val = os.environ.get(env_var)
        if val is not None:
            env_overrides.setdefault(section, {})[key] = val

    if env_overrides:
        data = _deep_merge(data, env_overrides)

    # Pick the API key that matches the configured provider only
    provider = str(data.get("llm", {}).get("provider", "openai")).lower()
    key_var = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(provider)
    if key_var and os.environ.get(key_var):
        data.setdefault("llm", {})["api_key"] = os.environ[key_var]
    elif provider == "gemini" and os.environ.get("GOOGLE_API_KEY"):
        data.setdefault("llm", {})["api_key"] = os.environ["GOOGLE_API_KEY"]
    elif os.environ.get("LLM_API_KEY"):
        data.setdefault("llm", {})["api_key"] = os.environ["LLM_API_KEY"]

    if provider == "ollama" and not data.get("llm", {}).get("base_url"):
        if os.environ.get("OLLAMA_BASE_URL"):
            data.setdefault("llm", {})["base_url"] = os.environ["OLLAMA_BASE_URL"]

    return _dict_to_settings(data)


def _dict_to_settings(data: dict[str, Any]) -> Settings:
    assistant = AssistantConfig(
        name=data.get("assistant", {}).get("name", "Assistant"),
        system_prompt=data.get("assistant", {}).get(
            "system_prompt",
            "You are a helpful, capable personal assistant. "
            "You can use tools to help the user. Be concise and friendly.",
        ),
    )
    llm = LLMConfig(
        provider=data.get("llm", {}).get("provider", "openai"),
        model=data.get("llm", {}).get("model", "gpt-4o-mini"),
        temperature=float(data.get("llm", {}).get("temperature", 0.7)),
        max_tokens=int(data.get("llm", {}).get("max_tokens", 1024)),
        streaming=bool(data.get("llm", {}).get("streaming", True)),
        api_key=data.get("llm", {}).get("api_key", ""),
        base_url=data.get("llm", {}).get("base_url", ""),
    )
    memory = MemoryConfig(
        db_path=data.get("memory", {}).get("db_path", "data/assistant.db"),
        max_conversation_history=int(
            data.get("memory", {}).get("max_conversation_history", 50)
        ),
        summarize_threshold=int(
            data.get("memory", {}).get("summarize_threshold", 20)
        ),
        recall_k=int(data.get("memory", {}).get("recall_k", 0)),
        recall_max_chars=int(data.get("memory", {}).get("recall_max_chars", 800)),
        auto_facts=str(data.get("memory", {}).get("auto_facts", "off")).lower(),
    )
    tools = ToolsConfig(
        web_search=bool(data.get("tools", {}).get("web_search", True)),
        search_provider=str(data.get("tools", {}).get("search_provider", "auto")),
        filesystem=bool(data.get("tools", {}).get("filesystem", True)),
        system_commands=bool(data.get("tools", {}).get("system_commands", True)),
        confirm_commands=bool(data.get("tools", {}).get("confirm_commands", False)),
        max_file_bytes=int(data.get("tools", {}).get("max_file_bytes", 262144)),
        command_allow_list=list(
            data.get("tools", {}).get("command_allow_list", [])
        ),
    )
    voice_raw = data.get("voice", {}) or {}
    pipe_raw = voice_raw.get("pipeline", {}) or {}
    voice = VoiceConfig(
        enabled=bool(voice_raw.get("enabled", False)),
        tts_engine=voice_raw.get("tts_engine", "auto"),
        stt_engine=voice_raw.get("stt_engine", "speechrecognition"),
        pipeline_enabled=bool(pipe_raw.get("enabled", False)),
        hot_window_seconds=float(pipe_raw.get("hot_window_seconds", 8.0)),
        stt_url=str(pipe_raw.get("stt_url", "")),
        tts_url=str(pipe_raw.get("tts_url", "")),
        allow_remote_engines=bool(pipe_raw.get("allow_remote_engines", False)),
    )
    plugins = PluginsConfig(
        enabled=bool(data.get("plugins", {}).get("enabled", True)),
        plugins_dir=data.get("plugins", {}).get("plugins_dir", "plugins"),
    )
    mcp_raw = data.get("mcp", {}) or {}
    mcp_servers: list[McpServerEntry] = []
    for srv in mcp_raw.get("servers", []) or []:
        if not isinstance(srv, dict) or not srv.get("name"):
            continue
        mcp_servers.append(
            McpServerEntry(
                name=str(srv["name"]),
                transport=str(srv.get("transport", srv.get("type", "stdio"))),
                url=str(srv.get("url", "")),
                command=str(srv.get("command", "")),
                args=[str(a) for a in (srv.get("args") or [])],
                env={str(k): str(v) for k, v in (srv.get("env") or {}).items()},
                allowed_tools=[str(t) for t in (srv.get("allowed_tools") or [])],
                blocked_tools=[str(t) for t in (srv.get("blocked_tools") or [])],
                requires_confirmation=bool(srv.get("requires_confirmation", True)),
                enabled=bool(srv.get("enabled", True)),
            )
        )
    mcp = McpConfig(
        enabled=bool(mcp_raw.get("enabled", True)),
        servers=mcp_servers,
    )

    priv = data.get("privacy", {}) or {}
    mode = str(priv.get("mode", "cloud")).lower()
    if mode not in {"cloud", "local_only"}:
        raise ValueError(f"privacy.mode must be 'cloud' or 'local_only', got '{mode}'")
    privacy = PrivacyConfig(
        mode=mode,
        redact=bool(priv.get("redact", True)),
        redact_pii=bool(priv.get("redact_pii", False)),
        ledger=bool(priv.get("ledger", True)),
        allowed_providers=[str(x).lower() for x in (priv.get("allowed_providers") or [])],
    )

    pro = data.get("proactive", {}) or {}
    proactive = ProactiveConfig(
        enabled=bool(pro.get("enabled", False)),
        interval_s=float(pro.get("interval_s", 30)),
        act_tools=[str(t) for t in (pro.get("act_tools") or [])],
        rules=[r for r in (pro.get("rules") or []) if isinstance(r, dict)],
        show_why_footer=bool(pro.get("show_why_footer", True)),
    )

    integ_raw = data.get("integrations", {}) or {}
    ha_raw = integ_raw.get("homeassistant", {}) or {}
    integrations = IntegrationsConfig(
        homeassistant_enabled=bool(ha_raw.get("enabled", False)),
        homeassistant_url=str(ha_raw.get("url", "")),
        homeassistant_token_env=str(ha_raw.get("token_env", "HOME_ASSISTANT_TOKEN")),
        homeassistant_allow_remote=bool(ha_raw.get("allow_remote", False)),
    )

    routing_raw = data.get("routing", {}) or {}
    routing = RoutingConfig(
        instant=bool(routing_raw.get("instant", True)),
        decider=str(routing_raw.get("decider", "off")).lower(),
        latency=bool(routing_raw.get("latency", False)),
    )

    return Settings(
        assistant=assistant,
        llm=llm,
        memory=memory,
        tools=tools,
        voice=voice,
        plugins=plugins,
        mcp=mcp,
        privacy=privacy,
        proactive=proactive,
        routing=routing,
        integrations=integrations,
    )
