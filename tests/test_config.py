"""Config tests: environment parsing, defaults, invalid-value fallbacks."""

from __future__ import annotations

from runledge_openai_agents.config import RunledgeConfig


def test_defaults():
    config = RunledgeConfig.from_env({})
    assert config.api_key is None
    assert config.configured is False
    assert config.agent_name == "openai-agents"
    assert config.mode == "enforce"
    assert config.on_outage == "allow"
    assert config.base_url == "https://runledge.com"
    assert config.timeout_seconds == 10.0


def test_full_env():
    config = RunledgeConfig.from_env(
        {
            "RUNLEDGE_API_KEY": " key-123 ",
            "RUNLEDGE_AGENT_NAME": "my-agent",
            "RUNLEDGE_MODE": "SHADOW",
            "RUNLEDGE_ON_OUTAGE": "Block",
            "RUNLEDGE_BASE_URL": "https://staging.example.com/",
            "RUNLEDGE_TIMEOUT_SECONDS": "3.5",
        }
    )
    assert config.api_key == "key-123"
    assert config.configured is True
    assert config.agent_name == "my-agent"
    assert config.mode == "shadow"
    assert config.on_outage == "block"
    assert config.base_url == "https://staging.example.com"
    assert config.timeout_seconds == 3.5


def test_invalid_values_fall_back():
    config = RunledgeConfig.from_env(
        {
            "RUNLEDGE_MODE": "yolo",
            "RUNLEDGE_ON_OUTAGE": "shrug",
            "RUNLEDGE_TIMEOUT_SECONDS": "soon",
        }
    )
    assert config.mode == "enforce"
    assert config.on_outage == "allow"
    assert config.timeout_seconds == 10.0
