"""OpenRouter selection and retry checks. No network or credentials required."""

import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from navigation.llm import Chat
from run import execute

DATA = Path(__file__).resolve().parents[1] / "datasets"
PRIMARY = "nvidia/nemotron-3.5-lightning:free"
FALLBACK = "nvidia/nemotron-3.5-super-vl:free"


@pytest.fixture
def router(monkeypatch):
    for key in ("LLM_PROVIDER", "OPENROUTER_MODEL", "OPENROUTER_FALLBACK_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline-placeholder")
    return Chat()


def response(tool):
    content = json.dumps({"tool": tool, "changes": {}})
    return BytesIO(
        json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    )


@pytest.mark.parametrize("failure", ["rate_limit", "invalid_tool", "timeout"])
def test_openrouter_retries_and_resets(router, failure, monkeypatch, tmp_path):
    calls = []

    def send(req, timeout):
        assert req.full_url == "https://openrouter.ai/api/v1/chat/completions"
        scheme, value = req.get_header("Authorization").split()
        assert scheme == "Bearer" and value == "offline-placeholder"
        body = json.loads(req.data)
        assert body["provider"] == {"sort": "latency"}
        assert body["reasoning"] == {"enabled": False}
        calls.append(body["model"])
        if len(calls) == 1:
            if failure == "rate_limit":
                raise HTTPError(req.full_url, 429, "limited", {}, None)
            if failure == "timeout":
                raise TimeoutError
            return response("unavailable_tool")
        return response("direct" if len(calls) == 2 else "corridors")

    monkeypatch.setattr("navigation.llm.urlopen", send)
    result = execute(
        DATA / "case_a.json", "plan", tmp_path / "out.json", chat=router, logs=tmp_path
    )
    assert calls == [PRIMARY, FALLBACK, PRIMARY]
    assert result["status"] == "ok" and result["attempts"] == 2
    log = (tmp_path / "out.jsonl").read_text()
    assert "offline-placeholder" not in log
    events = list(map(json.loads, log.splitlines()))
    assert [e["model"] for e in events if e["event"] == "model_call"] == calls


@pytest.mark.parametrize("code,expected_calls", [(401, 1), (503, 4)])
def test_openrouter_failure_budget(router, monkeypatch, tmp_path, code, expected_calls):
    calls = []

    def fail(req, timeout):
        calls.append(json.loads(req.data)["model"])
        raise HTTPError(req.full_url, code, "failed", {}, None)

    monkeypatch.setattr("navigation.llm.urlopen", fail)
    result = execute(
        DATA / "case_a.json", "plan", tmp_path / "out.json", chat=router, logs=tmp_path
    )
    assert calls == [PRIMARY] + [FALLBACK] * (expected_calls - 1)
    assert result["status"] == "error" and result["attempts"] == 0


def test_openrouter_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        Chat()


def test_model_overrides_use_settings_for_selected_model(router, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", FALLBACK)
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODEL", PRIMARY)
    chat = Chat()
    bodies = []

    def send(req, timeout):
        bodies.append(json.loads(req.data))
        return response("direct")

    monkeypatch.setattr("navigation.llm.urlopen", send)
    chat([])
    chat([], retry=1)
    assert [b["model"] for b in bodies] == [FALLBACK, PRIMARY]
    assert all(b["reasoning"] == {"enabled": False} for b in bodies)


def test_custom_openrouter_model_uses_its_own_reasoning_default(router, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "example/custom:free")
    calls = []

    def send(req, timeout):
        calls.append(json.loads(req.data))
        return response("direct")

    monkeypatch.setattr("navigation.llm.urlopen", send)
    chat = Chat()
    chat([])
    chat([], retry=1)
    assert calls[0]["model"] == "example/custom:free"
    assert "reasoning" not in calls[0]
    assert calls[1]["model"] == FALLBACK
    assert calls[1]["reasoning"] == {"enabled": False}


def test_example_matches_free_defaults(router):
    lines = (DATA.parent / ".env.example").read_text().splitlines()
    assert f"OPENROUTER_MODEL={router.model}" in lines
    assert f"OPENROUTER_FALLBACK_MODEL={router.fallback}" in lines
    assert router.model.endswith(":free") and router.fallback.endswith(":free")
