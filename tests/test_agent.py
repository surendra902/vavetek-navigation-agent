import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from navigation.agent import Agent, ToolFailure
from navigation.geometry import validate
from navigation.llm import Chat
from navigation.models import Scene
from navigation.planner import generate
from run import SCHEMA, execute

DATA = Path(__file__).resolve().parents[1] / "datasets"


def stub(tool, **changes):
    return json.dumps({"tool": tool, "changes": changes})


def test_session_replans_and_reranks(tmp_path):
    path = tmp_path / "session.json"
    out = tmp_path / "result.json"
    chat = Mock(
        side_effect=[
            stub("direct"),
            stub("corridors"),
            stub("corridors", obstacle_case="B", max_altitude=4),
            stub("widest", preference="clearance"),
        ]
    )
    chat.provider, chat.model = "offline", "stub"

    def run(request):
        result = execute(
            DATA / "case_a.json", request, out, path, chat=chat, logs=tmp_path
        )
        assert result == json.loads(out.read_text())
        SCHEMA.validate(result)
        assert result["status"] == "ok"
        state = json.loads(path.read_text())
        scene = Scene.model_validate_json(json.dumps(state["scene"]))
        assert state["history"]
        for r in result["routes"]:
            valid, _ = validate(tuple(map(tuple, r["waypoints"])), scene)
            assert valid
        return result, scene

    a, _ = run("Find three routes and recommend the shortest.")
    assert a["attempts"] == 2
    b, scene = run("Use case B obstacles and limit altitude to 4 m.")
    expected = Scene.read(DATA / "case_b.json")
    assert scene.model_dump(exclude={"id"}) == expected.model_dump(exclude={"id"})
    # A known feasible path via (3.8, 2.5, 2) and (6.2, 2.5, 2) is 9.90733 m.
    assert b["routes"][0]["length_m"] <= 9.907
    c, next_scene = run(
        "Now find the route with the greatest clearance among the feasible routes."
    )
    assert next_scene == scene.model_copy(update={"preference": "clearance"})
    assert c["routes"][0]["min_clearance_m"] == 3
    assert chat.call_count == 4


def test_infeasible_wall(tmp_path):
    result = execute(
        DATA / "case_c.json",
        "Find a route",
        tmp_path / "c.json",
        chat=lambda _: stub("direct"),
        logs=tmp_path,
    )
    assert result["status"] == "infeasible" and not result["routes"]
    assert "cross-section" in result["shortfall"]["reason"]


def test_cli_malformed_input_exits_zero(tmp_path):
    scene, out = tmp_path / "bad.json", tmp_path / "result.json"
    scene.write_text('{"start":')
    proc = subprocess.run(
        [
            sys.executable,
            str(DATA.parent / "run.py"),
            "--scene",
            str(scene),
            "--request",
            "go",
            "--out",
            str(out),
        ],
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 0
    result = json.loads(out.read_text())
    SCHEMA.validate(result)
    assert result["status"] == "error"


def test_transient_tool_failure(scene):
    events = []
    generator = Mock(side_effect=[TimeoutError(), generate(scene, "corridors", 0)])
    agent = Agent(
        lambda _: stub("corridors"), lambda event, **d: events.append(event), generator
    )
    _, result = agent.plan(scene, "plan", DATA)
    assert result["status"] == "ok"
    assert agent.attempts == generator.call_count == 2
    assert events.count("retry") == 1


def test_permanent_tool_failure(scene):
    generator = Mock(side_effect=RuntimeError())
    agent = Agent(lambda _: stub("direct"), Mock(), generator)
    with pytest.raises(ToolFailure):
        agent.plan(scene, "plan", DATA)
    assert generator.call_count == 4


@pytest.mark.parametrize("empty,expected", [(True, "not_found"), (False, "partial")])
def test_exhaustion_without_proof(scene, empty, expected):
    def chat(conversation):
        for tool in ["direct", "corridors", "widest", "roadmap"]:
            if f'"{tool}":' in conversation[0]["content"]:
                return stub(tool)
        pytest.fail("No available tools")

    paths = [] if empty else [(scene.start, (3, 8, 2), (7, 8, 2), scene.goal)]
    agent = Agent(chat, Mock(), lambda *args: paths)
    _, result = agent.plan(scene, "plan", DATA)
    assert result["status"] == expected
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert agent.attempts == 12


def test_unrequested_patch_rejected(tmp_path):
    seen = []

    def chat(messages):
        seen.append(messages)
        return stub("direct", max_distance=999)

    result = execute(
        DATA / "case_a.json",
        "go",
        tmp_path / "result.json",
        tmp_path / "session.json",
        chat=chat,
        logs=tmp_path,
    )
    assert len(seen) == 4 and result["status"] == "error"
    assert not (tmp_path / "session.json").exists()


def test_unseen_coordinates_and_user_limits(scene):
    scene.start, scene.goal = (2, 9, 2), (2, 1, 2)
    scene.obstacles = []
    agent = Agent(lambda _: stub("corridors", max_distance=20, clearance=1.2), Mock())
    new, result = agent.plan(scene, "Maximum distance 20 m, clearance 1.2 m", DATA)
    assert result["status"] == "ok"
    assert new.max_distance == 20 and new.clearance == 1.2
    assert result["routes"][0]["length_m"] == 8
    assert result["routes"][0]["min_clearance_m"] is None


def test_roadmap(scene):
    paths = generate(scene, "roadmap", 0)
    assert any(validate(p, scene)[0] for p in paths)
    assert paths == generate(scene, "roadmap", 0)


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_chat_protocol(monkeypatch, provider):
    from io import BytesIO

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_MODEL", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def fake(req, timeout):
        body = json.loads(req.data)
        assert body["stream"] is False
        assert "provider" not in body and "reasoning" not in body
        msg = {"message": {"content": stub("corridors")}}
        if provider == "openai":
            assert req.full_url.endswith("/chat/completions")
            msg = {"choices": [msg]}
        else:
            assert req.full_url.endswith("/api/chat")
        return BytesIO(json.dumps(msg).encode())

    monkeypatch.setattr("navigation.llm.urlopen", fake)
    assert Chat()([]) == stub("corridors")


def test_new_obstacle_retains_existing_boxes(scene):
    box = {"min": [4, 0, 0], "max": [6, 2, 9]}
    agent = Agent(lambda _: stub("corridors", obstacles=[box]), Mock())
    updated, result = agent.plan(scene, "Add a box (4,0,0) to (6,2,9)", DATA)
    assert len(updated.obstacles) == 2 and updated.obstacles[0] == scene.obstacles[0]
    assert updated.max_altitude == scene.max_altitude
    assert result["status"] == "ok"


def test_short_trip_has_proven_shortfall(scene):
    scene.goal = (2, 5, 2)
    scene.max_distance = 2
    agent = Agent(lambda _: stub("direct"), Mock())
    _, result = agent.plan(scene, "plan", DATA)
    assert result["status"] == "partial"
    assert result["shortfall"]["kind"] == "proven"
    assert agent.attempts == 1


def test_failed_followup_preserves_session(tmp_path):
    path = tmp_path / "session.json"
    out = tmp_path / "result.json"
    scene = DATA / "case_a.json"
    execute(scene, "plan", out, path, chat=lambda _: stub("corridors"), logs=tmp_path)
    before = path.read_bytes()
    result = execute(
        scene,
        "reduce altitude to 4 m",
        out,
        path,
        chat=lambda _: "invalid response",
        logs=tmp_path,
    )
    assert result["status"] == "error"
    assert before == path.read_bytes()
