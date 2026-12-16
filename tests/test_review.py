"""Regressions found while reviewing sections 3 through 8 of the brief."""

import json
from itertools import permutations
from pathlib import Path
from unittest.mock import Mock

import pytest

from navigation.agent import Agent, ToolFailure
from navigation.constraints import apply_changes
from navigation.geometry import Route, no_distinct_alternative
from navigation.models import Box, Changes
from navigation.ranking import ordered
from run import SCHEMA, execute

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


@pytest.mark.parametrize(
    ("request_text", "patch"),
    [
        (
            "Use case B obstacles and limit altitude to 4 m.",
            {"obstacle_case": "B", "max_altitude": 4, "max_distance": 4},
        ),
        (
            "Use case B obstacles and limit altitude to 4 m.",
            {"obstacle_case": "B", "max_altitude": 4, "preference": "clearance"},
        ),
        ("Limit altitude to 4m.", {}),
        ("Set the distance limit to 14 m", {"max_distance": 14, "goal": (14, 14, 14)}),
        (
            "Find the greatest obstacle clearance",
            {"preference": "clearance", "obstacles": []},
        ),
        ("Set a 1.2 m clearance", {"clearance": 1.2, "preference": "clearance"}),
        (
            "Add a box (1,2,3) to (4,5,6)",
            {"obstacles": [{"min": (1, 1, 1), "max": (4, 4, 4)}]},
        ),
        ("Limit altitude to 4m", {"max_altitude": 4, "start": (4, 4, 4)}),
    ],
)
def test_wrong_patch_rejected(scene, request_text, patch):
    with pytest.raises(ValueError):
        apply_changes(scene, Changes(**patch), request_text, DATA)


def test_new_box_does_not_erase_existing_boxes(scene):
    changes = Changes(obstacles=[{"min": (1, 1, 1), "max": (2, 2, 2)}])
    updated = apply_changes(
        scene, changes, "A new obstacle appears at (1,1,1) to (2,2,2)", DATA
    )
    assert len(updated.obstacles) == 2 and updated.obstacles[0] == scene.obstacles[0]
    assert len(scene.obstacles) == 1


def test_patch_keeps_prior_non_default_settings(scene):
    scene.clearance = 0.7
    scene.max_distance = 22
    scene.preference = "clearance"
    updated = apply_changes(
        scene,
        Changes(obstacle_case="B", max_altitude=4),
        "Use case B obstacles and limit altitude to 4m",
        DATA,
    )
    assert len(updated.obstacles) == 2
    assert updated.max_altitude == 4
    assert updated.model_dump(
        exclude={"obstacles", "max_altitude"}
    ) == scene.model_dump(exclude={"obstacles", "max_altitude"})


def test_tie_chains_are_independent_of_generation_order(scene):
    paths = [Route((scene.start, scene.goal), 10 + i * 0.0009, i) for i in range(3)]
    for candidates in permutations(paths):
        assert ordered(candidates, "shortest") == [paths[1], paths[0], paths[2]]


def test_generator_failure_cannot_exceed_request_budget(scene):
    def generator(*args):
        if generator.calls >= 10:
            raise TimeoutError
        generator.calls += 1
        return []

    generator.calls = 0
    choices = iter(["direct", "corridors", "widest"] + ["roadmap"] * 9)
    agent = Agent(
        lambda _: json.dumps({"tool": next(choices)}),
        Mock(),
        Mock(side_effect=generator),
    )
    with pytest.raises(ToolFailure):
        agent.plan(scene, "plan", DATA)
    assert agent.generator.call_count == agent.attempts == 12


def test_retry_failed_model_without_consuming_route_attempts(tmp_path):
    def calls():
        yield RuntimeError("temporary failure")
        yield '{"tool":"corridors"}'

    chat = Mock(side_effect=calls(), provider="test", model="stub")
    result = execute(
        DATA / "case_a.json", "plan", tmp_path / "result.json", chat=chat, logs=tmp_path
    )
    assert result["status"] == "ok" and result["attempts"] == 1
    assert chat.call_count == 2


def test_result_schema_rejects_impossible_counts_and_duplicate_ranks():
    result = json.loads((ROOT / "results/result_A.json").read_text())
    assert not SCHEMA.is_valid({**result, "attempts": 0})
    assert not SCHEMA.is_valid({**result, "routes": result["routes"][:1] * 3})
    partial = {
        **result,
        "status": "partial",
        "routes": result["routes"][:1],
        "shortfall": {"kind": "budget_exhausted", "reason": "search stopped"},
    }
    assert not SCHEMA.is_valid({**partial, "attempts": 11})
    assert SCHEMA.is_valid({**partial, "attempts": 12})


def test_long_narrow_region_has_only_one_distinct_route(scene):
    scene.bounds = Box(min=(0, 0, 0), max=(10, 0.5, 0.5))
    scene.start, scene.goal = (0, 0.25, 0.25), (10, 0.25, 0.25)
    scene.obstacles = []
    agent = Agent(lambda _: '{"tool":"roadmap"}', Mock())
    _, result = agent.plan(scene, "plan", DATA)
    assert result["status"] == "partial" and agent.attempts == 1
    assert result["shortfall"]["kind"] == "proven"
    assert len(result["routes"]) == 1


def test_proof_does_not_exclude_valid_alternatives(scene):
    scene.bounds = Box(min=(0, 0, 0), max=(10, 4, 0.5))
    scene.start, scene.goal = (0, 2, 0.25), (10, 2, 0.25)
    scene.obstacles = []
    assert no_distinct_alternative(scene) is None
    _, result = Agent(lambda _: '{"tool":"corridors"}', Mock()).plan(
        scene, "plan", DATA
    )
    assert result["status"] == "ok"


def test_unwritable_result_does_not_advance_session(tmp_path):
    path = tmp_path / "session.json"
    scene = DATA / "case_a.json"
    execute(
        scene,
        "plan",
        tmp_path / "out.json",
        path,
        chat=lambda _: '{"tool":"corridors"}',
        logs=tmp_path,
    )
    previous = path.read_bytes()
    with pytest.raises(OSError):
        execute(
            scene,
            "Limit altitude to 4 m",
            tmp_path,
            path,
            logs=tmp_path,
            chat=lambda _: '{"tool":"corridors","changes":{"max_altitude":4}}',
        )
    assert path.read_bytes() == previous


def test_transport_error_detail_does_not_reach_logs_or_results(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    failure = Mock(side_effect=ValueError("private-transport-detail"))
    monkeypatch.setattr("navigation.llm.urlopen", failure)
    result = execute(DATA / "case_a.json", "plan", tmp_path / "out.json", logs=tmp_path)
    assert failure.call_count == 4 and result["status"] == "error"
    for file in tmp_path.iterdir():
        assert "private-transport-detail" not in file.read_text()
