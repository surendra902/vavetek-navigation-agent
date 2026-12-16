"""Exercise follow-up instructions against a saved case A session."""

import json
from pathlib import Path

import pytest

from navigation.geometry import validate
from navigation.models import Scene
from run import execute

DATA = Path(__file__).resolve().parents[1] / "datasets"
BOX = {"min": [2, 2, 2], "max": [3, 3, 3]}
CAP = "Limit the route to 9 m."
KEEP = "Use altitude 4 m and keep the same clearance."


@pytest.fixture
def follow_up(tmp_path):
    session = tmp_path / "state.json"

    def run(request, changes):
        def chat(messages):
            prompt = messages[0]["content"]
            for tool in ("corridors", "widest", "direct", "roadmap"):
                if f'"{tool}":' in prompt:
                    patch = {} if "Constraints already applied" in prompt else changes
                    return json.dumps({"tool": tool, "changes": patch})
            pytest.fail("No available strategy")

        before = session.read_bytes() if session.exists() else None
        result = execute(
            DATA / "case_a.json",
            request,
            tmp_path / "result.json",
            session,
            chat=chat,
            logs=tmp_path,
        )
        if result["status"] == "error":
            assert result["attempts"] == 0 and session.read_bytes() == before
        scene = Scene.model_validate_json(
            json.dumps(json.loads(session.read_text())["scene"])
        )
        for route in result["routes"]:
            assert validate(tuple(map(tuple, route["waypoints"])), scene)[0]
        return result, scene

    assert run("Find three routes and recommend the shortest.", {})[0]["status"] == "ok"
    return run


def test_obstacle_appeared_preserves_original_box(follow_up, scene):
    result, updated = follow_up(
        "An obstacle has appeared from (2,2,2) to (3,3,3). Replan.",
        {"obstacles": [BOX]},
    )
    assert result["status"] == "ok"
    assert updated.obstacles[:-1] == scene.obstacles
    assert updated.obstacles[-1].min == (2, 2, 2)
    for route in result["routes"]:
        assert validate(tuple(map(tuple, route["waypoints"])), scene)[0]


def test_explicit_replace_overrides_new_box(follow_up):
    result, updated = follow_up(
        "Replace all obstacles with a new box from (2,2,2) to (3,3,3).",
        {"obstacles": [BOX]},
    )
    assert result["status"] == "ok"
    assert [
        b.model_dump(mode="json", exclude_none=True) for b in updated.obstacles
    ] == [BOX]
    assert result["routes"][0]["length_m"] == 8


def test_route_limit_applied(follow_up):
    result, updated = follow_up(CAP, {"max_distance": 9})
    assert updated.max_distance == 9
    assert result["status"] in {"ok", "partial", "not_found"}
    if result["status"] == "not_found":
        assert result["attempts"] == 12
    assert all(r["length_m"] <= 9 for r in result["routes"])


def test_omitted_route_limit_rejected(follow_up):
    result, _ = follow_up(CAP, {})
    assert result["status"] == "error" and not result["routes"]


def test_keep_clearance_does_not_change_ranking(follow_up):
    result, _ = follow_up(KEEP, {"max_altitude": 4, "preference": "clearance"})
    assert result["status"] == "error"
    result, updated = follow_up(KEEP, {"max_altitude": 4})
    assert result["status"] == "ok"
    assert (updated.max_altitude, updated.clearance, updated.preference) == (
        4,
        0.5,
        "shortest",
    )


def test_endpoint_pair_with_obstacle_reference(follow_up, scene):
    result, updated = follow_up(
        "Go from (1,1,1) to (9,9,9) avoiding the existing obstacles.",
        {"start": [1, 1, 1], "goal": [9, 9, 9]},
    )
    assert result["status"] == "ok"
    assert updated.start == (1, 1, 1) and updated.goal == (9, 9, 9)
    assert updated.obstacles == scene.obstacles


def test_box_and_endpoints_in_one_follow_up(follow_up, scene):
    result, updated = follow_up(
        "Add a box from (2,2,2) to (3,3,3) and fly from (1,5,1) to (9,5,1).",
        {"obstacles": [BOX], "start": [1, 5, 1], "goal": [9, 5, 1]},
    )
    assert result["status"] == "ok"
    assert updated.obstacles[:-1] == scene.obstacles
    assert updated.start == (1, 5, 1) and updated.goal == (9, 5, 1)


def test_route_limit_allows_valid_shorter_trip(follow_up):
    result, updated = follow_up(
        "Set goal to (1,9,2) and limit the route to 9 m.",
        {"goal": [1, 9, 2], "max_distance": 9},
    )
    assert updated.max_distance == 9
    assert result["status"] == "ok"
    assert all(route["length_m"] <= 9 for route in result["routes"])
