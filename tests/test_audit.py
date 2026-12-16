"""Regressions for incorrect model changes, tight detours and dense route pools."""

import json
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import pytest

from navigation.agent import Agent
from navigation.geometry import (
    no_distinct_alternative,
    segment_clearance,
    segment_distance_sq,
    validate,
)
from navigation.models import Box, Obstacle
from navigation.planner import generate
from navigation.ranking import distinct, ordered, samples, select, separation_check
from run import execute

DATA = Path(__file__).resolve().parents[1] / "datasets"
BOX1 = {"min": [2, 2, 2], "max": [3, 3, 3]}
BOX2 = {"min": [6, 6, 6], "max": [7, 7, 7]}


@pytest.mark.parametrize(
    ("prompt", "wrong", "right"),
    [
        ("Set goal to (8,9,2)", {}, {"goal": [8, 9, 2]}),
        (
            "Go from (1,1,1) to (9,9,9)",
            {"start": [9, 9, 9], "goal": [1, 1, 1]},
            {"start": [1, 1, 1], "goal": [9, 9, 9]},
        ),
        (
            "Use altitude 4 m and keep the same clearance",
            {"max_altitude": 4, "clearance": 4},
            {"max_altitude": 4},
        ),
        (
            "Add a box (2,2,2) to (3,3,3) and another box (6,6,6) to (7,7,7)",
            {"obstacles": [BOX1]},
            {"obstacles": [BOX1, BOX2]},
        ),
        (
            "Use case B obstacles and limit altitude to 4 m.",
            {"obstacle_case": "B", "max_altitude": 4, "max_distance": 4},
            {"obstacle_case": "B", "max_altitude": 4},
        ),
        (
            "Choose greatest obstacle clearance",
            {"preference": "clearance", "obstacles": []},
            {"preference": "clearance"},
        ),
    ],
)
def test_incorrect_changes_cannot_replace_session(tmp_path, prompt, wrong, right):
    session = tmp_path / "session.json"
    out = tmp_path / "out.json"

    def run(text, changes):
        return execute(
            DATA / "case_a.json",
            text,
            out,
            session,
            logs=tmp_path,
            chat=lambda _: json.dumps({"tool": "corridors", "changes": changes}),
        )

    assert run("Plan a trip", {})["status"] == "ok"
    before = session.read_bytes()
    result = run(prompt, wrong)
    assert result["status"] == "error" and result["attempts"] == 0
    assert session.read_bytes() == before
    assert run(prompt, right)["status"] == "ok"
    saved = json.loads(session.read_text())["scene"]
    for key, value in right.items():
        if key == "obstacle_case":
            assert len(saved["obstacles"]) == 2
        elif key == "obstacles":
            assert len(saved[key]) == 3
            assert [o["min"] for o in saved[key][1:]] == [BOX1["min"], BOX2["min"]]
        else:
            assert saved[key] == value


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("reverse", [True, False])
def test_tight_detours_are_found_in_both_directions(scene, axis, reverse):
    def rotate(p):
        return p[axis:] + p[:axis]

    scene.start, scene.goal = rotate(scene.start), rotate(scene.goal)
    if reverse:
        scene.start, scene.goal = scene.goal, scene.start
    scene.obstacles = [
        Obstacle(min=rotate(o.min), max=rotate(o.max)) for o in scene.obstacles
    ]
    scene.max_distance = 10
    candidates = generate(scene, "corridors", 0)
    selected = select(
        [r for p in candidates if (r := validate(p, scene)[0])], "shortest"
    )
    assert len(selected) >= 2
    assert all(r.length <= 9.908 and r.clearance >= 0.5 - 1e-6 for r in selected[:2])
    assert distinct(samples(selected[0]), samples(selected[1]))


def test_similar_routes_avoid_dense_queries(scene):
    scene.obstacles = []
    routes = [
        validate((scene.start, (5, 2 + i / 160, 2), scene.goal), scene)[0]
        for i in range(80)
    ]
    with patch("navigation.ranking.samples", wraps=samples) as sample:
        assert select(routes, "shortest") == ordered(routes, "shortest")[:1]
    assert sample.call_count == 0


def test_narrow_room_uses_bounded_comparisons(scene):
    scene.bounds = Box(min=(0, 0, 0), max=(10, 1.1, 1.1))
    scene.start, scene.goal = (0, 0.55, 0.55), (10, 0.55, 0.55)
    scene.obstacles = []

    def decide(messages):
        for tool in ("corridors", "widest", "direct", "roadmap"):
            if f'"{tool}":' in messages[0]["content"]:
                return json.dumps({"tool": tool})
        pytest.fail("No strategy")

    with patch("navigation.ranking.distinct", wraps=distinct) as compare:
        agent = Agent(decide, lambda *args, **kwargs: None)
        _, result = agent.plan(scene, "Plan a trip", DATA)
    assert agent.attempts == 1
    assert compare.call_count < 1000
    assert result["status"] == "ok" and len(result["routes"]) == 3
    trees = []
    for item in result["routes"]:
        route, _ = validate(tuple(map(tuple, item["waypoints"])), scene)
        assert route
        trees.append(samples(route))
    assert all(distinct(a, b) for a, b in combinations(trees, 2))


def test_tight_budget_returns_two_without_false_proof(scene):
    scene.max_distance = 10
    tools = iter(["corridors", "widest", "direct"] + ["roadmap"] * 9)
    agent = Agent(
        lambda _: json.dumps({"tool": next(tools)}), lambda *args, **kwargs: None
    )
    _, result = agent.plan(scene, "Find the shortest", DATA)
    assert result["status"] == "partial" and agent.attempts == 12
    assert result["shortfall"]["kind"] == "budget_exhausted"
    assert len(result["routes"]) == 2
    for item in result["routes"]:
        assert validate(tuple(map(tuple, item["waypoints"])), scene)[0]


def test_shortcut_matches_exact_sampled_comparisons(scene):
    scene.obstacles = []
    paths = [(scene.start, scene.goal)]
    for h in (-2, -1.5, -0.01, 0, 0.01, 1.48, 1.49, 1.5, 1.51, 3):
        paths.append((scene.start, (5, 5 + h, 2), scene.goal))
        paths.append((scene.start, (0, 5 + h, 2), (7, 5 + h, 2), scene.goal))
    routes = [validate(p, scene)[0] for p in paths]
    trees = {r: samples(r) for r in routes}
    compare = separation_check()

    def exact(a, b):
        return distinct(trees[a], trees[b])

    for a, b in combinations(routes, 2):
        assert compare(a, b) == exact(a, b)
    for pref in ("shortest", "clearance"):
        assert select(routes, pref, compare) == select(routes, pref, exact)


def test_cache_reuses_comparisons_and_unchanged_batches(scene):
    routes = [
        validate(p, scene)[0]
        for p in generate(scene, "corridors", 0)
        if validate(p, scene)[0]
    ]
    compare = separation_check()
    with patch("navigation.ranking.distinct", wraps=distinct) as check:
        select(routes, scene.preference, compare)
        count = check.call_count
        select(routes, scene.preference, compare)
        assert count > 0 and check.call_count == count
    tools = iter(["direct", "corridors", "widest", "roadmap"])
    batches = iter([[routes[0].points]] * 3 + [[r.points for r in routes]])
    agent = Agent(
        lambda _: json.dumps({"tool": next(tools)}),
        lambda *args, **kwargs: None,
        generator=lambda *_: next(batches),
    )
    with patch("navigation.agent.select", wraps=select) as choose:
        assert agent.plan(scene, "Find routes", DATA)[1]["status"] == "ok"
        assert choose.call_count == 2


def test_no_distance_to_spare(scene):
    scene.obstacles = []
    scene.max_distance = 8
    assert no_distinct_alternative(scene)
    agent = Agent(lambda _: '{"tool":"direct"}', lambda *args, **kwargs: None)
    _, result = agent.plan(scene, "Plan a trip", DATA)
    assert agent.attempts == 1 and result["shortfall"]["kind"] == "proven"
    scene.max_distance = 9
    assert no_distinct_alternative(scene) is None


def test_box_pruning_matches_full_minimum(scene):
    from random import Random

    rng = Random(17)

    def point():
        return tuple(rng.uniform(-5, 5) for _ in range(3))

    scene.obstacles = []
    for _ in range(15):
        lo = point()
        scene.obstacles.append(Obstacle(min=lo, max=tuple(x + 1 for x in lo)))
    for _ in range(100):
        a, b = point(), point()
        expected = min(segment_distance_sq(a, b, box) for box in scene.obstacles) ** 0.5
        assert segment_clearance(a, b, scene) == pytest.approx(expected, abs=1e-10)


def test_log_preserves_every_candidate_and_failed_followup(tmp_path):
    out = tmp_path / "trip.json"
    log = tmp_path / "trip.jsonl"
    session = tmp_path / "session.json"

    def run(text):
        return execute(
            DATA / "case_a.json",
            text,
            out,
            session,
            logs=tmp_path,
            chat=lambda _: '{"tool":"corridors"}',
        )

    assert run("Plan a trip")["status"] == "ok"
    first = log.read_bytes()
    events = list(map(json.loads, first.splitlines()))
    assert events[-1]["event"] == "result"
    checks = [e for e in events if e.pop("event") == "validation"]
    assert checks and checks == json.loads(session.read_text())["history"]
    assert run("Set goal to (8,9,2)")["status"] == "error"
    assert log.read_bytes().startswith(first)
    assert json.loads(log.read_text().splitlines()[-1])["event"] == "error"
