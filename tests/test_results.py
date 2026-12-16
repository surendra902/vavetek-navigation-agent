"""Audit submitted files independently of the planner's geometry and ranking code."""

import json
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist

from run import SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def closest(a, b, box):
    def squared(t):
        p = a + t * (b - a)
        return np.sum((p - np.clip(p, box["min"], box["max"])) ** 2)

    opt = minimize_scalar(squared, method="bounded", bounds=(0, 1))
    return np.sqrt(min(squared(0), squared(1), opt.fun))


@pytest.mark.parametrize(
    "name,scene_id,preference",
    [
        ("A", "a", "shortest"),
        ("B", "b", "shortest"),
        ("B_clearance", "b", "clearance"),
    ],
)
def test_saved_routes(name, scene_id, preference):
    scene = read(f"datasets/case_{scene_id}.json")
    result = read(f"results/result_{name}.json")
    SCHEMA.validate(result)
    assert result["status"] == "ok" and result["preference"] == preference
    assert 1 <= result["attempts"] <= 12
    measures, samples = [], []
    for rank, route in enumerate(result["routes"], start=1):
        assert rank == route["rank"]
        points = np.array(route["waypoints"])
        assert np.array_equal(points[0], scene["start"])
        assert np.array_equal(points[-1], scene["goal"])
        assert np.all(points >= scene["bounds"]["min"]) and np.all(
            points <= scene["bounds"]["max"]
        )
        assert points[:, 2].max() <= scene["max_altitude"]
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        length = lengths.sum()
        clearance = min(
            closest(a, b, box)
            for a, b in pairwise(points)
            for box in scene["obstacles"]
        )
        assert length <= scene["max_distance"] + 1e-6
        assert clearance >= scene["clearance"] - 1e-6
        assert length == pytest.approx(route["length_m"], abs=0.00051)
        assert clearance == pytest.approx(route["min_clearance_m"], abs=0.00051)
        metrics = (
            (length, -clearance) if preference == "shortest" else (-clearance, length)
        )
        measures.append((*metrics, len(points), route["waypoints"]))
        samples.append(
            np.vstack(
                [
                    np.linspace(a, b, int(np.ceil(n / 0.02)) + 1)
                    for (a, b), n in zip(pairwise(points), lengths)
                ]
            )
        )
    for a, b in combinations(samples, 2):
        distances = cdist(a, b)
        assert max(distances.min(axis=0).max(), distances.min(axis=1).max()) >= 1.5
    for left, right in pairwise(measures):
        if abs(left[0] - right[0]) <= 0.001:
            assert left[1:] <= right[1:]
        else:
            assert left[0] < right[0]


def test_saved_wall_proof():
    result = read("results/result_C.json")
    SCHEMA.validate(result)
    assert result["status"] == "infeasible"
    assert result["shortfall"]["kind"] == "proven"
    scene = read("datasets/case_c.json")
    box = scene["obstacles"][0]
    assert scene["start"][0] < box["min"][0] < box["max"][0] < scene["goal"][0]
    assert scene["clearance"] > 0
    for i in [1, 2]:
        assert box["min"][i] <= scene["bounds"]["min"][i]
        assert box["max"][i] >= scene["bounds"]["max"][i]
