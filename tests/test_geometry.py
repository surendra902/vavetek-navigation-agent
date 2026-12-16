from math import dist, sqrt

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from navigation.geometry import Route, infeasibility, segment_distance_sq, validate
from navigation.models import Box
from navigation.ranking import distinct, ordered, samples


def test_intermediate_collision(scene):
    assert validate((scene.start, scene.goal), scene)[0] is None
    assert validate((scene.start, (5, 5, 10), scene.goal), scene)[0] is None
    assert validate((scene.start, (-0.1, 9, 1), scene.goal), scene)[0] is None
    assert validate((scene.start,) * 30 + (scene.goal,), scene)[0] is None
    assert validate((scene.goal, scene.start), scene)[0] is None


def test_clearance_boundary_and_length(scene):
    def path(y):
        return (scene.start, (3.5, y, 2), (6.5, y, 2), scene.goal)

    valid, _ = validate(path(2.5), scene)
    assert valid.clearance == 0.5
    assert valid.length == pytest.approx(3 + sqrt(50))
    assert validate(path(2.5000005), scene)[0]
    assert not validate(path(2.500002), scene)[0]
    scene.max_distance = 10
    assert not validate(path(2.5), scene)[0]


def test_euclidean_corner_and_zero_segment():
    box = Box(min=(0, 0, 0), max=(1, 1, 1))
    assert segment_distance_sq((-1, 0, 0), (0, -1, 0), box) == pytest.approx(0.5)
    assert segment_distance_sq((-1, -1, 0), (-1, -1, 0), box) == 2


def test_distance_against_independent_numeric_minimizer():
    rng = np.random.default_rng(16)
    box = Box(min=(-2, -1, 0), max=(2, 1, 3))
    for a, b in rng.uniform(-6, 6, (80, 2, 3)):

        def objective(t, a=a, b=b):
            p = a + t * (b - a)
            return np.sum((p - np.clip(p, box.min, box.max)) ** 2)

        optimum = minimize_scalar(
            objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-12}
        )
        expected = min(optimum.fun, objective(0), objective(1))
        assert segment_distance_sq(a, b, box) == pytest.approx(expected, abs=1e-9)


def test_proof_limits(scene):
    assert not infeasibility(scene)
    scene.max_distance = 7
    assert "lower bound" in infeasibility(scene)
    scene.max_distance = 30
    scene.max_altitude = 1
    assert "start" in infeasibility(scene)


def test_distinctness():
    def make(height):
        p = ((0, 0, 0), (2, height, 0), (4, 0, 0))
        return samples(Route(p, sum(map(dist, p, p[1:])), 1))

    assert not distinct(make(0), make(0.01))
    assert not distinct(make(0), make(1.48))
    assert distinct(make(0), make(1.5))
    assert distinct(make(1.51), make(0))


def test_ranking_ties():
    p = ((0, 0, 0), (1, 1, 1))
    a = Route(p, 10, 1)
    b = Route(p, 10.001, 2)
    c = Route(p, 10.005, 2.0005)
    assert ordered([a, b], "shortest")[0] == b
    assert ordered([a, c], "shortest")[0] == a
    assert ordered([c, b], "clearance")[0] == b
    d = Route((p[0], (0, 1, 0), p[1]), 10, 1)
    e = Route((p[0], (0, -1, 0), p[1]), 10, 1)
    assert ordered([d, e, a], "shortest") == [a, e, d]
