"""Order and select mutually distinct validated routes."""

import itertools
from functools import cache
from math import dist, hypot

import numpy as np
from scipy.spatial import cKDTree

from .geometry import Route


def samples(route: Route):
    """Walk the polyline at 2 cm arc-length increments and include both endpoints."""
    points = np.asarray(route.points)
    lengths = np.array([dist(a, b) for a, b in itertools.pairwise(points)])
    distance = np.r_[0, lengths.cumsum()]
    positions = np.r_[np.arange(0, route.length, 0.02), route.length]
    return cKDTree(
        np.column_stack([np.interp(positions, distance, axis) for axis in points.T])
    )


def distinct(a: cKDTree, b: cKDTree) -> bool:
    return any(y.query(x.data)[0].max() >= 1.5 - 1e-12 for x, y in ((a, b), (b, a)))


def ordered(routes, preference):
    """Anchor each tie group to its best primary metric, independent of input order."""

    def metrics(route):
        pair = (route.length, -route.clearance)
        return pair if preference == "shortest" else pair[::-1]

    def tie_break(route):
        return metrics(route)[1], len(route.points), route.points

    pending = sorted(routes, key=metrics)
    result = []
    start = 0
    while start < len(pending):
        limit = metrics(pending[start])[0] + 0.001 + 1e-12
        end = start + 1
        while end < len(pending) and metrics(pending[end])[0] <= limit:
            end += 1
        result.extend(sorted(pending[start:end], key=tie_break))
        start = end
    return result


def separation_check():
    """Keep repeated sampling and comparison work local to one planning request."""
    tree = cache(samples)

    @cache
    def span(route):
        # Every route crosses each plane between its endpoints on the main axis.
        # Match on that axis, accounting for any excursion past the endpoints.
        p, q = route.points[0], route.points[-1]
        main = max(range(3), key=lambda k: abs(p[k] - q[k]))
        low, high = sorted((p[main], q[main]))
        axes = list(zip(*route.points))
        extra = max(0, low - min(axes[main]), max(axes[main]) - high)
        u, v = [(min(xs), max(xs)) for i, xs in enumerate(axes) if i != main]
        return extra, u, v

    @cache
    def apart(a, b):
        # Linear interpolation cannot exceed the largest corresponding vertex
        # distance. The nearest 2 cm sample adds at most 1 cm to either bound.
        limit = 1.5 - 0.01 - 1e-12
        if len(a.points) == len(b.points) and all(
            dist(p, q) < limit for p, q in zip(a.points, b.points)
        ):
            return False
        if a.points[0] == b.points[0] and a.points[-1] == b.points[-1]:
            da, u, v = span(a)
            db, x, y = span(b)
            if (
                hypot(
                    max(da, db),
                    max(u[1] - x[0], x[1] - u[0]),
                    max(v[1] - y[0], y[1] - v[0]),
                )
                < limit
            ):
                return False
        return distinct(tree(a), tree(b))

    return apart


def select(routes, preference, compare=None):
    """Find the first compatible triple in rank order, then fall back to a pair."""
    ranked = ordered(routes, preference)
    if len(ranked) < 2:
        return ranked
    apart = compare or separation_check()

    best = ranked[:1]
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            if not apart(ranked[i], ranked[j]):
                continue
            if len(best) == 1:
                best = [ranked[i], ranked[j]]
            for k in range(j + 1, len(ranked)):
                if apart(ranked[i], ranked[k]) and apart(ranked[j], ranked[k]):
                    return ordered([ranked[i], ranked[j], ranked[k]], preference)
    return ordered(best, preference)
